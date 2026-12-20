"""Validated tools exposed to the Gemini investigation agent."""

from __future__ import annotations

import json
import re
from typing import Any

import config
from core.relationships import RelationshipGraph
from core.retrieval import HybridRetriever


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the corpus for relevant passages. Use different focused queries to investigate different entities or links.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A focused search query."},
                    "top_k": {"type": "integer", "description": "Number of passages to return, from 1 to 10."},
                },
                "required": ["query", "top_k"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Read a source document by its exact document ID. Use this to verify the context of a retrieved passage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Exact document ID returned by search_documents."},
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_entity_connections",
            "description": "Find relationships already recorded for an entity, including the supporting excerpt and source document for each edge.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Person, organisation, place, event, or other entity name."},
                },
                "required": ["entity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_connection_paths",
            "description": "Find existing evidence-backed graph paths between two entities. Use after searching the corpus if a connection is not yet in the graph.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_a": {"type": "string"},
                    "entity_b": {"type": "string"},
                    "max_hops": {"type": "integer", "description": "Maximum number of relationship edges, from 1 to 4."},
                },
                "required": ["entity_a", "entity_b", "max_hops"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_relationship",
            "description": "Record one relationship only when an exact supporting excerpt exists in the named source document. The tool verifies the excerpt before saving.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string", "description": "Short relation phrase, for example 'director of' or 'owned by'."},
                    "object_name": {"type": "string"},
                    "source_doc_id": {"type": "string", "description": "Exact document ID returned by a retrieval tool."},
                    "evidence": {"type": "string", "description": "Exact sentence or excerpt copied from the source document."},
                },
                "required": ["subject", "predicate", "object_name", "source_doc_id", "evidence"],
            },
        },
    },
]


class InvestigationTools:
    def __init__(
        self,
        retriever: HybridRetriever,
        documents: list[dict[str, Any]],
        relationship_graph: RelationshipGraph | None = None,
    ) -> None:
        self.retriever = retriever
        self.documents = {str(doc["doc_id"]): doc for doc in documents}
        self.graph = relationship_graph or RelationshipGraph()
        self.citation_source_ids: set[str] = set()
        self._dispatch = {
            "search_documents": self.search_documents,
            "read_document": self.read_document,
            "find_entity_connections": self.find_entity_connections,
            "find_connection_paths": self.find_connection_paths,
            "record_relationship": self.record_relationship,
        }

    @staticmethod
    def _clean_string(value: Any, field: str, maximum: int = 1000) -> str:
        result = str(value or "").strip()
        if not result:
            raise ValueError(f"'{field}' cannot be empty.")
        if len(result) > maximum:
            raise ValueError(f"'{field}' exceeds the {maximum}-character limit.")
        return result

    def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._dispatch:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object."}

        try:
            result = self._dispatch[name](**arguments)
            return {"ok": True, "result": result}
        except (TypeError, ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": f"Tool execution failed: {type(exc).__name__}: {exc}"}

    def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]:
        query = self._clean_string(query, "query", config.MAX_QUERY_LENGTH)
        top_k = max(1, min(int(top_k), 10))
        results = self.retriever.search(query, top_k=top_k)
        self.citation_source_ids.update(str(hit["doc_id"]) for hit in results)

        passages = []
        for hit in results:
            passages.append({
                "doc_id": hit["doc_id"],
                "title": hit["title"],
                "chunk_id": hit["chunk_id"],
                "passage": hit["text"],
                "score": round(float(hit.get("score", 0.0)), 4),
                "metadata": hit.get("metadata", {}),
            })

        return {"query": query, "result_count": len(passages), "passages": passages}

    def read_document(self, doc_id: str) -> dict[str, Any]:
        doc_id = self._clean_string(doc_id, "doc_id", 200)
        document = self.documents.get(doc_id)
        if document is None:
            raise ValueError(f"Document ID '{doc_id}' is not present in the loaded corpus.")

        self.citation_source_ids.add(doc_id)
        text = document["text"]
        max_chars = 14000
        return {
            "doc_id": doc_id,
            "title": document["title"],
            "metadata": document.get("metadata", {}),
            "text": text[:max_chars],
            "truncated": len(text) > max_chars,
        }

    def find_entity_connections(self, entity: str) -> dict[str, Any]:
        entity = self._clean_string(entity, "entity", 300)
        details = self.graph.entity_details(entity)
        relationships = self.graph.neighbours(entity)
        self.citation_source_ids.update(
            str(item["source_doc_id"]) for item in relationships if item.get("source_doc_id")
        )
        return {
            "entity": entity,
            "known_entity": details is not None,
            "entity_details": details,
            "relationship_count": len(relationships),
            "relationships": relationships,
            "note": "An empty result means no relationship for this entity has been recorded in the current graph; search the corpus for evidence.",
        }

    def find_connection_paths(
        self,
        entity_a: str,
        entity_b: str,
        max_hops: int = 3,
    ) -> dict[str, Any]:
        entity_a = self._clean_string(entity_a, "entity_a", 300)
        entity_b = self._clean_string(entity_b, "entity_b", 300)
        max_hops = max(1, min(int(max_hops), 4))
        paths = self.graph.find_paths(entity_a, entity_b, max_hops=max_hops, max_paths=5)
        self.citation_source_ids.update(
            str(relation["source_doc_id"])
            for path in paths
            for relation in path.get("relationships", [])
            if relation.get("source_doc_id")
        )
        return {
            "entity_a": entity_a,
            "entity_b": entity_b,
            "max_hops": max_hops,
            "path_count": len(paths),
            "paths": paths,
        }

    @staticmethod
    def _normalised_evidence(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip().casefold()

    def record_relationship(
        self,
        subject: str,
        predicate: str,
        object_name: str,
        source_doc_id: str,
        evidence: str,
    ) -> dict[str, Any]:
        subject = self._clean_string(subject, "subject", 300)
        predicate = self._clean_string(predicate, "predicate", 160)
        object_name = self._clean_string(object_name, "object_name", 300)
        source_doc_id = self._clean_string(source_doc_id, "source_doc_id", 200)
        evidence = self._clean_string(evidence, "evidence", 2500)

        document = self.documents.get(source_doc_id)
        if document is None:
            raise ValueError(f"Unknown source document ID: {source_doc_id}")

        source_text = self._normalised_evidence(document["text"])
        excerpt = self._normalised_evidence(evidence)
        if len(excerpt) < 24 or excerpt not in source_text:
            raise ValueError(
                "The evidence excerpt was not found verbatim in the specified source document. "
                "Read the source and retry with an exact excerpt."
            )

        existing = self.graph.neighbours(subject)
        duplicate = any(
            item["subject"].casefold() == subject.casefold()
            and item["object"].casefold() == object_name.casefold()
            and item["predicate"].casefold() == predicate.casefold()
            and item["source_doc_id"] == source_doc_id
            for item in existing
        )
        if duplicate:
            return {"stored": False, "duplicate": True, "source_doc_id": source_doc_id}

        self.graph.add_relationship(
            subject=subject,
            predicate=predicate,
            object_name=object_name,
            source_doc_id=source_doc_id,
            source_title=document["title"],
            evidence=evidence,
        )
        self.citation_source_ids.add(source_doc_id)
        saved_path = self.graph.save()

        return {
            "stored": True,
            "subject": subject,
            "predicate": predicate,
            "object": object_name,
            "source_doc_id": source_doc_id,
            "source_title": document["title"],
            "evidence": evidence,
            "graph_file": str(saved_path),
        }


def tool_definitions() -> list[dict[str, Any]]:
    return TOOL_DEFINITIONS


def serialise_tool_result(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)
