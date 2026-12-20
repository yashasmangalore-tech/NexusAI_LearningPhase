"""Validated tools exposed to the Gemini investigation agent."""

from __future__ import annotations

import json
import re
from typing import Any

import config
from core.relationships import RelationshipGraph
from core.retrieval import HybridRetriever, tokenize


def tool_definitions(include_graph_queries: bool = True) -> list[dict[str, Any]]:
    compact = config.COMPACT_CONTEXT

    if compact:
        search_description = (
            "Search the corpus for relevant passages, grouped by document. Use focused queries, "
            "with separate searches for separate entities or links."
        )
        top_k_description = f"Passages to return (default and maximum {config.TOP_K})."
        read_description = (
            "Read a source document by its exact document ID, one part at a time. "
            "Use it only when a search passage is not enough to verify the context."
        )
    else:
        search_description = (
            "Search the corpus for relevant passages. Use different focused queries to "
            "investigate different entities or links."
        )
        top_k_description = "Number of passages to return, from 1 to 10."
        read_description = (
            "Read a source document by its exact document ID. Use this to verify the "
            "context of a retrieved passage."
        )

    read_properties: dict[str, Any] = {
        "doc_id": {"type": "string", "description": "Exact document ID returned by search_documents."},
    }
    if compact:
        read_properties["part"] = {
            "type": "integer",
            "description": "Part number to read, starting at 1 (the result states how many parts exist).",
        }

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": search_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "A focused search query."},
                        "top_k": {"type": "integer", "description": top_k_description},
                    },
                    "required": ["query"] if compact else ["query", "top_k"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_document",
                "description": read_description,
                "parameters": {
                    "type": "object",
                    "properties": read_properties,
                    "required": ["doc_id"],
                },
            },
        },
    ]

    if include_graph_queries:
        tools += [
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
        ]

    tools.append({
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
    })
    return tools


def focused_excerpt(text: str, query: str, limit: int) -> str:
    """Shorten a passage to about `limit` characters, keeping the sentences that share
    the most words with the query. Omitted text is marked with an ellipsis."""
    text = text.strip()
    if limit <= 0 or len(text) <= limit:
        return text

    sentences = re.split(r"(?<=[.!?])\s+", text)
    query_terms = set(tokenize(query))
    ranked = sorted(
        range(len(sentences)),
        key=lambda index: (-len(query_terms & set(tokenize(sentences[index]))), index),
    )

    chosen: list[int] = []
    used = 0
    for index in ranked:
        sentence = sentences[index]
        if len(sentence) > limit:
            if chosen:
                continue
            sentences[index] = sentence = sentence[:limit].rsplit(" ", 1)[0] + "…"
        if chosen and used + len(sentence) + 1 > limit:
            continue
        chosen.append(index)
        used += len(sentence) + 1

    chosen.sort()
    parts: list[str] = []
    if chosen[0] > 0:
        parts.append("…")
    previous = None
    for index in chosen:
        if previous is not None and index != previous + 1:
            parts.append("…")
        parts.append(sentences[index])
        previous = index
    if chosen[-1] < len(sentences) - 1:
        parts.append("…")
    return " ".join(parts)


def _head(text: str, limit: int) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _part_bounds(text: str, size: int) -> list[int]:
    # Return one empty part for an empty document so read_document can still
    # produce a valid response instead of indexing beyond the bounds list.
    if not text:
        return [0, 0]

    bounds = [0]
    while bounds[-1] < len(text):
        end = min(bounds[-1] + size, len(text))
        if end < len(text):
            space = text.rfind(" ", bounds[-1], end)
            if space > bounds[-1]:
                end = space + 1
        bounds.append(end)
    return bounds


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
        self._delivered: dict[str, str] = {}
        self._read_documents: set[str] = set()
        self._current_call = ""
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

    def expose_graph_queries(self) -> bool:
        if not config.COMPACT_CONTEXT or not config.GATE_GRAPH_TOOLS:
            return True
        return self.graph.graph.number_of_edges() > 0

    def release_call(self, call_id: str) -> None:
        """Forget passages delivered by a tool result that was later shortened, so the
        same passages are sent in full if they are retrieved again."""
        for chunk_id in [c for c, owner in self._delivered.items() if owner == call_id]:
            del self._delivered[chunk_id]

    def run(self, name: str, arguments: dict[str, Any], call_id: str = "") -> dict[str, Any]:
        if name not in self._dispatch:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object."}

        self._current_call = call_id
        try:
            result = self._dispatch[name](**arguments)
            return {"ok": True, "result": result}
        except (TypeError, ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": f"Tool execution failed: {type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------ search

    def search_documents(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        query = self._clean_string(query, "query", config.MAX_QUERY_LENGTH)
        if not config.COMPACT_CONTEXT:
            return self._search_verbose(query, 5 if top_k is None else top_k)

        requested_top_k = config.TOP_K if top_k is None else int(top_k)
        limit = max(1, min(requested_top_k, config.TOP_K))
        documents = self.retriever.search_documents(query, top_k=limit)

        output: list[dict[str, Any]] = []
        repeated: list[str] = []
        omitted = 0
        used = 0
        retrieved = 0

        for document in documents:
            self.citation_source_ids.add(str(document["doc_id"]))
            metadata = document.get("metadata") or {}
            entry: dict[str, Any] = {
                "doc_id": document["doc_id"],
                "title": document["title"],
                "source": metadata.get("source", ""),
                "published_at": metadata.get("published_at", ""),
                "passages": [],
            }
            for passage in document["passages"]:
                retrieved += 1
                chunk_id = passage["chunk_id"]
                if chunk_id in self._delivered:
                    repeated.append(chunk_id)
                    continue
                text = focused_excerpt(passage["text"], query, config.AGENT_MAX_PASSAGE_CHARS)
                if used and used + len(text) > config.AGENT_MAX_RESULT_CHARS:
                    omitted += 1
                    continue
                used += len(text)
                self._delivered[chunk_id] = self._current_call
                entry["passages"].append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "score": round(float(passage["score"]), 3),
                })
            if entry["passages"]:
                output.append(entry)

        result: dict[str, Any] = {"query": query, "result_count": retrieved, "documents": output}
        if repeated:
            result["already_shown"] = repeated
        if omitted:
            result["omitted_passages"] = omitted
        return result

    def _search_verbose(self, query: str, top_k: int) -> dict[str, Any]:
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

    # -------------------------------------------------------------------- read

    def read_document(self, doc_id: str, part: int = 1) -> dict[str, Any]:
        doc_id = self._clean_string(doc_id, "doc_id", 200)
        document = self.documents.get(doc_id)
        if document is None:
            raise ValueError(f"Document ID '{doc_id}' is not present in the loaded corpus.")

        if doc_id not in self._read_documents and len(self._read_documents) >= config.MAX_DOCUMENTS_IN_CONTEXT:
            raise ValueError(
                f"The limit of {config.MAX_DOCUMENTS_IN_CONTEXT} documents read per investigation "
                "has been reached. Use the passages already retrieved."
            )

        self._read_documents.add(doc_id)
        self.citation_source_ids.add(doc_id)
        text = document["text"]
        metadata = document.get("metadata", {})

        if not config.COMPACT_CONTEXT:
            max_chars = 14000
            return {
                "doc_id": doc_id,
                "title": document["title"],
                "metadata": metadata,
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }

        bounds = _part_bounds(text, config.AGENT_READ_PART_CHARS)
        total_parts = len(bounds) - 1
        part = int(part or 1)
        if not 1 <= part <= max(total_parts, 1):
            raise ValueError(f"'part' must be between 1 and {total_parts}.")

        result: dict[str, Any] = {
            "doc_id": doc_id,
            "title": document["title"],
            "source": metadata.get("source", ""),
            "published_at": metadata.get("published_at", ""),
            "part": part,
            "total_parts": total_parts,
            "text": text[bounds[part - 1]:bounds[part]],
        }
        if part < total_parts:
            result["note"] = f"Continue with part={part + 1} only if you need more of this document."
        return result

    # ------------------------------------------------------------------- graph

    def find_entity_connections(self, entity: str) -> dict[str, Any]:
        entity = self._clean_string(entity, "entity", 300)
        details = self.graph.entity_details(entity)
        relationships = self.graph.neighbours(entity)
        self.citation_source_ids.update(
            str(item["source_doc_id"]) for item in relationships if item.get("source_doc_id")
        )

        if not config.COMPACT_CONTEXT:
            return {
                "entity": entity,
                "known_entity": details is not None,
                "entity_details": details,
                "relationship_count": len(relationships),
                "relationships": relationships,
                "note": "An empty result means no relationship for this entity has been recorded in the current graph; search the corpus for evidence.",
            }

        result: dict[str, Any] = {
            "entity": entity,
            "relationship_count": len(relationships),
            "relationships": [self._compact_relation(item) for item in relationships],
        }
        if not relationships:
            result["note"] = "Nothing recorded for this entity; search the corpus."
        return result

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

        if config.COMPACT_CONTEXT:
            paths = [
                {
                    "entities": path["entities"],
                    "relationships": [self._compact_relation(r) for r in path["relationships"]],
                }
                for path in paths
            ]
        return {
            "entity_a": entity_a,
            "entity_b": entity_b,
            "max_hops": max_hops,
            "path_count": len(paths),
            "paths": paths,
        }

    @staticmethod
    def _compact_relation(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "subject": item["subject"],
            "predicate": item["predicate"],
            "object": item["object"],
            "source_doc_id": item["source_doc_id"],
            "evidence": _head(item.get("evidence", ""), 400),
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

        if config.COMPACT_CONTEXT:
            return {
                "stored": True,
                "relationship": f"{subject} | {predicate} | {object_name}",
                "source_doc_id": source_doc_id,
            }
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


def shorten_result_for_history(name: str, result: dict[str, Any]) -> dict[str, Any] | None:
    """A shorter version of a tool result the model has already used, or None when the
    result is already small. The tool_call_id relationship is never touched."""
    if not result.get("ok"):
        return None
    payload = result.get("result") or {}
    passage_limit = config.HISTORY_OLD_PASSAGE_CHARS

    if name == "search_documents" and "documents" in payload:
        documents = [
            {
                **{key: doc.get(key, "") for key in ("doc_id", "title", "source", "published_at")},
                "passages": [
                    {"chunk_id": p["chunk_id"], "text": _head(p["text"], passage_limit)}
                    for p in doc["passages"]
                ],
            }
            for doc in payload["documents"]
        ]
        return {"ok": True, "result": {"query": payload.get("query"), "shortened": True, "documents": documents}}

    if name == "search_documents" and "passages" in payload:
        passages = [{**p, "passage": _head(p["passage"], passage_limit), "metadata": {}} for p in payload["passages"]]
        return {"ok": True, "result": {"query": payload.get("query"), "shortened": True, "passages": passages}}

    if name == "read_document" and "text" in payload:
        kept = {key: payload[key] for key in ("doc_id", "title", "source", "published_at", "part", "total_parts") if key in payload}
        return {"ok": True, "result": {**kept, "shortened": True, "text": _head(payload["text"], passage_limit * 2)}}

    return None


def serialise_tool_result(result: dict[str, Any]) -> str:
    if config.COMPACT_CONTEXT:
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
    return json.dumps(result, ensure_ascii=False, default=str)
