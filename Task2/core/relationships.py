"""A source-traceable graph for entities and explicitly supported relationships."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

import config


class RelationshipGraph:
    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self._alias_index: dict[str, str] = {}

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"\s+", " ", str(value)).strip().casefold()

    def _resolve(self, name: str) -> str:
        key = self._normalise(name)
        if not key:
            raise ValueError("Entity names cannot be empty.")
        return self._alias_index.get(key, key)

    def add_entity(
        self,
        name: str,
        entity_type: str = "unknown",
        aliases: list[str] | None = None,
    ) -> str:
        display_name = re.sub(r"\s+", " ", str(name)).strip()
        normalised = self._normalise(display_name)
        if not normalised:
            raise ValueError("Entity names cannot be empty.")
        key = self._alias_index.get(normalised, normalised)

        if not self.graph.has_node(key):
            self.graph.add_node(
                key,
                name=display_name,
                entity_type=entity_type or "unknown",
                aliases=[],
            )
        elif entity_type and self.graph.nodes[key].get("entity_type") == "unknown":
            self.graph.nodes[key]["entity_type"] = entity_type

        all_aliases = [display_name, *(aliases or [])]
        stored_aliases = set(self.graph.nodes[key].get("aliases", []))
        for alias in all_aliases:
            alias_text = re.sub(r"\s+", " ", str(alias)).strip()
            alias_key = self._normalise(alias_text)
            if alias_key:
                self._alias_index[alias_key] = key
                stored_aliases.add(alias_text)
        self.graph.nodes[key]["aliases"] = sorted(stored_aliases, key=str.casefold)
        return key

    def add_relationship(
        self,
        subject: str,
        predicate: str,
        object_name: str,
        source_doc_id: str,
        evidence: str,
        source_title: str = "",
        confidence: float = 1.0,
    ) -> str:
        predicate = re.sub(r"\s+", " ", str(predicate)).strip()
        source_doc_id = str(source_doc_id).strip()
        evidence = re.sub(r"\s+", " ", str(evidence)).strip()
        confidence = float(confidence)

        if not predicate:
            raise ValueError("A relationship predicate is required.")
        if not source_doc_id:
            raise ValueError("A source document ID is required for every relationship.")
        if not evidence:
            raise ValueError("Supporting evidence is required for every relationship.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

        subject_key = self.add_entity(subject)
        object_key = self.add_entity(object_name)
        edge_key = self.graph.add_edge(
            subject_key,
            object_key,
            predicate=predicate,
            source_doc_id=source_doc_id,
            source_title=str(source_title).strip(),
            evidence=evidence,
            confidence=confidence,
        )
        return f"{subject_key}|{predicate}|{object_key}|{source_doc_id}|{edge_key}"

    def entity_details(self, entity: str) -> dict[str, Any] | None:
        key = self._resolve(entity)
        if not self.graph.has_node(key):
            return None
        details = dict(self.graph.nodes[key])
        details["key"] = key
        return details

    def neighbours(self, entity: str) -> list[dict[str, Any]]:
        key = self._resolve(entity)
        if not self.graph.has_node(key):
            return []

        results = []
        for source, target, data in self.graph.in_edges(key, data=True):
            results.append(self._format_relation(source, target, data))
        for source, target, data in self.graph.out_edges(key, data=True):
            results.append(self._format_relation(source, target, data))
        return results

    def _format_relation(self, source: str, target: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "subject": self.graph.nodes[source].get("name", source),
            "predicate": data.get("predicate", "related to"),
            "object": self.graph.nodes[target].get("name", target),
            "source_doc_id": data.get("source_doc_id", ""),
            "source_title": data.get("source_title", ""),
            "evidence": data.get("evidence", ""),
            "confidence": float(data.get("confidence", 1.0)),
        }

    def find_paths(
        self,
        source_entity: str,
        target_entity: str,
        max_hops: int = 3,
        max_paths: int = 10,
    ) -> list[dict[str, Any]]:
        source = self._resolve(source_entity)
        target = self._resolve(target_entity)
        if source not in self.graph or target not in self.graph:
            return []
        if max_hops < 1 or max_paths < 1:
            raise ValueError("max_hops and max_paths must be positive.")

        undirected = self.graph.to_undirected()
        try:
            paths = nx.all_simple_paths(undirected, source, target, cutoff=max_hops)
        except (nx.NodeNotFound, nx.NetworkXNoPath):
            return []

        results = []
        for node_path in paths:
            links = []
            for left, right in zip(node_path, node_path[1:]):
                for relation_source, relation_target in ((left, right), (right, left)):
                    edge_data = self.graph.get_edge_data(relation_source, relation_target) or {}
                    for relation in edge_data.values():
                        links.append(
                            self._format_relation(relation_source, relation_target, relation)
                        )

            results.append({
                "entities": [self.graph.nodes[node].get("name", node) for node in node_path],
                "hops": len(node_path) - 1,
                "relationships": links,
            })
            if len(results) >= max_paths:
                break

        return results

    def save(self, path: str | Path | None = None) -> Path:
        output_path = Path(path or (config.STORAGE_DIR / "relationships.json")).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "entities": [
                {"key": key, **dict(attributes)}
                for key, attributes in self.graph.nodes(data=True)
            ],
            "relationships": [
                {"subject_key": source, "object_key": target, **dict(attributes)}
                for source, target, attributes in self.graph.edges(data=True)
            ],
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return output_path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RelationshipGraph":
        input_path = Path(path or (config.STORAGE_DIR / "relationships.json")).resolve()
        if not input_path.is_file():
            return cls()

        payload = json.loads(input_path.read_text(encoding="utf-8"))
        store = cls()
        for entity in payload.get("entities", []):
            store.add_entity(
                entity.get("name", entity.get("key", "")),
                entity.get("entity_type", "unknown"),
                entity.get("aliases", []),
            )
        for relation in payload.get("relationships", []):
            subject = store.graph.nodes[relation["subject_key"]].get("name", relation["subject_key"])
            object_name = store.graph.nodes[relation["object_key"]].get("name", relation["object_key"])
            store.add_relationship(
                subject=subject,
                predicate=relation.get("predicate", "related to"),
                object_name=object_name,
                source_doc_id=relation.get("source_doc_id", ""),
                source_title=relation.get("source_title", ""),
                evidence=relation.get("evidence", ""),
                confidence=float(relation.get("confidence", 1.0)),
            )
        return store
