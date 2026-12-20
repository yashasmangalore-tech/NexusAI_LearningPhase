"""Persistent vector search and BM25 hybrid retrieval."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

import config
from core.embeddings import TextEmbedder


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "how", "i", "in", "into", "is",
    "it", "its", "of", "on", "or", "that", "the", "their", "them", "there",
    "these", "they", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with",
}


def tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", text.casefold()) if token not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], constant: int = config.RRF_C) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (constant + rank)
    return scores


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedder: TextEmbedder | None = None,
        persist_directory: str | Path | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a retriever without document chunks.")

        self.chunks = chunks
        self.by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        if len(self.by_id) != len(chunks):
            raise ValueError("Chunk IDs must be unique.")

        self.embedder = embedder or TextEmbedder()
        self.tokenized_chunks = [tokenize(chunk["embed_text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks)
        self.persist_directory = Path(persist_directory or config.VECTOR_DB_DIR).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self._get_or_build_collection()

    def _content_signature(self) -> str:
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(chunk["chunk_id"].encode("utf-8"))
            digest.update(b"\0")
            digest.update(chunk["embed_text"].encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _get_or_build_collection(self):
        signature = self._content_signature()
        collection = None

        try:
            collection = self.client.get_collection(config.COLLECTION_NAME)
        except Exception as exc:
            if "not found" not in str(exc).casefold() and "does not exist" not in str(exc).casefold():
                raise

        if collection is not None:
            metadata = collection.metadata or {}
            existing = collection.get(include=["metadatas"])
            existing_ids = set(existing.get("ids", []))
            expected_ids = set(self.by_id)
            if metadata.get("source_signature") == signature and existing_ids == expected_ids:
                return collection
            self.client.delete_collection(config.COLLECTION_NAME)

        collection = self.client.create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "source_signature": signature},
        )
        self._index_chunks(collection)
        return collection

    @staticmethod
    def _chroma_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
        metadata = dict(chunk.get("metadata") or {})
        metadata.update({
            "doc_id": str(chunk["doc_id"]),
            "title": str(chunk["title"]),
            "chunk_index": int(chunk.get("chunk_index", 0)),
        })

        clean = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                clean[str(key)] = value
            else:
                clean[str(key)] = str(value)
        return clean

    def _index_chunks(self, collection) -> None:
        batch_size = 256
        for start in range(0, len(self.chunks), batch_size):
            batch = self.chunks[start : start + batch_size]
            vectors = self.embedder.embed_documents(chunk["embed_text"] for chunk in batch)
            collection.add(
                ids=[chunk["chunk_id"] for chunk in batch],
                documents=[chunk["text"] for chunk in batch],
                metadatas=[self._chroma_metadata(chunk) for chunk in batch],
                embeddings=vectors,
            )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            raise ValueError("The search query cannot be empty.")

        limit = top_k or config.TOP_K
        search_mode = (mode or config.SEARCH_MODE).casefold()
        if limit < 1:
            raise ValueError("top_k must be at least 1.")
        if search_mode not in {"vector", "hybrid"}:
            raise ValueError("mode must be either 'vector' or 'hybrid'.")

        candidate_count = min(len(self.chunks), max(limit, config.CANDIDATES))
        vector_results = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=candidate_count,
            include=["documents", "metadatas", "distances"],
        )

        vector_ids = vector_results["ids"][0]
        distances = vector_results["distances"][0]
        vector_scores = {
            chunk_id: max(-1.0, min(1.0, 1.0 - float(distance)))
            for chunk_id, distance in zip(vector_ids, distances)
        }

        if search_mode == "vector":
            ranked_ids = vector_ids[:limit]
            fused_scores = {}
        else:
            keyword_scores = self.bm25.get_scores(tokenize(query))
            keyword_order = sorted(
                range(len(self.chunks)),
                key=lambda index: keyword_scores[index],
                reverse=True,
            )
            keyword_ids = [
                self.chunks[index]["chunk_id"]
                for index in keyword_order[:candidate_count]
                if keyword_scores[index] > 0
            ]
            fused_scores = reciprocal_rank_fusion(
                [vector_ids, keyword_ids], constant=config.RRF_C
            )
            ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:limit]

        hits = []
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            hit = dict(self.by_id[chunk_id])
            hit.update({
                "rank": rank,
                "score": vector_scores.get(chunk_id, 0.0),
                "vector_score": vector_scores.get(chunk_id, 0.0),
                "rrf_score": fused_scores.get(chunk_id, 0.0),
                "retrieval_mode": search_mode,
            })
            hits.append(hit)

        return hits

    def search_documents(
        self,
        query: str,
        top_k: int | None = None,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        hits = self.search(query, top_k=top_k, mode=mode)
        documents: dict[str, dict[str, Any]] = {}

        for hit in hits:
            doc_id = hit["doc_id"]
            if doc_id not in documents:
                documents[doc_id] = {
                    "doc_id": doc_id,
                    "title": hit["title"],
                    "score": hit["score"],
                    "rrf_score": hit["rrf_score"],
                    "metadata": dict(hit.get("metadata") or {}),
                    "passages": [],
                }
            documents[doc_id]["passages"].append({
                "chunk_id": hit["chunk_id"],
                "text": hit["text"],
                "score": hit["score"],
                "rank": hit["rank"],
            })
            documents[doc_id]["score"] = max(documents[doc_id]["score"], hit["score"])
            documents[doc_id]["rrf_score"] = max(
                documents[doc_id]["rrf_score"], hit["rrf_score"]
            )

        return sorted(
            documents.values(),
            key=lambda item: (item["rrf_score"], item["score"]),
            reverse=True,
        )

    def get_chunks_for_document(self, doc_id: str) -> list[dict[str, Any]]:
        return [
            dict(chunk)
            for chunk in self.chunks
            if chunk["doc_id"] == doc_id
        ]
