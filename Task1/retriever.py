"""
Retriever(chunks) builds two indexes over the SAME chunks:
  * a ChromaDB collection of embeddings (semantic search, the required part)
  * a BM25 keyword index (used only for hybrid search, the optional part)

search(query, k, mode):
  mode="vector"  -> cosine similarity on embeddings
  mode="hybrid"  -> vector ranking + BM25 ranking, merged with Reciprocal Rank Fusion
Every hit carries its metadata plus 'score' (cosine similarity to the query) and 'rank'.
"""

import re
import uuid

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "at",
    "for", "and", "or", "if", "it", "its", "do", "does", "did", "what", "which", "who", "how",
    "when", "where", "why", "can", "will", "by", "with", "as", "that", "this", "from", "has",
    "have", "had", "about", "their", "they", "them", "there", "these", "those",
}

_embedder = None
_client = None


def embed(texts):
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBED_MODEL)
    return _embedder.encode(texts, normalize_embeddings=True).tolist()


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def rrf_fuse(rankings, c=config.RRF_C):
    """Reciprocal Rank Fusion: score = sum of 1 / (c + rank) over every list a chunk appears in.
    Returns chunk IDs, best first."""
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


class Retriever:
    def __init__(self, chunks):
        global _client
        if _client is None:
            _client = chromadb.Client()

        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.ids = [c["chunk_id"] for c in chunks]

        # Vector store: embeddings + the original text + metadata
        # (a unique name lets several retrievers exist at once, which evaluate.py needs)
        self.collection = _client.create_collection(
            name="c_" + uuid.uuid4().hex, metadata={"hnsw:space": "cosine"}
        )
        self.collection.add(
            ids=self.ids,
            documents=[c["text"] for c in chunks],
            embeddings=embed([c["embed_text"] for c in chunks]),
            metadatas=[{
                "doc_id": c["doc_id"], "title": c["title"], "date": c["date"],
                "chunk_index": c["chunk_index"], "urls": " | ".join(c["urls"]),
            } for c in chunks],
        )

        # Keyword index over the same chunks
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])

    def _vector_ranking(self, query):
        """All chunks as (chunk_id, cosine similarity), best first.
        The corpus is small, so asking Chroma for every chunk is fine and gives
        a similarity for any chunk (hybrid search needs that)."""
        result = self.collection.query(query_embeddings=embed([query]), n_results=len(self.ids))
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]

    def _keyword_ranking(self, query):
        """Chunk IDs that share at least one word with the query, best BM25 score first."""
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.ids)), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in order if scores[i] > 0]

    def search(self, query, k=None, mode=None):
        k = k or config.TOP_K
        mode = mode or config.SEARCH_MODE
        vector = self._vector_ranking(query)
        similarity = dict(vector)

        if mode == "vector":
            order = [cid for cid, _ in vector][:k]
        elif mode == "hybrid":
            vector_ids = [cid for cid, _ in vector][:config.CANDIDATES]
            keyword_ids = self._keyword_ranking(query)[:config.CANDIDATES]
            order = rrf_fuse([vector_ids, keyword_ids])[:k]
        else:
            raise ValueError("mode must be 'vector' or 'hybrid'")

        hits = []
        for rank, cid in enumerate(order, start=1):
            hit = dict(self.by_id[cid])
            hit["score"] = similarity[cid]
            hit["rank"] = rank
            hits.append(hit)
        return hits


def evidence_strength(hits):
    top = max((h["score"] for h in hits), default=0.0)
    if top >= config.STRONG_AT:
        return "Strong", top
    if top >= config.MODERATE_AT:
        return "Moderate", top
    return "Weak", top
