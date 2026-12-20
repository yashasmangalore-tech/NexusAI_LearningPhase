"""Text embeddings backed by the user's existing PyTorch installation."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import config


class TextEmbedder:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = self._resolve_device(device or config.EMBEDDING_DEVICE)
        self.batch_size = batch_size or config.EMBEDDING_BATCH_SIZE
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.dimension = self.model.get_sentence_embedding_dimension()

        if not self.dimension:
            raise RuntimeError("The embedding model did not report an embedding dimension.")

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"

        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for text embeddings, but PyTorch cannot access a CUDA device. "
                "Set EMBEDDING_DEVICE=auto or EMBEDDING_DEVICE=cpu in the environment."
            )

        return requested

    def encode(self, texts: Iterable[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            items = [texts]
        else:
            items = [str(text) for text in texts]

        if not items:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            items,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=config.NORMALIZE_EMBEDDINGS,
            show_progress_bar=len(items) > self.batch_size,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape != (len(items), self.dimension):
            raise RuntimeError(
                f"Unexpected embedding shape {vectors.shape}; expected "
                f"({len(items)}, {self.dimension})."
            )
        if not np.isfinite(vectors).all():
            raise RuntimeError("The embedding model returned non-finite values.")

        return vectors

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("The search query cannot be empty.")
        return self.encode([query])[0].tolist()

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return self.encode(texts).tolist()

    def device_summary(self) -> dict[str, str | bool]:
        return {
            "device": self.device,
            "model": self.model_name,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "Not available",
            "torch_version": torch.__version__,
        }
