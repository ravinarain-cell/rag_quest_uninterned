"""Bi-encoder embedding providers: BAAI/bge-m3 (FP16 CUDA + 4GB VRAM swap) and deterministic fallback."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import ModelConfig


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def get_gpu_memory_mb() -> dict[str, float]:
    """Return current and peak PyTorch CUDA memory consumption in MB."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
                "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            }
    except Exception:
        pass
    return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}


class BaseEmbedder(ABC):
    """Abstract interface for dense text embedding models."""

    dimension: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, dimension)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalized float32 embedding of shape (dimension,)."""

    def release_vram(self) -> None:
        """Optional hook to move model off GPU VRAM."""


class BgeM3Embedder(BaseEmbedder):
    """Self-hosted BAAI/bge-m3 (1024-d) using FP16 CUDA with explicit VRAM lifecycle control."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 16,
        use_fp16: bool = True,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.dimension = 1024
        self.batch_size = batch_size
        self.target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.active_device = self.target_device

        model_kwargs = {}
        if self.target_device.startswith("cuda") and use_fp16:
            model_kwargs["torch_dtype"] = torch.float16

        self.model = SentenceTransformer(
            model_name,
            device=self.target_device,
            model_kwargs=model_kwargs if model_kwargs else None,
        )

    def ensure_device(self) -> None:
        if self.active_device != self.target_device:
            self.model.to(self.target_device)
            self.active_device = self.target_device

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.ensure_device()
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self.ensure_device()
        vec = self.model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return np.asarray(vec, dtype=np.float32)

    def release_vram(self) -> None:
        """Offload model weights to CPU and clear CUDA cache for 4 GB VRAM safety."""
        try:
            import torch

            if self.active_device.startswith("cuda"):
                self.model.to("cpu")
                self.active_device = "cpu"
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass


class HashingFallbackEmbedder(BaseEmbedder):
    """Zero-dependency deterministic 1024-d sparse-hash dense embedder for fast offline unit tests."""

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension
        self.vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            ngram_range=(1, 2),
            norm="l2",
        )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = self.vectorizer.transform(list(texts)).toarray().astype(np.float32)
        return _l2_normalize(mat)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([query])[0]


def create_embedder(config: ModelConfig) -> BaseEmbedder:
    """Factory creating the configured embedding provider."""
    if config.embedding_provider == "bge-m3":
        return BgeM3Embedder(
            model_name=config.embedding_model,
            batch_size=config.embed_batch_size,
            use_fp16=config.use_fp16,
        )
    return HashingFallbackEmbedder(dimension=config.embedding_dim)
