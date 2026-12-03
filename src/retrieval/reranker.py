"""Cross-encoder reranking (BAAI/bge-reranker-v2-m3) and source-aware HybridRetriever."""

from __future__ import annotations

import gc
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Literal, Sequence

from src.config import ModelConfig, RetrievalConfig
from src.indexing.store import HybridInvestigationStore
from src.retrieval.embedder import BaseEmbedder
from src.schemas import RetrievedChunk, SourceType


class BaseReranker(ABC):
    """Abstract cross-encoder reranker interface."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Score (query, candidate.text) pairs and return top_k sorted descending."""

    def release_vram(self) -> None:
        """Optional hook to offload weights from CUDA VRAM."""


class BgeReranker(BaseReranker):
    """Self-hosted BAAI/bge-reranker-v2-m3 using FP16 CUDA with explicit 4 GB VRAM swap control."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        batch_size: int = 8,
        use_fp16: bool = True,
        max_length: int = 512,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self.target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.active_device = self.target_device

        model_kwargs = {}
        if self.target_device.startswith("cuda") and use_fp16:
            model_kwargs["torch_dtype"] = torch.float16

        self.model = CrossEncoder(
            model_name,
            device=self.target_device,
            max_length=max_length,
            model_kwargs=model_kwargs if model_kwargs else None,
        )

    def ensure_device(self) -> None:
        if self.active_device != self.target_device:
            self.model.model.to(self.target_device)
            self.active_device = self.target_device

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        self.ensure_device()
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        ranked = [
            cand.model_copy(update={"rerank_score": float(score)})
            for cand, score in zip(candidates, scores)
        ]
        ranked.sort(key=lambda c: -(c.rerank_score or 0.0))
        return ranked[:top_k]

    def release_vram(self) -> None:
        try:
            import torch

            if self.active_device.startswith("cuda"):
                self.model.model.to("cpu")
                self.active_device = "cpu"
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass


class PassthroughReranker(BaseReranker):
    """Lightweight lexical + RRF fallback reranker for fast offline tests & ablations."""

    _TOK = re.compile(r"[a-z0-9]+")

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        q_terms = set(self._TOK.findall(query.lower()))
        scored: list[RetrievedChunk] = []
        for c in candidates:
            c_terms = set(self._TOK.findall(c.text.lower()))
            overlap = len(q_terms & c_terms) / max(1, len(q_terms))
            score = c.rrf_score * 10.0 + 0.5 * overlap
            scored.append(c.model_copy(update={"rerank_score": float(score)}))
        scored.sort(key=lambda x: -(x.rerank_score or 0.0))
        return scored[:top_k]


def create_reranker(config: ModelConfig) -> BaseReranker:
    """Factory creating the configured reranker."""
    if config.reranker_provider == "bge-reranker-v2-m3":
        return BgeReranker(
            model_name=config.reranker_model,
            batch_size=config.rerank_batch_size,
            use_fp16=config.use_fp16,
            max_length=config.rerank_max_length,
        )
    return PassthroughReranker()


def deduplicate_chunks(
    chunks: Sequence[RetrievedChunk],
    top_k: int,
    max_chunks_per_document: int = 3,
) -> list[RetrievedChunk]:
    """Source-aware & document-aware deduplication preserving primary evidence (including SQL/Log events)."""
    # Only secondary wrapper summaries are deprioritized; incident_summary and log_event_summary ARE primary records.
    secondary_summaries = {"doc_summary", "email_thread_summary", "slack_thread_summary", "log_window"}
    primary = [c for c in chunks if c.granularity not in secondary_summaries]
    summaries = [c for c in chunks if c.granularity in secondary_summaries]

    selected: list[RetrievedChunk] = []
    seen_records: set[str] = set()
    doc_counts: Counter[str] = Counter()

    for c in [*primary, *summaries]:
        if c.record_id in seen_records:
            continue
        if c.source_type == "document" and doc_counts[c.source_name] >= max_chunks_per_document:
            continue
        seen_records.add(c.record_id)
        if c.source_type == "document":
            doc_counts[c.source_name] += 1
        selected.append(c)
        if len(selected) >= top_k:
            break
    return selected


class HybridRetriever:
    """Configurable two-stage retriever supporting RRF k=60, cross-encoder reranking, and 4 GB VRAM swap."""

    def __init__(
        self,
        store: HybridInvestigationStore,
        embedder: BaseEmbedder,
        reranker: BaseReranker | None = None,
        config: RetrievalConfig | None = None,
        swap_gpu_models: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()
        self.swap_gpu_models = swap_gpu_models

    def retrieve(
        self,
        query: str,
        mode: Literal["bm25_only", "dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
        top_k: int | None = None,
        user_scopes: Sequence[str] | None = None,
        source_types: Sequence[SourceType] | None = None,
        granularities: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Return (stage1_candidates, final_reranked_or_deduped_chunks)."""
        final_k = top_k or self.config.rerank_top_k

        qvec = None
        if mode in ("dense_only", "hybrid", "hybrid_rerank"):
            if self.swap_gpu_models and self.reranker is not None:
                self.reranker.release_vram()
            qvec = self.embedder.embed_query(query).tolist()
            if self.swap_gpu_models and mode == "hybrid_rerank":
                self.embedder.release_vram()

        store_mode: Literal["hybrid", "dense_only", "bm25_only"] = (
            "hybrid" if mode in ("hybrid", "hybrid_rerank") else mode
        )
        candidates = self.store.search(
            query_text=query,
            query_vector=qvec,
            mode=store_mode,
            vector_top_k=self.config.vector_top_k,
            keyword_top_k=self.config.keyword_top_k,
            fused_top_k=self.config.fused_top_k,
            rrf_k=self.config.rrf_k,
            user_scopes=user_scopes,
            source_types=source_types,
            granularities=granularities,
            entities=entities,
            time_start=time_start,
            time_end=time_end,
        )

        if mode == "hybrid_rerank" and self.reranker is not None and candidates:
            reranked_raw = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=len(candidates),
            )
            if self.swap_gpu_models:
                self.reranker.release_vram()
            # Fuse cross-encoder rank with Stage-1 Hybrid RRF rank so exact-ID/log hits aren't drowned by verbose docs
            rrf_rank_map = {c.chunk_id: idx for idx, c in enumerate(candidates, start=1)}
            fused_rerank: list[RetrievedChunk] = []
            for rr_rank, c in enumerate(reranked_raw, start=1):
                s1_rank = rrf_rank_map.get(c.chunk_id, len(candidates))
                combined = (0.62 / (20.0 + rr_rank)) + (0.38 / (20.0 + s1_rank))
                fused_rerank.append(c.model_copy(update={"rerank_score": float(combined)}))
            fused_rerank.sort(key=lambda c: -(c.rerank_score or 0.0))
            reranked_pool = fused_rerank
        else:
            reranked_pool = list(candidates)

        if self.config.dedup_by_source_item:
            final = deduplicate_chunks(
                reranked_pool,
                top_k=final_k,
                max_chunks_per_document=self.config.max_chunks_per_document,
            )
        else:
            final = reranked_pool[:final_k]

        return candidates, final
