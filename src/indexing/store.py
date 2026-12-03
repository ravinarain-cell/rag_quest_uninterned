"""Hybrid vector + BM25 storage backend with Reciprocal Rank Fusion (k=60), metadata filtering, and RBAC."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.ingestion.normalizer import parse_utc_timestamp
from src.schemas import EvidenceRecord, IndexChunk, RetrievedChunk, SourceType

_BM25_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_BM25_PART_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize_bm25(text: str) -> list[str]:
    """Emit both compound identifiers (inc-2026-019) and split sub-tokens (inc, 2026, 019)."""
    low = text.lower()
    compounds = _BM25_COMPOUND_RE.findall(low)
    parts = _BM25_PART_RE.findall(low)
    # Keep all parts plus any compound tokens containing separators so exact IDs get extra boost
    extra_compounds = [c for c in compounds if any(sep in c for sep in ("-", "_", "."))]
    return [*parts, *extra_compounds]


class HybridInvestigationStore:
    """Disk-backed hybrid retrieval store (1024-d cosine + BM25 + RRF k=60 + source/time/ACL filtering)."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.index_dir = self.artifacts_dir / "index"
        self.ingested_dir = self.artifacts_dir / "ingested"
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.records: list[EvidenceRecord] = []
        self.record_by_id: dict[str, EvidenceRecord] = {}
        self.records_by_citation: dict[str, EvidenceRecord] = {}
        self.chunks: list[IndexChunk] = []
        self.embeddings: np.ndarray = np.zeros((0, 1024), dtype=np.float32)

        self.email_threads: dict[str, list[dict[str, Any]]] = {}
        self.slack_threads: dict[str, list[dict[str, Any]]] = {}
        self.slack_channels: dict[str, dict[str, Any]] = {}
        self.slack_users: dict[str, dict[str, Any]] = {}

        self._bm25: BM25Okapi | None = None
        self._chunk_tokens: list[list[str]] = []

    def set_corpus(
        self,
        records: Sequence[EvidenceRecord],
        chunks: Sequence[IndexChunk],
        embeddings: np.ndarray,
        email_threads: dict[str, list[dict[str, Any]]] | None = None,
        slack_threads: dict[str, list[dict[str, Any]]] | None = None,
        slack_channels: dict[str, dict[str, Any]] | None = None,
        slack_users: dict[str, dict[str, Any]] | None = None,
        model_name: str = "BAAI/bge-m3",
    ) -> None:
        self.records = list(records)
        self.record_by_id = {r.record_id: r for r in self.records}
        self.records_by_citation = {r.citation: r for r in self.records}
        self.chunks = list(chunks)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if email_threads is not None:
            self.email_threads = email_threads
        if slack_threads is not None:
            self.slack_threads = slack_threads
        if slack_channels is not None:
            self.slack_channels = slack_channels
        if slack_users is not None:
            self.slack_users = slack_users

        self._rebuild_bm25()
        self.save_index(model_name=model_name)

    def save_index(self, model_name: str = "BAAI/bge-m3") -> None:
        with (self.index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")
        np.save(self.index_dir / "chunk_embeddings.npy", self.embeddings)
        meta = {
            "model_name": model_name,
            "num_chunks": len(self.chunks),
            "dimension": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 and len(self.embeddings) else 0,
            "granularity_counts": self._count_granularities(),
        }
        (self.index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _count_granularities(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.granularity] = counts.get(c.granularity, 0) + 1
        return counts

    def load(self) -> None:
        """Load persisted evidence records, threads, chunks, and embeddings from disk."""
        ev_path = self.ingested_dir / "evidence_records.jsonl"
        if ev_path.exists():
            self.records = []
            with ev_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(EvidenceRecord.model_validate_json(line))
            self.record_by_id = {r.record_id: r for r in self.records}
            self.records_by_citation = {r.citation: r for r in self.records}

        for name, attr in [
            ("email_threads.json", "email_threads"),
            ("slack_threads.json", "slack_threads"),
            ("slack_channels.json", "slack_channels"),
            ("slack_users.json", "slack_users"),
        ]:
            p = self.ingested_dir / name
            if p.exists():
                setattr(self, attr, json.loads(p.read_text(encoding="utf-8")))

        chunks_path = self.index_dir / "chunks.jsonl"
        if chunks_path.exists():
            self.chunks = []
            with chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.chunks.append(IndexChunk.model_validate_json(line))

        emb_path = self.index_dir / "chunk_embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path).astype(np.float32)

        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        self._chunk_tokens = [tokenize_bm25(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._chunk_tokens) if self._chunk_tokens else None

    def _passes_filters(
        self,
        chunk: IndexChunk,
        user_scopes: set[str] | None,
        source_types: set[SourceType] | None,
        granularities: set[str] | None,
        entities: set[str] | None,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> bool:
        if user_scopes is not None and "*" not in user_scopes:
            chunk_scopes = {s.lower() for s in chunk.acl_scopes}
            if "*" not in chunk_scopes and not (chunk_scopes & user_scopes):
                return False
        if source_types and chunk.source_type not in source_types:
            return False
        if granularities and chunk.granularity not in granularities:
            return False
        if entities:
            chunk_ents = {e.lower() for e in chunk.entities}
            if not (chunk_ents & entities):
                return False
        if time_start or time_end:
            ts = chunk.timestamp_utc
            if ts is not None:
                if time_start and ts < time_start:
                    return False
                if time_end and ts > time_end:
                    return False
        return True

    def search(
        self,
        query_text: str,
        query_vector: Sequence[float] | None = None,
        mode: Literal["hybrid", "dense_only", "bm25_only"] = "hybrid",
        vector_top_k: int = 40,
        keyword_top_k: int = 40,
        fused_top_k: int = 30,
        rrf_k: int = 60,
        user_scopes: Sequence[str] | None = None,
        source_types: Sequence[SourceType] | None = None,
        granularities: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        time_start: str | datetime | None = None,
        time_end: str | datetime | None = None,
    ) -> list[RetrievedChunk]:
        """Execute filtered dense, BM25, or Hybrid RRF search over multi-granularity chunks."""
        if not self.chunks:
            return []

        u_scopes = {s.strip().lower() for s in user_scopes} if user_scopes else None
        s_types = set(source_types) if source_types else None
        grans = set(granularities) if granularities else None
        ents = {e.strip().lower() for e in entities} if entities else None
        t_start = parse_utc_timestamp(time_start) if isinstance(time_start, str) else time_start
        t_end = parse_utc_timestamp(time_end) if isinstance(time_end, str) else time_end

        allowed = [
            idx
            for idx, c in enumerate(self.chunks)
            if self._passes_filters(c, u_scopes, s_types, grans, ents, t_start, t_end)
        ]
        if not allowed:
            return []

        vec_ranks: dict[int, int] = {}
        vec_scores: dict[int, float] = {}
        if mode in ("hybrid", "dense_only") and query_vector is not None and len(self.embeddings) == len(self.chunks):
            qvec = np.asarray(query_vector, dtype=np.float32)
            norm = float(np.linalg.norm(qvec))
            if norm > 0.0:
                qvec = qvec / norm
            cos = self.embeddings[allowed] @ qvec
            order = np.argsort(-cos)[:vector_top_k]
            for rank, pos in enumerate(order, start=1):
                c_idx = allowed[int(pos)]
                vec_ranks[c_idx] = rank
                vec_scores[c_idx] = float(cos[int(pos)])

        kw_ranks: dict[int, int] = {}
        kw_scores: dict[int, float] = {}
        if mode in ("hybrid", "bm25_only") and self._bm25 is not None:
            q_toks = tokenize_bm25(query_text)
            if q_toks:
                bm25_arr = self._bm25.get_scores(q_toks)
                hits = [(idx, float(bm25_arr[idx])) for idx in allowed if bm25_arr[idx] > 0.0]
                hits.sort(key=lambda x: -x[1])
                for rank, (idx, sc) in enumerate(hits[:keyword_top_k], start=1):
                    kw_ranks[idx] = rank
                    kw_scores[idx] = sc

        if mode == "dense_only":
            ordered = sorted(vec_ranks.keys(), key=lambda i: vec_ranks[i])[:fused_top_k]
            scores_map = {i: vec_scores[i] for i in ordered}
        elif mode == "bm25_only":
            ordered = sorted(kw_ranks.keys(), key=lambda i: kw_ranks[i])[:fused_top_k]
            scores_map = {i: kw_scores[i] for i in ordered}
        else:
            cand_ids = set(vec_ranks) | set(kw_ranks)
            fused: list[tuple[int, float]] = []
            for idx in cand_ids:
                vr = vec_ranks.get(idx)
                kr = kw_ranks.get(idx)
                rrf = (1.0 / (rrf_k + vr) if vr else 0.0) + (1.0 / (rrf_k + kr) if kr else 0.0)
                fused.append((idx, rrf))
            fused.sort(key=lambda x: -x[1])
            ordered = [idx for idx, _ in fused[:fused_top_k]]
            scores_map = {idx: sc for idx, sc in fused[:fused_top_k]}

        results: list[RetrievedChunk] = []
        for idx in ordered:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    record_id=c.record_id,
                    source_type=c.source_type,
                    granularity=c.granularity,
                    citation=c.citation,
                    source_name=c.source_name,
                    group_id=c.group_id,
                    timestamp_utc=c.timestamp_utc,
                    text=c.text,
                    raw_text=c.raw_text,
                    entities=c.entities,
                    metadata=c.metadata,
                    vector_score=vec_scores.get(idx),
                    bm25_score=kw_scores.get(idx),
                    vector_rank=vec_ranks.get(idx),
                    keyword_rank=kw_ranks.get(idx),
                    rrf_score=scores_map.get(idx, 0.0),
                )
            )
        return results
