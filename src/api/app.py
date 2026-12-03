"""FastAPI Enterprise Investigation Backend (/query, /investigate, /search, /timeline, /entities/{id}, /evidence, /health, /docs)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import PlatformConfig
from src.guardrails.verifier import resolve_user_acl_scopes
from src.retrieval.embedder import get_gpu_memory_mb
from src.runtime import PlatformRuntime, load_runtime
from src.schemas import InvestigationResponse, SourceType

STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    user_role: str = Field(default="investigator")
    user_id: str | None = None


def create_app(runtime: PlatformRuntime | None = None, config: PlatformConfig | None = None) -> FastAPI:
    app = FastAPI(
        title="MWI Enterprise Investigation Platform",
        description="Multi-source RAG, SQL, Entity Graph, and Verification API for RAG-Quest 2026.",
        version="1.0.0",
    )
    state: dict[str, PlatformRuntime | None] = {"rt": runtime}

    def get_rt() -> PlatformRuntime:
        if state["rt"] is None:
            state["rt"] = load_runtime(config)
        return state["rt"]

    @app.get("/", include_in_schema=False)
    def console() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt = get_rt()
        return {
            "status": "ok",
            "records_loaded": len(rt.store.records),
            "chunks_indexed": len(rt.store.chunks),
            "entities_indexed": len(rt.entity_resolver.entities),
            "analytical_db_exists": rt.sql_engine.db_path.exists(),
            "embedding_model": rt.config.models.embedding_model,
            "reranker_model": rt.config.models.reranker_model,
            "gpu_memory_mb": get_gpu_memory_mb(),
        }

    @app.post("/query", response_model=InvestigationResponse)
    def query_endpoint(req: QueryRequest) -> InvestigationResponse:
        rt = get_rt()
        return rt.service.investigate(
            question=req.query,
            user_role=req.user_role,
            user_id=req.user_id,
            endpoint="/query",
        )

    @app.post("/investigate", response_model=InvestigationResponse)
    def investigate_endpoint(req: QueryRequest) -> InvestigationResponse:
        rt = get_rt()
        return rt.service.investigate(
            question=req.query,
            user_role=req.user_role,
            user_id=req.user_id,
            endpoint="/investigate",
        )

    @app.get("/search")
    def search_endpoint(
        q: str = Query(..., min_length=1),
        mode: Literal["bm25_only", "dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
        source_type: SourceType | None = None,
        top_k: int = Query(default=10, ge=1, le=50),
        time_start: str | None = None,
        time_end: str | None = None,
        user_role: str = "investigator",
        user_id: str | None = None,
    ) -> dict[str, Any]:
        rt = get_rt()
        scopes = resolve_user_acl_scopes(user_role=user_role, user_id=user_id)
        with rt.toolkit._gpu_lock:
            candidates, final = rt.retriever.retrieve(
                query=q,
                mode=mode,
                top_k=top_k,
                user_scopes=scopes,
                source_types=[source_type] if source_type else None,
                time_start=time_start,
                time_end=time_end,
            )
        return {
            "query": q,
            "mode": mode,
            "stage1_count": len(candidates),
            "returned_count": len(final),
            "results": [
                {
                    "citation": c.citation,
                    "source_type": c.source_type,
                    "granularity": c.granularity,
                    "source_name": c.source_name,
                    "timestamp_utc": c.timestamp_utc.isoformat() if c.timestamp_utc else None,
                    "vector_rank": c.vector_rank,
                    "keyword_rank": c.keyword_rank,
                    "rrf_score": round(c.rrf_score, 5),
                    "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
                    "entities": c.entities,
                    "text": c.text,
                }
                for c in final
            ],
        }

    @app.get("/timeline")
    def timeline_endpoint(
        entity_id: str | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        limit: int = Query(default=60, ge=1, le=200),
        user_role: str = "investigator",
        user_id: str | None = None,
    ) -> dict[str, Any]:
        rt = get_rt()
        scopes = resolve_user_acl_scopes(user_role=user_role, user_id=user_id)
        return rt.toolkit.timeline_builder(
            entity_ids=[entity_id] if entity_id else None,
            time_start=time_start,
            time_end=time_end,
            user_scopes=scopes,
            limit=limit,
        )

    @app.get("/entities/{entity_id}")
    def entity_endpoint(entity_id: str) -> dict[str, Any]:
        rt = get_rt()
        res = rt.toolkit.entity_lookup(entity_id)
        if not res["found"]:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found.")
        return res

    @app.get("/evidence")
    def evidence_endpoint(
        citation: str | None = None,
        record_id: str | None = None,
    ) -> dict[str, Any]:
        rt = get_rt()
        if record_id and record_id in rt.store.record_by_id:
            return rt.store.record_by_id[record_id].model_dump()
        if citation:
            cit = citation.strip()
            if cit in rt.store.records_by_citation:
                return rt.store.records_by_citation[cit].model_dump()
            # Direct lookup for any of the 48,000 log lines by [LOG: file:line]
            if cit.startswith("[LOG: ") and cit.endswith("]") and ":" in cit[6:-1]:
                fname, line_s = cit[6:-1].rsplit(":", 1)
                tmap = {
                    "cloud_acl_audit.json": "log_cloud_acl_audit",
                    "auth_access.log": "log_auth_access",
                    "moderation_audit.log": "log_moderation_audit",
                    "rtmp_ingest.log": "log_rtmp_ingest",
                    "gifting_events.csv": "log_gifting_events",
                    "payment_gateway.csv": "log_payment_gateway",
                }
                tbl = tmap.get(fname.strip())
                if tbl and line_s.strip().isdigit() and rt.sql_engine.db_path.exists():
                    conn = sqlite3.connect(f"file:{rt.sql_engine.db_path}?mode=ro", uri=True)
                    conn.row_factory = sqlite3.Row
                    try:
                        row = conn.execute(f"SELECT * FROM {tbl} WHERE line_number = ?", (int(line_s.strip()),)).fetchone()
                        if row:
                            return {"citation": cit, "source_type": "log", "raw_payload": dict(row)}
                    finally:
                        conn.close()
        raise HTTPException(status_code=404, detail="Evidence record not found.")

    return app


app = create_app()
