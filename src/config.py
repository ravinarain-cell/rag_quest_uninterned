"""Configuration for the MWI Enterprise Investigation RAG Platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "mwi_dataset-main"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_environment() -> None:
    """Load .env from project root (and fallback sibling project .env if key unset)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    local_env = PROJECT_ROOT / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)
    if not os.environ.get("GEMINI_API_KEY"):
        sibling_env = PROJECT_ROOT.parent / "ai powered email system" / ".env"
        if sibling_env.exists():
            load_dotenv(sibling_env, override=False)


class ChunkingConfig(BaseModel):
    """Token-aware chunking parameters (300-500 tokens with 50-token overlap)."""

    min_tokens: int = Field(default=300, ge=50)
    max_tokens: int = Field(default=480, ge=100)
    overlap_tokens: int = Field(default=50, ge=0)
    include_metadata_prefix: bool = True


class RetrievalConfig(BaseModel):
    """Hybrid semantic + lexical RRF and cross-encoder reranking parameters."""

    rrf_k: int = Field(default=60, ge=1)
    vector_top_k: int = Field(default=80, ge=1)
    keyword_top_k: int = Field(default=80, ge=1)
    fused_top_k: int = Field(default=45, ge=1)
    rerank_top_k: int = Field(default=12, ge=1)
    dedup_by_source_item: bool = True
    max_chunks_per_document: int = Field(default=2, ge=1)


class ModelConfig(BaseModel):
    """Model provider configuration optimized for 4 GB RTX 3050 GPU + Gemini API."""

    embedding_provider: Literal["bge-m3", "hashing-fallback"] = "bge-m3"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embed_batch_size: int = 16

    reranker_provider: Literal["bge-reranker-v2-m3", "passthrough"] = "bge-reranker-v2-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_batch_size: int = 8
    rerank_max_length: int = 512

    use_fp16: bool = True
    swap_gpu_models: bool = False  # Both FP16 models fit in ~2.17 GB on 4 GB VRAM; release_vram() available if needed

    llm_provider: Literal["gemini", "mock"] = "gemini"
    llm_model: str = "gemini-3.8-flash"
    planner_temperature: float = 0.0
    synthesis_temperature: float = 0.1


class SecurityConfig(BaseModel):
    """Access control, SQL execution safety, and audit logging settings."""

    sql_timeout_seconds: float = 3.0
    sql_max_rows: int = 200
    enforce_rbac: bool = True
    audit_log_filename: str = "investigation_audit.jsonl"


class PlatformConfig(BaseModel):
    """Top-level platform configuration."""

    dataset_dir: Path = DEFAULT_DATASET_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    database_url: str | None = Field(default_factory=lambda: os.environ.get("DATABASE_URL"))
