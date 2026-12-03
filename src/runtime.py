"""Runtime assembly for ingestion, indexing, and serving the MWI Investigation Platform."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.agent.planner import AgenticInvestigationPlanner
from src.agent.tools import InvestigationToolkit
from src.config import PlatformConfig, load_environment
from src.entities.resolver import EntityResolver
from src.guardrails.verifier import AuditLogger, GuardrailVerifier
from src.indexing.chunker import build_multi_granularity_chunks
from src.indexing.store import HybridInvestigationStore
from src.ingestion.pipeline import IngestionBundle, run_multi_source_ingestion
from src.investigation.synthesizer import InvestigationService
from src.retrieval.embedder import BaseEmbedder, create_embedder, get_gpu_memory_mb
from src.retrieval.llm_client import BaseLLMClient, create_llm_client
from src.retrieval.reranker import BaseReranker, HybridRetriever, create_reranker
from src.schemas import EntityEdge, EntityRecord
from src.structured.sql_engine import StructuredSQLEngine


@dataclass
class PlatformRuntime:
    """Container holding initialized store, SQL engine, entity graph, retriever, toolkit, and service."""

    config: PlatformConfig
    store: HybridInvestigationStore
    sql_engine: StructuredSQLEngine
    entity_resolver: EntityResolver
    embedder: BaseEmbedder
    reranker: BaseReranker
    retriever: HybridRetriever
    llm: BaseLLMClient
    toolkit: InvestigationToolkit
    planner: AgenticInvestigationPlanner
    verifier: GuardrailVerifier
    service: InvestigationService


def build_and_persist_index(config: PlatformConfig) -> dict:
    """Run full multi-source ingestion, entity resolution, analytical DB creation, chunking, and BGE-M3 embedding."""
    load_environment()
    bundle: IngestionBundle = run_multi_source_ingestion(config)

    resolver = EntityResolver()
    resolver.build_from_ingestion(bundle, artifacts_dir=config.artifacts_dir)

    analytical_db_path = Path(config.artifacts_dir) / "analytical_mwi.db"
    sql_engine = StructuredSQLEngine(
        db_path=analytical_db_path,
        timeout_seconds=config.security.sql_timeout_seconds,
        max_rows=config.security.sql_max_rows,
    )
    sql_engine.build_analytical_db(
        source_sqlite_path=Path(config.dataset_dir) / "database" / "mwi_enterprise.db",
        parsed_logs=bundle.parsed_logs,
    )

    chunks = build_multi_granularity_chunks(bundle, config.chunking)
    embedder = create_embedder(config.models)
    embeddings = embedder.embed_documents([c.text for c in chunks])
    vram_stats = get_gpu_memory_mb()
    embedder.release_vram()

    store = HybridInvestigationStore(config.artifacts_dir)
    store.set_corpus(
        records=bundle.all_evidence_records,
        chunks=chunks,
        embeddings=embeddings,
        email_threads=bundle.email_threads,
        slack_threads=bundle.slack_threads,
        slack_channels=bundle.slack_channels,
        slack_users=bundle.slack_users,
        model_name=config.models.embedding_model,
    )

    return {
        "evidence_records": len(bundle.all_evidence_records),
        "chunks": len(chunks),
        "embedding_shape": list(embeddings.shape),
        "entities": len(resolver.entities),
        "entity_edges": len(resolver.edges),
        "vram_after_embed": vram_stats,
    }


def _load_entity_resolver(artifacts_dir: Path) -> EntityResolver:
    resolver = EntityResolver()
    ent_dir = Path(artifacts_dir) / "entities"
    entities_path = ent_dir / "entities.jsonl"
    edges_path = ent_dir / "edges.jsonl"
    if entities_path.exists():
        with entities_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    resolver._register_entity(EntityRecord.model_validate_json(line))
    if edges_path.exists():
        with edges_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    resolver._add_edge(EntityEdge.model_validate_json(line))
    return resolver


def load_runtime(config: PlatformConfig | None = None) -> PlatformRuntime:
    """Load persisted artifacts and initialize online retrieval, SQL, planner, and FastAPI service."""
    load_environment()
    cfg = config or PlatformConfig()

    store = HybridInvestigationStore(cfg.artifacts_dir)
    store.load()

    resolver = _load_entity_resolver(cfg.artifacts_dir)
    # Rebuild record links for loaded records
    for rec in store.records:
        for ent in rec.entities:
            canon = resolver.alias_index.get(ent.lower(), ent)
            resolver._link_citation(canon, rec.citation)

    sql_engine = StructuredSQLEngine(
        db_path=Path(cfg.artifacts_dir) / "analytical_mwi.db",
        timeout_seconds=cfg.security.sql_timeout_seconds,
        max_rows=cfg.security.sql_max_rows,
    )

    embedder = create_embedder(cfg.models)
    if cfg.models.swap_gpu_models:
        embedder.release_vram()
    reranker = create_reranker(cfg.models)
    if cfg.models.swap_gpu_models:
        reranker.release_vram()

    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        reranker=reranker,
        config=cfg.retrieval,
        swap_gpu_models=cfg.models.swap_gpu_models,
    )
    llm = create_llm_client(cfg.models.llm_provider, cfg.models.llm_model)
    toolkit = InvestigationToolkit(
        store=store,
        retriever=retriever,
        sql_engine=sql_engine,
        entity_resolver=resolver,
        llm=llm,
    )
    planner = AgenticInvestigationPlanner(toolkit=toolkit, llm=llm, max_iterations=2)
    verifier = GuardrailVerifier(store=store, analytical_db_path=sql_engine.db_path)
    audit_logger = AuditLogger(Path(cfg.artifacts_dir) / cfg.security.audit_log_filename)
    service = InvestigationService(
        planner=planner,
        verifier=verifier,
        llm=llm,
        audit_logger=audit_logger,
        temperature=cfg.models.synthesis_temperature,
    )
    return PlatformRuntime(
        config=cfg,
        store=store,
        sql_engine=sql_engine,
        entity_resolver=resolver,
        embedder=embedder,
        reranker=reranker,
        retriever=retriever,
        llm=llm,
        toolkit=toolkit,
        planner=planner,
        verifier=verifier,
        service=service,
    )
