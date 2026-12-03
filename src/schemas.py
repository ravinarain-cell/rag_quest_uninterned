"""Pydantic data contracts across ingestion, entity resolution, indexing, planning, ledger, and API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["document", "sqlite", "log", "email", "slack"]
GranularityType = Literal[
    "doc_section",
    "doc_summary",
    "email",
    "email_attachment",
    "email_thread_summary",
    "slack_message",
    "slack_thread_summary",
    "incident_summary",
    "log_window",
    "log_event_summary",
]


class EvidenceRecord(BaseModel):
    """Canonical normalized record retained alongside original source payload and exact citation."""

    record_id: str
    source_type: SourceType
    citation: str  # Exact README format: [DOC: ...], [SQL: ...], [LOG: ...], [EMAIL: ...], [SLACK: ...]
    source_name: str  # filename, table name, etc.
    primary_key: str | None = None
    page_number: int | None = None
    line_number: int | None = None
    timestamp_utc: datetime | None = None
    title: str = ""
    raw_text: str
    normalized_text: str
    entities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class IndexChunk(BaseModel):
    """Multi-granularity chunk stored in dense + BM25 hybrid retrieval index."""

    chunk_id: str
    record_id: str
    source_type: SourceType
    granularity: GranularityType
    citation: str
    source_name: str
    group_id: str  # document filename, thread_id, channel+thread_ts, or log window key
    chunk_index: int = 0
    timestamp_utc: datetime | None = None
    metadata_prefix: str
    raw_text: str
    text: str
    tsv_text: str
    token_count: int
    entities: list[str] = Field(default_factory=list)
    acl_scopes: list[str] = Field(default_factory=lambda: ["*"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk returned by hybrid search / reranking with provenance scores."""

    chunk_id: str
    record_id: str
    source_type: SourceType
    granularity: GranularityType
    citation: str
    source_name: str
    group_id: str
    timestamp_utc: datetime | None = None
    text: str
    raw_text: str
    entities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_score: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class EntityRecord(BaseModel):
    """Canonical entity node in the cross-source identity layer."""

    entity_id: str
    entity_type: Literal[
        "employee",
        "slack_user",
        "email_address",
        "creator",
        "agency",
        "transaction",
        "payout",
        "incident",
        "project",
        "dmca_strike",
        "fraud_override",
        "gateway_ref",
        "viewer",
        "ip_address",
        "s3_resource",
    ]
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    source_citations: list[str] = Field(default_factory=list)


class EntityEdge(BaseModel):
    """Directed relationship edge with deterministic vs inferred provenance and uncertainty."""

    source_id: str
    target_id: str
    relation: str
    match_type: Literal["deterministic", "alias", "inferred_correlation"]
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_note: str | None = None
    evidence_citations: list[str] = Field(default_factory=list)


ToolName = Literal[
    "semantic_search",
    "sql_query",
    "log_search",
    "email_thread_search",
    "slack_thread_search",
    "document_lookup",
    "entity_lookup",
    "timeline_builder",
    "policy_comparison",
]


class PlannedToolCall(BaseModel):
    """A single tool invocation inside a structured QueryPlan."""

    step_id: str
    tool: ToolName
    rationale: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    parallel_group: int = 0


class QueryPlan(BaseModel):
    """Pydantic-validated multi-hop investigation plan."""

    query_type: Literal[
        "factual_lookup",
        "sql_aggregation",
        "financial_reconciliation",
        "timeline_reconstruction",
        "policy_compliance",
        "incident_investigation",
        "multi_source_investigation",
        "unanswerable_or_out_of_scope",
    ]
    decomposed_subquestions: list[str] = Field(default_factory=list)
    target_entities: list[str] = Field(default_factory=list)
    time_range_start: str | None = None
    time_range_end: str | None = None
    steps: list[PlannedToolCall] = Field(default_factory=list)
    requires_multi_hop: bool = False


class ToolExecutionTrace(BaseModel):
    """Auditable trace of a single executed tool step."""

    step_id: str
    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error", "skipped"]
    latency_ms: float
    result_count: int = 0
    citations_found: list[str] = Field(default_factory=list)
    summary: str = ""
    error: str | None = None


class InvestigationLedgerEntry(BaseModel):
    """Structured investigation ledger item separating confirmed facts from hypotheses."""

    entry_id: str
    claim: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    relevant_entities: list[str] = Field(default_factory=list)
    timestamp_utc: str | None = None
    source_identifiers: list[str] = Field(default_factory=list)
    verification_status: Literal["CONFIRMED", "INFERRED", "CONTRADICTED", "UNRESOLVED"]
    uncertainty: str = ""


class TimelineEvent(BaseModel):
    """Chronological event reconstructed across SQL, logs, emails, Slack, and documents."""

    timestamp_utc: str
    source_type: SourceType
    citation: str
    actor: str | None = None
    summary: str
    entities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationReport(BaseModel):
    """Guardrail verification output on the generated answer."""

    all_citations_exist: bool
    verified_citations: list[str] = Field(default_factory=list)
    dropped_unverified_citations: list[str] = Field(default_factory=list)
    quote_checks: list[dict[str, Any]] = Field(default_factory=list)
    numerical_checks: list[dict[str, Any]] = Field(default_factory=list)
    timestamp_checks: list[dict[str, Any]] = Field(default_factory=list)
    contradictions_detected: list[str] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    support_score: float = 0.0
    notes: list[str] = Field(default_factory=list)


class InvestigationResponse(BaseModel):
    """API response returned by /query and /investigate."""

    query: str
    user_role: str
    answer: str
    abstained: bool = False
    citations: list[str] = Field(default_factory=list)
    source_records: list[dict[str, Any]] = Field(default_factory=list)
    query_plan: QueryPlan | None = None
    tool_traces: list[ToolExecutionTrace] = Field(default_factory=list)
    ledger: list[InvestigationLedgerEntry] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    verification: VerificationReport
    latency_ms: float = 0.0
