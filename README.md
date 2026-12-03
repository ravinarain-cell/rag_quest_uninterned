# Media Wave Interactive (MWI) — Multi-Source Enterprise Investigation Platform (RAG-Quest 2026)

A production-oriented, source-grounded AI investigation platform for **Media Wave Interactive Pvt. Ltd. ("MWI")** that retrieves, correlates, reconciles, and reasons across relational SQLite tables, corporate emails/attachments, Slack conversations, policy/architecture documents, and ~48,000 structured/plain-text system logs.

---

## 1. Data Inventory and Relational Schema

Inspected directly from `data/mwi_dataset-main` (`2026-07-01T00:00:00Z` to `2026-11-25T23:59:59Z`, strict UTC, `INR` currency):

| Modality | Files / Tables | Exact Volume | Key Identifiers & Format |
| :--- | :--- | :--- | :--- |
| **SQLite (`mwi_enterprise.db`)** | 11 relational tables | 3,299 rows total | Primary keys (`emp_id`, `creator_id`, `agency_id`, `payout_id`, `txn_id`, `incident_id`, `project_id`, `strike_id`, `override_id`, `perm_id`) |
| **Corporate Emails** | `emails/emails.json` + `attachments/` (2 files) | 200 emails (40 threads), 2 `.txt` attachments | `email_id` (`EM-0001`..), `thread_id` (`THR-0001`..), `timestamp_utc`, `sender`, `recipients`, `cc` |
| **Slack Workspace** | `channels.json`, `users.json`, `messages.json` | 7 channels (3 private, 4 public), 60 users, 650 messages (218 threads) | `message_id` (`SL-0001`..), `channel_id` (`CH-01`..`CH-07`), `user_id` (`U-001`..), `emp_id`, `thread_ts` |
| **Enterprise Documents** | 30 files (20 PDF, 5 DOCX, 3 MD, 2 TXT) | 114 parsed page/section records | Policies, SOPs, Playbooks, Runbooks, Architecture Specs, Financial Summary, Town Halls |
| **System & Audit Logs** | 6 files (`auth_access.log`, `cloud_acl_audit.json`, `gifting_events.csv`, `moderation_audit.log`, `payment_gateway.csv`, `rtmp_ingest.log`) | 48,000 data records | Note: `cloud_acl_audit.json` is **NDJSON** (8,000 lines); CSVs have 10,000 data rows each |

### SQLite Relational Schema (`mwi_enterprise.db`)
- `agencies (agency_id PK, name, contact_email, commission_pct, created_at)` — 12 rows
- `employees (emp_id PK, name, role, department, email, manager_id, workstation_ip)` — 60 rows (`EMP-001`..`EMP-125`)
- `role_permissions (perm_id PK, emp_id -> employees, permission_scope, granted_at, revoked_at)` — 120 rows
- `creators (creator_id PK, handle, tier, watch_hours_q3, kyc_status, agency_id -> agencies, ad_split_pct)` — 120 rows
- `channel_status (creator_id PK -> creators, is_live, strike_count, discovery_throttle_flag, updated_by -> employees, updated_at)` — 120 rows
- `dmca_strikes (strike_id PK, creator_id -> creators, claimant, content_reference, issued_at, status)` — 25 rows
- `fraud_overrides (override_id PK, creator_id -> creators, analyst_id -> employees, reason, created_at)` — 15 rows
- `incidents (incident_id PK, title, severity, detected_at, notified_at, owner_id -> employees)` — 12 rows
- `projects (project_id PK, name, lead_emp_id -> employees, department, status, target_date)` — 15 rows
- `payouts (payout_id PK, creator_id -> creators, gross_inr, platform_fee_inr, net_inr, status, approved_by -> employees, paid_at)` — 300 rows
- `transactions (txn_id PK, viewer_id, creator_id -> creators, item_type, amount_inr, status, created_at)` — 2,500 rows

---

## 2. Cross-Source Entity Relationship Map

```mermaid
flowchart LR
    EMP["employees (EMP-xxx, email, workstation_ip)"] <-->|"deterministic join"| SLK["slack users (U-xxx)"]
    EMP -->|"owns / approves / overrides"| INC["incidents (INC-2026-xxx)"]
    EMP -->|"approved_by"| PAY["payouts (PAY-xxxx)"]
    EMP -->|"analyst_id"| OVR["fraud_overrides (OVR-xxx)"]
    EMP -.->|"inferred_correlation (IP only, conf=0.65)"| ACL["cloud_acl_audit.json (actor_ip)"]
    CR["creators (CR-xxx, handle)"] -->|"agency_id"| AG["agencies (AG-xx)"]
    CR -->|"creator_id"| PAY
    CR -->|"creator_id"| TXN["transactions (TXN-xxxxx)"]
    TXN <-->|"deterministic join"| PGW["payment_gateway.csv (PGW-xxxxxxx)"]
    CR -->|"creator_id"| STR["dmca_strikes (STR-xxx)"]
    CR -->|"creator_id"| GIFT["gifting_events.csv (VWR-xxxx)"]
    INC <-->|"cross-referenced IDs"| COMMS["Emails (EM-xxxx) & Slack (SL-xxxx) & Docs"]
```

- **Deterministic joins**: `employees.emp_id <-> slack_users.emp_id`, `transactions.txn_id <-> payment_gateway.txn_id/gateway_ref`, `creators.creator_id <-> payouts/dmca_strikes/channel_status/fraud_overrides`.
- **Alias resolution**: Creator handles (`AetherStream` -> `CR-208`, `PixelQueen` -> `CR-715`, `VortexPlays` -> `CR-512`), employee emails/names/Slack display names, agency names (`NovaTalent Agency` -> `AG-09`).
- **Correlation uncertainty**: Workstation IP matches in `cloud_acl_audit.json` (e.g., `10.42.8.87`) without an explicit `emp_id` in `details` are flagged `inferred_correlation` (`confidence=0.65`) with explicit warnings never to treat IP/timestamp proximity alone as proof of identity or causation.

---

## 3. Proposed Architecture and Technical Trade-Offs

1. **Selective Semantic Indexing + Full SQL Analytical Logs (vs. embedding 48k raw log lines)**:
   - Embedding all 48,000 log lines with `BAAI/bge-m3` would flood semantic retrieval with routine telemetry noise and waste GPU/index budget. Instead, all 48,000 log records are loaded into indexed analytical SQLite tables (`log_*`) for exact filtering/aggregation, while only high-signal security/audit/error events and daily log windows are semantically indexed.
2. **Explicit 4 GB VRAM Swap (`BAAI/bge-m3` FP16 <-> `BAAI/bge-reranker-v2-m3` FP16)**:
   - On an NVIDIA RTX 3050 Laptop GPU (4,096 MiB VRAM), loading both 560M-parameter multilingual models simultaneously risks OOM alongside Windows display overhead. Our `HybridRetriever` serializes GPU access via `release_vram()` (`model.to('cpu')`, `gc.collect()`, `torch.cuda.empty_cache()`), keeping peak CUDA allocation around ~1.35 GB.
3. **Explicit Bounded State Machine (vs. heavyweight autonomous multi-agent loops)**:
   - A Pydantic-validated `QueryPlan` executes parallel independent tool groups followed by a deterministic sufficiency check and at most one bounded second-hop enrichment (`timeline_builder`). This avoids runaway LLM loops and keeps latency predictable.
4. **Local Hybrid Store + Optional PostgreSQL/pgvector Adapter**:
   - Uses `HybridInvestigationStore` (L2-normalized `float32` cosine + `BM25Okapi` + RRF `k=60`) with zero external DB daemon dependency, while providing `PgVectorInvestigationStore` (`src/indexing/postgres_store.py`) for PostgreSQL + `pgvector`.

---

## 4. Repository Folder Structure

```text
raq quest/
├── README.md
├── requirements.txt
├── .env.example
├── data/mwi_dataset-main/             # Extracted source dataset
├── artifacts/                         # Persisted analytical_mwi.db, chunks, embeddings, entities, eval & audit logs
├── src/
│   ├── config.py                      # PlatformConfig, ChunkingConfig, RetrievalConfig, ModelConfig, SecurityConfig
│   ├── schemas.py                     # Pydantic contracts (EvidenceRecord, IndexChunk, QueryPlan, LedgerEntry, InvestigationResponse)
│   ├── runtime.py                     # End-to-end build_and_persist_index() and load_runtime()
│   ├── ingestion/
│   │   ├── normalizer.py              # UTC timestamps, INR amounts, NFKC text, entity regex extraction
│   │   ├── sqlite_parser.py           # 11-table SQLite inspector & row parser ([SQL: table:pk])
│   │   ├── document_parser.py         # PyMuPDF PDF (#pN), python-docx DOCX (#sN), MD/TXT parsers
│   │   ├── comms_parser.py            # Emails + attachments ([EMAIL: EM-xxxx]) & Slack ([SLACK: SL-xxxx]) with privacy ACLs
│   │   ├── log_parser.py              # 6 log parsers (~48k rows, NDJSON, CSV, syslog/KV) preserving 1-based line_number
│   │   └── pipeline.py                # Orchestrates multi-source ingestion & persists inventory
│   ├── entities/resolver.py           # Canonical Entity Registry + NetworkX MultiDiGraph + uncertainty tracking
│   ├── indexing/
│   │   ├── chunker.py                 # Multi-granularity chunking (300-480 tokens, 50-token overlap)
│   │   ├── store.py                   # Local HybridInvestigationStore (Cosine + BM25 + RRF k=60 + filters + RBAC)
│   │   └── postgres_store.py          # Optional PostgreSQL + pgvector HNSW/GIN RRF adapter
│   ├── retrieval/
│   │   ├── embedder.py                # BAAI/bge-m3 FP16 CUDA + HashingFallbackEmbedder + VRAM telemetry
│   │   ├── reranker.py                # BAAI/bge-reranker-v2-m3 FP16 CUDA + source/doc dedup + HybridRetriever
│   │   └── llm_client.py              # Gemini API client (google-genai SDK) + Pydantic structured output
│   ├── structured/sql_engine.py       # Read-only validated SQLite engine (17 tables), timeout & row caps, Text-to-SQL
│   ├── agent/
│   │   ├── tools.py                   # 9 investigation tools (semantic_search, sql_query, log_search, etc.)
│   │   └── planner.py                 # Pydantic QueryPlan + parallel/sequential bounded state machine
│   ├── investigation/
│   │   ├── timeline.py                # Cross-source UTC chronological timeline builder
│   │   ├── ledger.py                  # Structured InvestigationLedger (CONFIRMED / INFERRED / CONTRADICTED / UNRESOLVED)
│   │   └── synthesizer.py             # Grounded Gemini answer synthesizer enforcing dataset citation format
│   ├── guardrails/verifier.py         # Citation existence, quote, numerical, timestamp, injection, RBAC, PII audit, abstention
│   ├── api/
│   │   ├── app.py                     # FastAPI endpoints (/query, /investigate, /search, /timeline, /entities/{id}, /evidence, /health, /docs)
│   │   └── static/index.html          # Interactive Investigation Console
│   └── evaluation/
│       ├── benchmark_data.py          # 15 verified gold-standard benchmark questions across 7 categories
│       └── evaluator.py               # Recall@K, Precision@K, MRR, nDCG, Citation/SQL/Numerical/Timeline/Abstention + 6-way ablation
├── scripts/
│   ├── run_ingest.py
│   ├── run_eval.py
│   └── run_server.py
└── tests/
    ├── test_suite.py
    └── test_api.py
```

---

## 5. Implementation Phases and Dependencies

1. **Phase 1 — Multi-Source Ingestion & Normalization**: `pymupdf`, `python-docx`, `sqlite3`, `csv`, `json`. Reuses text normalization patterns from the existing email RAG pipeline.
2. **Phase 2 — Entity Resolution & Analytical DB**: `networkx`, `sqlite3` (imports 11 original tables + 6 indexed log tables into `artifacts/analytical_mwi.db`).
3. **Phase 3 — Multi-Granularity Chunking & Hybrid Retrieval**: `tiktoken`, `rank_bm25`, `numpy`, `sentence-transformers`, `torch` (CUDA FP16), `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`.
4. **Phase 4 — Agentic Query Planning, Ledger & Guardrails**: `pydantic`, `google-genai` (`gemini-2.5-flash` with fallback), regex/AST SQL guardrails, PII-redacted audit logs.
5. **Phase 5 — FastAPI Serving & Evaluation**: `fastapi`, `uvicorn`, `unittest` suite + 6-way ablation benchmark.

---

## 6. Module-by-Module Engineering Guide

### Module 1: Multi-Source Ingestion (`src/ingestion/`)
- **Problem**: Unify 5 heterogeneous enterprise modalities while preserving exact provenance (`table:pk`, `filename#pN`, `filename:line_number`, `email_id`, `message_id`) and raw records alongside normalized UTC/INR text.
- **Algorithm & Intuition**: Format-specific parsers stream records line-by-line (crucial for NDJSON `cloud_acl_audit.json` and 10k-line CSVs/syslogs), attach 1-based line numbers or page numbers, normalize timestamps to UTC ISO-8601 and currency to float INR, and extract canonical entity IDs via compiled regexes.
- **Complexity**: $O(N)$ time and $O(N)$ disk/memory over $N \approx 52{,}000$ total records; runs in ~2 seconds.
- **Failure Modes**: Multi-line log stack traces (mitigated by timestamp-anchored parsing), missing DOCX page numbers (mitigated via deterministic section indexing `#sN`).
- **Evaluation Questions**: *Why parse `cloud_acl_audit.json` line-by-line rather than `json.load()`? Why not embed all 48,000 log lines?*

### Module 2: Entity Resolution & Correlation (`src/entities/resolver.py`)
- **Problem**: Bridge fragmented identifiers (`U-054` vs `EMP-054`, `AetherStream` vs `CR-208`, `TXN-00001` vs `PGW-0000001`, workstation IPs).
- **Algorithm & Intuition**: Builds a `networkx.MultiDiGraph` in two tiers: (1) deterministic exact-key joins (`confidence=1.0`), (2) case-insensitive alias lookup, and (3) cautious `inferred_correlation` edges (`confidence=0.65`) with explicit uncertainty notes when only an IP address matches `employees.workstation_ip`.
- **Complexity**: $O(V + E)$ graph construction; $O(1)$ hash lookup on `alias_index` (5,746 entities, 3,380 edges).
- **Failure Modes**: Shared NAT/VPN IPs or stale employee workstation assignments; addressed by refusing to treat IP overlap as identity proof.
- **Evaluation Questions**: *How do you prevent false attribution when an S3 ACL change only logs an IP address?*

### Module 3: Multi-Granularity Chunking & Hybrid Retrieval (`src/indexing/`, `src/retrieval/`)
- **Problem**: Support both fine-grained fact lookup (a single Slack reply or log line) and thread/document-level synthesis without context dilution or GPU OOM.
- **Algorithm & Intuition**: Token-aware splitting (300–480 tokens, 50-token overlap) across 9 granularities (`doc_section`, `doc_summary`, `email`, `email_thread_summary`, `slack_message`, `slack_thread_summary`, `incident_summary`, `log_event_summary`, `log_window`). Retrieval runs L2-normalized cosine similarity + `BM25Okapi` fused via **Reciprocal Rank Fusion** ($\text{RRF}(d) = \sum \frac{1}{60 + r_i(d)}$), followed by `BAAI/bge-reranker-v2-m3` cross-encoder scoring and source/document-aware deduplication (`max_chunks_per_document=2`).
- **Complexity**: Vector dot product $O(M \cdot d)$ for $M=3{,}866, d=1024$ (<2 ms); cross-encoder reranking $O(K)$ over top-$K=30$ candidates.
- **Failure Modes**: Rare exact IDs diluted by dense embeddings (fixed by BM25 + RRF); one long PDF crowding out Slack/Email evidence (fixed by document-aware deduplication).
- **Evaluation Questions**: *Why use RRF ($k=60$) instead of raw score normalization? How do you fit two 560M-parameter models inside 4 GB VRAM?*

### Module 4: Structured SQL & Log Engine (`src/structured/sql_engine.py`)
- **Problem**: LLMs hallucinate arithmetic, counts, and joins across 2,500 transactions and 48,000 log events.
- **Algorithm & Intuition**: Imports all 11 SQLite tables and 6 parsed logs into 17 B-tree-indexed tables in `analytical_mwi.db`. Gemini generates Pydantic-validated SQL; `validate_read_only_sql` strips comments/strings and blocks non-`SELECT`/`WITH` or DML/DDL keywords; execution uses SQLite `mode=ro`, `PRAGMA query_only=ON`, progress-handler timeout (3s), and 200-row cap.
- **Failure Modes**: Ambiguous natural-language column names or missing primary keys in projection (mitigated by supplying exact schema + PK instructions in prompt).
- **Evaluation Questions**: *How do you guarantee read-only SQL execution and deterministic arithmetic?*

### Module 5: Agentic Query Planner & 9 Tools (`src/agent/`)
- **Problem**: Complex investigations require multi-hop coordination across SQL, logs, emails, Slack, and policies.
- **Algorithm & Intuition**: Generates a Pydantic `QueryPlan` with `parallel_group` and `depends_on`, executes independent tools concurrently via `ThreadPoolExecutor` (with a GPU lock serializing CUDA calls), checks evidence sufficiency, and runs at most one bounded second-hop `timeline_builder` pass for discovered entities.
- **Failure Modes**: Over-planning or infinite loops (prevented by `max_iterations=2` and deterministic heuristic plan fallback).

### Module 6: Investigation Ledger, Synthesis & Guardrails (`src/investigation/`, `src/guardrails/`)
- **Problem**: Ensure every claim is grounded, cited in exact README format, audited without leaking PII, and resilient to prompt injection.
- **Algorithm & Intuition**: Builds a structured ledger (`CONFIRMED`, `INFERRED`, `CONTRADICTED`, `UNRESOLVED`), synthesizes structured sections with Gemini inside `<UNTRUSTED_EVIDENCE>` boundaries, and verifies citation existence against ingested records + `analytical_mwi.db`, numeric presence against SQL/sources, UTC timestamps, and RBAC scopes.
- **Limitations**: Post-hoc verification catches fabricated citations and unsupported numbers but **does not guarantee zero hallucinations** on subtle semantic paraphrases.

---

## 7. Quickstart

```bash
# 1. Configure .env (copy .env.example and set GEMINI_API_KEY)
# 2. Run ingestion, entity graph, analytical DB, and BGE-M3 FP16 GPU indexing
python scripts/run_ingest.py

# 3. Run unit & FastAPI integration tests
python tests/test_suite.py
python tests/test_api.py

# 4. Run 6-way ablation & full benchmark evaluation
python scripts/run_eval.py

# 5. Launch FastAPI server & Investigation Console at http://127.0.0.1:8000
python scripts/run_server.py
```

---

## 8. Evaluation Methodology & Executed Results

Evaluated on 15 gold-standard queries (`src/evaluation/benchmark_data.py`) across single-source retrieval, multi-source reasoning, SQL aggregation, financial reconciliation, timeline reconstruction, policy compliance, contradictory records, and unanswerable queries, running on **NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)** with FP16 `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` + `gemini-3.8-flash`.

### 6-Way Ablation Study (`artifacts/evaluation_report.json`)

| Configuration | Recall@10 | Recall@All | Precision@10 | MRR | nDCG@10 | SQL Acc | Avg Latency (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `bm25_only` | 0.5722 | — | 0.2083 | 0.7500 | 0.5415 | — | 11.50 | 2166.07 |
| 2. `dense_only` (`bge-m3`) | 0.5764 | — | 0.2083 | 0.6944 | 0.5359 | — | 117.53 | 2175.33 |
| 3. `hybrid` (RRF `k=60`) | 0.5931 | — | 0.2167 | 0.7917 | 0.5726 | — | 55.63 | 2175.33 |
| 4. `hybrid_rerank` (`bge-reranker-v2-m3`) | 0.5861 | — | 0.2167 | 0.7708 | 0.5578 | — | 1023.83 | 2264.32 |
| 5. `hybrid_rerank+sql` | 0.5861 | — | 0.2167 | 0.7708 | 0.5578 | 1.0000 | 1008.55 | 2264.32 |
| 6. `complete_investigation_pipeline` | **0.7583** | **0.8417** | **0.3137** | **0.7986** | **0.7005** | **1.0000** | 8484.21 | 2280.77 |

### End-to-End Investigation Metrics (15 Benchmark Cases)

- **Citation Existence Precision**: `1.0000` (100% of verified citations across all 15 runs resolved to real records)
- **Citation Gold Recall**: `0.8417`
- **Answer Fact Coverage**: `0.8988`
- **Numerical Accuracy**: `0.9545`
- **Entity Resolution Accuracy**: `0.9545`
- **Timeline Accuracy**: `0.8750`
- **SQL Execution Accuracy**: `1.0000`
- **Abstention Accuracy**: `1.0000`
- **Peak GPU Memory Allocated**: `2280.77 MB` (within 4,096 MiB RTX 3050 limit)

