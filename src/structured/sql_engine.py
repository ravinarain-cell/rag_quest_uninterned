"""Analytical SQLite engine (11 core tables + 6 indexed log tables) with strict read-only Text-to-SQL."""

from __future__ import annotations

import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.retrieval.llm_client import BaseLLMClient

_DISALLOWED_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)
_STRING_LITERAL_RE = re.compile(r"'([^']|'')*'|\"([^\"]|\"\")*\"")
_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)

_CORE_TABLE_PK: dict[str, str] = {
    "agencies": "agency_id",
    "channel_status": "creator_id",
    "creators": "creator_id",
    "dmca_strikes": "strike_id",
    "employees": "emp_id",
    "fraud_overrides": "override_id",
    "incidents": "incident_id",
    "payouts": "payout_id",
    "projects": "project_id",
    "role_permissions": "perm_id",
    "transactions": "txn_id",
}

_LOG_TABLE_FILES: dict[str, str] = {
    "log_cloud_acl_audit": "cloud_acl_audit.json",
    "log_auth_access": "auth_access.log",
    "log_moderation_audit": "moderation_audit.log",
    "log_rtmp_ingest": "rtmp_ingest.log",
    "log_gifting_events": "gifting_events.csv",
    "log_payment_gateway": "payment_gateway.csv",
}


class GeneratedSQL(BaseModel):
    """Pydantic-validated SQL query plan from Gemini."""

    sql: str = Field(description="A single read-only SQLite SELECT or WITH CTE query.")
    explanation: str = Field(description="Short explanation of what the query computes.")
    primary_source_table: str = Field(description="Main table queried for citation mapping.")


def validate_read_only_sql(sql: str) -> str:
    """Reject destructive, multi-statement, or non-SELECT SQL; return sanitized SQL."""
    if not sql or not sql.strip():
        raise ValueError("Empty SQL query.")
    cleaned = _COMMENT_RE.sub(" ", sql).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    # Reject internal semicolons outside string literals
    no_strings = _STRING_LITERAL_RE.sub("''", cleaned)
    if ";" in no_strings:
        raise ValueError("Multiple SQL statements are prohibited.")
    if not re.match(r"^(?:SELECT|WITH)\b", no_strings, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    bad = _DISALLOWED_SQL_RE.search(no_strings)
    if bad:
        raise ValueError(f"Disallowed SQL keyword detected: {bad.group(1).upper()}")
    return cleaned


class StructuredSQLEngine:
    """Maintains analytical SQLite DB and executes validated read-only SQL with row/time caps."""

    def __init__(self, db_path: Path, timeout_seconds: float = 3.0, max_rows: int = 200) -> None:
        self.db_path = Path(db_path)
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        self._schema_cache: str | None = None

    def build_analytical_db(
        self,
        source_sqlite_path: Path,
        parsed_logs: dict[str, list[dict[str, Any]]],
    ) -> None:
        """Copy source SQLite DB and import all 6 parsed log files into indexed analytical tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_sqlite_path, self.db_path)

        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")

            # 1. cloud_acl_audit
            cur.execute("DROP TABLE IF EXISTS log_cloud_acl_audit;")
            cur.execute(
                """
                CREATE TABLE log_cloud_acl_audit (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    actor_ip TEXT,
                    emp_id TEXT,
                    incident_id TEXT,
                    resource TEXT,
                    action TEXT,
                    status TEXT,
                    details TEXT
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_cloud_acl_audit VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("actor_ip"),
                        r.get("emp_id"), r.get("incident_id"), r.get("resource"), r.get("action"),
                        r.get("status"), r.get("details"),
                    )
                    for r in parsed_logs.get("cloud_acl_audit.json", [])
                ],
            )
            cur.execute("CREATE INDEX idx_cloud_acl_ts ON log_cloud_acl_audit(timestamp_utc);")
            cur.execute("CREATE INDEX idx_cloud_acl_action ON log_cloud_acl_audit(action, status);")
            cur.execute("CREATE INDEX idx_cloud_acl_ip ON log_cloud_acl_audit(actor_ip);")

            # 2. auth_access
            cur.execute("DROP TABLE IF EXISTS log_auth_access;")
            cur.execute(
                """
                CREATE TABLE log_auth_access (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    level TEXT,
                    service TEXT,
                    event TEXT,
                    status TEXT,
                    emp_id TEXT,
                    ip_address TEXT,
                    raw_line TEXT
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_auth_access VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("level"),
                        r.get("service"), r.get("event"), r.get("status"), r.get("emp_id"),
                        r.get("ip_address"), r.get("raw_line"),
                    )
                    for r in parsed_logs.get("auth_access.log", [])
                ],
            )
            cur.execute("CREATE INDEX idx_auth_emp_ts ON log_auth_access(emp_id, timestamp_utc);")
            cur.execute("CREATE INDEX idx_auth_ip ON log_auth_access(ip_address);")

            # 3. moderation_audit
            cur.execute("DROP TABLE IF EXISTS log_moderation_audit;")
            cur.execute(
                """
                CREATE TABLE log_moderation_audit (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    level TEXT,
                    service TEXT,
                    event TEXT,
                    status TEXT,
                    emp_id TEXT,
                    creator_id TEXT,
                    ip_address TEXT,
                    strike_id TEXT,
                    raw_line TEXT
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_moderation_audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("level"),
                        r.get("service"), r.get("event"), r.get("status"), r.get("emp_id"),
                        r.get("creator_id"), r.get("ip_address"), r.get("strike_id"), r.get("raw_line"),
                    )
                    for r in parsed_logs.get("moderation_audit.log", [])
                ],
            )
            cur.execute("CREATE INDEX idx_mod_creator_ts ON log_moderation_audit(creator_id, timestamp_utc);")
            cur.execute("CREATE INDEX idx_mod_emp ON log_moderation_audit(emp_id);")

            # 4. rtmp_ingest
            cur.execute("DROP TABLE IF EXISTS log_rtmp_ingest;")
            cur.execute(
                """
                CREATE TABLE log_rtmp_ingest (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    level TEXT,
                    node TEXT,
                    service TEXT,
                    event TEXT,
                    creator_id TEXT,
                    incident_id TEXT,
                    status TEXT,
                    raw_line TEXT
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_rtmp_ingest VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("level"),
                        r.get("node"), r.get("service"), r.get("event"), r.get("creator_id"),
                        r.get("incident_id"), r.get("status"), r.get("raw_line"),
                    )
                    for r in parsed_logs.get("rtmp_ingest.log", [])
                ],
            )
            cur.execute("CREATE INDEX idx_rtmp_creator_ts ON log_rtmp_ingest(creator_id, timestamp_utc);")
            cur.execute("CREATE INDEX idx_rtmp_inc ON log_rtmp_ingest(incident_id);")

            # 5. gifting_events
            cur.execute("DROP TABLE IF EXISTS log_gifting_events;")
            cur.execute(
                """
                CREATE TABLE log_gifting_events (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    viewer_id TEXT,
                    viewer_created_at TEXT,
                    viewer_ip TEXT,
                    creator_id TEXT,
                    item_type TEXT,
                    amount_inr REAL
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_gifting_events VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("viewer_id"),
                        r.get("viewer_created_at"), r.get("viewer_ip"), r.get("creator_id"),
                        r.get("item_type"), r.get("amount_inr"),
                    )
                    for r in parsed_logs.get("gifting_events.csv", [])
                ],
            )
            cur.execute("CREATE INDEX idx_gift_creator_ts ON log_gifting_events(creator_id, timestamp_utc);")
            cur.execute("CREATE INDEX idx_gift_viewer ON log_gifting_events(viewer_id);")

            # 6. payment_gateway
            cur.execute("DROP TABLE IF EXISTS log_payment_gateway;")
            cur.execute(
                """
                CREATE TABLE log_payment_gateway (
                    line_number INTEGER PRIMARY KEY,
                    citation TEXT NOT NULL,
                    timestamp_utc TEXT,
                    txn_id TEXT,
                    gateway_ref TEXT,
                    event_type TEXT,
                    amount_inr REAL,
                    status TEXT,
                    error_code TEXT
                );
                """
            )
            cur.executemany(
                "INSERT INTO log_payment_gateway VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["line_number"], r["citation"], r.get("timestamp_utc"), r.get("txn_id"),
                        r.get("gateway_ref"), r.get("event_type"), r.get("amount_inr"),
                        r.get("status"), r.get("error_code"),
                    )
                    for r in parsed_logs.get("payment_gateway.csv", [])
                ],
            )
            cur.execute("CREATE INDEX idx_pgw_txn ON log_payment_gateway(txn_id);")
            cur.execute("CREATE INDEX idx_pgw_ref ON log_payment_gateway(gateway_ref);")
            cur.execute("CREATE INDEX idx_pgw_err ON log_payment_gateway(status, error_code);")

            conn.commit()
        finally:
            conn.close()
        self._schema_cache = None

    def get_schema_prompt(self) -> str:
        """Return compact exact schema of all 17 tables for Text-to-SQL prompting."""
        if self._schema_cache is not None:
            return self._schema_cache
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            lines: list[str] = []
            for t in tables:
                cols = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
                cnt = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                col_str = ", ".join(f"{c[1]} ({c[2]}{' PK' if c[5] else ''})" for c in cols)
                lines.append(f"- {t} [{cnt} rows]: {col_str}")
            self._schema_cache = "\n".join(lines)
            return self._schema_cache
        finally:
            conn.close()

    def execute_read_only(self, sql: str) -> dict[str, Any]:
        """Validate and execute a read-only SQLite query with timeout and row limit."""
        safe_sql = validate_read_only_sql(sql)
        start = time.perf_counter()

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        deadline = start + self.timeout_seconds

        def _progress_check() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_progress_check, 5000)
        try:
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.execute(safe_sql)
            raw_rows = cur.fetchmany(self.max_rows + 1)
            truncated = len(raw_rows) > self.max_rows
            rows = [dict(r) for r in raw_rows[: self.max_rows]]
            columns = [d[0] for d in cur.description] if cur.description else []
            citations = self._extract_row_citations(rows)
            if rows and not citations:
                # Aggregate SQL query (COUNT/SUM/AVG) without row PKs -> emit table-level citation(s)
                for tbl in re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)", safe_sql, re.IGNORECASE):
                    if tbl in _LOG_TABLE_FILES:
                        c = f"[LOG: {_LOG_TABLE_FILES[tbl]}:aggregate]"
                    else:
                        c = f"[SQL: {tbl}:aggregate]"
                    if c not in citations:
                        citations.append(c)
            return {
                "ok": True,
                "sql": safe_sql,
                "columns": columns,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": rows,
                "citations": citations,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }
        finally:
            conn.close()

    @staticmethod
    def _extract_row_citations(rows: list[dict[str, Any]]) -> list[str]:
        cites: list[str] = []
        seen: set[str] = set()
        for row in rows:
            # Explicit citation column from log tables
            if row.get("citation") and str(row["citation"]) not in seen:
                c = str(row["citation"])
                seen.add(c)
                cites.append(c)
            # Infer SQL PK citations from known PK columns present in projection
            for tbl, pk_col in _CORE_TABLE_PK.items():
                if pk_col in row and row[pk_col] is not None:
                    # Disambiguate creator_id (creators vs channel_status) by table-specific columns
                    if tbl == "channel_status" and "strike_count" not in row and "discovery_throttle_flag" not in row:
                        continue
                    c = f"[SQL: {tbl}:{row[pk_col]}]"
                    if c not in seen:
                        seen.add(c)
                        cites.append(c)
        return cites[:120]

    def text_to_sql(self, question: str, llm: BaseLLMClient) -> dict[str, Any]:
        """Generate a schema-aware read-only SQL query via Gemini, validate, and execute."""
        schema_txt = self.get_schema_prompt()
        sys_prompt = (
            "You are a precision SQLite SQL generator for Media Wave Interactive (MWI) investigations.\n"
            "Rules:\n"
            "1. Generate a SINGLE read-only SELECT or WITH CTE query using ONLY columns from the schema.\n"
            "2. Perform all sums, counts, percentages, and time-lag minutes deterministically in SQL.\n"
            "3. When returning detail rows (not pure aggregates), ALWAYS include primary keys "
            "(e.g., emp_id, creator_id, payout_id, txn_id, incident_id, strike_id, override_id) "
            "or `citation` / `line_number` for log tables so every row is verifiable.\n"
            "4. All timestamps are UTC ISO-8601 strings; julianday(a) - julianday(b) computes day differences.\n"
            "5. Never use DML/DDL (INSERT, UPDATE, DELETE, DROP, PRAGMA)."
        )
        user_prompt = f"DATABASE SCHEMA:\n{schema_txt}\n\nINVESTIGATION QUESTION:\n{question}"
        plan = llm.generate_structured(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            schema=GeneratedSQL,
            temperature=0.0,
            max_retries=1,
        )
        res = self.execute_read_only(plan.sql)
        res["explanation"] = plan.explanation
        return res
