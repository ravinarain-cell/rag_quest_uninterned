"""Chronological UTC timeline reconstruction across SQLite, logs, emails, and Slack."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence

from src.indexing.store import HybridInvestigationStore
from src.ingestion.normalizer import format_utc_iso, parse_utc_timestamp
from src.schemas import TimelineEvent


def build_cross_source_timeline(
    store: HybridInvestigationStore,
    analytical_db_path: Path,
    entity_ids: Sequence[str] | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
    user_scopes: Sequence[str] | None = None,
    limit: int = 80,
) -> list[TimelineEvent]:
    """Reconstruct a strictly UTC-ordered timeline across emails, Slack, SQLite, and logs."""
    targets = [e.strip() for e in (entity_ids or []) if e and e.strip()]
    targets_lower = [t.lower() for t in targets]
    t_start = parse_utc_timestamp(time_start)
    t_end = parse_utc_timestamp(time_end)
    u_scopes = {s.strip().lower() for s in user_scopes} if user_scopes else None

    events: list[TimelineEvent] = []
    seen_citations: set[str] = set()

    def _in_window(ts_str: str | None) -> bool:
        if not (t_start or t_end):
            return True
        dt = parse_utc_timestamp(ts_str)
        if dt is None:
            return False
        if t_start and dt < t_start:
            return False
        if t_end and dt > t_end:
            return False
        return True

    def _matches_targets(text: str, ents: Sequence[str]) -> bool:
        if not targets_lower:
            return True
        hay = (text + " " + " ".join(ents)).lower()
        return any(t in hay for t in targets_lower)

    # 1. Emails, Slack, SQLite & Notable Logs from store.records
    for rec in store.records:
        if rec.source_type == "document" or rec.timestamp_utc is None:
            continue
        if u_scopes is not None and "*" not in u_scopes:
            rec_scopes = {s.lower() for s in (rec.metadata.get("acl_scopes") or ["*"])}
            if "*" not in rec_scopes and not (rec_scopes & u_scopes):
                continue
        ts_iso = format_utc_iso(rec.timestamp_utc)
        if not _in_window(ts_iso):
            continue
        if not _matches_targets(rec.normalized_text, rec.entities):
            continue
        if rec.citation in seen_citations:
            continue
        seen_citations.add(rec.citation)
        actor = rec.metadata.get("sender") or rec.metadata.get("emp_id") or rec.metadata.get("actor") or rec.metadata.get("owner_id")
        events.append(
            TimelineEvent(
                timestamp_utc=ts_iso or "",
                source_type=rec.source_type,
                citation=rec.citation,
                actor=str(actor) if actor else None,
                summary=rec.normalized_text[:280].replace("\n", " "),
                entities=rec.entities,
                metadata={"source_name": rec.source_name},
            )
        )

    # 2. Full structured log tables (especially cloud_acl_audit, moderation_audit, auth_access, rtmp_ingest, payment_gateway)
    if targets and analytical_db_path.exists():
        conn = sqlite3.connect(f"file:{analytical_db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            like_clauses_map = {
                "log_cloud_acl_audit": ("details || ' ' || COALESCE(resource,'') || ' ' || COALESCE(actor_ip,'') || ' ' || COALESCE(incident_id,'')", "action || ' ' || status || ' ' || resource || ': ' || details", "actor_ip"),
                "log_moderation_audit": ("raw_line", "raw_line", "emp_id"),
                "log_auth_access": ("raw_line", "raw_line", "emp_id"),
                "log_rtmp_ingest": ("raw_line", "raw_line", "node"),
                "log_payment_gateway": ("txn_id || ' ' || gateway_ref || ' ' || event_type || ' ' || COALESCE(error_code,'')", "event_type || ' ' || status || ' ' || txn_id || ' (' || gateway_ref || ') INR ' || amount_inr || ' ' || COALESCE(error_code,'')", "txn_id"),
            }
            for tbl, (search_expr, summary_expr, actor_col) in like_clauses_map.items():
                conds = []
                params: list[str] = []
                for t in targets[:6]:
                    conds.append(f"LOWER({search_expr}) LIKE ?")
                    params.append(f"%{t.lower()}%")
                where = "(" + " OR ".join(conds) + ")"
                if t_start:
                    where += " AND timestamp_utc >= ?"
                    params.append(format_utc_iso(t_start) or "")
                if t_end:
                    where += " AND timestamp_utc <= ?"
                    params.append(format_utc_iso(t_end) or "")
                # Prioritize high-signal log events (ACL changes, errors, SQL blocks, suspensions) over routine INFO lines
                if tbl == "log_cloud_acl_audit":
                    order_expr = "CASE WHEN action='PUT_BUCKET_ACL' OR status='DENIED' THEN 0 ELSE 1 END, timestamp_utc ASC"
                elif tbl in ("log_moderation_audit", "log_rtmp_ingest"):
                    order_expr = "CASE WHEN level IN ('ERROR','WARN') OR raw_line LIKE '%SQL_EXEC%' OR raw_line LIKE '%SUSPEND%' OR raw_line LIKE '%UPDATE_CHANNEL_FLAG%' THEN 0 ELSE 1 END, timestamp_utc ASC"
                else:
                    order_expr = "timestamp_utc ASC"
                sql = f"SELECT citation, timestamp_utc, {actor_col} AS actor, {summary_expr} AS summary FROM {tbl} WHERE {where} ORDER BY {order_expr} LIMIT 40"
                for row in conn.execute(sql, params).fetchall():
                    cit = row["citation"]
                    if cit in seen_citations:
                        continue
                    seen_citations.add(cit)
                    events.append(
                        TimelineEvent(
                            timestamp_utc=row["timestamp_utc"] or "",
                            source_type="log",
                            citation=cit,
                            actor=row["actor"],
                            summary=str(row["summary"])[:280],
                            entities=targets,
                            metadata={"table": tbl},
                        )
                    )
        finally:
            conn.close()

    events.sort(key=lambda e: (e.timestamp_utc, e.citation))
    return events[:limit]
