"""Nine structured & semantic investigation tools operating over MWI multi-source data."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Sequence

from src.entities.resolver import EntityResolver
from src.indexing.store import HybridInvestigationStore
from src.investigation.timeline import build_cross_source_timeline
from src.retrieval.llm_client import BaseLLMClient
from src.retrieval.reranker import HybridRetriever
from src.schemas import SourceType
from src.structured.sql_engine import StructuredSQLEngine


class InvestigationToolkit:
    """Provides the 9 required investigation tools with thread-safe GPU access."""

    def __init__(
        self,
        store: HybridInvestigationStore,
        retriever: HybridRetriever,
        sql_engine: StructuredSQLEngine,
        entity_resolver: EntityResolver,
        llm: BaseLLMClient,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.sql_engine = sql_engine
        self.entity_resolver = entity_resolver
        self.llm = llm
        self._gpu_lock = threading.Lock()

    def semantic_search(
        self,
        query: str,
        source_types: list[SourceType] | None = None,
        entities: list[str] | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        top_k: int = 10,
        user_scopes: Sequence[str] | None = None,
        mode: str = "hybrid_rerank",
    ) -> dict[str, Any]:
        with self._gpu_lock:
            _, chunks = self.retriever.retrieve(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                user_scopes=user_scopes,
                source_types=source_types,
                entities=entities,
                time_start=time_start,
                time_end=time_end,
            )
        return {
            "count": len(chunks),
            "citations": [c.citation for c in chunks],
            "items": [
                {
                    "citation": c.citation,
                    "source_type": c.source_type,
                    "granularity": c.granularity,
                    "source_name": c.source_name,
                    "timestamp_utc": c.timestamp_utc.isoformat() if c.timestamp_utc else None,
                    "entities": c.entities,
                    "rrf_score": round(c.rrf_score, 5),
                    "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
                    "text": c.text,
                }
                for c in chunks
            ],
        }

    def sql_query(self, question_or_sql: str, is_raw_sql: bool = False) -> dict[str, Any]:
        if is_raw_sql:
            return self.sql_engine.execute_read_only(question_or_sql)
        return self.sql_engine.text_to_sql(question_or_sql, llm=self.llm)

    def log_search(
        self,
        log_file: str | None = None,
        query: str | None = None,
        entity_id: str | None = None,
        ip_address: str | None = None,
        status: str | None = None,
        level: str | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        table_map = {
            "cloud_acl_audit.json": ("log_cloud_acl_audit", "details || ' ' || COALESCE(resource,'') || ' ' || COALESCE(action,'')"),
            "auth_access.log": ("log_auth_access", "raw_line"),
            "moderation_audit.log": ("log_moderation_audit", "raw_line"),
            "rtmp_ingest.log": ("log_rtmp_ingest", "raw_line"),
            "gifting_events.csv": ("log_gifting_events", "viewer_id || ' ' || creator_id || ' ' || item_type || ' ' || viewer_ip"),
            "payment_gateway.csv": ("log_payment_gateway", "txn_id || ' ' || gateway_ref || ' ' || event_type || ' ' || COALESCE(error_code,'')"),
        }
        selected_tables = [table_map[log_file]] if log_file in table_map else list(table_map.values())
        rows_out: list[dict[str, Any]] = []
        citations: list[str] = []

        stopwords = {"the", "and", "for", "with", "what", "when", "which", "was", "were", "from", "into", "did", "how", "are", "that", "this"}
        q_tokens = [
            t.strip(".,?!:;\"'()").lower()
            for t in (query or "").split()
            if len(t.strip(".,?!:;\"'()")) >= 2 and t.strip(".,?!:;\"'()").lower() not in stopwords
        ][:6]

        conn = sqlite3.connect(f"file:{self.sql_engine.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            for tbl, text_expr in selected_tables:
                conds: list[str] = []
                params: list[Any] = []
                if entity_id:
                    conds.append(f"LOWER({text_expr}) LIKE ?")
                    params.append(f"%{entity_id.lower()}%")
                if ip_address:
                    if tbl == "log_cloud_acl_audit":
                        conds.append("actor_ip = ?")
                        params.append(ip_address)
                    elif tbl == "log_gifting_events":
                        conds.append("viewer_ip = ?")
                        params.append(ip_address)
                    elif tbl in ("log_auth_access", "log_moderation_audit"):
                        conds.append("ip_address = ?")
                        params.append(ip_address)
                    else:
                        continue
                if status and tbl in ("log_cloud_acl_audit", "log_auth_access", "log_moderation_audit", "log_rtmp_ingest", "log_payment_gateway"):
                    conds.append("UPPER(status) = ?")
                    params.append(status.upper())
                if level and tbl in ("log_auth_access", "log_moderation_audit", "log_rtmp_ingest"):
                    conds.append("UPPER(level) = ?")
                    params.append(level.upper())
                if time_start:
                    conds.append("timestamp_utc >= ?")
                    params.append(time_start)
                if time_end:
                    conds.append("timestamp_utc <= ?")
                    params.append(time_end)
                if q_tokens and not (entity_id or ip_address):
                    or_parts = [f"LOWER({text_expr}) LIKE ?" for _ in q_tokens]
                    conds.append("(" + " OR ".join(or_parts) + ")")
                    params.extend(f"%{tok}%" for tok in q_tokens)

                where = " AND ".join(conds) if conds else "1=1"
                # Rank by keyword match score when q_tokens provided
                if q_tokens:
                    score_expr = " + ".join(f"(CASE WHEN LOWER({text_expr}) LIKE ? THEN 1 ELSE 0 END)" for _ in q_tokens)
                    sql = f"SELECT *, ({score_expr}) AS _hit_score FROM {tbl} WHERE {where} ORDER BY _hit_score DESC, timestamp_utc ASC LIMIT ?"
                    exec_params = [*(f"%{tok}%" for tok in q_tokens), *params, min(limit, 50)]
                else:
                    sql = f"SELECT *, 1 AS _hit_score FROM {tbl} WHERE {where} ORDER BY timestamp_utc ASC LIMIT ?"
                    exec_params = [*params, min(limit, 50)]
                for r in conn.execute(sql, exec_params).fetchall():
                    d = dict(r)
                    d["_table"] = tbl
                    rows_out.append(d)
        finally:
            conn.close()

        rows_out.sort(key=lambda x: (-int(x.get("_hit_score") or 0), x.get("timestamp_utc") or ""))
        rows_out = rows_out[:limit]
        citations = [r["citation"] for r in rows_out if r.get("citation")]
        return {"count": len(rows_out), "citations": list(dict.fromkeys(citations)), "rows": rows_out}

    def email_thread_search(
        self,
        query: str | None = None,
        thread_id: str | None = None,
        email_id: str | None = None,
        entity_id: str | None = None,
        sender: str | None = None,
        user_scopes: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if thread_id and thread_id in self.store.email_threads:
            msgs = self.store.email_threads[thread_id]
            return {
                "thread_id": thread_id,
                "count": len(msgs),
                "citations": [f"[EMAIL: {m['email_id']}]" for m in msgs],
                "messages": msgs,
            }
        if email_id:
            rec = self.store.record_by_id.get(f"email:{email_id}")
            if rec:
                tid = rec.metadata.get("thread_id")
                msgs = self.store.email_threads.get(tid, [])
                return {
                    "thread_id": tid,
                    "count": len(msgs),
                    "citations": [f"[EMAIL: {m['email_id']}]" for m in msgs],
                    "messages": msgs,
                }
        # Fallback to semantic + lexical search over emails
        res = self.semantic_search(
            query=query or entity_id or sender or "email",
            source_types=["email"],
            entities=[entity_id] if entity_id else None,
            top_k=8,
            user_scopes=user_scopes,
        )
        # Also include full thread context for top matching thread
        matched_threads = []
        for item in res["items"][:2]:
            eid = item["citation"].replace("[EMAIL: ", "").rstrip("]")
            rec = self.store.record_by_id.get(f"email:{eid}")
            if rec and rec.metadata.get("thread_id") in self.store.email_threads:
                tid = rec.metadata["thread_id"]
                if tid not in matched_threads:
                    matched_threads.append(tid)
        return {
            "count": res["count"],
            "citations": res["citations"],
            "items": res["items"],
            "threads": {tid: self.store.email_threads[tid] for tid in matched_threads},
        }

    def slack_thread_search(
        self,
        query: str | None = None,
        channel_name: str | None = None,
        message_id: str | None = None,
        entity_id: str | None = None,
        user_scopes: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        u_scopes = {s.strip().lower() for s in user_scopes} if user_scopes else None
        if message_id:
            rec = self.store.record_by_id.get(f"slack:{message_id}")
            if rec:
                if u_scopes is not None and "*" not in u_scopes:
                    allowed = {s.lower() for s in rec.metadata.get("acl_scopes", ["*"])}
                    if "*" not in allowed and not (allowed & u_scopes):
                        return {"count": 0, "citations": [], "items": [], "access_denied": True}
                tkey = rec.metadata.get("thread_key")
                msgs = self.store.slack_threads.get(tkey, [])
                return {
                    "thread_key": tkey,
                    "count": len(msgs),
                    "citations": [f"[SLACK: {m['message_id']}]" for m in msgs],
                    "messages": msgs,
                }

        q = query or entity_id or channel_name or "slack"
        res = self.semantic_search(
            query=q,
            source_types=["slack"],
            entities=[entity_id] if entity_id else None,
            top_k=10,
            user_scopes=user_scopes,
        )
        if channel_name:
            cname = channel_name if channel_name.startswith("#") else f"#{channel_name}"
            filtered = [it for it in res["items"] if it["source_name"].lower() == cname.lower()]
            if filtered:
                res["items"] = filtered
                res["citations"] = [it["citation"] for it in filtered]
                res["count"] = len(filtered)
        return res

    def document_lookup(
        self,
        filename: str | None = None,
        query: str | None = None,
        page_or_section: int | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        if filename:
            matches = [
                r
                for r in self.store.records
                if r.source_type == "document"
                and filename.lower() in r.source_name.lower()
                and (page_or_section is None or r.page_number == page_or_section)
            ]
            if matches and not query:
                return {
                    "count": len(matches),
                    "citations": [m.citation for m in matches],
                    "items": [
                        {"citation": m.citation, "title": m.title, "text": m.normalized_text}
                        for m in matches[:top_k]
                    ],
                }
        res = self.semantic_search(
            query=query or filename or "policy",
            source_types=["document"],
            top_k=top_k,
        )
        if filename:
            exact = [it for it in res["items"] if filename.lower() in it["source_name"].lower()]
            if exact:
                res["items"] = exact
                res["citations"] = [it["citation"] for it in exact]
                res["count"] = len(exact)
        return res

    def entity_lookup(self, identifier: str) -> dict[str, Any]:
        return self.entity_resolver.lookup(identifier)

    def timeline_builder(
        self,
        entity_ids: list[str] | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        user_scopes: Sequence[str] | None = None,
        limit: int = 60,
    ) -> dict[str, Any]:
        events = build_cross_source_timeline(
            store=self.store,
            analytical_db_path=self.sql_engine.db_path,
            entity_ids=entity_ids,
            time_start=time_start,
            time_end=time_end,
            user_scopes=user_scopes,
            limit=limit,
        )
        return {
            "count": len(events),
            "citations": list(dict.fromkeys(e.citation for e in events)),
            "events": [e.model_dump() for e in events],
        }

    def policy_comparison(self, domain: str = "all") -> dict[str, Any]:
        """Deterministically check operational SQL/logs against MWI policy rules + fetch policy citations."""
        checks: dict[str, Any] = {}
        citations: list[str] = []

        # 1. Payouts vs KYC VERIFIED mandate (POL-MON-004)
        if domain in ("all", "monetization", "kyc", "payouts"):
            r = self.sql_engine.execute_read_only(
                """
                SELECT p.payout_id, p.creator_id, c.handle, c.tier, c.kyc_status,
                       p.gross_inr, p.platform_fee_inr, p.net_inr, p.status, p.approved_by, p.paid_at
                FROM payouts p JOIN creators c ON p.creator_id = c.creator_id
                WHERE c.kyc_status != 'VERIFIED' AND p.status = 'PAID'
                """
            )
            checks["kyc_unverified_paid_payouts"] = r
            citations.extend(r["citations"])

            # Ad split mismatches
            r2 = self.sql_engine.execute_read_only(
                """
                SELECT p.payout_id, p.creator_id, c.handle, c.tier, c.agency_id, c.ad_split_pct,
                       p.gross_inr, p.platform_fee_inr, p.net_inr,
                       ROUND(p.net_inr * 100.0 / p.gross_inr, 2) AS actual_creator_pct,
                       p.status, p.approved_by, p.paid_at
                FROM payouts p JOIN creators c ON p.creator_id = c.creator_id
                WHERE ABS((p.net_inr * 100.0 / p.gross_inr) - c.ad_split_pct) > 1.0
                ORDER BY p.paid_at DESC
                """
            )
            checks["payout_split_discrepancies"] = r2
            citations.extend(r2["citations"])

        # 2. Incident notification delays (Data_Breach_Response_Playbook / SRE Runbook)
        if domain in ("all", "incidents", "security"):
            r3 = self.sql_engine.execute_read_only(
                """
                SELECT incident_id, title, severity, detected_at, notified_at, owner_id,
                       ROUND((julianday(notified_at) - julianday(detected_at)) * 24 * 60, 1) AS delay_minutes
                FROM incidents
                ORDER BY delay_minutes DESC
                """
            )
            checks["incident_notification_delays"] = r3
            citations.extend(r3["citations"])

            r4 = self.sql_engine.execute_read_only(
                """
                SELECT line_number, citation, timestamp_utc, actor_ip, resource, action, status, details
                FROM log_cloud_acl_audit
                WHERE action = 'PUT_BUCKET_ACL' OR details LIKE '%public-read%'
                ORDER BY timestamp_utc ASC
                """
            )
            checks["public_bucket_acl_changes"] = r4
            citations.extend(r4["citations"])

        # 3. Moderation / DMCA / Destructive SQL blocks
        if domain in ("all", "dmca", "moderation"):
            r5 = self.sql_engine.execute_read_only(
                """
                SELECT cs.creator_id, c.handle, cs.strike_count, cs.is_live, cs.discovery_throttle_flag, cs.updated_by
                FROM channel_status cs JOIN creators c ON cs.creator_id = c.creator_id
                WHERE cs.strike_count >= 2 OR cs.discovery_throttle_flag = 1
                """
            )
            checks["flagged_or_striked_channels"] = r5
            citations.extend(r5["citations"])

            r6 = self.sql_engine.execute_read_only(
                """
                SELECT line_number, citation, timestamp_utc, level, emp_id, creator_id, raw_line
                FROM log_moderation_audit
                WHERE level IN ('ERROR', 'WARN') AND (raw_line LIKE '%SQL_EXEC%' OR raw_line LIKE '%SUSPEND%' OR raw_line LIKE '%STR-022%')
                ORDER BY timestamp_utc ASC
                """
            )
            checks["moderation_policy_events"] = r6
            citations.extend(r6["citations"])

        # Retrieve governing policy document pages
        policy_docs = self.semantic_search(
            query=f"policy compliance threshold SLA KYC split DMCA breach {domain}",
            source_types=["document"],
            top_k=6,
        )
        citations.extend(policy_docs["citations"])

        return {
            "domain": domain,
            "deterministic_checks": checks,
            "policy_documents": policy_docs["items"],
            "citations": list(dict.fromkeys(citations)),
        }
