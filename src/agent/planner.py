"""Pydantic-validated Agentic Query Planner with bounded multi-hop state machine."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from src.agent.tools import InvestigationToolkit
from src.ingestion.normalizer import extract_entities_from_text
from src.retrieval.llm_client import BaseLLMClient
from src.schemas import PlannedToolCall, QueryPlan, ToolExecutionTrace

_PLANNER_SYSTEM_PROMPT = """You are the Query Planner for the Media Wave Interactive (MWI) Enterprise Investigation Platform.
Decompose the user's question into a bounded multi-step Pydantic QueryPlan using the available tools:
- semantic_search: Hybrid dense+BM25+cross-encoder search over documents, emails, Slack, and notable logs. Args: {"query": str, "source_types": list|null, "entities": list|null, "top_k": int}
- sql_query: Schema-aware read-only SQLite query over 11 enterprise tables + 6 indexed log tables (48k rows). Args: {"question_or_sql": str, "is_raw_sql": false}
- log_search: Filterable search over auth_access.log, cloud_acl_audit.json, gifting_events.csv, moderation_audit.log, payment_gateway.csv, rtmp_ingest.log. Args: {"log_file": str|null, "query": str|null, "entity_id": str|null, "status": str|null, "level": str|null}
- email_thread_search: Fetch full email threads or search emails + attachments. Args: {"query": str|null, "thread_id": str|null, "email_id": str|null, "entity_id": str|null}
- slack_thread_search: Search Slack messages/threads (RBAC-filtered). Args: {"query": str|null, "channel_name": str|null, "entity_id": str|null}
- document_lookup: Lookup policies, SOPs, runbooks, postmortems, financial reports. Args: {"filename": str|null, "query": str|null}
- entity_lookup: Resolve employee/creator/agency/transaction/incident/IP/Slack IDs and neighborhood. Args: {"identifier": str}
- timeline_builder: Reconstruct UTC chronological timeline across all sources. Args: {"entity_ids": list[str], "time_start": str|null, "time_end": str|null}
- policy_comparison: Compare DB/log records deterministically against KYC, ad-split, SLA, DMCA, and security policies. Args: {"domain": "all"|"monetization"|"incidents"|"dmca"}

Rules:
1. Keep plans tight and purposeful (2 to 5 steps). Assign identical `parallel_group` (e.g. 0) to independent steps, and higher `parallel_group` + `depends_on` to follow-up steps.
2. Always include `sql_query` for counts, aggregations, financial totals, reconciliation, or timestamp lags.
3. Always include `policy_comparison` or `document_lookup` when policy compliance or SLA rules are involved.
4. Always include `timeline_builder` when chronological reconstruction or incident response is asked.
5. Set `query_type` accurately."""


def build_heuristic_plan(question: str) -> QueryPlan:
    """Deterministic fallback QueryPlan when LLM planning is disabled or fails validation."""
    q = question.strip()
    ql = q.lower()
    entities = extract_entities_from_text(q)

    steps: list[PlannedToolCall] = []
    step_idx = 1

    def _add(tool: Any, rationale: str, args: dict[str, Any], pg: int = 0, deps: list[str] | None = None) -> str:
        nonlocal step_idx
        sid = f"S{step_idx}"
        step_idx += 1
        steps.append(PlannedToolCall(step_id=sid, tool=tool, rationale=rationale, arguments=args, parallel_group=pg, depends_on=deps or []))
        return sid

    for ent in entities[:2]:
        _add("entity_lookup", f"Resolve canonical identity and cross-source links for {ent}", {"identifier": ent}, pg=0)

    is_sql = any(w in ql for w in ("how many", "total", "sum", "average", "count", "highest", "top ", "list all", "reconcil", "mismatch", "gross", "net", "fee", "delay", "minutes"))
    is_policy = any(w in ql for w in ("policy", "violat", "complian", "kyc", "sla", "threshold", "allowed", "split", "dmca", "sop", "rule"))
    is_timeline = any(w in ql for w in ("timeline", "chronolog", "sequence", "when did", "before", "after", "incident", "response"))
    is_logs = any(w in ql for w in ("log", "acl", "s3", "bucket", "ip ", "10.42.", "gateway", "pg_err", "sql_exec", "purge", "rtmp", "gifting"))

    if is_sql:
        _add("sql_query", "Run deterministic SQL aggregation/reconciliation", {"question_or_sql": q, "is_raw_sql": False}, pg=0)
    if is_policy:
        domain = "monetization" if any(w in ql for w in ("kyc", "payout", "split", "fee")) else ("incidents" if any(w in ql for w in ("inc-", "sla", "breach", "bucket")) else "all")
        _add("policy_comparison", "Compare DB/logs against MWI policy rules", {"domain": domain}, pg=0)
    if is_logs:
        _add("log_search", "Search structured audit & system logs", {"query": q, "entity_id": entities[0] if entities else None}, pg=0)

    _add("semantic_search", "Retrieve top hybrid-reranked evidence across docs, emails, Slack, and notable logs", {"query": q, "top_k": 10}, pg=0)

    if is_timeline or entities:
        _add("timeline_builder", "Reconstruct UTC timeline across sources", {"entity_ids": entities}, pg=1, deps=["S1"] if steps else [])

    qtype: Any = "multi_source_investigation"
    if is_timeline:
        qtype = "timeline_reconstruction"
    elif is_policy:
        qtype = "policy_compliance"
    elif is_sql and not entities:
        qtype = "sql_aggregation"

    return QueryPlan(
        query_type=qtype,
        decomposed_subquestions=[q],
        target_entities=entities,
        steps=steps[:6],
        requires_multi_hop=len(steps) > 1,
    )


class AgenticInvestigationPlanner:
    """Explicit bounded state machine: Plan -> Parallel/Sequential Tool Execution -> Sufficiency Check -> Iterate."""

    def __init__(self, toolkit: InvestigationToolkit, llm: BaseLLMClient, max_iterations: int = 2) -> None:
        self.toolkit = toolkit
        self.llm = llm
        self.max_iterations = max_iterations

    def create_plan(self, question: str) -> QueryPlan:
        try:
            plan = self.llm.generate_structured(
                system_prompt=_PLANNER_SYSTEM_PROMPT,
                user_prompt=f"USER INVESTIGATION QUESTION:\n{question}",
                schema=QueryPlan,
                temperature=0.0,
                max_retries=1,
            )
            if not plan.steps:
                return build_heuristic_plan(question)
            if not any(s.tool == "semantic_search" for s in plan.steps):
                plan.steps.append(
                    PlannedToolCall(
                        step_id=f"S{len(plan.steps) + 1}",
                        tool="semantic_search",
                        rationale="Ensure supporting policies, emails, Slack, and notable logs are retrieved alongside structured queries",
                        arguments={"query": question, "top_k": 10},
                        parallel_group=0,
                    )
                )
            return plan
        except Exception:
            return build_heuristic_plan(question)

    def _run_tool(self, step: PlannedToolCall, user_scopes: Sequence[str] | None) -> tuple[dict[str, Any], ToolExecutionTrace]:
        t0 = time.perf_counter()
        args = dict(step.arguments)
        try:
            if step.tool == "semantic_search":
                out = self.toolkit.semantic_search(
                    query=str(args.get("query") or ""),
                    source_types=args.get("source_types"),
                    entities=args.get("entities"),
                    time_start=args.get("time_start"),
                    time_end=args.get("time_end"),
                    top_k=int(args.get("top_k") or 10),
                    user_scopes=user_scopes,
                )
            elif step.tool == "sql_query":
                out = self.toolkit.sql_query(
                    question_or_sql=str(args.get("question_or_sql") or args.get("query") or ""),
                    is_raw_sql=bool(args.get("is_raw_sql", False)),
                )
            elif step.tool == "log_search":
                out = self.toolkit.log_search(
                    log_file=args.get("log_file"),
                    query=args.get("query"),
                    entity_id=args.get("entity_id"),
                    ip_address=args.get("ip_address"),
                    status=args.get("status"),
                    level=args.get("level"),
                    time_start=args.get("time_start"),
                    time_end=args.get("time_end"),
                )
            elif step.tool == "email_thread_search":
                out = self.toolkit.email_thread_search(
                    query=args.get("query"),
                    thread_id=args.get("thread_id"),
                    email_id=args.get("email_id"),
                    entity_id=args.get("entity_id"),
                    sender=args.get("sender"),
                    user_scopes=user_scopes,
                )
            elif step.tool == "slack_thread_search":
                out = self.toolkit.slack_thread_search(
                    query=args.get("query"),
                    channel_name=args.get("channel_name"),
                    message_id=args.get("message_id"),
                    entity_id=args.get("entity_id"),
                    user_scopes=user_scopes,
                )
            elif step.tool == "document_lookup":
                out = self.toolkit.document_lookup(
                    filename=args.get("filename"),
                    query=args.get("query"),
                    page_or_section=args.get("page_or_section"),
                )
            elif step.tool == "entity_lookup":
                out = self.toolkit.entity_lookup(str(args.get("identifier") or ""))
            elif step.tool == "timeline_builder":
                out = self.toolkit.timeline_builder(
                    entity_ids=args.get("entity_ids"),
                    time_start=args.get("time_start"),
                    time_end=args.get("time_end"),
                    user_scopes=user_scopes,
                )
            elif step.tool == "policy_comparison":
                out = self.toolkit.policy_comparison(domain=str(args.get("domain") or "all"))
            else:
                raise ValueError(f"Unsupported tool: {step.tool}")

            cites = list(out.get("citations") or [])
            cnt = int(out.get("count") or out.get("row_count") or (1 if out.get("found") else 0))
            trace = ToolExecutionTrace(
                step_id=step.step_id,
                tool=step.tool,
                arguments=args,
                status="ok",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                result_count=cnt,
                citations_found=cites[:30],
                summary=f"{step.tool} returned {cnt} item(s)",
            )
            return out, trace
        except Exception as exc:
            trace = ToolExecutionTrace(
                step_id=step.step_id,
                tool=step.tool,
                arguments=args,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
                summary=f"{step.tool} failed: {exc}",
            )
            return {"error": str(exc), "citations": []}, trace

    def execute_plan(
        self,
        question: str,
        user_scopes: Sequence[str] | None = None,
        plan_override: QueryPlan | None = None,
    ) -> dict[str, Any]:
        """Execute QueryPlan in parallel groups, check evidence sufficiency, and run bounded follow-up hop."""
        plan = plan_override or self.create_plan(question)
        traces: list[ToolExecutionTrace] = []
        outputs: dict[str, dict[str, Any]] = {}
        all_citations: list[str] = []

        # Group steps by parallel_group ascending
        groups: dict[int, list[PlannedToolCall]] = {}
        for st in plan.steps:
            groups.setdefault(st.parallel_group, []).append(st)

        for pg in sorted(groups):
            batch = groups[pg]
            if len(batch) == 1:
                out, tr = self._run_tool(batch[0], user_scopes)
                outputs[batch[0].step_id] = out
                traces.append(tr)
                all_citations.extend(tr.citations_found)
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(batch))) as pool:
                    futures = [(st, pool.submit(self._run_tool, st, user_scopes)) for st in batch]
                    for st, fut in futures:
                        out, tr = fut.result()
                        outputs[st.step_id] = out
                        traces.append(tr)
                        all_citations.extend(tr.citations_found)

        # Bounded iteration 2: Evidence sufficiency check & entity/resource-discovery hop
        discovered_entities: list[str] = list(plan.target_entities)
        for out in outputs.values():
            txt = str(out)[:6000]
            for ent in extract_entities_from_text(txt):
                if ent not in discovered_entities and not ent.startswith(("EM-", "SL-", "THR-")):
                    discovered_entities.append(ent)
            for m in re.finditer(r"s3://([A-Za-z0-9._-]+)|(ingest-bom-\d{2})", txt):
                val = m.group(1) or m.group(2)
                if val and val not in discovered_entities:
                    discovered_entities.append(val)

        has_timeline = any(tr.tool == "timeline_builder" and tr.result_count > 0 for tr in traces)
        has_sufficient = len(set(all_citations)) >= 2

        if self.max_iterations >= 2 and discovered_entities and (not has_sufficient or not has_timeline or plan.requires_multi_hop):
            follow_step = PlannedToolCall(
                step_id="S_HOP2_TIMELINE",
                tool="timeline_builder",
                rationale="Bounded second-hop cross-source timeline enrichment for discovered entities and resources",
                arguments={"entity_ids": discovered_entities[:6], "limit": 50},
                parallel_group=99,
            )
            out, tr = self._run_tool(follow_step, user_scopes)
            outputs[follow_step.step_id] = out
            traces.append(tr)
            all_citations.extend(tr.citations_found)

        return {
            "plan": plan,
            "outputs": outputs,
            "traces": traces,
            "citations": list(dict.fromkeys(all_citations)),
            "discovered_entities": discovered_entities,
        }
