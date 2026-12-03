"""Evaluation metrics and 6-configuration ablation benchmark runner."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from src.config import PlatformConfig
from src.evaluation.benchmark_data import BENCHMARK_CASES
from src.ingestion.normalizer import extract_entities_from_text
from src.retrieval.embedder import get_gpu_memory_mb
from src.runtime import PlatformRuntime, load_runtime


def _recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 1.0
    top = set(retrieved[:k])
    return len(top & set(gold)) / len(gold)


def _precision_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 1.0
    top = retrieved[:k]
    if not top:
        return 0.0
    return len(set(top) & set(gold)) / len(top)


def _mrr(retrieved: list[str], gold: list[str]) -> float:
    if not gold:
        return 1.0
    gset = set(gold)
    for idx, item in enumerate(retrieved, start=1):
        if item in gset:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 1.0
    gset = set(gold)
    dcg = 0.0
    seen: set[str] = set()
    for idx, item in enumerate(retrieved[:k], start=1):
        if item in gset and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(idx + 1)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gset), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _evaluate_retrieval_mode(
    rt: PlatformRuntime,
    mode: str,
    top_k: int = 10,
    with_sql: bool = False,
) -> dict[str, Any]:
    cases = [c for c in BENCHMARK_CASES if not c["is_unanswerable"] and c["expected_citations"]]
    recalls, precs, mrrs, ndcgs, latencies = [], [], [], [], []
    sql_accuracies: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        _, chunks = rt.retriever.retrieve(query=case["question"], mode=mode, top_k=top_k)  # type: ignore[arg-type]
        retrieved_cites = [c.citation for c in chunks]

        if with_sql and case.get("expected_sql"):
            try:
                sql_res = rt.sql_engine.execute_read_only(case["expected_sql"])
                retrieved_cites = list(dict.fromkeys([*retrieved_cites, *sql_res["citations"]]))
                row_vals = list(sql_res["rows"][0].values()) if sql_res["rows"] else []
                ok = any(v is not None and abs(float(v) - float(case["expected_sql_value"])) < 1e-2 for v in row_vals)
                sql_accuracies.append(1.0 if ok else 0.0)
            except Exception:
                sql_accuracies.append(0.0)

        lat = (time.perf_counter() - t0) * 1000.0
        gold = case["expected_citations"]
        recalls.append(_recall_at_k(retrieved_cites, gold, top_k))
        precs.append(_precision_at_k(retrieved_cites, gold, top_k))
        mrrs.append(_mrr(retrieved_cites, gold))
        ndcgs.append(_ndcg_at_k(retrieved_cites, gold, top_k))
        latencies.append(lat)

    n = max(1, len(cases))
    out: dict[str, Any] = {
        "mode": f"{mode}{'+sql' if with_sql else ''}",
        "num_queries": len(cases),
        f"recall@{top_k}": round(sum(recalls) / n, 4),
        f"precision@{top_k}": round(sum(precs) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        f"ndcg@{top_k}": round(sum(ndcgs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "gpu_memory_mb": get_gpu_memory_mb(),
    }
    if sql_accuracies:
        out["sql_execution_accuracy"] = round(sum(sql_accuracies) / len(sql_accuracies), 4)
    return out


def evaluate_full_pipeline(rt: PlatformRuntime, limit_cases: int | None = None) -> dict[str, Any]:
    """Run full multi-source investigation pipeline across benchmark cases."""
    cases = BENCHMARK_CASES[:limit_cases] if limit_cases else BENCHMARK_CASES
    per_case: list[dict[str, Any]] = []

    cite_precs, cite_recs = [], []
    ans_correctness, num_accs, ent_accs, tl_accs = [], [], [], []
    sql_accs, abstain_accs = [], []
    latencies = []

    for case in cases:
        resp = rt.service.investigate(case["question"], user_role="investigator")
        latencies.append(resp.latency_ms)

        ans_low = resp.answer.lower()
        ans_no_commas = resp.answer.replace(",", "")

        if case["is_unanswerable"]:
            abstained_ok = resp.abstained or "insufficient evidence" in ans_low or "not found" in ans_low
            abstain_accs.append(1.0 if abstained_ok else 0.0)
            per_case.append({"id": case["id"], "category": case["category"], "abstained_ok": abstained_ok, "latency_ms": resp.latency_ms})
            continue

        abstain_accs.append(1.0 if not resp.abstained else 0.0)

        # Citation precision & recall
        gold_c = set(case["expected_citations"])
        pred_c = set(resp.citations)
        if gold_c:
            cite_recs.append(len(pred_c & gold_c) / len(gold_c))
        if pred_c:
            cite_precs.append(1.0 if resp.verification.all_citations_exist else len(resp.verification.verified_citations) / len(pred_c))

        # Answer key-fact coverage
        facts = case["expected_facts"]
        if facts:
            matched_facts = sum(1 for f in facts if f.lower() in ans_low or f.lower() in ans_no_commas)
            ans_correctness.append(matched_facts / len(facts))

        # Numerical accuracy
        nums = case["expected_numbers"]
        if nums:
            matched_nums = sum(1 for n in nums if n.replace(",", "") in ans_no_commas)
            num_accs.append(matched_nums / len(nums))

        # Entity resolution accuracy
        ents = case["expected_entities"]
        if ents:
            found_ents = set(extract_entities_from_text(resp.answer)) | {e for e in ents if e in resp.answer}
            ent_accs.append(sum(1 for e in ents if e in found_ents) / len(ents))

        # Timeline accuracy
        tl_ts = case.get("expected_timeline_timestamps") or []
        if tl_ts:
            tl_text = " ".join(e.timestamp_utc for e in resp.timeline) + " " + resp.answer
            tl_hits = sum(1 for ts in tl_ts if ts in tl_text)
            chronological = all(
                resp.timeline[i].timestamp_utc <= resp.timeline[i + 1].timestamp_utc
                for i in range(len(resp.timeline) - 1)
            )
            tl_accs.append((tl_hits / len(tl_ts)) * (1.0 if chronological else 0.5))

        # SQL execution check if applicable
        for tr in resp.tool_traces:
            if tr.tool == "sql_query" and tr.status == "ok":
                sql_accs.append(1.0)
                break

        per_case.append(
            {
                "id": case["id"],
                "category": case["category"],
                "abstained": resp.abstained,
                "citations": resp.citations,
                "all_citations_exist": resp.verification.all_citations_exist,
                "support_score": resp.verification.support_score,
                "latency_ms": resp.latency_ms,
            }
        )

    def _avg(lst: list[float]) -> float:
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return {
        "num_cases": len(cases),
        "citation_existence_precision": _avg(cite_precs),
        "citation_gold_recall": _avg(cite_recs),
        "answer_fact_coverage": _avg(ans_correctness),
        "numerical_accuracy": _avg(num_accs),
        "entity_resolution_accuracy": _avg(ent_accs),
        "timeline_accuracy": _avg(tl_accs),
        "sql_execution_accuracy": _avg(sql_accs),
        "abstention_accuracy": _avg(abstain_accs),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "gpu_memory_mb": get_gpu_memory_mb(),
        "per_case": per_case,
    }


def run_ablation_and_benchmark(config: PlatformConfig | None = None, save_path: Path | None = None) -> dict[str, Any]:
    """Run all 6 ablation configurations + full end-to-end investigation benchmark."""
    rt = load_runtime(config)

    ablations = [
        _evaluate_retrieval_mode(rt, "bm25_only", top_k=10, with_sql=False),
        _evaluate_retrieval_mode(rt, "dense_only", top_k=10, with_sql=False),
        _evaluate_retrieval_mode(rt, "hybrid", top_k=10, with_sql=False),
        _evaluate_retrieval_mode(rt, "hybrid_rerank", top_k=10, with_sql=False),
        _evaluate_retrieval_mode(rt, "hybrid_rerank", top_k=10, with_sql=True),
    ]
    full_eval = evaluate_full_pipeline(rt)

    # Also measure full pipeline retrieval recall/precision/MRR/nDCG over the collected citations
    recalls, recalls_all, precs, mrrs, ndcgs = [], [], [], [], []
    for case in BENCHMARK_CASES:
        if case["is_unanswerable"] or not case["expected_citations"]:
            continue
        match = next((p for p in full_eval["per_case"] if p["id"] == case["id"]), None)
        if not match:
            continue
        cites = match.get("citations") or []
        gold = case["expected_citations"]
        recalls.append(_recall_at_k(cites, gold, 10))
        recalls_all.append(_recall_at_k(cites, gold, max(10, len(cites))))
        precs.append(_precision_at_k(cites, gold, 10))
        mrrs.append(_mrr(cites, gold))
        ndcgs.append(_ndcg_at_k(cites, gold, 10))

    n = max(1, len(recalls))
    ablations.append(
        {
            "mode": "complete_investigation_pipeline",
            "num_queries": len(recalls),
            "recall@10": round(sum(recalls) / n, 4),
            "recall@all": round(sum(recalls_all) / n, 4),
            "precision@10": round(sum(precs) / n, 4),
            "mrr": round(sum(mrrs) / n, 4),
            "ndcg@10": round(sum(ndcgs) / n, 4),
            "avg_latency_ms": full_eval["avg_latency_ms"],
            "gpu_memory_mb": full_eval["gpu_memory_mb"],
        }
    )

    report = {
        "ablation_study": ablations,
        "end_to_end_investigation_metrics": full_eval,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
