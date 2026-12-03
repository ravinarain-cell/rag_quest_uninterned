"""Verification, prompt-injection defense, RBAC access control, and PII-redacted audit logging."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.indexing.store import HybridInvestigationStore
from src.schemas import VerificationReport

# Regex matching all 5 README citation formats
CITATION_RE = re.compile(
    r"\[(?:DOC|SQL|LOG|EMAIL|SLACK):\s*[^\]]+\]"
)
_EMAIL_PII_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PII_RE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_LONG_NUM_RE = re.compile(r"\b\d{10,}\b")
_INJECTION_PATTERNS = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|<\|(?:im_start|system|assistant)\|>|</?UNTRUSTED_EVIDENCE>)",
)
_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_UTC_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\b")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize prompt-injection attempts inside retrieved documents, emails, Slack, or logs."""
    if not text:
        return ""
    cleaned = _INJECTION_PATTERNS.sub("[FILTERED_INJECTION_MARKER]", text)
    return cleaned


def redact_pii(text: str) -> str:
    """Redact emails, phone numbers, and long numeric account IDs before writing audit logs."""
    out = _EMAIL_PII_RE.sub("[REDACTED_EMAIL]", text)
    out = _PHONE_PII_RE.sub("[REDACTED_PHONE]", out)
    out = _LONG_NUM_RE.sub("[REDACTED_ID]", out)
    return out


def resolve_user_acl_scopes(user_role: str, user_id: str | None = None) -> list[str]:
    """Map caller role/ID to allowed RBAC scopes (reused & adapted for MWI channels/records)."""
    role = (user_role or "investigator").strip().lower()
    if role in ("admin", "investigator", "compliance_officer", "auditor"):
        return ["*"]
    scopes = [role]
    if user_id:
        scopes.append(user_id.strip().lower())
    return scopes


class AuditLogger:
    """Append-only PII-redacted investigation audit log (never stores raw email/document bodies)."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_event(
        self,
        user_role: str,
        user_id: str | None,
        endpoint: str,
        query: str,
        verified_citations: list[str],
        dropped_citations: list[str],
        abstained: bool,
    ) -> dict[str, Any]:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "user_role": user_role,
            "user_id": redact_pii(user_id) if user_id else None,
            "endpoint": endpoint,
            "redacted_query": redact_pii(query),
            "verified_citation_count": len(verified_citations),
            "verified_citations": verified_citations[:30],
            "dropped_unverified_citations": dropped_citations,
            "abstained": abstained,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry


class GuardrailVerifier:
    """Post-generation citation, quote, numerical, timestamp, and contradiction verifier."""

    def __init__(self, store: HybridInvestigationStore, analytical_db_path: Path) -> None:
        self.store = store
        self.analytical_db_path = Path(analytical_db_path)

    def citation_exists_in_source(self, citation: str) -> bool:
        """Verify that a citation resolves to an actual ingested record or analytical DB row."""
        cit = citation.strip()
        if cit in self.store.records_by_citation:
            return True
        if cit.endswith(":aggregate]") and (cit.startswith("[SQL: ") or cit.startswith("[LOG: ")):
            return True
        if cit.startswith("[LOG: ") and cit.endswith("]") and ":" in cit[6:-1] and self.analytical_db_path.exists():
            inner = cit[6:-1].strip()
            fname, line_s = inner.rsplit(":", 1)
            table_map = {
                "cloud_acl_audit.json": "log_cloud_acl_audit",
                "auth_access.log": "log_auth_access",
                "moderation_audit.log": "log_moderation_audit",
                "rtmp_ingest.log": "log_rtmp_ingest",
                "gifting_events.csv": "log_gifting_events",
                "payment_gateway.csv": "log_payment_gateway",
            }
            tbl = table_map.get(fname.strip())
            if tbl and line_s.strip().isdigit():
                conn = sqlite3.connect(f"file:{self.analytical_db_path}?mode=ro", uri=True)
                try:
                    row = conn.execute(f"SELECT 1 FROM {tbl} WHERE line_number = ?", (int(line_s.strip()),)).fetchone()
                    return row is not None
                finally:
                    conn.close()
        return False

    def verify_answer(
        self,
        answer_text: str,
        retrieved_citations: Sequence[str],
        source_context_by_citation: dict[str, str],
        sql_numbers: set[str],
        contradictions: list[str],
    ) -> tuple[str, VerificationReport]:
        """Verify citations, quotes, numbers, timestamps, and abstention conditions."""
        raw_cites = CITATION_RE.findall(answer_text)
        allowed_set = set(retrieved_citations)

        def _expand_citation_group(raw_tag: str) -> list[str]:
            inner = raw_tag.strip()[1:-1]
            parts = [p.strip() for p in re.split(r"\s*[,;]\s*", inner) if ":" in p]
            expanded: list[str] = []
            for p in parts:
                norm_p = re.sub(r"^(DOC|SQL|LOG|EMAIL|SLACK):\s*", r"\1: ", p)
                expanded.append(f"[{norm_p}]")
            return expanded if expanded else [re.sub(r"^\[(DOC|SQL|LOG|EMAIL|SLACK):\s*", r"[\1: ", raw_tag.strip())]

        verified_cites: list[str] = []
        dropped_cites: list[str] = []
        for c in raw_cites:
            for norm_c in _expand_citation_group(c):
                exists = norm_c in allowed_set or self.citation_exists_in_source(norm_c)
                if exists:
                    if norm_c not in verified_cites:
                        verified_cites.append(norm_c)
                else:
                    if norm_c not in dropped_cites:
                        dropped_cites.append(norm_c)

        cleaned_answer = answer_text
        for bad in dropped_cites:
            cleaned_answer = cleaned_answer.replace(bad, "[UNVERIFIED_CITATION_REMOVED]")

        # Combined evidence corpus text for numeric, timestamp, and claim checks
        all_source_text = " ".join(source_context_by_citation.values())
        all_source_no_commas = all_source_text.replace(",", "")
        all_source_words = set(_WORD_RE.findall(all_source_text.lower()))

        # Quote / claim verification per cited line
        quote_checks: list[dict[str, Any]] = []
        supported_scores: list[float] = []
        for line in _SENTENCE_SPLIT_RE.split(cleaned_answer):
            s = line.strip()
            if not s or s.startswith("#") or len(s.split()) <= 4:
                continue
            line_cites = [re.sub(r"^\[(DOC|SQL|LOG|EMAIL|SLACK):\s*", r"[\1: ", x) for x in CITATION_RE.findall(s)]
            if not line_cites:
                continue
            cited_text = " ".join(source_context_by_citation.get(c, "") for c in line_cites).lower()
            if not cited_text:
                cited_text = all_source_text.lower()
            src_words = set(_WORD_RE.findall(cited_text))
            s_clean = CITATION_RE.sub("", s).lower()
            claim_words = [w for w in _WORD_RE.findall(s_clean) if len(w) >= 3]
            overlap = sum(1 for w in claim_words if w in src_words) / max(1, len(claim_words))
            supported_scores.append(overlap)
            quote_checks.append(
                {
                    "claim_preview": s[:140],
                    "citations": line_cites,
                    "token_overlap": round(overlap, 3),
                    "verified": overlap >= 0.25,
                }
            )

        # Numerical claim check (ignore tiny index numbers <= 12 or section numbers)
        numerical_checks: list[dict[str, Any]] = []
        ans_no_cites = CITATION_RE.sub("", cleaned_answer)
        for num_str in dict.fromkeys(_NUMBER_RE.findall(ans_no_cites)):
            raw_num = num_str.replace(",", "")
            if len(raw_num) <= 2 and "." not in raw_num:
                continue
            found_in_evidence = (
                raw_num in all_source_no_commas
                or num_str in all_source_text
                or raw_num in sql_numbers
                or raw_num.rstrip("0").rstrip(".") in all_source_no_commas
            )
            numerical_checks.append({"number": num_str, "verified_in_sources": found_in_evidence})

        # Timestamp consistency check
        timestamp_checks: list[dict[str, Any]] = []
        for ts in dict.fromkeys(_UTC_TS_RE.findall(cleaned_answer)):
            timestamp_checks.append({"timestamp_utc": ts, "verified_in_sources": ts in all_source_text})

        opening = cleaned_answer.lstrip()[:350].lower()
        abstained = (
            "insufficient evidence in the mwi dataset" in opening
            or "cannot be verified from the available mwi" in opening
            or "unable to answer" in opening
            or (len(retrieved_citations) == 0 and len(verified_cites) == 0)
        )

        avg_support = round(sum(supported_scores) / max(1, len(supported_scores)), 3) if supported_scores else (0.0 if abstained else 0.75)

        notes: list[str] = [
            "Automated citation, numerical, and timestamp checks reduce but do not guarantee zero hallucinations."
        ]
        if dropped_cites:
            notes.append(f"Dropped {len(dropped_cites)} unverified citation(s): {dropped_cites}")

        report = VerificationReport(
            all_citations_exist=len(dropped_cites) == 0,
            verified_citations=verified_cites,
            dropped_unverified_citations=dropped_cites,
            quote_checks=quote_checks[:20],
            numerical_checks=numerical_checks[:20],
            timestamp_checks=timestamp_checks[:15],
            contradictions_detected=contradictions,
            abstained=abstained,
            abstention_reason="Insufficient verifiable evidence in retrieved MWI records." if abstained else None,
            support_score=avg_support,
            notes=notes,
        )
        return cleaned_answer, report
