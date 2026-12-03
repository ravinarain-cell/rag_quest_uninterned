"""Normalization utilities for UTC timestamps, INR amounts, entity IDs, and text."""

from __future__ import annotations

import html
import re
import unicodedata
from datetime import datetime, timezone

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Canonical entity regex patterns grounded in MWI dataset conventions
ENTITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "employee": re.compile(r"\bEMP-\d{3}\b"),
    "slack_user": re.compile(r"\bU-\d{3}\b"),
    "slack_channel": re.compile(r"\bCH-\d{2}\b"),
    "creator": re.compile(r"\bCR-\d{3}\b"),
    "agency": re.compile(r"\bAG-\d{2}\b"),
    "transaction": re.compile(r"\bTXN-\d{5}\b"),
    "payout": re.compile(r"\bPAY-\d{4}\b"),
    "incident": re.compile(r"\bINC-\d{4}-\d{3}\b"),
    "project": re.compile(r"\bPRJ-\d{2}\b"),
    "dmca_strike": re.compile(r"\bSTR-\d{3}\b"),
    "fraud_override": re.compile(r"\bOVR-\d{3}\b"),
    "gateway_ref": re.compile(r"\bPGW-\d{7}\b"),
    "viewer": re.compile(r"\bVWR-\d{4}\b"),
    "email_id": re.compile(r"\bEM-\d{4}\b"),
    "thread_id": re.compile(r"\bTHR-\d{4}\b"),
    "slack_msg": re.compile(r"\bSL-\d{4}\b"),
    "perm_id": re.compile(r"\bPERM-\d{4}\b"),
    "email_address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "s3_resource": re.compile(r"s3://[A-Za-z0-9._/-]+"),
}

_SUBJECT_PREFIX_RE = re.compile(
    r"^(?:\s*(?:re|fwd|fw)\s*(?:\[\d+\])?\s*:\s*)+",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Apply NFKC normalization, HTML unescaping, and standardized whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "<" in text and ">" in text and re.search(r"</?(?:p|div|br|span|html|body|table|tr|td|li|ul|a)\b", text, re.I):
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</(?:p|div|li|tr|h[1-6])>", "\n", text)
        text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def normalize_subject(subject: str) -> str:
    """Normalize email subjects by removing Re:/Fwd: prefixes."""
    norm = normalize_text(subject)
    norm = _SUBJECT_PREFIX_RE.sub("", norm)
    return _MULTI_SPACE_RE.sub(" ", norm).strip()


def parse_utc_timestamp(value: str | datetime | None) -> datetime | None:
    """Parse ISO-8601 or date string strictly into timezone-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def format_utc_iso(dt: datetime | None) -> str | None:
    """Format UTC datetime in dataset standard YYYY-MM-DDTHH:MM:SSZ."""
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_inr(value: float | int | str | None) -> float | None:
    """Parse Indian Rupee numeric or formatted strings (₹1,26,26,000 / INR 500.00) to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    s = str(value).strip()
    if not s:
        return None
    s = re.sub(r"(?i)(?:inr|rs\.?|₹|\s|,)", "", s)
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def format_inr(amount: float | int | None) -> str:
    """Format INR value deterministically."""
    if amount is None:
        return "N/A"
    return f"INR {float(amount):,.2f}"


def extract_entities_from_text(text: str) -> list[str]:
    """Extract canonical dataset entity IDs, emails, IPs, and S3 URIs in deterministic order."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for etype, pat in ENTITY_PATTERNS.items():
        for match in pat.findall(text):
            val = match.lower() if etype == "email_address" else match
            if val not in seen:
                seen.add(val)
                found.append(val)
    return found
