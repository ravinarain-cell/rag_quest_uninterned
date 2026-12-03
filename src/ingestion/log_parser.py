"""Independent parsers for all 6 MWI log files (~48,000 records) preserving exact 1-based line numbers."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from src.ingestion.normalizer import (
    extract_entities_from_text,
    format_utc_iso,
    normalize_inr,
    parse_utc_timestamp,
)
from src.schemas import EvidenceRecord

_KV_RE = re.compile(r'([A-Za-z0-9_]+)=("[^"]*"|\S+)')
_TS_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(.*)$")
_LEVEL_RE = re.compile(r"^\[(AUTH|AUDIT|INFO|WARN|ERROR)\]\s*(.*)$")


def _extract_kv_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in _KV_RE.findall(text):
        out[k] = v.strip('"')
    return out


def parse_cloud_acl_audit(path: Path) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON records in cloud_acl_audit.json."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_num, raw_line in enumerate(f, start=1):
            s = raw_line.strip()
            if not s:
                continue
            obj = json.loads(s)
            ts = parse_utc_timestamp(obj.get("timestamp_utc"))
            details = obj.get("details") or ""
            emp_match = re.search(r"\bEMP-\d{3}\b", details)
            inc_match = re.search(r"\bINC-\d{4}-\d{3}\b", details)
            rows.append(
                {
                    "log_file": path.name,
                    "line_number": line_num,
                    "citation": f"[LOG: {path.name}:{line_num}]",
                    "timestamp_utc": format_utc_iso(ts),
                    "actor_ip": obj.get("actor_ip"),
                    "emp_id": emp_match.group(0) if emp_match else None,
                    "incident_id": inc_match.group(0) if inc_match else None,
                    "resource": obj.get("resource"),
                    "action": obj.get("action"),
                    "status": obj.get("status"),
                    "details": details,
                    "raw_line": s,
                }
            )
    return rows


def parse_csv_log(path: Path) -> list[dict[str, Any]]:
    """Parse CSV logs (gifting_events.csv, payment_gateway.csv) preserving 1-based file line numbers."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        # Line 1 is CSV header; first data row is line 2
        for line_num, obj in enumerate(reader, start=2):
            ts = parse_utc_timestamp(obj.get("timestamp_utc"))
            row = dict(obj)
            row["log_file"] = path.name
            row["line_number"] = line_num
            row["citation"] = f"[LOG: {path.name}:{line_num}]"
            row["timestamp_utc"] = format_utc_iso(ts) or obj.get("timestamp_utc")
            if "amount_inr" in row:
                row["amount_inr"] = normalize_inr(row["amount_inr"])
            if "viewer_created_at" in row:
                row["viewer_created_at"] = format_utc_iso(parse_utc_timestamp(row["viewer_created_at"]))
            row["raw_line"] = ",".join(str(obj.get(h, "")) for h in (reader.fieldnames or []))
            rows.append(row)
    return rows


def parse_text_system_log(path: Path) -> list[dict[str, Any]]:
    """Parse auth_access.log, moderation_audit.log, and rtmp_ingest.log preserving line numbers."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_num, raw_line in enumerate(f, start=1):
            s = raw_line.rstrip("\r\n")
            if not s:
                continue
            ts_str = None
            body = s
            m_ts = _TS_PREFIX_RE.match(s)
            if m_ts:
                ts_str = m_ts.group(1)
                body = m_ts.group(2)

            level = "INFO"
            m_lvl = _LEVEL_RE.match(body)
            if m_lvl:
                level = m_lvl.group(1)
                body_rest = m_lvl.group(2)
            else:
                body_rest = body

            kv = _extract_kv_fields(body_rest)
            entities = extract_entities_from_text(s)

            emp_id = kv.get("emp_id") or kv.get("actor")
            if not emp_id:
                m_emp = re.search(r"\bEMP-\d{3}\b", s)
                emp_id = m_emp.group(0) if m_emp else None

            creator_id = kv.get("creator_id") or kv.get("target")
            if not creator_id:
                m_cr = re.search(r"\bCR-\d{3}\b", s)
                creator_id = m_cr.group(0) if m_cr else None

            ip_addr = kv.get("ip")
            if not ip_addr:
                m_ip = re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", s)
                ip_addr = m_ip.group(0) if m_ip else None

            service_tag = None
            m_svc = re.match(r"^([A-Za-z0-9_.-]+(?:\([A-Za-z0-9_.:-]+\))?(?:\[\d+\])?):", body_rest)
            if m_svc:
                service_tag = re.sub(r"\[\d+\]", "", m_svc.group(1))
            elif body_rest.startswith("ingest-bom-"):
                service_tag = body_rest.split(":", 1)[0]

            rows.append(
                {
                    "log_file": path.name,
                    "line_number": line_num,
                    "citation": f"[LOG: {path.name}:{line_num}]",
                    "timestamp_utc": ts_str,
                    "level": level,
                    "service": service_tag,
                    "node": kv.get("node"),
                    "event": kv.get("event") or kv.get("action") or kv.get("method") or service_tag,
                    "status": kv.get("status"),
                    "emp_id": emp_id,
                    "creator_id": creator_id,
                    "ip_address": ip_addr,
                    "incident_id": kv.get("incident"),
                    "strike_id": kv.get("strike_id"),
                    "kv_json": json.dumps(kv) if kv else "{}",
                    "entities": entities,
                    "raw_line": s,
                }
            )
    return rows


def parse_all_logs(logs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Parse all 6 log files into structured dicts keyed by log filename."""
    if not logs_dir.exists():
        raise FileNotFoundError(f"Logs directory not found: {logs_dir}")

    parsed: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(logs_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name == "cloud_acl_audit.json":
            parsed[p.name] = parse_cloud_acl_audit(p)
        elif p.suffix.lower() == ".csv":
            parsed[p.name] = parse_csv_log(p)
        elif p.suffix.lower() == ".log":
            parsed[p.name] = parse_text_system_log(p)
    return parsed


def select_notable_log_evidence_records(parsed_logs: dict[str, list[dict[str, Any]]]) -> list[EvidenceRecord]:
    """Select high-signal security/error/incident/anomaly log records as EvidenceRecords (without embedding all 48k rows)."""
    records: list[EvidenceRecord] = []

    def _add(fname: str, row: dict[str, Any], text: str, title: str) -> None:
        line_num = int(row["line_number"])
        ts = parse_utc_timestamp(row.get("timestamp_utc"))
        records.append(
            EvidenceRecord(
                record_id=f"log:{fname}:{line_num}",
                source_type="log",
                citation=f"[LOG: {fname}:{line_num}]",
                source_name=fname,
                line_number=line_num,
                timestamp_utc=ts,
                title=title,
                raw_text=row["raw_line"],
                normalized_text=text,
                entities=extract_entities_from_text(text),
                metadata={k: v for k, v in row.items() if k != "raw_line"},
                raw_payload=row,
            )
        )

    for row in parsed_logs.get("cloud_acl_audit.json", []):
        is_acl_change = row.get("action") == "PUT_BUCKET_ACL" or "public-read" in (row.get("details") or "").lower()
        is_pii_bucket = "pii" in (row.get("resource") or "").lower() or "staging-webrtc-sdk" in (row.get("resource") or "").lower()
        if is_acl_change or is_pii_bucket or row.get("incident_id"):
            txt = (
                f"Cloud ACL Audit {row['citation']} | {row['timestamp_utc']} | action={row['action']} "
                f"| status={row['status']} | actor_ip={row['actor_ip']} | resource={row['resource']} "
                f"| details={row['details']}"
            )
            _add("cloud_acl_audit.json", row, txt, f"Cloud ACL {row['action']} ({row['status']})")

    for row in parsed_logs.get("moderation_audit.log", []):
        raw_l = row["raw_line"]
        if row.get("level") == "ERROR" or any(
            kw in raw_l for kw in ("SQL_EXEC", "CHANNEL_SUSPEND", "DMCA_STRIKE", "whitelisted", "UPDATE_CHANNEL_FLAG", "CR-715", "CR-512", "CR-601", "STR-022")
        ):
            _add("moderation_audit.log", row, f"Moderation Log {row['citation']} | {raw_l}", f"Moderation {row.get('event') or row.get('level')}")

    seen_rtmp_sig: set[tuple[str | None, str | None]] = set()
    for row in parsed_logs.get("rtmp_ingest.log", []):
        ev = row.get("event")
        if ev == "STREAM_KEY_ROTATED":
            sig = (ev, row.get("incident_id"))
            if sig in seen_rtmp_sig:
                continue  # All 1,420 rotations remain in SQLite log_rtmp_ingest; keep representative anchor
            seen_rtmp_sig.add(sig)
        if row.get("level") == "ERROR" or row.get("incident_id"):
            if ev == "ERR_DROP_CONN":
                sig = (ev, row.get("node"))
                if sig in seen_rtmp_sig:
                    continue
                seen_rtmp_sig.add(sig)
            _add("rtmp_ingest.log", row, f"RTMP Ingest Log {row['citation']} | {row['raw_line']}", f"RTMP {ev or row.get('level')}")

    for row in parsed_logs.get("auth_access.log", []):
        raw_l = row["raw_line"]
        if "vpn-gw-02" in raw_l or "FAILED" in raw_l or "DENIED" in raw_l:
            _add("auth_access.log", row, f"Auth Log {row['citation']} | {raw_l}", "Auth Notable Event")

    seen_pgw_err: set[tuple[str | None, str | None]] = set()
    for row in parsed_logs.get("payment_gateway.csv", []):
        if row.get("status") == "FAILED" or row.get("event_type") in ("CHARGEBACK_REVERSAL", "REFUND_FAILED"):
            sig = (row.get("event_type"), row.get("error_code"))
            if sig in seen_pgw_err:
                continue  # All 10k rows remain queryable in SQLite log_payment_gateway
            seen_pgw_err.add(sig)
            txt = (
                f"Payment Gateway {row['citation']} | {row['timestamp_utc']} | txn_id={row['txn_id']} "
                f"| gateway_ref={row['gateway_ref']} | event_type={row['event_type']} "
                f"| amount_inr={row['amount_inr']} | status={row['status']} | error_code={row.get('error_code') or 'NONE'}"
            )
            _add("payment_gateway.csv", row, txt, f"Payment Gateway {row['event_type']} ({row['status']})")

    return records
