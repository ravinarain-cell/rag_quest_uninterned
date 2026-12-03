"""Independent SQLite parser extracting all 11 MWI tables with primary-key citations."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from src.ingestion.normalizer import (
    extract_entities_from_text,
    format_inr,
    format_utc_iso,
    normalize_inr,
    parse_utc_timestamp,
)
from src.schemas import EvidenceRecord

# Explicit timestamp column mapping observed from mwi_enterprise.db
_TABLE_TS_COL: dict[str, str] = {
    "agencies": "created_at",
    "channel_status": "updated_at",
    "dmca_strikes": "issued_at",
    "fraud_overrides": "created_at",
    "incidents": "detected_at",
    "payouts": "paid_at",
    "projects": "target_date",
    "role_permissions": "granted_at",
    "transactions": "created_at",
}

_INR_COLS = {"gross_inr", "platform_fee_inr", "net_inr", "amount_inr"}


def inspect_sqlite_schema(db_path: Path) -> dict[str, dict[str, Any]]:
    """Inspect and return actual SQLite table schemas, primary keys, foreign keys, and row counts."""
    schema: dict[str, dict[str, Any]] = {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for table in tables:
            cols_info = cur.execute(f'PRAGMA table_info("{table}")').fetchall()
            fks = cur.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            count = cur.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            pks = [c[1] for c in cols_info if c[5] > 0]
            schema[table] = {
                "row_count": count,
                "primary_key": pks[0] if pks else cols_info[0][1],
                "columns": [{"name": c[1], "type": c[2], "notnull": bool(c[3]), "pk": bool(c[5])} for c in cols_info],
                "foreign_keys": [
                    {"column": fk[3], "ref_table": fk[2], "ref_column": fk[4]} for fk in fks
                ],
            }
    finally:
        conn.close()
    return schema


def parse_sqlite_database(db_path: Path) -> tuple[dict[str, dict[str, Any]], list[EvidenceRecord]]:
    """Parse every row of all SQLite tables into canonical EvidenceRecord objects."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    schema = inspect_sqlite_schema(db_path)
    records: list[EvidenceRecord] = []

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        for table, info in schema.items():
            pk_col = info["primary_key"]
            ts_col = _TABLE_TS_COL.get(table)
            rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            for row in rows:
                payload = dict(row)
                pk_val = str(payload[pk_col])
                citation = f"[SQL: {table}:{pk_val}]"

                ts_dt = parse_utc_timestamp(payload.get(ts_col)) if ts_col else None
                norm_parts: list[str] = [f"SQLite Table {table} ({pk_col}={pk_val}):"]
                for k, v in payload.items():
                    if v is None:
                        continue
                    if k in _INR_COLS:
                        inr = normalize_inr(v)
                        norm_parts.append(f"{k}={format_inr(inr)}")
                    elif k.endswith("_at") or k == "target_date":
                        dt_v = parse_utc_timestamp(v)
                        norm_parts.append(f"{k}={format_utc_iso(dt_v) or v}")
                    else:
                        norm_parts.append(f"{k}={v}")

                raw_text = f"{table} {pk_col}={pk_val} | " + " | ".join(
                    f"{k}={v}" for k, v in payload.items()
                )
                normalized_text = " ".join(norm_parts)
                entities = extract_entities_from_text(normalized_text)

                records.append(
                    EvidenceRecord(
                        record_id=f"sql:{table}:{pk_val}",
                        source_type="sqlite",
                        citation=citation,
                        source_name=table,
                        primary_key=pk_val,
                        timestamp_utc=ts_dt,
                        title=f"{table}:{pk_val}",
                        raw_text=raw_text,
                        normalized_text=normalized_text,
                        entities=entities,
                        metadata={
                            "table": table,
                            "primary_key_col": pk_col,
                            "primary_key": pk_val,
                        },
                        raw_payload=payload,
                    )
                )
    finally:
        conn.close()

    return schema, records
