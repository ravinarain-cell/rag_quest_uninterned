"""Multi-source data ingestion pipeline orchestrating all parsers and persisting canonical artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import PlatformConfig
from src.ingestion.comms_parser import parse_emails_and_attachments, parse_slack_workspace
from src.ingestion.document_parser import parse_documents_directory
from src.ingestion.log_parser import parse_all_logs, select_notable_log_evidence_records
from src.ingestion.sqlite_parser import parse_sqlite_database
from src.schemas import EvidenceRecord


@dataclass
class IngestionBundle:
    """In-memory output of multi-source dataset ingestion."""

    sqlite_schema: dict[str, dict[str, Any]]
    sqlite_records: list[EvidenceRecord]
    document_records: list[EvidenceRecord]
    email_records: list[EvidenceRecord]
    email_threads: dict[str, list[dict[str, Any]]]
    slack_records: list[EvidenceRecord]
    slack_channels: dict[str, dict[str, Any]]
    slack_users: dict[str, dict[str, Any]]
    slack_threads: dict[str, list[dict[str, Any]]]
    parsed_logs: dict[str, list[dict[str, Any]]]
    notable_log_records: list[EvidenceRecord]

    @property
    def all_evidence_records(self) -> list[EvidenceRecord]:
        return [
            *self.document_records,
            *self.email_records,
            *self.slack_records,
            *self.sqlite_records,
            *self.notable_log_records,
        ]


def run_multi_source_ingestion(config: PlatformConfig) -> IngestionBundle:
    """Parse all 5 dataset modalities independently and persist normalized JSONL artifacts."""
    ds = Path(config.dataset_dir)
    out_dir = Path(config.artifacts_dir) / "ingested"
    out_dir.mkdir(parents=True, exist_ok=True)

    sqlite_schema, sqlite_records = parse_sqlite_database(ds / "database" / "mwi_enterprise.db")
    document_records = parse_documents_directory(ds / "documents")
    email_records, email_threads = parse_emails_and_attachments(ds / "emails")
    slack_records, slack_channels, slack_users, slack_threads = parse_slack_workspace(ds / "slack")
    parsed_logs = parse_all_logs(ds / "logs")
    notable_log_records = select_notable_log_evidence_records(parsed_logs)

    # Persist canonical evidence records & metadata
    (out_dir / "sqlite_schema.json").write_text(json.dumps(sqlite_schema, indent=2), encoding="utf-8")
    (out_dir / "email_threads.json").write_text(json.dumps(email_threads, indent=2), encoding="utf-8")
    (out_dir / "slack_channels.json").write_text(json.dumps(slack_channels, indent=2), encoding="utf-8")
    (out_dir / "slack_users.json").write_text(json.dumps(slack_users, indent=2), encoding="utf-8")
    (out_dir / "slack_threads.json").write_text(json.dumps(slack_threads, indent=2), encoding="utf-8")

    with (out_dir / "evidence_records.jsonl").open("w", encoding="utf-8") as f:
        for rec in [
            *document_records,
            *email_records,
            *slack_records,
            *sqlite_records,
            *notable_log_records,
        ]:
            f.write(rec.model_dump_json() + "\n")

    inventory = {
        "sqlite_tables": {t: info["row_count"] for t, info in sqlite_schema.items()},
        "document_records": len(document_records),
        "email_records": len(email_records),
        "email_threads": len(email_threads),
        "slack_records": len(slack_records),
        "slack_threads": len(slack_threads),
        "log_row_counts": {k: len(v) for k, v in parsed_logs.items()},
        "notable_log_records": len(notable_log_records),
    }
    (out_dir / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    return IngestionBundle(
        sqlite_schema=sqlite_schema,
        sqlite_records=sqlite_records,
        document_records=document_records,
        email_records=email_records,
        email_threads=email_threads,
        slack_records=slack_records,
        slack_channels=slack_channels,
        slack_users=slack_users,
        slack_threads=slack_threads,
        parsed_logs=parsed_logs,
        notable_log_records=notable_log_records,
    )
