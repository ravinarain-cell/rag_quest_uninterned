"""Independent parsers for corporate emails (with attachments) and Slack conversations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ingestion.normalizer import (
    extract_entities_from_text,
    format_utc_iso,
    normalize_subject,
    normalize_text,
    parse_utc_timestamp,
)
from src.schemas import EvidenceRecord


def parse_emails_and_attachments(emails_dir: Path) -> tuple[list[EvidenceRecord], dict[str, list[dict[str, Any]]]]:
    """Parse emails.json and linked attachment files into canonical EvidenceRecords."""
    emails_path = emails_dir / "emails.json"
    if not emails_path.exists():
        raise FileNotFoundError(f"emails.json not found: {emails_path}")

    raw_emails = json.loads(emails_path.read_text(encoding="utf-8"))
    att_dir = emails_dir / "attachments"

    records: list[EvidenceRecord] = []
    threads: dict[str, list[dict[str, Any]]] = {}

    for em in raw_emails:
        email_id = em["email_id"]
        thread_id = em.get("thread_id") or email_id
        ts = parse_utc_timestamp(em.get("timestamp_utc"))
        sender = (em.get("sender") or "").strip().lower()
        recipients = [r.strip().lower() for r in (em.get("recipients") or []) if r]
        cc = [r.strip().lower() for r in (em.get("cc") or []) if r]
        subject = em.get("subject") or ""
        subject_norm = normalize_subject(subject)
        raw_body = em.get("body") or ""
        clean_body = normalize_text(raw_body)
        att_names = list(em.get("attachments") or [])

        attachment_texts: list[dict[str, str]] = []
        for fname in att_names:
            att_path = att_dir / fname
            if att_path.exists():
                att_raw = att_path.read_text(encoding="utf-8", errors="replace")
                att_clean = normalize_text(att_raw)
                attachment_texts.append({"filename": fname, "raw_text": att_raw, "clean_text": att_clean})

        combined_text = (
            f"Email {email_id} | Thread: {thread_id} | Timestamp: {format_utc_iso(ts)}\n"
            f"From: {sender}\nTo: {', '.join(recipients)}"
            + (f"\nCC: {', '.join(cc)}" if cc else "")
            + f"\nSubject: {subject}\n\n{clean_body}"
        )
        if attachment_texts:
            for att in attachment_texts:
                combined_text += f"\n\n[Attachment: {att['filename']}]\n{att['clean_text']}"

        participants = sorted({sender, *recipients, *cc} - {""})
        entities = extract_entities_from_text(combined_text)

        rec = EvidenceRecord(
            record_id=f"email:{email_id}",
            source_type="email",
            citation=f"[EMAIL: {email_id}]",
            source_name="emails.json",
            primary_key=email_id,
            timestamp_utc=ts,
            title=subject,
            raw_text=raw_body,
            normalized_text=combined_text,
            entities=entities,
            metadata={
                "email_id": email_id,
                "thread_id": thread_id,
                "sender": sender,
                "recipients": recipients,
                "cc": cc,
                "participants": participants,
                "subject": subject,
                "subject_norm": subject_norm,
                "attachments": att_names,
                "attachment_contents": attachment_texts,
                "acl_scopes": ["*", *participants],
            },
            raw_payload=em,
        )
        records.append(rec)
        threads.setdefault(thread_id, []).append(
            {
                "email_id": email_id,
                "timestamp_utc": format_utc_iso(ts),
                "sender": sender,
                "recipients": recipients,
                "cc": cc,
                "subject": subject,
                "subject_norm": subject_norm,
                "clean_body": clean_body,
                "attachments": attachment_texts,
                "entities": entities,
            }
        )

    for tid in threads:
        threads[tid].sort(key=lambda x: (x["timestamp_utc"] or "", x["email_id"]))

    return records, threads


def parse_slack_workspace(
    slack_dir: Path,
) -> tuple[list[EvidenceRecord], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Parse Slack channels.json, users.json, and messages.json preserving privacy & threads."""
    channels_raw = json.loads((slack_dir / "channels.json").read_text(encoding="utf-8"))
    users_raw = json.loads((slack_dir / "users.json").read_text(encoding="utf-8"))
    messages_raw = json.loads((slack_dir / "messages.json").read_text(encoding="utf-8"))

    channels_by_id: dict[str, dict[str, Any]] = {c["channel_id"]: c for c in channels_raw}
    users_by_id: dict[str, dict[str, Any]] = {u["user_id"]: u for u in users_raw}

    records: list[EvidenceRecord] = []
    threads: dict[str, list[dict[str, Any]]] = {}

    for msg in messages_raw:
        msg_id = msg["message_id"]
        ch_id = msg["channel_id"]
        ch = channels_by_id.get(ch_id, {})
        ch_name = msg.get("channel_name") or ch.get("channel_name") or ch_id
        is_private = bool(ch.get("is_private", False))
        user_id = msg["user_id"]
        emp_id = msg.get("emp_id") or users_by_id.get(user_id, {}).get("emp_id")
        user_info = users_by_id.get(user_id, {})
        user_email = (user_info.get("email") or "").lower()
        user_name = user_info.get("name") or user_info.get("display_name") or user_id
        thread_ts = msg.get("thread_ts") or msg.get("timestamp_utc")
        thread_key = f"{ch_id}:{thread_ts}"
        ts = parse_utc_timestamp(msg.get("timestamp_utc"))
        raw_text = msg.get("text") or ""
        clean_text = normalize_text(raw_text)

        if is_private:
            member_uids = ch.get("member_user_ids") or []
            acl_scopes = sorted(
                {
                    uid
                    for uid in member_uids
                }
                | {
                    users_by_id[uid]["emp_id"]
                    for uid in member_uids
                    if uid in users_by_id and users_by_id[uid].get("emp_id")
                }
                | {
                    users_by_id[uid]["email"].lower()
                    for uid in member_uids
                    if uid in users_by_id and users_by_id[uid].get("email")
                }
            )
        else:
            acl_scopes = ["*"]

        norm_text = (
            f"Slack {msg_id} | Channel: {ch_name} ({'private' if is_private else 'public'}) | "
            f"Thread: {thread_ts} | Timestamp: {format_utc_iso(ts)} | "
            f"Author: {user_name} ({user_id}, {emp_id}, {user_email})\n{clean_text}"
        )
        entities = extract_entities_from_text(norm_text)

        rec = EvidenceRecord(
            record_id=f"slack:{msg_id}",
            source_type="slack",
            citation=f"[SLACK: {msg_id}]",
            source_name=ch_name,
            primary_key=msg_id,
            timestamp_utc=ts,
            title=f"{ch_name} ({user_name})",
            raw_text=raw_text,
            normalized_text=norm_text,
            entities=entities,
            metadata={
                "message_id": msg_id,
                "channel_id": ch_id,
                "channel_name": ch_name,
                "is_private": is_private,
                "thread_ts": thread_ts,
                "thread_key": thread_key,
                "is_thread_reply": bool(msg.get("is_thread_reply", False)),
                "user_id": user_id,
                "emp_id": emp_id,
                "user_name": user_name,
                "user_email": user_email,
                "acl_scopes": acl_scopes,
            },
            raw_payload=msg,
        )
        records.append(rec)
        threads.setdefault(thread_key, []).append(
            {
                "message_id": msg_id,
                "channel_id": ch_id,
                "channel_name": ch_name,
                "is_private": is_private,
                "thread_ts": thread_ts,
                "timestamp_utc": format_utc_iso(ts),
                "user_id": user_id,
                "emp_id": emp_id,
                "user_name": user_name,
                "text": clean_text,
                "entities": entities,
                "acl_scopes": acl_scopes,
            }
        )

    for tk in threads:
        threads[tk].sort(key=lambda x: (x["timestamp_utc"] or "", x["message_id"]))

    return records, channels_by_id, users_by_id, threads
