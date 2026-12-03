"""Token-aware multi-granularity chunking (300-500 tokens, 50-token overlap) across all MWI sources."""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import Any

from src.config import ChunkingConfig
from src.ingestion.normalizer import extract_entities_from_text, format_utc_iso, parse_utc_timestamp
from src.ingestion.pipeline import IngestionBundle
from src.schemas import EvidenceRecord, IndexChunk

_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TSV_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)


@lru_cache(maxsize=1)
def _get_tiktoken_encoder():
    try:
        import tiktoken  # type: ignore

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken if available, else calibrated word/punctuation approximation."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, int(round(len(_WORD_OR_PUNCT_RE.findall(text)) * 1.15)))


def build_tsv_text(text: str) -> str:
    """Normalize text into space-separated lexical tokens for BM25/tsvector indexing."""
    return " ".join(_TSV_TOKEN_RE.findall(text.lower()))


def chunk_text_with_overlap(
    text: str,
    prefix: str,
    config: ChunkingConfig,
) -> list[tuple[str, str, int]]:
    """Split `text` into overlapping 300-500 token chunks prefixed with source metadata."""
    cleaned = text.strip()
    if not cleaned:
        return []

    prefix_str = f"{prefix}\n" if (config.include_metadata_prefix and prefix) else ""
    prefix_tokens = count_tokens(prefix_str) if prefix_str else 0
    effective_max = max(80, config.max_tokens - prefix_tokens)

    if count_tokens(cleaned) <= effective_max:
        full = f"{prefix_str}{cleaned}"
        return [(cleaned, full, count_tokens(full))]

    segments = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(cleaned) if seg.strip()]
    if not segments:
        segments = [cleaned]

    chunks: list[tuple[str, str, int]] = []
    current_segs: list[str] = []
    current_tokens = 0

    for seg in segments:
        seg_tokens = count_tokens(seg)
        if seg_tokens > effective_max:
            if current_segs:
                raw_chunk = " ".join(current_segs).strip()
                full = f"{prefix_str}{raw_chunk}"
                chunks.append((raw_chunk, full, count_tokens(full)))
                current_segs = []
                current_tokens = 0

            words = seg.split()
            word_buf: list[str] = []
            for w in words:
                candidate = " ".join([*word_buf, w])
                if count_tokens(candidate) > effective_max and word_buf:
                    raw_chunk = " ".join(word_buf)
                    full = f"{prefix_str}{raw_chunk}"
                    chunks.append((raw_chunk, full, count_tokens(full)))
                    overlap_words = max(0, int(config.overlap_tokens * 0.75))
                    word_buf = word_buf[-overlap_words:] if overlap_words else []
                word_buf.append(w)
            if word_buf:
                current_segs = [" ".join(word_buf)]
                current_tokens = count_tokens(current_segs[0])
            continue

        if current_tokens + seg_tokens > effective_max and current_segs:
            raw_chunk = " ".join(current_segs).strip()
            full = f"{prefix_str}{raw_chunk}"
            chunks.append((raw_chunk, full, count_tokens(full)))

            overlap_segs: list[str] = []
            overlap_toks = 0
            for prev_seg in reversed(current_segs):
                pt = count_tokens(prev_seg)
                if overlap_toks + pt <= config.overlap_tokens:
                    overlap_segs.insert(0, prev_seg)
                    overlap_toks += pt
                else:
                    break
            current_segs = [*overlap_segs, seg]
            current_tokens = overlap_toks + seg_tokens
        else:
            current_segs.append(seg)
            current_tokens += seg_tokens

    if current_segs:
        raw_chunk = " ".join(current_segs).strip()
        full = f"{prefix_str}{raw_chunk}"
        chunks.append((raw_chunk, full, count_tokens(full)))

    return chunks


def _make_chunk(
    chunk_id: str,
    rec: EvidenceRecord,
    granularity: Any,
    group_id: str,
    idx: int,
    prefix: str,
    raw_seg: str,
    full_text: str,
    tok_count: int,
    acl_scopes: list[str] | None = None,
) -> IndexChunk:
    ents = sorted(set(rec.entities) | set(extract_entities_from_text(full_text)))
    return IndexChunk(
        chunk_id=chunk_id,
        record_id=rec.record_id,
        source_type=rec.source_type,
        granularity=granularity,
        citation=rec.citation,
        source_name=rec.source_name,
        group_id=group_id,
        chunk_index=idx,
        timestamp_utc=rec.timestamp_utc,
        metadata_prefix=prefix,
        raw_text=raw_seg,
        text=full_text,
        tsv_text=build_tsv_text(full_text),
        token_count=tok_count,
        entities=ents,
        acl_scopes=acl_scopes or rec.metadata.get("acl_scopes") or ["*"],
        metadata=rec.metadata,
    )


def build_multi_granularity_chunks(bundle: IngestionBundle, config: ChunkingConfig) -> list[IndexChunk]:
    """Build multi-granularity IndexChunks across Documents, Emails, Slack, Incidents, and Notable Logs."""
    chunks: list[IndexChunk] = []

    # 1. Documents (pages / sections -> 300-480 token chunks with 50-token overlap)
    doc_pages_by_file: dict[str, list[EvidenceRecord]] = defaultdict(list)
    for rec in bundle.document_records:
        doc_pages_by_file[rec.source_name].append(rec)
        prefix = f"Document: {rec.source_name} | Ref: {rec.citation}"
        if rec.metadata.get("section_title"):
            prefix += f" | Section: {rec.metadata['section_title']}"
        pieces = chunk_text_with_overlap(rec.normalized_text, prefix, config)
        for idx, (raw_seg, full_text, tok) in enumerate(pieces):
            chunks.append(
                _make_chunk(
                    chunk_id=f"{rec.record_id}__c{idx}",
                    rec=rec,
                    granularity="doc_section",
                    group_id=rec.source_name,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                )
            )

    # 1b. Document-level summary chunk for each of the 30 documents (title + opening lines + entities)
    for fname, recs in sorted(doc_pages_by_file.items()):
        first_rec = recs[0]
        all_ents = sorted({e for r in recs for e in r.entities})
        overview_snippet = " ".join(r.normalized_text[:280] for r in recs[:3])
        prefix = f"Document Overview: {fname} | Pages/Sections: {len(recs)} | Ref: {first_rec.citation}"
        body = f"Entities mentioned: {', '.join(all_ents[:25])}\nKey Excerpts: {overview_snippet}"
        for idx, (raw_seg, full_text, tok) in enumerate(chunk_text_with_overlap(body, prefix, config)):
            chunks.append(
                _make_chunk(
                    chunk_id=f"docsum:{fname}__{idx}",
                    rec=first_rec,
                    granularity="doc_summary",
                    group_id=fname,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                )
            )

    # 2. Individual Emails & Attachments
    email_by_id = {r.primary_key: r for r in bundle.email_records}
    for rec in bundle.email_records:
        tid = rec.metadata.get("thread_id", rec.primary_key)
        prefix = f"Email {rec.primary_key} | Thread: {tid} | Citation: {rec.citation}"
        pieces = chunk_text_with_overlap(rec.normalized_text, prefix, config)
        for idx, (raw_seg, full_text, tok) in enumerate(pieces):
            chunks.append(
                _make_chunk(
                    chunk_id=f"{rec.record_id}__c{idx}",
                    rec=rec,
                    granularity="email",
                    group_id=tid,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                )
            )

    # 2b. Email Thread Summaries
    for tid, msgs in sorted(bundle.email_threads.items()):
        last_em = email_by_id.get(msgs[-1]["email_id"]) or bundle.email_records[0]
        participants = sorted({m["sender"] for m in msgs} | {r for m in msgs for r in m["recipients"]})
        cite_list = " ".join(f"[EMAIL: {m['email_id']}]" for m in msgs)
        prefix = f"Email Thread Summary | Thread: {tid} | Subject: {msgs[0]['subject_norm']} | Citations: {cite_list}"
        lines = [f"Participants: {', '.join(participants)}", f"Time span: {msgs[0]['timestamp_utc']} to {msgs[-1]['timestamp_utc']}"]
        for m in msgs:
            lines.append(f"- [EMAIL: {m['email_id']}] ({m['timestamp_utc']}, {m['sender']}): {m['clean_body'][:240]}")
        body = "\n".join(lines)
        for idx, (raw_seg, full_text, tok) in enumerate(chunk_text_with_overlap(body, prefix, config)):
            chunks.append(
                _make_chunk(
                    chunk_id=f"ethsum:{tid}__{idx}",
                    rec=last_em,
                    granularity="email_thread_summary",
                    group_id=tid,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                    acl_scopes=["*", *participants],
                )
            )

    # 3. Individual Slack Messages & Slack Thread Summaries
    slack_by_id = {r.primary_key: r for r in bundle.slack_records}
    for rec in bundle.slack_records:
        tkey = rec.metadata.get("thread_key", rec.primary_key)
        prefix = f"Slack {rec.primary_key} | Channel: {rec.source_name} | Citation: {rec.citation}"
        pieces = chunk_text_with_overlap(rec.normalized_text, prefix, config)
        for idx, (raw_seg, full_text, tok) in enumerate(pieces):
            chunks.append(
                _make_chunk(
                    chunk_id=f"{rec.record_id}__c{idx}",
                    rec=rec,
                    granularity="slack_message",
                    group_id=tkey,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                )
            )

    for tkey, msgs in sorted(bundle.slack_threads.items()):
        if len(msgs) < 2:
            continue  # Single-message threads are already represented cleanly at message granularity
        root_rec = slack_by_id.get(msgs[0]["message_id"])
        if root_rec is None:
            continue
        cite_list = " ".join(f"[SLACK: {m['message_id']}]" for m in msgs)
        prefix = f"Slack Thread Summary | Channel: {msgs[0]['channel_name']} | Thread: {msgs[0]['thread_ts']} | Citations: {cite_list}"
        lines = [f"- [SLACK: {m['message_id']}] ({m['timestamp_utc']}, {m['user_name']} / {m['emp_id']}): {m['text']}" for m in msgs]
        body = "\n".join(lines)
        for idx, (raw_seg, full_text, tok) in enumerate(chunk_text_with_overlap(body, prefix, config)):
            chunks.append(
                _make_chunk(
                    chunk_id=f"slsum:{tkey}__{idx}",
                    rec=root_rec,
                    granularity="slack_thread_summary",
                    group_id=tkey,
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                    acl_scopes=msgs[0]["acl_scopes"],
                )
            )

    # 4. Incident Summaries (high-value cross-source anchors from SQLite incidents)
    for rec in bundle.sqlite_records:
        if rec.source_name == "incidents":
            p = rec.raw_payload
            det = parse_utc_timestamp(p.get("detected_at"))
            notif = parse_utc_timestamp(p.get("notified_at"))
            delay_min = round((notif - det).total_seconds() / 60.0, 1) if (det and notif) else None
            prefix = f"Incident Summary | {p['incident_id']} | Severity: {p['severity']} | Citation: {rec.citation}"
            body = (
                f"Title: {p['title']} | Owner: {p['owner_id']} | Detected: {p['detected_at']} | "
                f"Notified: {p['notified_at']} | Notification Delay Minutes: {delay_min}"
            )
            chunks.append(
                _make_chunk(
                    chunk_id=f"incsum:{p['incident_id']}",
                    rec=rec,
                    granularity="incident_summary",
                    group_id=p["incident_id"],
                    idx=0,
                    prefix=prefix,
                    raw_seg=body,
                    full_text=f"{prefix}\n{body}",
                    tok_count=count_tokens(f"{prefix}\n{body}"),
                )
            )

    # 5. Selective Notable Log Event Summaries & Log Windows (NOT blindly embedding all 48k rows)
    log_windows: dict[tuple[str, str], list[EvidenceRecord]] = defaultdict(list)
    for rec in bundle.notable_log_records:
        day = format_utc_iso(rec.timestamp_utc)[:10] if rec.timestamp_utc else "unknown"
        log_windows[(rec.source_name, day)].append(rec)
        # Individual high-severity / security events get direct semantic chunks
        is_high_signal = (
            rec.metadata.get("action") == "PUT_BUCKET_ACL"
            or rec.metadata.get("level") in ("ERROR", "WARN")
            or rec.metadata.get("event") in ("SQL_EXEC", "CHANNEL_SUSPEND", "DMCA_STRIKE_LOGGED", "UPDATE_CHANNEL_FLAG", "STREAM_KEY_ROTATED")
            or "whitelisted" in rec.raw_text.lower()
            or "public-read" in rec.raw_text.lower()
            or rec.metadata.get("event_type") in ("CHARGEBACK_REVERSAL", "REFUND_FAILED")
        )
        if is_high_signal:
            prefix = f"Notable Log Event | File: {rec.source_name} | Citation: {rec.citation}"
            full_text = f"{prefix}\n{rec.normalized_text}"
            chunks.append(
                _make_chunk(
                    chunk_id=f"{rec.record_id}__ev",
                    rec=rec,
                    granularity="log_event_summary",
                    group_id=f"{rec.source_name}:{day}",
                    idx=0,
                    prefix=prefix,
                    raw_seg=rec.normalized_text,
                    full_text=full_text,
                    tok_count=count_tokens(full_text),
                )
            )

    # Daily log window summaries per log file for broader anomaly context
    for (fname, day), recs in sorted(log_windows.items()):
        anchor = recs[0]
        prefix = f"Log Window Summary | File: {fname} | Date: {day} | Notable Events: {len(recs)}"
        lines = [f"- {r.citation} {r.normalized_text[:200]}" for r in recs[:12]]
        body = "\n".join(lines)
        for idx, (raw_seg, full_text, tok) in enumerate(chunk_text_with_overlap(body, prefix, config)):
            chunks.append(
                _make_chunk(
                    chunk_id=f"logwin:{fname}:{day}__{idx}",
                    rec=anchor,
                    granularity="log_window",
                    group_id=f"{fname}:{day}",
                    idx=idx,
                    prefix=prefix,
                    raw_seg=raw_seg,
                    full_text=full_text,
                    tok_count=tok,
                )
            )

    return chunks
