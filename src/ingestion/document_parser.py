"""Independent document parsers for PDF, DOCX, Markdown, and plain-text files."""

from __future__ import annotations

import re
from pathlib import Path

from src.ingestion.normalizer import extract_entities_from_text, normalize_text
from src.schemas import EvidenceRecord

_DOC_HEADER_ID_RE = re.compile(r"\b(?:POL|STD|SOP|PLB|MKT|HR|PM|SEC|OPS|ARC|SPC|MIN|FIN|PRD)-[A-Z0-9-]+\b")


def _parse_pdf_pages(path: Path) -> list[EvidenceRecord]:
    import pymupdf

    records: list[EvidenceRecord] = []
    with pymupdf.open(path) as doc:
        total_pages = len(doc)
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            norm_text = normalize_text(raw_text)
            if not norm_text:
                continue
            citation = f"[DOC: {path.name}#p{page_num}]"
            entities = extract_entities_from_text(norm_text)
            doc_codes = _DOC_HEADER_ID_RE.findall(norm_text[:500])
            records.append(
                EvidenceRecord(
                    record_id=f"doc:{path.name}#p{page_num}",
                    source_type="document",
                    citation=citation,
                    source_name=path.name,
                    page_number=page_num,
                    title=f"{path.name} (Page {page_num}/{total_pages})",
                    raw_text=raw_text,
                    normalized_text=norm_text,
                    entities=entities,
                    metadata={
                        "filename": path.name,
                        "format": "pdf",
                        "page": page_num,
                        "total_pages": total_pages,
                        "doc_codes": sorted(set(doc_codes)),
                    },
                    raw_payload={"filename": path.name, "page": page_num, "text": raw_text},
                )
            )
    return records


def _parse_docx_sections(path: Path) -> list[EvidenceRecord]:
    import docx

    document = docx.Document(path)
    blocks: list[str] = []
    for p in document.paragraphs:
        txt = p.text.strip()
        if txt:
            style_name = p.style.name if p.style else ""
            if "Heading" in style_name:
                blocks.append(f"## {txt}")
            else:
                blocks.append(txt)

    for t_idx, table in enumerate(document.tables, start=1):
        table_lines: list[str] = [f"[Table {t_idx}]"]
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                table_lines.append(" | ".join(cells))
        if len(table_lines) > 1:
            blocks.append("\n".join(table_lines))

    full_raw = "\n\n".join(blocks)
    # Split logically on top-level numbered or heading boundaries, keeping manageable sections
    sections: list[str] = []
    buf: list[str] = []
    for blk in blocks:
        is_heading = blk.startswith("## ") or bool(re.match(r"^\d+\.\s+[A-Z]", blk))
        if is_heading and buf and sum(len(x) for x in buf) > 600:
            sections.append("\n\n".join(buf))
            buf = [blk]
        else:
            buf.append(blk)
    if buf:
        sections.append("\n\n".join(buf))

    records: list[EvidenceRecord] = []
    for sec_idx, sec_text in enumerate(sections, start=1):
        norm_text = normalize_text(sec_text)
        if not norm_text:
            continue
        citation = f"[DOC: {path.name}#s{sec_idx}]"
        records.append(
            EvidenceRecord(
                record_id=f"doc:{path.name}#s{sec_idx}",
                source_type="document",
                citation=citation,
                source_name=path.name,
                page_number=sec_idx,
                title=f"{path.name} (Section {sec_idx}/{len(sections)})",
                raw_text=sec_text,
                normalized_text=norm_text,
                entities=extract_entities_from_text(norm_text),
                metadata={
                    "filename": path.name,
                    "format": "docx",
                    "section": sec_idx,
                    "total_sections": len(sections),
                    "full_raw_length": len(full_raw),
                },
                raw_payload={"filename": path.name, "section": sec_idx, "text": sec_text},
            )
        )
    return records


def _parse_text_or_markdown(path: Path) -> list[EvidenceRecord]:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    # Split on Markdown headings (## ) or === divider sections
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buf: list[str] = []
    for i, line in enumerate(lines):
        if line.startswith("## ") or (line.startswith("# ") and buf):
            if buf:
                sections.append((current_title, "\n".join(buf)))
                buf = []
            current_title = line.lstrip("# ").strip()
            buf.append(line)
        elif re.match(r"^={5,}$", line.strip()) and i + 1 < len(lines) and buf and len("\n".join(buf)) > 400:
            sections.append((current_title, "\n".join(buf)))
            buf = [line]
            current_title = lines[i + 1].strip() or current_title
        else:
            buf.append(line)
    if buf:
        sections.append((current_title, "\n".join(buf)))

    records: list[EvidenceRecord] = []
    fmt = path.suffix.lstrip(".").lower()
    for sec_idx, (sec_title, sec_raw) in enumerate(sections, start=1):
        norm_text = normalize_text(sec_raw)
        if not norm_text:
            continue
        citation = f"[DOC: {path.name}#s{sec_idx}]"
        records.append(
            EvidenceRecord(
                record_id=f"doc:{path.name}#s{sec_idx}",
                source_type="document",
                citation=citation,
                source_name=path.name,
                page_number=sec_idx,
                title=f"{path.name} — {sec_title}",
                raw_text=sec_raw,
                normalized_text=norm_text,
                entities=extract_entities_from_text(norm_text),
                metadata={
                    "filename": path.name,
                    "format": fmt,
                    "section": sec_idx,
                    "section_title": sec_title,
                    "total_sections": len(sections),
                },
                raw_payload={"filename": path.name, "section": sec_idx, "text": sec_raw},
            )
        )
    return records


def parse_documents_directory(docs_dir: Path) -> list[EvidenceRecord]:
    """Parse all PDF, DOCX, Markdown, and TXT documents in `docs_dir`."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    all_records: list[EvidenceRecord] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".pdf":
            all_records.extend(_parse_pdf_pages(path))
        elif ext == ".docx":
            all_records.extend(_parse_docx_sections(path))
        elif ext in (".md", ".txt"):
            all_records.extend(_parse_text_or_markdown(path))
    return all_records
