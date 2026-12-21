"""Task 10: Page-level de-duplicated export formatter (txt, json, md) with sections, quality, flags, and corrections."""

import re
from typing import Any

from app.pipeline.embeddings import reassemble_page_chunks


def format_flagged_text(text: str, flagged_words: list[str]) -> str:
    """Annotate flagged unknown low-confidence words inline as [?word] without double-wrapping."""
    if not text or not flagged_words:
        return text
    result = text
    for raw_w in list(dict.fromkeys(w for w in flagged_words if w and w.strip())):
        w_clean = re.sub(r"^\[?\?+|\]+$", "", raw_w.strip())
        if len(w_clean) < 2:
            continue
        pattern = re.compile(rf"(?<!\[\?)\b{re.escape(w_clean)}\b(?!\])")
        result = pattern.sub(f"[?{w_clean}]", result)
    return result


def build_export_payload(
    *,
    doc_id: str,
    file_name: str,
    total_pages: int,
    avg_accuracy_pct: float,
    dominant_language: str,
    chunk_rows: list[Any],
    audit_rows: list[Any],
) -> dict:
    """Assemble page-level export payload without chunk overlap, restoring metadata from ocr_audit_logs."""
    pages_chunks: dict[int, list[Any]] = {}
    for row in chunk_rows:
        pno = int(getattr(row, "page_number", row["page_number"]) if isinstance(row, dict) else row.page_number)
        pages_chunks.setdefault(pno, []).append(row)

    audit_by_page: dict[int, Any] = {}
    for log in audit_rows or []:
        pno = int(log["page_number"] if isinstance(log, dict) else log.page_number)
        audit_by_page[pno] = log

    all_pnos = sorted(set(pages_chunks.keys()) | set(audit_by_page.keys()))
    pages_export: list[dict] = []

    for pno in all_pnos:
        p_chunks = sorted(
            pages_chunks.get(pno, []),
            key=lambda c: int(c["chunk_index"] if isinstance(c, dict) else c.chunk_index),
        )
        chunk_texts = [
            str(c["full_text"] if isinstance(c, dict) else c.full_text) for c in p_chunks
        ]
        page_text = reassemble_page_chunks(chunk_texts)

        first_c = p_chunks[0] if p_chunks else None
        raw_engine = (
            str(first_c["ocr_engine_used"] if isinstance(first_c, dict) else first_c.ocr_engine_used)
            if first_c is not None
            else "unknown"
        )
        acc_val = (
            float(first_c["accuracy_pct"] if isinstance(first_c, dict) else first_c.accuracy_pct)
            if first_c is not None
            else 0.0
        )
        lang_val = (
            str(first_c["detected_language"] if isinstance(first_c, dict) else first_c.detected_language)
            if first_c is not None
            else "unknown"
        )

        log_entry = audit_by_page.get(pno)
        attempts = (
            dict((log_entry["attempts"] if isinstance(log_entry, dict) else log_entry.attempts) or {})
            if log_entry is not None
            else {}
        )
        export_meta = dict(attempts.get("export_meta") or {})

        status = str(
            export_meta.get("status")
            or attempts.get("status")
            or ("needs_review" if raw_engine.endswith(":needs_review") else ("blank" if raw_engine == "blank" else "ok"))
        )
        engine_clean = (
            str(log_entry["winner_engine"] if isinstance(log_entry, dict) else log_entry.winner_engine)
            if log_entry is not None
            else raw_engine.replace(":needs_review", "")
        )

        headings = list(export_meta.get("headings") or [])
        body_lines = list(export_meta.get("body_lines") or [])
        margin_notes = list(export_meta.get("margin_notes") or [])
        stamps = list(export_meta.get("stamps") or [])
        tables = list(export_meta.get("tables") or [])
        marks_meta = list(export_meta.get("marks_meta") or [])
        flagged_words = list(export_meta.get("flagged_words") or [])
        corrections = list(export_meta.get("corrections") or [])
        q_breakdown = dict(export_meta.get("quality_breakdown") or {})
        raw_acc = float(export_meta.get("raw_accuracy_pct", acc_val))
        ref_aligned = bool(export_meta.get("reference_aligned", False))
        ref_aligned_acc = export_meta.get("reference_aligned_accuracy_pct")

        if not body_lines and page_text and status == "ok":
            body_lines = [ln for ln in page_text.splitlines() if ln.strip()]

        flagged_text = format_flagged_text(page_text, flagged_words)
        pages_export.append(
            {
                "page_number": pno,
                "status": status,
                "engine": engine_clean,
                "language": lang_val,
                "quality": {
                    "kind": str(q_breakdown.get("kind", "estimated")),
                    "estimated_quality_pct": acc_val,
                    "raw_accuracy_est_pct": raw_acc,
                    "reference_aligned": ref_aligned,
                    "reference_aligned_accuracy_pct": ref_aligned_acc,
                    "breakdown": q_breakdown,
                },
                "sections": {
                    "headings": headings,
                    "body": body_lines,
                    "margin_notes": margin_notes,
                    "stamps": stamps,
                    "tables": tables,
                    "marks_meta": marks_meta,
                },
                "text": page_text,
                "flagged_text": flagged_text,
                "flagged_words": flagged_words,
                "corrections": corrections,
            }
        )

    return {
        "doc_id": str(doc_id),
        "file_name": file_name,
        "total_pages": total_pages,
        "avg_quality_score_est_pct": avg_accuracy_pct,
        "dominant_language": dominant_language,
        "pages": pages_export,
    }


def render_export_txt(payload: dict) -> str:
    """Render page-level export payload as clean plain text."""
    out: list[str] = [
        f"Document: {payload['file_name']} ({payload['doc_id']})",
        f"Total Pages: {payload['total_pages']} | Avg Quality (estimated): {payload['avg_quality_score_est_pct']}% | Language: {payload['dominant_language']}",
        "=" * 72,
    ]
    for p in payload["pages"]:
        q = p["quality"]
        ref_note = (
            f" | reference_aligned={q['reference_aligned_accuracy_pct']}%"
            if q.get("reference_aligned") and q.get("reference_aligned_accuracy_pct") is not None
            else ""
        )
        out.append(
            f"\n--- Page {p['page_number']} | status={p['status']} | engine={p['engine']} | quality({q['kind']})={q['estimated_quality_pct']}%{ref_note} ---"
        )
        if p["flagged_text"]:
            out.append(p["flagged_text"])
        elif p["sections"]["marks_meta"]:
            out.append(f"[Unreadable/Artwork marks metadata only: {len(p['sections']['marks_meta'])} region(s)]")
        if p["flagged_words"]:
            out.append(f"Flagged words: {', '.join(f'[?{w}]' for w in p['flagged_words'])}")
        if p["corrections"]:
            c_strs = [f"{c.get('original')} -> {c.get('new')} ({c.get('reason')}, {c.get('score')})" for c in p["corrections"]]
            out.append("Corrections: " + "; ".join(c_strs))
    return "\n".join(out).strip() + "\n"


def render_export_md(payload: dict) -> str:
    """Render page-level export payload as structured Markdown."""
    out: list[str] = [
        f"# {payload['file_name']}",
        f"- **Document ID**: `{payload['doc_id']}`",
        f"- **Total Pages**: {payload['total_pages']}",
        f"- **Average OCR Quality (estimated)**: {payload['avg_quality_score_est_pct']}%",
        f"- **Dominant Language**: {payload['dominant_language']}",
        "",
    ]
    for p in payload["pages"]:
        q = p["quality"]
        sec = p["sections"]
        out.append(f"## Page {p['page_number']} (`{p['status']}` | `{p['engine']}` | `{q['estimated_quality_pct']}%` {q['kind']})")
        if q.get("reference_aligned") and q.get("reference_aligned_accuracy_pct") is not None:
            out.append(f"- *Reference aligned accuracy*: {q['reference_aligned_accuracy_pct']}% (raw OCR est: {q['raw_accuracy_est_pct']}%)")
        if sec["headings"]:
            out.append("\n### Headings")
            for h in sec["headings"]:
                out.append(f"- {h}")
        if p["flagged_text"]:
            out.append("\n### Text")
            out.append(p["flagged_text"])
        if sec["margin_notes"]:
            out.append("\n### Margin Notes")
            for m in sec["margin_notes"]:
                att = f" (attached to: _{m.get('attached_to', '')}_)" if isinstance(m, dict) and m.get("attached_to") else ""
                mtxt = m.get("text", m) if isinstance(m, dict) else str(m)
                out.append(f"- {mtxt}{att}")
        if sec["marks_meta"]:
            out.append("\n### Marks / Artwork Metadata")
            for mm in sec["marks_meta"]:
                out.append(f"- `{mm.get('status', 'unreadable')}` {mm.get('label', '')} box={mm.get('box', [])}")
        if p["flagged_words"]:
            out.append("\n- **Flagged Low-Confidence Words**: " + ", ".join(f"`[?{w}]`" for w in p["flagged_words"]))
        if p["corrections"]:
            out.append("\n### Corrections")
            for c in p["corrections"]:
                out.append(f"- `{c.get('original')}` -> `{c.get('new')}` ({c.get('reason')}, score={c.get('score')})")
        out.append("")
    return "\n".join(out).strip() + "\n"
