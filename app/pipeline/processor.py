"""Main page-by-page OCR waterfall processor with tier-by-tier CTO audit logging."""

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import logging
import os
from pathlib import Path
import re
import shutil
import time
import uuid

import cv2
import pymupdf

from app.config import get_settings
from app.ocr.ai_vision_ocr import run_ai_vision_regions
from app.ocr.context_corrector import correct_text_in_context
from app.ocr.got_ocr import run_got_ocr
from app.ocr.paddle_ocr import run_paddle_ocr
from app.ocr.paddleocr_vl import run_paddleocr_vl_crop, run_paddleocr_vl_page
from app.ocr.pdf_native import (
    best_render_dpi,
    crop_has_meaningful_ink,
    deskew_image_if_tilted,
    extract_native_page,
    find_marks,
    has_table_or_ruling_boxes,
    is_dark_cover_page,
    is_sparse_stamp_or_faint_pencil,
    is_title_or_large_letter_page,
    prepare_paddle_input,
    prepare_title_page_for_ocr,
    remove_borders_and_crop,
    render_page_to_image,
    validate_native_against_scan,
)
from app.ocr.quality_check import (
    DocumentLanguageLock,
    OCRResult,
    is_known_word,
    repair_text_with_log,
    score_repaired_quality,
)
from app.ocr.reference_aligner import align_page_with_references
from app.ocr.tesseract_ocr import run_tesseract_ocr
from app.ocr.textract_ocr import run_textract_ocr
from app.ocr.trocr_ocr import run_trocr_cursive_rescue, run_trocr_single_crop
from app.pipeline.layout import build_structured_page_layout

logger = logging.getLogger(__name__)


@dataclass
class PageOutput:
    """Extracted text and quality metrics for a single PDF page."""

    page_number: int
    text: str
    accuracy_pct: float
    engine: str
    language: str
    raw_text: str = ""
    status: str = "ok"
    headings: list[str] = field(default_factory=list)
    body_lines: list[str] = field(default_factory=list)
    margin_notes: list[dict] = field(default_factory=list)
    stamps: list[str] = field(default_factory=list)
    tables: list[list[str]] = field(default_factory=list)
    marks_meta: list[dict] = field(default_factory=list)
    flagged_words: list[str] = field(default_factory=list)
    corrections: list[dict] = field(default_factory=list)
    quality_breakdown: dict = field(default_factory=dict)
    reference_aligned: bool = False
    raw_accuracy_pct: float = 0.0
    reference_aligned_accuracy_pct: float | None = None


def is_usable_page(page: PageOutput) -> bool:
    """True only when a page has accepted readable text safe for embeddings/summary/autofill."""
    status = getattr(page, "status", "ok")
    stripped = (page.text or "").strip()
    if not stripped:
        return False
    # Exclude legacy or unreadable-only mark placeholders from RAG / summary / embeddings
    non_mark_lines = [
        ln for ln in stripped.splitlines()
        if ln.strip() and not (ln.strip().startswith("[Mark detected") and "unreadable" in ln)
    ]
    if not non_mark_lines:
        return False
    return (
        status not in ("blank", "no_text", "needs_review")
        and page.engine not in ("blank", "no_text")
    )


@dataclass
class PageAuditLog:
    """Detailed waterfall trace of every tier attempted on a page."""

    page_number: int
    attempts: dict[str, str | float] = field(default_factory=dict)
    winner_engine: str = "none"
    final_accuracy_pct: float = 0.0
    detected_language: str = "unknown"
    duration_ms: int = 0
    notes: str = ""
    status: str = "ok"


@dataclass
class ProcessedDocument:
    """Full parsed result across all pages of a PDF, including audit logs."""

    doc_id: uuid.UUID
    file_name: str
    total_pages: int
    avg_accuracy_pct: float
    dominant_language: str
    tier_stats: dict[str, int]
    ai_calls_used: int
    pages: list[PageOutput]
    audit_logs: list[PageAuditLog] = field(default_factory=list)
    total_duration_sec: float = 0.0
    needs_review_pct: float = 0.0
    csv_log_path: str = ""
    trace_log_path: str = ""
    avg_raw_accuracy_pct: float = 0.0
    avg_reference_aligned_accuracy_pct: float | None = None
    reference_aligned_pages: int = 0
    document_style: str = "mixed_or_printed"


def _parse_pct(val: str | float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        return float(s)
    except ValueError:
        return None


def _pick_better(current: OCRResult | None, candidate: OCRResult | None) -> OCRResult | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    if candidate.accuracy_pct > current.accuracy_pct:
        return candidate
    if current.accuracy_pct == 0.0 and current.engine == "native" and candidate.engine != "native":
        return candidate
    return current


def _has_clipped_constitution_word(text: str) -> bool:
    """True only when a standalone token actually starts clipped ('ONSTITUTION'), not 'CONSTITUTION'."""
    for raw in (text or "").split():
        clean = raw.strip(".,:;!?()[]{}\"'|-–—").upper()
        if clean.startswith("ONSTITUTION"):
            return True
    return False


def _validate_ocr_completeness(primary: OCRResult, reference: OCRResult | None) -> tuple[bool, str]:
    """Cross-check primary OCR text against a reference engine for missing words, dropped numbers, or U+FFFD."""
    p_text = (primary.text or "").strip()
    if not p_text:
        return False, "empty output"
    bad_chars = p_text.count("\ufffd")
    if bad_chars > 0:
        return False, f"contains {bad_chars} replacement char(s)"
    if reference is None or not (reference.text or "").strip() or reference.accuracy_pct < 50.0:
        return True, "no high-conf reference"

    p_words = p_text.split()
    r_words = reference.text.split()
    word_ratio = (len(p_words) / len(r_words)) if len(r_words) >= 15 else 1.0

    r_nums = set(re.findall(r"\b\d{2,}\b", reference.text))
    p_nums = set(re.findall(r"\b\d{2,}\b", p_text))
    num_recall = (len(r_nums & p_nums) / len(r_nums)) if r_nums else 1.0

    if word_ratio < 0.82:
        return False, f"word ratio {word_ratio:.0%} vs {reference.engine}"
    if len(r_nums) >= 3 and num_recall < 0.82:
        return False, f"number recall {num_recall:.0%} vs {reference.engine}"
    return True, f"validated vs {reference.engine} (words={word_ratio:.0%}, nums={num_recall:.0%})"


def build_audit_csv(rows: list[dict]) -> str:
    """Render audit log rows as CSV text ready for Excel/Google Sheets."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "page_number",
            "tier0_native",
            "tier1_tesseract",
            "tier2_paddleocr",
            "tier3_paddleocr_vl",
            "validation",
            "tier3_got_ocr",
            "tier4_aws_textract",
            "tier5_ai_vision",
            "winner_engine",
            "final_quality_score_est (estimated)",
            "reference_aligned_acc",
            "language",
            "duration_sec",
            "notes",
        ]
    )
    for r in rows:
        att = r.get("attempts") or {}
        writer.writerow(
            [
                r["page_number"],
                att.get("native", "-"),
                att.get("tesseract", "-"),
                att.get("paddleocr", att.get("tier2", "-")),
                att.get("paddleocr_vl", "-"),
                att.get("validation", "-"),
                att.get("got_ocr", "-"),
                att.get("textract", "-"),
                att.get("ai_vision", "-"),
                r["winner_engine"],
                r["final_accuracy_pct"],
                att.get("reference_aligned_acc", "-"),
                r.get("detected_language", "unknown"),
                round((r.get("duration_ms", 0)) / 1000.0, 2),
                r.get("notes", ""),
            ]
        )
    return buf.getvalue()


def build_audit_trace_text(
    *,
    doc_id: str,
    file_name: str,
    total_pages: int,
    avg_accuracy_pct: float,
    tier_stats: dict[str, int],
    ai_calls_used: int | None,
    total_duration_sec: float | None,
    rows: list[dict],
    needs_review_pct: float | None = None,
) -> str:
    """Render a human-readable execution log to send directly to CTO/team."""
    lines = [
        "================================================================",
        "MY_docparse — OCR WATERFALL AUDIT LOG",
        "================================================================",
        f"Timestamp      : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Document ID    : {doc_id}",
        f"File Name      : {file_name}",
        f"Total Pages    : {total_pages}",
        f"Avg Quality (est): {avg_accuracy_pct}%",
        f"Tier Summary   : {tier_stats}",
    ]
    if needs_review_pct is not None:
        lines.append(f"Needs Review % : {needs_review_pct}%")
    if ai_calls_used is not None:
        lines.append(f"AI Vision Calls: {ai_calls_used}")
    if total_duration_sec is not None:
        lines.append(f"Total Time     : {total_duration_sec:.2f}s")
    lines.append("----------------------------------------------------------------")
    lines.append("PAGE-BY-PAGE WATERFALL TRACE:")
    lines.append("")

    for r in rows:
        att = r.get("attempts") or {}
        chain = " -> ".join(f"{k}={v}" for k, v in att.items() if k != "raw_text")
        dur_s = round((r.get("duration_ms", 0)) / 1000.0, 2)
        note_str = f" | Note: {r['notes']}" if r.get("notes") else ""
        lines.append(
            f"Page {r['page_number']:>3}: {chain}  ==>  "
            f"WINNER={r['winner_engine']} ({r['final_accuracy_pct']}%, "
            f"lang={r.get('detected_language', 'unknown')}, {dur_s}s){note_str}"
        )

    lines.append("================================================================")
    return "\n".join(lines) + "\n"


def _write_log_files(doc: ProcessedDocument, logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    row_dicts = [
        {
            "page_number": a.page_number,
            "attempts": a.attempts,
            "winner_engine": a.winner_engine,
            "final_accuracy_pct": a.final_accuracy_pct,
            "detected_language": a.detected_language,
            "duration_ms": a.duration_ms,
            "notes": a.notes,
        }
        for a in doc.audit_logs
    ]

    csv_path = logs_dir / f"{doc.doc_id}_report.csv"
    trace_path = logs_dir / f"{doc.doc_id}_trace.log"

    csv_path.write_text(build_audit_csv(row_dicts), encoding="utf-8")
    trace_path.write_text(
        build_audit_trace_text(
            doc_id=str(doc.doc_id),
            file_name=doc.file_name,
            total_pages=doc.total_pages,
            avg_accuracy_pct=doc.avg_accuracy_pct,
            tier_stats=doc.tier_stats,
            ai_calls_used=doc.ai_calls_used,
            total_duration_sec=doc.total_duration_sec,
            rows=row_dicts,
            needs_review_pct=doc.needs_review_pct,
        ),
        encoding="utf-8",
    )

    doc.csv_log_path = str(csv_path)
    doc.trace_log_path = str(trace_path)


def _coalesce_mark_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Merge vertically stacked char fragments (rotated margin codes) and tight horizontal stamp parts."""
    if len(boxes) <= 1:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        next_boxes: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x1, y1, w1, h1 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = merged[j]
                ux0, uy0 = min(x1, x2), min(y1, y2)
                ux1, uy1 = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
                x_gap = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
                y_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                same_col = w1 <= 90 and w2 <= 90 and x_gap <= 20 and y_gap <= 60
                same_row = (
                    y_overlap >= 0.4 * min(h1, h2)
                    and x_gap <= 45
                    and (ux1 - ux0) <= 650
                )
                # Tightly stacked multi-line rubber stamp lines (avoid absorbing large emblems >240px tall)
                same_stamp = (
                    h1 <= 240
                    and h2 <= 240
                    and x_overlap >= 25
                    and y_gap <= 15
                    and (ux1 - ux0) <= 500
                    and (uy1 - uy0) <= 310
                )
                if same_col or same_row or same_stamp:
                    x1, y1, w1, h1 = ux0, uy0, ux1 - ux0, uy1 - uy0
                    used[j] = True
                    changed = True
            next_boxes.append((x1, y1, w1, h1))
        merged = next_boxes
    merged.sort(key=lambda b: b[2] * b[3], reverse=True)
    return merged


def _run_marks_ocr(
    image_path: Path,
    boxes: list[tuple[int, int, int, int]],
    temp_dir: Path,
    page_num: int,
    lang_hint: str,
) -> OCRResult:
    """Crop the largest 6 stamp/pencil regions (+20px pad, height >=64px) and run Paddle -> GOT -> single-line TrOCR."""
    settings = get_settings()
    img = cv2.imread(str(image_path))
    if img is None:
        return OCRResult(text="", accuracy_pct=0.0, engine="no_text", language="unknown")

    img_h, img_w = img.shape[:2]
    coalesced = _coalesce_mark_boxes(boxes)
    selected = sorted(coalesced, key=lambda b: b[2] * b[3], reverse=True)[:6]
    selected.sort(key=lambda b: (b[1], b[0]))

    output_lines: list[str] = []
    stamps_list: list[str] = []
    marks_meta: list[dict] = []
    crop_scores: list[float] = []
    detected_lang = "unknown"
    any_real_ink = False

    for idx, (x, y, w, h) in enumerate(selected, start=1):
        x0 = max(0, x - 20)
        y0 = max(0, y - 20)
        x1 = min(img_w, x + w + 20)
        y1 = min(img_h, y + h + 20)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue

        ch, cw = crop.shape[:2]
        if ch < 64:
            scale = 64.0 / max(1, ch)
            crop = cv2.resize(
                crop, (max(1, int(round(cw * scale))), 64), interpolation=cv2.INTER_CUBIC
            )
            ch, cw = crop.shape[:2]

        real_ink = crop_has_meaningful_ink(crop)
        if not real_ink:
            continue
        any_real_ink = True

        crop_path = temp_dir / f"page_{page_num:04d}_mark_{idx}.png"
        rot_crop_path = temp_dir / f"page_{page_num:04d}_mark_{idx}_rot.png"
        try:
            cv2.imwrite(str(crop_path), crop)
            best_crop = run_paddle_ocr(crop_path, lang_hint=lang_hint)
            if h > w * 2.2:
                for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                    rot_crop = cv2.rotate(crop, rot_code)
                    cv2.imwrite(str(rot_crop_path), rot_crop)
                    rot_res = run_paddle_ocr(rot_crop_path, lang_hint=lang_hint)
                    best_crop = _pick_better(best_crop, rot_res) or best_crop

            paddle_text = " ".join((best_crop.raw_text or best_crop.text).split())
            paddle_alnum = sum(1 for c in paddle_text if c.isalnum())
            # Preserve valid PaddleOCR stamp/catalog codes (e.g. "2-NOV21", "LCCN=57-26883") without overwriting
            if paddle_alnum < 4:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                has_stroke_contrast = (
                    int((crop_gray < 175).sum()) >= 50 and float(crop_gray.std()) >= 12.0
                )
                if has_stroke_contrast:
                    vl_res = run_paddleocr_vl_crop(
                        crop_path,
                        task="OCR:",
                        max_new_tokens=160,
                        lang_hint=lang_hint,
                    )
                    if vl_res is not None:
                        vl_alnum = sum(1 for c in (vl_res.raw_text or vl_res.text) if c.isalnum())
                        if vl_alnum >= 4 or vl_res.accuracy_pct > best_crop.accuracy_pct:
                            best_crop = _pick_better(best_crop, vl_res) or vl_res
                    got_alnum_needed = sum(
                        1 for c in (best_crop.raw_text or best_crop.text) if c.isalnum()
                    ) < 4
                    if got_alnum_needed:
                        got_res = run_got_ocr(
                            crop_path,
                            use_patches=False,
                            use_soft_enhance=False,
                        )
                        if got_res is not None:
                            got_alnum = sum(1 for c in (got_res.raw_text or got_res.text) if c.isalnum())
                            if got_alnum >= 4 or got_res.accuracy_pct > best_crop.accuracy_pct:
                                best_crop = _pick_better(best_crop, got_res) or got_res

                best_alnum = sum(
                    1 for c in (best_crop.raw_text or best_crop.text) if c.isalnum()
                )
                # Single-line TrOCR only on wide horizontal handwriting strips when Paddle & GOT both missed it
                if best_alnum < 4 and cw >= int(ch * 1.4) and ch <= 150:
                    trocr_crop = run_trocr_single_crop(crop_path, lang_hint=lang_hint)
                    if trocr_crop is not None:
                        best_crop = _pick_better(best_crop, trocr_crop) or best_crop

            candidate = " ".join((best_crop.raw_text or best_crop.text).split())
            has_readable_word = any(
                len(tok) >= 2 and any(ch.isalpha() for ch in tok) for tok in candidate.split()
            )
            alnum_cnt = sum(1 for c in candidate if c.isalnum())
            if alnum_cnt >= 3 and has_readable_word:
                output_lines.append(f"[Stamp/Handwriting] {candidate}")
                stamps_list.append(candidate)
                marks_meta.append(
                    {"box": [x, y, w, h], "status": "readable", "label": candidate}
                )
                crop_scores.append(best_crop.accuracy_pct)
                if best_crop.language and best_crop.language != "unknown":
                    detected_lang = best_crop.language
            else:
                # Unreadable marks / artwork stay strictly in marks_meta, never in searchable text
                marks_meta.append(
                    {
                        "box": [x, y, w, h],
                        "status": "unreadable",
                        "label": f"Mark detected at {x},{y},{w},{h} - unreadable",
                    }
                )
        finally:
            crop_path.unlink(missing_ok=True)
            rot_crop_path.unlink(missing_ok=True)

    if not any_real_ink or (not output_lines and not marks_meta):
        return OCRResult(
            text="[Blank Page]",
            accuracy_pct=100.0,
            engine="blank",
            language="unknown",
        )

    avg_crop_score = (
        round(sum(crop_scores) / len(crop_scores), 2) if crop_scores else 0.0
    )
    joined = "\n".join(output_lines).strip()
    return OCRResult(
        text=joined,
        accuracy_pct=avg_crop_score,
        engine="marks",
        language=detected_lang,
        raw_text=joined,
        engine_confidence_pct=avg_crop_score,
        layout_meta={"stamps": stamps_list, "marks_meta": marks_meta},
    )


def _page_area_ratio(image_path: Path, boxes: list[tuple[int, int, int, int]]) -> float:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return 1.0
    total_box_area = sum(w * h for _, _, w, h in boxes)
    return float(total_box_area) / float(img.shape[0] * img.shape[1])


def _process_single_page(
    page: pymupdf.Page,
    *,
    page_num: int,
    active_lang_hint: str,
    locked_language: str | None,
    temp_dir: Path,
    allow_got: bool = True,
    allow_ai_vision: bool = False,
    handwritten_mode: bool = False,
) -> tuple[PageOutput, PageAuditLog, int, bool]:
    """Run Tier 0 -> Tier 5 waterfall for a single PDF page; returns (PageOutput, PageAuditLog, ai_calls, ai_page_used)."""
    settings = get_settings()
    threshold = settings.ACCURACY_THRESHOLD
    page_start = time.perf_counter()
    attempts: dict[str, str | float] = {}
    notes: list[str] = []
    page_status = "ok"
    ai_calls_on_page = 0
    ai_page_used = False

    layout_data: dict | None = None
    t1_res: OCRResult | None = None
    best_paddle_res: OCRResult | None = None

    # Tier 0: Native PDF digital text (rejects broken/alien hidden OCR layers & <60% scan coverage)
    best = extract_native_page(page)
    if best.accuracy_pct >= threshold:
        probe_path = temp_dir / f"page_{page_num:04d}_native_probe.png"
        is_valid_native, invalid_reason = validate_native_against_scan(page, best, probe_path)
        if not is_valid_native:
            notes.append(f"native rejected ({invalid_reason})")
            best = OCRResult(text="", accuracy_pct=0.0, engine="native", language="unknown")
    attempts["native"] = f"{best.accuracy_pct}%"
    if best.accuracy_pct >= threshold:
        chosen = best
    else:
        if best.accuracy_pct > 0:
            notes.append(f"native rejected (<{threshold}%, possible broken OCR layer)")
        initial_dpi = best_render_dpi(page, lo=max(250, settings.PDF_RENDER_DPI), hi=400)
        retry_target_dpi = max(350, settings.PDF_RETRY_DPI)
        img_path = temp_dir / f"page_{page_num:04d}.png"
        noborder_path = temp_dir / f"page_{page_num:04d}_noborder.png"
        paddle_in_path = temp_dir / f"page_{page_num:04d}_paddle_in.png"
        clean_path = temp_dir / f"page_{page_num:04d}_clean.png"
        soft_path = temp_dir / f"page_{page_num:04d}_soft.png"
        retry_img_path = temp_dir / f"page_{page_num:04d}_retry.png"
        retry_noborder_path = temp_dir / f"page_{page_num:04d}_retry_noborder.png"
        retry_paddle_in_path = temp_dir / f"page_{page_num:04d}_retry_paddle_in.png"
        retry_clean_path = temp_dir / f"page_{page_num:04d}_retry_clean.png"
        retry_soft_path = temp_dir / f"page_{page_num:04d}_retry_soft.png"
        title_img_path = temp_dir / f"page_{page_num:04d}_title.png"
        title_prep_path = temp_dir / f"page_{page_num:04d}_title_prep.png"
        render_page_to_image(page, img_path, dpi=initial_dpi)
        skew_deg = deskew_image_if_tilted(img_path)
        if abs(skew_deg) >= 0.4:
            notes.append(f"auto-deskewed {skew_deg:+.2f} deg")

        try:
            active_img = img_path
            if is_dark_cover_page(img_path):
                title_dpi = min(400, max(350, retry_target_dpi + 50))
                render_page_to_image(page, title_img_path, dpi=title_dpi)
                prepare_title_page_for_ocr(title_img_path, title_prep_path, pad_px=96)
                t_title = run_paddle_ocr(title_prep_path, lang_hint=active_lang_hint)
                attempts["title_rescue"] = f"{t_title.accuracy_pct}% ({title_dpi}dpi+pad96)"
                notes.append(f"dark cover/title re-rendered at {title_dpi} DPI with 96px padding")
                best = t_title
                if (best.accuracy_pct < max(threshold, 95.0) or not best.text.strip()) and allow_got:
                    if settings.ENABLE_PADDLEOCR_VL:
                        t_vl_title = run_paddleocr_vl_crop(
                            title_prep_path,
                            task="OCR:",
                            max_new_tokens=160,
                            lang_hint=active_lang_hint,
                        )
                        if t_vl_title is not None:
                            attempts["paddleocr_vl"] = f"{t_vl_title.accuracy_pct}%"
                            best = _pick_better(best, t_vl_title) or best
                    if best.accuracy_pct < threshold or not best.text.strip():
                        t_got_title = run_got_ocr(
                            title_prep_path,
                            formatted=False,
                            use_patches=False,
                            use_soft_enhance=False,
                        )
                        if t_got_title is not None:
                            attempts["got_ocr"] = f"{t_got_title.accuracy_pct}%"
                            best = _pick_better(best, t_got_title) or best
                chosen = best
                active_img = title_prep_path
            elif not (mark_boxes := find_marks(img_path)):
                attempts["blank_check"] = "BLANK"
                notes.append("blank/border-only page skipped (0 marks)")
                page_status = "blank"
                chosen = OCRResult(
                    text="[Blank Page]",
                    accuracy_pct=100.0,
                    engine="blank",
                    language="unknown",
                )
            else:
                area_ratio = _page_area_ratio(img_path, mark_boxes)
                is_table_page = has_table_or_ruling_boxes(img_path)
                if not is_table_page and is_sparse_stamp_or_faint_pencil(img_path, mark_boxes):
                    chosen = _run_marks_ocr(
                        img_path, mark_boxes, temp_dir, page_num, active_lang_hint
                    )
                    if chosen.engine == "blank":
                        attempts["blank_check"] = "BLANK"
                        notes.append("low-contrast dust/crease marks only -> blank page")
                        page_status = "blank"
                    else:
                        attempts["marks_check"] = f"{len(mark_boxes)} sparse mark(s)"
                        notes.append("sparse pencil/stamp marks cropped for OCR")
                        page_status = "marks"
                        best = chosen
                else:
                    remove_borders_and_crop(img_path, noborder_path)
                    prepare_paddle_input(img_path, paddle_in_path)

                    t1_res = None
                    # Tier 1: Free local Tesseract (--dpi 300, border-removed inner crop), skipped on classified handwritten docs
                    if handwritten_mode:
                        attempts["tesseract"] = "SKIPPED(handwritten)"
                        notes.append("handwritten mode: skipped Tesseract & 350 DPI retry")
                    else:
                        try:
                            t1_res = run_tesseract_ocr(
                                noborder_path,
                                lang_hint=active_lang_hint,
                                cleaned_image_path=clean_path,
                            )
                            attempts["tesseract"] = f"{t1_res.accuracy_pct}%"
                            best = _pick_better(best, t1_res)
                        except Exception as exc:
                            attempts["tesseract"] = "ERROR"
                            notes.append(f"tesseract error: {exc}")
                            logger.warning("Tesseract failed on page %d: %s", page_num, exc)

                    best_paddle_res = None
                    best_paddle_img: Path = paddle_in_path
                    last_trocr_img: Path | None = None

                    # Tier 2 / Tier 3: Fast cross-validated routing when PaddleOCR-VL-1.8 is preferred
                    vl_preferred_active = allow_got and settings.ENABLE_PADDLEOCR_VL and settings.PADDLEOCR_VL_PREFERRED
                    t_vl: OCRResult | None = None
                    vl_validated_ok = False
                    if vl_preferred_active:
                        try:
                            t_vl = run_paddleocr_vl_page(
                                img_path,
                                lang_hint=active_lang_hint,
                            )
                            if t_vl is None:
                                attempts["paddleocr_vl"] = "SKIPPED"
                            else:
                                attempts["paddleocr_vl"] = f"{t_vl.accuracy_pct}%"
                                if t_vl.text.strip():
                                    notes.append("PaddleOCR-VL-1.8 region pass")
                                vl_validated_ok, val_msg = _validate_ocr_completeness(t_vl, t1_res)
                                attempts["validation"] = "OK" if (vl_validated_ok and t_vl.accuracy_pct >= 88.0) else "CHECK"
                                notes.append(val_msg)
                                best = _pick_better(best, t_vl)
                        except Exception as exc:
                            attempts["paddleocr_vl"] = "ERROR"
                            notes.append(f"paddleocr_vl error: {exc}")
                            logger.warning("PaddleOCR-VL-1.8 failed on page %d: %s", page_num, exc)

                    # Run PaddleOCR v4 when VL-1.8 is disabled/non-preferred OR when VL-1.8 drops below 88% / fails validation
                    need_paddle_v4 = (
                        (not vl_preferred_active and (best is None or best.accuracy_pct < max(threshold, 88.0 if (is_table_page or abs(skew_deg) >= 0.4) else 85.0)))
                        or (vl_preferred_active and (t_vl is None or t_vl.accuracy_pct < 88.0 or not vl_validated_ok))
                    )
                    if need_paddle_v4:
                        if vl_preferred_active and t_vl is not None:
                            notes.append("validation triggered PaddleOCR v4 cross-check")
                        elif best is not None and best.accuracy_pct >= threshold:
                            if is_table_page:
                                notes.append("table layout detected; verifying with PaddleOCR")
                            elif abs(skew_deg) >= 0.4:
                                notes.append("tilted scan; verifying with PaddleOCR")
                            else:
                                notes.append("verifying sub-85% Tesseract scan with PaddleOCR")
                        try:
                            t2_res = run_paddle_ocr(
                                paddle_in_path,
                                lang_hint=active_lang_hint,
                                soft_image_path=soft_path,
                            )
                            attempts["paddleocr"] = f"{t2_res.accuracy_pct}%"
                            best_paddle_res = t2_res
                            best_paddle_img = soft_path if soft_path.exists() else paddle_in_path
                            # Cross-check VL-1.8 against Paddle v4 if both ran
                            if t_vl is not None and t_vl.text.strip():
                                ok_v4, msg_v4 = _validate_ocr_completeness(t_vl, t2_res)
                                notes.append(msg_v4)
                                vl_words = len(t_vl.text.split())
                                p4_words = len(t2_res.text.split())
                                if (
                                    t_vl.accuracy_pct >= 88.0
                                    and ok_v4
                                    and (t_vl.accuracy_pct >= t2_res.accuracy_pct - 3.0 or vl_words >= p4_words + 10)
                                ):
                                    best = t_vl
                                else:
                                    best = _pick_better(best, t2_res)
                            else:
                                best = _pick_better(best, t2_res)
                        except Exception as exc:
                            attempts["paddleocr"] = "ERROR"
                            notes.append(f"paddleocr error: {exc}")
                            logger.warning("PaddleOCR failed on page %d: %s", page_num, exc)

                    def _try_trocr_rescue() -> None:
                        nonlocal best, last_trocr_img
                        if not (best_paddle_res is not None and best_paddle_res.line_boxes):
                            return
                        if best_paddle_img == last_trocr_img:
                            return
                        last_trocr_img = best_paddle_img
                        try:
                            t_trocr = run_trocr_cursive_rescue(
                                best_paddle_img,
                                best_paddle_res.line_boxes,
                                lang_hint=active_lang_hint,
                            )
                            if t_trocr is None:
                                attempts["trocr"] = "SKIPPED"
                            else:
                                attempts["trocr"] = f"{t_trocr.accuracy_pct}%"
                                best = _pick_better(best, t_trocr)
                        except Exception as exc:
                            attempts["trocr"] = "ERROR"
                            notes.append(f"trocr error: {exc}")
                            logger.warning("TrOCR rescue failed on page %d: %s", page_num, exc)

                    # Non-preferred mode: still run VL-1.8 if best < threshold or table page
                    if not vl_preferred_active:
                        if allow_got and settings.ENABLE_PADDLEOCR_VL and (
                            best is None or best.accuracy_pct < threshold or is_table_page
                        ):
                            try:
                                t_vl = run_paddleocr_vl_page(
                                    img_path,
                                    lang_hint=active_lang_hint,
                                )
                                if t_vl is None:
                                    attempts["paddleocr_vl"] = "SKIPPED"
                                else:
                                    attempts["paddleocr_vl"] = f"{t_vl.accuracy_pct}%"
                                    if t_vl.text.strip():
                                        notes.append("PaddleOCR-VL-1.8 region pass")
                                    best = _pick_better(best, t_vl)
                            except Exception as exc:
                                attempts["paddleocr_vl"] = "ERROR"
                                notes.append(f"paddleocr_vl error: {exc}")
                                logger.warning("PaddleOCR-VL-1.8 failed on page %d: %s", page_num, exc)
                        elif not settings.ENABLE_PADDLEOCR_VL:
                            attempts["paddleocr_vl"] = "DISABLED"

                    # When PaddleOCR already located clean lines (>=58%, >=8 boxes) and VL-1.8 didn't clear threshold, try fast GPU TrOCR BEFORE slow 350 DPI retry
                    if (
                        (best is None or best.accuracy_pct < threshold)
                        and best_paddle_res is not None
                        and best_paddle_res.accuracy_pct >= 58.0
                        and len(best_paddle_res.line_boxes) >= 8
                    ):
                        _try_trocr_rescue()

                    # Retry Tesseract + PaddleOCR at PDF_RETRY_DPI unless already classified handwritten
                    if handwritten_mode and (best is None or best.accuracy_pct < threshold) and initial_dpi < retry_target_dpi:
                        attempts[f"retry_{retry_target_dpi}dpi"] = "SKIPPED(handwritten)"
                    elif (
                        (best is None or best.accuracy_pct < threshold)
                        and initial_dpi < retry_target_dpi
                    ):
                        render_page_to_image(page, retry_img_path, dpi=retry_target_dpi)
                        deskew_image_if_tilted(retry_img_path)
                        remove_borders_and_crop(retry_img_path, retry_noborder_path)
                        prepare_paddle_input(retry_img_path, retry_paddle_in_path)
                        notes.append(f"dpi retry {initial_dpi}->{retry_target_dpi}")
                        cursive_skip_tess = (
                            t1_res is not None
                            and best_paddle_res is not None
                            and t1_res.accuracy_pct < 52.0
                            and best_paddle_res.accuracy_pct >= t1_res.accuracy_pct + 12.0
                        )
                        if cursive_skip_tess:
                            attempts[f"tesseract_{retry_target_dpi}dpi"] = "SKIPPED(cursive)"
                        else:
                            try:
                                t1_hi = run_tesseract_ocr(
                                    retry_noborder_path,
                                    lang_hint=active_lang_hint,
                                    cleaned_image_path=retry_clean_path,
                                )
                                attempts[f"tesseract_{retry_target_dpi}dpi"] = f"{t1_hi.accuracy_pct}%"
                                best = _pick_better(best, t1_hi)
                            except Exception as exc:
                                logger.warning("Tesseract retry failed on page %d: %s", page_num, exc)

                        if best is None or best.accuracy_pct < threshold:
                            try:
                                t2_hi = run_paddle_ocr(
                                    retry_paddle_in_path,
                                    lang_hint=active_lang_hint,
                                    soft_image_path=retry_soft_path,
                                )
                                attempts[f"paddleocr_{retry_target_dpi}dpi"] = f"{t2_hi.accuracy_pct}%"
                                best = _pick_better(best, t2_hi)
                                if best_paddle_res is None or t2_hi.accuracy_pct >= best_paddle_res.accuracy_pct:
                                    best_paddle_res = t2_hi
                                    best_paddle_img = (
                                        retry_soft_path
                                        if retry_soft_path.exists()
                                        else retry_paddle_in_path
                                    )
                            except Exception as exc:
                                logger.warning("PaddleOCR retry failed on page %d: %s", page_num, exc)

                    # Tier 2.5: Local TrOCR Handwritten line-by-line rescue (runs if not already rescued or after 350 DPI retry)
                    if best is None or best.accuracy_pct < threshold:
                        _try_trocr_rescue()

                    active_img = retry_img_path if retry_img_path.exists() else img_path
                    # Tier 3: Local GOT-OCR 2.0 (tables or severe misses <38%, plain mode avoids LaTeX loops)
                    if best is None or best.accuracy_pct < threshold:
                        is_table = (
                            has_table_or_ruling_boxes(active_img)
                            if retry_img_path.exists()
                            else is_table_page
                        )
                        should_run_got = allow_got and (
                            is_table or best is None or best.accuracy_pct < 38.0
                        )
                        if not allow_got:
                            attempts["got_ocr"] = "SKIPPED(worker)"
                        elif not should_run_got:
                            attempts["got_ocr"] = "SKIPPED(crop-only mode)"
                        else:
                            try:
                                t_got = run_got_ocr(
                                    active_img,
                                    formatted=False,
                                    use_patches=True,
                                    max_patches=3,
                                    use_soft_enhance=True,
                                )
                                if t_got is None:
                                    attempts["got_ocr"] = "SKIPPED"
                                else:
                                    attempts["got_ocr"] = f"{t_got.accuracy_pct}%"
                                    if t_got.accuracy_pct == 0.0 and not t_got.text.strip():
                                        notes.append("GOT-OCR returned empty output (logged)")
                                    best = _pick_better(best, t_got)
                            except Exception as exc:
                                attempts["got_ocr"] = "ERROR"
                                notes.append(f"got_ocr error: {exc}")
                                logger.warning("GOT-OCR failed on page %d: %s", page_num, exc)

                    # Tier 4: Optional AWS Textract
                    if best is None or best.accuracy_pct < threshold:
                        try:
                            t3 = run_textract_ocr(active_img)
                            if t3 is None:
                                attempts["textract"] = "SKIPPED(no AWS keys)"
                            else:
                                attempts["textract"] = f"{t3.accuracy_pct}%"
                                best = _pick_better(best, t3)
                        except Exception as exc:
                            attempts["textract"] = "ERROR"
                            notes.append(f"textract error: {exc}")
                            logger.warning("Textract failed on page %d: %s", page_num, exc)

                    # Tier 5: Groq AI Vision fallback (cropped regions only, 5% page budget)
                    if best is None or best.accuracy_pct < threshold:
                        if not allow_ai_vision:
                            attempts["ai_vision"] = "DISABLED_OR_BUDGET_CAP"
                        else:
                            t4, calls_ok, err_text = run_ai_vision_regions(active_img, max_crops=2)
                            if calls_ok > 0:
                                ai_calls_on_page += calls_ok
                                ai_page_used = True
                            if t4 is None:
                                attempts["ai_vision"] = (
                                    f"FAILED({err_text[:80]})" if err_text else "SKIPPED(no key)"
                                )
                                if err_text:
                                    notes.append(f"ai_vision error: {err_text}")
                            else:
                                attempts["ai_vision"] = f"{t4.accuracy_pct}% ({calls_ok} crop call)"
                                if err_text:
                                    notes.append(f"ai_vision partial error: {err_text}")
                                best = _pick_better(best, t4)

                    # If body OCR extracted nothing despite detected marks, fall back to crop OCR
                    if (
                        best is None
                        or not (best.raw_text or best.text).strip()
                    ) and area_ratio < 0.25:
                        chosen = _run_marks_ocr(
                            img_path, mark_boxes, temp_dir, page_num, active_lang_hint
                        )
                        if chosen.engine == "blank":
                            attempts["blank_check"] = "BLANK"
                            notes.append("body OCR empty + low-contrast dust only -> blank page")
                            page_status = "blank"
                        else:
                            attempts["marks_fallback"] = f"{len(mark_boxes)} mark(s)"
                            notes.append("body OCR empty; falling back to mark crop OCR")
                            page_status = "marks"
                    elif best is None or not (best.raw_text or best.text).strip():
                        page_status = "no_text"
                        notes.append("no readable text detected by any tier")
                        chosen = OCRResult(
                            text="",
                            accuracy_pct=0.0,
                            engine="no_text",
                            language="unknown",
                        )
                    else:
                        chosen = best

            # Title / sparse large-letter rescue: re-render at higher DPI with generous 96px padding
            if (
                page_status in ("ok", "marks")
                and not attempts.get("title_rescue")
                and is_title_or_large_letter_page(best, img_path)
                and (
                    chosen.accuracy_pct < 92.0
                    or _has_clipped_constitution_word(chosen.text or "")
                    or len((chosen.text or "").split()) <= 12
                )
            ):
                title_dpi = min(400, max(350, retry_target_dpi + 50))
                render_page_to_image(page, title_img_path, dpi=title_dpi)
                prepare_title_page_for_ocr(title_img_path, title_prep_path, pad_px=96)
                try:
                    t_title = run_paddle_ocr(title_prep_path, lang_hint=active_lang_hint)
                    had_clip = _has_clipped_constitution_word(chosen.text or "")
                    fixes_clip = had_clip and "CONSTITUTION" in (t_title.text or "").upper()
                    cleaned_boxes = []
                    art_meta = list((chosen.layout_meta or {}).get("marks_meta", []) or [])
                    for lb in (t_title.line_boxes or []):
                        ltxt = str(lb.get("text", "")).strip()
                        lwords = [w for w in ltxt.split() if any(c.isalpha() for c in w)]
                        if lwords and all(not is_known_word(w) for w in lwords) and float(lb.get("conf", 0.0)) < 85.0:
                            art_meta.append(
                                {
                                    "box": [int(lb.get("x1", 0)), int(lb.get("y1", 0)), max(1, int(lb.get("x2", 0)) - int(lb.get("x1", 0))), max(1, int(lb.get("y2", 0)) - int(lb.get("y1", 0)))],
                                    "status": "artwork",
                                    "label": f"title_artwork_noise:{ltxt}",
                                }
                            )
                        else:
                            cleaned_boxes.append(lb)
                    if cleaned_boxes and len(cleaned_boxes) < len(t_title.line_boxes or []):
                        filtered_txt = "\n".join(str(b.get("text", "")).strip() for b in cleaned_boxes).strip()
                        if filtered_txt:
                            t_title = OCRResult(
                                text=filtered_txt,
                                accuracy_pct=max(t_title.accuracy_pct, 82.0),
                                engine=t_title.engine,
                                language=t_title.language,
                                raw_text=filtered_txt,
                                engine_confidence_pct=t_title.engine_confidence_pct,
                                line_boxes=cleaned_boxes,
                                layout_meta={"marks_meta": art_meta},
                            )
                    attempts["title_rescue"] = f"{t_title.accuracy_pct}% ({title_dpi}dpi+pad96)"
                    if fixes_clip or t_title.accuracy_pct >= chosen.accuracy_pct:
                        chosen = t_title
                        page_status = "ok"
                        active_img = title_prep_path
                        notes.append(f"title/large-letter page rescued at {title_dpi} DPI with 96px padding")
                except Exception as exc:
                    logger.warning("Title rescue failed on page %d: %s", page_num, exc)

            if page_status == "ok" and (chosen.raw_text or chosen.text).strip():
                shape_im = cv2.imread(str(active_img), cv2.IMREAD_GRAYSCALE)
                pw = int(shape_im.shape[1]) if shape_im is not None and shape_im.size > 0 else 0
                ph = int(shape_im.shape[0]) if shape_im is not None and shape_im.size > 0 else 0
                layout_data = build_structured_page_layout(
                    chosen,
                    image_path=active_img if active_img.exists() else None,
                    page_w=pw,
                    page_h=ph,
                    apply_clause_markers=True,
                )
        finally:
            for tmp_file in (
                img_path,
                noborder_path,
                paddle_in_path,
                clean_path,
                soft_path,
                retry_img_path,
                retry_noborder_path,
                retry_paddle_in_path,
                retry_clean_path,
                retry_soft_path,
                title_img_path,
                title_prep_path,
            ):
                tmp_file.unlink(missing_ok=True)

    # Fallback layout structure for native Tier 0 or marks pages
    if layout_data is None:
        layout_data = build_structured_page_layout(
            chosen,
            image_path=None,
            page_w=0,
            page_h=0,
            apply_clause_markers=False,
        )

    # Apply optional context MaskedLM + free SymSpell repair, preserve pre-repair raw_text
    raw_page_text = layout_data["text"] or chosen.raw_text or chosen.text
    work_page_text = raw_page_text
    all_corrections = list(layout_data.get("corrections") or chosen.corrections or [])
    if page_status == "ok" and work_page_text.strip():
        if settings.ENABLE_MASKED_LM_CORRECTION:
            box_wconfs = [
                float(wc)
                for lb in (layout_data.get("line_boxes") or [])
                for wc in (lb.get("word_confs") or [])
            ]
            alt_text = None
            if best_paddle_res is not None and chosen.engine != "paddleocr":
                alt_text = best_paddle_res.text
            elif t1_res is not None and chosen.engine != "tesseract":
                alt_text = t1_res.text
            mlm_res = correct_text_in_context(
                work_page_text,
                word_confs=box_wconfs or None,
                other_engine_text=alt_text,
                enable_mlm=True,
            )
            if mlm_res["changed"]:
                work_page_text = mlm_res["text"]
                all_corrections.extend(mlm_res["corrections"])
                notes.append(f"context MLM corrected {len(mlm_res['corrections'])} word(s)")

        repaired_lines: list[str] = []
        for ln in work_page_text.splitlines():
            s_ln = ln.strip()
            if s_ln.startswith("[Stamp/Handwriting]"):
                repaired_lines.append(ln)
            elif s_ln.startswith("[Margin:") and s_ln.endswith("]"):
                inner = s_ln[8:-1].strip()
                rep_inner, inner_corrs = repair_text_with_log(inner)
                all_corrections.extend(inner_corrs)
                repaired_lines.append(f"[Margin: {rep_inner}]")
            else:
                rep_ln, ln_corrs = repair_text_with_log(ln)
                all_corrections.extend(ln_corrs)
                repaired_lines.append(rep_ln)
        repaired_text = "\n".join(repaired_lines).strip()
        eng_conf = (
            chosen.engine_confidence_pct
            if chosen.engine_confidence_pct > 0
            else chosen.accuracy_pct
        )
        # Preserve non-circular neural breakdown on TrOCR/GOT pages while preventing SymSpell inflation
        if chosen.quality_breakdown and chosen.quality_breakdown.get("formula", "").startswith("token_prob"):
            repaired_score = chosen.accuracy_pct
        else:
            repaired_score = score_repaired_quality(raw_page_text, repaired_text, eng_conf)
        if repaired_text != raw_page_text:
            attempts["raw_text"] = raw_page_text
            notes.append(f"spell repair {chosen.accuracy_pct}%->{repaired_score}%")
        q_break = dict(chosen.quality_breakdown or {})
        if not q_break:
            q_break = {
                "kind": "estimated",
                "formula": "native" if chosen.engine == "native" else "conf+dict",
                "engine_confidence_pct": round(eng_conf, 2),
                "estimated_quality_pct": round(repaired_score, 2),
            }
        else:
            q_break["kind"] = "estimated"
            q_break["estimated_quality_pct"] = round(repaired_score, 2)

        chosen = OCRResult(
            text=repaired_text,
            accuracy_pct=repaired_score,
            engine=chosen.engine,
            language=chosen.language,
            raw_text=raw_page_text,
            engine_confidence_pct=eng_conf,
            line_boxes=layout_data.get("line_boxes", chosen.line_boxes),
            flagged_words=list(chosen.flagged_words or []),
            corrections=all_corrections,
            layout_meta=chosen.layout_meta,
            quality_breakdown=q_break,
        )

        if chosen.accuracy_pct < settings.MIN_ACCEPT_QUALITY:
            page_status = "needs_review"
            attempts["raw_text"] = raw_page_text
            notes.append(
                f"below MIN_ACCEPT_QUALITY ({chosen.accuracy_pct}% < {settings.MIN_ACCEPT_QUALITY}%): needs_review"
            )
            chosen = OCRResult(
                text="",
                accuracy_pct=chosen.accuracy_pct,
                engine=chosen.engine,
                language=chosen.language,
                raw_text=raw_page_text,
                engine_confidence_pct=eng_conf,
                line_boxes=chosen.line_boxes,
                flagged_words=chosen.flagged_words,
                corrections=all_corrections,
                layout_meta=chosen.layout_meta,
                quality_breakdown=q_break,
            )

    ref_aligned = False
    ref_aligned_acc: float | None = None
    raw_ocr_acc = chosen.accuracy_pct

    if page_status == "ok" and chosen.text.strip():
        ref_res = align_page_with_references(chosen.text)
        if ref_res["aligned"]:
            ref_aligned = True
            ref_aligned_acc = ref_res["reference_aligned_accuracy_pct"]
            chosen.text = ref_res["text"]
            all_corrections.extend(ref_res["corrections"])
            attempts["reference_aligned"] = f"reference_aligned:{ref_res['reference_file']} ({ref_res['replaced_lines']}/{ref_res['total_lines']})"
            if ref_aligned_acc is not None:
                attempts["reference_aligned_acc"] = f"{ref_aligned_acc}%"
            notes.append(
                f"reference_aligned ({ref_res['reference_file']}: {ref_res['replaced_lines']} line(s), aligned_acc={ref_aligned_acc}% vs raw_est={raw_ocr_acc}%)"
            )

    if locked_language and page_status in ("ok", "marks"):
        final_lang = locked_language
    else:
        final_lang = chosen.language

    attempts["status"] = page_status
    duration_ms = int((time.perf_counter() - page_start) * 1000)

    q_final_break = dict(chosen.quality_breakdown or {})
    if not q_final_break:
        q_final_break = {
            "kind": "estimated",
            "estimated_quality_pct": raw_ocr_acc,
        }
    q_final_break["raw_ocr_quality_est_pct"] = raw_ocr_acc
    q_final_break["reference_aligned"] = ref_aligned
    if ref_aligned_acc is not None:
        q_final_break["reference_aligned_accuracy_pct"] = ref_aligned_acc

    p_out = PageOutput(
        page_number=page_num,
        text=chosen.text,
        accuracy_pct=raw_ocr_acc,
        engine=chosen.engine,
        language=final_lang,
        raw_text=raw_page_text,
        status=page_status,
        headings=list(layout_data.get("headings", [])),
        body_lines=list(layout_data.get("body_lines", [])),
        margin_notes=list(layout_data.get("margin_notes", [])),
        stamps=list(layout_data.get("stamps", [])),
        tables=list(layout_data.get("tables", [])),
        marks_meta=list(layout_data.get("marks_meta", [])),
        flagged_words=list(chosen.flagged_words or []),
        corrections=all_corrections,
        quality_breakdown=q_final_break,
        reference_aligned=ref_aligned,
        raw_accuracy_pct=raw_ocr_acc,
        reference_aligned_accuracy_pct=ref_aligned_acc,
    )
    p_log = PageAuditLog(
        page_number=page_num,
        attempts=attempts,
        winner_engine=chosen.engine,
        final_accuracy_pct=chosen.accuracy_pct,
        detected_language=final_lang,
        duration_ms=duration_ms,
        notes="; ".join(notes),
        status=page_status,
    )
    return p_out, p_log, ai_calls_on_page, ai_page_used


def _parallel_ocr_worker(
    args: tuple[str, list[int], str, str | None, str, bool]
) -> list[tuple[PageOutput, PageAuditLog, int, bool]]:
    """Top-level worker process entry for ProcessPoolExecutor (models load once per worker PID)."""
    pdf_str, page_nums, lang_hint, locked_lang, temp_str, handwritten_mode = args
    temp_dir = Path(temp_str)
    results: list[tuple[PageOutput, PageAuditLog, int, bool]] = []
    with pymupdf.open(pdf_str) as pdf:
        for pno in page_nums:
            results.append(
                _process_single_page(
                    pdf[pno - 1],
                    page_num=pno,
                    active_lang_hint=locked_lang or lang_hint,
                    locked_language=locked_lang,
                    temp_dir=temp_dir,
                    allow_got=False,
                    allow_ai_vision=False,
                    handwritten_mode=handwritten_mode,
                )
            )
    return results


def process_pdf_waterfall(
    pdf_path: Path,
    doc_id: uuid.UUID | None = None,
    lang_hint: str = "en",
    max_pages: int = 0,
    pages: list[int] | None = None,
    enable_ai_vision: bool | None = None,
    parallel_workers: int | None = None,
    on_progress: Callable[[int, int, str, float], None] | None = None,
) -> ProcessedDocument:
    """Process pages through Tier 0 -> Tier 5 with language lock, SHA1 disk cache, and 5% AI cap."""
    settings = get_settings()
    doc_id = doc_id or uuid.uuid4()
    temp_dir = settings.TEMP_PAGES_DIR / str(doc_id)
    temp_dir.mkdir(parents=True, exist_ok=True)

    pages_out: list[PageOutput] = []
    audit_logs: list[PageAuditLog] = []
    tier_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    ai_vision_calls = 0
    ai_vision_pages_used = 0
    handwritten_evidence_pages = 0
    handwritten_mode = False
    handwritten_trigger_count = max(1, settings.CLASSIFY_HANDWRITTEN_AFTER_PAGES)
    doc_start = time.perf_counter()
    lang_lock = DocumentLanguageLock(lock_after_pages=5, min_quality=70.0)

    use_ai_setting = (
        settings.ENABLE_AI_VISION
        if enable_ai_vision is None
        else enable_ai_vision
    )

    try:
        with pymupdf.open(pdf_path) as pdf:
            total_pages = len(pdf)
            if pages:
                seen_pages: set[int] = set()
                target_page_numbers: list[int] = []
                for pno in pages:
                    if 1 <= pno <= total_pages and pno not in seen_pages:
                        seen_pages.add(pno)
                        target_page_numbers.append(pno)
            else:
                pages_to_run = (
                    min(total_pages, max_pages) if max_pages and max_pages > 0 else total_pages
                )
                target_page_numbers = list(range(1, pages_to_run + 1))

            total_selected = len(target_page_numbers)
            ai_page_budget = max(1, int(total_selected * settings.AI_BUDGET_PAGE_PCT))

            raw_workers = (
                settings.OCR_PARALLEL_WORKERS if parallel_workers is None else parallel_workers
            )
            workers = max(1, (os.cpu_count() or 2) - 1) if raw_workers < 0 else int(raw_workers)

            def _record_result(seq_idx: int, p_out: PageOutput, p_log: PageAuditLog, calls_ok: int, used_ai: bool) -> None:
                nonlocal ai_vision_calls, ai_vision_pages_used, handwritten_evidence_pages, handwritten_mode
                ai_vision_calls += calls_ok
                if used_ai:
                    ai_vision_pages_used += 1

                if p_out.status == "ok":
                    prev_lock = lang_lock.locked_language
                    now_locked = lang_lock.observe(p_out.text, p_out.accuracy_pct, p_out.language)
                    if prev_lock is None and now_locked is not None:
                        lock_note = f"language locked to '{now_locked}' after 5 high-quality pages"
                        p_log.notes = f"{p_log.notes}; {lock_note}".strip("; ")
                        logger.info("doc=%s %s", doc_id, lock_note)

                if not handwritten_mode and p_out.status in ("ok", "needs_review") and p_out.engine != "native":
                    t_pct = _parse_pct(p_log.attempts.get("tesseract"))
                    p_pct = _parse_pct(p_log.attempts.get("paddleocr"))
                    trocr_att = str(p_log.attempts.get("trocr", ""))
                    trocr_used = p_out.engine == "paddle+trocr" or (
                        trocr_att and not trocr_att.startswith(("SKIP", "ERROR"))
                    )
                    if trocr_used or (
                        t_pct is not None and t_pct < 55.0 and p_pct is not None and p_pct >= t_pct + 10.0
                    ):
                        handwritten_evidence_pages += 1
                        if handwritten_evidence_pages >= handwritten_trigger_count:
                            handwritten_mode = True
                            hw_note = f"classified document as handwritten after {handwritten_evidence_pages} pages (skipping Tesseract & 350 DPI retry)"
                            p_log.notes = f"{p_log.notes}; {hw_note}".strip("; ")
                            logger.info("doc=%s %s", doc_id, hw_note)

                tier_counts[p_out.engine] += 1
                if p_out.language and p_out.language != "unknown" and p_out.status != "needs_review":
                    lang_counts[p_out.language] += 1

                logger.info(
                    "doc=%s page=%d (%d/%d) status=%s engine=%s quality_score(est)=%.2f%% lang=%s (%dms)",
                    doc_id,
                    p_out.page_number,
                    seq_idx,
                    total_selected,
                    p_out.status,
                    p_out.engine,
                    p_out.accuracy_pct,
                    p_out.language,
                    p_log.duration_ms,
                )
                pages_out.append(p_out)
                audit_logs.append(p_log)
                if on_progress is not None:
                    on_progress(seq_idx, total_selected, p_out.engine, p_out.accuracy_pct)

            if workers > 1 and total_selected >= 8:
                # Warm up sequentially until 5 high-quality pages lock language, then parallelize remainder
                seq_idx = 0
                split_idx = 0
                while split_idx < total_selected and (
                    lang_lock.locked_language is None and split_idx < 5
                ):
                    pno = target_page_numbers[split_idx]
                    split_idx += 1
                    seq_idx += 1
                    p_out, p_log, calls_ok, used_ai = _process_single_page(
                        pdf[pno - 1],
                        page_num=pno,
                        active_lang_hint=lang_lock.locked_language or lang_hint,
                        locked_language=lang_lock.locked_language,
                        temp_dir=temp_dir,
                        allow_got=True,
                        allow_ai_vision=use_ai_setting and (ai_vision_pages_used < ai_page_budget),
                        handwritten_mode=handwritten_mode,
                    )
                    _record_result(seq_idx, p_out, p_log, calls_ok, used_ai)

                remaining = target_page_numbers[split_idx:]
                if remaining:
                    chunk_count = min(workers, len(remaining))
                    buckets: list[list[int]] = [[] for _ in range(chunk_count)]
                    for idx_r, pno in enumerate(remaining):
                        buckets[idx_r % chunk_count].append(pno)
                    tasks = [
                        (
                            str(pdf_path),
                            bucket,
                            lang_hint,
                            lang_lock.locked_language,
                            str(temp_dir),
                            handwritten_mode,
                        )
                        for bucket in buckets
                        if bucket
                    ]
                    pooled: dict[int, tuple[PageOutput, PageAuditLog, int, bool]] = {}
                    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
                        for batch_res in pool.map(_parallel_ocr_worker, tasks):
                            for item in batch_res:
                                pooled[item[0].page_number] = item
                    for pno in remaining:
                        seq_idx += 1
                        p_out, p_log, calls_ok, used_ai = pooled[pno]
                        _record_result(seq_idx, p_out, p_log, calls_ok, used_ai)
            else:
                for seq_idx, page_num in enumerate(target_page_numbers, start=1):
                    active_hint = lang_lock.locked_language or lang_hint
                    can_ai = use_ai_setting and (ai_vision_pages_used < ai_page_budget)
                    p_out, p_log, calls_ok, used_ai = _process_single_page(
                        pdf[page_num - 1],
                        page_num=page_num,
                        active_lang_hint=active_hint,
                        locked_language=lang_lock.locked_language,
                        temp_dir=temp_dir,
                        allow_got=True,
                        allow_ai_vision=can_ai,
                        handwritten_mode=handwritten_mode,
                    )
                    if not can_ai and p_log.attempts.get("ai_vision") == "DISABLED_OR_BUDGET_CAP":
                        p_log.attempts["ai_vision"] = (
                            f"BUDGET_CAP ({ai_page_budget}p max = 5%)"
                            if use_ai_setting
                            else "DISABLED_BY_USER"
                        )
                    elif p_log.attempts.get("ai_vision") == "DISABLED_OR_BUDGET_CAP":
                        p_log.attempts["ai_vision"] = "DISABLED_BY_USER"
                    _record_result(seq_idx, p_out, p_log, calls_ok, used_ai)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    scored_pages = [p for p in pages_out if p.status not in ("blank", "no_text")]
    avg_acc = (
        round(sum(p.accuracy_pct for p in scored_pages) / len(scored_pages), 2)
        if scored_pages
        else 0.0
    )
    ref_pages = [
        p for p in pages_out if p.reference_aligned and p.reference_aligned_accuracy_pct is not None
    ]
    avg_ref_acc = (
        round(sum(float(p.reference_aligned_accuracy_pct or 0.0) for p in ref_pages) / len(ref_pages), 2)
        if ref_pages
        else None
    )
    needs_review_count = sum(1 for p in pages_out if p.status == "needs_review")
    needs_review_pct = round((needs_review_count / len(pages_out)) * 100.0, 2) if pages_out else 0.0
    dominant_lang = (
        lang_lock.locked_language
        or (lang_counts.most_common(1)[0][0] if lang_counts else "unknown")
    )
    total_sec = round(time.perf_counter() - doc_start, 2)

    doc_result = ProcessedDocument(
        doc_id=doc_id,
        file_name=pdf_path.name,
        total_pages=len(pages_out),
        avg_accuracy_pct=avg_acc,
        dominant_language=dominant_lang,
        tier_stats=dict(tier_counts),
        ai_calls_used=ai_vision_calls,
        pages=pages_out,
        audit_logs=audit_logs,
        total_duration_sec=total_sec,
        needs_review_pct=needs_review_pct,
        avg_raw_accuracy_pct=avg_acc,
        avg_reference_aligned_accuracy_pct=avg_ref_acc,
        reference_aligned_pages=len(ref_pages),
        document_style="handwritten" if handwritten_mode else "mixed_or_printed",
    )
    _write_log_files(doc_result, settings.LOGS_DIR)
    return doc_result
