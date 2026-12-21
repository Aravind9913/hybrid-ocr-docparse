"""Tier 2: Lightweight PaddleOCR with full-resolution det_limit_side_len=2400 & soft_enhance."""

import logging
import os
from pathlib import Path
import re
import tempfile

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_mkldnn", "0")

# Import torch before paddleocr on Windows to avoid shm.dll WinError 127.
import cv2
import torch  # noqa: F401
from paddleocr import PaddleOCR

from app.config import get_settings
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.pdf_native import soft_enhance
from app.ocr.quality_check import (
    OCRResult,
    detect_language,
    map_lang_to_paddle,
    score_text_quality,
)

logger = logging.getLogger(__name__)
_PADDLE_CACHE: dict[str, PaddleOCR] = {}
_LIST_MARKER_RE = re.compile(r"^[\(\[]?(?:\d{1,2}|[ivxIVX]{1,4}|[A-Za-z])[\.\)\]]?$|^[•\-\*\.]+$")


def _build_light_paddle(paddle_lang: str) -> PaddleOCR:
    """Create a low-RAM mobile PaddleOCR without downscaling 200+ DPI pages."""
    base = {
        "use_angle_cls": True,
        "lang": paddle_lang,
        "use_gpu": False,
        "enable_mkldnn": False,
        "show_log": False,
    }
    det_kwargs = {
        "det_limit_side_len": 3000,
        "det_limit_type": "max",
        "det_db_thresh": 0.18,
        "det_db_box_thresh": 0.42,
        "det_db_unclip_ratio": 2.2,
    }

    attempts = [
        {**base, "ocr_version": "PP-OCRv4", **det_kwargs},
        {**base, **det_kwargs},
        {**base, "det_limit_side_len": 2400, "det_limit_type": "max"},
        base,
        {"use_angle_cls": True, "lang": paddle_lang, "show_log": False},
    ]
    for kw in attempts:
        try:
            return PaddleOCR(**kw)
        except TypeError:
            continue
    return PaddleOCR(use_angle_cls=True, lang=paddle_lang)


def _get_paddle_engine(paddle_lang: str) -> PaddleOCR:
    if paddle_lang not in _PADDLE_CACHE:
        try:
            _PADDLE_CACHE[paddle_lang] = _build_light_paddle(paddle_lang)
        except Exception:
            _PADDLE_CACHE[paddle_lang] = _build_light_paddle("en")
    return _PADDLE_CACHE[paddle_lang]


def _extract_box_records(raw_result, y_offset: int = 0) -> list[dict]:
    """Flatten PaddleOCR raw result into normalized (x1, y1, x2, y2, text, conf_pct) records."""
    records: list[dict] = []
    if not raw_result:
        return records
    for page_items in raw_result:
        if not page_items:
            continue
        for item in page_items:
            if not item or len(item) < 2:
                continue
            pts = item[0]
            text_info = item[1]
            if not isinstance(text_info, (list, tuple)) or len(text_info) < 2:
                continue
            line_text = str(text_info[0]).strip()
            conf_pct = float(text_info[1]) * 100.0
            if not line_text:
                continue
            if isinstance(pts, (list, tuple)) and len(pts) >= 4:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) + y_offset for p in pts]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
            else:
                x1 = x2 = 0.0
                y1 = y2 = float(y_offset)
            records.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "yc": (y1 + y2) * 0.5,
                    "h": max(8.0, y2 - y1),
                    "text": line_text,
                    "conf": conf_pct,
                }
            )
    return records


def _deduplicate_strip_records(records: list[dict]) -> list[dict]:
    """Remove duplicate detections produced across overlapping horizontal strip seams."""
    deduped: list[dict] = []
    for rec in records:
        replaced = False
        for i, existing in enumerate(deduped):
            y_close = abs(rec["yc"] - existing["yc"]) <= 0.55 * min(rec["h"], existing["h"])
            inter_x = max(0.0, min(rec["x2"], existing["x2"]) - max(rec["x1"], existing["x1"]))
            min_w = max(1.0, min(rec["x2"] - rec["x1"], existing["x2"] - existing["x1"]))
            if y_close and (inter_x / min_w) >= 0.45:
                # Keep whichever detection captured more text or higher confidence
                rec_score = (len(rec["text"]), rec["conf"])
                ext_score = (len(existing["text"]), existing["conf"])
                if rec_score > ext_score:
                    deduped[i] = rec
                replaced = True
                break
        if not replaced:
            deduped.append(rec)
    return deduped


def _cluster_rows(group: list[dict]) -> list[list[dict]]:
    """Group side-by-side fragments on one horizontal line while keeping stacked lines separate."""
    ordered = sorted(group, key=lambda r: r["yc"])
    rows: list[list[dict]] = []
    for r in ordered:
        if rows:
            cur = rows[-1]
            row_yc = sum(b["yc"] for b in cur) / len(cur)
            row_h = max(b["h"] for b in cur)
            row_y1 = min(b["y1"] for b in cur)
            row_y2 = max(b["y2"] for b in cur)
            inter_y = min(row_y2, r["y2"]) - max(row_y1, r["y1"])
            min_h = max(1.0, min(row_h, r["h"]))
            avg_h = sum(b["h"] for b in cur) / len(cur)
            union_h = max(row_y2, r["y2"]) - min(row_y1, r["y1"])
            has_x_overlap = any(
                (min(b["x2"], r["x2"]) - max(b["x1"], r["x1"]))
                >= 0.25 * max(1.0, min(b["x2"] - b["x1"], r["x2"] - r["x1"]))
                for b in cur
            )
            if has_x_overlap:
                # Stacked vertically above/below: only merge if nearly identical vertical band
                same_row = (
                    (inter_y / min_h) >= 0.58
                    and abs(r["yc"] - row_yc) <= 0.38 * max(avg_h, r["h"])
                    and union_h <= max(18.0, 1.55 * max(avg_h, r["h"]))
                )
            else:
                # Side-by-side fragments on an arched/tilted line: merge flexibly without chaining down rows
                same_row = (
                    (
                        abs(r["yc"] - row_yc) <= 0.56 * max(row_h, r["h"])
                        or (inter_y / min_h) >= 0.28
                    )
                    and union_h <= max(24.0, 2.05 * max(avg_h, r["h"]))
                )
            if same_row:
                cur.append(r)
                continue
        rows.append([r])
    rows.sort(key=lambda row: sum(b["yc"] for b in row) / len(row))
    for row in rows:
        row.sort(key=lambda r: r["x1"])
    return rows


def _find_panel_split_x(boxes: list[dict], page_w: int) -> tuple[float, float] | None:
    """Return (split_x, gap_width) if an empty vertical corridor separates side-by-side panels."""
    if len(boxes) < 6 or page_w <= 0:
        return None
    by_x = sorted(boxes, key=lambda r: r["x1"])
    run_max_x2 = by_x[0]["x2"]
    best_gap = 0.0
    best_split = 0.0
    min_gap = max(36.0, 0.04 * page_w)
    for b in by_x[1:]:
        gap = b["x1"] - run_max_x2
        if gap >= min_gap and gap > best_gap:
            best_gap = gap
            best_split = (run_max_x2 + b["x1"]) * 0.5
        if b["x2"] > run_max_x2:
            run_max_x2 = b["x2"]
    return (best_split, best_gap) if best_gap >= min_gap else None


def _is_independent_panel_band(sub_rows: list[list[dict]], page_w: int) -> tuple[bool, float]:
    """Check whether consecutive rows form two independent side-by-side panels (not aligned table columns)."""
    boxes = [b for row in sub_rows for b in row]
    split_info = _find_panel_split_x(boxes, page_w)
    if split_info is None:
        return False, 0.0
    split_x, gap_w = split_info
    left_boxes = [b for b in boxes if b["x2"] <= split_x]
    right_boxes = [b for b in boxes if b["x1"] >= split_x]
    if not left_boxes or not right_boxes:
        return False, 0.0

    left_rows = _cluster_rows(left_boxes)
    right_rows = _cluster_rows(right_boxes)
    if len(left_rows) < 3 or len(right_rows) < 3:
        return False, 0.0

    left_meta = [
        (sum(b["yc"] for b in lr) / len(lr), max(b["h"] for b in lr)) for lr in left_rows
    ]
    right_meta = [
        (sum(b["yc"] for b in rr) / len(rr), max(b["h"] for b in rr)) for rr in right_rows
    ]
    right_aligned = sum(
        1
        for r_yc, r_h in right_meta
        if any(abs(r_yc - l_yc) <= 0.40 * max(r_h, l_h) for l_yc, l_h in left_meta)
    )
    left_aligned = sum(
        1
        for l_yc, l_h in left_meta
        if any(abs(l_yc - r_yc) <= 0.40 * max(l_h, r_h) for r_yc, r_h in right_meta)
    )
    right_align_ratio = right_aligned / len(right_rows)
    left_align_ratio = left_aligned / len(left_rows)

    left_max_cols = max(len(lr) for lr in left_rows)
    right_max_cols = max(len(rr) for rr in right_rows)
    # Only split when one side is a narrow 1-col standalone card (e.g. RESULT box) & rows don't align
    if min(left_max_cols, right_max_cols) <= 1 and right_align_ratio < 0.65 and left_align_ratio < 0.65:
        return True, split_x
    return False, 0.0


def _split_side_by_side_panel_bands(rows: list[list[dict]], page_w: int) -> list[list[dict]]:
    """Separate side-by-side independent cards/panels (e.g. summary vs RESULT box) into sequential blocks."""
    out: list[list[dict]] = []
    i = 0
    n = len(rows)
    while i < n:
        matched_end: int | None = None
        matched_split_x = 0.0
        # Find the longest multi-row band starting at i that cleanly splits into two panels
        for j in range(n, i + 3, -1):
            ok, split_x = _is_independent_panel_band(rows[i:j], page_w)
            if ok:
                matched_end = j
                matched_split_x = split_x
                break
        if matched_end is not None:
            band_boxes = [b for row in rows[i:matched_end] for b in row]
            left_boxes = [b for b in band_boxes if b["x2"] <= matched_split_x]
            right_boxes = [b for b in band_boxes if b["x1"] >= matched_split_x]
            out.extend(_cluster_rows(left_boxes))
            out.extend(_cluster_rows(right_boxes))
            i = matched_end
        else:
            out.append(rows[i])
            i += 1
    return out


def _row_has_table_columns(row: list[dict], span_w: float) -> bool:
    """True when a row has distinct horizontal cell gutters (>6% of span) rather than split prose words."""
    if len(row) < 2:
        return False
    min_cell_gap = max(65.0, 0.06 * span_w)
    return any((row[i]["x1"] - row[i - 1]["x2"]) >= min_cell_gap for i in range(1, len(row)))


def _split_left_margin_notes(records: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """Detect a clean gutter separating narrow left-margin headings from wide main-body prose."""
    if len(records) < 4:
        return None
    x0 = min(r["x1"] for r in records)
    x1 = max(r["x2"] for r in records)
    span_w = x1 - x0
    if span_w <= 120:
        return None

    wide_boxes = sorted(
        (r for r in records if (r["x2"] - r["x1"]) >= span_w * 0.25),
        key=lambda r: r["x1"],
    )
    if len(wide_boxes) < 3:
        return None

    # Candidate left edges from wide lines inside left 6%..48% of content span
    cand_edges = sorted(
        {round(b["x1"], 1) for b in wide_boxes[: max(4, (len(wide_boxes) * 2) // 3)]}
    )
    best_choice: tuple[float, int] | None = None
    for edge in cand_edges:
        if edge <= x0 + span_w * 0.06 or edge >= x0 + span_w * 0.48:
            continue
        margin_cand = [
            r
            for r in records
            if r["x1"] <= edge - span_w * 0.08
            and (r["x2"] - r["x1"]) <= span_w * 0.25
            and r["x2"] <= edge + 22.0
            and not _LIST_MARKER_RE.fullmatch(r["text"].strip())
            and sum(c.isalpha() for c in r["text"]) >= 3
        ]
        body_cand = [r for r in records if r["x1"] >= edge - 12.0]
        margin_set = {id(r) for r in margin_cand}
        body_set = {id(r) for r in body_cand}
        real_bridge = [
            r
            for r in records
            if id(r) not in margin_set
            and id(r) not in body_set
            and len(r["text"].strip()) >= 3
        ]
        # Tolerate up to a few wide prose lines whose left edge accidentally merged a margin token
        max_bridges = max(3, len(margin_cand))
        if (
            len(margin_cand) < 2
            or len(body_cand) < 3
            or len(real_bridge) > max_bridges
        ):
            continue
        final_body = body_cand + real_bridge
        body_rows = _cluster_rows(final_body)
        has_wide_prose = max((r["x2"] - r["x1"]) for r in final_body) >= span_w * 0.40
        looks_like_table = (
            not has_wide_prose
            or sum(1 for row in body_rows if len(row) >= 3 and _row_has_table_columns(row, span_w)) >= 2
        )
        if not looks_like_table:
            if best_choice is None or len(margin_cand) > best_choice[1]:
                best_choice = (edge, len(margin_cand))

    if best_choice is None:
        return None
    split_x = best_choice[0]
    margin_recs = [
        r
        for r in records
        if r["x1"] <= split_x - span_w * 0.08
        and (r["x2"] - r["x1"]) <= span_w * 0.25
        and r["x2"] <= split_x + 22.0
        and not _LIST_MARKER_RE.fullmatch(r["text"].strip())
        and sum(c.isalpha() for c in r["text"]) >= 3
    ]
    margin_ids = {id(r) for r in margin_recs}
    body_recs = [
        r
        for r in records
        if id(r) not in margin_ids
        and (
            r["x1"] >= split_x - 12.0
            or (len(r["text"].strip()) >= 3 and r["x2"] > split_x + span_w * 0.20)
            or float(r["conf"]) >= 82.0
        )
    ]
    return body_recs, margin_recs


def _group_rows_and_layout(records: list[dict], page_w: int) -> tuple[list[list[dict]], bool]:
    """Group OCR boxes into horizontal rows in reading order and report whether layout is prose."""
    if len(records) <= 1 or page_w <= 0:
        return ([sorted(records, key=lambda r: r["x1"])] if records else []), True

    split_margin = _split_left_margin_notes(records)
    if split_margin is not None:
        body_recs, margin_recs = split_margin
        for r in body_recs:
            r["is_margin"] = False
        for r in margin_recs:
            r["is_margin"] = True
        rows = _cluster_rows(body_recs) + _cluster_rows(margin_recs)
        return rows, True

    base_rows = _cluster_rows(records)
    split_rows = _split_side_by_side_panel_bands(base_rows, page_w)
    is_table = sum(1 for r in split_rows if len(r) >= 3) >= 2 or any(
        len(r) == 2 and (r[1]["x1"] - r[0]["x2"]) >= max(160.0, 0.14 * page_w)
        for r in split_rows
    )
    return split_rows, not is_table


def _group_records_by_row(records: list[dict], page_w: int) -> list[list[dict]]:
    """Group OCR boxes into horizontal rows in reading order, keeping margins and side-by-side panels separate."""
    rows, _ = _group_rows_and_layout(records, page_w)
    return rows


def _sort_records_reading_order(records: list[dict], page_w: int) -> list[dict]:
    """Flatten row-grouped OCR boxes into reading order."""
    return [rec for row in _group_records_by_row(records, page_w) for rec in row]


def _format_row_line(row: list[dict], is_prose_layout: bool = True) -> str:
    """Format one horizontal row, keeping genuine table columns aligned without adding pipes to normal tabs."""
    if len(row) == 1:
        return row[0]["text"]
    row_h = max(r["h"] for r in row)
    if len(row) >= 3 or not is_prose_layout:
        min_gap = max(24.0, 1.1 * row_h)
    else:
        min_gap = max(140.0, 4.5 * row_h)
    wide_gaps = sum(
        1 for i in range(1, len(row)) if (row[i]["x1"] - row[i - 1]["x2"]) >= min_gap
    )
    sep = " | " if (len(row) >= 3 or (len(row) == 2 and wide_gaps == 1)) else " "
    return sep.join(r["text"] for r in row)


def _find_clean_split_y(img, target_y: int, search_radius: int = 160) -> int:
    """Locate the cleanest white horizontal whitespace row near target_y so lines aren't sliced."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = gray.shape[0]
    y_lo = max(100, target_y - search_radius)
    y_hi = min(h - 100, target_y + search_radius)
    if y_hi <= y_lo:
        return target_y
    band = gray[y_lo:y_hi, :]
    dark_counts = (band < 210).sum(axis=1)
    best_offset = int(dark_counts.argmin())
    return y_lo + best_offset


def _run_single_paddle(image_path: Path, lang_hint: str) -> OCRResult:
    paddle_lang = map_lang_to_paddle(lang_hint)
    engine = _get_paddle_engine(paddle_lang)

    img = cv2.imread(str(image_path))
    if img is None:
        return OCRResult(text="", accuracy_pct=0.0, engine="paddleocr", language=lang_hint)

    h_img, w_img = img.shape[:2]
    all_records: list[dict] = []

    try:
        # Only split ultra-tall pages (>2900px) along a clean whitespace gutter (never cut lines!)
        if h_img > 2900:
            split_y = _find_clean_split_y(img, h_img // 2)
            overlap = 30
            with tempfile.TemporaryDirectory() as strip_tmp:
                strip_dir = Path(strip_tmp)
                p1 = strip_dir / "top.png"
                p2 = strip_dir / "bot.png"
                cv2.imwrite(str(p1), img[: min(h_img, split_y + overlap), :])
                y2_start = max(0, split_y - overlap)
                cv2.imwrite(str(p2), img[y2_start:, :])
                all_records.extend(_extract_box_records(engine.ocr(str(p1), cls=True), y_offset=0))
                all_records.extend(_extract_box_records(engine.ocr(str(p2), cls=True), y_offset=y2_start))
            all_records = _deduplicate_strip_records(all_records)
        else:
            raw_result = engine.ocr(str(image_path), cls=True)
            all_records = _extract_box_records(raw_result, y_offset=0)
    except Exception as exc:
        logger.warning("PaddleOCR failed on %s (%s); escalating.", image_path.name, exc)
        return OCRResult(text="", accuracy_pct=0.0, engine="paddleocr", language=lang_hint)

    # Drop isolated 1-char non-alnum punctuation & tiny low-conf outer 2-char dust specks
    content_xs = [r["x1"] for r in all_records if len(r["text"].strip()) >= 4 and r["conf"] >= 75.0]
    min_cx = min(content_xs) if content_xs else 0.0
    max_cx2 = max(
        (r["x2"] for r in all_records if len(r["text"].strip()) >= 4 and r["conf"] >= 75.0),
        default=float(w_img),
    )
    filtered: list[dict] = []
    for rec in all_records:
        txt = rec["text"].strip()
        if len(txt) == 1 and not txt.isalnum():
            continue
        outside_body = rec["x2"] < (min_cx - 40.0) or rec["x1"] > (max_cx2 + 40.0)
        if outside_body and len(txt) <= 2 and float(rec["conf"]) < 78.0:
            continue
        filtered.append(rec)

    row_groups, is_prose_layout = _group_rows_and_layout(filtered, w_img)
    sorted_records = [rec for row in row_groups for rec in row]
    lines: list[str] = [_format_row_line(row, is_prose_layout=is_prose_layout) for row in row_groups]
    weighted_sum = 0.0
    total_weight = 0
    for rec in sorted_records:
        weight = len(rec["text"])
        weighted_sum += rec["conf"] * weight
        total_weight += weight

    full_text = "\n".join(lines).strip()
    raw_conf_pct = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    quality_score = score_text_quality(full_text, raw_conf_pct)
    detected_lang = detect_language(full_text, quality_score=quality_score)
    if detected_lang == "unknown" and quality_score >= 40.0:
        detected_lang = lang_hint

    # Merge horizontal fragments in each prose row into ONE full unbroken line box for TrOCR rescue
    box_meta: list[dict] = []
    for row in row_groups:
        row_h = max(r["h"] for r in row)
        row_is_margin = all(bool(r.get("is_margin", False)) for r in row)
        row_role = "margin" if row_is_margin else ("body" if is_prose_layout else "table")
        segments_meta = [
            {
                "x1": int(r["x1"]),
                "y1": int(r["y1"]),
                "x2": int(r["x2"]),
                "y2": int(r["y2"]),
                "text": str(r["text"]),
                "conf": round(float(r["conf"]), 2),
            }
            for r in row
        ]
        has_wide_col_gap = any(
            (row[i]["x1"] - row[i - 1]["x2"]) >= max(240.0, 0.14 * w_img)
            for i in range(1, len(row))
        )
        if is_prose_layout and len(row) >= 2 and not has_wide_col_gap:
            row_txt = _format_row_line(row)
            w_chars = sum(max(1, len(r["text"])) for r in row)
            r_conf = sum(r["conf"] * max(1, len(r["text"])) for r in row) / max(1, w_chars)
            box_meta.append(
                {
                    "x1": int(min(r["x1"] for r in row)),
                    "y1": int(min(r["y1"] for r in row)),
                    "x2": int(max(r["x2"] for r in row)),
                    "y2": int(max(r["y2"] for r in row)),
                    "text": row_txt,
                    "conf": round(float(r_conf), 2),
                    "is_prose": not row_is_margin,
                    "role": row_role,
                    "segments": segments_meta,
                }
            )
        else:
            for r in row:
                seg_role = "margin" if r.get("is_margin") else ("body" if is_prose_layout else "table")
                box_meta.append(
                    {
                        "x1": int(r["x1"]),
                        "y1": int(r["y1"]),
                        "x2": int(r["x2"]),
                        "y2": int(r["y2"]),
                        "text": r["text"],
                        "conf": round(float(r["conf"]), 2),
                        "is_prose": is_prose_layout and not r.get("is_margin") and len(row) == 1 and (r["x2"] - r["x1"]) >= 0.25 * w_img,
                        "role": seg_role,
                        "segments": [
                            {
                                "x1": int(r["x1"]),
                                "y1": int(r["y1"]),
                                "x2": int(r["x2"]),
                                "y2": int(r["y2"]),
                                "text": str(r["text"]),
                                "conf": round(float(r["conf"]), 2),
                            }
                        ],
                    }
                )

    return OCRResult(
        text=full_text,
        accuracy_pct=quality_score,
        engine="paddleocr",
        language=detected_lang,
        raw_text=full_text,
        engine_confidence_pct=round(raw_conf_pct, 2),
        line_boxes=box_meta,
    )


def run_paddle_ocr(
    image_path: Path, lang_hint: str = "en", soft_image_path: Path | None = None
) -> OCRResult:
    """Run lightweight PaddleOCR on raw image (with SHA1 disk cache + grayscale soft_enhance retry)."""
    settings = get_settings()
    paddle_lang = map_lang_to_paddle(lang_hint)
    cache_key = f"paddleocr_v11:{paddle_lang}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    best = _run_single_paddle(image_path, lang_hint)
    if best.accuracy_pct >= settings.ACCURACY_THRESHOLD:
        save_cached_ocr(img_sha1, cache_key, best)
        return best

    # Retry on grayscale soft-enhanced image (NO harsh binarization for deep-learning OCR!)
    target_soft = soft_image_path or image_path.with_name(f"{image_path.stem}_soft.png")
    if not target_soft.exists():
        soft_enhance(image_path, target_soft)
    soft_res = _run_single_paddle(target_soft, lang_hint)
    chosen = soft_res if soft_res.accuracy_pct > best.accuracy_pct else best
    save_cached_ocr(img_sha1, cache_key, chosen)
    return chosen


def count_paddle_detected_lines(image_path: Path, lang_hint: str = "en") -> int:
    """Run PaddleOCR detection-only pass (det=True, rec=False) and count clustered horizontal text lines."""
    settings_lang = map_lang_to_paddle(lang_hint)
    try:
        engine = _get_paddle_engine(settings_lang)
        raw_boxes = engine.ocr(str(image_path), det=True, rec=False, cls=False)
    except Exception:
        return 0
    if not raw_boxes:
        return 0
    boxes_page = raw_boxes[0] if isinstance(raw_boxes[0], list) else raw_boxes
    if not boxes_page:
        return 0
    records: list[dict] = []
    for item in boxes_page:
        pts = item[0] if (isinstance(item, (list, tuple)) and item and isinstance(item[0], (list, tuple)) and isinstance(item[0][0], (list, tuple))) else item
        if not isinstance(pts, (list, tuple)) or len(pts) < 4:
            continue
        try:
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
        except Exception:
            continue
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if (x2 - x1) < 8 or (y2 - y1) < 6:
            continue
        records.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "yc": 0.5 * (y1 + y2),
                "h": max(8.0, y2 - y1),
                "text": "x",
                "conf": 90.0,
            }
        )
    if not records:
        return 0
    return len(_cluster_rows(records))
