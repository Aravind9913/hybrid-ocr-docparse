"""Tier 0: Native digital text, adaptive DPI, soft grayscale enhancement, and binarization."""

from pathlib import Path
import re

import cv2
import numpy as np
import pymupdf

from app.ocr.quality_check import (
    OCRResult,
    detect_language,
    detect_script,
    dictionary_ratio,
    is_known_word,
    score_text_quality,
)

_ROMAN_RE = re.compile(r"^(?=[MDCLXVI]+$)M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_ALLOWED_SHORT_CAPS = frozenset(
    {
        "IN", "OF", "TO", "BY", "OR", "AND", "THE", "AT", "ON", "FOR", "NO", "SO", "IT", "IS", "AS", "AN",
        "IF", "WE", "US", "UK", "WP", "CS", "CRP", "CMP", "IA", "OS", "AS", "SA", "SC", "HC", "IPC", "CPC",
        "FIR", "GST", "PAN", "TDS", "DOB", "MOLJ", "ENG", "CON", "ART", "SEC",
    }
)


def has_broken_uppercase_fragments(text: str) -> tuple[bool, list[str]]:
    """Detect broken OCR uppercase fragments (e.g., Preamble 'IFINKITHY 10D EOPLE DE 0 CRATIC EP IC')."""
    if not text or not text.strip():
        return False, []
    fragments: list[str] = []
    # 1) Mixed uppercase + digit glitches inside uppercase phrases (like '10D', '0—', 'D3')
    for tok in re.findall(r"\b(?:[A-Z]+\d[A-Z0-9]*|\d+[A-Z]{1,3})\b", text):
        if not re.fullmatch(r"\d+(?:ST|ND|RD|TH)", tok):
            fragments.append(tok)

    # 2) Non-dictionary uppercase letter tokens (len >= 2) not matching Roman numerals or valid short codes
    for tok in re.findall(r"\b[A-Z]{2,}\b", text):
        if tok in _ALLOWED_SHORT_CAPS or _ROMAN_RE.match(tok):
            continue
        if not is_known_word(tok):
            fragments.append(tok)

    # 3) Spaced single uppercase fragments inside a phrase (e.g. 'D E 0', 'E P I C')
    for m in re.finditer(r"(?:\b[A-Z]\s+){3,}[A-Z]\b", text):
        fragments.append(m.group(0).strip())

    # Deduplicate keeping order
    uniq = list(dict.fromkeys(fragments))
    return len(uniq) >= 2, uniq


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return total number of pages in a PDF file."""
    with pymupdf.open(pdf_path) as doc:
        return len(doc)


def _has_full_page_image(page: pymupdf.Page, min_coverage: float = 0.60) -> bool:
    """Return True if a scanned image covers most of the PDF page (hidden OCR layer check)."""
    try:
        page_area = float(page.rect.width * page.rect.height)
        if page_area <= 0:
            return False
        infos = page.get_image_info()
    except Exception:
        return False

    for info in infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        img_area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
        if (img_area / page_area) >= min_coverage:
            return True
    return False


def extract_native_page(page: pymupdf.Page) -> OCRResult:
    """Extract embedded text from a digital PDF page; rejects broken hidden OCR layers."""
    text = page.get_text("text") or ""
    cleaned = text.strip()
    alnum_cnt = sum(1 for c in cleaned if c.isalnum())
    if len(cleaned) < 4 or alnum_cnt < 4:
        return OCRResult(text="", accuracy_pct=0.0, engine="native", language="unknown")

    has_bg_img = _has_full_page_image(page)
    # Require >=30 chars when a full-page scan image exists so tiny OCR garbage isn't accepted as digital text
    if has_bg_img and len(cleaned) < 30:
        return OCRResult(text="", accuracy_pct=0.0, engine="native", language="unknown")

    quality_score = score_text_quality(cleaned, engine_confidence_pct=99.0)
    # A full-page scan image paired with sparse, low-dictionary, or broken uppercase fragments indicates broken OCR
    if has_bg_img:
        script = detect_script(cleaned)
        broken_caps, _ = has_broken_uppercase_fragments(cleaned)
        if (
            broken_caps
            or len(cleaned) < 120
            or (script in ("Latin", "unknown") and dictionary_ratio(cleaned) < 0.88)
        ):
            quality_score = min(quality_score, 42.0)

    lang = detect_language(cleaned, quality_score=quality_score, min_quality=50.0)
    return OCRResult(
        text=cleaned,
        accuracy_pct=quality_score,
        engine="native",
        language=lang,
        raw_text=cleaned,
        engine_confidence_pct=99.0,
    )


def _measure_ink_lines_and_coverage(image_path: Path) -> tuple[int, float]:
    """Count horizontal ink text rows and foreground ink ratio after border/speckle removal."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return 0, 0.0
    flat = _flatten_paper_gray(gray)
    ink = _zero_edge_band((flat < 215).astype(np.uint8) * 255, edge_frac=0.02)
    text_mask, _, _, _ = _remove_long_lines(ink)
    text_mask = _denoise_speckles(text_mask, min_area=14, min_span=3)
    ink_ratio = float((text_mask > 0).mean())
    row_sum = (text_mask > 0).sum(axis=1)
    min_row_px = max(12, int(gray.shape[1] * 0.015))
    active = row_sum >= min_row_px
    in_band = False
    band_count = 0
    gap = 0
    for flag in active:
        if flag:
            if not in_band:
                band_count += 1
                in_band = True
            gap = 0
        elif in_band:
            gap += 1
            if gap > 4:
                in_band = False
    return band_count, ink_ratio


def validate_native_against_scan(
    page: pymupdf.Page,
    native_res: OCRResult,
    probe_img_path: Path,
    *,
    line_detector_fn=None,
) -> tuple[bool, str]:
    """Validate Tier 0 native text against scanned image line counts (Paddle det + ink coverage) and broken caps.

    Returns ``(is_valid, reason)``. Pure digital pages without full-page scan images always pass.
    """
    if not native_res.text.strip():
        return False, "empty native text"
    if not _has_full_page_image(page, min_coverage=0.25):
        return True, "pure digital page"

    broken_caps, bad_tokens = has_broken_uppercase_fragments(native_res.text)
    if broken_caps:
        return False, f"broken uppercase fragments: {', '.join(bad_tokens[:5])}"

    render_page_to_image(page, probe_img_path, dpi=150)
    try:
        ink_lines, ink_cov = _measure_ink_lines_and_coverage(probe_img_path)
        det_lines = 0
        if line_detector_fn is not None:
            try:
                det_lines = int(line_detector_fn(probe_img_path) or 0)
            except Exception:
                det_lines = 0
        else:
            try:
                from app.ocr.paddle_ocr import count_paddle_detected_lines

                det_lines = count_paddle_detected_lines(probe_img_path)
            except Exception:
                det_lines = 0

        expected_lines = max(det_lines, ink_lines)
        native_lines = len([ln for ln in native_res.text.splitlines() if len(ln.strip()) >= 2])
        if expected_lines >= 4:
            coverage = native_lines / float(expected_lines)
            if coverage < 0.60:
                return (
                    False,
                    f"native covers {native_lines}/{expected_lines} lines ({coverage * 100:.0f}% < 60%; ink_cov={ink_cov:.3f})",
                )
        if ink_cov >= 0.015 and native_lines >= 1 and (len(native_res.text.strip()) / max(1, expected_lines)) < 12.0:
            return False, f"sparse native chars vs ink coverage ({ink_cov:.3f})"
    finally:
        probe_img_path.unlink(missing_ok=True)

    return True, "ok"


def best_render_dpi(page: pymupdf.Page, lo: int = 250, hi: int = 400) -> int:
    """Estimate native scan DPI from the largest embedded image on the PDF page."""
    try:
        infos = page.get_image_info()
    except Exception:
        return lo
    if not infos:
        return lo

    largest = max(infos, key=lambda info: int(info.get("width", 0)) * int(info.get("height", 0)))
    pixel_w = int(largest.get("width", 0))
    bbox = largest.get("bbox")
    if not pixel_w or not bbox or len(bbox) < 4:
        return lo

    width_pts = float(bbox[2]) - float(bbox[0])
    width_in = width_pts / 72.0
    if width_in <= 0.1:
        return lo

    estimated = int(round(pixel_w / width_in))
    return max(lo, min(hi, estimated))


def render_page_to_image(page: pymupdf.Page, out_path: Path, dpi: int = 250) -> Path:
    """Render a PDF page to a PNG image for OCR tiers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(out_path))
    return out_path


def _flatten_paper_gray(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven paper lighting/background while preserving faint ink strokes."""
    dilated = cv2.dilate(gray, np.ones((15, 15), np.uint8))
    bg = cv2.medianBlur(dilated, 31)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def _extract_inner_frame_roi(
    horiz_lines: np.ndarray, vert_lines: np.ndarray, h: int, w: int
) -> tuple[int, int, int, int] | None:
    """Detect outer 4-sided page frame boxes (e.g. parchment borders) without clipping interior tables."""
    nh, _, h_stats, _ = cv2.connectedComponentsWithStats(horiz_lines)
    nv, _, v_stats, _ = cv2.connectedComponentsWithStats(vert_lines)

    left_candidates: list[tuple[int, int, int]] = []
    right_candidates: list[tuple[int, int, int]] = []
    for i in range(1, nv):
        vx = int(v_stats[i, cv2.CC_STAT_LEFT])
        vy = int(v_stats[i, cv2.CC_STAT_TOP])
        vw = int(v_stats[i, cv2.CC_STAT_WIDTH])
        vh = int(v_stats[i, cv2.CC_STAT_HEIGHT])
        if vh >= int(h * 0.38):
            if vx + vw < int(w * 0.28):
                left_candidates.append((vx + vw, vy, vy + vh))
            elif vx > int(w * 0.68):
                right_candidates.append((vx, vy, vy + vh))

    top_candidates: list[int] = []
    bot_candidates: list[int] = []
    for i in range(1, nh):
        hy = int(h_stats[i, cv2.CC_STAT_TOP])
        hw = int(h_stats[i, cv2.CC_STAT_WIDTH])
        hh = int(h_stats[i, cv2.CC_STAT_HEIGHT])
        # Slight page tilt (~0.5 deg) can split thin 1px top/bottom frame rules into >=25%-width spans
        if hw >= int(w * 0.25):
            if hy + hh < int(h * 0.26):
                top_candidates.append(hy + hh)
            elif hy > int(h * 0.72):
                bot_candidates.append(hy)

    if not left_candidates or not right_candidates or (not top_candidates and not bot_candidates):
        return None
    fx0 = max(c[0] for c in left_candidates) + 4
    fx1 = min(c[0] for c in right_candidates) - 4
    v_tops = [c[1] for c in left_candidates + right_candidates]
    v_bots = [c[2] for c in left_candidates + right_candidates]
    fy0 = (max(top_candidates) + 4) if top_candidates else (min(v_tops) + 4)
    fy1 = (min(bot_candidates) - 4) if bot_candidates else (max(v_bots) - 4)
    if (fx1 - fx0) >= int(w * 0.38) and (fy1 - fy0) >= int(h * 0.42):
        return (fx0, fy0, fx1, fy1)
    return None


def _remove_long_lines(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove horizontal and vertical frame lines >= 25% of page width/height from a binary mask."""
    h, w = mask.shape[:2]
    horiz_len = max(20, int(w * 0.25))
    vert_len = max(20, int(h * 0.25))
    h_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    v_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    horiz_lines = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, horiz_k)
    vert_lines = cv2.morphologyEx(v_closed, cv2.MORPH_OPEN, vert_k)
    lines_mask = cv2.bitwise_or(horiz_lines, vert_lines)
    lines_dilated = cv2.dilate(lines_mask, np.ones((3, 3), np.uint8))
    cleaned_mask = cv2.subtract(mask, lines_dilated)
    return cleaned_mask, lines_dilated, horiz_lines, vert_lines


def _zero_edge_band(mask: np.ndarray, edge_frac: float = 0.015) -> np.ndarray:
    """Ignore only a thin scanner-shadow edge band (1.5%), preserving stamps near margins."""
    h, w = mask.shape[:2]
    mh, mw = max(1, int(h * edge_frac)), max(1, int(w * edge_frac))
    out = mask.copy()
    out[:mh, :] = 0
    out[h - mh :, :] = 0
    out[:, :mw] = 0
    out[:, w - mw :] = 0
    return out


def _denoise_speckles(ink_mask: np.ndarray, min_area: int = 14, min_span: int = 4) -> np.ndarray:
    """Drop tiny isolated paper-grain speckles while preserving thin strokes & handwriting."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
    if num_labels <= 1:
        return ink_mask
    keep = np.zeros(num_labels, dtype=np.uint8)
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area >= min_area or bw >= min_span or bh >= min_span:
            keep[i] = 255
    return keep[labels]


def _strip_outer_scanner_bed(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask dark scanner bed & gray edge transition (<200 inside outer 4.5%) connected to image edges."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    rim_mask = np.zeros((h, w), dtype=np.uint8)
    mx, my = max(20, int(w * 0.045)), max(20, int(h * 0.045))
    rim_mask[:my, :] = (gray[:my, :] < 200).astype(np.uint8)
    rim_mask[h - my :, :] = (gray[h - my :, :] < 200).astype(np.uint8)
    rim_mask[:, :mx] = (gray[:, :mx] < 200).astype(np.uint8)
    rim_mask[:, w - mx :] = (gray[:, w - mx :] < 200).astype(np.uint8)

    dark_full = (gray < 145).astype(np.uint8)
    union = np.clip(rim_mask | dark_full, 0, 1).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(union)
    bg_dark = np.zeros((h, w), dtype=np.uint8)
    band = max(4, min(14, int(min(h, w) * 0.015)))
    border_labels = (
        set(np.unique(labels[:band, :]).tolist())
        | set(np.unique(labels[-band:, :]).tolist())
        | set(np.unique(labels[:, :band]).tolist())
        | set(np.unique(labels[:, -band:]).tolist())
    )
    border_labels.discard(0)
    for lbl in border_labels:
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Only erase edge-connected cover/rim regions spanning a major edge or >1% area
        if bw >= int(w * 0.25) or bh >= int(h * 0.25) or area >= int(h * w * 0.01):
            bg_dark[labels == lbl] = 1
    out = bgr.copy()
    out[bg_dark == 1] = 245
    return out, bg_dark


def _is_edge_or_hollow_crease(
    x: int, y: int, bw: int, bh: int, area: int, w: int, h: int, has_color_stamp: bool = False
) -> bool:
    """Identify book-spine/page-edge shadow creases and hollow perimeter arcs (never real stamps/text)."""
    if has_color_stamp:
        return False
    in_lr_margin = x < int(w * 0.14) or (x + bw) > int(w * 0.84)
    in_tb_margin = y < int(h * 0.06) or (y + bh) > int(h * 0.94)
    if in_lr_margin and bh >= int(h * 0.12) and bw <= int(w * 0.12):
        return True
    if in_tb_margin and bw >= int(w * 0.16) and bh <= int(h * 0.08):
        return True
    # Left spine shadow sliver or ultra-thin crease along outer margins
    if in_lr_margin and bw <= int(w * 0.015) and bh >= max(90, int(bw * 6.0)):
        return True
    if (x < int(w * 0.09) or (x + bw) > int(w * 0.95)) and bh >= max(90, int(h * 0.03)) and bw <= int(w * 0.025):
        return True
    # Hollow wide perimeter arc / diagonal scanner shadow shell (<6.5% filled inside giant bbox)
    if (bw >= int(w * 0.20) or bh >= int(h * 0.20)) and (area / max(1, bw * bh)) < 0.065:
        return True
    # Thin sliver or folded corner shadow along outer paper margins
    near_lr = x < int(w * 0.085) or (x + bw) > int(w * 0.915)
    near_tb = y < int(h * 0.055) or (y + bh) > int(h * 0.945)
    if near_lr and bh >= max(60, int(bw * 3.5)):
        return True
    if near_tb and bw >= max(60, int(bh * 3.5)):
        return True
    # Corner paper-fold smudge or dark book-corner shadow hugging top/bottom & left/right margins
    if in_lr_margin and in_tb_margin and area < 5000 and (bh >= int(bw * 3.0) or bw >= int(bh * 3.0) or (near_lr and near_tb)):
        return True
    if (x < int(w * 0.12) or (x + bw) > int(w * 0.88)) and (y < int(h * 0.045) or (y + bh) > int(h * 0.955)):
        return True
    # Small ragged non-color paper/scanner-rim flecks within outer left/right 6.5% or top/bottom 5.5% edges
    if (x < int(w * 0.065) or (x + bw) > int(w * 0.935)) and area < 3500:
        return True
    if (y < int(h * 0.055) or (y + bh) > int(h * 0.945)) and area < 3500:
        return True
    return False


def _remove_book_edge_creases(mask: np.ndarray, stamp_mask: np.ndarray | None = None) -> np.ndarray:
    """Drop curved book-spine, edge-sliver, and hollow perimeter shadows while keeping colored stamps."""
    h, w = mask.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return mask
    drop = np.zeros(num, dtype=bool)
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        has_stamp = False
        if stamp_mask is not None:
            has_stamp = int(np.count_nonzero(stamp_mask[y : y + bh, x : x + bw])) >= 150
        if _is_edge_or_hollow_crease(x, y, bw, bh, area, w, h, has_color_stamp=has_stamp):
            drop[i] = True
    if not drop.any():
        return mask
    out = mask.copy()
    out[drop[labels]] = 0
    return out


def find_marks(image_path: Path) -> list[tuple[int, int, int, int]]:
    """Detect text blocks, faint pencil handwriting (<225), and colored stamps near edges."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return []

    clean_bgr, bg_dark = _strip_outer_scanner_bed(bgr)
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    flat = _flatten_paper_gray(gray)
    ink_mask = (flat < 225).astype(np.uint8) * 255
    ink_mask, _, horiz_lines, vert_lines = _remove_long_lines(ink_mask)
    ink_mask = _zero_edge_band(ink_mask, edge_frac=0.015)
    # Remove isolated parchment dust dots BEFORE 9x25 closing so border speckles don't fuse
    ink_mask = _denoise_speckles(ink_mask, min_area=14, min_span=4)
    ink_mask = _remove_book_edge_creases(ink_mask)

    # If page has a full decorative border box, exclude speckled margin wallpaper outside the frame
    frame_roi = _extract_inner_frame_roi(horiz_lines, vert_lines, h, w)
    if frame_roi is not None:
        fx0, fy0, fx1, fy1 = frame_roi
        masked_ink = np.zeros_like(ink_mask)
        masked_ink[fy0:fy1, fx0:fx1] = ink_mask[fy0:fy1, fx0:fx1]
        ink_mask = masked_ink

    # Colored-ink mask for stamps: kept across full 1.5% margin regardless of frame box
    hsv = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    stamp_bool = (s_ch > 90) & (v_ch > 60) & ~((h_ch >= 10) & (h_ch <= 35))
    stamp_mask = _zero_edge_band(stamp_bool.astype(np.uint8) * 255, edge_frac=0.015)
    stamp_mask[bg_dark == 1] = 0
    stamp_mask, _, _, _ = _remove_long_lines(stamp_mask)

    combined = cv2.bitwise_or(ink_mask, stamp_mask)

    # 9x25 (h=9, w=25) closing joins broken pencil strokes and stamp letters into regions
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)
    closed = _remove_book_edge_creases(closed, stamp_mask=stamp_mask)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    boxes: list[tuple[int, int, int, int, int]] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        has_stamp = int(np.count_nonzero(stamp_mask[y : y + bh, x : x + bw])) >= 150
        if _is_edge_or_hollow_crease(x, y, bw, bh, area, w, h, has_color_stamp=has_stamp):
            continue
        # Keep 4-5 letter words/stamps & codes while rejecting tiny <30px pinhole paper spots
        if area >= 220 and (bw >= 30 or bh >= 30) and bh >= 10:
            boxes.append((area, x, y, bw, bh))

    boxes.sort(key=lambda item: item[0], reverse=True)
    return [(x, y, bw, bh) for _, x, y, bw, bh in boxes]


def _count_clustered_positions(positions: list[int], min_gap: int = 35) -> int:
    if not positions:
        return 0
    positions.sort()
    clusters = 1
    last = positions[0]
    for pos in positions[1:]:
        if (pos - last) >= min_gap:
            clusters += 1
            last = pos
    return clusters


def is_sparse_stamp_or_faint_pencil(image_path: Path, boxes: list[tuple[int, int, int, int]]) -> bool:
    """True for sparse stamps/5-letter notes, vertical margin codes, colored seals, or faint pencil (<0.08 area)."""
    if not boxes or len(boxes) > 45:
        return False
    bgr = cv2.imread(str(image_path))
    if bgr is None or bgr.size == 0:
        return False

    h, w = bgr.shape[:2]
    total_box_area = sum(bw * bh for _, _, bw, bh in boxes)
    area_ratio = float(total_box_area) / float(h * w)
    if area_ratio >= 0.08:
        return False
    # Very tiny isolated 1-2 stamps/5-letter notes (<0.8% of page) use mark-crop OCR directly
    if len(boxes) <= 2 and area_ratio < 0.008:
        return True

    clean_bgr, bg_dark = _strip_outer_scanner_bed(bgr)
    hsv = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    stamp_bool = (s_ch > 80) & (v_ch > 60) & ~((h_ch >= 10) & (h_ch <= 35))
    stamp_bool[bg_dark == 1] = False
    if int(np.count_nonzero(stamp_bool)) >= 150:
        return True

    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    flat = _flatten_paper_gray(gray)
    all_ink = int(np.count_nonzero(flat < 225))
    if all_ink == 0:
        return False
    dark_ink = int(np.count_nonzero(flat < 155))
    # Faint pencil strokes sit mostly in 155..224 rather than dark printed black (<155)
    return (dark_ink / all_ink) < 0.30


def crop_has_meaningful_ink(crop: np.ndarray) -> bool:
    """True when a mark crop contains colored stamp pixels or genuine stroke contrast above paper grain."""
    if crop is None or crop.size == 0:
        return False
    if crop.ndim == 3:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        col = int(np.count_nonzero((s_ch > 80) & (v_ch > 60) & ~((h_ch >= 10) & (h_ch <= 35))))
        if col >= 80:
            return True
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    flat = _flatten_paper_gray(gray)
    dark_px = int((flat < 175).sum())
    faint_px = int((flat < 200).sum())
    raw_std = float(gray.std())
    flat_min = int(flat.min())
    return (dark_px >= 60 and raw_std >= 11.0) or (faint_px >= 280 and flat_min < 190)


def has_table_or_ruling_boxes(image_path: Path) -> bool:
    """Detect interior table grid lines inside 10%..90% while ignoring outer decorative frames."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return False
    h, w = gray.shape[:2]
    y0, y1 = int(h * 0.10), int(h * 0.90)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    inner = gray[y0:y1, x0:x1]
    if inner.size == 0:
        return False

    flat = _flatten_paper_gray(inner)
    mask = (flat < 226).astype(np.uint8) * 255
    ih, iw = mask.shape[:2]
    # Bridge small pixel gaps in faint 1px table grid rules before morphological line opening
    h_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    v_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, int(iw * 0.22)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, int(ih * 0.20))))
    h_lines = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, hk)
    v_lines = cv2.morphologyEx(v_closed, cv2.MORPH_OPEN, vk)
    nh, _, h_stats, _ = cv2.connectedComponentsWithStats(h_lines)
    nv, _, v_stats, _ = cv2.connectedComponentsWithStats(v_lines)
    h_centers = [int(h_stats[i, cv2.CC_STAT_TOP]) for i in range(1, nh)]
    v_centers = [int(v_stats[i, cv2.CC_STAT_LEFT]) for i in range(1, nv)]
    h_count = _count_clustered_positions(h_centers, min_gap=35)
    v_count = _count_clustered_positions(v_centers, min_gap=35)
    return (h_count >= 3 and v_count >= 3) or (v_count >= 3 and h_count >= 2)


def is_blank_page_image(image_path: Path) -> bool:
    """True only when find_marks() detects zero ink or stamp regions on the page."""
    return len(find_marks(image_path)) == 0


def remove_borders_and_crop(image_path: Path, out_path: Path | None = None) -> Path:
    """Erase long decorative border lines and crop cleanly to the inner text bounding box."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read page image: {image_path}")

    flat = _flatten_paper_gray(gray)
    ink_mask = _zero_edge_band((flat < 225).astype(np.uint8) * 255, edge_frac=0.015)
    text_mask, lines_mask, horiz_lines, vert_lines = _remove_long_lines(ink_mask)

    clean_img = flat.copy()
    clean_img[lines_mask > 0] = 255

    # If 4-sided outer decorative border frame exists, ignore outer speckled wallpaper when cropping
    h_img, w_img = clean_img.shape[:2]
    frame_roi = _extract_inner_frame_roi(horiz_lines, vert_lines, h_img, w_img)
    if frame_roi is not None:
        fx0, fy0, fx1, fy1 = frame_roi
        masked_text = np.zeros_like(text_mask)
        masked_text[fy0:fy1, fx0:fx1] = text_mask[fy0:fy1, fx0:fx1]
        text_mask = masked_text

    # Locate inner content using non-trivial text/stroke components so tiny specks don't stretch bbox
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(text_mask)
    xs: list[int] = []
    ys: list[int] = []
    x2s: list[int] = []
    y2s: list[int] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area >= 18 and (bw >= 3 or bh >= 3):
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            xs.append(x)
            ys.append(y)
            x2s.append(x + bw)
            y2s.append(y + bh)

    if xs:
        pad = 24
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(w_img, max(x2s) + pad)
        y1 = min(h_img, max(y2s) + pad)
        if (x1 - x0) >= 80 and (y1 - y0) >= 40:
            clean_img = clean_img[y0:y1, x0:x1]

    target = out_path or image_path.with_name(f"{image_path.stem}_noborder.png")
    cv2.imwrite(str(target), clean_img)
    return target


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate text-line skew angle (-5..+5 deg) using horizontal projection variance."""
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return 0.0
    # Crop inner 84% to ignore dark scanner edges/frames, then downsample for fast projection search
    y0, y1 = int(h * 0.08), int(h * 0.92)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = gray[y0:y1, x0:x1]
    scale = min(1.0, 750.0 / max(1, max(roi.shape)))
    if scale < 1.0:
        roi = cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    flat = _flatten_paper_gray(roi)
    bw = (flat < 200).astype(np.uint8)
    if int(bw.sum()) < 250:
        return 0.0

    rh, rw = bw.shape
    center = (rw / 2.0, rh / 2.0)

    def _proj_var(ang: float) -> float:
        if abs(ang) < 1e-4:
            rot = bw
        else:
            mat = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rot = cv2.warpAffine(bw, mat, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rot.sum(axis=1).astype(np.float64)))

    zero_var = _proj_var(0.0)
    if zero_var <= 1e-6:
        return 0.0

    best_angle = 0.0
    best_var = zero_var
    for ang in np.linspace(-5.0, 5.0, 41):
        v = _proj_var(float(ang))
        if v > best_var:
            best_var = v
            best_angle = float(ang)

    # Fine 0.1-deg pass around coarse winner
    if abs(best_angle) >= 0.25:
        for ang in np.linspace(best_angle - 0.3, best_angle + 0.3, 7):
            v = _proj_var(float(ang))
            if v > best_var:
                best_var = v
                best_angle = float(ang)

    # Rotate only when skew is real (>=0.4 deg) and measurably sharpens row baselines (+8% variance)
    if abs(best_angle) < 0.40 or best_var < (zero_var * 1.08):
        return 0.0
    return round(float(best_angle), 2)


def _deskew_image(img: np.ndarray) -> np.ndarray:
    """Rotate a grayscale or color BGR page image back to horizontal."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    angle = _estimate_skew_angle(gray)
    if angle == 0.0:
        return img
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border_val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(
        img, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=border_val
    )


def deskew_image_if_tilted(image_path: Path) -> float:
    """Straighten a tilted rendered page image in-place when projection skew >= 0.4 deg."""
    bgr = cv2.imread(str(image_path))
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    angle = _estimate_skew_angle(gray)
    if angle == 0.0:
        return 0.0
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    cv2.imwrite(str(image_path), rotated)
    return float(angle)


def _invert_dark_banners(img: np.ndarray) -> np.ndarray:
    """Invert white-text-on-dark-banner header boxes to crisp dark-text-on-white for OCR."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h_img, w_img = gray.shape[:2]
    dark_mask = (gray < 135).astype(np.uint8) * 255
    filled = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, np.ones((9, 17), np.uint8))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(filled)

    out = img.copy()
    max_banner_h = max(90, int(h_img * 0.18))
    for i in range(1, num_labels):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bw < 80 or bh < 18 or bh > max_banner_h:
            continue
        if (area / max(1, bw * bh)) < 0.60:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        # Skip thin outer edge strips
        if x < 5 or y < 5 or (x + bw) > (w_img - 5):
            continue
        roi = gray[y : y + bh, x : x + bw]
        bright_frac = float((roi > 170).mean())
        if float(np.median(roi)) < 135.0 and 0.02 <= bright_frac <= 0.55:
            # Invert dark banner cleanly to high-contrast grayscale inside BGR/gray output
            inv = 255 - roi
            if out.ndim == 3:
                out[y : y + bh, x : x + bw] = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
            else:
                out[y : y + bh, x : x + bw] = inv
    return out


def prepare_paddle_input(image_path: Path, out_path: Path | None = None) -> Path:
    """Strip dark scanner borders, crop tightly inside outer page frames while preserving RGB, and invert dark banners."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read page image: {image_path}")

    clean_bgr, _ = _strip_outer_scanner_bed(bgr)
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    flat = _flatten_paper_gray(gray)
    ink_mask = _zero_edge_band((flat < 225).astype(np.uint8) * 255, edge_frac=0.015)
    text_mask, lines_mask, horiz_lines, vert_lines = _remove_long_lines(ink_mask)
    frame_roi = _extract_inner_frame_roi(horiz_lines, vert_lines, h_img, w_img)

    target = out_path or image_path.with_name(f"{image_path.stem}_paddle_in.png")
    work = clean_bgr.copy()
    if frame_roi is not None:
        fx0, fy0, fx1, fy1 = frame_roi
        # Detect real horizontal text lines (>=120px wide after word closing), ignoring gold wallpaper speckles
        real_text_mask = _denoise_speckles(text_mask, min_area=45, min_span=14)
        word_lines = cv2.morphologyEx(
            real_text_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)),
        )
        n_wl, _, wl_stats, _ = cv2.connectedComponentsWithStats(word_lines)
        outside_wide_lines = 0
        inside_wide_lines = 0
        for wi in range(1, n_wl):
            wx = int(wl_stats[wi, cv2.CC_STAT_LEFT])
            wy = int(wl_stats[wi, cv2.CC_STAT_TOP])
            ww = int(wl_stats[wi, cv2.CC_STAT_WIDTH])
            wh = int(wl_stats[wi, cv2.CC_STAT_HEIGHT])
            if ww < 120 or wh < 10 or wh > 115:
                continue
            cx, cy = wx + ww // 2, wy + wh // 2
            if fx0 <= cx <= fx1 and fy0 <= cy <= fy1:
                inside_wide_lines += 1
            else:
                outside_wide_lines += 1
        # Crop strictly to decorative frame when wide text lines live inside (never clip table headers!)
        if inside_wide_lines >= 3 and (
            outside_wide_lines <= 2
            or (inside_wide_lines >= 12 and inside_wide_lines >= 5 * outside_wide_lines)
        ):
            work[lines_mask > 0] = 255
            pad = 55
            cx0 = max(0, fx0 - pad)
            cy0 = max(0, fy0 - pad)
            cx1 = min(w_img, fx1 + pad)
            cy1 = min(h_img, fy1 + pad)
            work = work[cy0:cy1, cx0:cx1]
            cv2.imwrite(str(target), _invert_dark_banners(work))
            return target

    # Crop large uniform blank margins in RGB so dense scans stay crisp under det_limit_side_len=3000
    content_mask = cv2.bitwise_or(text_mask, (gray < 135).astype(np.uint8) * 255)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(_zero_edge_band(content_mask, edge_frac=0.01))
    xs, ys, x2s, y2s = [], [], [], []
    for i in range(1, num_labels):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 25:
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            xs.append(x)
            ys.append(y)
            x2s.append(x + int(stats[i, cv2.CC_STAT_WIDTH]))
            y2s.append(y + int(stats[i, cv2.CC_STAT_HEIGHT]))
    if xs:
        pad = 28
        cx0 = max(0, min(xs) - pad)
        cy0 = max(0, min(ys) - pad)
        cx1 = min(w_img, max(x2s) + pad)
        cy1 = min(h_img, max(y2s) + pad)
        if (cx1 - cx0) >= 120 and (cy1 - cy0) >= 80:
            work = work[cy0:cy1, cx0:cx1]

    # Never warp/blur raw pixels before PaddleOCR (fixes losing thin '1' digits); invert dark banners only
    cv2.imwrite(str(target), _invert_dark_banners(work))
    return target


def is_dark_cover_page(image_or_path: Path | np.ndarray) -> bool:
    """True when page is a dark cover (e.g., black/navy leather) with bright/gold lettering."""
    if isinstance(image_or_path, (str, Path)):
        gray = cv2.imread(str(image_or_path), cv2.IMREAD_GRAYSCALE)
    else:
        arr = image_or_path
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
    if gray is None or gray.size == 0:
        return False
    med = float(np.median(gray))
    bright_frac = float((gray > 135).mean())
    return med < 105.0 and 0.003 <= bright_frac <= 0.55


def is_title_or_large_letter_page(
    ocr_res: OCRResult | None,
    image_path: Path,
) -> bool:
    """Detect cover/title or sparse large-letter pages where high DPI + padding prevent clipped first glyphs."""
    if is_dark_cover_page(image_path):
        return True
    if ocr_res is None:
        return True
    txt = (ocr_res.raw_text or ocr_res.text or "").strip()
    words = [w for w in txt.split() if any(c.isalnum() for c in w)]
    if len(words) == 0:
        return False
    boxes = ocr_res.line_boxes or []
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    img_h = img.shape[0] if img is not None and img.size > 0 else 2000
    tall_boxes = sum(1 for b in boxes if (int(b.get("y2", 0)) - int(b.get("y1", 0))) >= int(0.024 * img_h))
    upper_words = sum(1 for w in words if len(w) >= 3 and w.isupper())
    # Suspect clipped title initial (e.g. ONSTITUTION instead of CONSTITUTION)
    suspect_clip = bool(words) and any(
        w.upper().startswith("ONSTITUTION") or w.upper().startswith("EPUBLIC")
        for w in words
    )
    return (
        suspect_clip
        or (len(words) <= 18 and (tall_boxes >= 1 or upper_words >= max(1, len(words) // 2)))
        or (len(words) <= 8 and ocr_res.accuracy_pct < 92.0)
    )


def prepare_title_page_for_ocr(
    image_path: Path,
    out_path: Path | None = None,
    pad_px: int = 96,
) -> Path:
    """Render/transform dark covers or ornamental title pages with high contrast and generous outer padding."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    target = out_path or image_path.with_name(f"{image_path.stem}_title_prep.png")
    if is_dark_cover_page(bgr):
        # Gold/light lettering on dark leather: lift warm luminance and invert cleanly onto pure white
        b_ch, g_ch, r_ch = cv2.split(bgr)
        warm_lum = np.maximum(g_ch, r_ch).astype(np.float32)
        bg_med = float(np.median(warm_lum))
        lo = min(135.0, bg_med + 42.0)
        span = max(35.0, 230.0 - lo)
        scaled = np.clip((warm_lum - lo) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
        inverted = 255 - scaled
        # Mild morphological close prevents gold serif hairlines from breaking after inversion
        inverted = cv2.erode(inverted, np.ones((2, 2), np.uint8), iterations=1)
        padded = cv2.copyMakeBorder(
            inverted, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=255
        )
        cv2.imwrite(str(target), cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))
        return target

    # Light ornamental title page: crop safely around ink without clipping edges and add generous white padding
    clean_bgr, _ = _strip_outer_scanner_bed(bgr)
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    flat = _flatten_paper_gray(gray)
    ink_mask = _zero_edge_band((flat < 215).astype(np.uint8) * 255, edge_frac=0.015)
    # Remove very long border lines (>35% width/height) only, keeping all serif strokes intact
    h_k = max(40, int(w_img * 0.35))
    v_k = max(40, int(h_img * 0.35))
    h_lines = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_k, 1)))
    v_lines = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k)))
    work = clean_bgr.copy()
    frame_lines = cv2.bitwise_or(h_lines, v_lines)
    # Only erase line pixels that are pure long border lines (dilate conservatively by 1px)
    work[frame_lines > 0] = 255

    # Crop outer dark edge margins if content stays centered, keeping generous margin before adding pad_px
    content_mask = _denoise_speckles(cv2.subtract(ink_mask, frame_lines), min_area=20, min_span=4)
    n_lbl, _, st, _ = cv2.connectedComponentsWithStats(content_mask)
    xs, ys, x2s, y2s = [], [], [], []
    for i in range(1, n_lbl):
        if int(st[i, cv2.CC_STAT_AREA]) >= 20:
            x = int(st[i, cv2.CC_STAT_LEFT])
            y = int(st[i, cv2.CC_STAT_TOP])
            xs.append(x)
            ys.append(y)
            x2s.append(x + int(st[i, cv2.CC_STAT_WIDTH]))
            y2s.append(y + int(st[i, cv2.CC_STAT_HEIGHT]))
    if xs:
        cx0 = max(0, min(xs) - 48)
        cy0 = max(0, min(ys) - 48)
        cx1 = min(w_img, max(x2s) + 48)
        cy1 = min(h_img, max(y2s) + 48)
        if (cx1 - cx0) >= 160 and (cy1 - cy0) >= 100:
            work = work[cy0:cy1, cx0:cx1]

    padded = cv2.copyMakeBorder(
        work, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    cv2.imwrite(str(target), padded)
    return target


def soft_enhance(image_path: Path, out_path: Path | None = None) -> Path:
    """Enhance paper contrast & faint ink in GRAYSCALE without double-washing already flattened images."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read page image: {image_path}")

    already_cropped = image_path.stem.endswith(("_noborder", "_paddle_in"))
    work = gray if already_cropped else _deskew_image(gray)
    # Skip second background division when background is already uniform bright paper (prevents pale ink washout)
    p90 = float(np.percentile(work, 90))
    flat = work if (already_cropped and p90 >= 242.0) else _flatten_paper_gray(work)

    # Gentle CLAHE contrast boost blended smoothly to preserve thin cursive ascenders/descenders
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    clahe_img = clahe.apply(flat)
    contrasted = cv2.addWeighted(flat, 0.60, clahe_img, 0.40, 0)

    # Mild unsharp mask to crisp thin strokes without breaking them
    blurred = cv2.GaussianBlur(contrasted, (0, 0), 1.2)
    sharpened = cv2.addWeighted(contrasted, 1.25, blurred, -0.25, 0)

    target = out_path or image_path.with_name(f"{image_path.stem}_soft.png")
    cv2.imwrite(str(target), sharpened)
    return target


def preprocess_image_for_ocr(image_path: Path, out_path: Path | None = None) -> Path:
    """Binarized preprocessing kept ONLY as optional last retry for Tesseract."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read page image: {image_path}")

    denoised = cv2.medianBlur(gray, 3)
    deskewed = _deskew_image(denoised)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(deskewed)
    cleaned = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )

    target = out_path or image_path.with_name(f"{image_path.stem}_clean.png")
    cv2.imwrite(str(target), cleaned)
    return target
