"""Task 3: Line-start clause marker cropper (Tesseract psm 7 whitelist) and sequence repair."""

import logging
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import pytesseract

from app.ocr.tesseract_ocr import _configure_tesseract, _get_tessdata_best_dir

logger = logging.getLogger(__name__)

CLAUSE_WHITELIST = "()abcdivx0123456789."
_KNOWN_MISREAD_STEMS = {"was", "var", "dis", "ads", "ver", "mr", "ii"}
_ROMAN_SEQ = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]

_EXPLICIT_PAREN_LETTER_RE = re.compile(r"^\(\s*([a-zA-Z])\s*\)(?:\s+(.*))?$")
_EXPLICIT_PAREN_NUM_RE = re.compile(r"^\(\s*(\d{1,2})\s*\)(?:\s+(.*))?$")
_EXPLICIT_PAREN_ROMAN_RE = re.compile(r"^\(\s*(i{1,3}|iv|v|vi{0,3}|ix|x)\s*\)(?:\s+(.*))?$", re.IGNORECASE)
_UNCLOSED_MARKER_RE = re.compile(r"^(?:\(\s*([a-z0-9]{1,3})|([a-z0-9]{1,2})\))(?:\s+(.*))?$", re.IGNORECASE)
_FIRST_TOKEN_RE = re.compile(r"^([^\s]+)(?:\s+(.*))?$")


def _crop_left_marker_region(
    bgr_img: np.ndarray,
    box: dict,
    crop_width: int = 90,
    pad_left: int = 24,
) -> np.ndarray | None:
    """Crop the left ~90px region around a line box to isolate clause markers like (a), (b), (1), (2)."""
    if bgr_img is None or bgr_img.size == 0:
        return None
    h_img, w_img = bgr_img.shape[:2]
    rx1 = int(box.get("x1", 0))
    ry1 = int(box.get("y1", 0))
    ry2 = int(box.get("y2", 0))
    line_h = max(12, ry2 - ry1)
    pad_y = max(4, int(0.20 * line_h))

    x1 = max(0, rx1 - pad_left)
    x2 = min(w_img, rx1 + max(40, crop_width))
    y1 = max(0, ry1 - pad_y)
    y2 = min(h_img, ry2 + pad_y)
    if (x2 - x1) < 12 or (y2 - y1) < 10:
        return None
    return bgr_img[y1:y2, x1:x2]


def read_left_marker_tesseract(crop_bgr: np.ndarray) -> str:
    """Run Tesseract --psm 7 with clause-marker whitelist '()abcdivx0123456789.' on a cropped marker patch."""
    if crop_bgr is None or crop_bgr.size == 0:
        return ""
    _configure_tesseract()
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()
    ch, cw = gray.shape[:2]
    if ch < 48:
        scale = 48.0 / max(1, ch)
        gray = cv2.resize(gray, (max(1, int(round(cw * scale))), 48), interpolation=cv2.INTER_CUBIC)
    # Add thin white border so Tesseract doesn't clip edge glyphs like '('
    gray = cv2.copyMakeBorder(gray, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)

    cfg = f"--oem 3 --psm 7 -c tessedit_char_whitelist={CLAUSE_WHITELIST}"
    best_dir = _get_tessdata_best_dir()
    if best_dir is not None and (best_dir / "eng.traineddata").exists():
        cfg = f'--tessdata-dir "{best_dir}" {cfg}'
    try:
        raw = pytesseract.image_to_string(Image.fromarray(gray), lang="eng", config=cfg)
        return " ".join((raw or "").split()).strip()
    except Exception as exc:
        logger.debug("Tesseract clause-marker crop read failed: %s", exc)
        return ""


def _parse_marker(text: str, allow_bare: bool = False) -> tuple[str, int, str] | None:
    """Parse canonical clause marker -> (kind, index_or_val, canonical_str)."""
    s = (text or "").strip()
    if not s:
        return None
    m_num = _EXPLICIT_PAREN_NUM_RE.match(s)
    if m_num:
        val = int(m_num.group(1))
        if 1 <= val <= 40:
            return ("number", val, f"({val})")
    m_rom = _EXPLICIT_PAREN_ROMAN_RE.match(s)
    if m_rom:
        tok = m_rom.group(1).lower()
        if tok in _ROMAN_SEQ and tok not in ("i", "v", "x"):
            return ("roman", _ROMAN_SEQ.index(tok) + 1, f"({tok})")
    m_let = _EXPLICIT_PAREN_LETTER_RE.match(s)
    if m_let:
        ch = m_let.group(1).lower()
        if ch in "abcdefghijklmnopqrstuvwxyz":
            return ("letter", ord(ch) - ord("a"), f"({ch})")

    if allow_bare:
        head = s.split()[0] if s.split() else s
        m_un = _UNCLOSED_MARKER_RE.match(head)
        if m_un:
            inner = (m_un.group(1) or m_un.group(2) or "").lower().rstrip(".")
            if inner.isdigit() and 1 <= int(inner) <= 40:
                return ("number", int(inner), f"({int(inner)})")
            if len(inner) == 1 and inner.isalpha():
                return ("letter", ord(inner) - ord("a"), f"({inner})")
            if inner in _ROMAN_SEQ:
                return ("roman", _ROMAN_SEQ.index(inner) + 1, f"({inner})")
    return None


def _next_expected(kind: str, val: int) -> tuple[str, int, str] | None:
    if kind == "letter" and 0 <= val < 25:
        nxt = val + 1
        return ("letter", nxt, f"({chr(ord('a') + nxt)})")
    if kind == "number" and 1 <= val < 40:
        nxt = val + 1
        return ("number", nxt, f"({nxt})")
    if kind == "roman" and 1 <= val < len(_ROMAN_SEQ):
        nxt = val + 1
        return ("roman", nxt, f"({_ROMAN_SEQ[nxt - 1]})")
    return None


def _is_known_misread_token(tok: str) -> bool:
    stem = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok or "").lower()
    return stem in _KNOWN_MISREAD_STEMS


def _line_needs_crop(line_text: str) -> bool:
    """Fast heuristic deciding whether a line could start with a clause marker or misread marker."""
    s = (line_text or "").strip()
    if not s:
        return False
    first = s.split()[0]
    if _parse_marker(s) is not None:
        return False
    if _is_known_misread_token(first):
        return True
    if first.startswith("(") or first.endswith(")") or any(ch.isdigit() for ch in first):
        return True
    if len(re.sub(r"[^A-Za-z0-9]", "", first)) <= 3:
        return True
    return False


def repair_clause_markers(
    line_boxes: list[dict],
    image_path: Path | None = None,
    force_crop_all: bool = False,
) -> dict:
    """Detect left ~90px clause markers with Tesseract psm 7 and repair marker sequences & line-start misreads.

    Returns dict with keys: ``lines`` (list[str]), ``line_boxes`` (updated list[dict]),
    ``corrections`` (list[dict]), ``changed`` (bool).
    """
    if not line_boxes:
        return {"lines": [], "line_boxes": [], "corrections": [], "changed": False}

    bgr = None
    if image_path is not None and Path(image_path).exists():
        bgr = cv2.imread(str(image_path))

    updated_boxes = [dict(b) for b in line_boxes]
    n_lines = len(updated_boxes)
    crop_reads: dict[int, str] = {}

    if bgr is not None:
        for idx, box in enumerate(updated_boxes):
            txt = str(box.get("text", "")).strip()
            if not txt:
                continue
            if box.get("role") == "margin":
                continue
            if force_crop_all or n_lines <= 8 or _line_needs_crop(txt):
                crop_bgr = _crop_left_marker_region(bgr, box, crop_width=90)
                if crop_bgr is not None:
                    tess_marker = read_left_marker_tesseract(crop_bgr)
                    if tess_marker:
                        crop_reads[idx] = tess_marker

    # Pass 1: locate explicit markers from line text and clean parenthesized Tesseract left crops
    parsed_explicit: list[tuple[str, int, str] | None] = []
    for idx, box in enumerate(updated_boxes):
        txt = str(box.get("text", "")).strip()
        if box.get("role") == "margin":
            parsed_explicit.append(None)
            continue
        m = _parse_marker(txt, allow_bare=False)
        if m is None and idx in crop_reads:
            m_tess = _parse_marker(crop_reads[idx], allow_bare=False)
            if m_tess is not None:
                # Trust explicit parenthesized Tesseract crop when line start looks like misread or broken marker
                first_tok = txt.split()[0] if txt.split() else ""
                if _is_known_misread_token(first_tok) or _UNCLOSED_MARKER_RE.match(first_tok):
                    m = m_tess
        parsed_explicit.append(m)

    # Pass 2: walk lines sequentially, tracking expected next marker & repairing ONLY when sequence expects a marker
    active_letter: int | None = None
    active_number: int | None = None
    active_roman: int | None = None
    corrections: list[dict] = []
    changed = False

    def _lookahead_expectation(cur_idx: int) -> tuple[str, int, str] | None:
        """Look ahead up to 6 lines to infer '(a)' before '(b)', or '(1)' before '(2)'."""
        for j in range(cur_idx + 1, min(n_lines, cur_idx + 7)):
            mj = parsed_explicit[j]
            if mj is None:
                continue
            kind, val, _ = mj
            if kind == "letter" and val == 1:
                return ("letter", 0, "(a)")
            if kind == "number" and val == 2:
                return ("number", 1, "(1)")
            if kind == "roman" and val == 2:
                return ("roman", 1, "(i)")
            break
        return None

    for idx, box in enumerate(updated_boxes):
        txt = str(box.get("text", "")).strip()
        if not txt or box.get("role") == "margin":
            continue

        m = parsed_explicit[idx]
        tess_raw = crop_reads.get(idx, "")
        m_tess = _parse_marker(tess_raw, allow_bare=True) if tess_raw else None

        if m is not None:
            kind, val, canon = m
            # Normalize spacing/format e.g. "( a )" -> "(a)"
            m_tok = _FIRST_TOKEN_RE.match(txt)
            orig_head = m_tok.group(1) if m_tok else ""
            if kind == "letter":
                active_letter = val
                if val == 0:
                    active_roman = None
            elif kind == "number":
                active_number = val
                if val == 1:
                    active_letter = None
                    active_roman = None
            elif kind == "roman":
                active_roman = val

            # Replace malformed prefix or misread word if Pass 1 adopted explicit parenthesized m_tess
            if m_tok and _is_known_misread_token(orig_head):
                rest = (m_tok.group(2) or "").strip()
                new_line = f"{canon} {rest}".strip()
                box["text"] = new_line
                corrections.append(
                    {
                        "original": orig_head,
                        "new": canon,
                        "reason": "clause_marker_tesseract_crop",
                        "score": 85.0,
                    }
                )
                changed = True
            continue

        # Determine what markers the active sequence currently expects
        expected_candidates: list[tuple[str, int, str]] = []
        look_exp = _lookahead_expectation(idx)
        if look_exp is not None:
            expected_candidates.append(look_exp)
        if active_roman is not None:
            nxt_r = _next_expected("roman", active_roman)
            if nxt_r is not None and nxt_r not in expected_candidates:
                expected_candidates.append(nxt_r)
        if active_letter is not None:
            nxt_l = _next_expected("letter", active_letter)
            if nxt_l is not None and nxt_l not in expected_candidates:
                expected_candidates.append(nxt_l)
        if active_number is not None:
            nxt_n = _next_expected("number", active_number)
            if nxt_n is not None and nxt_n not in expected_candidates:
                expected_candidates.append(nxt_n)

        if not expected_candidates:
            continue

        m_tok = _FIRST_TOKEN_RE.match(txt)
        if not m_tok:
            continue
        first_tok = m_tok.group(1)
        rest = (m_tok.group(2) or "").strip()

        chosen_marker: tuple[str, int, str] | None = None
        reason = ""

        # Case A: Tesseract psm 7 crop matches an expected marker (including unclosed e.g. 'b)' or '2)')
        if m_tess is not None and m_tess in expected_candidates:
            chosen_marker = m_tess
            reason = "clause_marker_tesseract_sequence"
        # Case B: Unclosed/slightly corrupted paren marker like 'b)' or '(b' or '(6)' matching expected letter/number
        elif _UNCLOSED_MARKER_RE.match(first_tok):
            m_bare = _parse_marker(first_tok, allow_bare=True)
            if m_bare in expected_candidates:
                chosen_marker = m_bare
                reason = "clause_marker_paren_repair"
            elif re.fullmatch(r"\([0689Il|]+\)", first_tok):
                for ek, ev, ecanon in expected_candidates:
                    if ek == "letter" and ev in (1, 8, 11) and any(c in first_tok for c in ("6", "8", "I", "l")):
                        chosen_marker = (ek, ev, ecanon)
                        reason = "clause_marker_glyph_repair"
                        break
                    if ek == "number" and ev in (1, 2, 6, 8) and any(c in first_tok for c in ("1", "I", "l", "6", "8")):
                        chosen_marker = (ek, ev, ecanon)
                        reason = "clause_marker_glyph_repair"
                        break
        # Case C: Line-start word is a known marker misread (was, var, dis, ads, ver, Mr., ii) AND sequence expects a marker
        elif _is_known_misread_token(first_tok):
            # Pick best compatible expected marker:
            # Prefer letter sequence when already inside letter list or misread stem is letter-like ('was','dis','ads','ver','var','ii');
            # prefer number sequence when active_number or lookahead expects (1)/(2) and stem is ('var','mr','ii')
            stem = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", first_tok).lower()
            for ek, ev, ecanon in expected_candidates:
                if ek == "letter" and stem in ("was", "var", "dis", "ads", "ver", "mr", "ii"):
                    chosen_marker = (ek, ev, ecanon)
                    reason = "clause_marker_known_misread_repair"
                    break
            if chosen_marker is None:
                for ek, ev, ecanon in expected_candidates:
                    if ek in ("number", "roman"):
                        chosen_marker = (ek, ev, ecanon)
                        reason = "clause_marker_known_misread_repair"
                        break

        if chosen_marker is not None and rest:
            ek, ev, ecanon = chosen_marker
            box["text"] = f"{ecanon} {rest}".strip()
            corrections.append(
                {
                    "original": first_tok,
                    "new": ecanon,
                    "reason": reason,
                    "score": 82.0,
                }
            )
            changed = True
            if ek == "letter":
                active_letter = ev
            elif ek == "number":
                active_number = ev
            elif ek == "roman":
                active_roman = ev

    lines = [str(b.get("text", "")).strip() for b in updated_boxes if str(b.get("text", "")).strip()]
    return {
        "lines": lines,
        "line_boxes": updated_boxes,
        "corrections": corrections,
        "changed": changed,
    }
