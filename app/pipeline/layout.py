"""Task 4: Layout-aware page structuring (headings, body, y-attached margin notes, tables, stamps, marks_meta)."""

from pathlib import Path
import re

from app.ocr.clause_markers import repair_clause_markers
from app.ocr.quality_check import OCRResult, is_known_word

_HEADING_RE = re.compile(
    r"^(?:"
    r"PART\s+[IVXLC0-9]+|"
    r"CHAPTER\s+[IVXLC0-9]+|"
    r"SCHEDULE\s+[IVXLC0-9]+|"
    r"PREAMBLE|"
    r"(?:THE\s+)?CONSTITUTION\s+OF\s+INDIA|"
    r"FUNDAMENTAL\s+RIGHTS|"
    r"DIRECTIVE\s+PRINCIPLES.*|"
    r"GENERAL"
    r")\.?$",
    re.IGNORECASE,
)
_CLAUSE_START_RE = re.compile(r"^(?:\(\s*[a-z0-9ivx]{1,4}\s*\)|\d{1,3}\.)\s+", re.IGNORECASE)
_MARGIN_PREFIX_RE = re.compile(r"^\[Margin:\s*(.+?)\]$")
_STAMP_PREFIX_RE = re.compile(r"^\[Stamp/Handwriting\]\s*(.+)$")


def _is_ghost_fragment(box: dict, page_w: int, page_h: int) -> bool:
    """Detect stray border/signature single-char noise so it lands in marks_meta rather than body text."""
    txt = str(box.get("text", "")).strip()
    if not txt:
        return True
    conf = float(box.get("conf", 85.0))
    alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
    if not alnum:
        return True
    # Filter decorative border-art hallucination strings (e.g. 'RORERORORC', '6RSR5R3RS')
    if (
        len(alnum) >= 6
        and alnum.isupper()
        and not is_known_word(alnum)
        and (
            len(set(alnum)) <= max(3, len(alnum) // 3)
            or (sum(1 for c in alnum if c.isdigit()) >= 2 and any(c.isalpha() for c in alnum))
        )
    ):
        return True
    if len(txt) == 1 and not txt.isdigit() and txt not in ("I", "a", "A") and conf < 82.0:
        return True
    if page_h > 0 and page_w > 0:
        x1 = int(box.get("x1", 0))
        y1 = int(box.get("y1", 0))
        x2 = int(box.get("x2", 0))
        bh = int(box.get("y2", 0)) - y1
        in_bottom_edge = y1 >= int(page_h * 0.88)
        at_side_edge = x1 <= int(page_w * 0.06) or x2 >= int(page_w * 0.94)
        if in_bottom_edge and len(alnum) <= 3 and conf < 76.0 and not alnum.isdigit():
            return True
        if (in_bottom_edge or at_side_edge) and len(alnum) == 1 and not alnum.isdigit():
            return True
        if bh < 10 and conf < 65.0 and not is_known_word(alnum):
            return True
    return False


def _is_heading_box(box: dict, median_body_h: float, page_w: int) -> bool:
    txt = str(box.get("text", "")).strip()
    if not txt or box.get("role") in ("margin", "table"):
        return False
    if _MARGIN_PREFIX_RE.match(txt) or _STAMP_PREFIX_RE.match(txt):
        return False
    if _CLAUSE_START_RE.match(txt):
        return False
    if _HEADING_RE.match(txt):
        return True
    words = txt.split()
    bh = max(1, int(box.get("y2", 0)) - int(box.get("y1", 0)))
    if len(words) <= 6 and not txt.endswith((",", ";")):
        if median_body_h > 0 and bh >= 1.25 * median_body_h and not txt.endswith("."):
            return True
        if len(txt) >= 4 and sum(1 for c in txt if c.isalpha()) >= 4 and txt.isupper() and not txt.endswith("."):
            return True
        if page_w > 0:
            x1 = int(box.get("x1", 0))
            x2 = int(box.get("x2", 0))
            cx = (x1 + x2) / 2.0
            bw = x2 - x1
            is_centered = abs(cx - page_w * 0.5) <= page_w * 0.12 and bw <= page_w * 0.55
            if is_centered and len(words) <= 5 and not txt.endswith(".") and all(w[:1].isupper() or len(w) <= 3 for w in words):
                return True
    return False


def _cluster_margin_notes(margin_boxes: list[dict], median_h: float) -> list[dict]:
    """Group multi-line marginalia blocks vertically so wrapped margin notes stay whole."""
    if not margin_boxes:
        return []
    ordered = sorted(margin_boxes, key=lambda b: (int(b.get("y1", 0)), int(b.get("x1", 0))))
    clusters: list[list[dict]] = [[ordered[0]]]
    gap_thresh = max(36.0, median_h * 1.6)
    for box in ordered[1:]:
        prev = clusters[-1][-1]
        v_gap = int(box.get("y1", 0)) - int(prev.get("y2", prev.get("y1", 0)))
        if v_gap <= gap_thresh:
            clusters[-1].append(box)
        else:
            clusters.append([box])

    notes: list[dict] = []
    for grp in clusters:
        txt = " ".join(str(b.get("text", "")).strip() for b in grp if str(b.get("text", "")).strip()).strip()
        if not txt:
            continue
        y1 = min(int(b.get("y1", 0)) for b in grp)
        y2 = max(int(b.get("y2", 0)) for b in grp)
        x1 = min(int(b.get("x1", 0)) for b in grp)
        x2 = max(int(b.get("x2", 0)) for b in grp)
        notes.append(
            {
                "text": txt,
                "y": int((y1 + y2) // 2),
                "y1": y1,
                "y2": y2,
                "box": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
            }
        )
    return notes


def _group_body_paragraphs(body_boxes: list[dict], median_h: float) -> list[dict]:
    """Group body boxes vertically into paragraphs so margin notes attach by nearest y."""
    if not body_boxes:
        return []
    ordered = sorted(body_boxes, key=lambda b: (int(b.get("y1", 0)), int(b.get("x1", 0))))
    paragraphs: list[dict] = []
    cur_boxes: list[dict] = []
    gap_thresh = max(24.0, median_h * 0.95)

    for box in ordered:
        txt = str(box.get("text", "")).strip()
        if not txt:
            continue
        start_new = False
        if cur_boxes:
            prev = cur_boxes[-1]
            v_gap = int(box.get("y1", 0)) - int(prev.get("y2", prev.get("y1", 0)))
            if v_gap > gap_thresh or _CLAUSE_START_RE.match(txt) or re.match(r"^\d{1,3}\.\s", txt):
                start_new = True
        if start_new and cur_boxes:
            paragraphs.append(
                {
                    "boxes": cur_boxes,
                    "lines": [str(b.get("text", "")).strip() for b in cur_boxes],
                    "y1": min(int(b.get("y1", 0)) for b in cur_boxes),
                    "y2": max(int(b.get("y2", 0)) for b in cur_boxes),
                }
            )
            cur_boxes = []
        cur_boxes.append(box)

    if cur_boxes:
        paragraphs.append(
            {
                "boxes": cur_boxes,
                "lines": [str(b.get("text", "")).strip() for b in cur_boxes],
                "y1": min(int(b.get("y1", 0)) for b in cur_boxes),
                "y2": max(int(b.get("y2", 0)) for b in cur_boxes),
            }
        )
    return paragraphs


def _cluster_table_rows(table_boxes: list[dict], median_h: float) -> list[list[str]]:
    if not table_boxes:
        return []
    ordered = sorted(table_boxes, key=lambda b: (int(b.get("y1", 0)), int(b.get("x1", 0))))
    rows: list[list[dict]] = [[ordered[0]]]
    tol = max(14.0, median_h * 0.6)
    for box in ordered[1:]:
        yc_prev = (int(rows[-1][0].get("y1", 0)) + int(rows[-1][0].get("y2", 0))) / 2.0
        yc_cur = (int(box.get("y1", 0)) + int(box.get("y2", 0))) / 2.0
        if abs(yc_cur - yc_prev) <= tol:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [
        [str(c.get("text", "")).strip() for c in sorted(r, key=lambda b: int(b.get("x1", 0))) if str(c.get("text", "")).strip()]
        for r in rows
    ]


def build_structured_page_layout(
    ocr_res: OCRResult,
    *,
    image_path: Path | None = None,
    page_w: int = 0,
    page_h: int = 0,
    apply_clause_markers: bool = True,
) -> dict:
    """Structure an OCRResult into headings, body_lines, y-attached margin_notes, stamps, tables, and marks_meta."""
    raw_boxes = [dict(b) for b in (ocr_res.line_boxes or [])]
    extra_corrections: list[dict] = list(ocr_res.corrections or [])
    marks_meta: list[dict] = list((ocr_res.layout_meta or {}).get("marks_meta", []) or [])
    stamps: list[str] = []

    if not raw_boxes:
        lines = [ln.strip() for ln in (ocr_res.text or "").splitlines() if ln.strip()]
        headings: list[str] = []
        body_lines: list[str] = []
        margin_notes: list[dict] = []
        for idx, ln in enumerate(lines):
            m_stamp = _STAMP_PREFIX_RE.match(ln)
            m_marg = _MARGIN_PREFIX_RE.match(ln)
            if m_stamp:
                stamps.append(m_stamp.group(1).strip())
            elif m_marg:
                margin_notes.append(
                    {"text": m_marg.group(1).strip(), "y": idx * 40, "paragraph_index": max(0, len(body_lines) - 1), "attached_to": body_lines[-1][:60] if body_lines else ""}
                )
            elif "[Mark detected" in ln and "unreadable" in ln:
                marks_meta.append({"box": [0, 0, 0, 0], "status": "unreadable", "label": ln})
            elif idx <= 2 and (_HEADING_RE.match(ln) or (len(ln.split()) <= 5 and ln.isupper())):
                headings.append(ln)
            else:
                body_lines.append(ln)
        searchable_parts = list(headings) + list(body_lines)
        for m in margin_notes:
            searchable_parts.append(f"[Margin: {m['text']}]")
        for s in stamps:
            searchable_parts.append(f"[Stamp/Handwriting] {s}")
        return {
            "text": "\n".join(searchable_parts).strip(),
            "headings": headings,
            "body_lines": body_lines,
            "margin_notes": margin_notes,
            "stamps": stamps,
            "tables": [],
            "marks_meta": marks_meta,
            "corrections": extra_corrections,
            "line_boxes": [],
        }

    # Filter stray border/ghost single-char fragments into marks_meta
    kept_boxes: list[dict] = []
    for box in raw_boxes:
        txt = str(box.get("text", "")).strip()
        if _is_ghost_fragment(box, page_w, page_h):
            marks_meta.append(
                {
                    "box": [
                        int(box.get("x1", 0)),
                        int(box.get("y1", 0)),
                        max(1, int(box.get("x2", 0)) - int(box.get("x1", 0))),
                        max(1, int(box.get("y2", 0)) - int(box.get("y1", 0))),
                    ],
                    "status": "unreadable",
                    "label": f"ghost_fragment:{txt}",
                }
            )
            continue
        kept_boxes.append(box)

    if apply_clause_markers and kept_boxes and ocr_res.engine not in ("native", "blank", "no_text", "marks"):
        cm_res = repair_clause_markers(kept_boxes, image_path=image_path)
        kept_boxes = cm_res["line_boxes"]
        if cm_res["corrections"]:
            extra_corrections.extend(cm_res["corrections"])

    heights = [max(10, int(b.get("y2", 0)) - int(b.get("y1", 0))) for b in kept_boxes]
    median_h = sorted(heights)[len(heights) // 2] if heights else 28.0

    margin_boxes = [b for b in kept_boxes if b.get("role") == "margin"]
    table_boxes = [b for b in kept_boxes if b.get("role") == "table"]
    non_margin_boxes = [b for b in kept_boxes if b.get("role") not in ("margin", "table")]

    headings: list[str] = []
    body_boxes: list[dict] = []
    inline_headings: list[tuple[int, str]] = []
    for box in non_margin_boxes:
        txt = str(box.get("text", "")).strip()
        if not txt:
            continue
        m_stamp = _STAMP_PREFIX_RE.match(txt)
        if m_stamp:
            stamps.append(m_stamp.group(1).strip())
            continue
        if _is_heading_box(box, median_h, page_w):
            headings.append(txt)
            inline_headings.append((int(box.get("y1", 0)), txt))
        else:
            body_boxes.append(box)

    paragraphs = _group_body_paragraphs(body_boxes, median_h)
    body_lines = [ln for p in paragraphs for ln in p["lines"]]
    grouped_margins = _cluster_margin_notes(margin_boxes, median_h)

    margin_notes: list[dict] = []
    para_to_margins: dict[int, list[str]] = {}
    for mn in grouped_margins:
        my = mn["y"]
        if paragraphs:
            best_p_idx = min(
                range(len(paragraphs)),
                key=lambda i: 0
                if paragraphs[i]["y1"] <= my <= paragraphs[i]["y2"]
                else min(abs(my - paragraphs[i]["y1"]), abs(my - paragraphs[i]["y2"])),
            )
            attached_preview = paragraphs[best_p_idx]["lines"][0][:70]
        else:
            best_p_idx = -1
            attached_preview = ""
        para_to_margins.setdefault(best_p_idx, []).append(mn["text"])
        margin_notes.append(
            {
                "text": mn["text"],
                "y": int(my),
                "paragraph_index": best_p_idx,
                "attached_to": attached_preview,
                "box": mn["box"],
            }
        )

    tables = _cluster_table_rows(table_boxes, median_h)

    # Assemble searchable text: headings + body with attached "[Margin: ...]" notes + tables/stamps
    out_parts: list[str] = []
    # Top headings preceding the first body paragraph come first
    first_para_y = paragraphs[0]["y1"] if paragraphs else 10**9
    used_headings: set[int] = set()
    for h_idx, (hy, htxt) in enumerate(inline_headings):
        if hy <= first_para_y:
            out_parts.append(htxt)
            used_headings.add(h_idx)

    for p_idx, para in enumerate(paragraphs):
        # Insert any mid-page section headings that sit right above this paragraph
        for h_idx, (hy, htxt) in enumerate(inline_headings):
            if h_idx not in used_headings and hy <= para["y1"]:
                out_parts.append(htxt)
                used_headings.add(h_idx)
        out_parts.extend(para["lines"])
        for mtxt in para_to_margins.get(p_idx, []):
            out_parts.append(f"[Margin: {mtxt}]")

    for h_idx, (_, htxt) in enumerate(inline_headings):
        if h_idx not in used_headings:
            out_parts.append(htxt)

    for mtxt in para_to_margins.get(-1, []):
        out_parts.append(f"[Margin: {mtxt}]")

    for row in tables:
        out_parts.append(" | ".join(row))
    for stxt in stamps:
        out_parts.append(f"[Stamp/Handwriting] {stxt}")

    return {
        "text": "\n".join(out_parts).strip(),
        "headings": headings,
        "body_lines": body_lines,
        "margin_notes": margin_notes,
        "stamps": stamps,
        "tables": tables,
        "marks_meta": marks_meta,
        "corrections": extra_corrections,
        "line_boxes": kept_boxes,
    }
