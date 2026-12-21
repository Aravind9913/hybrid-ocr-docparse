"""Task 7: Optional reference alignment against trusted texts under reference_texts/."""

import logging
from pathlib import Path
import re

from rapidfuzz import fuzz, process

from app.config import get_settings

logger = logging.getLogger(__name__)

_TAG_LINE_RE = re.compile(r"^\[(Margin|Stamp/Handwriting|Blank Page|Mark detected)")


def _norm_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_reference_corpus(ref_dir: Path | None = None) -> list[tuple[str, list[str]]]:
    """Load non-empty lines from .txt / .md files inside reference_texts/."""
    target_dir = ref_dir or get_settings().REFERENCE_TEXTS_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return []
    corpus: list[tuple[str, list[str]]] = []
    for path in sorted(target_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".txt", ".md"):
            continue
        try:
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lines:
                corpus.append((path.name, lines))
        except Exception as exc:
            logger.debug("Skipping unreadable reference file %s: %s", path.name, exc)
    return corpus


def align_page_with_references(
    page_text: str,
    *,
    ref_dir: Path | None = None,
    similarity_threshold: float = 0.80,
) -> dict:
    """Fuzzy-match page lines against reference_texts/ and replace lines scoring >= 0.80.

    Returns dict with keys: ``aligned``, ``text``, ``source``, ``reference_file``,
    ``replaced_lines``, ``total_lines``, ``reference_aligned_accuracy_pct``, ``corrections``.
    """
    if not page_text or not page_text.strip():
        return {
            "aligned": False,
            "text": page_text,
            "source": None,
            "reference_file": None,
            "replaced_lines": 0,
            "total_lines": 0,
            "reference_aligned_accuracy_pct": None,
            "corrections": [],
        }

    corpus = load_reference_corpus(ref_dir)
    if not corpus:
        return {
            "aligned": False,
            "text": page_text,
            "source": None,
            "reference_file": None,
            "replaced_lines": 0,
            "total_lines": 0,
            "reference_aligned_accuracy_pct": None,
            "corrections": [],
        }

    raw_lines = page_text.splitlines()
    # Select candidate reference file with highest aggregate similarity over page lines
    best_file: str | None = None
    best_ref_lines: list[str] = []
    best_ref_norms: list[str] = []
    best_page_score = 0.0

    probe_lines = [
        _norm_line(ln)
        for ln in raw_lines
        if len(_norm_line(ln)) >= 8 and not _TAG_LINE_RE.match(ln.strip())
    ]
    if not probe_lines:
        probe_lines = [_norm_line(ln) for ln in raw_lines if len(_norm_line(ln)) >= 4]
    if not probe_lines:
        return {
            "aligned": False,
            "text": page_text,
            "source": None,
            "reference_file": None,
            "replaced_lines": 0,
            "total_lines": len(raw_lines),
            "reference_aligned_accuracy_pct": None,
            "corrections": [],
        }

    for fname, ref_lines in corpus:
        ref_norms = [_norm_line(r) for r in ref_lines]
        hit_sims: list[float] = []
        for p_norm in probe_lines:
            matched = process.extractOne(p_norm, ref_norms, scorer=fuzz.ratio)
            if matched:
                hit_sims.append(float(matched[1]) / 100.0)
        high_hits = sum(1 for s in hit_sims if s >= 0.72)
        mean_sim = (sum(hit_sims) / len(hit_sims)) if hit_sims else 0.0
        # Require at least one high-similarity match (or >= 2 moderate hits) to avoid false alignment
        if (high_hits >= 1 or mean_sim >= 0.65) and mean_sim > best_page_score:
            best_page_score = mean_sim
            best_file = fname
            best_ref_lines = ref_lines
            best_ref_norms = ref_norms

    if not best_file:
        return {
            "aligned": False,
            "text": page_text,
            "source": None,
            "reference_file": None,
            "replaced_lines": 0,
            "total_lines": len(raw_lines),
            "reference_aligned_accuracy_pct": None,
            "corrections": [],
        }

    out_lines: list[str] = []
    corrections: list[dict] = []
    replaced_count = 0
    candidate_line_count = 0
    sim_scores_after: list[float] = []

    for orig_line in raw_lines:
        stripped = orig_line.strip()
        if not stripped:
            continue
        if stripped.startswith("[Stamp/Handwriting]"):
            out_lines.append(orig_line)
            continue

        is_margin = False
        inner = stripped
        if stripped.startswith("[Margin:") and stripped.endswith("]"):
            is_margin = True
            inner = stripped[8:-1].strip()

        norm_in = _norm_line(inner)
        if len(norm_in) < 6:
            out_lines.append(orig_line)
            continue

        candidate_line_count += 1
        match = process.extractOne(norm_in, best_ref_norms, scorer=fuzz.ratio)
        if match:
            _, score_100, ref_idx = match
            sim = float(score_100) / 100.0
            if sim >= similarity_threshold:
                ref_exact = best_ref_lines[ref_idx]
                replaced_line = f"[Margin: {ref_exact}]" if is_margin else ref_exact
                out_lines.append(replaced_line)
                sim_scores_after.append(100.0)
                if ref_exact != inner:
                    replaced_count += 1
                    corrections.append(
                        {
                            "original": inner,
                            "new": ref_exact,
                            "reason": f"reference_aligned:{best_file}",
                            "score": round(sim * 100.0, 2),
                        }
                    )
                continue
            sim_scores_after.append(round(sim * 100.0, 2))
        out_lines.append(orig_line)

    if replaced_count == 0 and not corrections:
        # Check if lines already matched 100% identically against reference
        identical_hits = sum(1 for s in sim_scores_after if s >= similarity_threshold * 100.0)
        if identical_hits == 0:
            return {
                "aligned": False,
                "text": page_text,
                "source": None,
                "reference_file": None,
                "replaced_lines": 0,
                "total_lines": candidate_line_count,
                "reference_aligned_accuracy_pct": None,
                "corrections": [],
            }

    aligned_acc = (
        round(sum(sim_scores_after) / len(sim_scores_after), 2) if sim_scores_after else None
    )
    return {
        "aligned": True,
        "text": "\n".join(out_lines).strip(),
        "source": "reference_aligned",
        "reference_file": best_file,
        "replaced_lines": replaced_count,
        "total_lines": candidate_line_count,
        "reference_aligned_accuracy_pct": aligned_acc,
        "corrections": corrections,
    }
