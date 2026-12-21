"""Exact CER, WER, cross-engine agreement, Spearman rank correlation, and autofill F1 metrics."""

from collections.abc import Sequence
from typing import Any


def normalize_for_eval(text: str) -> str:
    """Collapse arbitrary runs of whitespace so layout spaces/newlines compare fairly."""
    return " ".join(text.split())


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance in O(min(N, M)) space."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for item_a in seq_a:
        curr = [prev[0] + 1]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str, *, normalize_ws: bool = True) -> float:
    """Compute measured Character Error Rate (edit distance / reference characters)."""
    ref_clean = normalize_for_eval(reference) if normalize_ws else reference
    hyp_clean = normalize_for_eval(hypothesis) if normalize_ws else hypothesis
    if not ref_clean and not hyp_clean:
        return 0.0
    if not ref_clean:
        return 1.0
    edits = _levenshtein(ref_clean, hyp_clean)
    return round(edits / len(ref_clean), 4)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute measured Word Error Rate (word edit distance / reference words)."""
    ref_words = normalize_for_eval(reference).split()
    hyp_words = normalize_for_eval(hypothesis).split()
    if not ref_words and not hyp_words:
        return 0.0
    if not ref_words:
        return 1.0
    edits = _levenshtein(ref_words, hyp_words)
    return round(edits / len(ref_words), 4)


def cross_engine_agreement(text_a: str, text_b: str) -> dict[str, float]:
    """Estimate agreement confidence from the symmetric CER between Tesseract and PaddleOCR."""
    a_clean = normalize_for_eval(text_a)
    b_clean = normalize_for_eval(text_b)
    if not a_clean and not b_clean:
        return {"cross_engine_cer_est": 0.0, "estimated_agreement_pct": 100.0}
    if not a_clean or not b_clean:
        return {"cross_engine_cer_est": 1.0, "estimated_agreement_pct": 0.0}

    edits = _levenshtein(a_clean, b_clean)
    denom = max(len(a_clean), len(b_clean), 1)
    pair_cer = round(edits / denom, 4)
    est_conf = round(max(0.0, 1.0 - min(1.0, pair_cer)) * 100.0, 2)
    return {
        "cross_engine_cer_est": pair_cer,
        "estimated_agreement_pct": est_conf,
    }


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute tie-aware Spearman rank correlation coefficient between two equal-length series."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)

    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    den_x = sum((a - mean_x) ** 2 for a in rx) ** 0.5
    den_y = sum((b - mean_y) ** 2 for b in ry) ** 0.5
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def _normalize_field_items(val: Any) -> set[str]:
    if val is None:
        return set()
    if isinstance(val, (list, tuple, set)):
        return {normalize_for_eval(str(x)).lower() for x in val if str(x).strip()}
    s = normalize_for_eval(str(val)).lower()
    return {s} if s else set()


def autofill_prf1(
    predicted: dict[str, Any],
    truth: dict[str, Any],
    fields: Sequence[str] = (
        "case_number",
        "court_name",
        "judge_names",
        "petitioner",
        "respondent",
        "order_date",
        "acts_and_sections",
    ),
) -> dict[str, float]:
    """Compute measured precision, recall, and F1 on structured court autofill predictions."""
    tp = 0
    fp = 0
    fn = 0
    for field in fields:
        pred_items = _normalize_field_items(predicted.get(field))
        true_items = _normalize_field_items(truth.get(field))
        tp += len(pred_items & true_items)
        fp += len(pred_items - true_items)
        fn += len(true_items - pred_items)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }
