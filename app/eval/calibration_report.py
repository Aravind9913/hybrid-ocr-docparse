"""Threshold calibration (Spearman correlation) and CSV/Markdown evaluation reporting."""

from collections import defaultdict
import csv
from pathlib import Path
from typing import Any

from app.eval.metrics import spearman_correlation


def _f1_for_threshold(
    pairs: list[tuple[float, float]], score_thresh: float, max_good_cer: float
) -> float:
    tp = sum(1 for q, c in pairs if q >= score_thresh and c <= max_good_cer)
    fp = sum(1 for q, c in pairs if q >= score_thresh and c > max_good_cer)
    fn = sum(1 for q, c in pairs if q < score_thresh and c <= max_good_cer)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def calibrate_thresholds(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Spearman correlation (quality_score_est vs measured CER) & choose thresholds from data."""
    pairs: list[tuple[float, float]] = []
    for r in records:
        q_val = r.get("quality_score_est_pct")
        if q_val is None:
            q_val = r.get("quality_score_est")
        cer_val = r.get("measured_cer")
        if q_val not in (None, "") and cer_val not in (None, ""):
            pairs.append((float(q_val), float(cer_val)))
    if len(pairs) < 4:
        return {
            "sample_count": len(pairs),
            "spearman_quality_vs_cer": None,
            "recommended_min_accept_quality": 50.0,
            "recommended_accuracy_threshold": 70.0,
            "note": "Need >= 4 samples with ground truth CER for Spearman calibration",
        }

    qs = [p[0] for p in pairs]
    cers = [p[1] for p in pairs]
    rho = spearman_correlation(qs, cers)

    min_candidates = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0]
    best_min = max(
        min_candidates,
        key=lambda t: (_f1_for_threshold(pairs, t, max_good_cer=0.35), -abs(t - 50.0)),
    )

    acc_candidates = [60.0, 65.0, 70.0, 75.0, 80.0]
    best_acc = max(
        acc_candidates,
        key=lambda t: (_f1_for_threshold(pairs, t, max_good_cer=0.15), -abs(t - 70.0)),
    )

    return {
        "sample_count": len(pairs),
        "spearman_quality_vs_cer": rho,
        "recommended_min_accept_quality": best_min,
        "recommended_accuracy_threshold": best_acc,
        "note": "Negative Spearman confirms higher quality_score tracks lower measured CER.",
    }


def _avg(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def write_eval_report(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    title: str = "MY_docparse Honest Accuracy & Waterfall Evaluation Report",
    autofill_scores: dict[str, float] | None = None,
    notes: list[str] | None = None,
) -> tuple[Path, Path]:
    """Write eval_report.csv and eval_report.md with explicit MEASURED vs ESTIMATED labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval_report.csv"
    md_path = out_dir / "eval_report.md"

    fieldnames = [
        "sample_id",
        "source",
        "page_type",
        "winner_engine",
        "status",
        "quality_score_est_pct",
        "measured_cer",
        "measured_wer",
        "cross_engine_cer_est",
        "cross_engine_agreement_est_pct",
        "escalated_tiers",
        "ai_used",
        "duration_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    total = len(records)
    by_engine: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tier_hits: dict[str, int] = defaultdict(int)
    for r in records:
        by_engine[str(r.get("winner_engine", "unknown"))].append(r)
        by_type[str(r.get("page_type", "unknown"))].append(r)
        for t in str(r.get("escalated_tiers", "")).split(">"):
            t_clean = t.strip()
            if t_clean:
                tier_hits[t_clean] += 1

    ai_count = sum(1 for r in records if r.get("ai_used"))
    needs_rev_count = sum(1 for r in records if r.get("status") == "needs_review")
    durs = [float(r["duration_sec"]) for r in records if r.get("duration_sec") is not None]
    agree_vals = [
        float(r["cross_engine_agreement_est_pct"])
        for r in records
        if r.get("cross_engine_agreement_est_pct") is not None and r.get("cross_engine_agreement_est_pct") != ""
    ]

    calib = calibrate_thresholds(records)

    lines = [
        f"# {title}",
        "",
        "> Every metric below is explicitly labeled **[MEASURED]** (against ground-truth reference text) or **[ESTIMATED]** (reference-free proxy/cross-engine signal).",
        "",
        "## Overall Summary",
        f"- **Samples evaluated**: {total}",
        f"- **[MEASURED] Average Seconds / Page**: {(_avg(durs) if durs else 'N/A')}s",
        f"- **[MEASURED] % Needs Review**: {(round(needs_rev_count / total * 100, 2) if total else 0.0)}%",
        f"- **[MEASURED] AI Usage %**: {(round(ai_count / total * 100, 2) if total else 0.0)}% ({ai_count}/{total})",
        f"- **[ESTIMATED] Mean Cross-Engine Agreement (Tesseract vs PaddleOCR)**: {(_avg(agree_vals) if agree_vals else 'N/A')}%",
        "",
        "## Calibration (Spearman & Threshold Selection)",
        f"- **[MEASURED] Spearman correlation (`quality_score_est` vs `measured_cer`)**: `{calib['spearman_quality_vs_cer']}` (n={calib['sample_count']})",
        f"- **Data-recommended `MIN_ACCEPT_QUALITY`**: `{calib['recommended_min_accept_quality']}`",
        f"- **Data-recommended `ACCURACY_THRESHOLD`**: `{calib['recommended_accuracy_threshold']}`",
        "",
        "## Breakdown Per Engine",
        "| Engine | Count | [MEASURED] Mean CER | [MEASURED] Mean WER | [ESTIMATED] Mean Quality Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for eng, group in sorted(by_engine.items()):
        cers = [float(x["measured_cer"]) for x in group if x.get("measured_cer") not in (None, "")]
        wers = [float(x["measured_wer"]) for x in group if x.get("measured_wer") not in (None, "")]
        qs = [float(x["quality_score_est_pct"]) for x in group if x.get("quality_score_est_pct") not in (None, "")]
        lines.append(
            f"| `{eng}` | {len(group)} | {_avg(cers) if cers else 'N/A'} | {_avg(wers) if wers else 'N/A'} | {_avg(qs) if qs else 'N/A'}% |"
        )

    lines.extend(
        [
            "",
            "## Breakdown Per Page Type",
            "| Page Type | Count | [MEASURED] Mean CER | [MEASURED] Mean WER | [ESTIMATED] Mean Quality Score |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pt, group in sorted(by_type.items()):
        cers = [float(x["measured_cer"]) for x in group if x.get("measured_cer") not in (None, "")]
        wers = [float(x["measured_wer"]) for x in group if x.get("measured_wer") not in (None, "")]
        qs = [float(x["quality_score_est_pct"]) for x in group if x.get("quality_score_est_pct") not in (None, "")]
        lines.append(
            f"| `{pt}` | {len(group)} | {_avg(cers) if cers else 'N/A'} | {_avg(wers) if wers else 'N/A'} | {_avg(qs) if qs else 'N/A'}% |"
        )

    lines.extend(
        [
            "",
            "## Tier Escalation Rate",
            "| Tier | Pages Reached | Escalation % |",
            "|---|---:|---:|",
        ]
    )
    for tier_name, cnt in sorted(tier_hits.items()):
        pct = round((cnt / total) * 100.0, 2) if total else 0.0
        lines.append(f"| `{tier_name}` | {cnt} | {pct}% |")

    lines.append("")
    lines.append("## Autofill Precision / Recall / F1")
    if autofill_scores:
        lines.append(
            f"- **[MEASURED] Autofill Precision / Recall / F1**: "
            f"P=`{autofill_scores['precision']}`, R=`{autofill_scores['recall']}`, F1=`{autofill_scores['f1']}`"
        )
    else:
        lines.append("- Not measured on this run (no autofill ground-truth JSON supplied).")

    if notes:
        lines.append("")
        lines.append("## Notes")
        for n in notes:
            lines.append(f"- {n}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
