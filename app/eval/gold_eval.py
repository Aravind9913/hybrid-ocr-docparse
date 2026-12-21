"""30-page gold set workflow: export OCR drafts to gold/page_XXXX.txt, then measure CER/WER after edits.

CLI:
  python -m app.eval.gold_eval export --pdf <file.pdf> --gold-dir gold --count 30
  python -m app.eval.gold_eval score  --pdf <file.pdf> --gold-dir gold
"""

import argparse
import json
from pathlib import Path
import tempfile
import time

import pymupdf

from app.eval.calibration_report import write_eval_report
from app.eval.metrics import compute_cer, compute_wer, cross_engine_agreement
from app.ocr.paddle_ocr import run_paddle_ocr
from app.ocr.pdf_native import best_render_dpi, render_page_to_image
from app.ocr.tesseract_ocr import run_tesseract_ocr
from app.pipeline.processor import process_pdf_waterfall


def export_gold_set(
    pdf_path: Path,
    gold_dir: Path,
    *,
    count: int = 30,
    pages: list[int] | None = None,
) -> Path:
    """Export OCR draft text for up to N pages so human reviewers only need to correct typos."""
    gold_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        total = len(doc)
    if not pages:
        if total <= count:
            pages = list(range(1, total + 1))
        else:
            step = total / count
            pages = sorted({min(total, max(1, int(round(1 + i * step)))) for i in range(count)})[:count]

    res = process_pdf_waterfall(pdf_path, pages=pages, enable_ai_vision=False)
    meta: list[dict] = []
    for p in res.pages:
        draft = p.raw_text or p.text
        out_txt = gold_dir / f"page_{p.page_number:04d}.txt"
        out_txt.write_text(draft, encoding="utf-8")
        page_type = "blank" if p.status == "blank" else ("marks" if p.status == "marks" else "printed_or_scan")
        meta.append(
            {
                "page_number": p.page_number,
                "page_type": page_type,
                "initial_engine": p.engine,
                "initial_status": p.status,
                "initial_quality_score_est": p.accuracy_pct,
                "gold_file": out_txt.name,
            }
        )

    meta_path = gold_dir / "metadata.json"
    meta_path.write_text(json.dumps({"pdf": str(pdf_path), "pages": meta}, indent=2), encoding="utf-8")
    return meta_path


def score_gold_set(
    pdf_path: Path,
    gold_dir: Path,
    *,
    out_dir: Path = Path("storage/eval/gold"),
) -> tuple[list[dict], Path, Path]:
    """Compare current free local OCR waterfall against hand-corrected gold/page_XXXX.txt files."""
    meta_path = gold_dir / "metadata.json"
    meta_map: dict[int, dict] = {}
    if meta_path.exists():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for entry in raw_meta.get("pages", []):
            meta_map[int(entry["page_number"])] = entry

    gold_files = sorted(gold_dir.glob("page_*.txt"))
    target_pages: list[int] = []
    truth_by_page: dict[int, str] = {}
    for gf in gold_files:
        try:
            pno = int(gf.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        target_pages.append(pno)
        truth_by_page[pno] = gf.read_text(encoding="utf-8")

    if not target_pages:
        raise FileNotFoundError(
            f"No gold/page_XXXX.txt transcripts found in {gold_dir}. Run `gold_eval export` or add ground-truth files first."
        )

    res = process_pdf_waterfall(pdf_path, pages=target_pages, enable_ai_vision=False)

    # Compute cross-engine agreement on evaluated pages cleanly
    agree_by_page: dict[int, dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as tmp, pymupdf.open(pdf_path) as doc:
        tmp_dir = Path(tmp)
        for pno in target_pages:
            page = doc[pno - 1]
            img_p = tmp_dir / f"p_{pno}.png"
            render_page_to_image(page, img_p, dpi=best_render_dpi(page))
            t_res = run_tesseract_ocr(img_p, lang_hint="en")
            p_res = run_paddle_ocr(img_p, lang_hint="en")
            agree_by_page[pno] = cross_engine_agreement(
                t_res.raw_text or t_res.text, p_res.raw_text or p_res.text
            )

    records: list[dict] = []
    log_by_page = {l.page_number: l for l in res.audit_logs}
    for p in res.pages:
        truth = truth_by_page.get(p.page_number, "")
        ptype = meta_map.get(p.page_number, {}).get("page_type", p.status)
        log = log_by_page.get(p.page_number)
        escalated = " > ".join(
            k for k in (log.attempts.keys() if log else [])
            if k not in ("raw_text", "status", "blank_check", "marks_check")
        )
        agree = agree_by_page.get(p.page_number, {})
        records.append(
            {
                "sample_id": f"page_{p.page_number:04d}",
                "source": pdf_path.name,
                "page_type": ptype,
                "winner_engine": p.engine,
                "status": p.status,
                "quality_score_est_pct": p.accuracy_pct,
                "measured_cer": compute_cer(truth, p.text),
                "measured_wer": compute_wer(truth, p.text),
                "cross_engine_cer_est": agree.get("cross_engine_cer_est", ""),
                "cross_engine_agreement_est_pct": agree.get("estimated_agreement_pct", ""),
                "escalated_tiers": escalated,
                "ai_used": p.engine == "ai_vision",
                "duration_sec": round((log.duration_ms / 1000.0), 3) if log else 0.0,
            }
        )

    csv_path, md_path = write_eval_report(
        records,
        out_dir,
        title=f"MY_docparse Gold-Set Evaluation ({pdf_path.name})",
        notes=["Gold transcripts loaded from gold/page_XXXX.txt."],
    )
    return records, csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and evaluate a small hand-corrected gold set.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export OCR drafts for up to 30 pages into gold/")
    p_exp.add_argument("--pdf", required=True, type=Path)
    p_exp.add_argument("--gold-dir", type=Path, default=Path("gold"))
    p_exp.add_argument("--count", type=int, default=30)
    p_exp.add_argument("--pages", type=str, default="", help="Optional comma-separated page numbers")

    p_sco = sub.add_parser("score", help="Compute measured CER/WER against corrected gold/ files")
    p_sco.add_argument("--pdf", required=True, type=Path)
    p_sco.add_argument("--gold-dir", type=Path, default=Path("gold"))
    p_sco.add_argument("--out-dir", type=Path, default=Path("storage/eval/gold"))

    args = parser.parse_args()
    if args.cmd == "export":
        pages = [int(x) for x in args.pages.split(",") if x.strip()] if args.pages else None
        meta_path = export_gold_set(args.pdf, args.gold_dir, count=args.count, pages=pages)
        print(f"Exported gold draft pages & metadata to: {meta_path}")
        print("Edit gold/page_XXXX.txt files with ground-truth text, then run `gold_eval score`.")
    elif args.cmd == "score":
        records, csv_path, md_path = score_gold_set(args.pdf, args.gold_dir, out_dir=args.out_dir)
        mean_cer = round(sum(float(r["measured_cer"]) for r in records) / max(1, len(records)), 4)
        mean_wer = round(sum(float(r["measured_wer"]) for r in records) / max(1, len(records)), 4)
        mean_est = round(sum(float(r["quality_score_est_pct"]) for r in records) / max(1, len(records)), 2)
        print(f"Scored {len(records)} gold pages | mean_cer(measured)={mean_cer} | mean_wer(measured)={mean_wer} | mean_quality(estimated)={mean_est}%")
        for r in records:
            print(
                f"  {r['sample_id']}: engine={r['winner_engine']} quality_est={r['quality_score_est_pct']}% | "
                f"CER(measured)={r['measured_cer']} | WER(measured)={r['measured_wer']}"
            )
        print(f"CSV report     : {csv_path}")
        print(f"Markdown report: {md_path}")


if __name__ == "__main__":
    main()
