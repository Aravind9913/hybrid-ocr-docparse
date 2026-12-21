"""Digital PDF benchmark: compares OCR on rendered (optionally degraded) pages vs native PDF text.

CLI: python -m app.eval.digital_benchmark --pdf-dir <folder>
"""

import argparse
from pathlib import Path
import random
import tempfile
import time

import cv2
import numpy as np
import pymupdf

from app.eval.calibration_report import write_eval_report
from app.eval.metrics import compute_cer, compute_wer, cross_engine_agreement
from app.ocr.paddle_ocr import run_paddle_ocr
from app.ocr.pdf_native import render_page_to_image
from app.ocr.quality_check import repair_text, score_repaired_quality, score_text_quality
from app.ocr.tesseract_ocr import run_tesseract_ocr


def _degrade_image(image_path: Path, seed: int = 42) -> None:
    """Apply realistic scan degradation (low-DPI resample, slight tilt, blur, Gaussian noise)."""
    rng = np.random.default_rng(seed)
    img = cv2.imread(str(image_path))
    if img is None:
        return
    h, w = img.shape[:2]
    # Simulate 135 DPI scan upscale blur
    small = cv2.resize(img, (max(1, int(w * 0.6)), max(1, int(h * 0.6))), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(up, (3, 3), 0.7)
    angle = float(rng.uniform(-1.2, 1.2))
    mat = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(blurred, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    noise = rng.normal(0, 8.0, rotated.shape).astype(np.float32)
    noisy = np.clip(rotated.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(image_path), noisy)


def run_digital_benchmark(
    pdf_dir: Path,
    *,
    out_dir: Path = Path("storage/eval/digital"),
    degrade: bool = False,
    max_pdfs: int = 10,
    max_pages_per_pdf: int = 5,
    dpi: int = 250,
) -> tuple[list[dict], Path, Path]:
    """Benchmark Tesseract and PaddleOCR on digital PDFs using native text as exact ground truth."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))[:max_pdfs]
    records: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for pdf_path in pdfs:
            with pymupdf.open(pdf_path) as doc:
                checked = 0
                for page_idx in range(len(doc)):
                    if checked >= max_pages_per_pdf:
                        break
                    page = doc[page_idx]
                    native_text = (page.get_text("text") or "").strip()
                    if len(native_text) < 100 or score_text_quality(native_text, 99.0) < 75.0:
                        continue
                    checked += 1

                    img_path = tmp_dir / f"{pdf_path.stem}_p{page_idx + 1}.png"
                    render_page_to_image(page, img_path, dpi=dpi)
                    if degrade:
                        _degrade_image(img_path, seed=100 + page_idx)

                    t0 = time.perf_counter()
                    t_res = run_tesseract_ocr(img_path, lang_hint="en")
                    p_res = run_paddle_ocr(img_path, lang_hint="en")
                    dur = round(time.perf_counter() - t0, 3)

                    agree = cross_engine_agreement(t_res.raw_text or t_res.text, p_res.raw_text or p_res.text)
                    winner = p_res if p_res.accuracy_pct >= t_res.accuracy_pct else t_res
                    repaired = repair_text(winner.raw_text or winner.text)
                    q_est = score_repaired_quality(
                        winner.raw_text or winner.text,
                        repaired,
                        winner.engine_confidence_pct or winner.accuracy_pct,
                    )
                    cer = compute_cer(native_text, repaired)
                    wer = compute_wer(native_text, repaired)
                    records.append(
                        {
                            "sample_id": f"{pdf_path.name}#p{page_idx + 1}",
                            "source": pdf_path.name,
                            "page_type": "digital_degraded" if degrade else "digital_clean",
                            "winner_engine": winner.engine,
                            "status": "needs_review" if q_est < 50.0 else "ok",
                            "quality_score_est_pct": q_est,
                            "measured_cer": cer,
                            "measured_wer": wer,
                            "cross_engine_cer_est": agree["cross_engine_cer_est"],
                            "cross_engine_agreement_est_pct": agree["estimated_agreement_pct"],
                            "escalated_tiers": "tesseract > paddleocr",
                            "ai_used": False,
                            "duration_sec": dur,
                        }
                    )

    csv_path, md_path = write_eval_report(
        records,
        out_dir,
        title="MY_docparse Digital Ground-Truth OCR Benchmark",
        notes=[f"Degradation enabled: {degrade}; DPI={dpi}; AI calls=0."],
    )
    return records, csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OCR against native digital PDF text.")
    parser.add_argument("--pdf-dir", required=True, type=Path, help="Folder of native digital PDFs")
    parser.add_argument("--out-dir", type=Path, default=Path("storage/eval/digital"))
    parser.add_argument("--degrade", action="store_true", help="Add blur/noise/rotation degradation")
    parser.add_argument("--max-pdfs", type=int, default=10)
    parser.add_argument("--max-pages-per-pdf", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args()

    records, csv_path, md_path = run_digital_benchmark(
        args.pdf_dir,
        out_dir=args.out_dir,
        degrade=args.degrade,
        max_pdfs=args.max_pdfs,
        max_pages_per_pdf=args.max_pages_per_pdf,
        dpi=args.dpi,
    )
    print(f"Evaluated {len(records)} native-truth page(s).")
    print(f"CSV report     : {csv_path}")
    print(f"Markdown report: {md_path}")
    if records:
        mean_cer = round(sum(r["measured_cer"] for r in records) / len(records), 4)
        mean_wer = round(sum(r["measured_wer"] for r in records) / len(records), 4)
        print(f"[MEASURED] Mean CER={mean_cer} | Mean WER={mean_wer}")


if __name__ == "__main__":
    main()
