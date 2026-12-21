"""Synthetic cursive handwriting benchmark using cursive TTFs on textured aged paper.

To use Caveat, Dancing Script, or Homemade Apple, drop their .ttf files into `app/eval/fonts/`.
Falls back cleanly to installed Windows cursive fonts (Segoe Script, Bradley Hand, Lucida Handwriting).

CLI: python -m app.eval.synthetic_handwriting
"""

import argparse
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.eval.calibration_report import write_eval_report
from app.eval.metrics import compute_cer, compute_wer, cross_engine_agreement
from app.ocr.got_ocr import run_got_ocr
from app.ocr.paddle_ocr import run_paddle_ocr
from app.ocr.quality_check import repair_text, score_repaired_quality
from app.ocr.tesseract_ocr import run_tesseract_ocr

CURSIVE_SENTENCES = [
    "Notwithstanding anything in articles 5 and 6, a person shall be a citizen of India.",
    "Provided that nothing in this article shall apply to a person who migrated.",
    "The State shall not make any law which takes away or abridges fundamental rights.",
    "Application filed under Order IX Rule 13 of Code of Civil Procedure for condonation.",
    "Heard learned counsel appearing for the petitioner and perused the affidavit filed.",
    "This Civil Revision Petition is dismissed without any order as to costs.",
    "Rights of citizenship of certain persons of Indian origin residing outside India.",
    "All laws in force immediately before the commencement shall be void to that extent.",
]

_FONT_CANDIDATES = [
    "Caveat-Regular.ttf",
    "Caveat.ttf",
    "DancingScript-Regular.ttf",
    "DancingScript.ttf",
    "HomemadeApple-Regular.ttf",
    "HomemadeApple.ttf",
    "segoesc.ttf",
    "segoescb.ttf",
    "bradhitc.ttf",
    "lhandw.ttf",
    "FREESCPT.TTF",
    "MISTRAL.TTF",
]


def _find_cursive_font(font_dir: Path | None = None) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    search_dirs = [
        font_dir or Path(__file__).resolve().with_name("fonts"),
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts"),
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for fname in _FONT_CANDIDATES:
            cand = d / fname
            if cand.exists():
                return ImageFont.truetype(str(cand), size=36), fname
    return ImageFont.load_default(size=30), "PIL_default_fallback"


def render_cursive_sample(text: str, out_path: Path, seed: int = 7, font_dir: Path | None = None) -> str:
    """Render cursive sentence onto aged parchment paper with Gaussian grain & tilt."""
    rng = np.random.default_rng(seed)
    w, h = 1400, 180
    # Warm textured parchment background
    bg = np.full((h, w, 3), (242, 236, 218), dtype=np.float32)
    grain = rng.normal(0.0, 6.0, (h, w, 1)).astype(np.float32)
    parchment = np.clip(bg + grain, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(parchment)
    draw = ImageDraw.Draw(pil_img)
    font, font_name = _find_cursive_font(font_dir)
    ink = (38, 35, 34) if seed % 2 == 0 else (75, 72, 70)
    draw.text((40, 55), text, fill=ink, font=font)

    arr = np.array(pil_img)
    angle = float(rng.uniform(-1.0, 1.0))
    mat = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    warped = cv2.warpAffine(arr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    softened = cv2.GaussianBlur(warped, (3, 3), 0.5)
    cv2.imwrite(str(out_path), cv2.cvtColor(softened, cv2.COLOR_RGB2BGR))
    return font_name


def run_synthetic_handwriting_benchmark(
    *,
    count: int = 8,
    use_got: bool = False,
    out_dir: Path = Path("storage/eval/handwriting"),
    font_dir: Path | None = None,
) -> tuple[list[dict], Path, Path]:
    """Evaluate handwriting/cursive OCR tier on synthetic cursive samples."""
    records: list[dict] = []
    used_font = "unknown"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx in range(count):
            sentence = CURSIVE_SENTENCES[idx % len(CURSIVE_SENTENCES)]
            img_path = tmp_dir / f"cursive_{idx + 1:02d}.png"
            used_font = render_cursive_sample(sentence, img_path, seed=idx + 1, font_dir=font_dir)

            t0 = time.perf_counter()
            t_res = run_tesseract_ocr(img_path, lang_hint="en")
            p_res = run_paddle_ocr(img_path, lang_hint="en")
            best = p_res if p_res.accuracy_pct >= t_res.accuracy_pct else t_res
            tiers = ["tesseract", "paddleocr"]

            if use_got:
                g_res = run_got_ocr(img_path, use_patches=False, use_soft_enhance=True)
                tiers.append("got_ocr")
                if g_res is not None and g_res.accuracy_pct > best.accuracy_pct:
                    best = g_res
            dur = round(time.perf_counter() - t0, 3)

            agree = cross_engine_agreement(t_res.raw_text or t_res.text, p_res.raw_text or p_res.text)
            repaired = repair_text(best.raw_text or best.text)
            q_est = score_repaired_quality(
                best.raw_text or best.text,
                repaired,
                best.engine_confidence_pct or best.accuracy_pct,
            )
            records.append(
                {
                    "sample_id": f"cursive_{idx + 1:02d}",
                    "source": used_font,
                    "page_type": "synthetic_cursive",
                    "winner_engine": best.engine,
                    "status": "needs_review" if q_est < 50.0 else "ok",
                    "quality_score_est_pct": q_est,
                    "measured_cer": compute_cer(sentence, repaired),
                    "measured_wer": compute_wer(sentence, repaired),
                    "cross_engine_cer_est": agree["cross_engine_cer_est"],
                    "cross_engine_agreement_est_pct": agree["estimated_agreement_pct"],
                    "escalated_tiers": " > ".join(tiers),
                    "ai_used": False,
                    "duration_sec": dur,
                }
            )

    csv_path, md_path = write_eval_report(
        records,
        out_dir,
        title="MY_docparse Synthetic Cursive Handwriting Benchmark",
        notes=[f"Font used: {used_font}. Put Caveat/DancingScript/HomemadeApple .ttf files in app/eval/fonts/ for extra styles."],
    )
    return records, csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark handwriting OCR on synthetic cursive sentences.")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--with-got", action="store_true", help="Include local GOT-OCR 2.0 on crops")
    parser.add_argument("--out-dir", type=Path, default=Path("storage/eval/handwriting"))
    args = parser.parse_args()

    records, csv_path, md_path = run_synthetic_handwriting_benchmark(
        count=args.count, use_got=args.with_got, out_dir=args.out_dir
    )
    print(f"Evaluated {len(records)} cursive samples. Font={records[0]['source'] if records else 'none'}")
    print(f"CSV report     : {csv_path}")
    print(f"Markdown report: {md_path}")
    if records:
        mean_cer = round(sum(r["measured_cer"] for r in records) / len(records), 4)
        mean_wer = round(sum(r["measured_wer"] for r in records) / len(records), 4)
        print(f"[MEASURED] Mean CER={mean_cer} | Mean WER={mean_wer}")


if __name__ == "__main__":
    main()
