"""Tier 1: Fast local Tesseract OCR with border-frame removal, tessdata_best support, and --dpi 300.

To install higher-accuracy Tesseract models (tessdata_best):
1. Download e.g. `eng.traineddata` (and regional models like `hin.traineddata`, `tel.traineddata`)
   from https://github.com/tesseract-ocr/tessdata_best
2. Place them in `app/ocr/tessdata_best/` (or set `TESSDATA_BEST_DIR` in `.env` / copy to system tessdata).
Tesseract automatically uses them with `--tessdata-dir` when present.
"""

from pathlib import Path

from PIL import Image
import pytesseract

from app.config import get_settings
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.pdf_native import preprocess_image_for_ocr, remove_borders_and_crop
from app.ocr.quality_check import (
    OCRResult,
    detect_language,
    map_lang_to_tesseract,
    score_text_quality,
)

_AVAILABLE_LANGS: set[str] | None = None
_DEFAULT_TESSDATA_BEST_DIR = Path(__file__).with_name("tessdata_best")


def _get_tessdata_best_dir() -> Path | None:
    settings = get_settings()
    candidates = []
    if settings.TESSDATA_BEST_DIR.strip():
        candidates.append(Path(settings.TESSDATA_BEST_DIR.strip()))
    candidates.append(_DEFAULT_TESSDATA_BEST_DIR)
    for folder in candidates:
        if folder.is_dir() and any(folder.glob("*.traineddata")):
            return folder
    return None


def _configure_tesseract() -> set[str]:
    global _AVAILABLE_LANGS
    settings = get_settings()
    if settings.TESSERACT_CMD.strip():
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD.strip()
    if _AVAILABLE_LANGS is None:
        langs: set[str] = set()
        try:
            langs.update(pytesseract.get_languages(config=""))
        except Exception:
            langs.add("eng")
        best_dir = _get_tessdata_best_dir()
        if best_dir is not None:
            langs.update(p.stem for p in best_dir.glob("*.traineddata"))
        _AVAILABLE_LANGS = langs or {"eng"}
    return _AVAILABLE_LANGS


def _reconstruct_lines(data: dict) -> tuple[str, float]:
    """Build line-formatted text and weighted confidence from image_to_data."""
    lines: list[str] = []
    current_words: list[str] = []
    last_key: tuple[int, int, int] | None = None

    weighted_sum = 0.0
    total_weight = 0

    texts = data.get("text", [])
    confs = data.get("conf", [])
    blocks = data.get("block_num", [])
    pars = data.get("par_num", [])
    line_nums = data.get("line_num", [])

    for word, raw_conf, blk, par, ln in zip(texts, confs, blocks, pars, line_nums):
        word_str = str(word).strip()
        if not word_str:
            continue

        key = (int(blk), int(par), int(ln))
        if last_key is not None and key != last_key and current_words:
            lines.append(" ".join(current_words))
            current_words = []
        current_words.append(word_str)
        last_key = key

        try:
            conf_val = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf_val >= 0:
            weight = len(word_str)
            weighted_sum += conf_val * weight
            total_weight += weight

    if current_words:
        lines.append(" ".join(current_words))

    raw_conf_pct = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    return "\n".join(lines).strip(), raw_conf_pct


def _run_single_pass(img_path: Path, tess_lang: str, psm: int, lang_hint: str) -> OCRResult:
    cfg = f"--dpi 300 --oem 3 --psm {psm}"
    best_dir = _get_tessdata_best_dir()
    if best_dir is not None:
        primary_code = tess_lang.split("+")[0]
        if (best_dir / f"{primary_code}.traineddata").exists():
            # Avoid literal double-quotes inside pytesseract config on Windows (breaks path resolution)
            dir_arg = best_dir.as_posix()
            if " " not in dir_arg:
                cfg = f"--tessdata-dir {dir_arg} {cfg}"
            else:
                import os
                os.environ["TESSDATA_PREFIX"] = str(best_dir)

    with Image.open(img_path) as img:
        data = pytesseract.image_to_data(
            img, lang=tess_lang, config=cfg, output_type=pytesseract.Output.DICT
        )

    full_text, raw_conf_pct = _reconstruct_lines(data)
    quality_score = score_text_quality(full_text, raw_conf_pct)
    detected_lang = detect_language(full_text, quality_score=quality_score)
    if detected_lang == "unknown" and quality_score >= 40.0:
        detected_lang = lang_hint

    return OCRResult(
        text=full_text,
        accuracy_pct=quality_score,
        engine="tesseract",
        language=detected_lang,
        raw_text=full_text,
        engine_confidence_pct=round(raw_conf_pct, 2),
    )


def run_tesseract_ocr(
    image_path: Path, lang_hint: str = "en", cleaned_image_path: Path | None = None
) -> OCRResult:
    """Remove borders/crop inner text and run Tesseract (--dpi 300, psm 6/4, SHA1 cached)."""
    settings = get_settings()
    available = _configure_tesseract()
    tess_lang = map_lang_to_tesseract(lang_hint, available)
    best_dir = _get_tessdata_best_dir()
    model_tag = "best" if (best_dir is not None and (best_dir / f"{tess_lang.split('+')[0]}.traineddata").exists()) else "sys"
    cache_key = f"tesseract_v3_{model_tag}:{tess_lang}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    already_cropped = image_path.stem.endswith("_noborder")
    noborder_path = image_path if already_cropped else image_path.with_name(f"{image_path.stem}_noborder.png")
    if not already_cropped:
        remove_borders_and_crop(image_path, noborder_path)
    try:
        best = _run_single_pass(noborder_path, tess_lang, psm=6, lang_hint=lang_hint)
        if best.accuracy_pct >= settings.ACCURACY_THRESHOLD:
            save_cached_ocr(img_sha1, cache_key, best)
            return best

        # Retry psm 4 on the border-free image (single-column with marginalia)
        psm4_res = _run_single_pass(noborder_path, tess_lang, psm=4, lang_hint=lang_hint)
        if psm4_res.accuracy_pct > best.accuracy_pct:
            best = psm4_res
        if best.accuracy_pct >= settings.ACCURACY_THRESHOLD:
            save_cached_ocr(img_sha1, cache_key, best)
            return best

        # Optional last retry for Tesseract on binarized image
        target_clean = cleaned_image_path or image_path.with_name(f"{image_path.stem}_clean.png")
        if not target_clean.exists():
            preprocess_image_for_ocr(noborder_path, target_clean)
        cleaned_res = _run_single_pass(target_clean, tess_lang, psm=6, lang_hint=lang_hint)
        chosen = cleaned_res if cleaned_res.accuracy_pct > best.accuracy_pct else best
        save_cached_ocr(img_sha1, cache_key, chosen)
        return chosen
    finally:
        if not already_cropped:
            noborder_path.unlink(missing_ok=True)
