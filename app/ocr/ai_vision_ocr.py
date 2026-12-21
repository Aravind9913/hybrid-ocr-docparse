"""Tier 5: Groq Vision AI fallback sending cropped regions (<=1600px JPEG q85) with error visibility."""

import base64
import io
import logging
from pathlib import Path

from PIL import Image

from app.config import get_settings
from app.ocr.pdf_native import remove_borders_and_crop
from app.ocr.quality_check import OCRResult, detect_language, score_text_quality
from app.pipeline.groq_client import groq_chat_completion

logger = logging.getLogger(__name__)

VISION_PROMPT = (
    "You are a document OCR specialist. Transcribe ONLY genuine readable text "
    "visible on this cropped document region verbatim in its original language(s). "
    "Ignore decorative borders, artwork, watermarks, and ink smudges. "
    "NEVER repeat symbols or characters. Do NOT guess or invent missing text, and "
    "do NOT add commentary. If there is no readable text, reply with exactly: [NO READABLE TEXT]"
)

_EMPTY_PHRASES = (
    "[no readable text]",
    "no visible text",
    "no readable text",
    "there is no text",
)


def _encode_jpeg_under_limit(img: Image.Image, max_dim: int = 1600) -> str:
    """Resize and JPEG-compress image in memory (<=1600px, q85) to avoid Groq 413 errors."""
    work = img.convert("RGB")
    capped = min(1600, max_dim)
    work.thumbnail((capped, capped), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_region_crops(image_path: Path, max_crops: int = 2) -> list[Image.Image]:
    """Crop to inner text region and split tall pages into horizontal reading bands."""
    cropped_path = image_path.with_name(f"{image_path.stem}_ai_crop.png")
    src_path = image_path
    try:
        remove_borders_and_crop(image_path, cropped_path)
        if cropped_path.exists():
            src_path = cropped_path
    except Exception:
        src_path = image_path

    crops: list[Image.Image] = []
    try:
        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if h > 1400 and max_crops >= 2:
                mid = h // 2
                overlap = min(60, h // 12)
                crops.append(rgb.crop((0, 0, w, min(h, mid + overlap))))
                crops.append(rgb.crop((0, max(0, mid - overlap), w, h)))
            else:
                crops.append(rgb.copy())
    finally:
        cropped_path.unlink(missing_ok=True)
    return crops


def _call_vision_on_crop(crop: Image.Image, max_dim: int) -> str:
    b64_img = _encode_jpeg_under_limit(crop, max_dim=max_dim)
    return groq_chat_completion(
        need_vision=True,
        temperature=0.0,
        max_tokens=1500,
        frequency_penalty=0.4,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            }
        ],
    )


def run_ai_vision_regions(
    image_path: Path, max_crops: int = 2
) -> tuple[OCRResult | None, int, str | None]:
    """Send cropped regions to Groq Vision; return (OCRResult|None, successful_calls, error_text)."""
    settings = get_settings()
    if not settings.has_groq_key:
        return None, 0, None

    crops = _extract_region_crops(image_path, max_crops=max_crops)
    transcripts: list[str] = []
    successful_calls = 0
    errors: list[str] = []

    for idx, crop in enumerate(crops, start=1):
        try:
            raw = _call_vision_on_crop(crop, max_dim=settings.AI_VISION_MAX_DIM)
            successful_calls += 1
            cleaned = raw.strip()
            lowered = cleaned.lower()
            if not (any(p in lowered for p in _EMPTY_PHRASES) and len(lowered) < 160):
                if cleaned:
                    transcripts.append(cleaned)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            errors.append(f"crop{idx}: {err_msg}")
            logger.warning("Groq Vision OCR failed for %s crop %d: %s", image_path.name, idx, err_msg)

    if successful_calls == 0:
        return None, 0, "; ".join(errors) if errors else "Groq Vision call failed"

    combined_text = "\n".join(transcripts).strip()
    if not combined_text:
        return (
            OCRResult(
                text="",
                accuracy_pct=0.0,
                engine="ai_vision",
                language="unknown",
                raw_text="",
                engine_confidence_pct=0.0,
            ),
            successful_calls,
            "; ".join(errors) if errors else None,
        )

    quality_score = score_text_quality(combined_text, engine_confidence_pct=90.0)
    detected_lang = detect_language(combined_text, quality_score=quality_score)

    return (
        OCRResult(
            text=combined_text,
            accuracy_pct=quality_score,
            engine="ai_vision",
            language=detected_lang,
            raw_text=combined_text,
            engine_confidence_pct=90.0,
        ),
        successful_calls,
        "; ".join(errors) if errors else None,
    )


def run_ai_vision_ocr(image_path: Path) -> OCRResult | None:
    """Backwards-compatible wrapper returning OCRResult | None for cropped-region Groq Vision."""
    res, _calls, _err = run_ai_vision_regions(image_path, max_crops=2)
    return res
