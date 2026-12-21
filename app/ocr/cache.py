"""Disk OCR result cache keyed by page-image SHA1 and tier/language so reruns are free."""

import hashlib
import json
import os
from pathlib import Path
import uuid

from app.config import get_settings
from app.ocr.quality_check import OCRResult


def compute_image_sha1(image_path: Path) -> str:
    """Compute SHA1 hex digest of an image file's bytes."""
    h = hashlib.sha1()
    with image_path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_cached_ocr(img_sha1: str, tier_key: str) -> OCRResult | None:
    """Return cached OCRResult for (image sha1, tier/language key), or None on miss."""
    settings = get_settings()
    if not settings.OCR_CACHE_ENABLED:
        return None
    cache_file = settings.OCR_CACHE_DIR / f"{img_sha1}.json"
    if not cache_file.exists():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        entry = payload.get(tier_key)
        if not isinstance(entry, dict):
            return None
        return OCRResult(
            text=str(entry.get("text", "")),
            accuracy_pct=float(entry.get("accuracy_pct", 0.0)),
            engine=str(entry.get("engine", "unknown")),
            language=str(entry.get("language", "unknown")),
            raw_text=str(entry.get("raw_text", "")),
            engine_confidence_pct=float(entry.get("engine_confidence_pct", 0.0)),
            line_boxes=list(entry.get("line_boxes", []) or []),
            flagged_words=list(entry.get("flagged_words", []) or []),
            corrections=list(entry.get("corrections", []) or []),
            layout_meta=dict(entry.get("layout_meta", {}) or {}),
            quality_breakdown=dict(entry.get("quality_breakdown", {}) or {}),
        )
    except Exception:
        return None


def save_cached_ocr(img_sha1: str, tier_key: str, res: OCRResult) -> None:
    """Persist an OCRResult safely under storage/cache/<sha1>.json using an atomic replace."""
    settings = get_settings()
    if not settings.OCR_CACHE_ENABLED:
        return
    settings.OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = settings.OCR_CACHE_DIR / f"{img_sha1}.json"
    try:
        payload = (
            json.loads(cache_file.read_text(encoding="utf-8"))
            if cache_file.exists()
            else {}
        )
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    payload[tier_key] = {
        "text": res.text,
        "accuracy_pct": res.accuracy_pct,
        "engine": res.engine,
        "language": res.language,
        "raw_text": res.raw_text,
        "engine_confidence_pct": res.engine_confidence_pct,
        "line_boxes": res.line_boxes,
        "flagged_words": res.flagged_words,
        "corrections": res.corrections,
        "layout_meta": res.layout_meta,
        "quality_breakdown": res.quality_breakdown,
    }
    tmp_path = settings.OCR_CACHE_DIR / f"{img_sha1}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, cache_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
