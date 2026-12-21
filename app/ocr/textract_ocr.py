"""Tier 3: Optional AWS Textract fallback (auto-skipped if AWS keys are not configured)."""

from pathlib import Path

import boto3

from app.config import get_settings
from app.ocr.quality_check import OCRResult, detect_language, score_text_quality


def run_textract_ocr(image_path: Path) -> OCRResult | None:
    """Run AWS Textract on a single page image, or return None if AWS keys are absent."""
    settings = get_settings()
    if not settings.has_aws_credentials:
        return None

    client = boto3.client(
        "textract",
        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
        region_name=settings.AWS_REGION,
    )

    image_bytes = image_path.read_bytes()
    response = client.detect_document_text(Document={"Bytes": image_bytes})

    lines: list[str] = []
    weighted_sum = 0.0
    total_weight = 0

    for block in response.get("Blocks", []):
        if block.get("BlockType") == "LINE":
            line_text = str(block.get("Text", "")).strip()
            conf = float(block.get("Confidence", 0.0))
            if line_text:
                lines.append(line_text)
                weight = len(line_text)
                weighted_sum += conf * weight
                total_weight += weight

    full_text = "\n".join(lines).strip()
    raw_conf_pct = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    accuracy = score_text_quality(full_text, raw_conf_pct)
    detected_lang = detect_language(full_text)

    return OCRResult(
        text=full_text,
        accuracy_pct=accuracy,
        engine="textract",
        language=detected_lang,
    )
