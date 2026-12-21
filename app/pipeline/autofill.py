"""Rule-first legal Auto-fill extractor with optional 1-call Groq enrichment."""

import json
import logging
import re
from typing import Any

from app.config import get_settings
from app.pipeline.groq_client import groq_chat_completion
from app.pipeline.processor import PageOutput, is_usable_page

logger = logging.getLogger(__name__)

AUTOFILL_SYSTEM_PROMPT = """You extract structured metadata from court documents to auto-fill a legal case management form.
Return ONLY valid JSON with these exact keys (use null if not found):
{
  "case_number": string or null,
  "court_name": string or null,
  "judge_names": array of strings or [],
  "petitioner": string or null,
  "respondent": string or null,
  "advocates": array of strings or [],
  "filing_date": string or null,
  "order_date": string or null,
  "next_hearing_date": string or null,
  "acts_and_sections": array of strings or [],
  "case_status_or_outcome": string or null
}"""


def _rule_based_autofill(sample_text: str) -> dict[str, Any]:
    """Free local regex extractor for common court judgment/petition headers."""
    case_match = re.search(
        r"\b((?:C\.R\.P|W\.P|C\.M\.P|S\.L\.P|C\.A|O\.S|C\.S|I\.A|M\.A|F\.I\.R|Cr\.?A)\s*(?:\([A-Za-z]+\))?\s*\.?\s*No\.?\s*[A-Za-z0-9/\-\.]+\s*(?:of\s*\d{4})?|(?:Case|CNR|Writ\s*Petition|Suit)\s*No\.?\s*[:\-]?\s*[A-Za-z0-9/\-\.]+(?:\s*of\s*\d{4})?)",
        sample_text,
        re.IGNORECASE,
    )
    court_match = re.search(
        r"(IN THE (?:SUPREME|HIGH|DISTRICT|SESSIONS|FAMILY|CIVIL|MAGISTRATE) COURT[^\n]{0,90})",
        sample_text,
        re.IGNORECASE,
    )
    judge_matches = re.findall(
        r"(?:HON(?:OURABLE|['’]?BLE)\s+(?:THE\s+)?(?:CHIEF\s+)?(?:(?:MR|MRS|MS|DR|SMT|SHRI)\.?\s*)?JUSTICE\s+[A-Z][A-Za-z\. ]{2,45})",
        sample_text,
        re.IGNORECASE,
    )
    dated_match = re.search(
        r"(?:DATED|ORDER\s*DATE)\s*[:\-]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        sample_text,
        re.IGNORECASE,
    )
    vs_match = re.search(
        r"([A-Z][A-Za-z0-9\s\.,&()]{3,80}?)\s+(?:\.{2,}|-)?\s*(?:Petitioner|Appellant|Plaintiff)\s*(?:/\s*Petitioner)?\s*(?:-?Versus-?|Vs\.?|V\.)\s*([A-Z][A-Za-z0-9\s\.,&()]{3,100}?)\s+(?:\.{2,}|-)?\s*(?:Respondent|Defendant)",
        " ".join(sample_text.split()),
        re.IGNORECASE,
    )
    acts = list(
        dict.fromkeys(
            m.strip()
            for m in re.findall(
                r"\b(?:Section\s+\d+[A-Za-z\-]*(?:\s*\(\d+\))?|Order\s+[IVX]+\s+Rule\s+\d+|Article\s+\d+[A-Za-z]?)\b",
                sample_text,
                re.IGNORECASE,
            )
        )
    )[:10]

    judges = list(dict.fromkeys(" ".join(j.split()) for j in judge_matches))[:5]

    return {
        "case_number": " ".join(case_match.group(1).split()) if case_match else None,
        "court_name": " ".join(court_match.group(1).split()) if court_match else None,
        "judge_names": judges,
        "petitioner": vs_match.group(1).strip() if vs_match else None,
        "respondent": vs_match.group(2).strip() if vs_match else None,
        "advocates": [],
        "filing_date": None,
        "order_date": dated_match.group(1).strip() if dated_match else None,
        "next_hearing_date": None,
        "acts_and_sections": acts,
        "case_status_or_outcome": None,
    }


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
        )
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return None


def _count_filled_core_fields(data: dict[str, Any]) -> int:
    core = ("case_number", "court_name", "petitioner", "respondent", "order_date", "judge_names")
    return sum(1 for k in core if data.get(k))


def extract_case_autofill(pages: list[PageOutput], summary_text: str) -> tuple[dict[str, Any], int]:
    """Extract court form fields rule-first from readable pages; call Groq only if needed."""
    settings = get_settings()

    non_blank = [p for p in pages if is_usable_page(p)]
    min_q = max(settings.MIN_ACCEPT_QUALITY, 45.0)
    high_quality = [p for p in non_blank if p.accuracy_pct >= min_q]
    readable = high_quality if high_quality else non_blank
    head_pages = readable[:4]
    tail_pages = [p for p in readable[-3:] if p not in head_pages]

    raw_head_tail = "\n\n".join(
        f"[Page {p.page_number}]\n{p.text[:3000]}" for p in (head_pages + tail_pages)
    )
    rule_data = _rule_based_autofill(raw_head_tail + "\n" + summary_text)

    # Zero AI cost if rules already extracted >= 5 of the 6 core fields
    if not settings.has_groq_key or _count_filled_core_fields(rule_data) >= 5:
        return rule_data, 0

    combined_context = (f"SUMMARY:\n{summary_text[:4500]}\n\n{raw_head_tail}")[:16000]

    try:
        raw = groq_chat_completion(
            temperature=0.0,
            max_tokens=700,
            json_mode=True,
            messages=[
                {"role": "system", "content": AUTOFILL_SYSTEM_PROMPT},
                {"role": "user", "content": combined_context},
            ],
        )
        parsed = _extract_json_dict(raw)
        if parsed is not None:
            # Keep any rule-extracted field if AI missed it
            for k, v in rule_data.items():
                if not parsed.get(k) and v:
                    parsed[k] = v
            return parsed, 1
    except Exception as exc:
        logger.warning("Groq autofill extraction failed, using rule-based fallback: %s", exc)

    return rule_data, 0
