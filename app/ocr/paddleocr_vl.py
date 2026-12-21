"""Tier 3 (Primary): Local PaddleOCR-VL-1.8 (0.9B NaViT + ERNIE VLM) with fast KV-cache decoding.

Uses a direct ``DynamicCache`` greedy decode loop to bypass the ``transformers 5.27``
``cache`` vs ``past_key_values`` mismatch and ``use_cache=False`` config default that
otherwise re-runs the vision encoder on every generated token (~12x speedup, ~2.1 GB VRAM).
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache

from app.config import get_settings
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.quality_check import (
    OCRResult,
    detect_language,
    detect_script,
    score_neural_ocr_quality,
    score_text_quality,
)

logger = logging.getLogger(__name__)

_VL_MODEL = None
_VL_PROCESSOR = None
_VL_DEVICE: str | None = None
_VL_LOAD_FAILED = False

_LATEX_SUP_RE = re.compile(r"\\\(\s*(\d+)\s*\^\s*\{?\s*([A-Za-z]+)\s*\}?\s*\\\)")
_LATEX_INLINE_RE = re.compile(r"\\\(\s*([^\\]+?)\s*\\\)")
_LOC_TAG_RE = re.compile(r"<\|LOC_\d+\|>")
_SPECIAL_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_SINGLE_CELL_PIPE_RE = re.compile(r"^\|\s*([^|]+?)\s*\|$")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_NON_CJK_LANGS = frozenset({"en", "hi", "mr", "te", "ta", "kn", "ml", "bn", "gu", "pa", "ur", "fr", "de", "es", "en+hi", "hi+en"})


def unload_paddleocr_vl_model() -> None:
    """Release cached PaddleOCR-VL-1.8 model and GPU VRAM cleanly."""
    global _VL_MODEL, _VL_PROCESSOR, _VL_DEVICE
    if _VL_MODEL is not None or _VL_PROCESSOR is not None:
        _VL_MODEL = None
        _VL_PROCESSOR = None
        _VL_DEVICE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _release_competing_gpu_models() -> None:
    """Free TrOCR and GOT-OCR VRAM before loading PaddleOCR-VL-1.8 on 4 GB GPUs."""
    try:
        from app.ocr.trocr_ocr import unload_trocr_model

        unload_trocr_model()
    except Exception:
        pass
    try:
        from app.ocr.got_ocr import unload_got_model

        unload_got_model()
    except Exception:
        pass


def _get_vl_model():
    global _VL_MODEL, _VL_PROCESSOR, _VL_DEVICE, _VL_LOAD_FAILED
    if _VL_LOAD_FAILED:
        return None, None, None

    if _VL_MODEL is None or _VL_PROCESSOR is None:
        settings = get_settings()
        _release_competing_gpu_models()
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
            logger.info(
                "Loading PaddleOCR-VL-1.8 (%s) on device=%s dtype=%s...",
                settings.PADDLEOCR_VL_MODEL,
                device,
                dtype,
            )
            proc = AutoProcessor.from_pretrained(
                settings.PADDLEOCR_VL_MODEL,
                trust_remote_code=True,
            )
            proc.image_processor.max_pixels = int(settings.PADDLEOCR_VL_MAX_PIXELS)
            try:
                model = AutoModelForImageTextToText.from_pretrained(
                    settings.PADDLEOCR_VL_MODEL,
                    dtype=dtype,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                ).to(device)
            except TypeError:
                model = AutoModelForImageTextToText.from_pretrained(
                    settings.PADDLEOCR_VL_MODEL,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                ).to(device)
            model.config.use_cache = True
            model.eval()
            _VL_PROCESSOR = proc
            _VL_MODEL = model
            _VL_DEVICE = device
        except Exception as exc:
            logger.exception("Could not load PaddleOCR-VL-1.8 (%s); falling back to GOT-OCR.", exc)
            _VL_LOAD_FAILED = True
            return None, None, None

    return _VL_MODEL, _VL_PROCESSOR, _VL_DEVICE


def otsl_to_markdown_table(text: str) -> str:
    """Convert PaddleOCR-VL OTSL table tags (<fcel>, <ecel>, <lcel>, <ucel>, <nl>) into pipe rows."""
    if "<fcel>" not in text and "<ecel>" not in text and "<nl>" not in text:
        return text
    rows: list[str] = []
    for raw_row in text.split("<nl>"):
        raw_row = raw_row.strip()
        if not raw_row:
            continue
        if not any(tag in raw_row for tag in ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>")):
            rows.append(raw_row)
            continue
        parts = re.split(r"<(?:fcel|ecel|lcel|ucel|xcel)>", raw_row)
        cells = [" ".join(p.split()) for p in parts[1:]] if len(parts) > 1 else [raw_row]
        non_empty = [c for c in cells if c]
        if len(cells) >= 2 and non_empty:
            rows.append("| " + " | ".join(cells) + " |")
        elif non_empty:
            # Never wrap single-cell headings or decorative outer frames in '| ... |'
            rows.append(non_empty[0])
    return "\n".join(rows).strip()


def filter_unexpected_script_lines(text: str, lang_hint: str = "en") -> str:
    """Drop stray CJK hallucination lines (e.g. '1. 2023年1月1日星期日') on non-CJK documents."""
    if not text or (lang_hint or "").lower() not in _NON_CJK_LANGS:
        return text
    kept: list[str] = []
    for line in text.splitlines():
        non_ws = [c for c in line if not c.isspace()]
        if not non_ws:
            kept.append(line)
            continue
        cjk_cnt = len(_CJK_CHAR_RE.findall(line))
        if cjk_cnt >= 2 and (cjk_cnt / len(non_ws)) >= 0.25:
            logger.info("Dropped unexpected CJK hallucination line (lang=%s): %r", lang_hint, line[:80])
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def normalize_vl_output(text: str, lang_hint: str = "en") -> str:
    """Clean inline LaTeX ordinals, OTSL markup, single-cell pipes, LOC tokens, and stray CJK lines."""
    if not text:
        return ""
    # Strip any stray <|LOC_...|> runaway artifacts
    cleaned = _LOC_TAG_RE.sub("", text)
    cleaned = _SPECIAL_TAG_RE.sub("", cleaned)
    # Turn \(23^{rd}\) -> 23rd, \(25^{th}\) -> 25th
    cleaned = _LATEX_SUP_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", cleaned)
    cleaned = _LATEX_INLINE_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = otsl_to_markdown_table(cleaned)
    # Strip any remaining single-cell '| heading |' wrapper produced around outer frames
    unwrapped_lines = [
        _SINGLE_CELL_PIPE_RE.sub(r"\1", ln) for ln in cleaned.splitlines()
    ]
    cleaned = "\n".join(unwrapped_lines)
    cleaned = filter_unexpected_script_lines(cleaned, lang_hint=lang_hint)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _detect_repetitive_tokens(token_ids: list[int], window: int = 12) -> bool:
    """Return True if the decoder fell into a 1..12-token cycle loop (e.g. 'CHINA\\n' x5)."""
    n = len(token_ids)
    if n >= window and len(set(token_ids[-window:])) == 1:
        return True
    # Catch 2..12-token repeating cycles (e.g. 'CHINA\nCHINA\nCHINA\nCHINA\n')
    for period in range(2, 13):
        reps = 5 if period <= 3 else 4
        span = period * reps
        if n >= span:
            chunk = token_ids[-period:]
            if all(token_ids[n - span + k * period : n - span + (k + 1) * period] == chunk for k in range(reps - 1)):
                return True
    return False


def find_text_bands(img_bgr: np.ndarray, max_band_height_frac: float = 0.22, min_gap_px: int = 6) -> list[tuple[int, int]]:
    """Split a page into crisp horizontal content bands strictly along white whitespace gutters."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return []

    # Trim extreme outer 1.5% scanner shadow when computing dark ink projection
    x0, x1 = int(w * 0.015), max(int(w * 0.015) + 1, int(w * 0.985))
    roi = gray[:, x0:x1]
    row_dark = (roi < 205).mean(axis=1)

    # Identify active ink rows (skip completely empty white space)
    active = row_dark > 0.002
    if not np.any(active):
        return []

    # Merge nearby rows into natural paragraph/table blocks separated by clean white gutters
    blocks: list[tuple[int, int]] = []
    in_blk = False
    start = 0
    gap = 0
    for y in range(h):
        if active[y]:
            if not in_blk:
                start = y
                in_blk = True
            gap = 0
        elif in_blk:
            gap += 1
            if gap >= min_gap_px:
                end = y - gap + 1
                if end - start >= 8:
                    blocks.append((start, end))
                in_blk = False
    if in_blk:
        end = h
        if end - start >= 8:
            blocks.append((start, end))

    if not blocks:
        return []

    # Group small consecutive blocks into balanced bands up to max_band_h without splitting lines
    max_band_h = max(240, int(h * max_band_height_frac))
    bands: list[tuple[int, int]] = []
    cur_y0, cur_y1 = blocks[0]
    for by0, by1 in blocks[1:]:
        if (by1 - cur_y0) <= max_band_h:
            cur_y1 = by1
        else:
            bands.append((max(0, cur_y0 - 12), min(h, cur_y1 + 12)))
            cur_y0, cur_y1 = by0, by1
    bands.append((max(0, cur_y0 - 12), min(h, cur_y1 + 12)))

    # Sub-split any giant solid block (e.g., dense full-page text) at its quietest row
    final_bands: list[tuple[int, int]] = []
    for y0, y1 in bands:
        stack = [(y0, y1)]
        while stack:
            sy0, sy1 = stack.pop(0)
            bh = sy1 - sy0
            if bh <= int(max_band_h * 1.35) or bh < 360:
                final_bands.append((sy0, sy1))
                continue
            mid = (sy0 + sy1) // 2
            radius = max(40, min(180, bh // 4))
            lo = max(sy0 + 80, mid - radius)
            hi = min(sy1 - 80, mid + radius)
            if hi <= lo:
                final_bands.append((sy0, sy1))
                continue
            split_y = lo + int(np.argmin(row_dark[lo:hi]))
            stack.insert(0, (max(sy0, split_y - 6), sy1))
            stack.insert(0, (sy0, min(sy1, split_y + 6)))

    return final_bands


def _decode_pil_region(
    pil_img: Image.Image,
    *,
    task: str = "OCR:",
    max_new_tokens: int = 512,
    max_pixels: int | None = None,
    lang_hint: str = "en",
) -> tuple[str, float, int]:
    """Run direct KV-cached greedy decoding on one cropped PIL image; returns (text, mean_prob_pct, tok_count)."""
    model, proc, device = _get_vl_model()
    if model is None or proc is None or device is None:
        return "", 0.0, 0

    settings = get_settings()
    orig_max_px = getattr(proc.image_processor, "max_pixels", int(settings.PADDLEOCR_VL_MAX_PIXELS))
    if max_pixels is not None:
        proc.image_processor.max_pixels = int(max_pixels)

    try:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": task},
                ],
            }
        ]
        inputs = proc.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        eos_id = proc.tokenizer.eos_token_id
        cache = DynamicCache()
        gen_ids: list[int] = []
        probs: list[float] = []

        with torch.inference_mode():
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"],
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            next_probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
            next_id = next_probs.argmax(dim=-1, keepdim=True)
            tok = int(next_id.item())
            cur_pos = int(inputs["input_ids"].shape[1])
            attn = inputs["attention_mask"]

            hit_loop = False
            for _ in range(max_new_tokens):
                if eos_id is not None and tok == int(eos_id):
                    break
                gen_ids.append(tok)
                probs.append(float(next_probs[0, tok].item()))
                if _detect_repetitive_tokens(gen_ids):
                    logger.warning("PaddleOCR-VL-1.8 loop detected (%d tok); discarding looped band.", len(gen_ids))
                    hit_loop = True
                    break
                attn = torch.cat(
                    [attn, torch.ones((1, 1), dtype=attn.dtype, device=device)],
                    dim=1,
                )
                cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
                cur_pos += 1
                out = model(
                    input_ids=next_id,
                    attention_mask=attn,
                    past_key_values=past,
                    cache_position=cache_pos,
                    use_cache=True,
                    return_dict=True,
                )
                past = out.past_key_values
                next_probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
                next_id = next_probs.argmax(dim=-1, keepdim=True)
                tok = int(next_id.item())

        if hit_loop:
            return "", 0.0, len(gen_ids)
        raw_txt = proc.decode(gen_ids, skip_special_tokens=True)
        clean_txt = normalize_vl_output(raw_txt, lang_hint=lang_hint)
        mean_prob_pct = (100.0 * sum(probs) / len(probs)) if probs else 0.0
        # Penalize severe runaway <|LOC_...|> outputs so they never win over clean OCR
        if raw_txt.count("<|LOC_") >= 5 and len(clean_txt) < 10:
            return "", 0.0, len(gen_ids)
        return clean_txt, mean_prob_pct, len(gen_ids)
    except torch.cuda.OutOfMemoryError:
        logger.warning("PaddleOCR-VL-1.8 CUDA OOM (max_pixels=%s); clearing cache.", max_pixels)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "", 0.0, 0
    except Exception as exc:
        logger.warning("PaddleOCR-VL-1.8 inference error: %s: %s", type(exc).__name__, exc)
        return "", 0.0, 0
    finally:
        proc.image_processor.max_pixels = orig_max_px
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _score_vl_result(text: str, mean_prob_pct: float) -> tuple[float, dict]:
    script = detect_script(text)
    if script not in ("Latin", "unknown"):
        # Non-Latin scripts (e.g., Devanagari Hindi) should not be penalized by English dictionary checks
        q = score_text_quality(text, engine_confidence_pct=mean_prob_pct)
        return q, {
            "kind": "estimated",
            "formula": "vl_non_latin_prob",
            "mean_token_prob_pct": round(mean_prob_pct, 2),
            "estimated_quality_pct": q,
        }
    if mean_prob_pct > 0.0:
        return score_neural_ocr_quality(text, mean_prob_pct)
    q = score_text_quality(text, engine_confidence_pct=0.0)
    return q, {
        "kind": "estimated",
        "formula": "dict_fallback",
        "mean_token_prob_pct": 0.0,
        "estimated_quality_pct": q,
    }


def run_paddleocr_vl_crop(
    image_path: Path,
    *,
    task: str = "OCR:",
    max_new_tokens: int = 512,
    max_pixels: int | None = None,
    lang_hint: str = "en",
) -> OCRResult | None:
    """Run PaddleOCR-VL-1.8 on a single cropped stamp, signature, table, or dark cover."""
    settings = get_settings()
    if not settings.ENABLE_PADDLEOCR_VL:
        return None

    cache_key = f"vl18_crop_v3:{task}:{max_new_tokens}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    with Image.open(image_path) as raw_img:
        pil_img = raw_img.convert("RGB")

    text, mean_prob, tok_cnt = _decode_pil_region(
        pil_img,
        task=task,
        max_new_tokens=max_new_tokens,
        max_pixels=max_pixels or int(settings.PADDLEOCR_VL_MAX_PIXELS),
        lang_hint=lang_hint,
    )
    if not text and tok_cnt == 0:
        return None

    q_score, breakdown = _score_vl_result(text, mean_prob)
    detected_lang = detect_language(text, quality_score=q_score)
    if detected_lang == "unknown" and q_score >= 40.0:
        detected_lang = lang_hint

    res = OCRResult(
        text=text,
        accuracy_pct=q_score,
        engine="paddleocr_vl",
        language=detected_lang,
        raw_text=text,
        engine_confidence_pct=round(mean_prob, 2),
        quality_breakdown=breakdown,
    )
    save_cached_ocr(img_sha1, cache_key, res)
    return res


def _detect_band_has_table(band_bgr: np.ndarray) -> bool:
    """Fast interior ruling-grid check inside 15%..85% width (ignores decorative page borders)."""
    gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY) if band_bgr.ndim == 3 else band_bgr
    bh, bw = gray.shape[:2]
    if bh < 60 or bw < 200:
        return False
    inner = gray[:, int(bw * 0.15) : int(bw * 0.85)]
    ibh, ibw = inner.shape[:2]
    if ibw < 120:
        return False
    mask = (inner < 205).astype(np.uint8) * 255
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(ibw * 0.30)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(35, int(ibh * 0.40))))
    hl = cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk)
    nh, _, _, _ = cv2.connectedComponentsWithStats(hl)
    nv, _, _, _ = cv2.connectedComponentsWithStats(vl)
    # Require >=3 horizontal rules AND >=2 interior column dividers (ignores outer frames!)
    return (nh - 1) >= 3 and (nv - 1) >= 2


def run_paddleocr_vl_page(
    image_path: Path,
    *,
    lang_hint: str = "en",
) -> OCRResult | None:
    """Parse a full scanned page band-by-band with PaddleOCR-VL-1.8 (high accuracy, ~2.1 GB VRAM)."""
    settings = get_settings()
    if not settings.ENABLE_PADDLEOCR_VL:
        return None

    cache_key = f"vl18_page_v5:{settings.PADDLEOCR_VL_MAX_PIXELS}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    bgr = cv2.imread(str(image_path))
    if bgr is None or bgr.size == 0:
        return None

    h, w = bgr.shape[:2]
    x_pad_lo = max(0, int(w * 0.015))
    x_pad_hi = min(w, int(w * 0.985))
    bands = find_text_bands(bgr, max_band_height_frac=0.22, min_gap_px=8)
    if not bands:
        return None

    chunks: list[str] = []
    weighted_prob_sum = 0.0
    total_chars = 0
    any_ran = False
    model_px = int(settings.PADDLEOCR_VL_MAX_PIXELS)
    retry_px = min(28 * 28 * 1152, model_px + 28 * 28 * 256)
    max_toks = int(settings.PADDLEOCR_VL_MAX_NEW_TOKENS)

    for y0, y1 in bands:
        band_bgr = bgr[y0:y1, x_pad_lo:x_pad_hi]
        if band_bgr.size == 0:
            continue
        band_gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY)
        ink_ratio = float((band_gray < 205).mean())
        if ink_ratio < 0.002:
            continue
        bh, bw = band_bgr.shape[:2]
        # Upscale/pad ultra-thin 1-line strips so PaddleOCRVL never emits 'smart_resize: height < factor=28'
        work_band = band_bgr
        if bh < 42 or bw < 42:
            scale = max(48.0 / max(1, bh), 48.0 / max(1, bw))
            work_band = cv2.resize(work_band, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            bh, bw = work_band.shape[:2]
        if bh < 64 or bw < 64:
            pad_y = max(0, (64 - bh + 1) // 2)
            pad_x = max(0, (64 - bw + 1) // 2)
            work_band = cv2.copyMakeBorder(
                work_band, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            bh, bw = work_band.shape[:2]
        # Give wide short footer/header bands extra pixel budget so small text like 'Siri Fort' stays crisp
        band_px = max(model_px, 28 * 28 * 1024) if (bh < 160 and (bw / max(1, bh)) >= 6.5) else model_px
        rgb = cv2.cvtColor(work_band, cv2.COLOR_BGR2RGB)
        pil_band = Image.fromarray(rgb)
        task = "Table Recognition:" if _detect_band_has_table(band_bgr) else "OCR:"
        txt, mean_prob, tok_cnt = _decode_pil_region(
            pil_band,
            task=task,
            max_new_tokens=max_toks,
            max_pixels=band_px,
            lang_hint=lang_hint,
        )
        if tok_cnt > 0:
            any_ran = True

        # Retry weak, truncated, or corrupted-char bands once at higher resolution using plain 'OCR:'
        needs_retry = (
            "\ufffd" in txt
            or (ink_ratio >= 0.035 and len(txt.strip()) < 20)
            or (txt.strip() and mean_prob < 72.0)
            or (task == "Table Recognition:" and not txt.strip())
        )
        if needs_retry:
            r_txt, r_prob, r_cnt = _decode_pil_region(
                pil_band,
                task="OCR:",
                max_new_tokens=max_toks,
                max_pixels=retry_px,
                lang_hint=lang_hint,
            )
            if r_cnt > 0:
                any_ran = True
            # Prefer retry when it removes '\ufffd' or recovers more text with solid confidence
            orig_bad = txt.count("\ufffd")
            retry_bad = r_txt.count("\ufffd")
            if r_txt.strip() and (
                (retry_bad < orig_bad)
                or (retry_bad == orig_bad and (r_prob > mean_prob + 2.0 or len(r_txt) > len(txt) * 1.25))
            ):
                txt, mean_prob = r_txt, r_prob

        # If a logo/emblem band returned empty or runaway LOC tokens, skip quietly
        if not txt.strip():
            continue
        chunks.append(txt.strip())
        char_w = max(1, len(txt.strip()))
        weighted_prob_sum += mean_prob * char_w
        total_chars += char_w

    if not any_ran:
        return None

    full_text = "\n".join(chunks).strip()
    mean_prob_pct = (weighted_prob_sum / total_chars) if total_chars > 0 else 0.0
    q_score, breakdown = _score_vl_result(full_text, mean_prob_pct)
    detected_lang = detect_language(full_text, quality_score=q_score)
    if detected_lang == "unknown" and q_score >= 40.0:
        detected_lang = lang_hint

    logger.info(
        "PaddleOCR-VL-1.8 page %s: %d band(s), %d chars, token_prob=%.1f%%, quality_est=%.2f%%",
        image_path.name,
        len(bands),
        len(full_text),
        mean_prob_pct,
        q_score,
    )

    res = OCRResult(
        text=full_text,
        accuracy_pct=q_score,
        engine="paddleocr_vl",
        language=detected_lang,
        raw_text=full_text,
        engine_confidence_pct=round(mean_prob_pct, 2),
        quality_breakdown=breakdown,
    )
    save_cached_ocr(img_sha1, cache_key, res)
    return res
