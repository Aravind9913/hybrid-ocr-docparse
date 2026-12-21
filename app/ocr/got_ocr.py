"""Tier 3: Local GOT-OCR 2.0 (Hugging Face transformers) for crops, tables, and hard cursive."""

import logging
import math
from pathlib import Path

from PIL import Image
import gc
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from app.config import get_settings
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.pdf_native import soft_enhance
from app.ocr.quality_check import (
    OCRResult,
    detect_language,
    score_neural_ocr_quality,
    score_text_quality,
)

logger = logging.getLogger(__name__)

_GOT_MODEL = None
_GOT_PROCESSOR = None
_GOT_DEVICE = None
_GOT_LOAD_FAILED = False


def unload_got_model() -> None:
    """Release cached GOT-OCR 2.0 model and GPU VRAM before running downstream local LLMs."""
    global _GOT_MODEL, _GOT_PROCESSOR, _GOT_DEVICE
    if _GOT_MODEL is not None or _GOT_PROCESSOR is not None:
        _GOT_MODEL = None
        _GOT_PROCESSOR = None
        _GOT_DEVICE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_got_model():
    global _GOT_MODEL, _GOT_PROCESSOR, _GOT_DEVICE, _GOT_LOAD_FAILED
    if _GOT_LOAD_FAILED:
        return None, None, None

    if _GOT_MODEL is None or _GOT_PROCESSOR is None:
        settings = get_settings()
        try:
            from app.ocr.paddleocr_vl import unload_paddleocr_vl_model

            unload_paddleocr_vl_model()
        except Exception:
            pass
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            else:
                dtype = torch.float32
            logger.info(
                "Loading GOT-OCR 2.0 (%s) on device=%s dtype=%s...",
                settings.GOT_OCR_MODEL,
                device,
                dtype,
            )

            _GOT_PROCESSOR = AutoProcessor.from_pretrained(settings.GOT_OCR_MODEL)
            try:
                _GOT_MODEL = AutoModelForImageTextToText.from_pretrained(
                    settings.GOT_OCR_MODEL,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(device)
            except TypeError:
                _GOT_MODEL = AutoModelForImageTextToText.from_pretrained(
                    settings.GOT_OCR_MODEL,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(device)
            _GOT_MODEL.eval()
            _GOT_DEVICE = device
        except Exception as exc:
            logger.exception("Could not load GOT-OCR 2.0 (%s); tier will be skipped.", exc)
            _GOT_LOAD_FAILED = True
            return None, None, None

    return _GOT_MODEL, _GOT_PROCESSOR, _GOT_DEVICE


def _build_processor_inputs(processor, img: Image.Image, *, formatted: bool, use_patches: bool, max_patches: int):
    proc_kwargs: dict = {"return_tensors": "pt"}
    if formatted:
        proc_kwargs["format"] = True
    if use_patches and (img.width > 1024 or img.height > 1024):
        proc_kwargs["crop_to_patches"] = True
        proc_kwargs["max_patches"] = max_patches
    try:
        return processor(img, **proc_kwargs)
    except TypeError:
        proc_kwargs.pop("crop_to_patches", None)
        proc_kwargs.pop("max_patches", None)
        return processor(img, **proc_kwargs)


def run_got_ocr(
    image_path: Path,
    formatted: bool = False,
    use_patches: bool = True,
    max_patches: int = 3,
    use_soft_enhance: bool = True,
) -> OCRResult | None:
    """Run GOT-OCR 2.0 locally using patch-cropping on full images or direct inference on crops."""
    settings = get_settings()
    if not settings.ENABLE_GOT_OCR:
        return None

    cache_key = f"got_ocr_v3:fmt={int(formatted)}:patches={max_patches if use_patches else 0}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    model, processor, device = _get_got_model()
    if model is None or processor is None:
        return None

    temp_soft: Path | None = None
    target_path = image_path
    if use_soft_enhance:
        try:
            temp_soft = image_path.with_name(f"{image_path.stem}_gotsoft.png")
            soft_enhance(image_path, temp_soft)
            target_path = temp_soft
        except Exception:
            target_path = image_path

    try:
        with Image.open(target_path) as raw_img:
            img = raw_img.convert("RGB")

        patch_attempts = [max_patches, 3] if (use_patches and max_patches > 3) else [max_patches]
        extracted = ""
        tokens_out = 0
        mean_token_prob_pct = 0.0
        tok = processor.tokenizer
        skip_ids = {
            x
            for x in (
                getattr(tok, "bos_token_id", None),
                getattr(tok, "eos_token_id", None),
                getattr(tok, "pad_token_id", None),
            )
            if x is not None
        }
        for p_count in patch_attempts:
            try:
                inputs = _build_processor_inputs(
                    processor,
                    img,
                    formatted=formatted,
                    use_patches=use_patches,
                    max_patches=p_count,
                ).to(device)
                target_dtype = model.dtype
                for k, v in list(inputs.items()):
                    if torch.is_floating_point(v) and v.dtype != target_dtype:
                        inputs[k] = v.to(target_dtype)
                prompt_len = inputs["input_ids"].shape[1]

                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        do_sample=False,
                        repetition_penalty=1.15,
                        tokenizer=processor.tokenizer,
                        stop_strings="<|im_end|>",
                        max_new_tokens=settings.GOT_OCR_MAX_TOKENS,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )

                sequences = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
                scores = getattr(gen_out, "scores", None)
                generated_tokens = sequences[0][prompt_len:]
                tokens_out = int(generated_tokens.shape[0])
                extracted = processor.decode(generated_tokens, skip_special_tokens=True).strip()

                if scores and tokens_out > 0:
                    try:
                        ts = model.compute_transition_scores(
                            sequences,
                            scores,
                            beam_indices=getattr(gen_out, "beam_indices", None),
                            normalize_logits=True,
                        )
                        step_count = int(ts.shape[1])
                        seq_slice = sequences[0, -step_count:].detach().cpu().tolist()
                        lp_slice = ts[0].detach().cpu().tolist()
                        probs = [
                            max(0.0, min(1.0, math.exp(float(lp))))
                            for tid, lp in zip(seq_slice, lp_slice)
                            if tid not in skip_ids and math.isfinite(float(lp))
                        ]
                        if probs:
                            mean_token_prob_pct = 100.0 * (sum(probs) / len(probs))
                    except Exception as prob_exc:
                        logger.debug("GOT-OCR transition score calc skipped: %s", prob_exc)
                break
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    "GOT-OCR VRAM OOM on %s with max_patches=%d; retrying with fewer patches",
                    image_path.name,
                    p_count,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if p_count == patch_attempts[-1]:
                    raise
    except Exception as exc:
        logger.warning("GOT-OCR 2.0 inference failed on %s: %s: %s", image_path.name, type(exc).__name__, exc)
        return None
    finally:
        if temp_soft is not None:
            temp_soft.unlink(missing_ok=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("GOT raw output (token_prob=%.1f%%): %r", mean_token_prob_pct, extracted[:200])
    if not extracted:
        logger.warning(
            "GOT-OCR returned empty output for %s (size=%dx%d, tokens_out=%d, use_patches=%s)",
            image_path.name,
            img.width,
            img.height,
            tokens_out,
            use_patches,
        )

    if mean_token_prob_pct > 0.0:
        quality_score, breakdown = score_neural_ocr_quality(extracted, mean_token_prob_pct)
    else:
        quality_score = score_text_quality(extracted, engine_confidence_pct=0.0)
        breakdown = {
            "kind": "estimated",
            "formula": "dict_fallback",
            "mean_token_prob_pct": 0.0,
            "estimated_quality_pct": quality_score,
        }

    # Never let GOT-OCR LaTeX/academic paper hallucinations score above low confidence
    if not formatted and (
        "\\text{" in extracted or "\\title{" in extracted or "the Transformer" in extracted
    ):
        logger.warning("GOT-OCR emitted unrequested LaTeX/ML hallucination; capping score")
        quality_score = min(quality_score, 25.0)
        breakdown["estimated_quality_pct"] = quality_score
    detected_lang = detect_language(extracted, quality_score=quality_score)

    res = OCRResult(
        text=extracted,
        accuracy_pct=quality_score,
        engine="got_ocr",
        language=detected_lang,
        raw_text=extracted,
        engine_confidence_pct=round(mean_token_prob_pct, 2),
        quality_breakdown=breakdown,
    )
    save_cached_ocr(img_sha1, cache_key, res)
    return res
