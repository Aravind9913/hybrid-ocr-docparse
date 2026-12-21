"""Tier 2.5: Local Microsoft TrOCR Handwritten line-by-line cursive rescue (4GB VRAM safe)."""

import difflib
import gc
import logging
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from app.config import get_settings
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.pdf_native import _flatten_paper_gray
from app.ocr.quality_check import (
    OCRResult,
    _gibberish_multiplier,
    detect_language,
    dictionary_ratio,
    is_known_word,
    is_legal_word,
    score_neural_ocr_quality,
    score_text_quality,
)

logger = logging.getLogger(__name__)

_TROCR_PROCESSOR = None
_TROCR_MODEL = None
_TROCR_DEVICE = None
_TROCR_CACHE_KEY: tuple[str, bool, str] | None = None
_TROCR_LOAD_FAILED = False
_TROCR_FAILED_KEYS: set[tuple[str, bool, str]] = set()
_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def unload_trocr_model() -> None:
    """Release cached TrOCR model and GPU VRAM before running downstream local LLMs."""
    global _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_DEVICE, _TROCR_CACHE_KEY
    if _TROCR_MODEL is not None or _TROCR_PROCESSOR is not None:
        _TROCR_MODEL = None
        _TROCR_PROCESSOR = None
        _TROCR_DEVICE = None
        _TROCR_CACHE_KEY = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def resolve_trocr_model_name(model_name: str | None = None) -> str:
    """Resolve user-friendly alias ('base' / 'large') or full HF ID to Hugging Face repo ID."""
    if model_name is None:
        return get_settings().resolved_trocr_model
    aliases = {
        "base": "microsoft/trocr-base-handwritten",
        "trocr-base-handwritten": "microsoft/trocr-base-handwritten",
        "large": "microsoft/trocr-large-handwritten",
        "large-handwritten": "microsoft/trocr-large-handwritten",
        "trocr-large-handwritten": "microsoft/trocr-large-handwritten",
    }
    clean = model_name.strip()
    return aliases.get(clean.lower(), clean)


def _get_trocr_model(model_name: str | None = None, use_fp16: bool | None = None):
    """Lazy-load (or swap) TrOCR Handwritten model with explicit fp16/VRAM management."""
    global _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_DEVICE, _TROCR_CACHE_KEY, _TROCR_LOAD_FAILED
    settings = get_settings()
    target_model = resolve_trocr_model_name(model_name)
    fp16_flag = settings.TROCR_USE_FP16 if use_fp16 is None else bool(use_fp16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_key = (target_model, fp16_flag, device)

    if _TROCR_LOAD_FAILED and model_name is None:
        return None, None, None
    if target_key in _TROCR_FAILED_KEYS:
        return None, None, None

    if _TROCR_MODEL is not None and _TROCR_CACHE_KEY == target_key and _TROCR_PROCESSOR is not None:
        return _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_DEVICE

    # Unload any previously loaded variant (e.g., base -> large benchmark) or VL-1.8 to stay 4GB-VRAM safe
    try:
        from app.ocr.paddleocr_vl import unload_paddleocr_vl_model

        unload_paddleocr_vl_model()
    except Exception:
        pass
    if _TROCR_MODEL is not None or _TROCR_PROCESSOR is not None:
        _TROCR_MODEL = None
        _TROCR_PROCESSOR = None
        _TROCR_DEVICE = None
        _TROCR_CACHE_KEY = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        dtype = torch.float16 if (device == "cuda" and fp16_flag) else torch.float32
        logger.info("Loading TrOCR Handwritten (%s) on device=%s dtype=%s...", target_model, device, dtype)
        _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(target_model)
        try:
            _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(
                target_model,
                dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(device)
        except TypeError:
            _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(
                target_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(device)
        _TROCR_MODEL.eval()
        _TROCR_DEVICE = device
        _TROCR_CACHE_KEY = target_key
    except Exception as exc:
        logger.exception("Could not load TrOCR (%s); cursive line rescue disabled.", exc)
        _TROCR_FAILED_KEYS.add(target_key)
        if model_name is None:
            _TROCR_LOAD_FAILED = True
        return None, None, None

    return _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_DEVICE


def _clean_trocr_text(txt: str) -> str:
    return re.sub(r"\s+([.,;:?!])", r"\1", " ".join(txt.split())).strip()


def _has_phrase_repeat_loop(text: str) -> bool:
    """Detect degenerate autoregressive loops like 'of the development of the development of the'."""
    words = text.lower().split()
    if len(words) < 6:
        return False
    for n in (2, 3):
        grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        streak = 1
        for i in range(n, len(grams), n):
            if grams[i] == grams[i - n]:
                streak += 1
                if streak >= 3:
                    return True
            else:
                streak = 1
    return False


def _extract_word_confidences(
    tokenizer,
    gen_token_ids: list[int],
    transition_logprobs: list[float] | None,
    cleaned_text: str,
    skip_ids: set[int],
) -> tuple[float, list[float]]:
    """Map token transition log-probabilities to mean line probability (0-100) and per-word confidences."""
    words = cleaned_text.split()
    if not words:
        return 0.0, []
    if not transition_logprobs or len(gen_token_ids) != len(transition_logprobs):
        return 0.0, [0.0] * len(words)

    pairs: list[tuple[int, float]] = []
    for tid, logp in zip(gen_token_ids, transition_logprobs):
        if tid in skip_ids:
            continue
        lp = float(logp)
        if not math.isfinite(lp):
            continue
        prob = max(0.0, min(1.0, math.exp(lp)))
        pairs.append((int(tid), prob))

    if not pairs:
        return 0.0, [0.0] * len(words)

    mean_prob_pct = 100.0 * (sum(p for _, p in pairs) / len(pairs))

    # Align non-whitespace decoded characters to token probabilities
    char_probs: list[float] = []
    prev_compact = ""
    kept_ids: list[int] = []
    for tid, prob in pairs:
        kept_ids.append(tid)
        curr_raw = tokenizer.decode(kept_ids, skip_special_tokens=True)
        curr_compact = "".join(curr_raw.split())
        added = max(0, len(curr_compact) - len(prev_compact))
        if added > 0:
            char_probs.extend([prob] * added)
        prev_compact = curr_compact

    if not char_probs:
        return round(mean_prob_pct, 2), [round(mean_prob_pct, 2)] * len(words)

    word_confs: list[float] = []
    pos = 0
    for w in words:
        w_len = len(w)
        end = min(len(char_probs), pos + w_len)
        if end > pos:
            slice_probs = char_probs[pos:end]
            w_pct = 100.0 * (sum(slice_probs) / len(slice_probs))
        else:
            w_pct = mean_prob_pct
        word_confs.append(round(w_pct, 2))
        pos = end

    return round(mean_prob_pct, 2), word_confs


def _decode_trocr_crops_with_scores(
    processor,
    model,
    device,
    crops: list[Image.Image],
    batch_size: int,
    num_beams: int | None = None,
) -> list[tuple[str, float, list[float]]]:
    """Decode cropped text lines with TrOCR and extract per-token/per-word probabilities via output_scores."""
    settings = get_settings()
    beams = max(1, int(num_beams if num_beams is not None else settings.TROCR_NUM_BEAMS))
    outputs_list: list[tuple[str, float, list[float]]] = []
    tokenizer = processor.tokenizer
    skip_ids = {
        x
        for x in (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
            getattr(getattr(model, "config", None), "decoder_start_token_id", None),
        )
        if x is not None
    }

    for i in range(0, len(crops), max(1, batch_size)):
        batch = crops[i : i + max(1, batch_size)]
        inputs = processor(images=batch, return_tensors="pt").pixel_values
        inputs = inputs.to(device, dtype=model.dtype)
        with torch.inference_mode():
            gen_out = model.generate(
                inputs,
                max_new_tokens=64,
                num_beams=beams,
                output_scores=True,
                return_dict_in_generate=True,
            )

        if hasattr(gen_out, "sequences"):
            sequences = gen_out.sequences
            scores = getattr(gen_out, "scores", None)
            beam_indices = getattr(gen_out, "beam_indices", None)
        else:
            sequences = gen_out
            scores = None
            beam_indices = None

        trans_scores = None
        if scores:
            try:
                trans_scores = model.compute_transition_scores(
                    sequences,
                    scores,
                    beam_indices=beam_indices,
                    normalize_logits=True,
                )
            except Exception as exc:
                logger.debug("compute_transition_scores unavailable: %s", exc)
                trans_scores = None

        decoded = processor.batch_decode(sequences, skip_special_tokens=True)
        for b_idx, raw_dec in enumerate(decoded):
            cleaned = _clean_trocr_text(raw_dec)
            if trans_scores is not None:
                step_count = int(trans_scores.shape[1])
                start_idx = max(0, int(sequences.shape[1]) - step_count)
                seq_slice = sequences[b_idx, start_idx:].detach().cpu().tolist()
                lp_slice = trans_scores[b_idx].detach().cpu().tolist()
                mean_pct, word_confs = _extract_word_confidences(
                    tokenizer, seq_slice, lp_slice, cleaned, skip_ids
                )
            else:
                mean_pct = 0.0
                word_confs = [0.0] * len(cleaned.split())
            outputs_list.append((cleaned, mean_pct, word_confs))
    return outputs_list


def _decode_trocr_crops(processor, model, device, crops: list[Image.Image], batch_size: int) -> list[str]:
    """Decode cropped text lines with TrOCR, returning text strings."""
    return [t for t, _, _ in _decode_trocr_crops_with_scores(processor, model, device, crops, batch_size)]


_ORIGINAL_DECODE_TROCR_CROPS = _decode_trocr_crops


def _norm_tok(token: str) -> str:
    return re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", token or "").lower()


def _paddle_word_confs(rec: dict, p_words: list[str]) -> list[float]:
    """Derive per-word Paddle confidence from segment records when available."""
    default_conf = float(rec.get("conf", 0.0))
    segs = rec.get("segments")
    if not segs:
        return [default_conf] * len(p_words)
    seg_confs: list[float] = []
    for s in segs:
        s_words = str(s.get("text", "")).split()
        s_conf = float(s.get("conf", default_conf))
        seg_confs.extend([s_conf] * max(1, len(s_words)))
    if len(seg_confs) == len(p_words):
        return seg_confs
    return [default_conf] * len(p_words)


def merge_paddle_and_trocr_line(
    paddle_text: str,
    paddle_conf: float,
    trocr_text: str,
    trocr_conf: float | None = None,
    paddle_word_confs: list[float] | None = None,
    trocr_word_confs: list[float] | None = None,
    min_len_ratio: float = 0.6,
    max_len_ratio: float = 1.6,
    low_conf_threshold: float = 65.0,
) -> dict:
    """Align PaddleOCR and TrOCR readings word-by-word without frequency bias, honoring legal lexicon & conf."""
    p_clean = (paddle_text or "").strip()
    t_clean = (trocr_text or "").strip()
    p_words = p_clean.split()
    t_words = t_clean.split()

    p_confs = (
        list(paddle_word_confs)
        if paddle_word_confs and len(paddle_word_confs) == len(p_words)
        else [float(paddle_conf)] * len(p_words)
    )

    def _keep_paddle(reason: str) -> dict:
        flagged: list[str] = []
        for w, wc in zip(p_words, p_confs):
            core = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w)
            if len(core) >= 3 and core.isalpha() and not core.isupper() and not is_known_word(core) and wc < low_conf_threshold:
                flagged.append(w)
        mean_c = (sum(p_confs) / len(p_confs)) if p_confs else float(paddle_conf)
        return {
            "text": p_clean,
            "line_conf_pct": round(mean_c, 2),
            "word_confs": [round(c, 2) for c in p_confs],
            "agreed_slots": 0,
            "total_slots": max(1, len(p_words)),
            "word_agreement_ratio": 0.0,
            "flagged_words": flagged,
            "corrections": [],
            "changed": False,
            "rejected_reason": reason,
        }

    if not t_clean or _has_phrase_repeat_loop(t_clean):
        return _keep_paddle("empty_or_loop")

    if len(t_clean) >= 20 and _gibberish_multiplier(t_clean) < 0.70 and _gibberish_multiplier(p_clean) >= 0.75:
        return _keep_paddle("trocr_gibberish")

    # Length-ratio guard (0.6 - 1.6) prevents truncations or hallucinated expansions
    if len(p_clean) >= 5:
        ratio = len(t_clean) / len(p_clean)
        if ratio < min_len_ratio or ratio > max_len_ratio:
            return _keep_paddle(f"length_ratio_guard:{ratio:.2f}")

    if not p_words:
        mean_t = float(trocr_conf) if trocr_conf is not None else 0.0
        t_confs = (
            list(trocr_word_confs)
            if trocr_word_confs and len(trocr_word_confs) == len(t_words)
            else [mean_t] * len(t_words)
        )
        return {
            "text": t_clean,
            "line_conf_pct": round(mean_t, 2),
            "word_confs": t_confs,
            "agreed_slots": 0,
            "total_slots": max(1, len(t_words)),
            "word_agreement_ratio": 0.0,
            "flagged_words": [],
            "corrections": [],
            "changed": bool(t_clean),
            "rejected_reason": None,
        }

    has_real_trocr_scores = trocr_conf is not None and (
        (trocr_word_confs is not None and any(c > 0.0 for c in trocr_word_confs)) or trocr_conf > 0.0
    )
    if trocr_word_confs and len(trocr_word_confs) == len(t_words):
        t_confs: list[float | None] = [float(c) for c in trocr_word_confs]
    elif trocr_conf is not None:
        t_confs = [float(trocr_conf)] * len(t_words)
    else:
        t_confs = [None] * len(t_words)

    p_norm = [_norm_tok(w) for w in p_words]
    t_norm = [_norm_tok(w) for w in t_words]

    matcher = difflib.SequenceMatcher(None, p_norm, t_norm)
    chosen_words: list[str] = []
    chosen_confs: list[float] = []
    flagged_words: list[str] = []
    corrections: list[dict] = []
    agreed_slots = 0
    total_slots = 0

    def _effective_trocr_conf(tc_val: float | None, p_word: str, t_word: str) -> float:
        if tc_val is not None:
            return float(tc_val)
        # Fallback only when mocked without logits: preserve dictionary/legal distinctions
        if is_legal_word(t_word) or (is_known_word(t_word) and not is_known_word(p_word)):
            return 76.0
        return 55.0

    def _record_chosen(word: str, conf_val: float, orig_p: str | None = None, reason: str | None = None):
        chosen_words.append(word)
        chosen_confs.append(float(conf_val))
        core = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", word)
        if (
            len(core) >= 3
            and core.isalpha()
            and not core.isupper()
            and not is_known_word(core)
            and conf_val < low_conf_threshold
        ):
            flagged_words.append(word)
        if orig_p is not None and word != orig_p and reason:
            corrections.append(
                {
                    "original": orig_p,
                    "new": word,
                    "reason": reason,
                    "score": round(float(conf_val), 2),
                }
            )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for pk, tk in zip(range(i1, i2), range(j1, j2)):
                pw, pc = p_words[pk], p_confs[pk]
                tw, tc_raw = t_words[tk], t_confs[tk]
                tc = float(tc_raw) if tc_raw is not None else pc
                pick = pw if any(ch.isdigit() for ch in pw) else (tw if tc > pc + 3.0 else pw)
                agree_c = min(99.0, max(pc, tc) + 4.0) if has_real_trocr_scores else min(99.0, pc + 4.0)
                _record_chosen(pick, agree_c)
                agreed_slots += 1
                total_slots += 1
        elif tag == "replace":
            p_sub = p_words[i1:i2]
            pc_sub = p_confs[i1:i2]
            t_sub = t_words[j1:j2]
            tc_sub = t_confs[j1:j2]
            if len(p_sub) == len(t_sub):
                for pw, pc, tw, tc_raw in zip(p_sub, pc_sub, t_sub, tc_sub):
                    total_slots += 1
                    tc = _effective_trocr_conf(tc_raw, pw, tw)
                    pn, tn = _norm_tok(pw), _norm_tok(tw)
                    sim = fuzz.ratio(pn, tn) if (pn or tn) else 0.0
                    p_legal, t_legal = is_legal_word(pw), is_legal_word(tw)
                    p_known, t_known = is_known_word(pw), is_known_word(tw)

                    # Numeric/ID tokens stay strictly with higher confidence
                    if any(c.isdigit() for c in pw) or any(c.isdigit() for c in tw):
                        if tc > pc:
                            _record_chosen(tw, tc, orig_p=pw, reason="higher_confidence_numeric")
                        else:
                            _record_chosen(pw, pc)
                        continue

                    # Rule: preserve legal lexicon words (prevent "Part"->"Plant", "title"->"little", "discrimination"->"discussing")
                    if p_legal != t_legal:
                        if p_legal and (not t_known or sim >= 35.0 or pc >= 40.0):
                            _record_chosen(pw, pc)
                            continue
                        if t_legal and (not p_known or sim >= 35.0 or tc >= 40.0):
                            _record_chosen(tw, tc, orig_p=pw, reason="legal_lexicon_match")
                            continue

                    # Rule: valid dictionary word vs unknown OCR garble (unless overwhelmingly lower confidence)
                    if t_known and not p_known and (tc + 15.0 >= pc or tc >= 45.0):
                        _record_chosen(tw, tc, orig_p=pw, reason="trocr_known_word_rescue")
                    elif p_known and not t_known and (pc + 15.0 >= tc or pc >= 45.0):
                        _record_chosen(pw, pc)
                    elif tc > pc:
                        _record_chosen(tw, tc, orig_p=pw, reason="trocr_higher_token_prob")
                    else:
                        _record_chosen(pw, pc)
            else:
                # Span mismatch (e.g., split/merged words like "teri kris" <-> "territory")
                span_slots = max(len(p_sub), len(t_sub))
                total_slots += span_slots
                p_legal_cnt = sum(1 for w in p_sub if is_legal_word(w))
                t_legal_cnt = sum(1 for w in t_sub if is_legal_word(w))
                p_known_cnt = sum(1 for w in p_sub if is_known_word(w))
                t_known_cnt = sum(1 for w in t_sub if is_known_word(w))
                mean_pc = sum(pc_sub) / max(1, len(pc_sub))
                t_eff_list = [_effective_trocr_conf(tc, " ".join(p_sub), tw) for tc, tw in zip(tc_sub, t_sub)]
                mean_tc = sum(t_eff_list) / max(1, len(t_eff_list))
                joined_sim = fuzz.ratio("".join(_norm_tok(w) for w in p_sub), "".join(_norm_tok(w) for w in t_sub))

                pick_trocr = False
                reason = ""
                if t_legal_cnt > p_legal_cnt and (joined_sim >= 50.0 or mean_tc >= 45.0):
                    pick_trocr = True
                    reason = "legal_lexicon_span"
                elif p_legal_cnt > t_legal_cnt and (joined_sim >= 50.0 or mean_pc >= 45.0):
                    pick_trocr = False
                elif t_known_cnt > p_known_cnt and joined_sim >= 60.0 and mean_tc + 10.0 >= mean_pc:
                    pick_trocr = True
                    reason = "trocr_merged_known_span"
                elif mean_tc > mean_pc + 4.0:
                    pick_trocr = True
                    reason = "trocr_higher_span_prob"

                if pick_trocr:
                    orig_str = " ".join(p_sub)
                    for idx_t, (tw, tc_val) in enumerate(zip(t_sub, t_eff_list)):
                        _record_chosen(
                            tw,
                            tc_val,
                            orig_p=orig_str if idx_t == 0 else None,
                            reason=reason if idx_t == 0 else None,
                        )
                else:
                    for pw, pc in zip(p_sub, pc_sub):
                        _record_chosen(pw, pc)
        elif tag == "delete":
            for pw, pc in zip(p_words[i1:i2], p_confs[i1:i2]):
                total_slots += 1
                core = _norm_tok(pw)
                if len(core) <= 1 and not core.isdigit() and pc < 55.0:
                    continue
                _record_chosen(pw, pc)
        elif tag == "insert":
            for tw, tc_raw in zip(t_words[j1:j2], t_confs[j1:j2]):
                total_slots += 1
                tc = _effective_trocr_conf(tc_raw, "", tw)
                core = _norm_tok(tw)
                if (len(core) >= 2 or core.isdigit()) and (is_legal_word(tw) or is_known_word(tw) or tc >= 55.0):
                    _record_chosen(tw, tc, orig_p="", reason="trocr_inserted_word")

    merged_text = " ".join(chosen_words).strip()
    if not merged_text:
        return _keep_paddle("merged_empty")

    mean_conf = (sum(chosen_confs) / len(chosen_confs)) if chosen_confs else float(paddle_conf)
    agreement_ratio = agreed_slots / max(1, total_slots)
    return {
        "text": merged_text,
        "line_conf_pct": round(mean_conf, 2),
        "word_confs": [round(c, 2) for c in chosen_confs],
        "agreed_slots": agreed_slots,
        "total_slots": max(1, total_slots),
        "word_agreement_ratio": round(agreement_ratio, 4),
        "flagged_words": flagged_words,
        "corrections": corrections,
        "changed": merged_text != p_clean,
        "rejected_reason": None,
    }


def run_trocr_single_crop(
    image_path: Path,
    lang_hint: str = "en",
    model_name: str | None = None,
    use_fp16: bool | None = None,
) -> OCRResult | None:
    """Run TrOCR Handwritten directly on a single cropped stamp/handwriting box."""
    settings = get_settings()
    if not settings.ENABLE_TROCR_HANDWRITING:
        return None
    if not (lang_hint.lower().startswith("en") or lang_hint == "unknown"):
        return None

    target_model = resolve_trocr_model_name(model_name)
    img_sha1 = compute_image_sha1(image_path)
    cache_key = f"trocr_crop_v2:{target_model}"
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    if model_name is None and use_fp16 is None:
        processor, model, device = _get_trocr_model()
    else:
        processor, model, device = _get_trocr_model(model_name=model_name, use_fp16=use_fp16)
    if processor is None or model is None:
        return None

    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
        if _decode_trocr_crops is not _ORIGINAL_DECODE_TROCR_CROPS:
            texts = _decode_trocr_crops(processor, model, device, [rgb], batch_size=1)
            extracted = texts[0] if texts else ""
            mean_prob = 0.0
            word_confs: list[float] = []
        else:
            scored = _decode_trocr_crops_with_scores(processor, model, device, [rgb], batch_size=1)
            extracted, mean_prob, word_confs = scored[0] if scored else ("", 0.0, [])
    except Exception as exc:
        logger.warning("TrOCR crop inference failed on %s: %s", image_path.name, exc)
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if mean_prob > 0.0:
        q_score, breakdown = score_neural_ocr_quality(extracted, mean_prob)
    else:
        q_score = score_text_quality(extracted, engine_confidence_pct=0.0)
        breakdown = {"kind": "estimated", "formula": "dict_fallback", "mean_token_prob_pct": 0.0}

    res = OCRResult(
        text=extracted,
        accuracy_pct=q_score,
        engine="trocr",
        language="en" if q_score >= 40.0 else "unknown",
        raw_text=extracted,
        engine_confidence_pct=round(mean_prob, 2),
        quality_breakdown=breakdown,
    )
    save_cached_ocr(img_sha1, cache_key, res)
    return res


def run_trocr_cursive_rescue(
    image_path: Path,
    line_boxes: list[dict],
    lang_hint: str = "en",
    model_name: str | None = None,
    use_fp16: bool | None = None,
    num_beams: int | None = None,
    batch_size: int | None = None,
) -> OCRResult | None:
    """Re-read weak/non-dictionary PaddleOCR line crops with TrOCR Handwritten and merge word-by-word."""
    settings = get_settings()
    if not settings.ENABLE_TROCR_HANDWRITING or not line_boxes:
        return None
    if not (lang_hint.lower().startswith("en") or lang_hint == "unknown"):
        return None

    target_model = resolve_trocr_model_name(model_name)
    cache_key = f"trocr_hybrid_v5:{target_model}"
    img_sha1 = compute_image_sha1(image_path)
    cached = get_cached_ocr(img_sha1, cache_key)
    if cached is not None:
        return cached

    bgr = cv2.imread(str(image_path))
    if bgr is None or bgr.size == 0:
        return None
    h_img, w_img = bgr.shape[:2]
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    flat_full = _flatten_paper_gray(gray_full)
    wide_x1s = [
        int(rec.get("x1", 0))
        for rec in line_boxes
        if (int(rec.get("x2", 0)) - int(rec.get("x1", 0))) >= int(w_img * 0.30)
    ]
    para_left = int(np.percentile(wide_x1s, 15)) if len(wide_x1s) >= 3 else None

    weak_indices: list[int] = []
    crop_images: list[Image.Image] = []
    for idx, rec in enumerate(line_boxes):
        p_text = str(rec.get("text", "")).strip()
        p_conf = float(rec.get("conf", 0.0))
        if not p_text:
            continue
        if dictionary_ratio(p_text) >= 0.90 and p_conf >= 82.0:
            continue

        rx1 = int(rec.get("x1", 0))
        ry1 = int(rec.get("y1", 0))
        rx2 = int(rec.get("x2", 0))
        ry2 = int(rec.get("y2", 0))
        line_h = max(12, ry2 - ry1)

        if para_left is not None and (rec.get("is_prose") or (rx2 - rx1) >= int(w_img * 0.24)):
            ym0, ym1 = max(0, ry1 + 3), min(h_img, ry2 - 3)
            if ym1 > ym0:
                if rx1 > para_left + 25:
                    xl0 = max(0, para_left - 8)
                    if rx1 > xl0:
                        band = flat_full[ym0:ym1, xl0:rx1]
                        ink_cols = np.where((band < 185).sum(axis=0) >= 2)[0]
                        if len(ink_cols) >= 8:
                            rx1 = max(0, xl0 + int(ink_cols[0]))
                elif rx1 < para_left - 70 and rx2 > para_left + int(w_img * 0.25):
                    g_end = min(rx2 - 60, para_left + 60)
                    if g_end > rx1 + 24:
                        g_band = flat_full[ym0:ym1, rx1:g_end]
                        has_ink = (g_band < 190).sum(axis=0) >= 1
                        empty_run = 0
                        last_empty_end = None
                        for ci, flag in enumerate(has_ink):
                            if not flag:
                                empty_run += 1
                            else:
                                if empty_run >= 14:
                                    last_empty_end = ci
                                empty_run = 0
                        if last_empty_end is not None:
                            rx1 = rx1 + last_empty_end

        pad_x = max(16, int(0.30 * line_h))
        pad_y = max(12, int(0.24 * line_h))
        x1 = max(0, rx1 - pad_x)
        y1 = max(0, ry1 - pad_y)
        x2 = min(w_img, rx2 + pad_x)
        y2 = min(h_img, ry2 + pad_y)
        if (x2 - x1) < 16 or (y2 - y1) < 10:
            continue

        crop_bgr = bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            continue
        ch, cw = crop_bgr.shape[:2]
        if ch < 64:
            scale = 64.0 / max(1, ch)
            crop_bgr = cv2.resize(
                crop_bgr, (max(1, int(round(cw * scale))), 64), interpolation=cv2.INTER_CUBIC
            )
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        weak_indices.append(idx)
        crop_images.append(Image.fromarray(crop_rgb))

    if not crop_images:
        return None

    if model_name is None and use_fp16 is None:
        processor, model, device = _get_trocr_model()
    else:
        processor, model, device = _get_trocr_model(model_name=model_name, use_fp16=use_fp16)
    if processor is None or model is None:
        return None

    eff_batch = max(1, int(batch_size if batch_size is not None else settings.TROCR_BATCH_SIZE))
    use_legacy_mock = _decode_trocr_crops is not _ORIGINAL_DECODE_TROCR_CROPS

    def _run_decode(b_size: int) -> list[tuple[str, float | None, list[float] | None]]:
        if use_legacy_mock:
            texts = _decode_trocr_crops(processor, model, device, crop_images, b_size)
            return [(t, None, None) for t in texts]
        return _decode_trocr_crops_with_scores(
            processor, model, device, crop_images, b_size, num_beams=num_beams
        )

    try:
        decoded_items = _run_decode(eff_batch)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            decoded_items = _run_decode(1)
        except Exception as exc:
            logger.warning("TrOCR fallback batch=1 failed on %s: %s", image_path.name, exc)
            return None
    except Exception as exc:
        logger.warning("TrOCR batch inference failed on %s: %s", image_path.name, exc)
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trocr_map = dict(zip(weak_indices, decoded_items))
    updated_boxes: list[dict] = []
    raw_paddle_lines: list[str] = []
    merged_lines: list[str] = []
    all_flagged: list[str] = []
    all_corrections: list[dict] = []
    weighted_prob_sum = 0.0
    total_chars = 0
    total_agreed_slots = 0
    total_slots = 0
    rescued_count = 0

    for idx, rec in enumerate(line_boxes):
        p_text = str(rec.get("text", "")).strip()
        p_conf = float(rec.get("conf", 0.0))
        if p_text:
            raw_paddle_lines.append(p_text)

        new_rec = dict(rec)
        if idx in trocr_map:
            t_text, t_conf, t_wconfs = trocr_map[idx]
            p_wconfs = _paddle_word_confs(rec, p_text.split())
            merge_info = merge_paddle_and_trocr_line(
                paddle_text=p_text,
                paddle_conf=p_conf,
                trocr_text=t_text,
                trocr_conf=t_conf,
                paddle_word_confs=p_wconfs,
                trocr_word_confs=t_wconfs,
            )
            chosen_line = merge_info["text"]
            chosen_conf = float(merge_info["line_conf_pct"])
            total_agreed_slots += int(merge_info["agreed_slots"])
            total_slots += int(merge_info["total_slots"])
            all_flagged.extend(merge_info["flagged_words"])
            all_corrections.extend(merge_info["corrections"])
            if merge_info["changed"]:
                rescued_count += 1
            new_rec["text"] = chosen_line
            new_rec["conf"] = round(chosen_conf, 2)
            new_rec["word_confs"] = merge_info["word_confs"]
            new_rec["flagged_words"] = merge_info["flagged_words"]
        else:
            chosen_line = p_text
            chosen_conf = p_conf
            slot_cnt = max(1, len(p_text.split()))
            total_agreed_slots += slot_cnt
            total_slots += slot_cnt

        if chosen_line:
            merged_lines.append(chosen_line)
            weighted_prob_sum += chosen_conf * len(chosen_line)
            total_chars += len(chosen_line)
            updated_boxes.append(new_rec)

    if not merged_lines:
        return None

    full_text = "\n".join(merged_lines).strip()
    raw_paddle_text = "\n".join(raw_paddle_lines).strip() or full_text
    mean_token_prob = (weighted_prob_sum / total_chars) if total_chars > 0 else 0.0
    agreement_pct = 100.0 * (total_agreed_slots / max(1, total_slots))

    quality_score, breakdown = score_neural_ocr_quality(
        full_text,
        mean_token_prob_pct=mean_token_prob,
        engine_agreement_pct=agreement_pct,
        raw_text=raw_paddle_text,
    )
    breakdown["trocr_model"] = target_model

    detected_lang = detect_language(full_text, quality_score=quality_score)
    if detected_lang == "unknown" and quality_score >= 40.0:
        detected_lang = lang_hint

    logger.info(
        "TrOCR (%s) cursive rescue on %s: modified %d/%d lines | token_prob=%.1f%% agree=%.1f%% -> quality(est)=%.2f%%",
        target_model,
        image_path.name,
        rescued_count,
        len(weak_indices),
        mean_token_prob,
        agreement_pct,
        quality_score,
    )

    res = OCRResult(
        text=full_text,
        accuracy_pct=quality_score,
        engine="paddle+trocr" if rescued_count > 0 else "paddleocr",
        language=detected_lang,
        raw_text=raw_paddle_text,
        engine_confidence_pct=round(mean_token_prob, 2),
        line_boxes=updated_boxes,
        flagged_words=list(dict.fromkeys(all_flagged)),
        corrections=all_corrections,
        quality_breakdown=breakdown,
    )
    save_cached_ocr(img_sha1, cache_key, res)
    return res
