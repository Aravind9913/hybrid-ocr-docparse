"""Task 6: Optional CPU MaskedLM context-aware candidate re-ranker for low-confidence OCR words."""

from collections.abc import Callable
import logging
import math
import re

from rapidfuzz import fuzz

from app.config import get_settings
from app.ocr.quality_check import (
    _get_symspell,
    _ocr_visual_variants,
    _preserve_word_casing,
    is_known_word,
    is_legal_word,
)

logger = logging.getLogger(__name__)

try:
    from symspellpy import Verbosity
except ImportError:
    Verbosity = None

_MLM_TOKENIZER = None
_MLM_MODEL = None
_MLM_MODEL_NAME: str | None = None
_MLM_LOAD_FAILED = False

_TOKEN_SPLIT_RE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")
_TAG_LINE_RE = re.compile(r"^\s*(?:\[(?:Margin:|Stamp/Handwriting\])|\([a-z0-9]{1,3}\)\s*$)", re.IGNORECASE)


def _get_cpu_masked_lm(model_name: str | None = None):
    """Lazy-load optional local MaskedLM strictly on CPU (never uses GPU VRAM)."""
    global _MLM_TOKENIZER, _MLM_MODEL, _MLM_MODEL_NAME, _MLM_LOAD_FAILED
    target = (model_name or get_settings().MASKED_LM_MODEL or "distilbert-base-uncased").strip()
    if _MLM_LOAD_FAILED and _MLM_MODEL_NAME == target:
        return None, None
    if _MLM_MODEL is not None and _MLM_MODEL_NAME == target and _MLM_TOKENIZER is not None:
        return _MLM_TOKENIZER, _MLM_MODEL

    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        logger.info("Loading CPU MaskedLM context corrector (%s)...", target)
        _MLM_TOKENIZER = AutoTokenizer.from_pretrained(target)
        _MLM_MODEL = AutoModelForMaskedLM.from_pretrained(target).to("cpu")
        _MLM_MODEL.eval()
        _MLM_MODEL_NAME = target
        _MLM_LOAD_FAILED = False
        return _MLM_TOKENIZER, _MLM_MODEL
    except Exception as exc:
        logger.warning("CPU MaskedLM (%s) unavailable; skipping context re-rank (%s)", target, exc)
        _MLM_MODEL_NAME = target
        _MLM_LOAD_FAILED = True
        return None, None


def _mlm_score_candidates(
    tokenizer,
    model,
    left_words: list[str],
    right_words: list[str],
    candidates: list[str],
) -> dict[str, float]:
    """Score candidate words at [MASK] position via CPU MaskedLM log-probabilities."""
    import torch

    mask_tok = getattr(tokenizer, "mask_token", "[MASK]") or "[MASK]"
    masked_sentence = " ".join(left_words[-10:] + [mask_tok] + right_words[:10])
    encoded = tokenizer(masked_sentence, return_tensors="pt", truncation=True, max_length=128)
    input_ids = encoded["input_ids"]
    mask_positions = (input_ids == tokenizer.mask_token_id).nonzero(as_tuple=False)
    if mask_positions.numel() == 0:
        return {}
    mask_pos = int(mask_positions[0, 1])

    with torch.inference_mode():
        logits = model(**encoded).logits[0, mask_pos]
        log_probs = torch.log_softmax(logits, dim=-1)

    scores: dict[str, float] = {}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for cand in candidates:
        sub_ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(sub_ids) == 1 and sub_ids[0] != unk_id:
            scores[cand] = float(log_probs[sub_ids[0]].item())
        elif sub_ids:
            # Multi-subword token: average first subword prob softly
            scores[cand] = float(log_probs[sub_ids[0]].item()) - 1.5
    return scores


def generate_word_candidates(word: str, other_engine_word: str | None = None) -> list[str]:
    """Collect correction candidates from SymSpell <=2, visual OCR variants, and another OCR engine."""
    low = word.lower()
    sym = _get_symspell()
    cands: list[str] = [low]

    for var in _ocr_visual_variants(word):
        if var and (var == low or is_known_word(var) or is_legal_word(var)):
            cands.append(var)

    if sym is not None and Verbosity is not None:
        try:
            suggestions = sym.lookup(
                low, Verbosity.CLOSEST, max_edit_distance=2, include_unknown=False
            )
            for sug in suggestions[:6]:
                cands.append(sug.term.lower())
        except Exception:
            pass

    if other_engine_word:
        alt_clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", other_engine_word).lower()
        if alt_clean and (is_known_word(alt_clean) or is_legal_word(alt_clean)):
            cands.append(alt_clean)

    # Deduplicate preserving order
    return list(dict.fromkeys(c for c in cands if c and len(c) >= 2))


def _is_protected_token(raw_tok: str, core: str) -> bool:
    """Protect numbers, clause markers, capitalized names, ALL-CAPS words, and legal lexicon words."""
    if not core or not core.isalpha() or len(core) < 3:
        return True
    if any(ch.isdigit() for ch in raw_tok):
        return True
    # Protect all capitalized names/headings/acronyms and legal vocabulary
    if core[0].isupper() or core.isupper():
        return True
    if is_legal_word(core):
        return True
    return False


def correct_text_in_context(
    text: str,
    *,
    word_confs: list[float] | None = None,
    other_engine_text: str | None = None,
    low_conf_threshold: float = 68.0,
    enable_mlm: bool | None = None,
    mlm_scorer: Callable[[list[str], list[str], list[str]], dict[str, float]] | None = None,
) -> dict:
    """Re-rank candidates for low-confidence lowercase non-lexicon words using CPU MaskedLM context.

    Returns dict: ``text``, ``corrections`` (list of {original, new, reason, score}), ``changed`` (bool).
    """
    settings = get_settings()
    use_mlm = settings.ENABLE_MASKED_LM_CORRECTION if enable_mlm is None else bool(enable_mlm)
    if not text.strip():
        return {"text": text, "corrections": [], "changed": False}
    if not use_mlm and mlm_scorer is None:
        return {"text": text, "corrections": [], "changed": False}

    scorer = mlm_scorer
    if scorer is None:
        tokenizer, model = _get_cpu_masked_lm()
        if tokenizer is None or model is None:
            return {"text": text, "corrections": [], "changed": False}

        def _default_scorer(left_w: list[str], right_w: list[str], cands: list[str]) -> dict[str, float]:
            return _mlm_score_candidates(tokenizer, model, left_w, right_w, cands)

        scorer = _default_scorer

    other_words = other_engine_text.split() if other_engine_text else []
    lines = text.splitlines()
    new_lines: list[str] = []
    corrections: list[dict] = []
    global_word_idx = 0

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("[Stamp/Handwriting]"):
            new_lines.append(line)
            global_word_idx += len(stripped.split())
            continue

        prefix_tag = ""
        suffix_tag = ""
        work_line = line
        if stripped.startswith("[Margin:") and stripped.endswith("]"):
            prefix_tag = "[Margin: "
            suffix_tag = "]"
            work_line = stripped[8:-1].strip()

        toks = work_line.split()
        out_toks: list[str] = []
        for idx_t, tok in enumerate(toks):
            m = _TOKEN_SPLIT_RE.match(tok)
            lead, core, trail = (m.group(1), m.group(2), m.group(3)) if m else ("", tok, "")
            w_conf = (
                float(word_confs[global_word_idx])
                if word_confs and global_word_idx < len(word_confs)
                else (45.0 if (core and core.isalpha() and not is_known_word(core)) else 85.0)
            )
            alt_w = other_words[global_word_idx] if global_word_idx < len(other_words) else None
            global_word_idx += 1

            # Only touch low-confidence non-protected words
            if _is_protected_token(tok, core) or (w_conf >= low_conf_threshold and is_known_word(core)):
                out_toks.append(tok)
                continue

            cands = generate_word_candidates(core, other_engine_word=alt_w)
            valid_cands = [
                c for c in cands if c == core.lower() or is_known_word(c) or is_legal_word(c)
            ]
            if len(valid_cands) <= 1:
                out_toks.append(tok)
                continue

            left_ctx = [re.sub(r"[^A-Za-z0-9.,;:]+", "", w) for w in out_toks]
            right_ctx = [re.sub(r"[^A-Za-z0-9.,;:]+", "", w) for w in toks[idx_t + 1 :]]
            mlm_scores = scorer(left_ctx, right_ctx, valid_cands)
            if not mlm_scores:
                out_toks.append(tok)
                continue

            orig_low = core.lower()
            orig_mlm = mlm_scores.get(orig_low, -18.0)

            def _combined(cand: str) -> float:
                logp = mlm_scores.get(cand, -20.0)
                sim_bonus = (fuzz.ratio(orig_low, cand) / 100.0) * 2.0
                lex_bonus = 0.8 if is_legal_word(cand) else (0.3 if is_known_word(cand) else -1.5)
                return logp + sim_bonus + lex_bonus

            ranked = sorted(valid_cands, key=_combined, reverse=True)
            best_cand = ranked[0]
            best_score = _combined(best_cand)
            orig_score = _combined(orig_low)

            # Require meaningful margin before overriding a word
            if best_cand != orig_low and (best_score - orig_score >= 1.2 or not is_known_word(orig_low)) and best_cand in mlm_scores:
                final_core = _preserve_word_casing(core, best_cand)
                out_toks.append(f"{lead}{final_core}{trail}")
                prob_est = round(min(99.0, max(5.0, 100.0 * math.exp(max(-6.0, min(0.0, mlm_scores[best_cand]))))), 2)
                corrections.append(
                    {
                        "original": core,
                        "new": final_core,
                        "reason": "context_masked_lm",
                        "score": prob_est,
                    }
                )
            else:
                out_toks.append(tok)

        rebuilt = f"{prefix_tag}{' '.join(out_toks)}{suffix_tag}" if prefix_tag else " ".join(out_toks)
        new_lines.append(rebuilt)

    out_text = "\n".join(new_lines)
    return {
        "text": out_text,
        "corrections": corrections,
        "changed": out_text != text,
    }
