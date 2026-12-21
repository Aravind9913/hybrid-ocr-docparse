"""Shared OCR result model, language detection, dictionary quality scoring, and free spelling repair."""

from collections import Counter
from dataclasses import dataclass, field
import importlib.resources
from pathlib import Path
import re
import unicodedata

from langdetect import DetectorFactory, LangDetectException, detect

try:
    from symspellpy import SymSpell, Verbosity
except Exception:  # pragma: no cover - fallback until symspellpy is installed
    SymSpell = None
    Verbosity = None

try:
    from wordfreq import zipf_frequency
except Exception:  # pragma: no cover - fallback if wordfreq is unavailable
    zipf_frequency = None

DetectorFactory.seed = 0

TESSERACT_LANG_MAP = {
    "en": "eng",
    "hi": "hin",
    "mr": "mar",
    "ta": "tam",
    "te": "tel",
    "kn": "kan",
    "ml": "mal",
    "bn": "ben",
    "gu": "guj",
    "pa": "pan",
    "ur": "urd",
    "ar": "ara",
    "fr": "fra",
    "de": "deu",
    "es": "spa",
    "zh-cn": "chi_sim",
    "zh-tw": "chi_tra",
}

PADDLE_LANG_MAP = {
    "en": "en",
    "hi": "hi",
    "mr": "mr",
    "ta": "ta",
    "te": "te",
    "kn": "ka",
    "ar": "ar",
    "ur": "ur",
    "fr": "fr",
    "de": "german",
    "es": "es",
    "zh-cn": "ch",
    "zh-tw": "chinese_cht",
}

_SCRIPT_TO_ISO = {
    "Latin": "en",
    "Devanagari": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Gurmukhi": "pa",
    "Arabic": "ar",
    "CJK": "zh-cn",
}
_VALID_LATIN_LANGS = {"en", "fr", "de", "es", "pt", "it", "nl"}
_SYMSPELL_INSTANCE: "SymSpell | None" = None
_SYMSPELL_LOAD_ATTEMPTED = False
_DICT_WORDS: set[str] | None = None
_LEGAL_WORDS_SET: set[str] | None = None
_LEGAL_WORDS_PATH = Path(__file__).with_name("legal_words.txt")
_TOKEN_EDGE_RE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass
class OCRResult:
    """Standard output returned by every OCR tier."""

    text: str
    accuracy_pct: float
    engine: str
    language: str = "unknown"
    raw_text: str = ""
    engine_confidence_pct: float = 0.0
    line_boxes: list[dict] = field(default_factory=list)
    flagged_words: list[str] = field(default_factory=list)
    corrections: list[dict] = field(default_factory=list)
    layout_meta: dict = field(default_factory=dict)
    quality_breakdown: dict = field(default_factory=dict)


def get_legal_words() -> set[str]:
    """Return cached lowercase legal/domain vocabulary loaded from legal_words.txt."""
    global _LEGAL_WORDS_SET
    if _LEGAL_WORDS_SET is None:
        words: set[str] = set()
        if _LEGAL_WORDS_PATH.exists():
            for line in _LEGAL_WORDS_PATH.read_text(encoding="utf-8").splitlines():
                w = line.strip().lower()
                if w:
                    words.add(w)
        _LEGAL_WORDS_SET = words
    return _LEGAL_WORDS_SET


def is_legal_word(word: str) -> bool:
    """True when an alphabetic token (or its possessive stem) appears in legal_words.txt."""
    clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", (word or "").strip()).lower()
    if not clean:
        return False
    if "'" in clean:
        base, _, suffix = clean.partition("'")
        if suffix in ("s", "d", "t", "ll", "re", "ve", "m") and base:
            clean = base
    return clean in get_legal_words()


def is_known_word(word: str) -> bool:
    """Public check for whether an alphabetic word exists in English or legal dictionaries."""
    clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", (word or "").strip())
    if not clean:
        return False
    _get_symspell()
    return _is_known_word(clean, _DICT_WORDS) or is_legal_word(clean)


def _get_symspell() -> "SymSpell | None":
    """Lazy-load SymSpell with English 82k dictionary, optional bigrams, and legal wordlist."""
    global _SYMSPELL_INSTANCE, _SYMSPELL_LOAD_ATTEMPTED, _DICT_WORDS
    if _SYMSPELL_LOAD_ATTEMPTED:
        return _SYMSPELL_INSTANCE
    _SYMSPELL_LOAD_ATTEMPTED = True

    if SymSpell is None:
        return None

    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    try:
        pkg_files = importlib.resources.files("symspellpy")
        dict_path = pkg_files / "frequency_dictionary_en_82_765.txt"
        sym.load_dictionary(str(dict_path), term_index=0, count_index=1)
        bigram_path = pkg_files / "frequency_bigramdictionary_en_243_342.txt"
        try:
            sym.load_bigram_dictionary(str(bigram_path), term_index=0, count_index=2)
        except Exception:
            pass
    except Exception:
        return None

    if _LEGAL_WORDS_PATH.exists():
        for line in _LEGAL_WORDS_PATH.read_text(encoding="utf-8").splitlines():
            word = line.strip().lower()
            if word:
                current_cnt = sym.words.get(word, 0)
                sym.create_dictionary_entry(word, max(current_cnt, 500_000))

    _DICT_WORDS = set(sym.words.keys())
    _SYMSPELL_INSTANCE = sym
    return _SYMSPELL_INSTANCE


def _is_known_word(word: str, dict_words: set[str] | None) -> bool:
    """Check whether an alphabetic word (optionally possessive) is a valid English/legal word."""
    low = word.lower()
    if "'" in low:
        base, _, suffix = low.partition("'")
        if suffix in ("s", "d", "t", "ll", "re", "ve", "m") and base:
            low = base
    if dict_words is not None:
        return low in dict_words
    if zipf_frequency is not None:
        return zipf_frequency(low, "en") >= 1.5
    return False


def dictionary_ratio(text: str) -> float:
    """Return fraction (0.0-1.0) of alphabetic words matching English + legal dictionaries."""
    tokens = _WORD_TOKEN_RE.findall(text)
    if not tokens:
        return 0.0
    _get_symspell()
    dict_words = _DICT_WORDS
    hits = sum(1 for tok in tokens if _is_known_word(tok, dict_words))
    return hits / len(tokens)


def _preserve_word_casing(orig: str, replacement: str) -> str:
    if not orig or not replacement:
        return replacement
    if orig[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement.lower()


def _ocr_visual_variants(token: str) -> list[str]:
    """Generate likely single-token fixes for cursive/scan character confusions."""
    low = token.lower()
    variants = [low]
    rules = [
        ("rn", "m"),
        ("ri", "n"),
        ("cl", "d"),
        ("vv", "w"),
        ("iu", "u"),
        ("w", "m"),
        ("lh", "th"),
        ("ld", "d"),
        ("hi", "li"),
        ("li", "h"),
        ("iw", "m"),
        ("l", "t"),
        ("c", "e"),
        ("e", "c"),
    ]
    for src, dst in rules:
        if src in low:
            variants.append(low.replace(src, dst))
    if low.startswith("i") and len(low) >= 3:
        variants.append("t" + low[1:])
    if low.startswith("s") and len(low) >= 4:
        variants.append("p" + low[1:])
    if low.startswith("a") and len(low) == 3:
        variants.append("t" + low[1:])
    # Handle merged cursive words starting with 'o' or ending with common endings
    if low.endswith("l") and len(low) >= 4:
        variants.append(low[:-1] + "t")
    return list(dict.fromkeys(v for v in variants if v))


_COMMON_SHORT_GLUE = frozenset(
    {"to", "of", "in", "on", "at", "by", "or", "no", "is", "it", "as", "an", "ai", "ml"}
)


def _segment_glued_caps(sym: "SymSpell", token: str) -> str:
    """Safely segment glued ALL-CAPS words (>=8 chars) only into valid high-frequency words."""
    low = token.lower()
    if len(low) < 8 or _is_known_word(low, _DICT_WORDS):
        return token

    n = len(low)
    dp: list[tuple[float, list[str]] | None] = [None] * (n + 1)
    dp[0] = (0.0, [])
    for i in range(n):
        if dp[i] is None:
            continue
        base_score, words_so_far = dp[i]
        for j in range(i + 2, n + 1):
            piece = low[i:j]
            if len(piece) == 2 and piece not in _COMMON_SHORT_GLUE:
                continue
            zf = zipf_frequency(piece, "en") if zipf_frequency is not None else 0.0
            in_dict = piece in _DICT_WORDS
            if not (in_dict or zf >= 3.2):
                continue
            piece_score = zf if zf > 0 else 4.5
            cand = (
                base_score + (piece_score + 0.45 * len(piece) - 5.2),
                words_so_far + [piece],
            )
            if dp[j] is None or cand[0] > dp[j][0]:
                dp[j] = cand

    if dp[n] is not None and len(dp[n][1]) >= 2:
        pieces = dp[n][1]
        return " ".join(p.upper() for p in pieces)

    # Last-resort repair only for severe >=15-char all-caps banner garbles (e.g. CCRRENTSEMEENPENEORMANCE)
    if len(low) >= 15 and sym is not None:
        try:
            comp = sym.lookup_compound(low, max_edit_distance=2, ignore_non_words=True)
            if comp and comp[0].term.strip():
                pieces = comp[0].term.split()
                if len(pieces) >= 2 and all(
                    len(p) >= 3
                    and (
                        p.lower() in _DICT_WORDS
                        or (zipf_frequency is not None and zipf_frequency(p.lower(), "en") >= 3.6)
                    )
                    for p in pieces
                ):
                    return " ".join(p.upper() for p in pieces)
        except Exception:
            pass
    return token


def _repair_single_token(sym: "SymSpell", token: str) -> str:
    """Repair one noisy OCR token safely without hallucinating 2-word garbage pairs."""
    # Split glued TitleCase+Roman heading tokens (e.g. 'PartIII' -> 'Part III', 'PantI' -> 'Pant I')
    m_rom = re.fullmatch(r"([A-Z][a-z]{2,})(I{1,3}|IV|V)", token)
    if m_rom:
        head_tok, rom_suf = m_rom.group(1), m_rom.group(2)
        if head_tok.lower() in ("pant", "parl", "paat", "part"):
            return f"Part {rom_suf}"
        return f"{_repair_single_token(sym, head_tok)} {rom_suf}"

    low = token.lower()
    if low in sym.words:
        return token
    # Protect 2-letter abbreviations (e.g. 'Sr', 'Mr', 'Dr', 'No', 'Rs', 'St', 'Pt') from edits like Sr->Or
    if len(low) <= 2 and token[0].isupper():
        return token
    # Preserve real pluralized words (e.g. 'Electricals', 'Dependents') whose singular is in dict
    if len(low) >= 6 and low.endswith("s") and low[:-1] in sym.words:
        return token

    verbosity = Verbosity.CLOSEST if Verbosity is not None else 1

    # 1) Exact dictionary hit from visual OCR character-confusion variants (e.g. Ihis->this, conlexl->context)
    is_title_case = len(token) >= 3 and token[0].isupper() and token[1:].islower()
    for var in _ocr_visual_variants(token)[1:]:
        if var in sym.words:
            # For short TitleCase tokens (<=6 chars, e.g. proper names), only accept ultra-common OCR swaps (e.g. Publie->Public)
            if is_title_case and len(low) <= 6 and sym.words.get(var, 0) < 50_000_000:
                continue
            return _preserve_word_casing(token, var)

    # Protect short clean TitleCase proper nouns/abbreviations (e.g. 'Rao', 'Smt', 'Seema', 'Rawal')
    # from fuzzy edits like Rao->Ray or Seema->Seems; longer TitleCase tokens (>=7 chars, e.g.
    # 'Exective'->'Executive') only allow tight distance-1 high-frequency internal edits.
    if is_title_case and len(low) <= 6:
        return token

    # 2) Distance-1/2 single-word lookup across original token and visual variants
    best_term: str | None = None
    best_score: tuple[int, int] | None = None  # (edit_distance, -frequency)
    candidates = _ocr_visual_variants(token)
    for idx, var in enumerate(candidates[:6]):
        penalty = 0 if idx == 0 else 1
        max_ed = 1 if (len(low) <= 4 or is_title_case) else 2
        try:
            suggs = sym.lookup(var, verbosity, max_edit_distance=max_ed)
        except Exception:
            suggs = []
        valid_initials = {c[0] for c in candidates if c}
        for s in suggs:
            if s.term == "a" and len(low) >= 3:
                continue
            # Never replace tokens by dropping/swapping first letter to an unrelated letter (e.g. Pant->Anti, potilial->optical)
            if s.term and s.term[0] not in valid_initials and (s.distance >= 2 or (len(low) >= 4 and token[0].isupper())):
                continue
            if is_title_case and s.term:
                # Protect long proper nouns (e.g. 'Pidugralla') by requiring common target words & preserving end letter
                if int(getattr(s, "count", 0)) < 500_000:
                    continue
                if (len(low) == len(s.term) and low[:-1] == s.term[:-1]) or low[:-1] == s.term or s.term[:-1] == low:
                    continue
            cand_score = (s.distance + penalty, -int(getattr(s, "count", 1)))
            if best_score is None or cand_score < best_score:
                best_score = cand_score
                best_term = s.term
        if best_score is not None and best_score[0] == 0:
            break

    # 3) Split ONLY exact or dist-1 concatenated real high-frequency words (never hallucinate 2-word guesses)
    if (best_term is None or (best_score and best_score[0] >= 2)) and len(low) >= 7 and not is_title_case:
        for cut in range(2, len(low) - 1):
            w1, w2 = low[:cut], low[cut:]
            if sym.words.get(w1, 0) >= 80_000 and sym.words.get(w2, 0) >= 80_000:
                return _preserve_word_casing(token, f"{w1} {w2}")

    if best_term:
        return _preserve_word_casing(token, best_term)
    return token


def _repair_all_caps_word(sym: "SymSpell", token: str) -> str:
    """Segment glued ALL-CAPS headers or repair clear dist-1 typos (e.g. COLLER->COLLAR), protecting names/acronyms."""
    segmented = _segment_glued_caps(sym, token)
    if segmented != token:
        return segmented
    low = token.lower()
    # Leave acronyms (<=5 chars), known words, and plural nouns untouched
    if len(low) < 6 or low in sym.words or (low.endswith("s") and low[:-1] in sym.words):
        return token
    verbosity = Verbosity.CLOSEST if Verbosity is not None else 1
    try:
        suggs = sym.lookup(low, verbosity, max_edit_distance=1)
    except Exception:
        return token
    best_term: str | None = None
    best_cnt = 0
    for s in suggs:
        if not s.term or s.term[0] != low[0]:
            continue
        cnt = int(getattr(s, "count", 0))
        if cnt >= 2_000_000 and cnt > best_cnt:
            best_cnt = cnt
            best_term = s.term
    return best_term.upper() if best_term else token


def repair_line_with_log(line: str) -> tuple[str, list[dict]]:
    """Repair noisy OCR words, missing sentence spaces, stray symbols, and glued/typo ALL-CAPS headers."""
    stripped = line.strip()
    if not stripped:
        return line, []

    # Split stray mid-word OCR symbol noise like 'Exective*Registrar' -> 'Exective Registrar'
    work_line = re.sub(r"(?<=[A-Za-z]{2})[*~^`•·](?=[A-Za-z]{2})", " ", line)
    # Restore missing space after sentence period (e.g. 'certificate.Any' -> 'certificate. Any'), preserving URLs/abbrevs
    work_line = re.sub(r"(?<=[a-z]{3})\.(?=[A-Z][a-z]{2})", ". ", work_line)

    sym = _get_symspell()
    if sym is None:
        return work_line, []

    corrections: list[dict] = []
    parts = re.split(r"(\s+)", work_line)
    out_parts: list[str] = []
    for part in parts:
        if not part or part.isspace():
            out_parts.append(part)
            continue

        match = _TOKEN_EDGE_RE.match(part)
        lead, core, trail = match.groups() if match else ("", part, "")
        has_digit = any(ch.isdigit() for ch in core)
        is_all_caps = len(core) >= 2 and core.isupper()
        if not core or not core.isalpha() or len(core) < 2 or has_digit:
            out_parts.append(part)
            continue

        if is_all_caps:
            fixed = _repair_all_caps_word(sym, core)
        else:
            fixed = _repair_single_token(sym, core)
        if fixed != core:
            corrections.append({"original": core, "new": fixed, "reason": "symspell"})
        out_parts.append(f"{lead}{fixed}{trail}")

    repaired = "".join(out_parts)
    if not repaired.strip():
        return work_line, []
    return repaired, corrections


def repair_line(line: str) -> str:
    """Repair noisy OCR words, internal stray punctuation, and glued ALL-CAPS headers safely."""
    repaired, _ = repair_line_with_log(line)
    return repaired


def repair_text_with_log(text: str) -> tuple[str, list[dict]]:
    """Apply conservative line-by-line SymSpell repair across full page text with change logs."""
    if not text or not text.strip():
        return text, []
    out_lines: list[str] = []
    all_corrs: list[dict] = []
    for ln in text.splitlines():
        fixed_ln, corrs = repair_line_with_log(ln)
        out_lines.append(fixed_ln)
        all_corrs.extend(corrs)
    return "\n".join(out_lines), all_corrs


def repair_text(text: str) -> str:
    """Apply conservative line-by-line SymSpell repair across full page text."""
    repaired, _ = repair_text_with_log(text)
    return repaired


def _char_script(ch: str) -> str | None:
    code = ord(ch)
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
        return "Latin"
    if 0x0900 <= code <= 0x097F:
        return "Devanagari"
    if 0x0980 <= code <= 0x09FF:
        return "Bengali"
    if 0x0A00 <= code <= 0x0A7F:
        return "Gurmukhi"
    if 0x0A80 <= code <= 0x0AFF:
        return "Gujarati"
    if 0x0B80 <= code <= 0x0BFF:
        return "Tamil"
    if 0x0C00 <= code <= 0x0C7F:
        return "Telugu"
    if 0x0C80 <= code <= 0x0CFF:
        return "Kannada"
    if 0x0D00 <= code <= 0x0D7F:
        return "Malayalam"
    if (0x0600 <= code <= 0x06FF) or (0x0750 <= code <= 0x077F) or (0x08A0 <= code <= 0x08FF):
        return "Arabic"
    if (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0x3040 <= code <= 0x30FF)
        or (0xAC00 <= code <= 0xD7AF)
    ):
        return "CJK"
    return None


def detect_script(text: str) -> str:
    """Detect dominant Unicode script (Latin, Devanagari, Telugu, Tamil, Arabic, CJK, etc.)."""
    counts: Counter[str] = Counter()
    for ch in text:
        if ch.isspace():
            continue
        sc = _char_script(ch)
        if sc:
            counts[sc] += 1
    total = sum(counts.values())
    if total < 5:
        return "unknown"

    non_latin = [(sc, cnt) for sc, cnt in counts.items() if sc != "Latin" and cnt >= 4]
    if non_latin:
        non_latin.sort(key=lambda item: item[1], reverse=True)
        top_sc, top_cnt = non_latin[0]
        if (top_cnt / total) >= 0.15:
            return top_sc
    return counts.most_common(1)[0][0]


def detect_language(
    text: str, quality_score: float | None = None, min_quality: float = 50.0
) -> str:
    """Detect language using Unicode script detection first; gate langdetect behind quality score."""
    if quality_score is not None and quality_score < min_quality:
        return "unknown"

    cleaned = " ".join(text.split())
    alpha_count = sum(1 for c in cleaned if c.isalpha())
    if len(cleaned) < 20 or alpha_count < 12:
        return "unknown"

    counts: Counter[str] = Counter()
    for ch in cleaned:
        sc = _char_script(ch)
        if sc:
            counts[sc] += 1
    total = sum(counts.values()) or 1
    script = detect_script(cleaned)
    if script == "unknown":
        return "unknown"

    if script in ("Telugu", "Tamil", "Kannada", "Malayalam", "Bengali", "Gujarati", "Gurmukhi"):
        primary = _SCRIPT_TO_ISO[script]
        latin_frac = counts.get("Latin", 0) / total
        if latin_frac >= 0.15 and counts.get("Latin", 0) >= 12:
            return f"{primary}+en"
        return primary

    if script in ("Devanagari", "Arabic", "CJK"):
        default_iso = _SCRIPT_TO_ISO[script]
        allowed = (
            {"hi", "mr"}
            if script == "Devanagari"
            else ({"ar", "ur"} if script == "Arabic" else {"zh-cn", "zh-tw", "ja", "ko"})
        )
        if len(cleaned) >= 60 and alpha_count >= 30:
            try:
                guess = detect(cleaned)
                if guess in allowed:
                    return guess
            except LangDetectException:
                pass
        latin_frac = counts.get("Latin", 0) / total
        if script == "Devanagari" and latin_frac >= 0.15 and counts.get("Latin", 0) >= 12:
            return f"{default_iso}+en"
        return default_iso

    # Latin script: never let langdetect mislabel English docs as hu/tl/it/id/so/ca
    if dictionary_ratio(cleaned) >= 0.45:
        return "en"

    if len(cleaned) < 80 or alpha_count < 40:
        return "unknown"
    try:
        guess = detect(cleaned)
        if guess in _VALID_LATIN_LANGS:
            return guess
        return "en" if dictionary_ratio(cleaned) >= 0.25 else "unknown"
    except LangDetectException:
        return "unknown"


class DocumentLanguageLock:
    """Lock document language after 5 high-quality (>=70) pages and reuse for later tiers."""

    def __init__(self, lock_after_pages: int = 5, min_quality: float = 70.0) -> None:
        self.lock_after_pages = lock_after_pages
        self.min_quality = min_quality
        self._qualified_langs: list[str] = []
        self.locked_language: str | None = None

    def observe(self, text: str, quality_score: float, detected_lang: str) -> str | None:
        """Record a qualified page and lock document language once 5 qualified pages are seen."""
        if self.locked_language is not None:
            return self.locked_language
        if quality_score < self.min_quality or not text.strip():
            return None

        lang = detected_lang
        if not lang or lang == "unknown":
            lang = detect_language(text, quality_score=quality_score, min_quality=self.min_quality)
        if lang and lang != "unknown":
            self._qualified_langs.append(lang)
            if len(self._qualified_langs) >= self.lock_after_pages:
                # Merge bilingual cues if both non-English regional lang and English appear
                counts = Counter(self._qualified_langs)
                top = counts.most_common(1)[0][0]
                non_en = [lg for lg in counts if lg not in ("en", "unknown") and "+" not in lg]
                if top == "en" and non_en:
                    regional = Counter(non_en).most_common(1)[0][0]
                    self.locked_language = f"en+{regional}"
                else:
                    self.locked_language = top
        return self.locked_language


def _gibberish_multiplier(stripped: str) -> float:
    """Return 0.0-1.0 penalty multiplier to catch symbol loops and broken PDF OCR layers."""
    non_space = [c for c in stripped if not c.isspace()]
    if len(non_space) < 4:
        return 0.0

    # 0. Penalize unrequested VLM/LaTeX academic paper hallucinations from GOT-OCR
    if re.search(r"\\(?:text|title|begin|section|frac)\{", stripped) or (
        "the Transformer" in stripped and "regression" in stripped
    ):
        return 0.20

    # 1. Catch repeated symbol/character loops (e.g. "★ ★ ★ ...")
    most_common_count = Counter(non_space).most_common(1)[0][1]
    if len(non_space) > 25 and (most_common_count / len(non_space)) > 0.32:
        return 0.15

    # 2. Catch long repeated consecutive identical words (e.g. "to to to to to")
    tokens = stripped.split()
    if len(tokens) >= 6:
        consecutive_repeats = sum(
            1 for i in range(1, len(tokens)) if tokens[i].lower() == tokens[i - 1].lower()
        )
        if (consecutive_repeats / len(tokens)) > 0.30:
            return 0.35

    # 2b. Catch repeated identical lines/sentences (e.g. numbered LLM loop "9. A person... 10. A person...")
    raw_lines = [
        re.sub(r"^\s*\d+[\.\)]\s*", "", ln).strip().lower()
        for ln in stripped.splitlines()
        if len(ln.strip()) > 20
    ]
    if len(raw_lines) >= 5:
        unique_ratio = len(set(raw_lines)) / len(raw_lines)
        if unique_ratio < 0.55:
            return 0.30

    # 2c. Catch repeated n-word phrases within a single long line
    if len(tokens) >= 24:
        ngrams = [" ".join(tokens[i : i + 4]).lower() for i in range(len(tokens) - 3)]
        top_phrase_count = Counter(ngrams).most_common(1)[0][1]
        if top_phrase_count >= 5 and (top_phrase_count * 4 / len(tokens)) > 0.35:
            return 0.25

    # 3. For Latin/symbol-heavy text (not non-Latin scripts like Devanagari/Telugu), catch broken OCR layers
    script = detect_script(stripped)
    ascii_alnum = sum(1 for c in non_space if c.isascii() and c.isalnum())
    if script in ("Latin", "unknown"):
        d_ratio = dictionary_ratio(stripped)
        if d_ratio >= 0.55:
            return 1.0

        if len(non_space) >= 15 and (ascii_alnum / len(non_space)) < 0.45 and d_ratio < 0.50:
            return 0.30

        # Ignore numbers, initials (G., A.), table pipe separators, and valid grade/roman/section tokens (A+, B+, C, F, I, V, VI, (E))
        non_digit_tokens = [
            t
            for t in tokens
            if not re.fullmatch(r"[\d.,:/\-+%]+|[A-Z]\.|[A-F][+\-]?|[IVX]{1,4}|\([A-Za-z]\)|[|/:\-–—]+", t)
        ]
        if len(non_digit_tokens) >= 5:
            clean_words = sum(
                1 for t in non_digit_tokens if re.fullmatch(r"[(\[\"']?[A-Za-z]{2,}[.,;:?!)\"']?", t)
            )
            clean_word_ratio = clean_words / len(non_digit_tokens)

            tiny_tokens = sum(1 for t in non_digit_tokens if len(t) <= 2)
            tiny_ratio = tiny_tokens / len(non_digit_tokens)

            weird_tokens = sum(
                1
                for t in non_digit_tokens
                if len(t) > 22
                or re.search(r"[A-Za-z][.,;:'\"\\/*&_~`^\-]+[A-Za-z]", t)
                or re.search(r"[.,;*`^~]{2,}", t)
                or re.search(r"[a-z][A-Z][a-z]", t)
            )
            weird_ratio = weird_tokens / len(non_digit_tokens)

            if tiny_ratio > 0.45 or weird_ratio > 0.22 or clean_word_ratio < 0.25:
                return 0.35

    return 1.0


def _score_base_quality(
    stripped: str,
    engine_confidence_pct: float,
    dict_ratio_override: float | None = None,
    gibberish_mult_override: float | None = None,
) -> float:
    """Shared scorer supporting raw text, short valid >=4-char stamps/notes, and repaired text."""
    non_space_raw = [c for c in stripped if not c.isspace()]
    alnum_count = sum(1 for c in stripped if c.isalnum())
    if len(non_space_raw) < 4 or alnum_count < 4:
        return 0.0

    total_chars = len(stripped)
    valid_chars = 0
    replacement_chars = 0

    for ch in stripped:
        if ch == "\ufffd":
            replacement_chars += 1
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N", "Z", "P") or ch in ("\n", "\r", "\t"):
            valid_chars += 1

    valid_ratio = valid_chars / total_chars
    replacement_ratio = replacement_chars / total_chars

    non_space = [c for c in stripped if not c.isspace()]
    script = detect_script(stripped)
    word_tokens = _WORD_TOKEN_RE.findall(stripped)
    is_non_latin_script = script not in ("Latin", "unknown")

    if not is_non_latin_script:
        if dict_ratio_override is not None:
            d_ratio = dict_ratio_override
        elif word_tokens:
            d_ratio = dictionary_ratio(stripped)
        else:
            # Pure numbers/symbols without real words should never score 99% native/engine confidence
            digit_ratio = sum(1 for c in non_space if c.isdigit()) / max(1, len(non_space))
            d_ratio = 0.25 if digit_ratio >= 0.70 else 0.0
        base_score = 0.35 * float(engine_confidence_pct) + 65.0 * d_ratio
    else:
        base_score = float(engine_confidence_pct)

    if replacement_ratio > 0.05 or valid_ratio < 0.70:
        penalty = max(0.15, valid_ratio - replacement_ratio)
        adjusted = base_score * penalty
    else:
        adjusted = base_score

    g_mult = (
        gibberish_mult_override
        if gibberish_mult_override is not None
        else _gibberish_multiplier(stripped)
    )
    adjusted *= g_mult

    alnum_count = sum(1 for c in stripped if c.isalnum())
    if alnum_count < 15:
        # Keep valid >=4-char stamps/short data (e.g. "DRAFT", "INDIA", "PAID 2026") but reject "a a a / 4" noise
        alnum_frac = alnum_count / max(1, len(non_space))
        d_short = dict_ratio_override if dict_ratio_override is not None else (
            dictionary_ratio(stripped) if word_tokens else 0.0
        )
        max_word_len = max((len(w) for w in word_tokens), default=0)
        short_tokens = stripped.split()
        has_single_char_spam = (
            len(short_tokens) >= 3
            and sum(1 for t in short_tokens if len(t) == 1) / len(short_tokens) >= 0.40
        )
        clean_short_stamp = (
            alnum_count >= 4
            and alnum_frac >= 0.70
            and not has_single_char_spam
            and (
                (d_short >= 0.50 and max_word_len >= 4)
                or (float(engine_confidence_pct) >= 82.0 and alnum_frac >= 0.80 and max_word_len >= 4)
            )
        )
        if not clean_short_stamp:
            adjusted = min(adjusted, 40.0)

    return round(max(0.0, min(100.0, adjusted)), 2)


def score_text_quality(text: str, engine_confidence_pct: float) -> float:
    """Compute honest estimated quality_score (0-100) from engine confidence, dictionary_ratio, and gibberish checks."""
    return _score_base_quality(text.strip(), engine_confidence_pct)


def score_neural_ocr_quality(
    text: str,
    mean_token_prob_pct: float,
    engine_agreement_pct: float | None = None,
    raw_text: str | None = None,
) -> tuple[float, dict]:
    """Non-circular quality score for TrOCR/GOT combining mean token probability, cross-engine agreement, and dictionary ratio."""
    stripped = text.strip()
    if not stripped:
        return 0.0, {
            "kind": "estimated",
            "formula": "token_prob+agreement+dict",
            "mean_token_prob_pct": 0.0,
            "engine_agreement_pct": engine_agreement_pct,
            "dictionary_ratio_pct": 0.0,
            "gibberish_multiplier": 0.0,
        }

    d_ratio = dictionary_ratio(stripped)
    dict_pct = 100.0 * d_ratio
    token_prob = max(0.0, min(100.0, float(mean_token_prob_pct)))
    if engine_agreement_pct is not None:
        agree_pct = max(0.0, min(100.0, float(engine_agreement_pct)))
        composite = 0.40 * token_prob + 0.35 * agree_pct + 0.25 * dict_pct
    else:
        agree_pct = None
        composite = 0.65 * token_prob + 0.35 * dict_pct

    g_mult = _gibberish_multiplier(stripped)
    if raw_text and raw_text.strip() != stripped:
        g_mult = min(g_mult, _gibberish_multiplier(raw_text.strip()))
    adjusted = composite * g_mult

    # Apply the same short-text guard against short garbled fragments
    alpha_tokens = _WORD_TOKEN_RE.findall(stripped)
    alnum_count = sum(1 for ch in stripped if ch.isalnum())
    max_word_len = max((len(t) for t in alpha_tokens), default=0)
    if len(alpha_tokens) < 5 or alnum_count < 16:
        non_space = [c for c in stripped if not c.isspace()]
        alnum_frac = (alnum_count / len(non_space)) if non_space else 0.0
        clean_short = (
            alnum_count >= 4
            and alnum_frac >= 0.70
            and ((d_ratio >= 0.50 and max_word_len >= 4) or (token_prob >= 75.0 and alnum_frac >= 0.80 and max_word_len >= 4))
        )
        if not clean_short:
            adjusted = min(adjusted, 40.0)

    final_score = round(max(0.0, min(100.0, adjusted)), 2)
    breakdown = {
        "kind": "estimated",
        "formula": "token_prob+agreement+dict" if agree_pct is not None else "token_prob+dict",
        "mean_token_prob_pct": round(token_prob, 2),
        "engine_agreement_pct": round(agree_pct, 2) if agree_pct is not None else None,
        "dictionary_ratio_pct": round(dict_pct, 2),
        "gibberish_multiplier": round(g_mult, 3),
        "estimated_quality_pct": final_score,
    }
    return final_score, breakdown


def score_repaired_quality(raw_text: str, repaired_text: str, engine_confidence_pct: float) -> float:
    """Re-score after spell repair without letting guessed replacements inflate unreadable text."""
    raw_stripped = raw_text.strip()
    rep_stripped = repaired_text.strip()
    if not raw_stripped or raw_stripped == rep_stripped:
        return _score_base_quality(rep_stripped or raw_stripped, engine_confidence_pct)

    raw_ratio = dictionary_ratio(raw_stripped)
    rep_ratio = dictionary_ratio(rep_stripped)
    # Repaired words earn partial credit (smaller when raw text was heavily garbled)
    credit_weight = 0.20 if raw_ratio < 0.50 else 0.30
    blended_ratio = raw_ratio + credit_weight * max(0.0, rep_ratio - raw_ratio)
    worst_gibberish = min(_gibberish_multiplier(raw_stripped), _gibberish_multiplier(rep_stripped))
    return _score_base_quality(
        rep_stripped,
        engine_confidence_pct,
        dict_ratio_override=blended_ratio,
        gibberish_mult_override=worst_gibberish,
    )


def map_lang_to_tesseract(lang_code: str, available_langs: set[str] | None = None) -> str:
    """Map single or '+' composite ISO code (e.g. 'en+te') to Tesseract language string."""
    parts = [p.strip().lower() for p in lang_code.split("+") if p.strip()]
    mapped: list[str] = []
    for p in parts:
        code = TESSERACT_LANG_MAP.get(p, p if len(p) == 3 else "eng")
        if available_langs is None or code in available_langs:
            if code not in mapped:
                mapped.append(code)
    if not mapped:
        if available_langs is None:
            return "eng"
        return "eng" if "eng" in available_langs else next(iter(available_langs), "eng")
    if len(mapped) == 1 and mapped[0] != "eng":
        if available_langs is None or "eng" in available_langs:
            mapped.append("eng")
    return "+".join(mapped)


def map_lang_to_paddle(lang_code: str) -> str:
    """Map single or '+' composite ISO language code to PaddleOCR language identifier."""
    parts = [p.strip().lower() for p in lang_code.split("+") if p.strip()]
    for p in parts:
        if p != "en" and p in PADDLE_LANG_MAP:
            return PADDLE_LANG_MAP[p]
    for p in parts:
        if p in PADDLE_LANG_MAP:
            return PADDLE_LANG_MAP[p]
    return "en"
