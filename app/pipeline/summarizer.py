"""Zero-API local document summarizer (E5 semantic ranking + verified facts + DistilBART/Ollama)."""

import gc
import json
import logging
import os
from pathlib import Path
import re
import urllib.request

from app.config import get_settings
from app.ocr.quality_check import dictionary_ratio
from app.pipeline.embeddings import embed_passages, embed_query
from app.pipeline.groq_client import groq_chat_completion
from app.pipeline.processor import PageOutput, is_usable_page

logger = logging.getLogger(__name__)

_LOCAL_SUM_TOKENIZER = None
_LOCAL_SUM_MODEL = None
_LOCAL_SUM_MODEL_NAME: str | None = None
_LOCAL_SUM_MODEL_KIND: str | None = None  # "seq2seq" | "causal"
_LOCAL_SUM_DEVICE: str | None = None
_LOCAL_SUM_LOAD_FAILED = False

_LEGAL_SIGNAL_RE = re.compile(
    r"\b(order|ordered|held|judgment|petitioner|respondent|appellant|plaintiff|"
    r"defendant|section|article|act|rule|dismissed|allowed|adjourned|bail|dated|"
    r"coram|hon['’]?ble|learned|hearing|tribunal|decree)\b",
    re.IGNORECASE,
)

_TRANSCRIPT_SIGNAL_RE = re.compile(
    r"\b(university|college|institute|enrollment|enrolment|semester|branch|program|"
    r"programme|sgpa|cgpa|backlog|fail|atkt|pass|award|degree|credit|grade|result|"
    r"remedial|regular|examination|course)\b",
    re.IGNORECASE,
)

_STATUTE_SIGNAL_RE = re.compile(
    r"\b(constitution|preamble|sovereign|republic|fundamental rights|directive principles|"
    r"union of states|citizenship|parliament|president|supreme court|high court|"
    r"article\s+\d+|part\s+[ivx]+|schedule)\b",
    re.IGNORECASE,
)


def release_ocr_vram() -> None:
    """Free GPU memory held by OCR vision models before loading a heavy local LLM."""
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
    try:
        from app.ocr.paddleocr_vl import unload_paddleocr_vl_model

        unload_paddleocr_vl_model()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_local_summary_model() -> None:
    """Release cached local summary weights and GPU VRAM after summarizing."""
    global _LOCAL_SUM_TOKENIZER, _LOCAL_SUM_MODEL, _LOCAL_SUM_MODEL_NAME, _LOCAL_SUM_MODEL_KIND, _LOCAL_SUM_DEVICE
    if _LOCAL_SUM_MODEL is not None or _LOCAL_SUM_TOKENIZER is not None:
        _LOCAL_SUM_MODEL = None
        _LOCAL_SUM_TOKENIZER = None
        _LOCAL_SUM_MODEL_NAME = None
        _LOCAL_SUM_MODEL_KIND = None
        _LOCAL_SUM_DEVICE = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def detect_document_type(pages: list[PageOutput]) -> str:
    """Classify document domain locally so summaries match the real document structure."""
    sample = "\n".join(p.text[:1500] for p in pages[:12] if is_usable_page(p)).lower()
    if not sample.strip():
        return "general_document"

    transcript_hits = sum(
        1
        for kw in (
            "semester grade report",
            "sgpa",
            "cgpa",
            "credit points",
            "credits earned",
            "fail atkt",
            "enrollment",
            "marksheet",
            "backlog",
        )
        if kw in sample
    )
    if transcript_hits >= 3:
        return "academic_transcript"

    statute_hits = sum(
        1
        for kw in (
            "constitution of india",
            "fundamental rights",
            "directive principles",
            "sovereign",
            "democratic republic",
            "union of states",
            "parliament may by law",
            "citizenship at the commencement",
        )
        if kw in sample
    )
    if statute_hits >= 2:
        return "constitution_or_statute"

    court_hits = sum(
        1
        for kw in (
            "petitioner",
            "respondent",
            "writ petition",
            "hon'ble",
            "honourable",
            "coram",
            "plaintiff",
            "defendant",
            "judgment",
            "decree",
            "bail",
        )
        if kw in sample
    )
    if court_hits >= 2:
        return "court_judgment_or_petition"

    return "general_document"


def _doc_prompt_spec(doc_type: str) -> tuple[str, str]:
    """Return (system_instruction, semantic_focus_query) tailored to the document type."""
    if doc_type == "academic_transcript":
        return (
            "Write a short factual academic transcript overview strictly from the provided verified facts. "
            "Do NOT create blank tables or invent values.",
            "university college student name enrollment semester SGPA CGPA backlog fail F ATKT pass final degree",
        )
    if doc_type == "constitution_or_statute":
        return (
            "Write a clear factual overview strictly from the provided constitutional excerpts. "
            "Do NOT add outside article numbers, dates, or call it a court case.",
            "constitution preamble part I II III IV V union states citizenship fundamental rights directive principles president vice president parliament supreme court article",
        )
    if doc_type == "court_judgment_or_petition":
        return (
            "Write a concise factual case summary strictly from the provided court excerpts. Cite [Page N].",
            "court judge petitioner respondent case number facts issues sections act order dismissed allowed dated",
        )
    return (
        "Write a concise factual summary strictly from the provided document excerpts.",
        "overview title entity date amount finding conclusion status",
    )


def _extract_transcript_facts(readable: list[PageOutput]) -> dict:
    """Deterministically extract verified student, failed courses, and GPA facts with [Page N]."""
    student = None
    enrollment = None
    institute = None
    programme = None
    branch = None
    failed_courses: list[tuple[int, str]] = []
    seen_failed: set[str] = set()
    passed_pages: list[int] = []
    award_cgpa: tuple[int, str] | None = None
    prog_cgpa: tuple[int, str] | None = None

    for p in readable:
        lines = [ln.strip() for ln in p.text.splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            low = ln.lower()
            if not institute and "institute" in low and "|" in ln:
                parts = [x.strip() for x in ln.split("|") if x.strip() and "institute" not in x.lower()]
                if parts:
                    institute = parts[-1]
            if not programme and ("program" in low or "programme" in low):
                parts = [x.strip() for x in ln.split("|") if x.strip() and "program" not in x.lower()]
                if parts:
                    programme = parts[-1]
                elif i + 1 < len(lines) and "|" not in lines[i + 1]:
                    programme = lines[i + 1]
            if not branch and "branch" in low and "|" in ln:
                parts = [x.strip() for x in ln.split("|") if x.strip() and "branch" not in x.lower()]
                if parts:
                    branch = parts[-1]
            if ("enrollment" in low or "enrolment" in low) and i + 1 < len(lines):
                nxt = lines[i + 1]
                for offset in (1, 2):
                    if i + offset >= len(lines):
                        break
                    cand = lines[i + offset]
                    m_enr = re.search(r"\b(\d{9,14})\s*\|\s*([A-Z][A-Z\s]{3,40})", cand)
                    if m_enr:
                        if not enrollment or len(m_enr.group(1)) >= len(enrollment):
                            enrollment = m_enr.group(1).strip()
                        if not student:
                            student = " ".join(m_enr.group(2).split())
                        break

            # Detect failed subject rows cleanly
            if re.search(r"\|\s*F\s*(?:\||$)", ln) and not re.search(r"\b(course title|credit|grade|offered|earned)\b", low):
                subj = re.split(r"\|", ln)[0].strip()
                subj = re.sub(r"\s*[-–]\s*THEORY\s*$", "", subj, flags=re.I).strip()
                key = f"{p.page_number}:{subj.lower()}"
                if subj and len(subj) >= 3 and key not in seen_failed:
                    seen_failed.add(key)
                    failed_courses.append((p.page_number, subj))

            if re.search(r"(?:^|\|\s*)PASS\b", ln, re.I) and "fail" not in low:
                if p.page_number not in passed_pages:
                    passed_pages.append(p.page_number)

            m_aw = re.search(r"CGPA\s+for\s+Award\s+of\s+Degree\s*[:\|]?\s*(\d+\.\d+)", ln, re.I)
            if m_aw:
                award_cgpa = (p.page_number, m_aw.group(1))

            if "progressive performance" in low:
                for off in range(1, 6):
                    if i + off < len(lines):
                        nums = re.findall(r"\b(\d\.\d{2})\b", lines[i + off])
                        if nums:
                            prog_cgpa = (p.page_number, nums[-1])
                            break

    return {
        "student": student,
        "enrollment": enrollment,
        "institute": institute,
        "programme": programme,
        "branch": branch,
        "failed_courses": failed_courses,
        "passed_pages": passed_pages,
        "prog_cgpa": prog_cgpa,
        "award_cgpa": award_cgpa,
    }


def _extract_verified_facts(readable: list[PageOutput], doc_type: str) -> list[str]:
    """Build bulleted, strictly OCR-verified key facts with [Page N] citations."""
    avg_q = round(sum(p.accuracy_pct for p in readable) / max(1, len(readable)), 2)
    bullets = [f"**Readable Pages Analyzed:** {len(readable)} (avg estimated quality: {avg_q}%)"]

    if doc_type == "academic_transcript":
        tf = _extract_transcript_facts(readable)
        if tf["student"]:
            enr = f" (Enrollment: `{tf['enrollment']}`)" if tf["enrollment"] else ""
            bullets.append(f"**Student:** {tf['student']}{enr}")
        if tf["institute"]:
            bullets.append(f"**Institute:** {tf['institute']}")
        if tf["programme"] or tf["branch"]:
            prog = tf["programme"] or ""
            br = f" — {tf['branch']}" if tf["branch"] else ""
            bullets.append(f"**Programme:** {prog}{br}".strip())
        if tf["failed_courses"]:
            items = ", ".join(f"{name} `[Page {pg}]`" for pg, name in tf["failed_courses"])
            bullets.append(f"**Failed Subjects Recorded ({len(tf['failed_courses'])}):** {items}")
        if tf["passed_pages"]:
            pg_str = ", ".join(str(x) for x in tf["passed_pages"])
            bullets.append(f"**Pages Marked PASS:** Pages {pg_str}")
        if tf["prog_cgpa"]:
            bullets.append(f"**Progressive CGPA:** {tf['prog_cgpa'][1]} `[Page {tf['prog_cgpa'][0]}]`")
        if tf["award_cgpa"]:
            bullets.append(f"**Final CGPA for Award of Degree:** **{tf['award_cgpa'][1]}** `[Page {tf['award_cgpa'][0]}]`")
        return bullets

    if doc_type == "constitution_or_statute":
        parts_found: list[str] = []
        seen_parts: set[str] = set()
        stamps_found: list[str] = []
        for p in readable:
            for raw_ln in p.text.splitlines():
                ln = raw_ln.strip()
                if re.match(r"^(?:Part\s+[IVX]+|Fundamental Rights|Directive Principles|The Union|Preamble)\b", ln, re.I) or "SOVEREIGN" in ln:
                    label = re.sub(r"[|]+", "", ln).strip()[:70]
                    k = label.lower()
                    if label and k not in seen_parts and len(parts_found) < 10:
                        seen_parts.add(k)
                        parts_found.append(f"{label} `[Page {p.page_number}]`")
                if ln.startswith("[Stamp/Handwriting]"):
                    st_txt = ln.replace("[Stamp/Handwriting]", "").strip()
                    if st_txt and len(stamps_found) < 8:
                        stamps_found.append(f"{st_txt} `[Page {p.page_number}]`")
        if parts_found:
            bullets.append(f"**Key Headings / Sections Detected:** {'; '.join(parts_found)}")
        if stamps_found:
            bullets.append(f"**Detected Stamps / Marks:** {'; '.join(stamps_found)}")
        return bullets

    if doc_type == "court_judgment_or_petition":
        try:
            from app.pipeline.autofill import _rule_based_autofill

            combined = "\n".join(p.text[:2500] for p in readable[:6])
            rf = _rule_based_autofill(combined)
            for k, label in (
                ("court_name", "Court"),
                ("case_number", "Case Number"),
                ("petitioner", "Petitioner"),
                ("respondent", "Respondent"),
                ("order_date", "Order Date"),
            ):
                if rf.get(k):
                    bullets.append(f"**{label}:** {rf[k]}")
            if rf.get("acts_and_sections"):
                bullets.append(f"**Cited Provisions:** {', '.join(rf['acts_and_sections'][:6])}")
        except Exception:
            pass
        return bullets

    # General document: grab top title/header lines from first page
    first_lines = [ln.strip() for ln in readable[0].text.splitlines() if 6 <= len(ln.strip()) <= 90][:3]
    if first_lines:
        bullets.append(f"**Document Opening Lines `[Page {readable[0].page_number}]`:** {' / '.join(first_lines)}")
    return bullets


def _rank_semantic_lines(pages: list[PageOutput], query: str, max_chars: int, doc_type: str = "general_document") -> list[str]:
    """Rank clean informative lines evenly across ALL pages via CPU E5 embeddings."""
    candidates: list[tuple[int, int, str, float]] = []
    seen_norm: set[str] = set()
    seq = 0
    heading_re = re.compile(
        r"^(?:part\s+[ivx]+|chapter\s+[ivx\d]+|\d+\.\s+[A-Z]|article\s+\d+|fundamental rights|directive principles|the union|right to\b)",
        re.IGNORECASE,
    )
    per_page_scan_cap = max(4, min(18, 420 // max(1, len(pages))))
    for p in pages:
        page_added = 0
        for raw_ln in p.text.splitlines():
            ln = raw_ln.strip()
            if len(ln) < 18 or len(ln) > 220:
                continue
            # Filter out noisy OCR garbles (e.g. '6RSR5R3RS', 'Peanut may y law') except pipe-separated grade rows
            if "|" not in ln and not ln.startswith("[") and dictionary_ratio(ln) < 0.72:
                continue
            # Skip raw column header repetitions on transcripts
            if doc_type == "academic_transcript" and re.search(r"\b(offered\s*\|\s*earned|credits\s*\|\s*credits|grade points\s*\|\s*credit points)\b", ln, re.I):
                continue
            norm = re.sub(r"\W+", " ", ln.lower()).strip()
            if len(norm) < 10 or norm in seen_norm:
                continue
            seen_norm.add(norm)
            struct_bonus = 0.0
            if heading_re.search(ln):
                struct_bonus += 0.16
            if _LEGAL_SIGNAL_RE.search(ln) or _STATUTE_SIGNAL_RE.search(ln) or _TRANSCRIPT_SIGNAL_RE.search(ln):
                struct_bonus += 0.06
            if doc_type == "academic_transcript" and re.search(r"\|\s*F\s*\||CGPA|SGPA", ln):
                struct_bonus += 0.15
            if ln.startswith("[Margin:") or ln.startswith("[Stamp/Handwriting]"):
                struct_bonus += 0.03
            candidates.append((p.page_number, seq, ln, struct_bonus))
            seq += 1
            page_added += 1
            if page_added >= per_page_scan_cap:
                break

    if not candidates:
        return []

    scored: list[tuple[float, int, int, str]] = []
    try:
        q_vec = embed_query(query)
        c_vecs = embed_passages([c[2] for c in candidates])
        for (pg, order, ln, struct_bonus), vec in zip(candidates, c_vecs):
            sim = sum(a * b for a, b in zip(q_vec, vec)) + struct_bonus
            scored.append((sim, pg, order, ln))
    except Exception:
        for pg, order, ln, struct_bonus in candidates:
            scored.append((struct_bonus + (0.2 if len(ln) > 25 else 0.0), pg, order, ln))

    # Pick up to 14 highlights spread evenly across pages (max 2 per page)
    max_per_page = 1 if len(pages) >= 12 else 2
    per_page_cap: dict[int, int] = {}
    picked: list[tuple[float, int, int, str]] = []
    for item in sorted(scored, key=lambda x: x[0], reverse=True):
        pg = item[1]
        if per_page_cap.get(pg, 0) >= max_per_page:
            continue
        per_page_cap[pg] = per_page_cap.get(pg, 0) + 1
        picked.append(item)
        if len(picked) >= 14:
            break

    top_k_ordered = sorted(picked, key=lambda x: (x[1], x[2]))
    selected: list[str] = []
    used = 0
    for _, pg, _, ln in top_k_ordered:
        entry = f"[Page {pg}] {ln}"
        if used + len(entry) + 1 > max_chars:
            break
        selected.append(entry)
        used += len(entry) + 1
    return selected


def _clean_prose_for_bart(pages: list[PageOutput], max_chars: int = 3400) -> str:
    """Build clean natural-language prose (high dictionary ratio) for DistilBART compression."""
    clean_lines: list[str] = []
    used = 0
    if len(pages) <= 10:
        sampled = pages
    else:
        step = max(1, len(pages) // 10)
        sampled = pages[::step]
        if pages[-1] not in sampled:
            sampled.append(pages[-1])

    for p in sampled:
        if p.status == "marks" and len(p.text.strip()) < 160:
            continue
        page_buf: list[str] = []
        for raw_ln in p.text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("[Stamp/Handwriting]") or "|" in ln:
                continue
            if ln.startswith("[Margin:") and ln.endswith("]"):
                ln = ln[8:-1].strip()
            ln = re.sub(r"\b(?:PREM|PREN|REM|prem)\b\.?", "", ln).strip()
            alpha = sum(c.isalpha() for c in ln)
            if len(ln) < 22 or alpha < 12:
                continue
            if dictionary_ratio(ln) < 0.85:
                continue
            page_buf.append(ln)
            if sum(len(x) for x in page_buf) >= 380:
                break
        if not page_buf:
            continue
        para = re.sub(r"\s+", " ", " ".join(page_buf)).strip()
        if used + len(para) + 1 > max_chars:
            break
        clean_lines.append(para)
        used += len(para) + 1

    return "\n".join(clean_lines)[:max_chars]


def _build_minimal_digest(pages: list[PageOutput], max_chars: int = 7500, doc_type: str | None = None) -> str:
    """Build a focused digest for Groq/LLM or testing (domain-aware + semantic)."""
    readable = [p for p in pages if is_usable_page(p)]
    if not readable:
        return ""
    dtype = doc_type or detect_document_type(readable)
    facts = _extract_verified_facts(readable, dtype)
    _, focus_query = _doc_prompt_spec(dtype)
    ranked = _rank_semantic_lines(readable, focus_query, max_chars=max(1000, max_chars - 1200))
    return "VERIFIED FACTS:\n" + "\n".join(f"- {b}" for b in facts) + "\n\nKEY EXCERPTS:\n" + "\n".join(ranked)


def _build_batches(pages: list[PageOutput], max_chars: int = 3400) -> list[str]:
    batches: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for p in pages:
        if not is_usable_page(p):
            continue
        entry = f"[Page {p.page_number}]\n{p.text.strip()}\n"
        if current_len + len(entry) > max_chars and current_parts:
            batches.append("\n".join(current_parts))
            current_parts = [entry]
            current_len = len(entry)
        else:
            current_parts.append(entry)
            current_len += len(entry)

    if current_parts:
        batches.append("\n".join(current_parts))
    return batches


def _resolve_local_model_source(model_name: str) -> str:
    """Prefer pre-staged local model folder under HF_HOME/models/ if present."""
    short = model_name.split("/")[-1]
    hf_home = Path(os.environ.get("HF_HOME", r"D:\hf_cache"))
    local_dir = hf_home / "models" / short
    if local_dir.exists() and (local_dir / "config.json").exists():
        return str(local_dir)
    return model_name


def _try_ollama_summarize(system_prompt: str, user_prompt: str, max_tokens: int) -> str | None:
    """Use local Ollama daemon ONLY if already awake & responsive (never spawns/blocks)."""
    settings = get_settings()
    base = (settings.OLLAMA_BASE_URL or "http://127.0.0.1:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=1.2) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        available = [m.get("name", "") for m in tags_data.get("models", []) if m.get("name")]
    except Exception:
        return None

    if not available:
        return None

    chosen = settings.OLLAMA_SUMMARY_MODEL.strip()
    if not chosen:
        for pref in ("llama3.2:latest", "llama3.2", "llama3.1:latest"):
            if pref in available:
                chosen = pref
                break
        if not chosen:
            chosen = available[0]

    payload = json.dumps(
        {
            "model": chosen,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        text = (out.get("message") or {}).get("content", "").strip()
        if text:
            logger.info("Local Ollama summarization completed via %s (0 API calls).", chosen)
            return text
    except Exception as exc:
        logger.warning("Local Ollama summarization failed (%s); falling back to built-in HF model.", exc)
    return None


def _get_local_hf_model():
    """Load local Seq2Seq (DistilBART) or Causal summarizer cleanly inside 4GB VRAM / CPU."""
    global _LOCAL_SUM_TOKENIZER, _LOCAL_SUM_MODEL, _LOCAL_SUM_MODEL_NAME, _LOCAL_SUM_MODEL_KIND, _LOCAL_SUM_DEVICE, _LOCAL_SUM_LOAD_FAILED
    settings = get_settings()
    target = (settings.LOCAL_SUMMARY_MODEL or "sshleifer/distilbart-cnn-12-6").strip()
    resolved = _resolve_local_model_source(target)

    if _LOCAL_SUM_LOAD_FAILED and _LOCAL_SUM_MODEL_NAME == target:
        return None, None, None, None
    if _LOCAL_SUM_MODEL is not None and _LOCAL_SUM_TOKENIZER is not None and _LOCAL_SUM_MODEL_NAME == target:
        return _LOCAL_SUM_TOKENIZER, _LOCAL_SUM_MODEL, _LOCAL_SUM_MODEL_KIND, _LOCAL_SUM_DEVICE

    is_seq2seq = any(k in target.lower() for k in ("bart", "t5", "pegasus", "led-"))
    model_kind = "seq2seq" if is_seq2seq else "causal"

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        if not is_seq2seq:
            release_ocr_vram()

        device = "cpu"
        dtype = torch.float32
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                free_gb = free_bytes / (1024**3)
            except Exception:
                free_gb = 0.0
            need_gb = 1.1 if is_seq2seq else 3.1
            if free_gb < need_gb:
                release_ocr_vram()
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    free_gb = free_bytes / (1024**3)
                except Exception:
                    free_gb = 0.0
            if free_gb >= need_gb:
                device = "cuda"
                dtype = torch.float16

        logger.info("Loading local %s summarizer %s on device=%s dtype=%s...", model_kind, resolved, device, dtype)
        auto_cls = AutoModelForSeq2SeqLM if is_seq2seq else AutoModelForCausalLM
        try:
            tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
            model = auto_cls.from_pretrained(resolved, dtype=dtype, low_cpu_mem_usage=True, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(target)
            model = auto_cls.from_pretrained(target, dtype=dtype, low_cpu_mem_usage=True)

        model = model.to(device).eval()
        _LOCAL_SUM_TOKENIZER = tok
        _LOCAL_SUM_MODEL = model
        _LOCAL_SUM_MODEL_NAME = target
        _LOCAL_SUM_MODEL_KIND = model_kind
        _LOCAL_SUM_DEVICE = device
        _LOCAL_SUM_LOAD_FAILED = False
        return _LOCAL_SUM_TOKENIZER, _LOCAL_SUM_MODEL, _LOCAL_SUM_MODEL_KIND, _LOCAL_SUM_DEVICE
    except Exception as exc:
        logger.warning("Local HF summarizer (%s) unavailable (%s); using semantic extractive summary.", target, exc)
        _LOCAL_SUM_MODEL_NAME = target
        _LOCAL_SUM_LOAD_FAILED = True
        return None, None, None, None


def _run_local_hf_summary(system_prompt: str, user_prompt: str, max_new_tokens: int) -> str | None:
    """Generate abstractive summary using local DistilBART Seq2Seq or Instruct Causal model."""
    tok, model, model_kind, device = _get_local_hf_model()
    if tok is None or model is None:
        return None

    try:
        import torch

        if model_kind == "seq2seq":
            clean_in = " ".join(user_prompt.split())
            if len(clean_in) < 40:
                return None
            inputs = tok(clean_in, return_tensors="pt", truncation=True, max_length=1024).to(device)
            in_words = len(clean_in.split())
            min_len = min(35, max(16, in_words // 4))
            max_len = max(min_len + 24, min(max_new_tokens, 220))
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    num_beams=4,
                    min_length=min_len,
                    max_new_tokens=max_len,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            text = tok.decode(outputs[0], skip_special_tokens=True).strip()
            return re.sub(r"\s+([.,;:])", r"\1", text) or None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"System: {system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=3200).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return tok.decode(gen_tokens, skip_special_tokens=True).strip() or None
    except Exception as exc:
        logger.warning("Local HF summary generation failed (%s).", exc)
        return None


def _summarize_text_locally(system_prompt: str, user_prompt: str, max_tokens: int) -> str | None:
    """Run local Ollama (if awake) else local DistilBART / HF model with 0 API calls."""
    settings = get_settings()
    if not settings.ENABLE_LOCAL_LLM_SUMMARY:
        return None

    ollama_out = _try_ollama_summarize(system_prompt, user_prompt, max_tokens)
    if ollama_out:
        return ollama_out

    return _run_local_hf_summary(system_prompt, user_prompt, max_tokens)


def _format_hybrid_local_summary(
    doc_type: str,
    overview_prose: str | None,
    verified_bullets: list[str],
    semantic_highlights: list[str],
) -> str:
    """Assemble final clean, grounded summary combining neural overview + verified facts + citations."""
    label_map = {
        "academic_transcript": "Academic Transcript / Marksheets",
        "constitution_or_statute": "Constitutional / Statutory Document",
        "court_judgment_or_petition": "Court Judgment / Legal Filing",
        "general_document": "General Scanned / Digital Document",
    }
    heading = label_map.get(doc_type, "Document")
    sections = [f"### Document Summary ({heading} — Local Zero-API)"]

    if overview_prose and overview_prose.strip():
        sections.append(f"#### Executive Overview\n{overview_prose.strip()}")

    if verified_bullets:
        sections.append("#### Verified Key Facts\n" + "\n".join(f"- {b}" for b in verified_bullets))

    if semantic_highlights:
        sections.append(
            "#### Key Grounded Excerpts (Semantic Match)\n"
            + "\n".join(f"- {line}" for line in semantic_highlights[:14])
        )

    return "\n\n".join(sections)


def _summarize_local_pipeline(readable: list[PageOutput], doc_type: str) -> tuple[str, int]:
    """Run local zero-API neural + semantic + verified-facts summarization."""
    settings = get_settings()
    sys_prompt, focus_query = _doc_prompt_spec(doc_type)
    max_toks = max(90, int(settings.LOCAL_SUMMARY_MAX_TOKENS))

    verified_bullets = _extract_verified_facts(readable, doc_type)
    semantic_highlights = _rank_semantic_lines(readable, focus_query, max_chars=2400, doc_type=doc_type)

    # For tabular transcripts, feed clean grammatical sentences so DistilBART produces fluent prose
    if doc_type == "academic_transcript":
        tf = _extract_transcript_facts(readable)
        sent_parts: list[str] = []
        if tf["student"] and tf["institute"]:
            sent_parts.append(
                f"{tf['student']} (Enrollment {tf['enrollment'] or 'N/A'}) completed {tf['programme'] or 'degree studies'} "
                f"in {tf['branch'] or 'engineering'} at {tf['institute']} across {len(readable)} grade report pages."
            )
        if tf["failed_courses"]:
            fc_names = ", ".join(name for _, name in tf["failed_courses"])
            sent_parts.append(
                f"Initially, {len(tf['failed_courses'])} subjects recorded F grades with ATKT backlogs: {fc_names}."
            )
        if tf["passed_pages"]:
            sent_parts.append(f"Subsequent and remedial grade reports show PASS status on {len(tf['passed_pages'])} pages.")
        if tf["award_cgpa"]:
            sent_parts.append(
                f"The final progressive CGPA is {tf['prog_cgpa'][1] if tf['prog_cgpa'] else 'N/A'} "
                f"and the CGPA for Award of Degree is {tf['award_cgpa'][1]}."
            )
        prose_input = " ".join(sent_parts)
    else:
        prose_input = _clean_prose_for_bart(readable, max_chars=3400)

    try:
        overview: str | None = None
        if settings.AI_SUMMARY_MODE.lower() == "full" and doc_type != "academic_transcript" and len(readable) > 10:
            # Split sampled prose into up to 3 chunks and summarize each with DistilBART, then combine
            batches = _build_batches(readable, max_chars=3000)[:4]
            parts: list[str] = []
            for b in batches:
                clean_b = re.sub(r"\[Page \d+\]\s*", "", b)
                clean_b = re.sub(r"\s*\|\s*", " ", clean_b)
                p_out = _summarize_text_locally(sys_prompt, clean_b, max_tokens=min(140, max_toks))
                if p_out:
                    parts.append(p_out)
            if parts:
                overview = _summarize_text_locally(sys_prompt, " ".join(parts), max_tokens=max_toks) or " ".join(parts)
        else:
            if prose_input.strip():
                overview = _summarize_text_locally(sys_prompt, prose_input, max_tokens=max_toks)

        return _format_hybrid_local_summary(doc_type, overview, verified_bullets, semantic_highlights), 0
    finally:
        unload_local_summary_model()


def _summarize_groq_pipeline(readable: list[PageOutput], doc_type: str) -> tuple[str, int]:
    """Optional cloud Groq summarization path (only used when SUMMARY_PROVIDER allows Groq)."""
    settings = get_settings()
    sys_prompt, _ = _doc_prompt_spec(doc_type)

    if settings.AI_SUMMARY_MODE.lower() == "minimal":
        digest = _build_minimal_digest(readable, max_chars=20000, doc_type=doc_type)
        summary = groq_chat_completion(
            temperature=0.1,
            max_tokens=900,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": digest},
            ],
        )
        return summary, 1

    batches = _build_batches(readable, max_chars=20000)
    ai_calls = 0
    partial_summaries: list[str] = []
    for idx, batch_text in enumerate(batches, start=1):
        part = groq_chat_completion(
            temperature=0.1,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Summarize section {idx}/{len(batches)}:\n\n{batch_text}"},
            ],
        )
        ai_calls += 1
        partial_summaries.append(part)

    if len(partial_summaries) == 1:
        return partial_summaries[0], ai_calls

    combined = "\n\n---\n\n".join(f"Section {i}:\n{s}" for i, s in enumerate(partial_summaries, start=1))
    master = groq_chat_completion(
        temperature=0.1,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": combined[:28000]},
        ],
    )
    return master, ai_calls + 1


def summarize_document(pages: list[PageOutput]) -> tuple[str, int]:
    """Create a master summary for Table 1; runs 100% locally with 0 API calls by default."""
    settings = get_settings()
    non_blank = [p for p in pages if is_usable_page(p)]
    min_q = max(settings.MIN_ACCEPT_QUALITY, 45.0)
    high_quality = [p for p in non_blank if p.accuracy_pct >= min_q]
    readable = high_quality if high_quality else non_blank
    if not readable:
        return "No readable text could be extracted from this document.", 0

    doc_type = detect_document_type(readable)
    provider = (settings.SUMMARY_PROVIDER or "local").strip().lower()

    if provider == "local":
        return _summarize_local_pipeline(readable, doc_type)

    if provider == "groq":
        if settings.has_groq_key:
            try:
                return _summarize_groq_pipeline(readable, doc_type)
            except Exception as exc:
                logger.warning("Groq summarization failed, falling back to local pipeline: %s", exc)
        return _summarize_local_pipeline(readable, doc_type)

    # provider == "auto": run local pipeline first (0 API calls)
    return _summarize_local_pipeline(readable, doc_type)
