"""Smart query router with separate chat pgvector memory, semantic cache, and hybrid retrieval."""

import logging
import re
from typing import Any, Literal
import uuid

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import DocumentAllText
from app.db.repository import (
    get_all_pages_by_doc_id,
    get_cached_chat_reply,
    get_or_create_chat_session,
    get_recent_chat_messages,
    get_summary_by_doc_id,
    save_chat_turn,
    search_all_text_by_vector,
    search_chat_messages_by_vector,
    search_summaries_by_vector,
)
from app.pipeline.embeddings import embed_passage, embed_query, reassemble_page_chunks
from app.pipeline.groq_client import groq_chat_completion

logger = logging.getLogger(__name__)

SUMMARY_KEYWORDS = (
    "about this document",
    "about this pdf",
    "about the document",
    "about the pdf",
    "tell me about",
    "what is this document",
    "what is this pdf",
    "what is the document",
    "what is the pdf",
    "summary",
    "summarize",
    "summarise",
    "overview",
    "brief",
    "gist",
    "tldr",
)

ALL_TEXT_FORCE_KEYWORDS = (
    "all info",
    "all information",
    "full text",
    "entire document",
    "every page",
    "all pages",
)

_AGGREGATE_QUERY_RE = re.compile(
    r"\b(how many|count|total|number of|list all|list every|all the|every|"
    r"which subjects?|which semesters?|across all|throughout|"
    r"backlogs?|fail(?:ed|s|ure)?|pass(?:ed)?|remedial|supply)\b",
    re.IGNORECASE,
)

_QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "did",
        "does",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "many",
        "much",
        "has",
        "have",
        "had",
        "this",
        "that",
        "with",
        "from",
        "into",
        "about",
        "all",
        "total",
    }
)


def is_aggregate_query(question: str) -> bool:
    """Return True when the question counts, lists, or aggregates facts across pages."""
    q_lower = question.lower().strip()
    return any(k in q_lower for k in ALL_TEXT_FORCE_KEYWORDS) or bool(
        _AGGREGATE_QUERY_RE.search(q_lower)
    )


def _chunk_has_usable_text(full_text: str) -> bool:
    """Exclude blank/unreadable-mark placeholder chunks from RAG retrieval and synthesis."""
    if not full_text or not full_text.strip():
        return False
    stripped = full_text.strip()
    if stripped == "[Blank Page]":
        return False
    useful = [
        ln.strip()
        for ln in stripped.splitlines()
        if ln.strip() and not (ln.strip().startswith("[Mark detected") and "unreadable" in ln)
    ]
    return bool(useful)


def _get_usable_doc_chunks(db: Session, doc_id: uuid.UUID) -> list[DocumentAllText]:
    """Load non-blank, reviewed, readable chunks for a document in reading order."""
    return [
        c
        for c in get_all_pages_by_doc_id(db, doc_id)
        if _chunk_has_usable_text(c.full_text)
        and c.ocr_engine_used not in ("blank", "no_text")
        and not str(c.ocr_engine_used).endswith(":needs_review")
    ]


def _extract_query_terms(question: str) -> list[str]:
    """Extract normalized meaningful query tokens and simple stems for keyword matching."""
    raw = [t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", question)]
    terms: list[str] = []
    for tok in raw:
        if tok in _QUERY_STOPWORDS:
            continue
        if tok not in terms:
            terms.append(tok)
        for suffix in ("ed", "es", "s"):
            if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
                stem = tok[: -len(suffix)]
                if stem not in _QUERY_STOPWORDS and stem not in terms:
                    terms.append(stem)
    return terms


def _merge_and_rerank_chunks(
    question: str,
    vector_chunks: list[DocumentAllText],
    all_doc_chunks: list[DocumentAllText] | None,
    keep_k: int,
    max_chars: int = 17500,
) -> list[DocumentAllText]:
    """Combine vector rank with document-wide exact keyword scan, pack within char budget, and sort by page."""
    terms = _extract_query_terms(question)
    vec_rank_by_key: dict[tuple[int, int], int] = {
        (c.page_number, c.chunk_index): rank for rank, c in enumerate(vector_chunks)
    }
    pool_by_key: dict[tuple[int, int], DocumentAllText] = {
        (c.page_number, c.chunk_index): c for c in vector_chunks
    }
    if all_doc_chunks:
        for c in all_doc_chunks:
            pool_by_key.setdefault((c.page_number, c.chunk_index), c)

    scored: list[tuple[float, int, DocumentAllText]] = []
    vec_count = len(vector_chunks)
    for key, chunk in pool_by_key.items():
        text_lower = chunk.full_text.lower()
        hits = sum(1 for t in terms if t in text_lower) if terms else 0
        rank = vec_rank_by_key.get(key)
        # Skip non-vector chunks that have zero keyword matches
        if rank is None and hits == 0:
            continue
        vec_bonus = float(vec_count - rank) if rank is not None else 0.0
        score = vec_bonus + (hits * 3.0)
        scored.append((score, -key[0], chunk))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[DocumentAllText] = []
    used_chars = 0
    for _, _, chunk in scored:
        if len(selected) >= keep_k:
            break
        chunk_len = len(chunk.full_text)
        if selected and (used_chars + chunk_len) > max_chars:
            continue
        selected.append(chunk)
        used_chars += chunk_len

    selected.sort(key=lambda c: (c.page_number, c.chunk_index))
    return selected


def decide_route(question: str, mode: Literal["auto", "summary", "all_text"] = "auto") -> str:
    """Choose between 'summary' (Table 1) and 'all_text' (Table 2)."""
    if mode in ("summary", "all_text"):
        return mode

    q_lower = question.lower().strip()
    if any(k in q_lower for k in ALL_TEXT_FORCE_KEYWORDS) or is_aggregate_query(q_lower):
        return "all_text"
    if re.search(r"\bpage\s+\d+\b", q_lower):
        return "all_text"
    if any(k in q_lower for k in SUMMARY_KEYWORDS):
        return "summary"
    return "all_text"


def _rerank_chunks_with_keywords(
    question: str, chunks: list[DocumentAllText], keep_k: int
) -> list[DocumentAllText]:
    """Boost pgvector results that also contain exact query keywords (e.g. case nos, sections, grades)."""
    terms = _extract_query_terms(question)
    if not terms:
        return chunks[:keep_k]

    scored: list[tuple[float, int, DocumentAllText]] = []
    for rank, chunk in enumerate(chunks):
        text_lower = chunk.full_text.lower()
        hits = sum(1 for t in terms if t in text_lower)
        score = (len(chunks) - rank) + (hits * 3.0)
        scored.append((score, -rank, chunk))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in scored[:keep_k]]


def _synthesize_answer(
    question: str,
    context_blocks: list[str],
    chat_context: str = "",
    coverage_note: str = "",
) -> tuple[str, int]:
    settings = get_settings()
    joined = "\n\n---\n\n".join(context_blocks)

    if not settings.has_groq_key:
        return (
            "[Retrieved directly from database — set GROQ_API_KEY in .env for AI answer synthesis]\n\n"
            + joined,
            0,
        )

    user_prompt = f"Question: {question}\n\n"
    if coverage_note:
        user_prompt += f"{coverage_note}\n\n"
    if chat_context:
        user_prompt += f"Recent Conversation Context:\n{chat_context}\n\n"
    user_prompt += f"Document Context:\n{joined[:18000]}"

    try:
        answer = groq_chat_completion(
            temperature=0.1,
            max_tokens=900,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an accurate document analysis assistant. Answer the user's question ONLY "
                        "using the provided document context.\n"
                        "Rules:\n"
                        "1. Always cite exact page numbers in plain ASCII brackets like [Page 1] (never use 【Page 1】 or 【1†L...】).\n"
                        "2. When counting or listing items, inspect EVERY provided page block carefully and list every matching detail.\n"
                        "3. NEVER claim 'all other pages/semesters have none/zero' unless the Coverage note confirms ALL usable pages were included.\n"
                        "4. Copy names, IDs, codes, grades, and numbers faithfully as written without guessing alternate spellings or splitting merged uppercase words.\n"
                        "5. Write equations cleanly using standard LaTeX ($...$ inline, $$...$$ display) or readable plain text, and mention if a cited page had a low estimated quality score (<70%). Be concise."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        )
        return answer, 1
    except Exception as exc:
        logger.warning("Groq RAG synthesis failed, returning raw context: %s", exc)
        return f"[Retrieved from database — Groq synthesis unavailable: {exc}]\n\n{joined}", 0


def answer_query(
    db: Session,
    question: str,
    doc_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
    mode: Literal["auto", "summary", "all_text"] = "auto",
    top_k: int = 8,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Route a user question, leverage separate chat pgvector memory/cache, and save turn."""
    settings = get_settings()
    session = get_or_create_chat_session(db, session_id=session_id, doc_id=doc_id)
    q_vec = embed_query(question)

    # 1. Zero-AI Semantic Cache check against separate chat.chat_messages pgvector
    if use_cache and mode == "auto":
        cached = get_cached_chat_reply(
            db,
            q_vec,
            doc_id=doc_id,
            min_similarity=settings.AI_CHAT_CACHE_THRESHOLD,
            query_text=question,
        )
        if cached is not None:
            cached_sources = cached.sources or []
            save_chat_turn(
                db,
                session_id=session.session_id,
                doc_id=doc_id,
                user_question=question,
                user_embedding=q_vec,
                assistant_answer=cached.content,
                assistant_embedding=embed_passage(cached.content),
                route_used="chat_cache",
                sources=cached_sources,
            )
            return {
                "session_id": str(session.session_id),
                "route_used": "chat_cache (0 AI calls)",
                "ai_calls_used": 0,
                "answer": cached.content,
                "sources": cached_sources,
            }

    # 2. Gather recent & semantically relevant chat memory from separate 'chat' schema
    recent_msgs = get_recent_chat_messages(db, session.session_id, limit=4)
    semantic_chat = search_chat_messages_by_vector(
        db, q_vec, session_id=session.session_id, top_k=2
    )
    chat_lines: list[str] = []
    seen_ids: set[int] = set()
    for m in recent_msgs:
        seen_ids.add(m.id)
        chat_lines.append(f"{m.role.upper()}: {m.content[:300]}")
    for m, sim in semantic_chat:
        if m.id not in seen_ids and sim >= 0.65:
            chat_lines.append(f"{m.role.upper()} (past): {m.content[:300]}")
    chat_context = "\n".join(chat_lines)

    # 3. Route to public.documents_summary OR public.document_all_text
    route = decide_route(question, mode=mode)

    if route == "summary":
        if doc_id is not None:
            doc_row = get_summary_by_doc_id(db, doc_id)
            summaries = [doc_row] if doc_row else []
        else:
            summaries = search_summaries_by_vector(db, q_vec, top_k=2)

        if not summaries:
            return {
                "session_id": str(session.session_id),
                "route_used": "documents_summary",
                "ai_calls_used": 0,
                "answer": "No matching document found.",
                "sources": [],
            }

        blocks = [
            f"[Doc: {s.file_name} | Pages: {s.total_pages} | Avg Quality (est.): {s.avg_accuracy_pct}%]\n{s.summary_text}"
            for s in summaries
        ]
        answer, ai_calls = _synthesize_answer(question, blocks, chat_context=chat_context)
        sources = [
            {
                "doc_id": str(s.doc_id),
                "file_name": s.file_name,
                "total_pages": s.total_pages,
                "avg_accuracy_pct": s.avg_accuracy_pct,
            }
            for s in summaries
        ]
        route_label = "documents_summary"
    else:
        coverage_note = ""
        if doc_id is not None:
            all_rows = _get_usable_doc_chunks(db, doc_id)
            total_usable_pages = len({c.page_number for c in all_rows})
            total_chars = sum(len(c.full_text) for c in all_rows)
            aggregate = is_aggregate_query(question)

            if aggregate and all_rows and total_chars <= 17500:
                chunks = all_rows
            else:
                candidates = search_all_text_by_vector(
                    db, q_vec, doc_id=doc_id, top_k=max(top_k * 2, 16)
                )
                keep_budget = max(top_k, 14 if aggregate else 8)
                chunks = _merge_and_rerank_chunks(
                    question,
                    candidates,
                    all_rows,
                    keep_k=keep_budget,
                    max_chars=17500,
                )

            if chunks:
                included_pages = sorted({c.page_number for c in chunks})
                if len(included_pages) >= total_usable_pages:
                    coverage_note = (
                        f"Coverage: ALL {total_usable_pages} usable pages of this document are "
                        f"included (Pages: {', '.join(map(str, included_pages))})."
                    )
                else:
                    coverage_note = (
                        f"Coverage: Showing {len(included_pages)} of {total_usable_pages} usable pages "
                        f"(Pages: {', '.join(map(str, included_pages))}). Other pages were NOT provided."
                    )
        else:
            candidates = [
                c
                for c in search_all_text_by_vector(
                    db, q_vec, doc_id=None, top_k=max(top_k * 2, 12)
                )
                if _chunk_has_usable_text(c.full_text)
            ]
            chunks = _rerank_chunks_with_keywords(question, candidates, keep_k=max(top_k, 8))

        if not chunks:
            return {
                "session_id": str(session.session_id),
                "route_used": "document_all_text",
                "ai_calls_used": 0,
                "answer": "No matching text chunks found.",
                "sources": [],
            }

        # Group multi-chunk pages and deduplicate overlapping spans cleanly before RAG synthesis
        grouped_pages: dict[tuple[str, int], list[DocumentAllText]] = {}
        for c in sorted(chunks, key=lambda item: (str(item.doc_id), item.page_number, item.chunk_index)):
            grouped_pages.setdefault((str(c.doc_id), c.page_number), []).append(c)

        blocks = []
        sources = []
        for (_, pno), p_chunks in grouped_pages.items():
            head = p_chunks[0]
            dedup_text = reassemble_page_chunks([pc.full_text for pc in p_chunks])
            if not dedup_text:
                continue
            blocks.append(
                f"[Page {pno} | Engine: {head.ocr_engine_used} | Quality (est.): {head.accuracy_pct}%]\n{dedup_text}"
            )
            sources.append(
                {
                    "doc_id": str(head.doc_id),
                    "page_number": pno,
                    "ocr_engine_used": head.ocr_engine_used,
                    "accuracy_pct": head.accuracy_pct,
                    "language": head.detected_language,
                    "excerpt": dedup_text[:300],
                }
            )
        answer, ai_calls = _synthesize_answer(
            question, blocks, chat_context=chat_context, coverage_note=coverage_note
        )
        route_label = "document_all_text"

    # 4. Persist this Q&A turn into separate chat.chat_messages pgvector
    save_chat_turn(
        db,
        session_id=session.session_id,
        doc_id=doc_id,
        user_question=question,
        user_embedding=q_vec,
        assistant_answer=answer,
        assistant_embedding=embed_passage(answer),
        route_used=route_label,
        sources=sources,
    )

    return {
        "session_id": str(session.session_id),
        "route_used": route_label,
        "ai_calls_used": ai_calls,
        "answer": answer,
        "sources": sources,
    }
