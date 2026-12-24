"""Repository functions for document tables (public) and chat pgvector tables (chat schema)."""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    CaseAutofill,
    ChatMessage,
    ChatSession,
    DocumentAllText,
    DocumentSummary,
    OcrAuditLog,
)


def save_document_bundle(
    db: Session,
    *,
    doc_id: uuid.UUID,
    file_name: str,
    detected_language: str,
    total_pages: int,
    avg_accuracy_pct: float,
    tier_stats: dict[str, int],
    summary_text: str,
    summary_embedding: list[float] | None,
    chunk_rows: list[dict[str, Any]],
    autofill_data: dict[str, Any],
    audit_rows: list[dict[str, Any]] | None = None,
) -> DocumentSummary:
    """Persist summary, all text chunks, and case autofill fields under one doc_id."""
    summary_row = DocumentSummary(
        doc_id=doc_id,
        file_name=file_name,
        detected_language=detected_language,
        total_pages=total_pages,
        avg_accuracy_pct=avg_accuracy_pct,
        tier_stats=tier_stats,
        summary_text=summary_text,
        summary_embedding=summary_embedding,
    )
    db.add(summary_row)

    for chunk in chunk_rows:
        db.add(
            DocumentAllText(
                doc_id=doc_id,
                page_number=chunk["page_number"],
                chunk_index=chunk.get("chunk_index", 0),
                detected_language=chunk.get("detected_language", "unknown"),
                ocr_engine_used=chunk["ocr_engine_used"],
                accuracy_pct=chunk["accuracy_pct"],
                full_text=chunk["full_text"],
                text_embedding=chunk.get("text_embedding"),
            )
        )

    db.add(
        CaseAutofill(
            doc_id=doc_id,
            case_number=autofill_data.get("case_number"),
            court_name=autofill_data.get("court_name"),
            judge_names=autofill_data.get("judge_names"),
            petitioner=autofill_data.get("petitioner"),
            respondent=autofill_data.get("respondent"),
            advocates=autofill_data.get("advocates"),
            filing_date=autofill_data.get("filing_date"),
            order_date=autofill_data.get("order_date"),
            next_hearing_date=autofill_data.get("next_hearing_date"),
            acts_and_sections=autofill_data.get("acts_and_sections"),
            case_status_or_outcome=autofill_data.get("case_status_or_outcome"),
            raw_json=autofill_data,
        )
    )

    for log_row in audit_rows or []:
        db.add(
            OcrAuditLog(
                doc_id=doc_id,
                page_number=log_row["page_number"],
                attempts=log_row.get("attempts", {}),
                winner_engine=log_row["winner_engine"],
                final_accuracy_pct=log_row["final_accuracy_pct"],
                detected_language=log_row.get("detected_language", "unknown"),
                duration_ms=log_row.get("duration_ms", 0),
                notes=log_row.get("notes", ""),
            )
        )

    db.commit()
    db.refresh(summary_row)
    return summary_row


def get_summary_by_doc_id(db: Session, doc_id: uuid.UUID) -> DocumentSummary | None:
    return db.get(DocumentSummary, doc_id)


def delete_document_by_id(db: Session, doc_id: uuid.UUID) -> bool:
    """Delete a document and cascade-remove its chunks, metadata, and chat sessions."""
    doc = db.get(DocumentSummary, doc_id)
    if doc is None:
        return False
    db.delete(doc)
    db.commit()
    return True


def get_autofill_by_doc_id(db: Session, doc_id: uuid.UUID) -> CaseAutofill | None:
    return db.get(CaseAutofill, doc_id)


def update_autofill_by_doc_id(
    db: Session, doc_id: uuid.UUID, updates: dict[str, Any]
) -> CaseAutofill | None:
    row = db.get(CaseAutofill, doc_id)
    if row is None:
        return None
    for key in (
        "case_number",
        "court_name",
        "judge_names",
        "petitioner",
        "respondent",
        "advocates",
        "filing_date",
        "order_date",
        "next_hearing_date",
        "acts_and_sections",
        "case_status_or_outcome",
    ):
        if key in updates:
            setattr(row, key, updates[key])
    row.raw_json = updates
    db.commit()
    db.refresh(row)
    return row


def get_all_pages_by_doc_id(db: Session, doc_id: uuid.UUID) -> list[DocumentAllText]:
    stmt = (
        select(DocumentAllText)
        .where(DocumentAllText.doc_id == doc_id)
        .order_by(DocumentAllText.page_number, DocumentAllText.chunk_index)
    )
    return list(db.scalars(stmt).all())


def get_audit_logs_by_doc_id(db: Session, doc_id: uuid.UUID) -> list[OcrAuditLog]:
    stmt = (
        select(OcrAuditLog)
        .where(OcrAuditLog.doc_id == doc_id)
        .order_by(OcrAuditLog.page_number)
    )
    return list(db.scalars(stmt).all())


def search_summaries_by_vector(
    db: Session, query_vector: list[float], doc_id: uuid.UUID | None = None, top_k: int = 3
) -> list[DocumentSummary]:
    stmt = select(DocumentSummary).where(DocumentSummary.summary_embedding.is_not(None))
    if doc_id is not None:
        stmt = stmt.where(DocumentSummary.doc_id == doc_id)
    stmt = stmt.order_by(DocumentSummary.summary_embedding.cosine_distance(query_vector)).limit(top_k)
    return list(db.scalars(stmt).all())


def search_all_text_by_vector(
    db: Session, query_vector: list[float], doc_id: uuid.UUID | None = None, top_k: int = 8
) -> list[DocumentAllText]:
    stmt = select(DocumentAllText).where(DocumentAllText.text_embedding.is_not(None))
    if doc_id is not None:
        stmt = stmt.where(DocumentAllText.doc_id == doc_id)
    stmt = stmt.order_by(DocumentAllText.text_embedding.cosine_distance(query_vector)).limit(top_k)
    return list(db.scalars(stmt).all())


def list_documents(db: Session, limit: int = 50) -> list[DocumentSummary]:
    stmt = select(DocumentSummary).order_by(DocumentSummary.created_at.desc()).limit(limit)
    return list(db.scalars(stmt).all())


# --- Separate Chat pgvector Repository ---


def get_or_create_chat_session(
    db: Session,
    session_id: uuid.UUID | None = None,
    doc_id: uuid.UUID | None = None,
    title: str = "Case Q&A Session",
) -> ChatSession:
    if session_id is not None:
        existing = db.get(ChatSession, session_id)
        if existing:
            return existing
    session = ChatSession(
        session_id=session_id or uuid.uuid4(),
        doc_id=doc_id,
        title=title,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def list_chat_sessions(
    db: Session, doc_id: uuid.UUID | None = None, limit: int = 30
) -> list[ChatSession]:
    stmt = select(ChatSession)
    if doc_id is not None:
        stmt = stmt.where(ChatSession.doc_id == doc_id)
    stmt = stmt.order_by(ChatSession.created_at.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def get_chat_history(db: Session, session_id: uuid.UUID, limit: int = 50) -> list[ChatMessage]:
    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.asc())
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


def get_recent_chat_messages(
    db: Session, session_id: uuid.UUID, limit: int = 4
) -> list[ChatMessage]:
    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.desc())
        .limit(limit)
    )
    rows = list(db.scalars(stmt).all())
    rows.reverse()
    return rows


def search_chat_messages_by_vector(
    db: Session,
    query_vector: list[float],
    *,
    doc_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
    role: str | None = None,
    top_k: int = 3,
) -> list[tuple[ChatMessage, float]]:
    """Search chat.chat_messages by cosine distance and return (message, cosine_similarity)."""
    dist_expr = ChatMessage.message_embedding.cosine_distance(query_vector)
    stmt = select(ChatMessage, dist_expr.label("distance")).where(
        ChatMessage.message_embedding.is_not(None)
    )
    if doc_id is not None:
        stmt = stmt.where(ChatMessage.doc_id == doc_id)
    if session_id is not None:
        stmt = stmt.where(ChatMessage.session_id == session_id)
    if role is not None:
        stmt = stmt.where(ChatMessage.role == role)

    stmt = stmt.order_by(dist_expr).limit(top_k)
    results: list[tuple[ChatMessage, float]] = []
    for msg, dist in db.execute(stmt).all():
        sim = 1.0 - float(dist)
        results.append((msg, sim))
    return results


def _significant_words(text: str) -> set[str]:
    import re

    stop = {
        "the", "and", "for", "are", "was", "were", "did", "does", "what", "when",
        "where", "which", "who", "how", "many", "much", "has", "have", "had",
        "is", "in", "of", "to", "a", "an", "also", "please", "tell", "me",
    }
    return {
        w for w in re.findall(r"[A-Za-z0-9]{2,}", text.lower()) if w not in stop
    }


def get_cached_chat_reply(
    db: Session,
    query_vector: list[float],
    *,
    doc_id: uuid.UUID | None,
    min_similarity: float,
    query_text: str | None = None,
) -> ChatMessage | None:
    """If an equivalent question was answered before for this doc_id, reuse it (0 AI calls!)."""
    if doc_id is None:
        return None
    matches = search_chat_messages_by_vector(
        db, query_vector, doc_id=doc_id, role="user", top_k=1
    )
    if not matches:
        return None
    user_msg, sim = matches[0]
    if sim < min_similarity:
        return None
    if query_text and sim < 0.99:
        new_terms = _significant_words(query_text)
        old_terms = _significant_words(user_msg.content)
        # Do not return stale cache if user added new requested details (e.g. "and subjects name also")
        if new_terms - old_terms:
            return None

    stmt = (
        select(ChatMessage)
        .where(
            ChatMessage.session_id == user_msg.session_id,
            ChatMessage.id > user_msg.id,
            ChatMessage.role == "assistant",
        )
        .order_by(ChatMessage.id.asc())
        .limit(1)
    )
    reply = db.scalars(stmt).first()
    if reply is None or not (reply.content or "").strip():
        return None
    return reply


def save_chat_turn(
    db: Session,
    *,
    session_id: uuid.UUID,
    doc_id: uuid.UUID | None,
    user_question: str,
    user_embedding: list[float],
    assistant_answer: str,
    assistant_embedding: list[float],
    route_used: str,
    sources: list[dict[str, Any]],
) -> None:
    """Persist user + assistant messages with their pgvector embeddings in chat.chat_messages."""
    db.add(
        ChatMessage(
            session_id=session_id,
            doc_id=doc_id,
            role="user",
            content=user_question,
            message_embedding=user_embedding,
        )
    )
    db.add(
        ChatMessage(
            session_id=session_id,
            doc_id=doc_id,
            role="assistant",
            content=assistant_answer,
            route_used=route_used,
            sources=sources,
            message_embedding=assistant_embedding,
        )
    )
    db.commit()
