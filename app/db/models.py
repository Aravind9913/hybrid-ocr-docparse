"""Database models: public schema for document tables, separate 'chat' schema for conversation pgvector."""

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.db.connection import Base

EMBEDDING_DIM = get_settings().EMBEDDING_DIM


class DocumentSummary(Base):
    """Table 1 (public): One row per document with master summary and summary vector."""

    __tablename__ = "documents_summary"

    doc_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    detected_language: Mapped[str] = mapped_column(String(32), default="unknown")
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    avg_accuracy_pct: Mapped[float] = mapped_column(Float, nullable=False)
    tier_stats: Mapped[dict] = mapped_column(JSON, default=dict)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    summary_embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    chunks: Mapped[list["DocumentAllText"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    autofill: Mapped["CaseAutofill | None"] = relationship(
        back_populates="document", uselist=False, cascade="all, delete-orphan"
    )
    audit_logs: Mapped[list["OcrAuditLog"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentAllText(Base):
    """Table 2 (public): Page-by-page / chunk-level full text, accuracy %, OCR engine, and vector."""

    __tablename__ = "document_all_text"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents_summary.doc_id", ondelete="CASCADE"), index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    detected_language: Mapped[str] = mapped_column(String(32), default="unknown")
    ocr_engine_used: Mapped[str] = mapped_column(String(32), nullable=False)
    accuracy_pct: Mapped[float] = mapped_column(Float, nullable=False)
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    text_embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)

    document: Mapped["DocumentSummary"] = relationship(back_populates="chunks")


class CaseAutofill(Base):
    """Table 3 (public): Structured legal fields extracted for auto-filling case forms."""

    __tablename__ = "case_autofill"

    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents_summary.doc_id", ondelete="CASCADE"), primary_key=True
    )
    case_number: Mapped[str | None] = mapped_column(String(256), nullable=True)
    court_name: Mapped[str | None] = mapped_column(String(512), nullable=True)
    judge_names: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    petitioner: Mapped[str | None] = mapped_column(Text, nullable=True)
    respondent: Mapped[str | None] = mapped_column(Text, nullable=True)
    advocates: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    filing_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    order_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    next_hearing_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    acts_and_sections: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    case_status_or_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    document: Mapped["DocumentSummary"] = relationship(back_populates="autofill")


class OcrAuditLog(Base):
    """Table 4 (public): Internal page-by-page OCR execution trace and export metadata."""

    __tablename__ = "ocr_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents_summary.doc_id", ondelete="CASCADE"), index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    attempts: Mapped[dict] = mapped_column(JSON, default=dict)
    winner_engine: Mapped[str] = mapped_column(String(32), nullable=False)
    final_accuracy_pct: Mapped[float] = mapped_column(Float, nullable=False)
    detected_language: Mapped[str] = mapped_column(String(32), default="unknown")
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    document: Mapped["DocumentSummary"] = relationship(back_populates="audit_logs")


class ChatSession(Base):
    """Separate 'chat' schema: Conversation session metadata per document."""

    __tablename__ = "chat_sessions"
    __table_args__ = {"schema": "chat"}

    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    doc_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(DocumentSummary.doc_id, ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(256), default="Case Q&A Session")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class ChatMessage(Base):
    """Separate 'chat' schema: Chat turns with dedicated pgvector embeddings."""

    __tablename__ = "chat_messages"
    __table_args__ = {"schema": "chat"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat.chat_sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    doc_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    route_used: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sources: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    message_embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIM), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    session: Mapped["ChatSession"] = relationship(back_populates="messages")
