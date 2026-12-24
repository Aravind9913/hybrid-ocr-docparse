"""FastAPI application entry point for MY_docparse."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Literal
import uuid

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.connection import SessionLocal, get_db, init_db
from app.db.repository import (
    delete_document_by_id,
    get_all_pages_by_doc_id,
    get_audit_logs_by_doc_id,
    get_autofill_by_doc_id,
    get_chat_history,
    get_summary_by_doc_id,
    list_chat_sessions,
    list_documents,
    save_document_bundle,
    update_autofill_by_doc_id,
)
from app.pipeline.autofill import extract_case_autofill
from app.pipeline.embeddings import chunk_page_text, embed_passage, embed_passages
from app.pipeline.exporter import (
    build_export_payload,
    render_export_md,
    render_export_txt,
)
from app.pipeline.processor import (
    build_audit_csv,
    build_audit_trace_text,
    is_usable_page,
    process_pdf_waterfall,
)
from app.pipeline.summarizer import summarize_document
from app.rag.query_router import answer_query

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)
_JOBS: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DocParse AI",
    description="Local multi-tier OCR waterfall with PostgreSQL/pgvector RAG Chat API (no auth required).",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str
    session_id: uuid.UUID | None = None
    mode: Literal["auto", "summary", "all_text"] = "auto"
    top_k: int = 8
    use_cache: bool = True


class AutofillUpdateRequest(BaseModel):
    case_number: str | None = None
    court_name: str | None = None
    judge_names: list[str] | None = None
    petitioner: str | None = None
    respondent: str | None = None
    advocates: list[str] | None = None
    filing_date: str | None = None
    order_date: str | None = None
    next_hearing_date: str | None = None
    acts_and_sections: list[str] | None = None
    case_status_or_outcome: str | None = None


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(
        Path(__file__).resolve().parent / "static" / "index.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
def health(db: Session = Depends(get_db)):
    import torch

    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database_connected": db_ok,
        "separate_chat_pgvector": True,
        "accuracy_threshold": settings.ACCURACY_THRESHOLD,
        "pdf_render_dpi": settings.PDF_RENDER_DPI,
        "got_ocr_enabled": settings.ENABLE_GOT_OCR,
        "trocr_enabled": settings.ENABLE_TROCR_HANDWRITING,
        "summary_provider": settings.SUMMARY_PROVIDER,
        "local_summary_model": settings.LOCAL_SUMMARY_MODEL,
        "gpu_cuda_available": torch.cuda.is_available(),
        "ai_summary_mode": settings.AI_SUMMARY_MODE,
        "aws_textract_enabled": settings.has_aws_credentials,
        "groq_ai_enabled": settings.has_groq_key,
        "embedding_model": settings.EMBEDDING_MODEL,
    }


def _run_document_job(
    doc_id: uuid.UUID,
    dest_path: Path,
    safe_name: str,
    lang_hint: str,
    max_pages: int,
    enable_ai_vision: bool,
) -> None:
    """Background worker so large 300-500 page PDFs never hit HTTP timeouts."""
    job_key = str(doc_id)
    db = SessionLocal()
    try:
        def _on_progress(page_num: int, total_pages: int, engine: str, acc: float) -> None:
            _JOBS[job_key].update(
                {
                    "status": "processing",
                    "stage": "ocr",
                    "current_page": page_num,
                    "total_pages": total_pages,
                    "last_engine": engine,
                    "last_accuracy": acc,
                }
            )

        parsed = process_pdf_waterfall(
            dest_path,
            doc_id=doc_id,
            lang_hint=lang_hint,
            max_pages=max_pages,
            enable_ai_vision=enable_ai_vision,
            on_progress=_on_progress,
        )

        _JOBS[job_key]["stage"] = "embedding"
        chunk_rows: list[dict] = []
        texts_to_embed: list[str] = []
        for page in parsed.pages:
            status = getattr(page, "status", "ok")
            if not is_usable_page(page):
                engine_label = f"{page.engine}:needs_review" if status == "needs_review" else page.engine
                display_text = "[Blank Page]" if status == "blank" else ""
                chunk_rows.append(
                    {
                        "page_number": page.page_number,
                        "chunk_index": 0,
                        "detected_language": "unknown" if status != "needs_review" else page.language,
                        "ocr_engine_used": engine_label,
                        "accuracy_pct": page.accuracy_pct,
                        "full_text": display_text,
                    }
                )
                texts_to_embed.append("")
                continue

            chunks = chunk_page_text(page.text) or [""]
            for idx, chunk_text in enumerate(chunks):
                chunk_rows.append(
                    {
                        "page_number": page.page_number,
                        "chunk_index": idx,
                        "detected_language": page.language,
                        "ocr_engine_used": page.engine,
                        "accuracy_pct": page.accuracy_pct,
                        "full_text": chunk_text,
                    }
                )
                texts_to_embed.append(chunk_text)

        non_empty_indices = [i for i, t in enumerate(texts_to_embed) if t.strip()]
        if non_empty_indices:
            vectors = embed_passages([texts_to_embed[i] for i in non_empty_indices])
            for i, vec in zip(non_empty_indices, vectors):
                chunk_rows[i]["text_embedding"] = vec

        _JOBS[job_key]["stage"] = "summarizing"
        summary_text, sum_ai_calls = summarize_document(parsed.pages)
        summary_vec = embed_passage(summary_text)
        autofill_data, autofill_ai_calls = extract_case_autofill(parsed.pages, summary_text)

        total_ai_calls = parsed.ai_calls_used + sum_ai_calls + autofill_ai_calls
        page_by_num = {p.page_number: p for p in parsed.pages}
        audit_rows = []
        for a in parsed.audit_logs:
            attempts_payload = dict(a.attempts or {})
            p_obj = page_by_num.get(a.page_number)
            if p_obj is not None:
                attempts_payload["export_meta"] = {
                    "status": p_obj.status,
                    "headings": p_obj.headings,
                    "body_lines": p_obj.body_lines,
                    "margin_notes": p_obj.margin_notes,
                    "stamps": p_obj.stamps,
                    "tables": p_obj.tables,
                    "marks_meta": p_obj.marks_meta,
                    "flagged_words": p_obj.flagged_words,
                    "corrections": p_obj.corrections,
                    "quality_breakdown": p_obj.quality_breakdown,
                    "reference_aligned": p_obj.reference_aligned,
                    "raw_accuracy_pct": p_obj.raw_accuracy_pct,
                    "reference_aligned_accuracy_pct": p_obj.reference_aligned_accuracy_pct,
                }
            audit_rows.append(
                {
                    "page_number": a.page_number,
                    "attempts": attempts_payload,
                    "winner_engine": a.winner_engine,
                    "final_accuracy_pct": a.final_accuracy_pct,
                    "detected_language": a.detected_language,
                    "duration_ms": a.duration_ms,
                    "notes": a.notes,
                }
            )

        _JOBS[job_key]["stage"] = "saving"
        save_document_bundle(
            db,
            doc_id=doc_id,
            file_name=safe_name,
            detected_language=parsed.dominant_language,
            total_pages=parsed.total_pages,
            avg_accuracy_pct=parsed.avg_accuracy_pct,
            tier_stats=parsed.tier_stats,
            summary_text=summary_text,
            summary_embedding=summary_vec,
            chunk_rows=chunk_rows,
            autofill_data=autofill_data,
            audit_rows=audit_rows,
        )

        _JOBS[job_key].update(
            {
                "status": "completed",
                "stage": "done",
                "ai_calls_used": total_ai_calls,
                "avg_accuracy_pct": parsed.avg_accuracy_pct,
                "tier_stats": parsed.tier_stats,
                "csv_log_path": parsed.csv_log_path,
                "trace_log_path": parsed.trace_log_path,
            }
        )
    except Exception as exc:
        logger.exception("Background job failed for doc=%s", doc_id)
        _JOBS[job_key].update({"status": "failed", "error": str(exc)})
    finally:
        db.close()


@app.post("/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    lang_hint: str = Form("en"),
    max_pages: int = Form(0),
    enable_ai_vision: bool = Form(False),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    settings = get_settings()
    doc_id = uuid.uuid4()
    safe_name = Path(file.filename).name
    dest_path = settings.UPLOAD_DIR / f"{doc_id}_{safe_name}"

    content = await file.read()
    dest_path.write_bytes(content)

    _JOBS[str(doc_id)] = {
        "doc_id": str(doc_id),
        "file_name": safe_name,
        "status": "processing",
        "stage": "starting",
        "current_page": 0,
        "total_pages": 0,
        "last_engine": "",
        "last_accuracy": 0.0,
    }
    background_tasks.add_task(
        _run_document_job, doc_id, dest_path, safe_name, lang_hint, max_pages, enable_ai_vision
    )

    return _JOBS[str(doc_id)]


@app.get("/documents/{doc_id}/status")
def get_document_status(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    key = str(doc_id)
    if key in _JOBS:
        return _JOBS[key]
    doc = get_summary_by_doc_id(db, doc_id)
    if doc:
        return {
            "doc_id": key,
            "file_name": doc.file_name,
            "status": "completed",
            "stage": "done",
            "current_page": doc.total_pages,
            "total_pages": doc.total_pages,
        }
    raise HTTPException(status_code=404, detail="Job not found.")


@app.get("/documents")
def get_documents(db: Session = Depends(get_db)):
    docs = list_documents(db)
    return [
        {
            "doc_id": str(d.doc_id),
            "file_name": d.file_name,
            "detected_language": d.detected_language,
            "total_pages": d.total_pages,
            "avg_accuracy_pct": d.avg_accuracy_pct,
            "tier_stats": d.tier_stats,
            "created_at": d.created_at.isoformat(),
        }
        for d in docs
    ]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    deleted = delete_document_by_id(db, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    _JOBS.pop(str(doc_id), None)
    return {"status": "deleted", "doc_id": str(doc_id)}


@app.get("/documents/{doc_id}/summary")
def get_document_summary(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = get_summary_by_doc_id(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "doc_id": str(doc.doc_id),
        "file_name": doc.file_name,
        "detected_language": doc.detected_language,
        "total_pages": doc.total_pages,
        "avg_accuracy_pct": doc.avg_accuracy_pct,
        "tier_stats": doc.tier_stats,
        "summary_text": doc.summary_text,
    }


@app.get("/documents/{doc_id}/pages")
def get_document_pages(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    rows = get_all_pages_by_doc_id(db, doc_id)
    if not rows:
        raise HTTPException(status_code=404, detail="Document pages not found.")
    return {
        "doc_id": str(doc_id),
        "chunks": [
            {
                "page_number": r.page_number,
                "chunk_index": r.chunk_index,
                "detected_language": r.detected_language,
                "ocr_engine_used": r.ocr_engine_used,
                "accuracy_pct": r.accuracy_pct,
                "full_text": r.full_text,
            }
            for r in rows
        ],
    }


@app.get("/documents/{doc_id}/export")
def export_document(
    doc_id: uuid.UUID,
    format: Literal["txt", "json", "md"] = Query("json"),
    db: Session = Depends(get_db),
):
    """Export page-level de-duplicated text (no chunk overlap), sections, quality, flagged [?word], and corrections."""
    doc = get_summary_by_doc_id(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = get_all_pages_by_doc_id(db, doc_id)
    logs = get_audit_logs_by_doc_id(db, doc_id)
    payload = build_export_payload(
        doc_id=str(doc.doc_id),
        file_name=doc.file_name,
        total_pages=doc.total_pages,
        avg_accuracy_pct=doc.avg_accuracy_pct,
        dominant_language=doc.detected_language,
        chunk_rows=chunks,
        audit_rows=logs,
    )
    if format == "txt":
        return PlainTextResponse(
            content=render_export_txt(payload),
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{doc_id}_export.txt"'},
        )
    if format == "md":
        return PlainTextResponse(
            content=render_export_md(payload),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{doc_id}_export.md"'},
        )
    return payload


@app.get("/documents/{doc_id}/autofill")
def get_document_autofill(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    row = get_autofill_by_doc_id(db, doc_id)
    if not row:
        raise HTTPException(status_code=404, detail="Autofill record not found.")
    return {
        "doc_id": str(row.doc_id),
        "case_number": row.case_number,
        "court_name": row.court_name,
        "judge_names": row.judge_names,
        "petitioner": row.petitioner,
        "respondent": row.respondent,
        "advocates": row.advocates,
        "filing_date": row.filing_date,
        "order_date": row.order_date,
        "next_hearing_date": row.next_hearing_date,
        "acts_and_sections": row.acts_and_sections,
        "case_status_or_outcome": row.case_status_or_outcome,
    }


@app.put("/documents/{doc_id}/autofill")
def save_document_autofill(
    doc_id: uuid.UUID, body: AutofillUpdateRequest, db: Session = Depends(get_db)
):
    row = update_autofill_by_doc_id(db, doc_id, body.model_dump())
    if not row:
        raise HTTPException(status_code=404, detail="Autofill record not found.")
    return {"status": "saved", "doc_id": str(row.doc_id)}


@app.get("/documents/{doc_id}/logs")
def get_document_logs(
    doc_id: uuid.UUID,
    format: Literal["json", "csv", "txt"] = Query("json"),
    db: Session = Depends(get_db),
):
    doc = get_summary_by_doc_id(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    logs = get_audit_logs_by_doc_id(db, doc_id)
    rows = [
        {
            "page_number": log.page_number,
            "attempts": log.attempts,
            "winner_engine": log.winner_engine,
            "final_accuracy_pct": log.final_accuracy_pct,
            "detected_language": log.detected_language,
            "duration_ms": log.duration_ms,
            "notes": log.notes,
        }
        for log in logs
    ]

    if format == "csv":
        csv_text = build_audit_csv(rows)
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{doc_id}_report.csv"'},
        )

    if format == "txt":
        trace_text = build_audit_trace_text(
            doc_id=str(doc.doc_id),
            file_name=doc.file_name,
            total_pages=doc.total_pages,
            avg_accuracy_pct=doc.avg_accuracy_pct,
            tier_stats=doc.tier_stats or {},
            ai_calls_used=None,
            total_duration_sec=None,
            rows=rows,
        )
        return PlainTextResponse(
            content=trace_text,
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{doc_id}_trace.log"'},
        )

    return {
        "doc_id": str(doc.doc_id),
        "file_name": doc.file_name,
        "total_pages": doc.total_pages,
        "avg_accuracy_pct": doc.avg_accuracy_pct,
        "tier_stats": doc.tier_stats,
        "pages": rows,
    }


@app.post("/documents/{doc_id}/ask")
def ask_document(doc_id: uuid.UUID, body: AskRequest, db: Session = Depends(get_db)):
    return answer_query(
        db,
        question=body.question,
        doc_id=doc_id,
        session_id=body.session_id,
        mode=body.mode,
        top_k=body.top_k,
        use_cache=body.use_cache,
    )


@app.get("/documents/{doc_id}/chats")
def get_document_chat_sessions(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    sessions = list_chat_sessions(db, doc_id=doc_id)
    return [
        {
            "session_id": str(s.session_id),
            "doc_id": str(s.doc_id) if s.doc_id else None,
            "title": s.title,
            "created_at": s.created_at.isoformat(),
        }
        for s in sessions
    ]


@app.get("/chats/{session_id}/messages")
def get_session_messages(session_id: uuid.UUID, db: Session = Depends(get_db)):
    msgs = get_chat_history(db, session_id=session_id)
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "route_used": m.route_used,
            "sources": m.sources,
            "created_at": m.created_at.isoformat(),
        }
        for m in msgs
    ]
