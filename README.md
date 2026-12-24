<div align="center">

<h1>DocParse AI</h1>

<p><strong>A local-first hybrid OCR engine and ChatGPT-style RAG workspace for complex PDFs.</strong></p>

<p>
  Extract clean, searchable text from scanned documents, multi-column layouts, tables, stamps, bilingual pages, and cursive handwriting — then ask questions directly with clickable page citations and rendered math equations.
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://github.com/pgvector/pgvector"><img src="https://img.shields.io/badge/PostgreSQL%2016-pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL pgvector" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA" /></a>
  <img src="https://img.shields.io/badge/pytest-23%20passed-22c55e?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests" />
</p>

<p>
  <a href="#why-docparse-ai">Why DocParse AI</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#key-engineering-decisions">Engineering</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#database-schema">Database</a> •
  <a href="#api-reference">API</a> •
  <a href="#configuration">Config</a> •
  <a href="#troubleshooting">Troubleshooting</a>
</p>

</div>

---

## Why DocParse AI

Most PDF chat projects work well only on clean, born-digital PDFs and send every page straight to expensive cloud APIs. Real-world documents — legal filings, aged scans, academic marksheets, bilingual circulars, faint pencil annotations, and handwritten notes — break those pipelines immediately.

**DocParse AI** was built to solve that problem from the ground up on modest consumer hardware (a 4 GB laptop GPU or CPU-only servers):

- **Zero login, zero friction** — open the browser, drop a PDF, watch live page progress, and start chatting immediately.
- **Right engine for every page** — combines fast classic OCR (`PyMuPDF`, `Tesseract tessdata_best`, `PaddleOCR v4`) with modern vision-language and handwriting models (`PaddleOCR-VL-1.8`, `TrOCR`).
- **Seamless automatic fallback** — runs locally first; if a page still fails quality thresholds and cloud credentials are configured, the backend escalates automatically without exposing confusing AI toggles to the user.
- **Honest quality & safety checks** — cross-validates extracted text against a second engine for missing words, dropped numbers, and repeating token loops instead of trusting raw engine confidence.
- **ChatGPT-style reading & Q&A** — dark/light mode, document search, chat session history, Markdown tables, **KaTeX math rendering** (with offline Unicode fallback), clickable **`Page X`** citation pills that jump straight into the extracted text reader, and clean de-duplicated `.txt`, `.md`, and `.json` exports.

---

## Architecture

```mermaid
flowchart TD
    A["PDF Upload<br/>(FastAPI + Background Worker)"] --> B["PyMuPDF Render<br/>(Dynamic 250–400 DPI + Auto-Deskew)"]
    B --> C{"Tier 0: Native Text Check<br/>(Line Coverage & Ink Validation)"}
    C -- "Clean digital text" --> G
    C -- "Scanned or broken layer" --> D{"Blank / Marks Detector<br/>(find_marks: Pencil & HSV Stamps)"}
    D -- "Truly empty" --> Z["Mark blank<br/>(Excluded from RAG)"]
    D -- "Sparse marks / stamps" --> M["Crop Region OCR<br/>(PaddleOCR v4 + VL-1.8 + TrOCR)"]
    D -- "Full document page" --> E["Tier 1: Tesseract 5.4<br/>(tessdata_best, eng + hin)"]
    E --> F["Tier 2: PaddleOCR-VL-1.8<br/>(0.9B VLM, DynamicCache Loop)"]
    F --> V{"Completeness Gate<br/>(Words & 2+ Digit Numbers >= 82%)"}
    V -- "Disagrees / Low score" --> P["PaddleOCR v4 Cross-Check<br/>(+ TrOCR for Cursive Lines)"]
    P --> R{"Below Accept Threshold?"}
    R -- "Yes + API Key Set" --> X["Automatic Backend Fallback<br/>(Textract / Vision Crops)"]
    V -- "Validated" --> G
    R -- "No" --> G
    X --> G
    M --> G
    G["Safe Offline Post-Processing<br/>(SymSpell + Legal Wordlist + Script Lock)"] --> I["CPU Embeddings<br/>(multilingual-e5-small, 384-dim)"]
    I --> DB[("PostgreSQL 16 + pgvector<br/>public & chat schemas")]
    DB --> UI["ChatGPT-style RAG UI<br/>(KaTeX + Citations + Clean Reader + Exports)"]
```

---

## Core Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Hybrid Multi-Tier OCR</h3>
      <ul>
        <li><strong>Dynamic DPI selection</strong> — reads embedded scan dimensions to pick optimal rendering resolution (250–400 DPI) with automatic tilt correction.</li>
        <li><strong>Grayscale enhancement</strong> — flattens uneven paper shadows using morphological background division instead of destructive binarization.</li>
        <li><strong>Border &amp; mark awareness</strong> — strips decorative box frames for Tesseract while preserving edge stamps and faint pencil strokes via HSV masking.</li>
        <li><strong>Clause &amp; layout structure</strong> — separates headings, body text, margin notes, stamps, and tables cleanly; repairs misread legal markers like <code>(a)</code>, <code>(b)</code>, <code>(1)</code>.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>Smart RAG &amp; Modern UI</h3>
      <ul>
        <li><strong>ChatGPT-style workspace</strong> — collapsible sidebar, drag-and-drop PDF upload anywhere on screen, live progress bar, and Dark / Light theme persistence.</li>
        <li><strong>Math &amp; Markdown ready</strong> — renders inline and display LaTeX via KaTeX (with pure-JS Unicode fallback when offline), code blocks, lists, and pipe tables.</li>
        <li><strong>Interactive citations</strong> — supports both <code>[Page X]</code> and <code>【Page X】</code> citations as clickable pills that scroll and highlight that exact page in the reader.</li>
        <li><strong>Hybrid retrieval + caching</strong> — combines cosine vector search with document-wide keyword boosting, full-document routing for counting queries, and a semantic reply cache.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Key Engineering Decisions

1. **Custom `DynamicCache` Decode Loop for `PaddleOCR-VL-1.8`**
   Under `transformers 5.27`, the checkpoint's `use_cache=False` default and `cache` / `past_key_values` mismatch caused `generate()` to re-encode the image on every generated token. Replacing it with a direct `DynamicCache` greedy decode loop encodes each image band once, streams exact softmax token probabilities, keeps peak VRAM around ~2.1 GB, and detects repeating token loops instantly.

2. **1–12 Token Repeating-Cycle Loop Detection**
   Vision-language OCR models can fall into multi-token loops on watermarks or faded borders (for example, repeating a single word + newline indefinitely). Our decoder detects both single-token streaks and 2–12 token repeating cycles, cleanly discarding only the corrupted band instead of poisoning the page.

3. **Full-Resolution Detection Tuning & Sequential VRAM Swapping**
   Default `PaddleOCR` downscales pages to `960px`, slicing tall characters and punctuation off dense scans. Raising `det_limit_side_len` to `3000` with lower `det_db_thresh` and wider `det_db_unclip_ratio` preserves full stroke geometry. To stay safe on 4 GB GPUs, `PaddleOCR v4`, `Tesseract`, `SymSpell`, and `multilingual-e5-small` embeddings all run strictly on CPU, while heavy GPU models unload each other automatically before loading.

4. **Name-Safe Offline Spelling Repair (`SymSpell`)**
   Combines `symspellpy`'s English unigram dictionary (`82,834` entries), bigram dictionary (`242,342` pairs), and a custom `2,017`-word domain/legal wordlist (`app/ocr/legal_words.txt`). Strict guards protect numbers, codes, URLs, short honorifics (`Sr`, `Mr`, `Dr`), 3–6 letter TitleCase proper nouns, and acronyms, while keeping raw OCR text untouched alongside a full change log.

5. **Non-Circular Quality Scoring & Validation Gate**
   Engine confidence alone often over-reports garbage text. DocParse AI blends engine/token probabilities, cross-engine agreement, dictionary ratio, and gibberish/LaTeX hallucination penalties — then cross-checks `PaddleOCR-VL-1.8` against `Tesseract tessdata_best` (and `PaddleOCR v4` on disagreement) for replacement characters, word-count ratio, and 2+ digit number recall.

6. **SHA-1 Page Disk Cache & Zero-Overlap Exports**
   Every rendered page image is cached by SHA-1 hash + engine/version key under `storage/cache/`, making re-runs near-instant. RAG chunks split cleanly on line boundaries (`1600` chars / `200` overlap) to preserve tables, and `/export` reassembles pages without duplicating overlapped lines.

---

## Quick Start

### Prerequisites
- **Python 3.11** (recommended for PyTorch + PaddlePaddle wheel compatibility)
- **Docker Desktop** (for PostgreSQL 16 + `pgvector`)
- **Tesseract OCR 5.4+** installed on your system path
- *(Optional)* NVIDIA GPU with CUDA 12.8 for faster `PaddleOCR-VL-1.8` and `TrOCR` inference (automatically falls back to CPU if unavailable)

### 1. Start PostgreSQL + `pgvector`
```bash
docker run -d \
  --name docparse-pg \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=my_docparse \
  -p 5432:5432 \
  -v docparse-pg-data:/var/lib/postgresql/data \
  --restart unless-stopped \
  pgvector/pgvector:pg16
```

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/Aravind9913/hybrid-ocr-docparse.git
cd hybrid-ocr-docparse

python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
```
- **100% Local Mode:** Leave `GROQ_API_KEY` and AWS keys blank. Chat will still retrieve and cite matching document passages via `pgvector`.
- **Full Synthesis & Automatic Fallback:** Set `GROQ_API_KEY` in `.env` for natural-language RAG answers and seamless low-quality page fallback.
- **High-Precision Tesseract Models *(recommended)*:** Download `eng.traineddata` (and optionally `hin.traineddata`, `tel.traineddata`, etc.) from [tesseract-ocr/tessdata_best](https://github.com/tesseract-ocr/tessdata_best) and place them in `app/ocr/tessdata_best/`.

### 4. Start the Server
```bash
uvicorn app.main:app --reload --port 8000
```
- **Web App:** `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### 5. Run the Test Suite
All automated tests run locally without Docker or external API keys:
```bash
pytest tests/test_ocr_tiers.py -v
```

> **Tip:** Set `HF_HOME` to a drive with plenty of free space (e.g. `D:\hf_cache` on Windows) before the first run so Hugging Face model weights don't fill your OS drive.

---

## Database Schema

DocParse AI uses a single PostgreSQL 16 database (`my_docparse`) with `pgvector` enabled and **two isolated schemas** so document storage and user conversations never collide. Tables are created automatically on startup by `init_db()`.

### `public` schema — Documents & Metadata

#### `public.documents_summary`
| Column | Type | Description |
|---|---|---|
| `doc_id` | `UUID` (PK) | Unique document identifier |
| `file_name` | `VARCHAR(512)` | Original uploaded PDF filename |
| `detected_language` | `VARCHAR(32)` | Locked script/language code (e.g., `en`, `en+hi`) |
| `total_pages` | `INTEGER` | Total pages processed |
| `avg_accuracy_pct` | `FLOAT` | Mean estimated quality score across scored pages |
| `tier_stats` | `JSON` | Count of pages handled per engine/status |
| `summary_text` | `TEXT` | Generated document overview (local DistilBART by default) |
| `summary_embedding` | `vector(384)` | `multilingual-e5-small` summary embedding |
| `created_at` | `TIMESTAMPTZ` | Upload timestamp (UTC) |

#### `public.document_all_text`
| Column | Type | Description |
|---|---|---|
| `id` | `INTEGER` (PK) | Auto-increment row ID |
| `doc_id` | `UUID` (FK) | References `documents_summary.doc_id` (`CASCADE`) |
| `page_number` | `INTEGER` | 1-indexed source PDF page |
| `chunk_index` | `INTEGER` | Ordered chunk index within the page |
| `detected_language` | `VARCHAR(32)` | Page language code |
| `ocr_engine_used` | `VARCHAR(32)` | Winning engine (`native`, `tesseract`, `paddleocr`, `paddleocr_vl`, `marks`, `blank`, etc.) |
| `accuracy_pct` | `FLOAT` | Estimated page quality score (`0–100`) |
| `full_text` | `TEXT` | Extracted line-preserving text chunk |
| `text_embedding` | `vector(384)` | `multilingual-e5-small` passage embedding |

#### `public.case_autofill`
| Column | Type | Description |
|---|---|---|
| `doc_id` | `UUID` (PK/FK) | References `documents_summary.doc_id` (`CASCADE`) |
| `case_number`, `court_name` | `VARCHAR` | Optional extracted court metadata |
| `judge_names`, `advocates`, `acts_and_sections` | `JSON` | Structured list fields |
| `petitioner`, `respondent`, `case_status_or_outcome` | `TEXT` | Party and outcome fields |
| `filing_date`, `order_date`, `next_hearing_date` | `VARCHAR(64)` | Extracted dates |
| `raw_json` | `JSON` | Full extracted metadata payload |

#### `public.ocr_audit_logs`
| Column | Type | Description |
|---|---|---|
| `id` | `INTEGER` (PK) | Auto-increment row ID |
| `doc_id` | `UUID` (FK) | References `documents_summary.doc_id` (`CASCADE`) |
| `page_number` | `INTEGER` | 1-indexed source PDF page |
| `attempts` | `JSON` | Internal per-tier scores, validation outcome, and `export_meta` (sections, flags, corrections) |
| `winner_engine` | `VARCHAR(32)` | Selected engine |
| `final_accuracy_pct` | `FLOAT` | Final estimated quality score |
| `detected_language` | `VARCHAR(32)` | Page language |
| `duration_ms` | `INTEGER` | Processing duration in milliseconds |
| `notes` | `TEXT` | Diagnostic trace notes |
| `created_at` | `TIMESTAMPTZ` | Timestamp (UTC) |

### `chat` schema — Isolated Conversations

#### `chat.chat_sessions`
| Column | Type | Description |
|---|---|---|
| `session_id` | `UUID` (PK) | Unique conversation thread ID |
| `doc_id` | `UUID` (FK, nullable) | References `documents_summary.doc_id` (`CASCADE`) |
| `title` | `VARCHAR(256)` | Conversation title |
| `created_at` | `TIMESTAMPTZ` | Thread creation timestamp (UTC) |

#### `chat.chat_messages`
| Column | Type | Description |
|---|---|---|
| `id` | `INTEGER` (PK) | Auto-increment row ID |
| `session_id` | `UUID` (FK) | References `chat.chat_sessions.session_id` (`CASCADE`) |
| `doc_id` | `UUID` (nullable) | Associated document ID for scoped cache lookup |
| `role` | `VARCHAR(16)` | `user` or `assistant` |
| `content` | `TEXT` | Message body |
| `route_used` | `VARCHAR(32)` | Retrieval path (`chat_cache`, `documents_summary`, `document_all_text`) |
| `sources` | `JSON` | Cited page metadata and snippets |
| `message_embedding` | `vector(384)` | Embedding powering semantic chat caching & memory |
| `created_at` | `TIMESTAMPTZ` | Message timestamp (UTC) |

### Viewing the Database Visually (No Desktop Install)
To inspect both schemas like spreadsheets in your browser using **Adminer**:
```bash
docker run -d --name docparse-db-ui -p 8080:8080 --restart unless-stopped adminer
```
Open `http://127.0.0.1:8080` and log in with System: `PostgreSQL`, Server: `host.docker.internal`, Username: `postgres`, Password: `postgres` (or your `.env` password), Database: `my_docparse`.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the ChatGPT-style web UI (`Cache-Control: no-store`) |
| `GET` | `/health` | Returns DB connectivity, CUDA status, and active model flags |
| `POST` | `/documents/upload` | Uploads a PDF (`file`, `lang_hint`, `max_pages`) and starts background OCR + embedding |
| `GET` | `/documents/{doc_id}/status` | Polls live progress (`starting`, `ocr`, `embedding`, `saving`, `completed`, `failed`) |
| `GET` | `/documents` | Lists all processed documents with page counts and languages |
| `DELETE` | `/documents/{doc_id}` | Deletes a document and cascades to chunks, metadata, and chats |
| `GET` | `/documents/{doc_id}/summary` | Returns the stored document summary |
| `GET` | `/documents/{doc_id}/pages` | Returns stored chunk rows with engine and quality metadata |
| `GET` | `/documents/{doc_id}/export` | Downloads de-duplicated page-level export (`?format=txt\|md\|json`) |
| `GET` | `/documents/{doc_id}/autofill` | Retrieves structured legal case fields |
| `PUT` | `/documents/{doc_id}/autofill` | Updates structured legal case fields |
| `GET` | `/documents/{doc_id}/logs` | Returns internal page-level processing trace (`?format=json\|csv\|txt`) |
| `POST` | `/documents/{doc_id}/ask` | Answers a question via RAG (`question`, `session_id`, `mode`, `top_k`, `use_cache`) |
| `GET` | `/documents/{doc_id}/chats` | Lists chat sessions for a document |
| `GET` | `/chats/{session_id}/messages` | Fetches full message history and cited sources for a session |

---

## Configuration

All settings are loaded from `.env` via Pydantic (`app/config.py`). See [`.env.example`](.env.example) for a ready-to-copy template.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/my_docparse` | PostgreSQL + `pgvector` connection URI |
| `GROQ_API_KEY` | `""` | Optional API key for RAG answer synthesis & automatic fallback |
| `GROQ_TEXT_MODEL` | `openai/gpt-oss-120b` | Text model for RAG answer generation |
| `GROQ_VISION_MODEL` | `meta-llama/llama-4-scout-17b-16e-instruct` | Vision fallback model for severe low-quality crops |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | `""` | Optional AWS Textract credentials |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Local CPU embedding model |
| `EMBEDDING_DIM` | `384` | Vector dimension stored in `pgvector` |
| `PDF_RENDER_DPI` / `PDF_RETRY_DPI` | `250` / `350` | Base render DPI and high-DPI retry threshold |
| `ACCURACY_THRESHOLD` | `90.0` | Quality gate before escalating across tiers |
| `MIN_ACCEPT_QUALITY` | `50.0` | Minimum score required to save text into RAG |
| `ENABLE_PADDLEOCR_VL` / `PADDLEOCR_VL_PREFERRED` | `true` / `true` | Enables `PaddleOCR-VL-1.8` as the primary scan engine |
| `ENABLE_TROCR_HANDWRITING` | `true` | Enables `TrOCR` cursive line-by-line rescue |
| `TROCR_MODEL` | `microsoft/trocr-base-handwritten` | Supports `base` or `large` aliases |
| `ENABLE_GOT_OCR` | `false` | Legacy fallback disabled in favor of `PaddleOCR-VL-1.8` |
| `ENABLE_MASKED_LM_CORRECTION` | `false` | Optional CPU `distilbert-base-uncased` candidate re-ranker |
| `ENABLE_AI_VISION` | `true` | Allows backend automatic fallback when API key is configured |
| `AI_BUDGET_PAGE_PCT` | `1.0` | Max share of pages eligible for vision fallback (`1.0` = no artificial cap; e.g. `0.05` = 5%) |
| `SUMMARY_PROVIDER` | `local` | `local` (`distilbart-cnn-12-6`), `auto`, or `groq` |
| `AI_CHAT_CACHE_THRESHOLD` | `0.94` | Cosine similarity threshold for semantic chat reply reuse |
| `OCR_CACHE_ENABLED` | `true` | Enables SHA-1 page caching under `storage/cache/` |
| `OCR_PARALLEL_WORKERS` | `0` | `0` = sequential (low RAM); `-1` = `cpu_count - 1` workers |

---

## Project Structure

```text
hybrid-ocr-docparse/
├── app/
│   ├── main.py                      # FastAPI routes & background PDF worker
│   ├── config.py                    # Centralized Pydantic settings
│   ├── static/index.html            # ChatGPT-style UI (Chat, Extracted Text, KaTeX)
│   ├── db/
│   │   ├── connection.py            # SQLAlchemy engine, pgvector & schema init
│   │   ├── models.py                # public & chat ORM models
│   │   └── repository.py            # Vector similarity & CRUD queries
│   ├── ocr/
│   │   ├── pdf_native.py            # DPI scaling, deskew, border strip, soft_enhance, find_marks
│   │   ├── tesseract_ocr.py         # Tier 1 Tesseract + tessdata_best support
│   │   ├── paddle_ocr.py            # PP-OCRv4 CPU detector/recognizer & cross-check
│   │   ├── paddleocr_vl.py          # PaddleOCR-VL-1.8 with DynamicCache decode & loop guard
│   │   ├── trocr_ocr.py             # Cursive line-by-line TrOCR + probability merge
│   │   ├── quality_check.py         # SymSpell repair, scoring formulas & language lock
│   │   ├── clause_markers.py        # Left-margin clause marker OCR & sequence repair
│   │   ├── context_corrector.py     # Optional CPU MaskedLM re-ranker
│   │   ├── reference_aligner.py     # Optional fuzzy alignment with reference_texts/
│   │   ├── legal_words.txt          # Custom domain vocabulary (2,017 terms)
│   │   └── cache.py                 # SHA-1 page image disk cache
│   ├── pipeline/
│   │   ├── processor.py             # Main waterfall orchestrator & validation gate
│   │   ├── layout.py                # Headings, body, margin notes & marks separation
│   │   ├── embeddings.py            # Line-preserving chunker & E5 CPU embeddings
│   │   ├── exporter.py              # De-duplicated TXT / MD / JSON formatter
│   │   ├── summarizer.py            # Local DistilBART / optional summary generator
│   │   ├── autofill.py              # Rule-based structured legal field extractor
│   │   └── groq_client.py           # OpenAI-compatible Groq client
│   ├── rag/query_router.py          # Hybrid vector/keyword search & semantic cache
│   └── eval/                        # CER/WER metrics, gold eval & synthetic benchmarks
├── tests/test_ocr_tiers.py          # 23 automated unit & integration tests
├── .env.example                     # Safe configuration template
├── pytest.ini
└── requirements.txt
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Connection refused` on port `5432` | Open **Docker Desktop**, wait until the engine is running, then execute `docker start docparse-pg`. |
| `No such container: docparse-pg` | Recreate the container using the `docker run` command in [Quick Start](#1-start-postgresql--pgvector). |
| `ModuleNotFoundError` | Activate your virtual environment first (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate`). |
| `CUDA out of memory` | Ensure no other GPU-heavy app is running, restart `uvicorn`, and process one PDF upload at a time. |
| Port `8000` already in use | Stop the previous terminal process or run `uvicorn app.main:app --reload --port 8001`. |
| Seeing stale OCR output after code changes | Clear the SHA-1 disk cache (`storage/cache/*.json`) and restart `uvicorn`. |
| Raw text chunks returned instead of AI prose | Add a valid `GROQ_API_KEY` to `.env` and restart `uvicorn`. |
| `Windows` Tesseract / `shm.dll` issues | Keep `paddlepaddle==2.6.2` and `paddleocr==2.10.0` (already pinned in `requirements.txt`); `paddle_ocr.py` handles `torch` import ordering and disables MKL-DNN automatically. |

---

## Known Limitations

- **Estimated vs. Gold Metrics:** Quality percentages displayed internally are estimated signals (confidence + agreement + dictionary ratio). For true measured CER/WER, supply human-typed files in `gold/page_00NN.txt` and run `python -m app.eval.gold_eval`.
- **CPU-Only Latency:** Heavy vision models (`PaddleOCR-VL-1.8`, `TrOCR`) work on CPU without code changes, though processing dense scanned PDFs is substantially faster on a CUDA GPU.
- **Single-Node Queue:** Background jobs currently execute in-process; moving to a dedicated task queue (e.g., Celery/Redis) is a straightforward next step for multi-user deployment.

---

<div align="center">

Built by **Aravind Vemula** · [GitHub @Aravind9913](https://github.com/Aravind9913)

*If you find this project useful, feel free to leave a ⭐ on the repository.*

</div>
