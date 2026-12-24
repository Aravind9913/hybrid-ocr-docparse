# DocParse AI — Hybrid Local OCR & pgvector RAG

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2016-pgvector-336791?logo=postgresql&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-23%20passed-22c55e)

A **local-first, privacy-friendly PDF extraction and ChatGPT-style RAG workspace** built to handle real-world scanned documents — multi-column layouts, dense marksheets, stamps, faint pencil notes, bilingual Hindi/English pages, and cursive handwriting — on a **4 GB laptop GPU** with **zero mandatory cloud APIs** and **no login required**.

---

## Why This Project Stands Out

- **Smart Multi-Tier OCR Waterfall:** Fast CPU tiers process easy pages in milliseconds; harder scans, tables, and mixed scripts automatically route to **`PaddleOCR-VL-1.8`** (0.9B NaViT + ERNIE VLM) with **`TrOCR`** for cursive handwriting lines and **`PaddleOCR v4` / `Tesseract tessdata_best`** as cross-check referees.
- **12.3× Faster Local VLM Decoding:** Bypassed a `transformers 5.27` `use_cache=False` / `cache` mismatch in `PaddleOCR-VL-1.8` using a direct **`DynamicCache` greedy decode loop** — cutting band inference from **`46.61s` → `3.78s`** (`~24–28 tok/s`, **`~2.11 GB` peak VRAM**).
- **Honest Quality Scoring & Completeness Validation:** Replaces naive engine confidence with a composite score (token probabilities + cross-engine agreement + `SymSpell` dictionary ratio + gibberish/loop penalties) and flags missing words or dropped 2+ digit numbers (`<82%` recall) automatically.
- **Safe Offline Spell Repair:** Uses **`SymSpell`** (82,834 English words + 242,342 bigrams) plus a **2,017-word custom legal/domain vocabulary** (`legal_words.txt`) with strict guards protecting numbers, URLs, short honorifics (`Sr`, `Mr`, `Dr`), 3–6 letter proper nouns (`Rao`, `Seema`, `Rawal`), and acronyms.
- **Dual-Schema `pgvector` RAG:** Stores document text and embeddings in `public`, and isolates conversation history + semantic chat caching (`>= 0.94` cosine similarity) in `chat`.
- **ChatGPT-Style Web UI:** Clean dark/light interface with drag-and-drop PDF upload, live processing progress, page-citation pills that jump straight to the matching page in the Extracted Text reader, document search/delete, and de-duplicated `.txt` / `.md` / `.json` exports.

---

## Architecture

```mermaid
flowchart LR
    A[PDF Upload<br/>FastAPI + PyMuPDF] --> B{Tier 0: Native Text<br/>Coverage & Ink Check}
    B -- Clean layer --> G[SymSpell Repair<br/>& Quality Gate]
    B -- Scanned / Broken --> C{find_marks<br/>Pencil & HSV Stamps}
    C -- Blank --> Z[Skip from Avg<br/>Mark blank]
    C -- Sparse marks --> M[Crop OCR<br/>Paddle v4 + VL-1.8]
    C -- Full page --> D[Tier 1: Tesseract 5.4<br/>tessdata_best eng+hin]
    D --> E[Tier 3: PaddleOCR-VL-1.8<br/>DynamicCache 2.1GB VRAM]
    E --> V{Completeness Gate<br/>Words & Numbers >= 82%}
    V -- Disagrees --> F[Tier 2: PaddleOCR v4<br/>Cross-check & Tie-breaker]
    F --> H[Tier 2.5: TrOCR<br/>Cursive Line Rescue]
    V -- OK --> G
    H --> G
    M --> G
    G --> I[CPU Embeddings<br/>multilingual-e5-small 384-d]
    I --> J[(PostgreSQL + pgvector<br/>public & chat schemas)]
    J --> K[ChatGPT-style RAG UI<br/>& Clean Exports]
```

> **Optional cloud fallbacks** (AWS Textract and Groq Vision) stay **OFF by default** and are strictly capped (`5%` of pages per PDF) when opted in.

---

## Verified Local Results *(AI Vision OFF)*

> **Note:** Quality percentages below are **estimated quality scores** computed from engine/token confidence, dictionary coverage, and gibberish checks — not human-typed gold CER/WER. Run `app.eval.gold_eval` with `gold/page_00NN.txt` for measured CER/WER.

| Document / Page | Before Upgrades | After Upgrades | Highlights |
|---|---|---|---|
| **Constitution of India — P1** | Clipped / missing col | **`99.96%`** (est.) | Dark cover rescued at 400 DPI + 96px padding (`CONSTITUTION OF INDIA`) |
| **Constitution of India — P5** | `82.35%` (`THC`) | **`93.07%`** (`8.99s`) | Preserves Devanagari `सत्यमेव जयते` cleanly |
| **Constitution of India — P7** | Broken native layer | **`97.85%`** (`8.56s`) | Broken PDF text layer rejected; validated `words=91%, nums=100%` |
| **Constitution of India — P9** | `65.53%` | **`96.89%`** | Articles 1–3 & `(a)–(e)` clause markers clean |
| **BHEL Circular (4 pages)** | `88.5%` avg | **`96.88%`** avg | Auto-deskewed; P1 cross-checked by Paddle v4 (`words=99%, nums=100%`) |
| **10th Mark Sheet (1 page)** | `97.54s` / `COLLER` | **`94.93%`** (`39.6s`) | `COLLER → COLLAR` fixed; all marks (`93, 96, 90, 92, 93, 93, 557`) exact |
| **Semester Marksheet — P4** | `33.8%` (rejected) | **`96.11%`** (`33.6s`) | 2-token watermark loop discarded; `Sr. No.: 09354`, `6.05`, `PASS`, `seriously` |

---

## Key Engineering Highlights

| Problem Discovered | Fix Implemented |
|---|---|
| `det_limit_side_len=960` clipped letter tops (`The → Ahe`) | Raised to `3000`, `det_db_thresh=0.18`, `det_db_unclip_ratio=2.2` |
| Adaptive binarization broke thin strokes on aged paper | Added grayscale `soft_enhance()` background flattening (`dilate` + `medianBlur` + `cv2.divide`) |
| Old blank check cropped 11% margins (dropping corner stamps) | Built `find_marks()` (1.5% edge band, `<225` faint pencil threshold, non-yellow HSV stamp mask) |
| `PaddleOCR-VL-1.8` ran at `2.0 tok/s` (`46.61s/band`) | Direct `DynamicCache` greedy decode loop → **`3.78s/band` (12.3× faster)** |
| 2-token watermark loop (`CHINA\n`) dropped P4 to `33.8%` | Upgraded `_detect_repetitive_tokens()` to catch **1–12 token repeating cycles** (`→ 96.11%`) |
| Spell repair skipped 1-word typos (`serously`) or mutated names (`Rao → Ray`) | Removed blanket `>=90%` skip rule; removed `cummulative` typo from `legal_words.txt`; added 2- & 3-letter TitleCase and ALL-CAPS guards |
| Chrome showed stale cached UI | Added `Cache-Control: no-store` on `/` and rebuilt a clean ChatGPT-style interface |
| GPU VRAM exhaustion on 4 GB laptop | Sequential VRAM swapping (`_release_competing_gpu_models()`) + CPU-only embeddings (`multilingual-e5-small`) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend API** | Python `3.11`, FastAPI, Uvicorn, Pydantic Settings |
| **OCR Pipeline** | PyMuPDF, OpenCV, Tesseract `v5.4.0` (`tessdata_best`), PaddleOCR `2.10.0` (`PP-OCRv4`), `PaddleOCR-VL-1.8`, `microsoft/trocr-base-handwritten` |
| **Quality & NLP** | `symspellpy`, `wordfreq`, `rapidfuzz`, `langdetect` (Unicode-script gated) |
| **Embeddings & Summary** | `sentence-transformers` (`intfloat/multilingual-e5-small`, 384-dim on CPU), `sshleifer/distilbart-cnn-12-6` (local) |
| **Database** | PostgreSQL 16 + `pgvector` (Docker) via SQLAlchemy & `psycopg` |
| **Frontend** | Single-file responsive HTML/CSS/JS (ChatGPT-style Dark/Light UI, zero build step, no auth) |
| **Testing** | `pytest` (`23 passed, 0 failed`) |

---

## Database Schema (`my_docparse`)

One PostgreSQL + `pgvector` database with **two isolated schemas**:

- **`public` schema (Documents & metadata):**
  - `documents_summary` — 1 row per PDF, language, page count, avg quality (est.), summary, `vector(384)`
  - `document_all_text` — line-preserving chunks (`1600` chars / `200` overlap), engine, quality %, `vector(384)`
  - `case_autofill` — optional structured legal metadata
  - `ocr_audit_logs` — internal processing trace and `export_meta` (sections, corrections, flags)
- **`chat` schema (Conversations):**
  - `chat_sessions` — chat threads linked per document (`ON DELETE CASCADE`)
  - `chat_messages` — user/assistant turns, cited sources, route used, `vector(384)` (powers `0.94` semantic cache)

---

## Quick Start (Local Setup)

### 1. Start PostgreSQL + `pgvector` in Docker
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

### 2. Install Python Environment
```bash
git clone https://github.com/Aravind9913/hybrid-ocr-docparse.git
cd hybrid-ocr-docparse
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure `.env` & Optional `tessdata_best`
```bash
cp .env.example .env
```
- Leave `GROQ_API_KEY` and AWS keys blank to run **100% locally** (RAG retrieves exact matching chunks with page citations even without an API key; add `GROQ_API_KEY` for natural-language synthesis).
- Install **Tesseract 5.4+** and optionally place `eng.traineddata` / `hin.traineddata` from [tesseract-ocr/tessdata_best](https://github.com/tesseract-ocr/tessdata_best) inside `app/ocr/tessdata_best/`.

### 4. Run the App
```bash
uvicorn app.main:app --reload --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser *(API docs at `http://127.0.0.1:8000/docs`)*.

### 5. Run Tests
```bash
pytest tests/test_ocr_tiers.py -v
```
*(All 23 tests run without needing Docker or cloud API keys.)*

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | ChatGPT-style RAG & Extracted Text web UI |
| `GET` | `/health` | Database, GPU, and pipeline status |
| `POST` | `/documents/upload` | Upload PDF and start background OCR + embedding job |
| `GET` | `/documents/{doc_id}/status` | Live job progress (`ocr → embedding → saving → done`) |
| `GET` | `/documents` | List all parsed documents |
| `DELETE` | `/documents/{doc_id}` | Delete document and cascade-remove chunks & chats |
| `GET` | `/documents/{doc_id}/pages` | Stored chunks with engine & quality metadata |
| `GET` | `/documents/{doc_id}/export?format=txt\|md\|json` | De-duplicated page-level text export + corrections |
| `POST` | `/documents/{doc_id}/ask` | Smart RAG Q&A (chat cache → hybrid pgvector search) |
| `GET` | `/documents/{doc_id}/chats` | List chat sessions for a document |
| `GET` | `/chats/{session_id}/messages` | Load message history & cited sources for a session |

---

## Project Structure

```text
hybrid-ocr-docparse/
├── app/
│   ├── main.py                  # FastAPI entry point & endpoints
│   ├── config.py                # Centralized Pydantic settings
│   ├── static/index.html        # ChatGPT-style RAG & Extracted Text UI
│   ├── db/                      # SQLAlchemy models (public + chat) & pgvector queries
│   ├── ocr/                     # Tesseract, PaddleOCR v4, VL-1.8, TrOCR, SymSpell, cache
│   ├── pipeline/                # Waterfall processor, layout, embeddings, exporter, summarizer
│   ├── rag/query_router.py      # Smart query router & 0.94 semantic chat cache
│   └── eval/                    # CER/WER metrics, gold eval & digital benchmark tools
├── tests/test_ocr_tiers.py      # 23 automated unit & integration tests
├── .env.example                 # Safe configuration template
└── requirements.txt
```

---

## Known Limitations & Future Work

- **Estimated vs. Gold Accuracy:** Without human-typed ground truth (`gold/page_00NN.txt`), displayed scores are estimated quality metrics rather than true CER/WER.
- **CPU Fallback Speed:** Heavy models (`PaddleOCR-VL-1.8`, `TrOCR`) fall back automatically to CPU when CUDA is unavailable, though inference is much faster on GPU (`~30–40s/page` on an RTX 3050 Laptop 4 GB; faster on cloud GPUs).
- **Production Scaling:** Adding a Redis/Celery worker queue for parallel GPU OCR and streaming token responses in chat are natural next steps.

---

## Author

**Aravind Vemula** — GitHub: [@Aravind9913](https://github.com/Aravind9913)

*Built as a local-first exploration of hybrid OCR, vision-language models, and `pgvector` RAG engineering.*
