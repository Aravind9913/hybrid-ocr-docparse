# DocParse AI

**Upload any PDF — scanned, printed, tabular, or handwritten — extract clean text locally, and chat with it in a ChatGPT-style interface powered by PostgreSQL + `pgvector`.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2016-pgvector-336791?style=flat-square&logo=postgresql&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-23%20passed-22c55e?style=flat-square)

---

## What It Does

DocParse AI takes tough PDFs that break normal PDF readers and turns them into searchable, citable knowledge:

- **Automatic multi-tier OCR waterfall** — extracts native text when clean, runs `Tesseract tessdata_best`, `PaddleOCR v4`, `PaddleOCR-VL-1.8`, and `TrOCR` for scanned/table/handwritten pages, and seamlessly triggers optional vision fallback automatically in the backend when a page still scores low (no manual AI toggle exposed to users).
- **ChatGPT-style RAG interface** — dark/light mode, drag-and-drop upload, live page progress, **rendered LaTeX math equations** (KaTeX + offline Unicode fallback), Markdown tables, clickable `[Page X]` citation pills that jump straight to the matching page in the text reader, and zero login required.
- **Built for real hardware** — runs smoothly on a **4 GB laptop GPU** (sequential VRAM swapping + CPU-only embeddings) with automatic CPU fallback when CUDA is unavailable.
- **Clean exports** — download page-level, de-duplicated text as `.txt`, `.md`, or `.json` (without overlapping RAG chunks).

---

## How It Works

```text
PDF Upload
   │
   ├─► Tier 0: Native PDF text check (rejects broken/missing hidden OCR layers)
   ├─► Marks & Blank check (preserves faint pencil notes & colored stamps via HSV)
   ├─► Tier 1: Tesseract 5.4 (tessdata_best, eng + hin) — fast baseline & validator
   ├─► Tier 2: PaddleOCR-VL-1.8 (0.9B VLM, DynamicCache loop ~3.78s/band, 2.1 GB VRAM)
   ├─► Validation Gate (>= 82% word & number recall vs Tesseract)
   │      └─► Disagreement? Auto cross-check with PaddleOCR v4 (+ TrOCR for cursive lines)
   ├─► Low quality after local tiers? Automatic backend fallback (when API key is set)
   ├─► Offline SymSpell repair (82k English + 242k bigrams + 2k legal words, name-safe guards)
   │
   ▼
CPU Embeddings (multilingual-e5-small, 384-dim)
   │
   ▼
PostgreSQL 16 + pgvector
   ├── public schema  ──► documents_summary, document_all_text, ocr_audit_logs
   └── chat schema    ──► chat_sessions, chat_messages (0.94 semantic reply cache)
   │
   ▼
ChatGPT-style RAG UI  &  Extracted Text Reader  &  TXT / MD / JSON Exports
```

---

## Highlights & Measured Improvements

- **12.3× faster `PaddleOCR-VL-1.8` inference** — bypassed a `transformers` KV-cache mismatch with a custom `DynamicCache` greedy decode loop (`46.61s → 3.78s/band`, `~2.11 GB` peak VRAM).
- **Loop & garbage protection** — 1–12 token cycle detector catches repeating watermark loops automatically (lifting a semester marksheet page from **`33.8%` → `96.11%`** est. quality), and pages scoring `<50%` are flagged instead of polluting RAG.
- **Name-safe spelling repair** — fixes missing period spaces, ALL-CAPS OCR typos, and single-word errors while protecting numbers, URLs, honorifics (`Sr`, `Mr`, `Dr`), and proper nouns (`Rao`, `Seema`, `Rawal`, `Pidugralla`).
- **Dual-schema `pgvector` memory** — keeps permanent document chunks cleanly separated from conversation history and semantic cache vectors.

| Sample Document | Quality Score *(est.)* | Notes |
|---|---|---|
| Research Paper (`Attention Is All You Need`) | High (`≥ 94%`) | Native text + LaTeX math rendered cleanly in chat |
| Constitution of India (`P1, P5, P7, P9`) | `93.1% – 99.9%` | Preserves `सत्यमेव जयते`, Preamble & Articles 1–3 |
| BHEL Scanned Circular (4 pages) | `96.9%` avg | Auto-deskewed; cross-checked by PaddleOCR v4 |
| Academic Marksheet (`P4`) | `96.1%` | Repeating watermark loop discarded cleanly |

> *Quality scores are **estimated** metrics (token probability + cross-engine agreement + dictionary ratio). For measured CER/WER against human-typed ground truth, place reference files in `gold/` and run `python -m app.eval.gold_eval`.*

---

## Quick Start

### 1. Start PostgreSQL with `pgvector`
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

### 2. Install Dependencies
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
- Leave `GROQ_API_KEY` empty to run **100% locally** (chat returns exact retrieved chunks with page citations).
- Set `GROQ_API_KEY` in `.env` for natural-language RAG answers and seamless automatic low-quality page fallback.
- Install **Tesseract 5.4+** and optionally add `eng.traineddata` / `hin.traineddata` from [tesseract-ocr/tessdata_best](https://github.com/tesseract-ocr/tessdata_best) into `app/ocr/tessdata_best/`.

### 4. Launch & Open
```bash
uvicorn app.main:app --reload --port 8000
```
- **Web App:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### 5. Run Tests
```bash
pytest tests/test_ocr_tiers.py -v
```

---

## Tech Stack

| Category | Tools |
|---|---|
| **API & UI** | FastAPI, Uvicorn, Pydantic, HTML/CSS/JS + KaTeX |
| **OCR & Vision** | PyMuPDF, OpenCV, Tesseract `5.4` (`tessdata_best`), PaddleOCR `2.10` (`PP-OCRv4`), `PaddleOCR-VL-1.8`, `TrOCR` |
| **Text & NLP** | `symspellpy`, `wordfreq`, `rapidfuzz`, `langdetect`, `distilbart-cnn-12-6` |
| **RAG & DB** | `sentence-transformers` (`multilingual-e5-small`), PostgreSQL 16 + `pgvector`, SQLAlchemy, `psycopg` |
| **Testing** | `pytest` (**23/23 passing**) |

---

## Project Layout

```text
app/
├── main.py                # FastAPI routes & background PDF jobs
├── config.py              # Environment-driven settings
├── static/index.html      # ChatGPT-style UI (Chat + Extracted Text + KaTeX)
├── db/                    # PostgreSQL + pgvector schemas (public & chat)
├── ocr/                   # Tesseract, PaddleOCR v4, VL-1.8, TrOCR, SymSpell, cache
├── pipeline/              # Waterfall processor, layout, embeddings, exporter
├── rag/query_router.py    # Semantic chat cache & hybrid vector/keyword search
└── eval/                  # CER/WER evaluation scripts
tests/test_ocr_tiers.py    # 23 automated unit & integration tests
.env.example               # Configuration template
```

---

## Author

**Aravind Vemula** — [github.com/Aravind9913](https://github.com/Aravind9913)
