# MY_docparse

4-Tier Waterfall OCR & RAG Pipeline for Court PDFs.

## Project Structure

- `app/main.py` — FastAPI entry point (`upload`, `status`, `ask`, `autofill` APIs)
- `app/config.py` — Thresholds (e.g. `ACCURACY_THRESHOLD=70`), DB & key settings
- `app/db/` — PostgreSQL + pgvector connection pool, models (`summary`, `all_text`, `case_autofill`), and repository queries
- `app/ocr/` — 4-Tier Waterfall (`pdf_native`, `tesseract_ocr`, `paddle_ocr`, `textract_ocr`, `ai_vision_ocr`, `quality_check`)
- `app/pipeline/` — Page processor, multilingual embeddings + chunking, batch summarizer, and court JSON autofill extractor
- `app/rag/` — Query router (`summary` table vs `all_text` table)
- `storage/` — Local temporary workspace (`uploads/`, `temp_pages/`)
- `tests/` — Test scripts for single pages & accuracy checks

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure `.env` with your PostgreSQL URL, AWS credentials, and AI API key.
4. *(Optional, recommended)* Install **Tesseract `tessdata_best`** models for higher scan accuracy:
   - Download `eng.traineddata` (and regional models like `hin.traineddata`, `tel.traineddata`) from `https://github.com/tesseract-ocr/tessdata_best`.
   - Save them into `app/ocr/tessdata_best/` (or set `TESSDATA_BEST_DIR` in `.env`). Tesseract automatically uses them via `--tessdata-dir`.
5. Run the API server:
   ```powershell
   uvicorn app.main:app --reload
   ```
