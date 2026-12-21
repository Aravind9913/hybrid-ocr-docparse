# `MY_docparse` — Complete Engineering Handbook (Zero-to-Final Guide)

**Project Location:** `D:\MY_docparse`  
**Stack:** FastAPI + PyMuPDF + Tesseract + PaddleOCR + Microsoft TrOCR + GOT-OCR 2.0 + DistilBART + SymSpell + PostgreSQL 16 (`pgvector` in Docker) + Smart RAG Router  
**Hardware Target:** Windows Laptop GPU — NVIDIA GeForce RTX 3050 (`4.0 GB` VRAM) + CPU + Local Docker  
**Date:** December 14, 2026  

---

## 1. What `MY_docparse` Is & Why We Built It

`MY_docparse` is a **100% local, zero-API document parsing and Q&A (RAG) system**. It takes tough real-world PDFs—digital court orders, noisy scanned documents, dense academic marksheet tables, corner-stamped back pages, and 1950 ornamental handwritten calligraphy—extracts clean structured text locally, stores chunks and embeddings inside PostgreSQL (`pgvector`), creates a zero-API document summary, and answers follow-up questions with page citations.

### The Core Problems Your CTO Wanted Explored
1. **Minimize (or eliminate) paid AI API calls:** In early versions, almost every scanned page missed the threshold and hit Groq Vision API, burning quota and crashing on 4 MB image limits. Everything critical had to work **free and locally** (`ENABLE_AI_VISION=False`, `SUMMARY_PROVIDER="local"`).
2. **Make handwritten cursive & scanned tables readable:** Old extraction produced "alien language" (`"Ahe"`, `"lo"`, `"Ihis Pnl"`, symbol loops) on handwriting and missed failed subjects on tabular marksheets.
3. **Be honest about accuracy without ground truth:** Your CTO asked *"How are you measuring accuracy when you don't have typed ground-truth papers?"* We had to stop calling raw model confidence "accuracy" and replace it with honest estimated quality + real `CER/WER` evaluation tooling.
4. **Fit on 4 GB VRAM:** Heavy vision/language models cannot collide on a 4 GB laptop GPU.

---

## 2. Models vs. Python Libraries vs. Dictionaries (Simple English Guide)

Before tomorrow's meeting, be 100% clear on **which components are Neural AI Models** and **which components are Python Modules / Math / Word Lists** (your CTO will definitely test this!):

### A. Python Modules, Dictionaries & Algorithms (NOT AI Models — Fast CPU Code)
| Component | File / Package | What It Actually Is (Simple English) | Why We Use It |
| :--- | :--- | :--- | :--- |
| **`symspellpy`** + `frequency_dictionary_en_82_765.txt` | Python package (`symspellpy`) inside `app/ocr/quality_check.py` | **NOT a neural AI model.** It is a super-fast Python spell-checking algorithm (**Symmetric Delete**) loaded with an **82,765-word English word frequency list** (`.txt` file). | 1) Checks what % of extracted words are real English words (`dictionary_ratio`).<br/>2) Repairs 1–2 character OCR typos (like `conlexl` → `context`, `Ahe` → `The`) while skipping numbers & ALL-CAPS IDs. |
| **`legal_words.txt`** | Custom `.txt` file at `app/ocr/legal_words.txt` | **Plain text vocabulary file** containing legal & constitutional terms (like `jurisdiction`, `petitioner`, `Constitution`, `discrimination`, `Parliament`, `Article`). | Standard English dictionaries drop or overwrite rare legal words. Having `legal_words.txt` lets us measure domain quality accurately and protects legal words during OCR merging. |
| **`difflib` & `rapidfuzz`** | Python stdlib + `rapidfuzz` package | **String comparison algorithms** (`SequenceMatcher` & Levenshtein edit similarity). | Aligns PaddleOCR words and TrOCR words slot-by-slot on the same line, measures agreement %, and fuzzy-matches optional reference texts. |
| **`OpenCV` (`cv2`) & `NumPy`** | Image-processing libraries (`app/ocr/pdf_native.py`) | **Computer vision math operations** (grayscale division, median blur, HSV color thresholding, morphological open/close, connected components). | Flattens uneven yellow aged paper (`soft_enhance`), erases straight borders, finds faint pencil & colored corner stamps (`find_marks`), and crops left clause margins. |
| **`PyMuPDF` (`pymupdf`)** | PDF engine | Fast C-backed Python PDF library. | Checks if a PDF already has embedded text (`Tier 0`), checks native image resolution (`get_image_info`), and renders pages to PNG at `250–400 DPI`. |
| **`langdetect`** | Statistical character n-gram library | Small statistical script/language guesser (NOT an LLM). | Only called **after** our Unicode range detector confirms script AND quality score passes `>= 50%` (stops noisy OCR from being labeled `hu` or `tl`). |
| **`SQLAlchemy` + `psycopg2` + `pgvector`** | DB ORM + PostgreSQL driver | Python database client + PostgreSQL vector extension (`docker: pgvector/pgvector:pg16`). | Stores summaries, page chunks, structured fields, audit logs, chat history, and 384-dim embeddings in PostgreSQL. |

### B. Actual AI / Machine Learning Models Used Locally
| Model | Exact ID / Engine | Type & Hardware | What It Does in `MY_docparse` |
| :--- | :--- | :--- | :--- |
| **Tesseract OCR** | System `tesseract.exe` (`--psm 6`, `--psm 7`, `--dpi 300`) | Classic LSTM OCR engine (CPU) | **Tier 1:** Fast reader for clean typed scans (e.g. `forensic_cursive_ocr_stress_test_12_pages` at ~5s/page), Preamble pages, and left-margin 90px clause marker crops. |
| **PaddleOCR** | `PaddleOCR` (`PP-OCRv4` mobile det + rec, `use_gpu=False`, `enable_mkldnn=False`) | Two-stage Deep Learning OCR: DBNet text box detector + CRNN recognizer (CPU) | **Tier 2:** Excels on dense printed text, tables/marksheets (`12/12` pages on student marksheets), AND detects bounding boxes (`x1, y1, x2, y2`) for every handwritten line so TrOCR knows where to read. |
| **Microsoft TrOCR** | `microsoft/trocr-base-handwritten` (supports `large` via config) | **Vision-Encoder-Decoder Transformer** (`1.33 GB`, runs in `FP16` on RTX 3050 4 GB GPU) | **Tier 2.5:** Specifically trained on handwritten cursive ink. Reads **one cropped line image at a time** (batched `batch_size=4`, `num_beams=2`) and returns real per-token probabilities (`output_scores=True`). |
| **GOT-OCR 2.0** | `stepfun-ai/GOT-OCR-2.0-hf` | General OCR Theory Vision-Language Transformer (`BF16` on GPU) | **Tier 3:** Used mainly on **cropped regions** (`use_patches=True`, stamps, marks, fallback) rather than squeezing dense 40-line manuscript pages. |
| **Multilingual E5** | `intfloat/multilingual-e5-small` | Sentence Embedding Transformer (**384 dimensions**, runs strictly on **CPU**) | Converts text passages (`"passage: ..."`) and questions (`"query: ..."`) into normalized 384-float vectors for `pgvector` search, semantic chat cache, AND key-sentence selection in summarization. |
| **DistilBART CNN** | `sshleifer/distilbart-cnn-12-6` (`D:\hf_cache\models\distilbart-cnn-12-6`) | **Encoder-Decoder Abstractive Summarization Transformer** (`1.16 GB`, ~650 MB VRAM in `FP16`) | Generates crisp **Executive Overview** summaries locally with **zero API calls**. Chosen over `Qwen2.5-1.5B-Instruct` after live testing proved `1.5B` chat LLMs hallucinate fake articles & number loops. |
| **DistilBERT (Optional)** | `distilbert-base-uncased` (`ENABLE_MASKED_LM_CORRECTION=False` by default) | Masked Language Model (CPU only) | Optional candidate re-ranker in `app/ocr/context_corrector.py` for low-confidence words. |
| **Optional Cloud AI (Off by Default)** | Groq (`openai/gpt-oss-120b` text, `llama-4-scout-17b-16e-instruct` vision) & AWS Textract | External Cloud APIs | Kept strictly optional (`ENABLE_AI_VISION`, `AI_BUDGET_PAGE_PCT=0.05`, `SUMMARY_PROVIDER="local"`). Extraction & summarization run completely free without them. |

---

## 3. Complete Folder & File Architecture (`D:\MY_docparse`)

* `app/main.py` — FastAPI server, background upload ingestion job (`_JOBS`), endpoints (`/documents/upload`, `/export`, `/logs`, `/ask`, `/autofill`).
* `app/config.py` — Pydantic `Settings` class loading configuration from `.env` (threshold defaults, DPI, TrOCR/GOT/DistilBART settings, `SUMMARY_PROVIDER="local"`, `OCR_CACHE_ENABLED`, paths).
* `app/static/index.html` — Single-page dashboard with Upload, Summary, Page-by-Page Text & Quality Score, CTO Audit Logs (with CSV & `.log` download), and Ask Document (Smart Router).
* **OCR Modules (`app/ocr/`):**
  * `pdf_native.py` — Tier 0 native text extraction, `validate_native_against_scan()`, `best_render_dpi()`, `soft_enhance()`, `remove_borders_and_crop()`, `find_marks()`, `has_table_or_ruling_boxes()`, `is_dark_cover_page()`, `prepare_title_page_for_ocr()`.
  * `tesseract_ocr.py` — Tier 1 Tesseract (`image_to_data`, `--dpi 300`, `--psm 6`, `tessdata_best` support, SHA-1 cache).
  * `paddle_ocr.py` — Tier 2 PaddleOCR (`det_limit_side_len=3000`, `2400` fallback, `det_db_thresh=0.18`, `det_db_unclip_ratio=2.2`, horizontal strip overlap + `_deduplicate_strip_records()`).
  * `trocr_ocr.py` — Tier 2.5 Paddle line detection + GPU FP16 batched TrOCR recognition + word-by-word hybrid merger (`difflib`/`rapidfuzz` + `legal_words.txt` + length guard `0.6–1.6`) + `unload_trocr_model()`.
  * `got_ocr.py` — Tier 3 GOT-OCR 2.0 (`crop_to_patches=True` on crops/stamps, raw failure logging) + `unload_got_model()`.
  * `clause_markers.py` — Left ~90px margin crop + Tesseract `--psm 7` whitelist `()abcdivx0123456789.` + sequence repair (`was/var/dis/ii` -> `(a)/(b)/(c)/(1)/(2)`).
  * `context_corrector.py` — Optional CPU `distilbert-base-uncased` MaskedLM candidate re-ranker (`ENABLE_MASKED_LM_CORRECTION`).
  * `reference_aligner.py` — Optional fuzzy line aligner against `reference_texts/`.
  * `quality_check.py` — `symspellpy` loader, `legal_words.txt` loader, `dictionary_ratio()`, `repair_text()`, `_gibberish_multiplier()`, `score_text_quality()`, `score_neural_ocr_quality()`, `detect_script()`, `DocumentLanguageLock`.
  * `cache.py` — SHA-1 image hash disk cache under `storage/cache/`.
  * `textract_ocr.py` / `ai_vision_ocr.py` — Optional Tier 4 AWS Textract & Tier 5 Groq Vision (JPEG `<=1600px` resize, 5% page budget cap).
* **Pipeline & Database (`app/pipeline/`, `app/db/`, `app/rag/`):**
  * `pipeline/processor.py` — Main page-by-page waterfall orchestrator (`process_pdf_waterfall`, `pages: list[int]` filter, `is_usable_page`, `build_audit_csv`, `build_audit_trace_text`).
  * `pipeline/layout.py` — Groups lines into `headings`, `body`, `margin_notes` (`[Margin: ...]`), `stamps`, `tables`, `marks_meta`.
  * `pipeline/embeddings.py` — Line-preserving `chunk_page_text()`, overlap-free `reassemble_page_chunks()`, CPU `intfloat/multilingual-e5-small` embeddings.
  * `pipeline/summarizer.py` — Zero-API hybrid local summarizer (`detect_document_type`, `_extract_verified_facts`, `_rank_semantic_lines`, `distilbart-cnn-12-6`, optional local Ollama, GPU VRAM cleanup).
  * `pipeline/autofill.py` — Free regex extraction (`_rule_based_autofill`) + optional Groq fallback.
  * `pipeline/exporter.py` — Page-level deduplicated export (`txt` / `json` / `md`).
  * `db/connection.py`, `db/models.py`, `db/repository.py` — SQLAlchemy + PostgreSQL `pgvector` schema (`public` & `chat` schemas).
  * `rag/query_router.py` — Chat semantic cache + route decision + vector/keyword hybrid retrieval + Groq answer synthesis.
* **Evaluation (`app/eval/`):**
  * `gold_eval.py`, `metrics.py`, `calibration_report.py`, `digital_benchmark.py`, `synthetic_handwriting.py`.

---

## 4. Complete Chronological History: Every Issue We Faced & How We Solved It

| # | Issue / Error We Hit | Why It Happened (Root Cause) | Exact Fix Applied |
| :--- | :--- | :--- | :--- |
| **1** | **Groq `413 Payload Too Large` & Cost Burn** | Raw 200+ DPI PNGs exceeded Groq's 4 MB API limit; most pages fell below threshold and triggered AI calls. | Resized AI images to JPEG `<= 1600px`, capped AI Vision at `5%` of pages (`AI_BUDGET_PAGE_PCT=0.05`), counted only successful calls, and made local tiers run cleanly with `ENABLE_AI_VISION=False`. |
| **2** | **"Alien Language" From Native PDF Layer** | Scanned PDFs often embed a corrupt invisible OCR text layer (`SOVEREIGN DE 0— CRATIC EP IC` on Page 7). Tier 0 accepted it blindly. | Built `validate_native_against_scan()`: compares native coverage vs. Paddle line count & page ink + uppercase fragment checks. Rejects broken native layers (`<70%`) and runs OCR. |
| **3** | **PaddleOCR Chopped Letter Tops** (`"The" -> "Ahe"`, `"to" -> "lo"`, `"this Part" -> "Ihis Pnl"`) | Default `det_limit_side_len=960` shrank ~2339px pages down to 960px, cramping detection boxes. | Set `det_limit_side_len=3000` (`2400` fallback), `det_limit_type="max"`, `det_db_thresh=0.18`, `det_db_box_thresh=0.42`, `det_db_unclip_ratio=2.2` + horizontal strip deduplication. |
| **4** | **Adaptive Binarization Broke Thin Cursive** | Harsh black-and-white thresholding erased thin pen loops before PaddleOCR and GOT-OCR saw them. | Created `soft_enhance()`: flattens uneven aged paper (`15x15` dilate + `medianBlur(31)` + `cv2.divide`) + mild unsharp mask, keeping **grayscale** for deep learning OCR. |
| **5** | **Fake Confidence Scores (`84.87%` on Garbage)** | Engine confidence measures neural certainty, not whether words are real English. | Replaced fake "accuracy" with `quality_score (estimated) = (0.35 * engine_conf + 65 * dictionary_ratio) * gibberish_multiplier` using `symspellpy` + `legal_words.txt`. |
| **6** | **Blank Detector Deleted Stamps & `NO_TEXT_NOISE` Faked 100%** | Old blank detector trimmed 11% borders (losing corner stamps) and turned failed 0-line Paddle pages into `[Blank Page]` at `100%`. | Replaced with `find_marks()` (1.5% edge trim, faint ink `<225`, HSV stamp mask), removed `NO_TEXT_NOISE`, excluded `blank`/`no_text` from average, rejected `<50%` (`MIN_ACCEPT_QUALITY`) into `needs_review`. |
| **7** | **GOT-OCR 2.0 Returned 0% or Hallucinated LaTeX** | Squeezing a dense 40-line manuscript page into ~1024px made tiny handwriting unreadable; GOT hallucinated equations on Page 19. | Enabled `crop_to_patches=True`, restricted GOT mainly to **crops** (stamps/marks/fallback), and routed full handwritten pages to `PaddleOCR + TrOCR`. |
| **8** | **Circular TrOCR Line Ranking Replaced Legal Words** (`"title" -> "little"`, `"Part" -> "Plant"`) | Old line ranker rewarded common dictionary words and gave TrOCR a hardcoded `84%` confidence. | Enabled real TrOCR token probabilities (`output_scores`), aligned Paddle & TrOCR word-by-word via `difflib`/`rapidfuzz`, protected `legal_words.txt`, enforced `0.6–1.6` length ratio, flagged `[?word]`. |
| **9** | **Clause Markers Misread as Words** (`(a)(b)(c)` → `was`, `var`, `dis`, `ii`) | Small margin markers distorted inside full-line crops. | Built `clause_markers.py`: crops left ~90px, runs Tesseract `--psm 7` whitelist `()abcdivx0123456789.`, repairs misreads when sequence expects `(a)->(b)->(c)`. |
| **10** | **Margin Notes Mixed With Body & Cover Letter Clipped** (`ONSTITUTION`) | Marginalia merged into body text; dark borders touched cover titles. | Built `layout.py` separating `headings`, `body`, `[Margin: ...]`, `stamps`, `marks_meta`; added `400 DPI + 96px` padding title rescue (Cover `P1` jumped to `99.96%`). |
| **11** | **Wrong `langdetect` (`hu`, `tl`, `so`) & Slow Reruns** | Noisy OCR symbols fooled statistical `langdetect`; full reruns re-processed everything. | Added Unicode script detection + `DocumentLanguageLock` after 5 pages `>=70%`; added SHA-1 disk cache (`storage/cache`); auto-classified handwritten docs after 3 pages to skip Tesseract & 350 DPI retry. |
| **12** | **Duplicate Chunks in Export & Marksheets Sem V/VI Failure** | Overlapping RAG chunks repeated text; table pages failed Tesseract, making RAG count only 1–2 failed subjects instead of 4. | Added deduplicated page-level `/documents/{id}/export` (`txt|json|md`), `reassemble_page_chunks()`, and forced Paddle verification on detected tables (`12/12` marksheet pages passed at `91.01%`). |
| **13** | **Windows Environment & GPU Bugs** | `shm.dll WinError 127`, `CUDA: False` after `requirements.txt`, C-drive full, `hf-xet` silent stall at 0 MB. | Imported `torch` before `paddleocr`, disabled `mkldnn`, installed PyTorch `cu128`, moved Hugging Face cache to `HF_HOME=D:\hf_cache`, disabled `xet` / used `curl.exe`. |
| **14** | **Zero-API Summarization Hallucinations (`Qwen2.5-1.5B` vs `DistilBART`)** | Tested `Qwen/Qwen2.5-1.5B-Instruct` live today: it looped `0/112.00` on marksheet tables and hallucinated fake Constitution articles (`Article 12: vice-president's duties`). | Built `summarizer.py` with **domain auto-detection**, **deterministic verified fact cards** (100% grounded), **CPU E5 semantic ranking**, and **`sshleifer/distilbart-cnn-12-6`** (`~650 MB` FP16 VRAM, 4–13s, zero outside hallucinations). |

---

## 5. Deep Dive: How Each Part Works Under the Hood

### 5.1 Page-by-Page OCR Waterfall (`app/pipeline/processor.py`)
For each page in a PDF:
1. **Tier 0 (Native Text Validation):** Extracts embedded PDF text with PyMuPDF. `validate_native_against_scan()` checks ink pixels & Paddle line counts. If native coverage `<60%`, quality `<70%`, or broken uppercase fragments appear (like Page 7 Preamble), native text is **discarded**.
2. **Dynamic Render (`best_render_dpi`):** Inspects embedded image DPI (`250–400 DPI`), renders to PNG, and cleans dark borders (`remove_borders_and_crop`). If dark cover/title (`is_dark_cover_page`), runs `prepare_title_page_for_ocr()` at **400 DPI + 96px padding**.
3. **Blank & Mark Check (`find_marks`):**
   * Trims only a **1.5%** edge scanner margin.
   * Detects faint pencil ink (flattened gray `< 225`) AND colored stamp ink (`HSV saturation > 80`, `value > 60`, excluding yellow paper hue `10–35`).
   * Removes long horizontal/vertical lines (>25% page dimension), joins nearby strokes with a `9x25` morphological close, keeps boxes `area > 400`.
   * **0 boxes** → `status="blank"` (`[Blank Page]`, excluded from document average).
   * **Sparse boxes** → `status="marks"`: crops up to 6 largest boxes (+20px padding, upscaled height >=64px), runs Paddle + GOT-OCR on the crops, labels readable text `[Stamp/Handwriting] ...`, stores unreadable artwork in `marks_meta` only (never into text/embeddings).
4. **Tier 1 (Tesseract):** Runs `image_to_data` (`--dpi 300`, `--psm 6`), skips automatically on later pages once `CLASSIFY_HANDWRITTEN_AFTER_PAGES=3` triggers. If page has table rulings (`has_table_or_ruling_boxes`), proceeds to verify with PaddleOCR.
5. **Tier 2 (PaddleOCR):** Runs full-resolution grayscale `soft_enhance()` detection + recognition. If score `< 70%` and document isn't handwritten-locked, re-renders at `350 DPI` (`PDF_RETRY_DPI`) and retries.
6. **Tier 2.5 (`Paddle + TrOCR` Hybrid):** If best score `< 70%` (or handwritten mode), feeds Paddle's line boxes into `microsoft/trocr-base-handwritten` (FP16 on RTX 3050 GPU) and merges word-by-word.
7. **Tier 3 (`GOT-OCR 2.0`):** Runs selectively on crops/stamps or fallback when score stays low (`crop_to_patches=True`).
8. **Optional Tier 4/5 (`Textract` / `Groq Vision`):** Skipped when `ENABLE_AI_VISION=False` or no AWS keys; when enabled, AI Vision is capped at `5%` of pages and resized `<=1600px` JPEG.
9. **Post-OCR Polish & Gate:**
   * Clause marker recovery (`clause_markers.py`)
   * Layout grouping (`layout.py`: `headings`, `body`, `[Margin: ...]`, `stamps`, `marks_meta`)
   * Safe `symspellpy` spell repair (raw text kept in audit log; numbers & ALL-CAPS skipped)
   * **Quality Gate (`MIN_ACCEPT_QUALITY = 50.0`):** If final score `< 50.0%`, `status="needs_review"`, searchable `text=""`, excluded from embeddings, summary, autofill, and RAG.

### 5.2 How `PaddleOCR + TrOCR` Hybrid Merge Works (`app/ocr/trocr_ocr.py`)
1. PaddleOCR finds every line bounding box (`x1, y1, x2, y2`) on the flattened grayscale page and outputs its word guesses + per-word confidences.
2. Each line crop is fed in batches (`TROCR_BATCH_SIZE=4`, `TROCR_NUM_BEAMS=2`, `FP16`) to `microsoft/trocr-base-handwritten` with `output_scores=True`. We compute real geometric mean token probabilities instead of a fixed constant.
3. `difflib.SequenceMatcher` + `rapidfuzz` align Paddle's words vs. TrOCR's words on each line:
   * **Length-ratio guard (`0.6–1.6`):** Rejects degenerate autoregressive TrOCR loops or truncated outputs.
   * **Numeric/ID rule:** Digits always follow the higher-confidence engine.
   * **Legal lexicon shield (`legal_words.txt`):** Protects legal words (`Part`, `title`, `discrimination`) from being replaced by common lookalikes (`Plant`, `little`).
   * **Dictionary & Confidence fusion:** Picks valid dictionary words over OCR garbles; unknown low-confidence words stay flagged `[?word]` and every change is recorded in `corrections`.

### 5.3 How Quality & Accuracy Scores Are Calculated (`quality_check.py` & `gold_eval.py`)
* **When there is NO Ground Truth (`quality_score (estimated)`):**
  * **Tesseract / Paddle / Native:**  
    `quality_score (estimated) = (0.35 * engine_confidence + 65 * dictionary_ratio) * gibberish_multiplier`
  * **Neural Hybrid (`paddle+trocr`):**  
    `score_neural_ocr_quality()` combines **mean token probability** + **Paddle/TrOCR cross-engine word agreement %** + **dictionary/legal-word ratio** multiplied by `_gibberish_multiplier` (which slashes repeated character/word/line loops, tiny-token spam, and symbol junk).
  * Scores are **always labeled `estimated`**, never fake accuracy.
* **When Ground Truth Exists (`app/eval/gold_eval.py`):**
  * Export drafts (`python -m app.eval.gold_eval export --pdf <file.pdf> --gold-dir gold`), correct typed text into `gold/page_00NN.txt`, and run `score` to compute exact **CER** (Character Error Rate) and **WER** (Word Error Rate). *(As of Dec 14, 2026, `gold/` has not been populated yet, so all live scores are `estimated`.)*

### 5.4 How Zero-API Summarization Works (`app/pipeline/summarizer.py`)
1. **Vram Handoff:** `release_ocr_vram()` calls `unload_trocr_model()` and `unload_got_model()` + `torch.cuda.empty_cache()` so downstream summarization safely uses the 4 GB GPU, then `unload_local_summary_model()` frees VRAM afterward.
2. **Domain Auto-Detection (`detect_document_type`):** Classifies pages into `academic_transcript`, `constitution_or_statute`, `court_judgment_or_petition`, or `general_document` so non-litigation PDFs are never mislabeled `"legal brief"`.
3. **Deterministic Verified Key Facts (`_extract_verified_facts`):**
   * For transcripts/marksheets: extracts student, enrollment no., institute, branch, every `| F |` failed course with `[Page N]`, `PASS` pages, Progressive CGPA, and Final Award CGPA directly via regex (zero LLM number corruption).
   * For statutes/court orders: extracts Part/Article headings, `[Stamp/Handwriting]` entries, or rule-based court fields (`_rule_based_autofill`).
4. **CPU E5 Semantic Excerpts (`_rank_semantic_lines`):** Ranks clean sentences (`dictionary_ratio >= 0.72`) evenly across **all** usable pages using `intfloat/multilingual-e5-small` cosine similarity + structural heading boosts.
5. **Neural Overview (`sshleifer/distilbart-cnn-12-6` or Optional Awake Ollama):**
   * Checks if local Ollama is already listening on `127.0.0.1:11434` (`1.2s` timeout—never spawns or blocks).
   * Otherwise loads `sshleifer/distilbart-cnn-12-6` (`AutoModelForSeq2SeqLM`, `FP16` on GPU ~650 MB VRAM, `num_beams=4`) from `D:\hf_cache\models\distilbart-cnn-12-6` and compresses clean prose paragraphs into an **Executive Overview** (`0` external API calls).

---

## 6. How Storage, `pgvector`, Separate Conversations & Retrieval Work

### 6.1 Why We Use Docker (`pgvector/pgvector:pg16` as `docparse-pg`)
* Installing the `pgvector` C extension on native Windows PostgreSQL requires compiling against exact Visual Studio C++ build tools and PG headers.
* The official Docker image `pgvector/pgvector:pg16` comes with **PostgreSQL 16 + `pgvector`** pre-built and ready on port `5432`, completely isolated from Windows services, easy to start (`docker start docparse-pg`) and back up (`pg_dump` / `\copy`).

### 6.2 How Text Is Chunked & Embedded Locally (`app/pipeline/embeddings.py`)
* **Line-preserving chunking (`chunk_page_text`):** Keeps newlines and table `|` rows intact (`max_chars=1600`, `overlap=200` carrying whole trailing lines into the next chunk so rows aren't split mid-word).
* **De-duplication (`reassemble_page_chunks`):** When exporting or loading full pages for counting questions, overlapping prefix/suffix lines are stitched back cleanly so text is never duplicated.
* **What Gets Embedded vs. Excluded (`app/main.py`):**
  * Only pages passing `is_usable_page(page)` (not `blank`, not `no_text`, not `needs_review` `< 50%`, not `[Mark detected ... unreadable]`) are vectorized! Empty/needs_review rows keep `text_embedding = NULL` so OCR junk never pollutes vector search.
* **Embedding Model (`intfloat/multilingual-e5-small`):**
  * Runs strictly on **CPU** (`device="cpu"`, `batch_size=32`) to preserve all 4 GB GPU VRAM for vision/summarization models.
  * Produces **384-dimensional normalized float vectors** (`Vector(384)`).
  * Uses E5 asymmetric prefixes: `"passage: <text>"` when storing document chunks/summaries, and `"query: <question>"` when embedding user questions.

### 6.3 Exact Separation of Schemas & Tables (`app/db/models.py`)
We keep **document knowledge** and **conversation memory** cleanly separated into **2 PostgreSQL schemas (`public` vs `chat`)** and **6 tables**:

#### Schema 1: `public` (Document Storage — 4 Tables)
1. **`public.documents_summary`** *(1 row per uploaded PDF)*
   * Columns: `doc_id` (UUID PK), `file_name`, `detected_language`, `total_pages`, `avg_accuracy_pct` (estimated quality), `tier_stats` (JSON engine counts), `summary_text` (our zero-API local summary), `summary_embedding` (`Vector(384)`), `created_at`.
2. **`public.document_all_text`** *(1 or more chunks per PDF page)*
   * Columns: `id` (PK), `doc_id` (FK → `documents_summary`), `page_number`, `chunk_index`, `detected_language`, `ocr_engine_used`, `accuracy_pct`, `full_text`, `text_embedding` (`Vector(384)`).
   * Unusable pages (`blank`, `needs_review`) store no searchable vector (`text_embedding = NULL`).
3. **`public.case_autofill`** *(1 row per PDF)*
   * Columns: `doc_id` (PK/FK), `case_number`, `court_name`, `judge_names` (JSON), `petitioner`, `respondent`, `advocates` (JSON), `filing_date`, `order_date`, `next_hearing_date`, `acts_and_sections` (JSON), `case_status_or_outcome`, `raw_json`.
4. **`public.ocr_audit_logs`** *(1 row per page for CTO inspection)*
   * Columns: `id`, `doc_id` (FK), `page_number`, `attempts` (JSON holding every tier score attempted, DPI retries, plus `export_meta` with headings/margins/stamps/marks_meta/flagged_words/corrections), `winner_engine`, `final_accuracy_pct`, `detected_language`, `duration_ms`, `notes`, `created_at`.

#### Schema 2: `chat` (Separate Conversation & Cache Memory — 2 Tables)
5. **`chat.chat_sessions`**
   * Columns: `session_id` (UUID PK), `doc_id` (FK → `documents_summary`), `title`, `created_at`.
6. **`chat.chat_messages`**
   * Columns: `id` (PK), `session_id` (FK → `chat_sessions`), `doc_id`, `role` (`"user"` or `"assistant"`), `route_used` (`"documents_summary"`, `"document_all_text"`, or `"chat_cache"`), `content`, `sources` (JSON page/chunk metadata), **`message_embedding` (`Vector(384)`)**, `created_at`.
   * *Why separate schema?* User questions and chat history never mix with PDF OCR chunks (`public.document_all_text`), AND storing `message_embedding` in `chat.chat_messages` enables zero-cost semantic caching across sessions!

### 6.4 How Retrieval & Question Answering Work Step-by-Step (`app/rag/query_router.py`)
When a user asks a question via `POST /documents/{doc_id}/ask`:
1. **Embed Query:** `q_vec = embed_query(question)` encodes `"query: " + question` on CPU into a 384-dim vector.
2. **Step 1 — Semantic Chat Cache (`chat.chat_messages`):**
   * Runs `search_chat_messages_by_vector` (`ChatMessage.message_embedding.cosine_distance(q_vec)` for `role="user"`, same `doc_id`).
   * Computes `similarity = 1.0 - cosine_distance`.
   * If `similarity >= 0.94` (`AI_CHAT_CACHE_THRESHOLD`) **and** key content words match, it returns the previously stored assistant answer immediately (`route_used="chat_cache"`, **0 LLM calls**!).
3. **Step 2 — Smart Route Selection (`decide_route`):**
   * `"summary"` route: triggered by overview phrases (`"what is this document about"`, `"summary"`, `"overview"`, etc.) → fetches `public.documents_summary` (`summary_text` + vector match if cross-doc).
   * `"all_text"` route: triggered by specific questions, page references (`"page 7"`), or aggregation/counting phrases (`"how many"`, `"list all"`, `"failed"`, `"which subjects"`, `"backlogs"`, etc.).
4. **Step 3 — Hybrid Vector + Keyword Retrieval:**
   * **Aggregation queries** (e.g., *"How many subjects did Aravind fail?"*) on documents `<= 40` pages reassemble **all usable pages** via `reassemble_page_chunks()` so no failed course is missed by top-K limits!
   * **Targeted queries** run `search_all_text_by_vector()` in PostgreSQL (`ORDER BY text_embedding <=> query_vector LIMIT ...`) AND combine vector rank (`vec_count - rank`) with exact keyword hit bonus (`+3.0` per query term matched), packed up to `17,500` chars sorted by `(page_number, chunk_index)`.
5. **Step 4 — Answer Synthesis & Save Back Separately:**
   * If `GROQ_API_KEY` is configured, sends grounded context with strict citation/non-hallucination rules (`_synthesize_answer`); if no Groq key, returns the retrieved DB context directly (`0` AI calls).
   * Saves both the `"user"` turn + `q_vec` and the `"assistant"` answer + response vector + `sources` into `chat.chat_messages` (`save_chat_turn`), keeping conversation memory completely separate from `public.document_all_text`.

---

## 7. Verified Test Results (December 14, 2026)

* **Automated Test Suite (`pytest tests/test_ocr_tiers.py -v`):** **`21 passed`, `0` failed** (`71.54s` after final edit).
* **Live PDF Extraction Runs (Zero AI Vision Calls):**
  1. **`1_to_8_sems_marksheets.pdf` (12 pages):** `12/12` `paddleocr`, **`91.01%`** avg quality (est.), `0.0%` `needs_review`, `334.10s`. RAG answered all 4 live chat questions accurately (`4` failed subjects + pages `1, 3, 6, 10`, Final CGPA `6.59`, `U.V. Patel College of Engineering`).
  2. **`forensic_cursive_ocr_stress_test_12_pages (1).pdf` (12 pages):** `12/12` `tesseract`, **`94.07%`** avg quality (est.), `0.0%` `needs_review`, `59.65s` (~5s/pg).
  3. **`IND_IND_MOLJ_CON_1950_ORIGINAL_ENG_v1.pdf` (60 pages):** `26` `blank`, `26` `paddle+trocr` (avg **`70.42%`** est., 19 pages `>=70%`), `5` `marks`, `2` `paddleocr` (`P1=99.96%`, `P5=82.35%`), `1` `tesseract` (`P7 Preamble=92.66%`), **`65.5%`** reported avg (**`71.84%`** excl. 3 zero-char speck pages), `1228.15s`.
* **New Zero-API Local Summarizer (`distilbart-cnn-12-6`, `ai_calls = 0` on all 3):**
  * **Marksheets (12p):** **`12.96s`** — clean overview + verified Student, Enrollment `22012531024`, all 4 failed subjects, 8 PASS pages (`2,4,5,7,8,9,11,12`), Progressive CGPA `6.12`, Final CGPA **`6.59`**.
  * **Constitution (60p):** **`5.3s`** — detected `Part I`, `Part III` (`Fundamental Rights`), `Part IV` (`Directive Principles`), `The Union`, library stamps, and highlights across Pages `5–51`.
  * **Forensic Stress (12p):** **`4.13s`** — crisp inspection summary across Pages `1–12`.

### Honest Known Flaws Remaining (Be Transparent With Your CTO)
1. **No Typed Ground Truth Yet:** `gold/` does not exist yet, so `CER/WER` is still unmeasured (`quality_score` is an estimate).
2. **Tiny Specks Pull Down Constitution Average:** Pages `54, 56, 60` had tiny hairline specks (`8–41px`), saved `0` text cleanly, yet their `0.0%` scores dragged Constitution avg from `71.84%` to `65.5%`.
3. **1950 Calligraphy Word Swaps:** `trocr-base-handwritten` still occasionally flips ornate pen words (`"Part" -> "Plant"`, `"Sikh" -> "Delhi Jain"`, `"Houses" -> "illnesses"`), and some lines show `PREM` footers, `RORERORORC` (P19), or `|` column merges.
4. **Already-Uploaded DB Summaries:** Existing rows saved in Postgres before tonight's `summarizer.py` upgrade keep their old summaries until re-uploaded.

---

## 8. How to Run Tomorrow at the Office & Open `pgvector` Live

### A. Startup Commands (PowerShell)
```powershell
# 1. Make sure Docker Desktop is open, then start PostgreSQL + pgvector container
docker start docparse-pg

# 2. Go to project folder and activate the virtual environment
cd D:\MY_docparse
.\.venv\Scripts\Activate.ps1

# 3. Ensure Hugging Face reads cached models from D: drive (zero re-download)
$env:HF_HOME = "D:\hf_cache"

# 4. (Optional quick health check) Confirm GPU CUDA + tests
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 5. Start the FastAPI server + web UI
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.

### B. All FastAPI Endpoints (`app/main.py`)
* `GET /` — Dashboard UI | `GET /health` — Server + DB check
* `POST /documents/upload` — Upload PDF & start background waterfall + local zero-API summary + pgvector ingestion
* `GET /documents/{doc_id}/status` — Live job status polling
* `GET /documents` — List all stored documents
* `GET /documents/{doc_id}/summary` — Stored master summary (`documents_summary`)
* `GET /documents/{doc_id}/pages` — Stored page chunks (`document_all_text`)
* `GET /documents/{doc_id}/export?format=txt|json|md` — Clean de-duplicated page-level export (headings, body, margins, stamps, flags, corrections, quality breakdown)
* `GET /documents/{doc_id}/logs` — CTO Audit CSV or detailed tier-by-tier trace `.log`
* `GET / PUT /documents/{doc_id}/autofill` — Structured legal metadata (`case_autofill`)
* `POST /documents/{doc_id}/ask` — Smart RAG Router Q&A
* `GET /documents/{doc_id}/chats` & `GET /chats/{session_id}/messages` — Saved chat sessions & turns

### C. How to Open `pgvector` Live for Your CTO (Terminal & GUI)
**Local Docker Default Credentials (from `app/config.py`):**
* **Container:** `docparse-pg` (`pgvector/pgvector:pg16`)
* **Host:** `localhost` (`127.0.0.1`) &nbsp;|&nbsp; **Port:** `5432`
* **Database:** `my_docparse`
* **User ID:** `postgres` &nbsp;|&nbsp; **Password:** `postgres` *(if you customized `.env`, use that password)*

```powershell
# Open PostgreSQL psql prompt inside Docker:
docker exec -it docparse-pg psql -U postgres -d my_docparse
```
**Live SQL Queries to Show Your Sir Inside `psql`:**
```sql
\dx                 -- Confirm pgvector 'vector' extension is installed
\dt                 -- Show public schema tables (documents_summary, document_all_text, case_autofill, ocr_audit_logs)
\dt chat.*          -- Show separate chat schema tables (chat_sessions, chat_messages)

-- Show uploaded documents & zero-API summaries:
SELECT doc_id, file_name, total_pages, avg_accuracy_pct, left(summary_text, 100)
FROM public.documents_summary ORDER BY created_at DESC;

-- Show stored chunks + 384-dim pgvector column:
SELECT page_number, chunk_index, ocr_engine_used, accuracy_pct, vector_dims(text_embedding) AS dims, left(full_text, 60)
FROM public.document_all_text ORDER BY id DESC LIMIT 10;

-- Show separate chat conversation history & embeddings:
SELECT doc_id, role, route_used, vector_dims(message_embedding) AS dims, left(content, 70)
FROM chat.chat_messages ORDER BY created_at DESC LIMIT 8;

\q                  -- Exit psql
```
*(In DBeaver / pgAdmin / VS Code PostgreSQL: connect to `localhost:5432`, DB `my_docparse`, User `postgres`, Password `postgres`, and expand **Schemas → public** and **Schemas → chat**.)*

---

## 9. Quick CTO Q&A Cheat Sheet

1. **Q: Is `symspellpy` an AI model?**  
   **A:** *"No—it is a fast Python Symmetric Delete spelling algorithm using a static 82,765-word English frequency file plus our custom `legal_words.txt`. That makes quality scoring and typo repair instant on CPU."*
2. **Q: How do you measure accuracy without ground truth?**  
   **A:** *"Without ground truth we never fake accuracy—we report `quality_score (estimated)` combining engine confidence, dictionary/legal word validity, cross-engine agreement, and loop checks. For measured `CER/WER`, `app/eval/gold_eval.py` evaluates against typed pages in `gold/`."*
3. **Q: Why `DistilBART` instead of a 1.5B chat LLM for zero-API summarization?**  
   **A:** *"We benchmarked `Qwen2.5-1.5B-Instruct` first—it hallucinated wrong Constitution articles from memory and looped on marksheet tables. So we used deterministic Python fact extraction + CPU `multilingual-e5-small` semantic ranking + `sshleifer/distilbart-cnn-12-6` (~650 MB FP16 VRAM, 4–13s, zero outside hallucinations)."*
4. **Q: How are conversations and document vectors stored separately?**  
   **A:** *"In Docker `pgvector` (`my_docparse`), documents live in the `public` schema (`documents_summary`, `document_all_text`), while conversations live in a separate `chat` schema (`chat.chat_sessions`, `chat.chat_messages`) with their own `message_embedding Vector(384)` for 0.94 semantic cache hits."*
5. **Q: How do you make PaddleOCR + TrOCR extract cursive handwriting on 4 GB VRAM?**  
   **A:** *"PaddleOCR runs on CPU at high resolution (`det_limit_side_len=3000`) with grayscale paper flattening (`soft_enhance`) to detect line boxes, then `trocr-base-handwritten` runs batched in `FP16` on GPU (`batch_size=4`) with real token probabilities, and `difflib`/`rapidfuzz` merges both word-by-word while protecting `legal_words.txt`."*
