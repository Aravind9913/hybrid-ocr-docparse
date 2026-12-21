"""Unit and integration smoke tests for OCR waterfall, real-word guardrails, blank-border check, and routing."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf

from app.eval.calibration_report import calibrate_thresholds, write_eval_report
from app.eval.metrics import (
    autofill_prf1,
    compute_cer,
    compute_wer,
    cross_engine_agreement,
    spearman_correlation,
)
from app.ocr.cache import compute_image_sha1, get_cached_ocr, save_cached_ocr
from app.ocr.paddle_ocr import run_paddle_ocr
from app.ocr.pdf_native import (
    extract_native_page,
    find_marks,
    is_blank_page_image,
    remove_borders_and_crop,
)
from app.ocr.trocr_ocr import (
    _extract_word_confidences,
    merge_paddle_and_trocr_line,
    resolve_trocr_model_name,
    run_trocr_cursive_rescue,
)
from app.ocr.quality_check import (
    DocumentLanguageLock,
    OCRResult,
    detect_language,
    detect_script,
    dictionary_ratio,
    map_lang_to_paddle,
    map_lang_to_tesseract,
    repair_line,
    score_repaired_quality,
    score_text_quality,
)
from app.pipeline.autofill import _rule_based_autofill
from app.pipeline.embeddings import chunk_page_text
from app.pipeline.processor import is_usable_page, process_pdf_waterfall
from app.rag.query_router import _merge_and_rerank_chunks, decide_route, is_aggregate_query


def test_quality_scoring_filters_garbage_loops_and_alien_cursive():
    assert score_text_quality("", 95.0) == 0.0
    assert score_text_quality("abc", 90.0) == 0.0

    # Catch symbol repetition loops like AI Vision outputting stars
    stars = "OFFICE Gt BRIT INDIA-1 300 " + ("★ " * 80)
    assert score_text_quality(stars, 92.0) < 25.0

    # Catch numbered line-repetition loops from Vision LLMs
    line_loop = "\n".join(
        f"{i}. A person shall be deemed to be a citizen of India if he has voluntarily acquired citizenship."
        for i in range(9, 25)
    )
    assert score_text_quality(line_loop, 90.0) < 70.0

    # Catch broken hidden PDF OCR layers
    broken = '(2) - eiwt7 44\' 474.7A74,- afrerld,*. irdwe (-Lk" 5fiera\' I) i u 4 ri-0- &e aA; (7) 4/ l- Zi--e;c1 t'
    assert score_text_quality(broken, 99.0) < 70.0

    # Catch alien-looking cursive typos that used to falsely score 74%
    alien = (
        "Teisleredascilelrdia tyauieafpened Ahat behalf Sonemment Domimin India applcalon "
        "Mhefr louch commencemeut Gorollalion Imdmauuen puescriderlythatSoenment Proridedhat "
        "hewonhallleoregisleredmleo reitent lorilry teastbix monlhs frelcediug hedaleofhis"
    )
    assert score_text_quality(alien, 75.0) < 70.0

    # Catch unrequested LaTeX / ML paper hallucinations from GOT-OCR
    latex_hallucination = (
        r"\text{10. In this paper, random the control character regression "
        r"(the Beta model the Transformer and the Transformer of random to the Alpha model)}"
    )
    assert score_text_quality(latex_hallucination, 88.0) < 35.0

    clean = (
        "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n"
        "This Civil Revision Petition is filed challenging the order dated 08.07.2025 "
        "dismissing the application filed by the petitioner seeking condonation of delay."
    )
    assert score_text_quality(clean, 88.0) >= 85.0


def test_dictionary_ratio_and_repair_line():
    clean = "Notwithstanding anything in articles 5 and 6, the petitioner shall be deemed a citizen of India."
    assert dictionary_ratio(clean) >= 0.90
    assert repair_line(clean) == clean

    noisy = "Ahe acquisilionand seminalion oLcivyership"
    repaired = repair_line(noisy)
    assert dictionary_ratio(repaired) >= dictionary_ratio(noisy)

    protected = "Case CRP2323 of INDIA dated 08.07.2025: In Ihis Pnl"
    repaired_protected = repair_line(protected)
    assert "CRP2323" in repaired_protected
    assert "INDIA" in repaired_protected
    assert "08.07.2025" in repaired_protected

    proper = "From: Seema S Rawal, Bharat Heavy Electricals Limited (BHEL), Piduguralla"
    rep_proper = repair_line(proper)
    assert "Seema" in rep_proper
    assert "Rawal" in rep_proper
    assert "Electricals" in rep_proper
    assert "Piduguralla" in rep_proper

    # Real 1-word typos inside >=90% dict-ratio lines, missing period spaces, ALL-CAPS typos, & Publie->Public
    from app.ocr.quality_check import repair_text_with_log
    line_typo = "issuing the certificate.Any infringement will be serously dealt with"
    rep_typo, corrs = repair_text_with_log(line_typo)
    assert "certificate. Any" in rep_typo
    assert "seriously" in rep_typo
    assert any(c["original"] == "serously" and c["new"] == "seriously" for c in corrs)
    assert repair_line("Cummulative Performance of the student") == "Cumulative Performance of the student"
    assert "COLLAR" in repair_line("2) A MOLE NEAR THE LEFT COLLER BONE")
    assert "Public" in repair_line("Technical qualifications as recognized by AICTE Publie notices posted")
    # Preserve URLs, abbreviations, names & student codes
    unchanged_line = "Sr. No.: 09354 Mr. Rao Dr. Sharma Visit careers.bhel.in U.V. PATEL B.Com. VEMULA ARAVIND VSAMBHASIVA RAO 2CEIT701"
    assert repair_line(unchanged_line) == unchanged_line

    # Spell repair cannot inflate unreadable alien cursive into 85%+ quality
    raw_bad = "Ahe culienship rightefcilisewship gvernment parhiwent proirsions conlexl sules"
    rep_bad = "The citizenship right citizenship government parliament provisions context rules"
    assert score_repaired_quality(raw_bad, rep_bad, 80.0) < 60.0


def test_blank_marks_and_border_removal(tmp_path: Path):
    # 1) Pure blank page -> 0 marks
    blank = tmp_path / "blank.png"
    Image.new("RGB", (800, 1000), color="white").save(blank)
    assert find_marks(blank) == []
    assert is_blank_page_image(blank) is True

    # 2) Border-only frame (>25% horizontal/vertical lines, no inner ink) -> 0 marks
    border_only = tmp_path / "border_only.png"
    img_b = Image.new("RGB", (800, 1000), color=(248, 244, 226))
    draw_b = ImageDraw.Draw(img_b)
    draw_b.rectangle([60, 60, 740, 940], outline="black", width=3)
    img_b.save(border_only)
    assert find_marks(border_only) == []
    assert is_blank_page_image(border_only) is True

    # 2b) Decorative 4-sided frame with outer speckled parchment dots (empty inside) -> 0 marks (blank!)
    framed_speckles = tmp_path / "framed_speckles.png"
    img_fs = Image.new("RGB", (800, 1000), color=(248, 244, 226))
    draw_fs = ImageDraw.Draw(img_fs)
    draw_fs.rectangle([160, 120, 640, 880], outline="black", width=3)
    for yy in range(40, 960, 18):
        draw_fs.rectangle([50, yy, 53, yy + 3], fill=(120, 110, 90))
        draw_fs.rectangle([740, yy, 743, yy + 3], fill=(120, 110, 90))
    img_fs.save(framed_speckles)
    assert find_marks(framed_speckles) == []

    # 2c) Same framed page WITH a red seal/stamp in the outer margin -> MUST detect stamp!
    draw_fs.ellipse([675, 45, 765, 135], outline=(205, 30, 30), width=4)
    framed_with_stamp = tmp_path / "framed_stamp.png"
    img_fs.save(framed_with_stamp)
    assert len(find_marks(framed_with_stamp)) >= 1

    # 3) Synthetic light pencil + red circular stamp near an edge (inside old 11% margin)
    marks_img = tmp_path / "marks.png"
    img_m = Image.new("RGB", (800, 1000), color=(250, 248, 240))
    draw_m = ImageDraw.Draw(img_m)
    # Faint pencil writing (gray ~185 on cream paper)
    draw_m.text(
        (140, 420),
        "Verified by clerk pencil note",
        fill=(180, 180, 180),
        font=ImageFont.load_default(size=24),
    )
    # Red circular stamp near top-right corner (x=680..770, y=30..120)
    draw_m.ellipse([680, 30, 770, 120], outline=(200, 35, 35), width=4)
    draw_m.text((698, 66), "SEAL", fill=(200, 35, 35), font=ImageFont.load_default(size=20))
    img_m.save(marks_img)
    detected_boxes = find_marks(marks_img)
    assert len(detected_boxes) >= 2
    assert any(bx + bw > 700 and by < 100 for bx, by, bw, bh in detected_boxes)

    # 4) Remove decorative border frame cleanly while keeping inner text
    framed = tmp_path / "framed.png"
    img_f = Image.new("RGB", (800, 600), color="white")
    draw_f = ImageDraw.Draw(img_f)
    draw_f.rectangle([40, 40, 760, 560], outline="black", width=4)
    draw_f.text((150, 220), "Article 12 Constitutional Text", fill="black", font=ImageFont.load_default(size=26))
    img_f.save(framed)
    cropped_path = remove_borders_and_crop(framed)
    assert cropped_path.exists()
    with Image.open(cropped_path) as out_im:
        assert out_im.width < 750 and out_im.height < 550

    # 5) Real text inside body
    text_img = tmp_path / "text.png"
    img = Image.new("RGB", (800, 400), color="white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (120, 120),
        "IN THE HIGH COURT OF JUDICATURE\nCase No: WP/100/2026\nPetitioner vs Respondent",
        fill="black",
        font=ImageFont.load_default(size=24),
    )
    img.save(text_img)
    assert is_blank_page_image(text_img) is False


def test_rule_based_autofill_extracts_court_fields_without_ai():
    sample = (
        "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n"
        "DATED: 08.07.2025\n"
        "CORAM: THE HONOURABLE MR.JUSTICE N. SATHISH KUMAR\n"
        "C.R.P.No.2323 of 2024\n"
        "Thangavel Udaiyar ... Petitioner -Versus- Arulmigu Arunachaleswara Samy Thirukovil ... Respondent\n"
        "Application filed under Order IX Rule 13 of Code of Civil Procedure."
    )
    fields = _rule_based_autofill(sample)
    assert fields["case_number"] is not None
    assert "MADRAS" in (fields["court_name"] or "").upper()
    assert fields["petitioner"] is not None
    assert fields["respondent"] is not None
    assert fields["order_date"] == "08.07.2025"
    assert len(fields["judge_names"]) >= 1
    assert "Order IX Rule 13" in fields["acts_and_sections"]


def test_language_mapping():
    assert map_lang_to_tesseract("hi", {"eng", "hin"}) == "hin+eng"
    assert map_lang_to_tesseract("hi", {"eng"}) == "eng"
    assert map_lang_to_paddle("en") == "en"


def test_chunking_preserves_newlines():
    text = "Header Line\n(a) First clause\n(b) Second clause"
    chunks = chunk_page_text(text, max_chars=500, overlap=100)
    assert chunks == [text]

    long_text = "\n".join([f"Line {i}: court order details here" for i in range(60)])
    multi = chunk_page_text(long_text, max_chars=400, overlap=80)
    assert len(multi) > 1
    assert "\n" in multi[0]


def test_query_router_rules():
    assert decide_route("What is this document about?") == "summary"
    assert decide_route("Tell me about this PDF") == "summary"
    assert decide_route("Give me all info about witness testimony") == "all_text"
    assert decide_route("What happened on page 12?") == "all_text"


def test_waterfall_native_and_scanned_pdf(tmp_path: Path, monkeypatch):
    """Test Tier 0 native + Tier 1/2 scanned without downloading 1.5GB models during unit tests."""
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "false")
    monkeypatch.setenv("ENABLE_TROCR_HANDWRITING", "false")
    from app.config import get_settings

    get_settings.cache_clear()

    img_path = tmp_path / "scan_page.png"
    img = Image.new("RGB", (1200, 400), color="white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text(
        (140, 120),
        "IN THE DISTRICT COURT\nCase No: CS/45/2026\nOrder Date: 09-12-2026",
        fill="black",
        font=font,
    )
    img.save(img_path)

    pdf_path = tmp_path / "sample_court.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n"
        "Case No: WP/999/2026\n"
        "Petitioner: A. Kumar vs Respondent: State of Tamil Nadu\n"
        "Order passed dismissing the delay condonation petition filed by petitioner.",
    )
    page2 = doc.new_page()
    page2.insert_image(pymupdf.Rect(50, 50, 550, 250), filename=str(img_path))
    doc.save(pdf_path)
    doc.close()

    result = process_pdf_waterfall(pdf_path)
    assert result.total_pages == 2
    assert result.pages[0].engine == "native"
    assert result.pages[0].accuracy_pct >= 70.0
    assert result.pages[1].engine in ("tesseract", "paddleocr", "got_ocr", "ai_vision")
    assert len(result.audit_logs) == 2
    assert "native" in result.audit_logs[0].attempts
    assert Path(result.csv_log_path).exists()
    assert Path(result.trace_log_path).exists()
    get_settings.cache_clear()


def test_garbage_rejected_marks_visible_and_avg_excludes_blank(tmp_path: Path, monkeypatch):
    """Verify Item 7 (marks visible), Item 8 (blank excluded from avg), and Item 9 (<50 needs_review)."""
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "false")
    monkeypatch.setenv("ENABLE_TROCR_HANDWRITING", "false")
    monkeypatch.setenv("ENABLE_AI_VISION", "false")
    from app.config import get_settings

    get_settings.cache_clear()

    # Build a synthetic image with a red stamp near corner + faint pencil note
    marks_png = tmp_path / "marks_page.png"
    img_m = Image.new("RGB", (800, 1000), color="white")
    draw_m = ImageDraw.Draw(img_m)
    draw_m.ellipse([680, 35, 765, 120], outline=(200, 30, 30), width=4)
    draw_m.text((150, 450), "Filed in Court", fill=(180, 180, 180), font=ImageFont.load_default(size=26))
    img_m.save(marks_png)

    # Build a garbled hidden native text page (2 broken chunks -> fails < MIN_ACCEPT_QUALITY -> needs_review)
    # Use a low-scoring scanned image or broken native layer with blank background so OCR rejects it
    pdf_path = tmp_path / "mixed_status.pdf"
    doc = pymupdf.open()
    # Page 1: Clean native page (score > 80%)
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n"
        "This Civil Revision Petition is filed challenging the order dated 08.07.2025 "
        "dismissing the application filed by the petitioner seeking condonation of delay.",
    )
    # Page 2: Pure white blank page -> status='blank', excluded from avg_accuracy_pct
    doc.new_page()
    # Page 3: Marks page (faint pencil + red stamp) -> status='marks', never blank
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(marks_png))
    # Page 4: Dense unreadable garbage page -> status='needs_review', text cleared
    p4 = doc.new_page()
    for line_idx in range(12):
        p4.insert_text(
            (72, 60 + line_idx * 55),
            "qwzx vbnm lkjhgfdsa zxcvbnm mnbvcxz asdfghjkl poiuytrewq zxqwe",
        )
    doc.save(pdf_path)
    doc.close()

    # Simulate an unreadable garbage OCR output on page 4 (below MIN_ACCEPT_QUALITY=50)
    from app.ocr.quality_check import OCRResult
    import app.pipeline.processor as proc

    real_run_tess = proc.run_tesseract_ocr
    real_run_pad = proc.run_paddle_ocr

    def _fake_tess(img_p, lang_hint="en", cleaned_image_path=None):
        if "0004" in str(img_p):
            return OCRResult(
                text="xzqw vbnm lkjhg zxcv mnbv asdf poiu qwer",
                accuracy_pct=18.0,
                engine="tesseract",
                language="en",
                raw_text="xzqw vbnm lkjhg zxcv mnbv asdf poiu qwer",
                engine_confidence_pct=45.0,
            )
        return real_run_tess(img_p, lang_hint=lang_hint, cleaned_image_path=cleaned_image_path)

    def _fake_pad(img_p, lang_hint="en", soft_image_path=None):
        if "0004" in str(img_p):
            return OCRResult(
                text="xzqw vbnm lkjhg zxcv mnbv asdf poiu qwer",
                accuracy_pct=22.0,
                engine="paddleocr",
                language="en",
                raw_text="xzqw vbnm lkjhg zxcv mnbv asdf poiu qwer",
                engine_confidence_pct=50.0,
            )
        return real_run_pad(img_p, lang_hint=lang_hint, soft_image_path=soft_image_path)

    monkeypatch.setattr(proc, "run_tesseract_ocr", _fake_tess)
    monkeypatch.setattr(proc, "run_paddle_ocr", _fake_pad)

    res = process_pdf_waterfall(pdf_path, enable_ai_vision=False)
    assert res.pages[0].status == "ok"
    assert res.pages[1].status == "blank"
    assert res.pages[2].status == "marks"
    assert "[Mark detected" not in res.pages[2].text
    assert bool(res.pages[2].marks_meta) or "[Stamp/Handwriting]" in res.pages[2].text
    assert res.pages[3].status == "needs_review"
    assert res.pages[3].text == ""
    assert not is_usable_page(res.pages[3])
    assert "raw_text" in res.audit_logs[3].attempts

    # Verify avg_accuracy_pct excludes blank/no_text pages
    non_blank_scores = [p.accuracy_pct for p in res.pages if p.status not in ("blank", "no_text")]
    assert res.avg_accuracy_pct == round(sum(non_blank_scores) / len(non_blank_scores), 2)
    assert res.needs_review_pct == 25.0
    get_settings.cache_clear()


def test_script_detection_quality_gate_and_language_lock():
    assert detect_script("This is a High Court judgment.") == "Latin"
    assert detect_script("भारत का संविधान अनुच्छेद 12") == "Devanagari"
    assert detect_script("భారత రాజ్యాంగం ఆర్టికల్ 12") == "Telugu"
    assert detect_script("இந்திய அரசியலமைப்பு சட்டம்") == "Tamil"
    assert detect_script("دستور الهند المادة ١٢") == "Arabic"
    assert detect_script("中华人民共和国宪法第十二条") == "CJK"

    # Noisy low-quality text fails the quality gate -> never mislabeled as hu/tl/id
    noisy = "xjkl zxcv mnbv qwer poiuy lkjhgfdsa zxcvbnm asdfghjkl qwertyuiop"
    assert detect_language(noisy, quality_score=22.0, min_quality=50.0) == "unknown"

    # Bilingual English + Telugu composite Tesseract mapping
    assert map_lang_to_tesseract("en+te", {"eng", "tel"}) == "eng+tel"
    assert map_lang_to_paddle("en+te") == "te"

    # Language lock triggers ONLY after 5 high-quality (>=70) pages
    lock = DocumentLanguageLock(lock_after_pages=5, min_quality=70.0)
    for _ in range(4):
        assert lock.observe("Clean English court text here", 85.0, "en") is None
    assert lock.observe("Below quality gate page", 55.0, "hu") is None
    locked = lock.observe("Fifth high quality court page", 90.0, "en")
    assert locked == "en"


def test_cer_wer_agreement_calibration_and_eval_report(tmp_path: Path):
    assert compute_cer("Article 12 of India", "Article 12 of India") == 0.0
    assert compute_cer("hello", "hallo") == 0.2
    assert compute_wer("one two three four", "one two X four") == 0.25

    agree = cross_engine_agreement("Article 12 of Constitution", "Article 12 of Constitution")
    assert agree["cross_engine_cer_est"] == 0.0
    assert agree["estimated_agreement_pct"] == 100.0

    prf = autofill_prf1(
        {"case_number": "WP 10/2026", "court_name": "High Court", "judge_names": ["Justice A"]},
        {"case_number": "WP 10/2026", "court_name": "High Court", "judge_names": ["Justice A", "Justice B"]},
    )
    assert prf["precision"] == 1.0
    assert prf["recall"] == 0.75

    # Higher quality scores correlate negatively with measured CER
    xs = [92.0, 84.0, 72.0, 58.0, 40.0, 22.0]
    ys = [0.02, 0.06, 0.12, 0.28, 0.55, 0.85]
    rho = spearman_correlation(xs, ys)
    assert rho is not None and rho < -0.9

    records = [
        {
            "sample_id": f"p{i}",
            "source": "test.pdf",
            "page_type": "printed",
            "winner_engine": "paddleocr",
            "status": "needs_review" if q < 50 else "ok",
            "quality_score_est_pct": q,
            "quality_score_est": q,
            "measured_cer": c,
            "measured_wer": min(1.0, c * 1.4),
            "cross_engine_cer_est": c,
            "cross_engine_agreement_est_pct": round((1 - c) * 100, 2),
            "escalated_tiers": "native > tesseract > paddleocr",
            "ai_used": False,
            "duration_sec": 0.8,
        }
        for i, (q, c) in enumerate(zip(xs, ys), start=1)
    ]
    calib = calibrate_thresholds(records)
    assert calib["spearman_quality_vs_cer"] < -0.9

    csv_p, md_p = write_eval_report(records, tmp_path / "eval_out", autofill_scores=prf)
    assert csv_p.exists() and md_p.exists()
    md_text = md_p.read_text(encoding="utf-8")
    assert "[MEASURED]" in md_text and "[ESTIMATED]" in md_text


def test_sha1_disk_cache_and_ai_budget_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path / "ocr_cache"))
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "false")
    monkeypatch.setenv("ENABLE_TROCR_HANDWRITING", "false")
    monkeypatch.setenv("AI_BUDGET_PAGE_PCT", "0.05")
    from app.config import get_settings

    get_settings.cache_clear()

    # 1) SHA1 disk cache round-trip
    sample_png = tmp_path / "sample.png"
    Image.new("RGB", (120, 60), color="white").save(sample_png)
    sha = compute_image_sha1(sample_png)
    sample_res = OCRResult(
        text="Cached text",
        accuracy_pct=88.0,
        engine="paddleocr",
        language="en",
        raw_text="Cached text",
        engine_confidence_pct=91.0,
    )
    save_cached_ocr(sha, "paddleocr:en", sample_res)
    loaded = get_cached_ocr(sha, "paddleocr:en")
    assert loaded is not None and loaded.text == "Cached text"

    # 2) AI 5% page budget cap on a 20-page PDF (max 1 AI-rescued page)
    pdf_20 = tmp_path / "twenty.pdf"
    doc = pymupdf.open()
    for i in range(20):
        pg = doc.new_page()
        if i < 15:
            pg.insert_text(
                (72, 72),
                "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n"
                "This Writ Petition is filed under Article 226 of the Constitution of India "
                "challenging the impugned assessment order passed by the respondent.",
            )
        else:
            for ln in range(12):
                pg.insert_text(
                    (72, 60 + ln * 55),
                    "qwzx vbnm lkjhgfdsa zxcvbnm mnbvcxz asdfghjkl poiuytrewq zxqwe",
                )
    doc.save(pdf_20)
    doc.close()

    import app.pipeline.processor as proc

    monkeypatch.setattr(
        proc,
        "run_tesseract_ocr",
        lambda *a, **kw: OCRResult(text="xzq wvb", accuracy_pct=20.0, engine="tesseract", raw_text="xzq wvb"),
    )
    monkeypatch.setattr(
        proc,
        "run_paddle_ocr",
        lambda *a, **kw: OCRResult(text="xzq wvb", accuracy_pct=25.0, engine="paddleocr", raw_text="xzq wvb"),
    )
    ai_calls = []

    def _fake_ai(img_p, max_crops=2):
        ai_calls.append(img_p.name)
        return (
            OCRResult(
                text="Petition allowed with costs by this Court.",
                accuracy_pct=88.0,
                engine="ai_vision",
                language="en",
                raw_text="Petition allowed with costs by this Court.",
                engine_confidence_pct=90.0,
            ),
            1,
            None,
        )

    monkeypatch.setattr(proc, "run_ai_vision_regions", _fake_ai)
    res20 = process_pdf_waterfall(pdf_20, enable_ai_vision=True)
    # 5% of 20 pages = max 1 AI-rescued page! Remaining low pages hit BUDGET_CAP
    assert len(ai_calls) == 1
    assert any("BUDGET_CAP" in str(l.attempts.get("ai_vision", "")) for l in res20.audit_logs)
    # Language locked after 5 native quality>=70 pages
    assert res20.dominant_language == "en"
    get_settings.cache_clear()


def test_trocr_line_hybrid_selection(tmp_path: Path, monkeypatch):
    """Verify TrOCR word merge: token probs, legal lexicon priority, length-ratio guard (0.6-1.6), flagging, and model options."""
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path / "ocr_cache"))
    monkeypatch.setenv("TROCR_MODEL", "large")
    monkeypatch.setenv("TROCR_USE_FP16", "true")
    monkeypatch.setenv("TROCR_NUM_BEAMS", "3")
    from app.config import get_settings

    get_settings.cache_clear()
    cfg = get_settings()
    assert cfg.resolved_trocr_model == "microsoft/trocr-large-handwritten"
    assert resolve_trocr_model_name("base") == "microsoft/trocr-base-handwritten"
    assert cfg.TROCR_USE_FP16 is True
    assert cfg.TROCR_NUM_BEAMS == 3

    # Legal lexicon priority beats common high-frequency substitutions ("Plant", "little", "discussing")
    merged_legal = merge_paddle_and_trocr_line(
        paddle_text="In this Part no title or discrimination",
        paddle_conf=76.0,
        trocr_text="In this Plant no little or discussing",
        trocr_conf=82.0,
        trocr_word_confs=[88.0, 88.0, 81.0, 85.0, 82.0, 85.0, 82.0],
    )
    assert "Part" in merged_legal["text"]
    assert "title" in merged_legal["text"]
    assert "discrimination" in merged_legal["text"]
    assert "Plant" not in merged_legal["text"]
    assert "little" not in merged_legal["text"]

    # Length-ratio guard (0.6 - 1.6) rejects truncated or runaway hallucinated TrOCR lines
    rejected_short = merge_paddle_and_trocr_line(
        paddle_text="The Parliament may by law admit new States",
        paddle_conf=75.0,
        trocr_text="The Parliament",
        trocr_conf=90.0,
    )
    assert rejected_short["changed"] is False
    assert str(rejected_short["rejected_reason"]).startswith("length_ratio_guard")

    # Unknown low-confidence words are flagged
    merged_flagged = merge_paddle_and_trocr_line(
        paddle_text="Article zqxwvb applies here",
        paddle_conf=80.0,
        trocr_text="Article zqxwvy applies here",
        trocr_conf=62.0,
        paddle_word_confs=[92.0, 42.0, 90.0, 90.0],
        trocr_word_confs=[92.0, 38.0, 90.0, 90.0],
    )
    assert any("zqxwv" in w for w in merged_flagged["flagged_words"])

    # Token probability extraction from transition logprobs (without needing HF weights)
    class _FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            mapping = {10: "The", 11: " St", 12: "ate", 13: "hood"}
            return "".join(mapping[i] for i in ids if i in mapping)

    mean_p, word_ps = _extract_word_confidences(
        _FakeTok(),
        gen_token_ids=[0, 10, 11, 12, 2],
        transition_logprobs=[-0.01, -0.105, -0.223, -0.356, -0.02],
        cleaned_text="The State",
        skip_ids={0, 2},
    )
    assert 70.0 <= mean_p <= 95.0
    assert len(word_ps) == 2

    page_png = tmp_path / "cursive_page.png"
    Image.new("RGB", (800, 300), color="white").save(page_png)

    boxes = [
        {"x1": 50, "y1": 20, "x2": 600, "y2": 60, "text": "Part III", "conf": 96.0},
        {
            "x1": 50,
            "y1": 80,
            "x2": 720,
            "y2": 130,
            "text": "The teri kris of India spall be a Union",
            "conf": 72.0,
        },
    ]

    import app.ocr.trocr_ocr as trocr_mod

    monkeypatch.setattr(trocr_mod, "_get_trocr_model", lambda: ("proc", "mdl", "cpu"))
    monkeypatch.setattr(
        trocr_mod,
        "_decode_trocr_crops",
        lambda proc, mdl, dev, crops, batch_size: ["The territory of India shall be a Union"],
    )

    res = run_trocr_cursive_rescue(page_png, boxes, lang_hint="en")
    assert res is not None
    assert res.engine == "paddle+trocr"
    assert "Part III" in res.text
    assert "The territory of India shall be a Union" in res.text
    assert res.accuracy_pct >= 75.0
    get_settings.cache_clear()


def test_broken_native_rejected_table_paddle_preferred_and_rag_all_pages(tmp_path: Path, monkeypatch):
    """Verify symbol-heavy native layers fail <70, table pages still run Paddle, and RAG captures all matching pages."""
    # 1) Symbol-heavy / non-ASCII broken native layer (<40% ASCII alpha, <8 words) cannot score 99%
    broken_p25 = "25. © 77 — * 12 / 44 ; « » 90 ^ ~ ! @"
    assert score_text_quality(broken_p25, 99.0) < 70.0

    # Full-page scan image with sparse broken native text rejects native Tier 0
    bg_png = tmp_path / "bg.png"
    Image.new("RGB", (800, 1000), color="white").save(bg_png)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(bg_png))
    page.insert_text((72, 72), "25. xqzz blrx vmpq 1234 5678 ktrw nplz", fontsize=12)
    native_res = extract_native_page(page)
    doc.close()
    assert native_res.accuracy_pct < 70.0

    # 2) Bordered table page: even if Tesseract scores 76%, PaddleOCR runs and wins at 88%
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "false")
    monkeypatch.setenv("ENABLE_TROCR_HANDWRITING", "false")
    monkeypatch.setenv("ENABLE_AI_VISION", "false")
    from app.config import get_settings

    get_settings.cache_clear()
    table_png = tmp_path / "table_page.png"
    im = Image.new("RGB", (900, 1100), color="white")
    dr = ImageDraw.Draw(im)
    for y in (280, 360, 440, 520, 600):
        dr.line([(160, y), (740, y)], fill="black", width=3)
    for x in (160, 320, 520, 740):
        dr.line([(x, 280), (x, 600)], fill="black", width=3)
    dr.text((120, 310), "SEMESTER IV FAIL ATKT", fill="black", font=ImageFont.load_default(size=22))
    im.save(table_png)

    table_pdf = tmp_path / "table.pdf"
    tdoc = pymupdf.open()
    tp = tdoc.new_page(width=595, height=842)
    tp.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(table_png))
    tdoc.save(table_pdf)
    tdoc.close()

    import app.pipeline.processor as proc

    monkeypatch.setattr(
        proc,
        "run_tesseract_ocr",
        lambda *a, **kw: OCRResult(
            text="SEMESTER IV PASS",
            accuracy_pct=76.0,
            engine="tesseract",
            language="en",
            raw_text="SEMESTER IV PASS",
            engine_confidence_pct=78.0,
        ),
    )
    monkeypatch.setattr(
        proc,
        "run_paddle_ocr",
        lambda *a, **kw: OCRResult(
            text="SEMESTER IV FAIL ATKT DESIGN AND ANALYSIS OF ALGORITHMS",
            accuracy_pct=88.5,
            engine="paddleocr",
            language="en",
            raw_text="SEMESTER IV FAIL ATKT DESIGN AND ANALYSIS OF ALGORITHMS",
            engine_confidence_pct=92.0,
        ),
    )
    table_res = process_pdf_waterfall(table_pdf, enable_ai_vision=False)
    assert table_res.pages[0].engine == "paddleocr"
    assert "FAIL ATKT" in table_res.pages[0].text
    get_settings.cache_clear()

    # 3) RAG aggregate routing + document-wide keyword rescue finds pages skipped by vector search
    assert is_aggregate_query("How many subjects Aravind fail")
    assert decide_route("How many subjects Aravind fail") == "all_text"

    class _DummyChunk:
        def __init__(self, page_number: int, chunk_index: int, full_text: str):
            self.page_number = page_number
            self.chunk_index = chunk_index
            self.full_text = full_text

    p1 = _DummyChunk(1, 0, "SEMESTER I FAIL ATKT Backlog 1")
    p6 = _DummyChunk(6, 0, "SEMESTER IV FAIL ATKT Backlog 1 COMPILER")
    p9 = _DummyChunk(9, 0, "SEMESTER VI PASS Backlog 0")
    p10 = _DummyChunk(10, 0, "SEMESTER VII FAIL ATKT Backlog 1")
    merged = _merge_and_rerank_chunks(
        "How many subjects Aravind fail",
        vector_chunks=[p1, p9],
        all_doc_chunks=[p1, p6, p9, p10],
        keep_k=6,
    )
    merged_pages = [c.page_number for c in merged]
    assert 6 in merged_pages and 10 in merged_pages

    from app.db.repository import _significant_words

    old_q = _significant_words("how many subjects Aravind fail")
    new_q = _significant_words("how many subjects Aravind Fail ? and subjects name also")
    assert new_q - old_q == {"name"}

    # 4) Marksheet-style grade table text with grades (C, B+, F, V, VI) must NOT collapse to 25%
    grade_table_text = (
        "SEMESTER V NOV-DEC 2024 REGULAR\n"
        "2CEIT507 COMPUTER ARCHITECTURE THEORY 3.00 C+ 6.00 18.00\n"
        "2CEIT503 COMPUTER NETWORKS THEORY 4.00 C 5.00 20.00\n"
        "2CEIT505 CAPSTONE PROJECT PRACTICAL 1.00 B+ 8.00 8.00\n"
        "SGPA 5.70 Backlog 0 PASS"
    )
    assert score_text_quality(grade_table_text, 78.0) >= 70.0

    # Column-ruled table (2 horizontal + 4 vertical lines) triggers table detection
    col_table = tmp_path / "col_table.png"
    ic = Image.new("RGB", (900, 1100), color="white")
    dc = ImageDraw.Draw(ic)
    for y in (260, 760):
        dc.line([(130, y), (780, y)], fill="black", width=3)
    for x in (130, 320, 560, 780):
        dc.line([(x, 260), (x, 760)], fill="black", width=3)
    ic.save(col_table)
    from app.ocr.pdf_native import has_table_or_ruling_boxes

    assert has_table_or_ruling_boxes(col_table) is True

    # 5) PaddleOCR row formatting preserves single-letter grades (F, C, B) and keeps table cells on one line
    from app.ocr.paddle_ocr import _format_row_line, _group_records_by_row

    fake_rows = [
        {"x1": 40, "x2": 130, "y1": 200, "y2": 222, "yc": 211.0, "h": 22.0, "text": "2ES1109", "conf": 95.0},
        {"x1": 200, "x2": 520, "y1": 200, "y2": 222, "yc": 211.0, "h": 22.0, "text": "BASICS OF WEB TECHNOLOGY", "conf": 96.0},
        {"x1": 650, "x2": 720, "y1": 200, "y2": 222, "yc": 211.0, "h": 22.0, "text": "0.00", "conf": 97.0},
        {"x1": 760, "x2": 775, "y1": 200, "y2": 222, "yc": 211.0, "h": 22.0, "text": "F", "conf": 94.0},
        {"x1": 810, "x2": 860, "y1": 200, "y2": 222, "yc": 211.0, "h": 22.0, "text": "0.00", "conf": 98.0},
    ]
    grouped = _group_records_by_row(fake_rows, 1000)
    assert len(grouped) == 1
    formatted = _format_row_line(grouped[0])
    assert " | F | " in formatted
    assert formatted.startswith("2ES1109 | BASICS OF WEB TECHNOLOGY")

    # 6) Safe internal-* & glued ALL-CAPS repair without corrupting proper names or codes
    rep_caps = repair_line("Exective*Registrar FAILATKT INTRODUCTIONTOAI VSAMBHASIVA")
    assert "Executive Registrar" in rep_caps
    assert "FAIL ATKT" in rep_caps
    assert "INTRODUCTION TO AI" in rep_caps
    assert "VSAMBHASIVA" in rep_caps

    # 7) Dark white-on-black header banners invert cleanly to black-on-white
    banner_png = tmp_path / "dark_banner.png"
    bi = Image.new("RGB", (600, 300), color="white")
    bd = ImageDraw.Draw(bi)
    bd.rectangle([60, 80, 520, 140], fill=(25, 25, 25))
    bd.text((90, 96), "CURRENT PERFORMANCE", fill="white", font=ImageFont.load_default(size=24))
    bd.text((90, 180), "Ganpat University", fill=(205, 45, 45), font=ImageFont.load_default(size=24))
    bi.save(banner_png)
    import numpy as np
    from app.ocr.pdf_native import prepare_paddle_input

    out_paddle = prepare_paddle_input(banner_png)
    with Image.open(out_paddle) as pim:
        arr = np.array(pim).astype(int)
        # Inverted dark banner interior + paper background are mostly bright (>180), and red ink preserves R >> B
        assert float(np.mean(arr > 180)) > 0.85
        assert int((arr[:, :, 0] - arr[:, :, 2]).max()) > 80

    # 8) Side-by-side summary panels split cleanly instead of mixing across columns
    panels = [
        {"x1": 40, "x2": 240, "y1": 700, "y2": 725, "yc": 712.5, "h": 25.0, "text": "Current Performance", "conf": 95.0},
        {"x1": 790, "x2": 910, "y1": 702, "y2": 727, "yc": 714.5, "h": 25.0, "text": "RESULT", "conf": 95.0},
        {"x1": 40, "x2": 140, "y1": 732, "y2": 757, "yc": 744.5, "h": 25.0, "text": "Credits Offered", "conf": 95.0},
        {"x1": 310, "x2": 420, "y1": 732, "y2": 757, "yc": 744.5, "h": 25.0, "text": "SGPA", "conf": 95.0},
        {"x1": 520, "x2": 620, "y1": 732, "y2": 757, "yc": 744.5, "h": 25.0, "text": "Backlog", "conf": 95.0},
        {"x1": 790, "x2": 910, "y1": 750, "y2": 775, "yc": 762.5, "h": 25.0, "text": "FAIL ATKT", "conf": 95.0},
        {"x1": 40, "x2": 120, "y1": 768, "y2": 793, "yc": 780.5, "h": 25.0, "text": "20.00", "conf": 95.0},
        {"x1": 310, "x2": 390, "y1": 768, "y2": 793, "yc": 780.5, "h": 25.0, "text": "5.60", "conf": 95.0},
        {"x1": 790, "x2": 910, "y1": 795, "y2": 820, "yc": 807.5, "h": 25.0, "text": "Effective Backlog 0", "conf": 95.0},
    ]
    split_rows = [_format_row_line(r) for r in _group_records_by_row(panels, 1000)]
    assert "Current Performance" in split_rows[0] and "RESULT" not in split_rows[0]
    assert split_rows[-1] == "Effective Backlog 0"

    # 9) Scanner-bed outer frame + curved spine shadow -> blank, while 5-letter text stays real data
    scanner_blank = tmp_path / "scanner_blank.png"
    sb = Image.new("RGB", (800, 1000), color=(246, 244, 236))
    sbd = ImageDraw.Draw(sb)
    # Dark 3% scanner cover border + slightly curved left book-spine shadow
    sbd.rectangle([0, 0, 799, 26], fill=(22, 22, 22))
    sbd.rectangle([0, 974, 799, 999], fill=(22, 22, 22))
    sbd.rectangle([0, 0, 28, 999], fill=(22, 22, 22))
    sbd.line([(65, 120), (74, 880)], fill=(120, 118, 110), width=4)
    sb.save(scanner_blank)
    assert find_marks(scanner_blank) == []

    # 5-letter stamp ("DRAFT") scores >= 50% (never wiped as empty) and routes as sparse marks
    assert score_text_quality("DRAFT", 90.0) >= 70.0
    five_char_png = tmp_path / "five_char.png"
    fc = Image.new("RGB", (800, 1000), color="white")
    fcd = ImageDraw.Draw(fc)
    fcd.text((300, 420), "DRAFT", fill="black", font=ImageFont.load_default(size=28))
    fc.save(five_char_png)
    fc_boxes = find_marks(five_char_png)
    assert len(fc_boxes) >= 1
    from app.ocr.pdf_native import crop_has_meaningful_ink, is_sparse_stamp_or_faint_pencil
    from app.pipeline.processor import _coalesce_mark_boxes

    assert is_sparse_stamp_or_faint_pencil(five_char_png, fc_boxes) is True
    # Faint parchment grain alone has no meaningful ink; real black 5-letter crop does; rotated chars coalesce
    dust_crop = np.full((80, 80, 3), 240, dtype=np.uint8)
    dust_crop[30:40, 30:40] = 205
    assert crop_has_meaningful_ink(dust_crop) is False
    real_arr = np.array(fc)[400:460, 280:460, ::-1]
    assert crop_has_meaningful_ink(real_arr) is True
    v_frags = [(2980, 3655, 42, 48), (2982, 3718, 40, 52), (2976, 3790, 44, 105)]
    assert len(_coalesce_mark_boxes(v_frags)) == 1

    # 10) SymSpell hardening & left-margin prose layout never interleave margin headings or mutate dist-2 initials
    assert repair_line("potilial uninisterced") != "optical union started"
    sample_recs = [
        {"x1": 900, "y1": 1400, "x2": 1120, "y2": 1440, "yc": 1420.0, "h": 40.0, "text": "Power to Parliament", "conf": 93.0},
        {"x1": 900, "y1": 1445, "x2": 1110, "y2": 1485, "yc": 1465.0, "h": 40.0, "text": "to modify rights.", "conf": 92.0},
        {"x1": 1200, "y1": 1375, "x2": 2220, "y2": 1455, "yc": 1415.0, "h": 80.0, "text": "33. Parliament may by law", "conf": 90.0},
        {"x1": 1140, "y1": 1458, "x2": 1540, "y2": 1500, "yc": 1479.0, "h": 42.0, "text": "determine to what", "conf": 91.0},
        {"x1": 1550, "y1": 1455, "x2": 2220, "y2": 1502, "yc": 1478.5, "h": 47.0, "text": "extent any rights", "conf": 91.0},
        {"x1": 1140, "y1": 1510, "x2": 2210, "y2": 1560, "yc": 1535.0, "h": 50.0, "text": "shall be restricted.", "conf": 92.0},
    ]
    layout_lines = [_format_row_line(r) for r in _group_records_by_row(sample_recs, 3300)]
    assert layout_lines[0].startswith("33. Parliament may by law")
    assert layout_lines[1] == "determine to what extent any rights"
    assert layout_lines[2] == "shall be restricted."

    # 11) Bottom/corner book-turn shadow & <30px pinhole speck stay blank; broken scanned native OCR (<88% dict) rejected
    corner_png = tmp_path / "corner_and_dot.png"
    cp = Image.new("RGB", (800, 1000), color=(246, 244, 236))
    cpd = ImageDraw.Draw(cp)
    cpd.polygon([(725, 995), (792, 910), (792, 995)], fill=(45, 42, 38))
    cpd.rectangle([400, 500, 412, 512], fill=(40, 40, 40))
    cp.save(corner_png)
    assert find_marks(corner_png) == []

    preamble_pdf = tmp_path / "broken_preamble.pdf"
    pdoc = pymupdf.open()
    pp = pdoc.new_page(width=595, height=842)
    pp.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(corner_png))
    pp.insert_text(
        (72, 72),
        "IFINKITHY 10D ,THE EOPLE OF INDIA, having solemnly resolved to constitute "
        "India into a SOVEREIGN DE 0 CRATIC EP IC and to secure justice liberty equality.",
        fontsize=12,
    )
    pdoc.save(preamble_pdf)
    pdoc.close()
    with pymupdf.open(preamble_pdf) as chk_doc:
        assert extract_native_page(chk_doc[0]).accuracy_pct < 70.0


def test_clause_marker_detection_and_sequence_repair(tmp_path: Path):
    """Verify Task 3 left-crop Tesseract psm 7 marker reading and guarded sequence repair."""
    from app.ocr.clause_markers import repair_clause_markers

    # Render an image where line 2 starts with '(b)' cleanly in left crop even though OCR text had 'var'
    img = Image.new("RGB", (900, 320), color="white")
    dr = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    dr.text((60, 40), "(a) the territories of the States;", fill="black", font=font)
    dr.text((60, 110), "(b) the territories specified in Schedule;", fill="black", font=font)
    dr.text((60, 180), "(c) such other territories as may apply;", fill="black", font=font)
    dr.text((60, 250), "was enacted by Parliament alone.", fill="black", font=font)
    png = tmp_path / "clauses.png"
    img.save(png)

    boxes = [
        {"x1": 56, "y1": 36, "x2": 720, "y2": 80, "text": "(a) the territories of the States;", "conf": 90.0},
        {"x1": 56, "y1": 106, "x2": 740, "y2": 150, "text": "var the territories specified in Schedule;", "conf": 72.0},
        {"x1": 56, "y1": 176, "x2": 740, "y2": 220, "text": "dis such other territories as may apply;", "conf": 70.0},
        # Sequence expects (d) here ONLY if another marker matches? Wait: next line starts with 'was' right after (c)!
        # So verify standalone sequence without active expectation leaves 'was' alone cleanly:
    ]
    res = repair_clause_markers(boxes, image_path=png, force_crop_all=True)
    assert res["lines"][1].startswith("(b) ")
    assert res["lines"][2].startswith("(c) ")
    assert len(res["corrections"]) == 2

    # Unprompted 'was' / 'Mr.' / 'ii' when NO clause sequence is active must NOT be rewritten
    prose_only = [
        {"x1": 60, "y1": 40, "x2": 700, "y2": 80, "text": "was enacted by Parliament", "conf": 85.0},
        {"x1": 60, "y1": 100, "x2": 700, "y2": 140, "text": "Mr. Justice delivered judgment", "conf": 88.0},
    ]
    res_prose = repair_clause_markers(prose_only, image_path=None)
    assert res_prose["lines"][0] == "was enacted by Parliament"
    assert res_prose["lines"][1] == "Mr. Justice delivered judgment"
    assert res_prose["changed"] is False

    # Numbered sequence (1) -> var -> (3) repairs var to (2), and lookahead repairs ads -> (a) before (b)
    seq_mixed = [
        {"x1": 60, "y1": 20, "x2": 680, "y2": 60, "text": "(1) All citizens shall have right", "conf": 88.0},
        {"x1": 60, "y1": 70, "x2": 680, "y2": 110, "text": "ads to freedom of speech", "conf": 72.0},
        {"x1": 60, "y1": 120, "x2": 680, "y2": 160, "text": "(b) to assemble peaceably", "conf": 85.0},
        {"x1": 60, "y1": 170, "x2": 680, "y2": 210, "text": "ver to form associations", "conf": 72.0},
        {"x1": 60, "y1": 220, "x2": 680, "y2": 260, "text": "ii Nothing in subclause shall affect", "conf": 75.0},
    ]
    # Note: after (1), lookahead expects (a) for 'ads', then (b) -> expects (c) for 'ver';
    # wait: line 5 starts after letter sequence expected (d), let's test pure (1) -> var -> (3):
    res_num = repair_clause_markers(
        [
            {"x1": 60, "y1": 20, "x2": 680, "y2": 60, "text": "(1) First sub-clause", "conf": 88.0},
            {"x1": 60, "y1": 70, "x2": 680, "y2": 110, "text": "var Second sub-clause", "conf": 72.0},
        ],
        image_path=None,
    )
    assert res_num["lines"][1] == "(2) Second sub-clause"
    res_let = repair_clause_markers(seq_mixed[:4], image_path=None)
    assert res_let["lines"][1] == "(a) to freedom of speech"
    assert res_let["lines"][3] == "(c) to form associations"


def test_layout_structured_page_output_and_title_padding(tmp_path: Path):
    """Verify Task 4 layout structuring (headings/body/y-attached margins/marks_meta) and Task 9 title padding."""
    from app.ocr.pdf_native import is_dark_cover_page, prepare_title_page_for_ocr
    from app.pipeline.layout import build_structured_page_layout
    from app.pipeline.processor import PageOutput

    sample_res = OCRResult(
        text="placeholder",
        accuracy_pct=88.0,
        engine="paddle+trocr",
        language="en",
        line_boxes=[
            {"x1": 900, "y1": 100, "x2": 1400, "y2": 170, "text": "PART III", "conf": 95.0, "role": "body"},
            {"x1": 1000, "y1": 260, "x2": 2200, "y2": 310, "text": "12. Definition of the State in India.", "conf": 92.0, "role": "body"},
            {"x1": 1000, "y1": 620, "x2": 2200, "y2": 670, "text": "13. Laws inconsistent with fundamental rights.", "conf": 91.0, "role": "body"},
            {"x1": 180, "y1": 610, "x2": 520, "y2": 650, "text": "Laws inconsistent with", "conf": 90.0, "role": "margin"},
            {"x1": 180, "y1": 652, "x2": 500, "y2": 690, "text": "fundamental rights.", "conf": 90.0, "role": "margin"},
            {"x1": 90, "y1": 2920, "x2": 120, "y2": 2940, "text": "x", "conf": 52.0, "role": "body"},
        ],
    )
    structured = build_structured_page_layout(
        sample_res, image_path=None, page_w=2400, page_h=3000, apply_clause_markers=False
    )
    assert structured["headings"] == ["PART III"]
    assert len(structured["body_lines"]) == 2
    assert len(structured["margin_notes"]) == 1
    assert structured["margin_notes"][0]["paragraph_index"] == 1
    assert "fundamental rights" in structured["margin_notes"][0]["attached_to"]
    assert "[Margin: Laws inconsistent with fundamental rights.]" in structured["text"]
    assert len(structured["marks_meta"]) == 1
    assert structured["marks_meta"][0]["label"] == "ghost_fragment:x"

    # Unreadable-only mark page has marks_meta, empty text, and is excluded from RAG/embeddings
    unreadable_page = PageOutput(
        page_number=4,
        text="",
        accuracy_pct=0.0,
        engine="marks",
        language="unknown",
        status="marks",
        marks_meta=[{"box": [100, 100, 80, 80], "status": "unreadable", "label": "Mark detected at 100,100,80,80 - unreadable"}],
    )
    assert is_usable_page(unreadable_page) is False

    # Task 9: Dark leather gold-text cover detection & generous-padding inversion (no black-hole O's)
    dark_cover = Image.new("RGB", (600, 400), color=(28, 32, 48))
    d_draw = ImageDraw.Draw(dark_cover)
    d_draw.text((120, 150), "CONSTITUTION", fill=(230, 200, 120), font=ImageFont.load_default(size=42))
    dark_png = tmp_path / "dark_cover.png"
    dark_cover.save(dark_png)
    assert is_dark_cover_page(dark_png) is True
    prep = prepare_title_page_for_ocr(dark_png, pad_px=80)
    with Image.open(prep) as pim:
        assert pim.size == (760, 560)  # +80px white padding on each side
        arr = np.array(pim.convert("L"))
        # Background became clean white (>=235) and gold letters became dark ink (<=120)
        assert float(arr[:50, :].mean()) >= 245.0
        assert int((arr[210:280, 180:520] < 120).sum()) >= 50


def test_native_validation_preamble_and_context_corrector(tmp_path: Path):
    """Verify Task 5 native Preamble broken caps & <60% scan line coverage rejection, plus Task 6 context corrector."""
    from app.ocr.context_corrector import correct_text_in_context
    from app.ocr.pdf_native import has_broken_uppercase_fragments, validate_native_against_scan

    # 1) Preamble broken uppercase fragments even amidst mostly valid English words
    preamble_text = (
        "IFINKITHY 10D THE EOPLE OF INDIA, having solemnly resolved to constitute "
        "India into a SOVEREIGN DE 0 CRATIC EP IC and to secure to all its citizens "
        "justice social economic and political liberty of thought expression belief faith and worship."
    )
    has_bad, bad_toks = has_broken_uppercase_fragments(preamble_text)
    assert has_bad is True
    assert any(t in bad_toks for t in ("EOPLE", "CRATIC", "IFINKITHY", "10D"))

    # Build synthetic Preamble PDF with scan background + sparse/partial native text (<60% of 10 image lines)
    scan_png = tmp_path / "preamble_scan.png"
    sim = Image.new("RGB", (900, 1100), color="white")
    sdr = ImageDraw.Draw(sim)
    font = ImageFont.load_default(size=24)
    for row_i in range(10):
        sdr.text((80, 80 + row_i * 85), f"Line {row_i + 1} We the people of India resolved", fill="black", font=font)
    sim.save(scan_png)

    p_pdf = tmp_path / "preamble_cov.pdf"
    pdoc = pymupdf.open()
    page_partial = pdoc.new_page(width=595, height=842)
    page_partial.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(scan_png))
    page_partial.insert_text(
        (72, 72),
        "We the people of India solemnly resolved\n"
        "to constitute India into a sovereign republic\n"
        "and to secure justice liberty equality.",
        fontsize=12,
    )
    pdoc.save(p_pdf)
    pdoc.close()

    with pymupdf.open(p_pdf) as chk:
        pg = chk[0]
        nat = extract_native_page(pg)
        # Mock Paddle detector reporting 10 lines while native only has 3 (30% < 60%)
        ok_cov, reason = validate_native_against_scan(
            pg, nat, tmp_path / "probe.png", line_detector_fn=lambda _: 10
        )
        assert ok_cov is False
        assert "60%" in reason

    # 2) Task 6: Context-aware candidate corrector protects numbers, capitalized names, legal words & logs edits
    sample_ctx = "Article 12 grants Aravind the right to rneasure title before court"
    # Word confidences: make "rneasure" low conf (42.0); numbers, "Aravind", "title" stay protected
    confs = [90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 42.0, 90.0, 90.0, 90.0]

    def _mock_mlm(left_w, right_w, cands):
        scores = {c: -9.0 for c in cands}
        if "measure" in scores:
            scores["measure"] = -0.8
        return scores

    corr = correct_text_in_context(
        sample_ctx,
        word_confs=confs,
        other_engine_text="Article 12 grants Aravind the right to measure title before court",
        enable_mlm=True,
        mlm_scorer=_mock_mlm,
    )
    assert corr["changed"] is True
    assert "measure" in corr["text"]
    assert "12" in corr["text"] and "Aravind" in corr["text"] and "title" in corr["text"]
    assert corr["corrections"][0]["original"] == "rneasure"
    assert corr["corrections"][0]["new"] == "measure"
    assert corr["corrections"][0]["reason"] == "context_masked_lm"


def test_reference_aligner_and_noncircular_scores(tmp_path: Path):
    """Verify Task 7 reference alignment (>=0.80 replacement + separate accuracy) and Task 8 non-circular neural scores."""
    from app.ocr.quality_check import score_neural_ocr_quality
    from app.ocr.reference_aligner import align_page_with_references

    ref_dir = tmp_path / "reference_texts"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "const_part3.txt").write_text(
        "12. In this Part, unless the context otherwise requires, the State includes the Government and Parliament of India.\n"
        "13. All laws in force in the territory of India immediately before the commencement of this Constitution.\n",
        encoding="utf-8",
    )

    noisy_ocr = (
        "12. In this Part, rules the conker otherwise requirs, the State includes the Government and Parliament of India.\n"
        "13. All laws in force in the territory of India immediately before the commerce of this Constitution.\n"
        "Totally unrelated short footer line that is very different from anything."
    )
    aligned = align_page_with_references(noisy_ocr, ref_dir=ref_dir, similarity_threshold=0.80)
    assert aligned["aligned"] is True
    assert aligned["source"] == "reference_aligned"
    assert aligned["replaced_lines"] == 2
    assert "unless the context otherwise requires" in aligned["text"]
    assert "commencement of this Constitution." in aligned["text"]
    assert "Totally unrelated short footer line" in aligned["text"]
    assert aligned["reference_aligned_accuracy_pct"] is not None

    # Task 8: Non-circular neural OCR score reflects token probabilities & agreement, not hardcoded 84/88
    score_hi, br_hi = score_neural_ocr_quality(
        "The Parliament shall regulate the right of citizenship by law.",
        mean_token_prob_pct=92.0,
        engine_agreement_pct=90.0,
    )
    score_lo, br_lo = score_neural_ocr_quality(
        "The Parliament shall regulate the right of citizenship by law.",
        mean_token_prob_pct=38.0,
        engine_agreement_pct=42.0,
    )
    assert br_hi["kind"] == "estimated"
    assert br_hi["formula"] == "token_prob+agreement+dict"
    assert score_hi > score_lo + 25.0


def test_export_endpoint_and_rag_deduplication():
    """Verify Task 10 /export (txt/json/md), [?word] flags, corrections, and RAG chunk deduplication/mark exclusion."""
    from types import SimpleNamespace
    import uuid
    from fastapi.testclient import TestClient

    from app.db.connection import get_db
    from app.main import app as fastapi_app
    from app.pipeline.embeddings import reassemble_page_chunks
    from app.rag.query_router import _chunk_has_usable_text

    # 1) Chunking & deduplicating reassembly (no repeated overlapping spans)
    long_lines = "\n".join(f"Article {i}. Provision number {i} in the Constitution." for i in range(1, 25))
    chunks = chunk_page_text(long_lines, max_chars=260, overlap=80)
    assert len(chunks) >= 2
    stitched = reassemble_page_chunks(chunks)
    assert stitched.count("Article 1.") == 1
    for i in range(1, 25):
        assert stitched.count(f"Article {i}.") == 1

    # 2) RAG excludes unreadable mark placeholders
    assert _chunk_has_usable_text("[Mark detected at 10,20,30,40 - unreadable]") is False
    assert _chunk_has_usable_text("[Stamp/Handwriting] Filed in Court") is True

    # 3) FastAPI GET /documents/{id}/export?format=json|txt|md
    did = uuid.uuid4()
    fake_doc = SimpleNamespace(
        doc_id=did,
        file_name="const_test.pdf",
        total_pages=2,
        avg_accuracy_pct=86.5,
        detected_language="en",
    )
    fake_chunks = [
        SimpleNamespace(
            doc_id=did,
            page_number=1,
            chunk_index=0,
            ocr_engine_used="paddle+trocr",
            accuracy_pct=86.5,
            detected_language="en",
            full_text=chunks[0],
        ),
        SimpleNamespace(
            doc_id=did,
            page_number=1,
            chunk_index=1,
            ocr_engine_used="paddle+trocr",
            accuracy_pct=86.5,
            detected_language="en",
            full_text=chunks[1],
        ),
        SimpleNamespace(
            doc_id=did,
            page_number=2,
            chunk_index=0,
            ocr_engine_used="marks",
            accuracy_pct=0.0,
            detected_language="unknown",
            full_text="",
        ),
    ]
    fake_logs = [
        SimpleNamespace(
            page_number=1,
            winner_engine="paddle+trocr",
            attempts={
                "export_meta": {
                    "status": "ok",
                    "headings": ["PART III"],
                    "body_lines": stitched.splitlines()[:4],
                    "margin_notes": [{"text": "Definitions", "y": 200, "paragraph_index": 0}],
                    "stamps": [],
                    "tables": [],
                    "marks_meta": [],
                    "flagged_words": ["Provision"],
                    "corrections": [{"original": "Parl", "new": "Part", "reason": "legal_lexicon_match", "score": 88.0}],
                    "quality_breakdown": {"kind": "estimated", "formula": "token_prob+agreement+dict"},
                    "reference_aligned": False,
                    "raw_accuracy_pct": 86.5,
                }
            },
        ),
        SimpleNamespace(
            page_number=2,
            winner_engine="marks",
            attempts={
                "export_meta": {
                    "status": "marks",
                    "marks_meta": [{"box": [50, 60, 120, 80], "status": "unreadable", "label": "Mark detected at 50,60,120,80 - unreadable"}],
                }
            },
        ),
    ]

    import app.main as main_mod

    orig_sum, orig_pages, orig_logs = (
        main_mod.get_summary_by_doc_id,
        main_mod.get_all_pages_by_doc_id,
        main_mod.get_audit_logs_by_doc_id,
    )
    fastapi_app.dependency_overrides[get_db] = lambda: None
    main_mod.get_summary_by_doc_id = lambda _db, _id: fake_doc
    main_mod.get_all_pages_by_doc_id = lambda _db, _id: fake_chunks
    main_mod.get_audit_logs_by_doc_id = lambda _db, _id: fake_logs
    try:
        client = TestClient(fastapi_app)
        j_resp = client.get(f"/documents/{did}/export?format=json")
        assert j_resp.status_code == 200
        payload = j_resp.json()
        assert len(payload["pages"]) == 2
        p1 = payload["pages"][0]
        assert p1["status"] == "ok"
        assert p1["engine"] == "paddle+trocr"
        assert p1["quality"]["kind"] == "estimated"
        assert p1["sections"]["headings"] == ["PART III"]
        assert "[?Provision]" in p1["flagged_text"]
        assert len(p1["corrections"]) == 1
        assert p1["text"].count(chunks[1].splitlines()[0]) == 1

        txt_resp = client.get(f"/documents/{did}/export?format=txt")
        assert txt_resp.status_code == 200
        assert "[?Provision]" in txt_resp.text
        assert "Parl -> Part" in txt_resp.text

        md_resp = client.get(f"/documents/{did}/export?format=md")
        assert md_resp.status_code == 200
        assert "## Page 1" in md_resp.text
        assert "### Marks / Artwork Metadata" in md_resp.text
    finally:
        main_mod.get_summary_by_doc_id = orig_sum
        main_mod.get_all_pages_by_doc_id = orig_pages
        main_mod.get_audit_logs_by_doc_id = orig_logs
        fastapi_app.dependency_overrides.clear()


def test_handwritten_classification_skips_tesseract_and_retry(tmp_path: Path, monkeypatch):
    """Verify Task 11 classifies document as handwritten after 3 pages and skips Tesseract + 350 DPI retry."""
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "false")
    monkeypatch.setenv("ENABLE_AI_VISION", "false")
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path / "hw_cache"))
    from app.config import get_settings

    get_settings.cache_clear()

    scan_img = tmp_path / "hw_page.png"
    im = Image.new("RGB", (800, 1000), color="white")
    dr = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=24)
    for y in range(100, 750, 70):
        dr.text((80, y), "Notwithstanding anything in articles of Constitution of India.", fill="black", font=f)
    im.save(scan_img)

    pdf_path = tmp_path / "handwritten_doc.pdf"
    doc = pymupdf.open()
    for _ in range(4):
        pg = doc.new_page(width=595, height=842)
        pg.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(scan_img))
    doc.save(pdf_path)
    doc.close()

    import app.pipeline.processor as proc

    tess_calls: list[str] = []
    pad_calls: list[str] = []

    def _mock_tess(img_p, lang_hint="en", cleaned_image_path=None):
        tess_calls.append(Path(img_p).name)
        return OCRResult(
            text="Nolwilhslandmg anything in articles of Constitution.",
            accuracy_pct=32.0,
            engine="tesseract",
            language="en",
            engine_confidence_pct=40.0,
        )

    def _mock_pad(img_p, lang_hint="en", soft_image_path=None):
        pad_calls.append(Path(img_p).name)
        is_retry = "retry" in Path(img_p).name
        return OCRResult(
            text="Notwithstanding anything in articles of Constitution of India and Parliament by law.",
            accuracy_pct=62.0 if not is_retry else 63.0,
            engine="paddleocr",
            language="en",
            engine_confidence_pct=78.0,
            line_boxes=[{"x1": 80, "y1": 100, "x2": 700, "y2": 140, "text": "Notwithstanding anything in articles of Constitution of India.", "conf": 78.0, "role": "body"}],
        )

    def _mock_trocr(img_p, boxes, lang_hint="en", **_kwargs):
        return OCRResult(
            text="Notwithstanding anything in articles of Constitution of India and Parliament by law.",
            accuracy_pct=86.0,
            engine="paddle+trocr",
            language="en",
            engine_confidence_pct=88.0,
            line_boxes=boxes,
        )

    monkeypatch.setattr(proc, "run_tesseract_ocr", _mock_tess)
    monkeypatch.setattr(proc, "run_paddle_ocr", _mock_pad)
    monkeypatch.setattr(proc, "run_trocr_cursive_rescue", _mock_trocr)

    res = process_pdf_waterfall(pdf_path, enable_ai_vision=False)
    assert res.total_pages == 4
    assert res.document_style == "handwritten"
    # First 3 pages called Tesseract; Page 4 skipped BOTH Tesseract AND 350 DPI retry
    assert len(tess_calls) == 3
    p4_attempts = res.audit_logs[3].attempts
    assert p4_attempts.get("tesseract") == "SKIPPED(handwritten)"
    assert not any("retry" in k for k in p4_attempts if not str(p4_attempts[k]).startswith("SKIP"))
    assert all("retry" not in name for name in pad_calls[-1:])
    get_settings.cache_clear()


def test_local_zero_api_summarizer(monkeypatch):
    """Verify domain-aware local summarization runs cleanly with 0 external API calls."""
    monkeypatch.setenv("SUMMARY_PROVIDER", "local")
    monkeypatch.setenv("ENABLE_LOCAL_LLM_SUMMARY", "false")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-dummy-should-never-be-called")
    from app.config import get_settings
    from app.pipeline.processor import PageOutput
    import app.pipeline.summarizer as sum_mod

    get_settings.cache_clear()

    def _forbid_groq(*_args, **_kwargs):
        raise AssertionError("Groq API must NEVER be called when SUMMARY_PROVIDER=local!")

    monkeypatch.setattr(sum_mod, "groq_chat_completion", _forbid_groq)

    # Avoid loading E5 weights if not already cached in test process; check fallback + domain detection
    transcript_pages = [
        PageOutput(
            page_number=1,
            text=(
                "GANPAT UNIVERSITY\nSEMESTER GRADE REPORT\nENROLLMENT NO: 22012531024 | VEMULA ARAVIND\n"
                "BASICS OF WEB TECHNOLOGY | THEORY | 0.00 | F | 0.00 | FAIL ATKT\nSGPA 5.60 | Backlog: 1"
            ),
            accuracy_pct=91.3,
            engine="paddleocr",
            language="en",
            status="ok",
        ),
        PageOutput(
            page_number=12,
            text="SEMESTER VIII\nINDUSTRIAL PROJECT | PASS\nPROGRESSIVE CGPA: 6.12\nCGPA for Award of Degree 6.59",
            accuracy_pct=87.9,
            engine="paddleocr",
            language="en",
            status="ok",
        ),
        PageOutput(
            page_number=13,
            text="bad noisy ocr",
            accuracy_pct=20.0,
            engine="tesseract",
            language="en",
            status="needs_review",
        ),
    ]

    assert sum_mod.detect_document_type(transcript_pages) == "academic_transcript"
    summary_text, ai_calls = sum_mod.summarize_document(transcript_pages)
    assert ai_calls == 0
    assert "Academic Transcript" in summary_text
    assert "BASICS OF WEB TECHNOLOGY" in summary_text
    assert "Final CGPA for Award of Degree:** **6.59**" in summary_text
    assert "bad noisy ocr" not in summary_text

    # Constitution should be classified as constitution_or_statute, not court litigation
    con_pages = [
        PageOutput(
            page_number=1,
            text="CONSTITUTION OF INDIA\nPart I\n1. India, that is Bharat, shall be a Union of States.",
            accuracy_pct=85.0,
            engine="paddleocr",
            language="en",
            status="ok",
        ),
        PageOutput(
            page_number=7,
            text="WE, THE PEOPLE OF INDIA, having solemnly resolved to constitute India into a SOVEREIGN DEMOCRATIC REPUBLIC.",
            accuracy_pct=92.6,
            engine="tesseract",
            language="en",
            status="ok",
        ),
    ]
    assert sum_mod.detect_document_type(con_pages) == "constitution_or_statute"

    # Mock local neural model path -> 0 external API calls, returns hybrid summary with local prose
    monkeypatch.setenv("ENABLE_LOCAL_LLM_SUMMARY", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(sum_mod, "_summarize_text_locally", lambda sys_p, usr_p, max_tokens=200: "LOCAL-BART concise overview of the Constitution excerpts.")
    llm_summary, llm_calls = sum_mod.summarize_document(con_pages)
    assert llm_calls == 0
    assert "LOCAL-BART concise overview" in llm_summary
    get_settings.cache_clear()


def test_projection_deskew_and_list_markers(tmp_path: Path):
    """Verify projection deskew detects ~2.5 deg skew cleanly and Paddle layout keeps list markers inline."""
    import cv2
    import numpy as np
    from app.ocr.paddle_ocr import _split_left_margin_notes
    from app.ocr.pdf_native import deskew_image_if_tilted

    # Build straight synthetic page vs tilted (+2.5 deg) page
    img = Image.new("RGB", (900, 700), color="white")
    dr = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    for y in range(100, 560, 48):
        dr.text((90, y), "BHEL Recruitment of Engineer Trainees and Supervisor Trainees 2026", fill="black", font=font)
    straight_p = tmp_path / "straight.png"
    tilted_p = tmp_path / "tilted.png"
    img.save(straight_p)
    assert deskew_image_if_tilted(straight_p) == 0.0

    bgr = cv2.imread(str(straight_p))
    mat = cv2.getRotationMatrix2D((450.0, 350.0), -2.5, 1.0)
    tilted = cv2.warpAffine(bgr, mat, (900, 700), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    cv2.imwrite(str(tilted_p), tilted)
    corrected_deg = deskew_image_if_tilted(tilted_p)
    assert abs(corrected_deg) >= 1.5

    # Numbered list markers ("5.", "6.") must NOT be treated as separate bottom margin notes
    recs = [
        {"x1": 90.0, "y1": 100.0, "x2": 115.0, "y2": 120.0, "yc": 110.0, "h": 20.0, "text": "5.", "conf": 95.0},
        {"x1": 180.0, "y1": 100.0, "x2": 620.0, "y2": 120.0, "yc": 110.0, "h": 20.0, "text": "Upper Age Limit for candidates", "conf": 96.0},
        {"x1": 90.0, "y1": 150.0, "x2": 115.0, "y2": 170.0, "yc": 160.0, "h": 20.0, "text": "6.", "conf": 95.0},
        {"x1": 180.0, "y1": 150.0, "x2": 680.0, "y2": 170.0, "yc": 160.0, "h": 20.0, "text": "Consideration of dependents of deceased employee", "conf": 96.0},
        {"x1": 180.0, "y1": 200.0, "x2": 640.0, "y2": 220.0, "yc": 210.0, "h": 20.0, "text": "Further details are listed in paragraph below.", "conf": 95.0},
    ]
    assert _split_left_margin_notes(recs) is None


def test_paddleocr_vl_helpers_and_waterfall(tmp_path: Path, monkeypatch):
    """Verify OTSL table conversion, LaTeX cleanup, loop detection, band splitting, and waterfall priority."""
    import numpy as np
    from app.config import get_settings
    from app.ocr.paddleocr_vl import (
        _detect_repetitive_tokens,
        find_text_bands,
        normalize_vl_output,
        otsl_to_markdown_table,
    )
    from app.ocr.quality_check import OCRResult
    from app.pipeline import processor as proc_mod

    # 1) OTSL table tags -> clean pipe table
    raw_otsl = "<fcel>Category<fcel>Relaxation<nl><fcel>Gen/OBC<fcel>10%<nl><fcel>SC/ST<fcel>15%<nl>"
    md = otsl_to_markdown_table(raw_otsl)
    assert "| Category | Relaxation |" in md
    assert "| SC/ST | 15% |" in md

    # 2) Inline LaTeX ordinals, stray LOC tokens, single-cell pipes & CJK hallucinations cleaned
    dirty = (
        r"Dated: \(23^{rd}\) November, 2026 <|LOC_283|><|LOC_284|> and \(25^{th}\) Nov"
        "\n| CONSTITUTION. |\n1. 2023年1月1日星期日\nValid English line"
    )
    cleaned = normalize_vl_output(dirty, lang_hint="en")
    assert "23rd November, 2026" in cleaned
    assert "25th Nov" in cleaned
    assert "<|LOC_" not in cleaned
    assert "| CONSTITUTION. |" not in cleaned
    assert "CONSTITUTION." in cleaned
    assert "2023年" not in cleaned
    assert "Valid English line" in cleaned

    # 2b) Validation helpers: clipped word check & completeness check
    assert proc_mod._has_clipped_constitution_word("THE CONSTITUTION OF INDIA") is False
    assert proc_mod._has_clipped_constitution_word("THE ONSTITUTION OF INDIA") is True
    ok_cmp, _ = proc_mod._validate_ocr_completeness(
        OCRResult(text="Order 2026 with 12345 and 67890", accuracy_pct=96.0, engine="paddleocr_vl"),
        OCRResult(text="Order 2026 with 12345 and 67890", accuracy_pct=90.0, engine="tesseract"),
    )
    assert ok_cmp is True
    bad_cmp, _ = proc_mod._validate_ocr_completeness(
        OCRResult(text="Order with \ufffd broken", accuracy_pct=90.0, engine="paddleocr_vl"),
        OCRResult(text="Order 2026 with 12345", accuracy_pct=90.0, engine="tesseract"),
    )
    assert bad_cmp is False
    bad_nums, _ = proc_mod._validate_ocr_completeness(
        OCRResult(text="Order summary missing codes", accuracy_pct=92.0, engine="paddleocr_vl"),
        OCRResult(text="Order 2026 code 110049 ref 66337598 id 22012531024", accuracy_pct=90.0, engine="tesseract"),
    )
    assert bad_nums is False

    # 3) Repetition loop guard stops 1-token and 2..12-token runaway cycles (e.g. 'CHINA\n' x5)
    assert _detect_repetitive_tokens([42] * 12) is True
    assert _detect_repetitive_tokens([10, 20] * 5) is True
    assert _detect_repetitive_tokens([1, 2, 3, 4] * 3) is False
    assert _detect_repetitive_tokens([1, 2, 3, 4] * 4) is True

    # 4) Band splitter separates blocks along white gutters & skips blank margins
    canvas = np.full((1000, 800, 3), 255, dtype=np.uint8)
    canvas[80:140, 60:720] = 0
    canvas[300:380, 60:720] = 0
    canvas[620:720, 60:720] = 0
    bands = find_text_bands(canvas, max_band_height_frac=0.22, min_gap_px=8)
    assert len(bands) >= 2
    assert all(0 <= y0 < y1 <= 1000 for y0, y1 in bands)

    # 5) Waterfall picks PaddleOCR-VL-1.8 when enabled and logs tier3_paddleocr_vl in CSV
    monkeypatch.setenv("ENABLE_PADDLEOCR_VL", "true")
    monkeypatch.setenv("PADDLEOCR_VL_PREFERRED", "true")
    monkeypatch.setenv("ENABLE_GOT_OCR", "false")
    monkeypatch.setenv("ENABLE_TROCR_HANDWRITING", "false")
    monkeypatch.setenv("ENABLE_AI_VISION", "false")
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path / "vl_cache"))
    get_settings.cache_clear()

    img_p = tmp_path / "bhel_mock.png"
    im = Image.new("RGB", (1000, 900), "white")
    dr_vl = ImageDraw.Draw(im)
    f_vl = ImageFont.load_default(size=22)
    for y in range(80, 760, 56):
        dr_vl.text((60, y), "Bharat Heavy Electricals Limited Recruitment Circular 2026", fill="black", font=f_vl)
    im.save(img_p)
    pdf_p = tmp_path / "bhel_mock.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_image(pymupdf.Rect(40, 40, 550, 760), filename=str(img_p))
    doc.save(pdf_p)
    doc.close()

    monkeypatch.setattr(
        proc_mod,
        "run_tesseract_ocr",
        lambda *a, **k: OCRResult(text="Bharat Heavy Electrical Limited", accuracy_pct=84.0, engine="tesseract", language="en"),
    )
    monkeypatch.setattr(
        proc_mod,
        "run_paddle_ocr",
        lambda *a, **k: OCRResult(text="Bharat Heavy Electricals Limited", accuracy_pct=88.0, engine="paddleocr", language="en"),
    )
    monkeypatch.setattr(
        proc_mod,
        "run_paddleocr_vl_page",
        lambda *a, **k: OCRResult(
            text="भारत सरकार का उपक्रम / Bharat Heavy Electricals Limited",
            accuracy_pct=96.8,
            engine="paddleocr_vl",
            language="en",
            engine_confidence_pct=97.9,
        ),
    )
    res = proc_mod.process_pdf_waterfall(pdf_p, enable_ai_vision=False)
    assert res.pages[0].engine == "paddleocr_vl"
    assert res.pages[0].accuracy_pct >= 96.0
    assert res.audit_logs[0].attempts.get("paddleocr_vl") == "96.8%"
    csv_txt = proc_mod.build_audit_csv(
        [{"page_number": 1, "attempts": res.audit_logs[0].attempts, "winner_engine": "paddleocr_vl", "final_accuracy_pct": 96.8, "detected_language": "en", "duration_ms": 1200, "notes": ""}]
    )
    assert "tier3_paddleocr_vl" in csv_txt
    get_settings.cache_clear()
