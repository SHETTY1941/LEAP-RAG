"""PDF documents: pages read (text + vision for figures/formulas), indexed, answered with page labels."""

import io
import json
import types

import pytest

import config
import llm
import pipeline

pytest.importorskip("pdfplumber")
pytest.importorskip("reportlab")


def make_pdf(path):
    """Page 1: plain text. Page 2: text + a chart image. Page 3: formula symbols and a table."""
    from PIL import Image, ImageDraw
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    text = c.beginText(60, 780)
    for line in ["Ohm's law relates voltage, current and resistance in an electric circuit.",
                 "The current through a conductor is proportional to the voltage across it.",
                 "Resistance is measured in ohms. A resistor limits the current that can flow.",
                 "In this chapter we study series and parallel circuits built from resistors.",
                 "Every example uses a battery, wires and one or more resistors."]:
        text.textLine(line)
    c.drawText(text)
    c.showPage()
    img = Image.new("RGB", (400, 260), "white")
    d = ImageDraw.Draw(img)
    d.line([(40, 220), (360, 40)], fill="black", width=4)
    d.text((150, 230), "current (A)", fill="black")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    text = c.beginText(60, 780)
    for line in ["Figure 2 shows the voltage-current graph of a resistor.",
                 "The graph is a straight line through the origin, so the resistor is ohmic.",
                 "The slope of the line equals the resistance of the resistor in ohms.",
                 "A steeper line therefore means a larger resistance and a smaller current."]:
        text.textLine(line)
    c.drawText(text)
    c.drawImage(ImageReader(buf), 60, 420, 400, 260)
    c.showPage()
    text = c.beginText(60, 780)
    for line in ["Power: P = V × I = I² × R = V² ÷ R, and energy E = P × t.",
                 "Series: R = R1 + R2 + R3. Parallel: 1/R = 1/R1 + 1/R2 ≈ smaller than each.",
                 "Δ V = I × Δ R when only the resistance changes, with I ≥ 0 and R ≠ 0 always.",
                 "Quantity   Symbol   Unit", "Voltage    V        volt", "Current    I        ampere"]:
        text.textLine(line)
    c.drawText(text)
    c.showPage()
    c.save()
    return path


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "Electric Circuits Notes.pdf")


def fake_vision(calls):
    def describe(image_bytes, prompt):
        page = int(prompt.split("This is page ")[1].split(" ")[0])
        calls.append(page)
        assert image_bytes[:2] == b"\xff\xd8"                         # a JPEG of the page
        return {2: "The graph plots voltage against current: a straight line through the origin; slope = R.",
                3: "$$P = VI = I^2 R = \\frac{V^2}{R}$$ and $$\\frac{1}{R} = \\frac{1}{R_1} + \\frac{1}{R_2}$$"
                }.get(page, "NOTHING")
    return describe


def test_pages_read_and_vision_only_where_needed(pdf, tmp_path):
    import pdf_ingest
    calls = []
    info = pdf_ingest.process(pdf, "circuits", tmp_path / "data", describe=fake_vision(calls), progress=lambda m: None)
    assert info["pages"] == 3 and info["vision_pages"] == 2 and calls == [2, 3]     # page 1 is plain text
    vdir = tmp_path / "data" / "circuits"
    segs = json.loads((vdir / "transcript.json").read_text())["segments"]
    assert all(0 <= s["start"] < 60 for s in segs if "Ohm's law relates" in s["text"])            # page 1 slot
    assert any("slope = R" in s["text"] and 60 <= s["start"] < 120 for s in segs)              # page 2 figure
    assert any("\\frac{V^2}{R}" in s["text"] and 120 <= s["start"] < 180 for s in segs)        # page 3 formula
    slides = json.loads((vdir / "slides.json").read_text())["slides"]
    assert [s["slide_id"] for s in slides] == [0, 1, 2] and all((vdir / s["image"]).exists() for s in slides)
    src = json.loads((vdir / "source.json").read_text())
    assert src["source_type"] == "pdf" and src["pages"] == 3 and src["title"] == "Electric Circuits Notes"


def test_without_a_vision_model_the_text_is_still_used(pdf, tmp_path):
    import pdf_ingest

    def unavailable(img, prompt):
        raise RuntimeError("no vision model available (set VISION_MODEL in .env)")
    info = pdf_ingest.process(pdf, "circuits", tmp_path / "data", describe=unavailable, progress=lambda m: None)
    assert info["vision_pages"] == 0 and info["vision_off"] and info["words"] > 80
    text = " ".join(s["text"] for s in json.loads((tmp_path / "data/circuits/transcript.json").read_text())["segments"])
    assert "straight line through the origin" in text                   # page text kept


def test_page_labels():
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    (d / "doc").mkdir()
    (d / "doc" / "source.json").write_text(json.dumps({"source_type": "pdf"}))
    assert pipeline.span_label("doc", 60, 119.99, d) == "p. 2"
    assert pipeline.span_label("doc", 60, 180, d) == "pp. 2–3"
    assert pipeline.point_label("doc", 125, d) == "p. 3" and pipeline.length_label("doc", 180, d) == "3 pages"
    assert pipeline.span_label("video", 70, 99, d) == "01:10 - 01:39"     # videos keep timestamps


def test_pdf_through_ingest_index_and_the_leap_answer(pdf, tmp_path, monkeypatch):
    import ingest
    from embedders import HashEmbedder
    from engine import Engine
    from retrieval import Retriever
    calls = []
    monkeypatch.setattr(llm, "describe_image", fake_vision(calls))
    monkeypatch.setattr(config, "LECTURES_DIR", tmp_path / "lectures")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    out = ingest.ingest(file=pdf, data_dir=tmp_path / "data", embed_key="hash", index_out=tmp_path / "index_slide")
    assert out["pdf"]["pages"] == 3 and calls == [2, 3]
    retr = Retriever(tmp_path / "index_slide", verbose=False, embedder=HashEmbedder())
    eng = Engine(retr)
    assert eng.lectures()[0]["kind"] == "pdf" and eng.lectures()[0]["length"] == "3 pages"
    seen = {}

    def stream(system, user, *a, **k):
        seen["prompt"] = user
        yield "Ohm's law says $V = IR$ [1].\nTITLES: [1] Ohm's law\nCOVERAGE: full"
    monkeypatch.setattr(llm, "stream_complete", stream)
    chat = {"messages": [{"role": "user", "content": "explain the voltage current graph"}],
            "lectures": [eng.lectures()[0]["id"]]}
    done = [e for e in eng.answer(chat, "explain the voltage current graph")][-1]
    labels = [s["time_label"] for s in done["msg"]["sources"]]
    assert done["msg"]["kind"] == "answer" and all(lbl.startswith("p") for lbl in labels)
    assert "slope = R" in seen["prompt"] or "straight line" in seen["prompt"]      # the figure was searchable
    assert eng.slide_at(chat["lectures"][0], 65).endswith("slide_001.jpg")          # page image for p. 2


def test_vision_model_choice(monkeypatch):
    llm._vision_choice.clear()
    monkeypatch.delenv("VISION_MODEL", raising=False)
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")

    class G:
        def __init__(self, api_key, **k):
            self.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(data=[
                types.SimpleNamespace(id="openai/gpt-oss-120b"),
                types.SimpleNamespace(id="meta-llama/llama-4-scout-17b-16e-instruct")]))
    import sys
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=G))
    assert llm.vision_model() == ("groq", "meta-llama/llama-4-scout-17b-16e-instruct")
    llm._vision_choice.clear()
    monkeypatch.setenv("VISION_MODEL", "my-vision-model")
    assert llm.vision_model() == ("groq", "my-vision-model")
    llm._vision_choice.clear()


def test_unsupported_and_empty_files_are_rejected(tmp_path):
    import ingest
    bad = tmp_path / "notes.docx"
    bad.write_bytes(b"x")
    with pytest.raises(ingest.IngestError, match="unsupported"):
        ingest.validate_source(file=bad)
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(ingest.IngestError, match="empty"):
        ingest.validate_source(file=empty)


@pytest.mark.parametrize("raw,want", [("untitled", None), ("Microsoft Word - notes.docx", None), ("", None),
                                      ("lecture3.pptx", None), ("Database Normalization Notes", "Database Normalization Notes")])
def test_pdf_titles(raw, want):
    import pdf_ingest
    assert pdf_ingest._good_title(raw) == want


# ---------------------------------------------------------------- from a real test with an IPR unit PDF

@pytest.mark.parametrize("reply", [
    "NOTHING",
    "Nothing is missing. The provided text extraction is complete and accurate for all content on the page, "
    "including the footer. **NOTHING**",
    "Nothing is missing. The provided text is a complete and accurate transcription of the page. There are no "
    "formulas, graphs, charts, diagrams, pictures, or tables on this page."])
def test_nothing_to_add_in_any_wording_is_dropped(reply):
    import pdf_ingest
    assert pdf_ingest.clean_vision(reply) == ""


def test_real_additions_are_kept_without_code_fences():
    import pdf_ingest
    assert pdf_ingest.clean_vision("```markdown\n$$P = VI$$\n```") == "$$P = VI$$"


def test_a_small_logo_does_not_trigger_the_vision_model(tmp_path):
    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    import pdf_ingest
    path = tmp_path / "logo.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "red").save(buf, "PNG")
    c.drawImage(ImageReader(buf), 500, 790, 30, 30)                 # a small header logo
    text = c.beginText(60, 760)
    for i in range(6):
        text.textLine("Intellectual property rights protect creations of the mind such as inventions and works.")
    c.drawText(text)
    c.showPage()
    c.save()
    calls = []
    info = pdf_ingest.process(path, "logo", tmp_path / "data", describe=lambda i, p: calls.append(1) or "x",
                              progress=lambda m: None)
    assert calls == [] and info["vision_pages"] == 0


def test_a_scanned_page_uses_the_transcription_as_its_text(tmp_path):
    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    import pdf_ingest
    path = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    buf = io.BytesIO()
    Image.new("RGB", (800, 1100), "white").save(buf, "PNG")
    c.drawImage(ImageReader(buf), 0, 0, A4[0], A4[1])               # a scanned page: an image, no text
    c.showPage()
    c.save()
    info = pdf_ingest.process(path, "scan", tmp_path / "data",
                              describe=lambda i, p: "Paris Convention (1883): national treatment, priority.",
                              progress=lambda m: None)
    segs = json.loads((tmp_path / "data/scan/transcript.json").read_text())["segments"]
    assert info["vision_pages"] == 1 and segs[0]["text"].startswith("Paris Convention (1883)")
