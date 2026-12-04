#!/usr/bin/env python3
"""
Read a PDF (notes, textbook chapter, slides) so it can be asked about like a lecture.

    python3 pdf_ingest.py notes.pdf --name dbms_notes      # then: python3 stage3_index.py

Each page becomes one "slide":
  * its text, extracted with pdfplumber and cleaned (broken hyphenation, line breaks);
  * its image (data/<id>/slides/slide_NNN.jpg), shown when an answer cites the page;
  * if it has images / graphs, mathematical fonts or many formula symbols, tables, or almost
    no text (a scanned page), a vision model also reads it: formulas in LaTeX, figures and
    graphs described, tables copied - only what plain text extraction missed.

The result is stored exactly like a lecture (transcript.json + slides.json), with page n at
[(n-1)*60, n*60) seconds, so indexing, search, the LEAP-RAG evidence path and every answer
type work unchanged; labels show "p. n" instead of a time (pipeline.span_label).
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import config
import pipeline

MATH_FONTS = ("cmmi", "cmsy", "cmex", "math", "symbol", "mt extra", "stix", "cambria math", "msbm", "esint")
MATH_CHARS = set("∑∫∮√∞∂∆∇πθλμσΩαβγδεφψωΣΠ≤≥≠≈±×÷→⇒⇔∈∉⊂⊆∪∩∀∃^_=")

VISION_PROMPT = """This is page {page} of a study document. A student will ask questions about it.

Text already extracted from the page (may have broken formulas):
---
{text}
---

Add ONLY what that text misses or garbles:
- every formula or equation, written in LaTeX ($...$ inline, $$...$$ on its own line);
- every graph, chart, diagram, picture or figure: what it shows, axes and units, trends and key values;
- every table, as a markdown table.
If the extracted text is empty (a scanned page), transcribe the whole page.
Do not add anything that is not on the page. If nothing is missing, reply exactly: NOTHING"""


class PdfError(Exception):
    pass


def _good_title(t):
    """The PDF's own title, unless it is the usual junk ("untitled", "Microsoft Word - x.docx")."""
    t = str(t or "").strip()
    junk = ("untitled", "microsoft word", "microsoft powerpoint", "slide 1", "document", "pdf", "title")
    if len(t) < 4 or t.lower().startswith(junk) or re.search(r"\.(docx?|pptx?|tex|odt)$", t, re.I):
        return None
    return t


_NOTHING = re.compile(r"\bNOTHING\b|^\W*nothing (is )?(missing|to add)|text (extraction )?is complete", re.I)


def clean_vision(out):
    """The vision model's additions, or '' when it says nothing is missing (in any wording)."""
    out = (out or "").strip()
    out = re.sub(r"^```\w*\s*|\s*```$", "", out).strip()          # stray code fences
    if not out or (_NOTHING.search(out[:400]) and len(out) < 600):
        return ""
    out = re.sub(r"^(nothing (is )?missing|the (provided|extracted) text)[^\n]*\n+", "", out, flags=re.I).strip()
    return out


def clean_text(t):
    t = (t or "").replace("\u00ad", "")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)                 # hyphenated line breaks
    t = re.sub(r"[ \t]+", " ", t)
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    return "\n\n".join(p for p in paras if p)


def page_needs_vision(page, text, mode="auto"):
    """Why a vision model should read this page ('' = it need not)."""
    if mode == "all":
        return "all pages"
    if mode == "off":
        return ""
    words = len(text.split())
    if words < 25:
        return "little or no text (scanned page or figure)"
    area = float(page.width * page.height) or 1.0
    big = [im for im in page.images
           if (float(im.get("width", 0)) * float(im.get("height", 0))) / area > 0.04]
    if big:
        return "images or figures"
    fonts = {str(c.get("fontname", "")).lower() for c in page.chars[:4000]}
    if any(m in f for f in fonts for m in MATH_FONTS):
        return "mathematical fonts"
    if sum(ch in MATH_CHARS for ch in text) / max(1, len(text)) > 0.02:
        return "formulas"
    try:
        if page.find_tables():
            return "tables"
    except Exception:
        pass
    return ""


def _segments(page_no, text, words_per_segment=70):
    """Split one page's text into transcript-like segments inside that page's time slot."""
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    groups, cur = [], []
    for s in sentences:
        if not s.strip():
            continue
        cur.append(s.strip())
        if sum(len(x.split()) for x in cur) >= words_per_segment:
            groups.append(" ".join(cur))
            cur = []
    if cur:
        groups.append(" ".join(cur))
    start = (page_no - 1) * pipeline.PAGE_SECONDS
    step = pipeline.PAGE_SECONDS / max(1, len(groups))
    return [{"start": round(start + i * step, 2), "end": round(start + (i + 1) * step - 0.01, 2), "text": g}
            for i, g in enumerate(groups)]


def process(pdf_path, video_id, data_dir=None, vision=None, describe=None, progress=print, title=None):
    """
    Read the PDF into data/<video_id>/. describe(image_bytes, prompt) -> str replaces the
    vision model (tests). Returns {"pages", "vision_pages", "vision_errors", "words"}.
    """
    import pdfplumber
    import pypdfium2 as pdfium
    import llm

    pdf_path = Path(pdf_path)
    data_dir = Path(data_dir or config.DATA_DIR)
    vision = vision or config.PDF_VISION
    vdir = data_dir / video_id
    (vdir / "slides").mkdir(parents=True, exist_ok=True)
    describe = describe or (lambda img, prompt: llm.describe_image(img, prompt))
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        plumber = pdfplumber.open(str(pdf_path))
    except Exception as e:
        raise PdfError(f"could not open {pdf_path.name}: {e}")
    if len(plumber.pages) == 0:
        raise PdfError(f"{pdf_path.name} has no pages")

    segments, slides = [], []
    vision_pages, vision_errors, words, vision_off_reason = 0, 0, 0, None
    for i, page in enumerate(plumber.pages):
        n = i + 1
        text = clean_text(page.extract_text() or "")
        img = doc[i].render(scale=1.6).to_pil().convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        (vdir / "slides" / f"slide_{i:03d}.jpg").write_bytes(buf.getvalue())
        why = page_needs_vision(page, text, vision) if vision_off_reason is None else ""
        extra = ""
        if why:
            progress(f"page {n}/{len(plumber.pages)}: reading {why} with the vision model")
            try:
                out = clean_vision(describe(buf.getvalue(),
                                            VISION_PROMPT.format(page=n, text=text[:3000] or "(none)")))
                if out:
                    extra = out
                    vision_pages += 1
            except Exception as e:
                vision_errors += 1
                if "no vision model" in str(e):
                    vision_off_reason = str(e)       # don't retry on every page
                progress(f"page {n}: vision model unavailable ({str(e)[:120]}) - using the text only")
        elif n % 10 == 0:
            progress(f"page {n}/{len(plumber.pages)}")
        if extra and len(text.split()) < 25:
            page_text = extra                                  # scanned page: the transcription is the text
        else:
            page_text = text + (f"\n\n(Figures, formulas and tables on this page:) {extra}" if extra else "")
        if not page_text.strip():
            page_text = f"(page {n} has no readable text)"
        words += len(page_text.split())
        segments += _segments(n, page_text)
        start = i * pipeline.PAGE_SECONDS
        slides.append({"slide_id": i, "t_start": start, "t_end": start + pipeline.PAGE_SECONDS,
                       "image": f"slides/slide_{i:03d}.jpg"})
    for k, s in enumerate(segments):
        s["id"] = k
    meta_title = title or _good_title((plumber.metadata or {}).get("Title")) or pdf_path.stem
    (vdir / "transcript.json").write_text(json.dumps(
        {"video_id": video_id, "model": "pdf", "segments": segments}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    (vdir / "slides.json").write_text(json.dumps(
        {"video": pdf_path.name, "slides": slides, "method": "pdf pages"}, indent=2), encoding="utf-8")
    (vdir / "source.json").write_text(json.dumps(
        {"video_id": video_id, "url": None, "title": str(meta_title).strip() or pdf_path.stem,
         "local_path": str(pdf_path), "source_type": "pdf", "pages": len(plumber.pages)},
        indent=2, ensure_ascii=False), encoding="utf-8")
    plumber.close()
    return {"pages": len(slides), "vision_pages": vision_pages, "vision_errors": vision_errors,
            "words": words, "vision_off": vision_off_reason}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--name", default=None)
    ap.add_argument("--vision", choices=["auto", "all", "off"], default=None)
    args = ap.parse_args()
    import ingest
    vid = ingest.slugify(args.name or Path(args.pdf).stem)
    info = process(args.pdf, vid, vision=args.vision)
    print(f"{vid}: {info['pages']} pages, {info['vision_pages']} read by the vision model, {info['words']} words")
    print("next: python3 stage3_index.py --chunking slide")


if __name__ == "__main__":
    main()
