#!/usr/bin/env python3
"""
Stage 10 - fold the lecture's slide PDF into the index

NPTEL publishes slide PDFs alongside most video lectures. That PDF is the
same content your OCR is trying to read off blurry video frames - except
perfect. No transcription errors, no compression artefacts, no presenter
head blocking a corner.

What this does:

  1. Extract the text of every PDF page
  2. Work out WHICH MOMENT of the video each page corresponds to, by
     matching page text against the transcript
  3. Write the result so stage3_index.py can attach clean slide text to
     every chunk

Step 2 is the interesting part. A naive "best match per page" gets confused
when two slides say similar things. Slides are shown in order, so we use
monotonic alignment (dynamic programming, like sequence alignment): page 5
must map to a later moment than page 4. That constraint fixes most of the
confusions on its own.

Usage:
  python3 stage10_pdf.py --pdf slides/lec01.pdf --video-id os_lec01
  python3 stage10_pdf.py --pdf slides/lec01.pdf --video-id os_lec01 --show
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def fmt(s):
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


# ---------------------------------------------------------------- extract

def extract_pages(pdf_path: Path):
    """
    Per-page text. Returns [] entries for pages with nothing extractable.

    Exported slide decks sometimes have NO text layer at all - the slides are
    images. Text extraction then returns empty strings for every page and
    everything downstream silently does nothing, which is worse than an error.
    We check for that explicitly.
    """
    try:
        import pdfplumber
    except ImportError:
        sys.exit("pip install pdfplumber")

    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = (page.extract_text() or "").strip()
            pages.append({"page": i + 1, "text": " ".join(text.split())})

    non_empty = sum(1 for p in pages if len(p["text"]) > 20)
    print(f"{len(pages)} pages, {non_empty} with usable text")

    if non_empty == 0:
        sys.exit(
            "\nThis PDF has no text layer - the slides are images.\n"
            "Extraction cannot work. Options:\n"
            "  1. Use a different PDF (NPTEL often has both)\n"
            "  2. OCR it first:  ocrmypdf in.pdf out.pdf\n"
            "  3. Skip this stage and rely on OCR of video frames")
    if non_empty < len(pages) * 0.5:
        print("WARNING: over half the pages produced little text. Results "
              "will be patchy - check the PDF is not partly scanned.")
    return pages


# ---------------------------------------------------------------- align

def align_monotonic(sim):
    """
    Match PDF pages to transcript chunks in order, maximising total similarity.

    sim[i][j] = how similar page i is to chunk j.

    Because slides advance in the same order as the lecture, page i+1 must map
    to a chunk at or after page i's. This is the same dynamic programme used
    for sequence alignment, and it is what stops two similar slides from both
    grabbing the same moment.

    Returns: page index -> chunk index
    """
    P, C = sim.shape
    NEG = -1e9
    dp = np.full((P + 1, C + 1), NEG)
    back = np.zeros((P + 1, C + 1), dtype=int)
    dp[0, :] = 0.0

    for i in range(1, P + 1):
        for j in range(1, C + 1):
            # option A: page i matches chunk j
            take = dp[i - 1, j - 1] + sim[i - 1, j - 1]
            # option B: chunk j belongs to an earlier page, skip it
            skip = dp[i, j - 1]
            if take >= skip:
                dp[i, j], back[i, j] = take, 1
            else:
                dp[i, j], back[i, j] = skip, 0

    mapping = {}
    i, j = P, C
    while i > 0 and j > 0:
        if back[i, j] == 1:
            mapping[i - 1] = j - 1
            i -= 1
        j -= 1
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--video-id", required=True,
                    help="must match the folder under data/, e.g. os_lec01")
    ap.add_argument("--data", default="data")
    ap.add_argument("--min-sim", type=float, default=0.35,
                    help="below this, a page is treated as unmatched (title "
                         "slides, thank-you slides, anything not spoken about)")
    ap.add_argument("--show", action="store_true", help="print the alignment")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        sys.exit(f"no such file: {pdf_path}")

    vdir = Path(args.data) / args.video_id
    tpath = vdir / "transcript.json"
    if not tpath.exists():
        sys.exit(f"{tpath} missing - run stage1_transcribe.py first")

    pages = extract_pages(pdf_path)
    segments = json.loads(tpath.read_text(encoding="utf-8"))["segments"]

    # group the transcript into ~45s windows to align against
    windows, buf = [], []
    for s in segments:
        buf.append(s)
        if buf[-1]["end"] - buf[0]["start"] >= 45:
            windows.append({"start": buf[0]["start"], "end": buf[-1]["end"],
                            "text": " ".join(x["text"] for x in buf)})
            buf = []
    if buf:
        windows.append({"start": buf[0]["start"], "end": buf[-1]["end"],
                        "text": " ".join(x["text"] for x in buf)})

    print(f"{len(windows)} transcript windows to align against")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    pv = model.encode([p["text"] or " " for p in pages], normalize_embeddings=True,
                      show_progress_bar=False)
    wv = model.encode([w["text"] for w in windows], normalize_embeddings=True,
                      show_progress_bar=False)
    sim = np.asarray(pv) @ np.asarray(wv).T

    mapping = align_monotonic(sim)

    out, matched = [], 0
    for i, p in enumerate(pages):
        j = mapping.get(i)
        rec = {"page": p["page"], "text": p["text"],
               "t_start": None, "t_end": None, "similarity": None}
        if j is not None and sim[i, j] >= args.min_sim:
            rec.update({"t_start": windows[j]["start"],
                        "t_end": windows[j]["end"],
                        "similarity": round(float(sim[i, j]), 3)})
            matched += 1
        out.append(rec)
        if args.show:
            when = fmt(rec["t_start"]) if rec["t_start"] is not None else "  --  "
            print(f"  p{p['page']:>3}  {when}  sim {rec['similarity'] or 0:.2f}"
                  f"  {p['text'][:60]}")

    (vdir / "pdf_pages.json").write_text(
        json.dumps({"pdf": str(pdf_path), "video_id": args.video_id,
                    "n_pages": len(pages), "n_matched": matched,
                    "pages": out}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(f"\nmatched {matched}/{len(pages)} pages to a moment in the video")
    print(f"wrote {vdir}/pdf_pages.json")
    print(f"\nnext:\n  python3 stage3_index.py --chunking slide")
    print("  (chunks will now carry clean slide text from the PDF)")

    if matched < len(pages) * 0.4:
        print("\nNOTE: a low match rate usually means the PDF belongs to a "
              "different lecture, or the transcript is poor. Check a few rows "
              "above with --show before trusting this.")


if __name__ == "__main__":
    main()
