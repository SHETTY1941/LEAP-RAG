#!/usr/bin/env python3
"""
Stage 3 - transcript (+ slides) -> searchable vector index

What this does:
  1. Cuts the transcript into chunks, each carrying a start and end time
  2. Turns every chunk into a vector using an embedding model
  3. Stores the vectors in a FAISS index you can search in milliseconds

The two chunking modes are the heart of your project:

  --chunking fixed   cut every ~130 words. This is the BASELINE. Dumb, but it
                     is what almost every RAG tutorial does, and you need it
                     to prove your idea is better.

  --chunking slide   cut at slide boundaries (needs stage 2). One chunk = one
                     slide + everything the lecturer said while it was up.
                     This is YOUR CONTRIBUTION.

Build both. Keep both. Comparing them is your results chapter.

Usage:
  python stage3_index.py --chunking fixed
  python stage3_index.py --chunking slide
"""

import argparse
import bisect
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

import config

# Embedding models (and the prefixes each one needs) live in embedders.py so the
# index builder and the retriever can never disagree about them.
#
#   en    English only. 384-dim, ~130MB. Best English quality per megabyte.
#   multi 100+ languages including Hindi, Telugu, Tamil, Bengali. ~470MB.
#         A Telugu question and an English lecture chunk land near each other
#         in the SAME vector space, so no translation step is needed.
#   hash  offline lexical hashing, for tests and smoke runs ONLY (not semantic).
from embedders import EMBED_MODELS, HashEmbedder, load_embedder  # noqa: E402

log = logging.getLogger(__name__)


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_videos(data_dir: Path, lectures_dir: Path = config.LECTURES_DIR):
    """Find every video folder that stage 1 has already processed."""
    found = []
    for tj in sorted(data_dir.glob("*/transcript.json")):
        payload = json.loads(tj.read_text(encoding="utf-8"))
        vid = payload.get("video_id", tj.parent.name)

        slides = None
        sj = tj.parent / "slides.json"
        if sj.exists():
            slides = json.loads(sj.read_text(encoding="utf-8")).get("slides")

        # clean slide text from the lecture PDF, if stage10 has run. Far more
        # reliable than OCR of video frames - no transcription errors at all.
        pdf_pages = None
        pj = tj.parent / "pdf_pages.json"
        if pj.exists():
            pdf_pages = [pg for pg in json.loads(pj.read_text(encoding="utf-8"))["pages"]
                         if pg.get("t_start") is not None]

        # stage 0 leaves the original URL here so we can build real links later
        url, title = None, None
        url_file = Path(lectures_dir) / f"{vid}.url.txt"
        if url_file.exists():
            url = url_file.read_text(encoding="utf-8").strip()
        src_file = tj.parent / "source.json"          # written by ingest.py
        if src_file.exists():
            meta = json.loads(src_file.read_text(encoding="utf-8"))
            url = url or meta.get("url")
            title = meta.get("title")

        segments = [s for s in payload.get("segments", []) if s.get("text", "").strip()]
        if not segments:
            log.warning("%s: transcript is empty, skipping", vid)
            continue
        found.append({"video_id": vid, "segments": segments, "title": title,
                      "slides": slides, "pdf_pages": pdf_pages, "url": url})
    if not found:
        raise FileNotFoundError(
            f"no usable transcripts under {data_dir}/. run stage1_transcribe.py first.")
    return found


def pdf_text_for(video, t_start, t_end):
    """The PDF page whose aligned time window overlaps this chunk."""
    best, best_overlap = None, 0.0
    for pg in (video.get("pdf_pages") or []):
        overlap = min(t_end, pg["t_end"]) - max(t_start, pg["t_start"])
        if overlap > best_overlap:
            best, best_overlap = pg, overlap
    return best["text"][:1200] if best else None


def make_chunk(video_id, url, segs, idx, slide_id=None, video=None):
    start, end = segs[0]["start"], segs[-1]["end"]
    return {
        "chunk_id": f"{video_id}__{idx:04d}",
        "video_id": video_id,
        "url": url,
        "start": start,
        "end": end,
        "slide_id": slide_id,
        "slide_key": f"{video_id}__slide_{slide_id:03d}" if slide_id is not None else None,
        "ocr_text": pdf_text_for(video, start, end) if video else None,
        "text": " ".join(s["text"] for s in segs).strip(),
    }


def slides_overlapping(slides, start, end):
    """Slide ids whose window overlaps [start, end], in order."""
    return [s["slide_id"] for s in (slides or [])
            if min(end, s["t_end"]) - max(start, s["t_start"]) > 0]


def chunk_fixed(video, target_words=130, overlap_segments=1):
    """
    Baseline: accumulate segments until we hit a word budget, then cut.

    Slide references are attached for DISPLAY only (the slide with the most
    overlap); the chunk text is unchanged, so the fixed-vs-slide comparison
    still isolates the effect of slide-aware boundaries.
    """
    chunks, buf, words = [], [], 0
    fresh = 0                       # segments in buf not already emitted
    for seg in video["segments"]:
        buf.append(seg)
        fresh += 1
        words += len(seg["text"].split())
        if words >= target_words:
            chunks.append(make_chunk(video["video_id"], video["url"], buf,
                                     len(chunks), video=video))
            # carry the last segment into the next chunk so an idea split across
            # the boundary is still findable from either side
            buf = buf[-overlap_segments:] if overlap_segments else []
            words = sum(len(s["text"].split()) for s in buf)
            fresh = 0
    if fresh > 0:                   # tail (also the whole lecture if it is short)
        chunks.append(make_chunk(video["video_id"], video["url"], buf,
                                 len(chunks), video=video))
    for c in chunks:
        ids = slides_overlapping(video.get("slides"), c["start"], c["end"])
        if ids:
            best = max(ids, key=lambda sid: next(
                min(c["end"], s["t_end"]) - max(c["start"], s["t_start"])
                for s in video["slides"] if s["slide_id"] == sid))
            c["slide_id"] = best
            c["slide_key"] = f"{c['video_id']}__slide_{best:03d}"
            c["slide_ids"] = ids
    return chunks


def chunk_by_slide(video, min_words=60, max_words=320):
    """
    Your version: chunks follow slide boundaries rather than a word count.

    A transcript segment belongs to a slide if its midpoint falls inside that
    slide's time window. Midpoint, not start - a sentence that begins two
    seconds before the slide flips still belongs with the new slide.

    Two guards, because real slide detection is never clean:

      min_words  animated bullet builds and presenter insets make one real
                 slide look like eight. Merge consecutive slides until the
                 chunk is big enough to actually answer a question.

      max_words  a slide the lecturer talked over for six minutes is too big
                 for one chunk. Split it, keeping the slide reference.
    """
    slides = sorted(video["slides"] or [], key=lambda s: s["t_start"])
    if not slides:
        log.warning("%s: no slides.json - falling back to fixed chunking for "
                    "this lecture. Run stage2_slides.py to get slide-aware chunks.",
                    video["video_id"])
        return chunk_fixed(video)

    # Every segment goes to the slide on screen at its midpoint. Segments before
    # the first detected slide go to the first; segments after the last slide's
    # end (frame-count durations are often short) go to the last. Previously
    # those were silently dropped.
    starts = [s["t_start"] for s in slides]
    by_slide = {s["slide_id"]: [] for s in slides}
    for g in video["segments"]:
        mid = (g["start"] + g["end"]) / 2
        k = max(0, bisect.bisect_right(starts, mid) - 1)
        by_slide[slides[k]["slide_id"]].append(g)

    chunks = []

    def emit(segs, slide_ids):
        words = sum(len(g["text"].split()) for g in segs)
        groups = [segs]
        if words > max_words:
            n = -(-words // max_words)
            size = -(-len(segs) // n)
            groups = [segs[i:i + size] for i in range(0, len(segs), size)]
        for g in groups:
            if not g:
                continue
            c = make_chunk(video["video_id"], video["url"], g, len(chunks),
                           slide_id=slide_ids[0], video=video)
            c["slide_ids"] = slide_ids        # every slide this chunk spans
            chunks.append(c)

    buf_segs, buf_ids = [], []
    for sl in slides:
        segs = by_slide[sl["slide_id"]]
        if not segs:
            continue                          # slide shown in silence
        buf_segs.extend(segs)
        buf_ids.append(sl["slide_id"])

        if sum(len(g["text"].split()) for g in buf_segs) >= min_words:
            emit(buf_segs, buf_ids)
            buf_segs, buf_ids = [], []

    if buf_segs:                              # tail
        tail_words = sum(len(g["text"].split()) for g in buf_segs)
        if chunks and tail_words < min_words // 3:
            # a few closing words ("Thank you.") are not a segment of their own:
            # attach them to the previous chunk
            last = chunks.pop()
            prev_ids = last.get("slide_ids") or ([last["slide_id"]] if last.get("slide_id") is not None else [])
            prev_segs = [g for g in video["segments"]
                         if last["start"] <= g["start"] and g["end"] <= last["end"]]
            emit(prev_segs + buf_segs, prev_ids + buf_ids)
        else:
            emit(buf_segs, buf_ids)
    return chunks


def dedupe_chunks(chunks, threshold=0.9):
    """
    Drop chunks whose word set is a near-copy (Jaccard >= threshold) of an
    earlier chunk from the same lecture - e.g. a lecturer replaying a clip,
    or a transcript that was concatenated twice. Returns (kept, n_dropped).
    """
    from retrieval import tokenize
    kept, seen = [], {}
    for c in chunks:
        toks = set(tokenize(c["text"]))
        dup = False
        for prev in seen.get(c["video_id"], []):
            union = toks | prev
            if union and len(toks & prev) / len(union) >= threshold:
                dup = True
                break
        if dup or not toks:
            continue
        seen.setdefault(c["video_id"], []).append(toks)
        kept.append(c)
    return kept, len(chunks) - len(kept)


def build_index(chunks, outdir: Path, embed_key="en", embedder=None):
    import faiss

    if not chunks:
        raise ValueError("no chunks to index")
    cfg = EMBED_MODELS[embed_key]
    if embedder is None:
        print(f"loading embedding model '{cfg['name']}' (first run downloads it)")
        embedder = load_embedder(cfg["name"])

    # slide text (from the lecture PDF, stage10) goes into the embedded text as
    # well, so formulas and code written on the slide are searchable even if
    # never spoken aloud
    texts = [cfg["passage_prefix"] + c["text"]
             + (" " + c["ocr_text"] if c.get("ocr_text") else "")
             for c in chunks]
    print(f"embedding {len(texts)} chunks")
    vecs = embedder.encode(texts, batch_size=32, show_progress_bar=len(texts) > 64,
                           normalize_embeddings=True)
    vecs = np.ascontiguousarray(vecs, dtype="float32")
    if vecs.ndim != 2 or vecs.shape[0] != len(chunks):
        raise RuntimeError(f"embedding returned shape {vecs.shape} for {len(chunks)} chunks")

    # vectors are normalised, so inner product == cosine similarity.
    # IndexFlatIP is exact search; at a few thousand chunks it is instant.
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    # write to temporary names, then rename: a crash mid-write can never leave
    # an index whose vectors and chunks disagree
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "embed_model": cfg["name"],
        "embed_key": embed_key,
        "query_prefix": cfg["query_prefix"],
        "passage_prefix": cfg["passage_prefix"],
        "dim": int(vecs.shape[1]),
        "n_chunks": len(chunks),
        "videos": sorted({c["video_id"] for c in chunks}),
    }
    tmp = {name: outdir / f".{name}.tmp" for name in ("index.faiss", "chunks.json", "meta.json")}
    faiss.write_index(index, str(tmp["index.faiss"]))
    tmp["chunks.json"].write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp["meta.json"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for name, p in tmp.items():
        os.replace(p, outdir / name)
    return index


def make_chunks(videos, chunking="slide", target_words=130, min_words=60,
                max_words=320, dedupe_threshold=0.9, verbose=True):
    all_chunks = []
    for v in videos:
        if chunking == "fixed":
            ch = chunk_fixed(v, target_words=target_words)
        else:
            ch = chunk_by_slide(v, min_words=min_words, max_words=max_words)
        ch, dropped = dedupe_chunks(ch, dedupe_threshold)
        if verbose:
            print(f"{v['video_id']:30s} {len(v['segments']):5d} segments -> "
                  f"{len(ch):4d} chunks" + (f"  ({dropped} near-duplicates dropped)" if dropped else ""))
        all_chunks.extend(ch)
    return all_chunks


def run(data=config.DATA_DIR, chunking="slide", embed_key="en", out=None,
        target_words=130, min_words=60, embedder=None, verbose=True):
    """Build one index from every processed lecture. Returns the index dir."""
    outdir = Path(out) if out else config.index_dir(chunking, embed_key)
    videos = load_videos(Path(data))
    all_chunks = make_chunks(videos, chunking, target_words, min_words,
                             config.CHUNK_MAX_WORDS, config.DEDUP_THRESHOLD, verbose)
    if verbose and all_chunks:
        lengths = [c["end"] - c["start"] for c in all_chunks]
        print(f"\ntotal chunks   : {len(all_chunks)}")
        print(f"avg chunk span : {sum(lengths) / len(lengths):.0f}s")
        print(f"longest chunk  : {fmt(max(lengths))}")
    if embedder is None and embed_key == "hash":
        embedder = HashEmbedder()
    build_index(all_chunks, outdir, embed_key=embed_key, embedder=embedder)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--chunking", choices=["fixed", "slide"], default="fixed")
    ap.add_argument("--target-words", type=int, default=config.CHUNK_TARGET_WORDS,
                    help="fixed mode only. try 80 and 200 too, and report the difference")
    ap.add_argument("--min-words", type=int, default=config.CHUNK_MIN_WORDS,
                    help="slide mode only. merge consecutive slides until a chunk "
                         "has at least this many words")
    ap.add_argument("--embed", choices=list(EMBED_MODELS), default=config.EMBED_KEY,
                    help="'en' English only, 'multi' cross-lingual, 'hash' offline "
                         "lexical hashing for tests only")
    ap.add_argument("--out", default=None, help="defaults to index_<chunking>/")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        outdir = run(args.data, args.chunking, args.embed, args.out,
                     args.target_words, args.min_words)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(str(e))

    print(f"\nwrote {outdir}/")
    print(f"\nnext:\n  python3 stage4_ask.py --index {outdir}")


if __name__ == "__main__":
    main()
