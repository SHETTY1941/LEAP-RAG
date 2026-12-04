#!/usr/bin/env python3
"""
Stage 11 - generate revision notes for a lecture, every point timestamped

The output is a study sheet where each bullet links back to the exact moment
it was taught. A student revising at 2am can read the summary, hit a point
they do not follow, and jump straight to the professor explaining it.

Why this is not just "summarise the transcript":

  1. A 30-minute lecture is too long to hand an LLM in one go and get
     anything but mush. We summarise section by section (the "map" step),
     then synthesise an overview from those summaries (the "reduce" step).

  2. Every point must carry a timestamp, or the notes are just another
     summary. So the model is asked to cite which excerpt each point came
     from, and we convert those references into real times and links.
     A point that cites nothing gets dropped.

  3. Notes can be produced in any supported language, so a student can
     revise in Telugu from an English lecture.

Usage:
  python3 stage11_notes.py --index index_slide --video os_lec01
  python3 stage11_notes.py --index index_slide --video os_lec01 --language Telugu
  python3 stage11_notes.py --index index_slide --all
"""

import argparse
import json
import re
import sys
from pathlib import Path

import llm
from retrieval import Retriever

SECTION_CHUNKS = 4        # chunks per section. Bigger = fewer API calls but
                          # blurrier notes. 4 keeps each section one topic.


def strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    return re.sub(r"\s*```$", "", s).strip()


# Notes use their own plain instructions (llm.complete), NOT the
# question-answering rules of llm.answer, which force an Answer/Explanation
# format and allow refusals - both break the JSON this module asks for.
NOTES_SYSTEM = ("You write accurate revision notes from lecture transcripts. Use only "
                "the text you are given and follow the requested output format exactly.")


def parse_json(raw: str):
    """JSON from a model reply, tolerating code fences or text around the object."""
    s = strip_fences(raw or "")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise


def link_for(chunk):
    if chunk.get("url"):
        sep = "&" if "?" in chunk["url"] else "?"
        return f"{chunk['url']}{sep}t={int(chunk['start'])}s"
    return None


def stamp(chunk):
    """A markdown timestamp (or 'p. 3' for a PDF), hyperlinked when we know the source URL."""
    import pipeline
    t = pipeline.point_label(chunk["video_id"], chunk["start"])
    url = link_for(chunk)
    return f"[`{t}`]({url})" if url else f"`{t}`"


# ---------------------------------------------------------------- map step

MAP_PROMPT = """Below are numbered excerpts from one section of a lecture.

Write revision notes for this section. Reply with ONLY a JSON object, no
markdown fences, no commentary:

{{
  "heading": "short section title",
  "points": [
    {{"text": "one revision point, a full sentence", "from": 1}}
  ],
  "terms": [
    {{"term": "technical term", "definition": "one line definition"}}
  ]
}}

Rules:
- "from" must be the excerpt number the point came from. Never invent it.
- 2 to 5 points. Only what is actually in the excerpts.
- "terms" only for genuine technical vocabulary. Empty list is fine.
- The excerpts come from speech recognition and may contain errors. Correct
  obvious ones: "Java C" means javac, "print ln" means println, "dot java"
  means .java.

Excerpts:
{excerpts}"""


def summarise_section(chunks, backend, model, language):
    excerpts = "\n\n".join(
        f"[{i}] {c['text']}" + (f"\n(slide text: {c['ocr_text']})"
                                if c.get("ocr_text") else "")
        for i, c in enumerate(chunks, 1))

    raw = llm.complete(NOTES_SYSTEM, MAP_PROMPT.format(excerpts=excerpts),
                       backend=backend, model=model, max_tokens=900)
    try:
        data = parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        # model ignored the format. Salvage rather than crash - one bad
        # section should not lose the whole lecture.
        return {"heading": f"{llm.fmt(chunks[0]['start'])} onwards",
                "points": [{"text": line.lstrip("-* ").strip(), "chunk": chunks[0]}
                           for line in raw.splitlines()
                           if line.strip().startswith(("-", "*"))][:5],
                "terms": []}

    # drop any point citing an excerpt that does not exist
    clean = []
    for p in data.get("points", []):
        try:
            idx = int(p.get("from", 0))
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= len(chunks) and p.get("text"):
            clean.append({"text": p["text"], "chunk": chunks[idx - 1]})
    data["points"] = clean
    return data


# ------------------------------------------------------------- reduce step

REDUCE_PROMPT = """These are section summaries of one lecture, in order:

{sections}

Write, as a JSON object only:

{{
  "overview": "one paragraph on what this lecture covers overall",
  "questions": ["exam-style question a student should be able to answer", ...]
}}

Give 5 questions, ordered easy to hard. Base everything only on the sections
above."""


def build_overview(sections, backend, model):
    text = "\n\n".join(
        f"## {s['heading']}\n" + "\n".join(f"- {p['text']}" for p in s["points"])
        for s in sections)
    raw = llm.complete(NOTES_SYSTEM, REDUCE_PROMPT.format(sections=text[:9000]),
                       backend=backend, model=model, max_tokens=900)
    try:
        return parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        return {"overview": raw.strip(), "questions": []}


def translate(md, language, backend, model):
    if language == "English":
        return md
    return llm.complete(
        NOTES_SYSTEM,
        f"Translate these lecture revision notes into {language}. Keep ALL markdown "
        "formatting, all timestamps, and all links exactly as they are. Keep technical "
        "terms in English with the translation in brackets the first time.\n\n" + md,
        backend=backend, model=model, max_tokens=4000)


# ---------------------------------------------------------------- assemble

def make_notes(retr, video_id, backend, model, language, verbose=True):
    chunks = sorted((c for c in retr.chunks if c["video_id"] == video_id),
                    key=lambda c: c["start"])
    if not chunks:
        sys.exit(f"no chunks for '{video_id}'. available: "
                 f"{sorted({c['video_id'] for c in retr.chunks})}")

    groups = [chunks[i:i + SECTION_CHUNKS]
              for i in range(0, len(chunks), SECTION_CHUNKS)]
    if verbose:
        print(f"{len(chunks)} chunks -> {len(groups)} sections")

    sections = []
    for i, g in enumerate(groups, 1):
        if verbose:
            print(f"  section {i}/{len(groups)}  {llm.fmt(g[0]['start'])}", flush=True)
        sections.append(summarise_section(g, backend, model, language))

    if verbose:
        print("  building overview")
    summary = build_overview(sections, backend, model)

    # ---- markdown
    out = [f"# Revision notes — {video_id}", ""]
    if summary.get("overview"):
        out += [summary["overview"], ""]

    total = max(c["end"] for c in chunks)
    out += [f"*Lecture length {llm.fmt(total)} · {len(chunks)} indexed "
            f"segments · every point below links to the moment it was taught*",
            "", "---", ""]

    all_terms = {}
    for s in sections:
        if not s["points"]:
            continue
        first = s["points"][0]["chunk"]
        out.append(f"## {s.get('heading', 'Section')} {stamp(first)}")
        out.append("")
        for p in s["points"]:
            out.append(f"- {p['text']} {stamp(p['chunk'])}")
        out.append("")
        for t in s.get("terms", []):
            if t.get("term"):
                all_terms.setdefault(t["term"], t.get("definition", ""))

    if all_terms:
        out += ["---", "", "## Key terms", ""]
        for term, definition in all_terms.items():
            out.append(f"**{term}** — {definition}")
            out.append("")

    if summary.get("questions"):
        out += ["---", "", "## Test yourself", ""]
        for i, q in enumerate(summary["questions"], 1):
            out.append(f"{i}. {q}")
        out.append("")

    out += ["---", "",
            "*Generated from the lecture recording. Every claim traces to a "
            "timestamp — if something looks wrong, click through and check "
            "what was actually said.*"]

    md = "\n".join(out)
    if language != "English":
        if verbose:
            print(f"  translating to {language}")
        md = translate(md, language, backend, model)
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--video", default=None)
    ap.add_argument("--all", action="store_true", help="every lecture in the index")
    ap.add_argument("--backend", choices=["groq", "ollama", "auto"], default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--language", default="English", choices=list(llm.LANGUAGES))
    ap.add_argument("--out", default="notes")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    retr = Retriever(args.index)
    videos = (sorted({c["video_id"] for c in retr.chunks}) if args.all
              else [args.video])
    if not videos or videos == [None]:
        sys.exit("give --video <id> or --all")

    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True)

    for v in videos:
        print(f"\n=== {v} ===")
        md = make_notes(retr, v, args.backend, args.model, args.language)
        suffix = "" if args.language == "English" else f"_{args.language.lower()}"
        path = outdir / f"{v}{suffix}.md"
        path.write_text(md, encoding="utf-8")
        print(f"wrote {path}  ({len(md.split())} words)")


if __name__ == "__main__":
    main()
