#!/usr/bin/env python3
"""
Draft an evaluation question set from YOUR lecture, so you review questions
instead of writing 40 of them from scratch.

  factual   one lecture segment -> one question it answers.
            Gold span = that segment's start/end.
  multihop  two segments at least two segments apart, chosen AT RANDOM ->
            a question that needs both. Gold spans = both segments.
            The pairs are deliberately NOT chosen with LEAP-RAG's own concept
            links, which would bias the test in LEAP's favour.
  absent    questions on the same subject that this lecture does not cover
            (gold = none). These test honest refusal.

Every question carries "_review": "check". This is an LLM-DRAFTED SILVER
STANDARD: before reporting results, read each question, fix or delete bad
ones, and watch the gold timestamps for a sample. Say in your report that
questions were LLM-drafted and human-verified (and how many you changed).

Known bias: a question written from a segment tends to reuse its words, which
helps keyword (BM25) retrieval. The prompts ask for the student's own words;
paraphrase further by hand where a question copies the lecture.

    python3 make_questions.py --index index_slide --lecture os_lec01 --out questions.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import config
import llm

QG_SYSTEM = ("You write evaluation questions for a lecture question-answering system. "
             "Follow the requested JSON format exactly.")

FACTUAL_PROMPT = """Lecture excerpt ({span}):
{text}

Write ONE question a student revising for an exam could ask that THIS excerpt
answers. Use the student's own words - do not copy distinctive phrases from the
excerpt. Then give a short reference answer using only the excerpt.
If the excerpt has nothing worth asking about (greetings, filler), use null.

Reply with ONLY JSON: {{"question": "..." or null, "answer": "..."}}"""

MULTIHOP_PROMPT = """Two excerpts from the same lecture:

[A] ({span_a}): {text_a}

[B] ({span_b}): {text_b}

Write ONE question whose full answer needs information from BOTH excerpts
(for example: how two ideas relate, or a concept plus its example). Use the
student's own words. If the two excerpts cannot sensibly be combined, use null.

Reply with ONLY JSON: {{"question": "..." or null, "answer": "..."}}"""

ABSENT_PROMPT = """These are the opening lines of each part of a lecture:
{outline}

Write {n} questions a student might ask about the SAME SUBJECT that this
lecture clearly does NOT cover (topics it never mentions). Keep them realistic.

Reply with ONLY JSON: {{"questions": ["...", "..."]}}"""


def _json(raw):
    s = (raw or "").strip().strip("`")
    if s.startswith("json"):
        s = s[4:]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise


def _span(c):
    return f"{llm.fmt(c['start'])} - {llm.fmt(c['end'])}"


def draft_questions(retr, video_id, n_factual=20, n_multihop=8, n_absent=8,
                    backend=None, model=None, seed=13, llm_fn=None, verbose=True):
    """Returns a list of question dicts in stage9_evaluate.py format."""
    ask = llm_fn or (lambda user: llm.complete(QG_SYSTEM, user,
                                               backend=backend or config.LLM_BACKEND,
                                               model=model, max_tokens=500))
    chunks = sorted((c for c in retr.chunks if c["video_id"] == video_id), key=lambda c: c["start"])
    if not chunks:
        raise ValueError(f"no chunks for lecture '{video_id}'. Available: {retr.video_ids}")
    usable = [c for c in chunks if len(c["text"].split()) >= 40] or chunks
    rng = random.Random(seed)
    out, errors = [], 0

    def call(prompt):
        nonlocal errors
        try:
            return _json(ask(prompt))
        except Exception as e:
            errors += 1
            if verbose:
                print(f"  skipped one ({type(e).__name__}: {str(e)[:80]})")
            return None

    # ---- factual: segments spread evenly over the lecture
    n = min(n_factual, len(usable))
    spread = sorted({round(i * (len(usable) - 1) / max(1, n - 1)) for i in range(n)})
    for c in (usable[i] for i in spread):
        if verbose:
            print(f"  factual   {_span(c)}")
        d = call(FACTUAL_PROMPT.format(span=_span(c), text=c["text"][:2500]))
        if d and d.get("question"):
            out.append({"type": "factual", "question": d["question"].strip(),
                        "video_id": video_id, "gold_start": c["start"], "gold_end": c["end"],
                        "reference_answer": (d.get("answer") or "").strip(),
                        "_source": f"llm-draft from {c['chunk_id']}", "_review": "check"})

    # ---- multihop: random pairs at least two segments apart (independent of LEAP's heuristics)
    pairs, tries = [], 0
    while len(pairs) < n_multihop and tries < 200 and len(usable) >= 3:
        tries += 1
        a, b = sorted(rng.sample(range(len(usable)), 2))
        if b - a >= 2 and (a, b) not in pairs:
            pairs.append((a, b))
    for a, b in pairs:
        ca, cb = usable[a], usable[b]
        if verbose:
            print(f"  multihop  {_span(ca)} + {_span(cb)}")
        d = call(MULTIHOP_PROMPT.format(span_a=_span(ca), text_a=ca["text"][:1500],
                                        span_b=_span(cb), text_b=cb["text"][:1500]))
        if d and d.get("question"):
            out.append({"type": "multihop", "question": d["question"].strip(), "video_id": video_id,
                        "gold_spans": [[ca["start"], ca["end"]], [cb["start"], cb["end"]]],
                        "reference_answer": (d.get("answer") or "").strip(),
                        "_source": f"llm-draft from {ca['chunk_id']} + {cb['chunk_id']}",
                        "_review": "check"})

    # ---- absent
    if n_absent:
        outline = "\n".join(f"- {_span(c)}: {' '.join(c['text'].split()[:25])}" for c in chunks)
        if verbose:
            print(f"  absent    x{n_absent}")
        d = call(ABSENT_PROMPT.format(outline=outline[:6000], n=n_absent))
        for q in (d or {}).get("questions", [])[:n_absent]:
            if isinstance(q, str) and q.strip():
                out.append({"type": "absent", "question": q.strip(), "video_id": video_id,
                            "gold_start": None, "gold_end": None, "reference_answer": "",
                            "_source": "llm-draft (absent)",
                            "_review": "check that the lecture really does NOT cover this"})

    for i, q in enumerate(out, 1):
        q["id"] = f"q{i:03d}"
    if verbose:
        counts = {t: sum(q["type"] == t for q in out) for t in ("factual", "multihop", "absent")}
        print(f"drafted {len(out)} questions {counts}" + (f", {errors} model replies skipped" if errors else ""))
    return out


def write_questions(questions, path, index_name=""):
    payload = {
        "_readme": [
            "LLM-DRAFTED questions - REVIEW BEFORE REPORTING RESULTS.",
            "For each question: is it clear? Does the gold time range really answer it?",
            "Fix or delete bad ones; paraphrase questions that copy the lecture's words.",
            "For 'absent' questions, check the lecture really does not cover the topic.",
            "When done, you may delete the _review fields. Report how many you changed.",
        ],
        "index": index_name, "questions": questions,
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--lecture", default=None, help="lecture id (default: every lecture)")
    ap.add_argument("--out", default="questions.json")
    ap.add_argument("--factual", type=int, default=20)
    ap.add_argument("--multihop", type=int, default=8)
    ap.add_argument("--absent", type=int, default=8)
    ap.add_argument("--backend", default=config.LLM_BACKEND)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    from retrieval import Retriever
    try:
        retr = Retriever(args.index, verbose=False)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(str(e))
    lectures = [args.lecture] if args.lecture else retr.video_ids
    qs = []
    for lec in lectures:
        print(f"lecture {lec}")
        share = max(1, len(lectures))
        qs += draft_questions(retr, lec, args.factual // share or 1, args.multihop // share,
                              args.absent // share, args.backend, args.model)
    for i, q in enumerate(qs, 1):
        q["id"] = f"q{i:03d}"
    write_questions(qs, args.out, args.index)
    print(f"wrote {args.out} - now REVIEW it (see _readme inside)")


if __name__ == "__main__":
    main()
