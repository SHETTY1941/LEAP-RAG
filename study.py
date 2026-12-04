#!/usr/bin/env python3
"""
Study mode - "I have an exam tomorrow and need to learn 2NF from this lecture".

For one question it returns three things, all with timestamps:

  1. THE LECTURER'S EXPLANATION   the complete stretch of lecture where the
                                   concept is taught, in the lecturer's own words:
                                   the best-matching segment, extended forwards and
                                   backwards while the lecture stays on the topic.
  2. LEARN FIRST                   earlier parts of the lecture that introduce the
                                   ideas this explanation relies on
                                   (normalization -> 1NF before 2NF).
  3. COMES NEXT                    later parts that build on it (3NF).

Plus, optionally, a short AI summary of the explanation and short titles for
the learn-first / comes-next items. The structure itself does not depend on
the LLM: if the LLM is unavailable you still get all three parts.

How "learn first" is decided (same transparent rule as leap_path.py, following
the first-introduction ordering idea of Pan et al., ACL 2017): a salient term
used in the explanation whose FIRST occurrence in the lecture is earlier marks
that earlier segment as a prerequisite. Terms from the question, multi-word
terms and segments that read like definitions count more.

"Comes next": later segments that reuse the terms first introduced in the
explanation (or the question's own terms).

    python3 study.py --index index_slide --q "What is 2NF?"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import config
import llm
import pipeline
from leap_path import chunk_role, concept_terms, defined_terms, lecture_concepts

log = logging.getLogger(__name__)

STUDY_SYSTEM = ("You help a student revise from a lecture transcript. Use only the text "
                "you are given and follow the requested output format exactly.")

STUDY_PROMPT = """The student asked: {question}

THE LECTURER'S EXPLANATION ({span}):
{passage}

EARLIER PARTS THE STUDENT SHOULD LEARN FIRST:
{before}

LATER PARTS THAT BUILD ON IT:
{after}

Reply with ONLY a JSON object:
{{
  "summary": ["3 to 5 short revision points, only from the lecturer's explanation"],
  "learn_first": ["a 2-6 word title for each earlier part, same order"],
  "comes_next": ["a 2-6 word title for each later part, same order"]
}}"""


def _parse_json(raw):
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


def _item(chunk, terms=(), data_dir=None):
    return {"chunk_id": chunk["chunk_id"], "video_id": chunk["video_id"],
            "start": chunk["start"], "end": chunk["end"],
            "time_label": pipeline.span_label(chunk["video_id"], chunk["start"], chunk["end"], data_dir),
            "text": chunk["text"], "terms": list(terms), "title": None,
            "slide_id": chunk.get("slide_id"),
            "slide_image": pipeline.slide_image(chunk["video_id"], chunk.get("slide_id"), data_dir),
            "video_url": pipeline.timestamp_url(chunk.get("url"), chunk["start"])}


QUESTION_WORDS = set("""explain example examples define definition describe difference differences
compare comparison meaning mean means tell detail details give list discuss elaborate understand
concept concepts topic briefly short note notes""".split())


def _label(terms):
    """Up to 3 terms for a title, in the given priority order, skipping single
    words already inside a chosen pair."""
    picked = []
    for t in terms:
        if " " not in t and any(t in p.split() for p in picked):
            continue
        picked.append(t)
        if len(picked) == 3:
            break
    return picked


def _term_weight(t, query_terms):
    return 1.0 if t in query_terms else (0.5 if " " in t else 0.25)


def study(retr, question, video_ids=None, candidates=None, reranker_model=None,
          max_passage=None, max_before=3, max_after=2, generate=True,
          backend=None, model=None, llm_fn=None, data_dir=None, rerank=True, anchor_at=None):
    """
    Returns {"question", "status": found | not_covered, "passage", "learn_first",
             "comes_next", "summary", "metadata"}.
    llm_fn(system, user) -> str can replace the LLM (tests).
    anchor_at=(video_id, seconds) starts the explanation at a known moment - e.g. a
    topic from the lecture's own topic list - instead of the best search hit.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question is empty")
    candidates = candidates or config.CANDIDATES
    reranker_model = reranker_model or config.RERANKER_MODEL
    max_passage = max_passage or config.STUDY_MAX_PASSAGE_CHUNKS

    hits, info = retr.retrieve(question, mode="hybrid", candidates=candidates,
                               rerank=rerank, reranker_model=reranker_model,
                               video_ids=video_ids)
    info["candidates_returned"] = len(hits)
    if info.get("rerank_applied") and hits:
        info["best_rerank_score"] = max(h["rerank_score"] for h in hits)
    out = {"question": question, "status": None, "passage": None, "learn_first": [],
           "comes_next": [], "summary": [],
           "metadata": {"rerank_applied": info.get("rerank_applied"),
                        "rerank_error": info.get("rerank_error")}}
    forced = None
    if anchor_at:
        vid_at, t_at = anchor_at
        cands = [i for i in retr.video_order.get(vid_at, []) if retr.chunks[i]["start"] <= t_at + 1]
        forced = cands[-1] if cands else (retr.video_order.get(vid_at) or [None])[0]
    reason = None if forced is not None else pipeline.insufficient_reason(info)
    if reason:
        out.update(status="not_covered")
        out["metadata"]["reason"] = reason
        out["closest"] = [_item(h, data_dir=data_dir) for h in hits[:3]]
        return out

    # ---- 1. the lecturer's complete explanation
    by_idx = {h["_idx"]: h for h in hits}
    reranked = info.get("rerank_applied")
    best = hits[0] if hits else {"_idx": forced}
    # When several segments match about equally well (e.g. the original
    # explanation and a later recap), use the one where it was FIRST taught.
    margin = config.STUDY_ANCHOR_MARGIN_CE if reranked else config.STUDY_ANCHOR_MARGIN_COS
    key = "rerank_score" if reranked else "dense_score"
    if key in best:
        close = [h for h in hits[:5] if h["video_id"] == best["video_id"]
                 and key in h and h[key] >= best[key] - margin]
        best = min(close, key=lambda h: h["start"])
    anchor = forced if forced is not None else best["_idx"]
    vid, pos = retr.position[anchor]
    order = retr.video_order[vid]
    query_terms = {t for t in concept_terms(question)
                   if not set(t.split()) & QUESTION_WORDS}

    def score(i):
        """Relevance on the anchor's scale: cross-encoder if used, else dense cosine."""
        if reranked:
            if i in by_idx and "rerank_score" in by_idx[i]:
                return by_idx[i]["rerank_score"]
            try:
                return retr.rerank_scores(question, [retr.chunks[i]], reranker_model)[0]
            except Exception:
                return float("-inf")
        if retr.vectors is not None:
            return float(retr.vectors[i] @ retr.query_vector(question)[0])
        return float("-inf") if i not in by_idx else 0.0

    L = lecture_concepts(retr.chunks, order, config.LeapConfig().max_term_df)
    salient_query = {t for t in query_terms if any(t in ts for ts in L.terms.values())}
    anchor_score = score(anchor)
    drop = config.STUDY_CE_DROP if reranked else config.STUDY_COS_DROP
    floor = config.MIN_RERANK_LOGIT if reranked else float("-inf")

    def on_topic(i):
        s = score(i)
        if s < floor:
            return False
        if s >= anchor_score - drop:
            return True
        # still about the question's topic in so many words
        return bool(salient_query & L.terms.get(i, set())) and s >= anchor_score - 1.5 * drop

    lo = hi = pos
    while hi - lo + 1 < max_passage:
        grew = False
        if hi + 1 < len(order) and on_topic(order[hi + 1]):
            hi += 1
            grew = True
        if (forced is None and hi - lo + 1 < max_passage and lo - 1 >= 0
                and on_topic(order[lo - 1])):        # a named moment: start exactly there
            lo -= 1
            grew = True
        if not grew:
            break
    passage_idx = order[lo:hi + 1]
    pchunks = [retr.chunks[i] for i in passage_idx]
    first = pchunks[0]
    out["passage"] = {
        "start": first["start"], "end": pchunks[-1]["end"],
        "time_label": pipeline.span_label(vid, first["start"], pchunks[-1]["end"], data_dir),
        "text": " ".join(c["text"] for c in pchunks),
        "chunk_ids": [c["chunk_id"] for c in pchunks], "video_id": vid,
        "slide_ids": sorted({s for c in pchunks for s in (c.get("slide_ids") or
                                                          ([c["slide_id"]] if c.get("slide_id") is not None else []))}),
        "slide_image": pipeline.slide_image(vid, first.get("slide_id"), data_dir),
        "video_url": pipeline.timestamp_url(first.get("url"), first["start"]),
        "anchor_chunk_id": retr.chunks[anchor]["chunk_id"],
    }

    # ---- 2. learn first / 3. comes next  (lecture term statistics)
    in_passage = set(passage_idx)
    passage_terms = set().union(*(L.terms.get(i, set()) for i in passage_idx))

    # where each term is DEFINED ("A resource is anything...") - counts even for
    # frequent terms, which the distinctive-term filter above would drop
    def_chunk = {}
    for i in order:
        for t in defined_terms(retr.chunks[i]["text"]):
            def_chunk.setdefault(t, i)
    passage_all = set().union(*(concept_terms(retr.chunks[i]["text"]) for i in passage_idx))

    before = {}
    for t in passage_all:
        j = def_chunk.get(t)
        if j is not None and j not in in_passage and L.position[j] < lo:
            before.setdefault(j, []).append((1.0, t))     # the earlier segment DEFINES it
            continue
        if t not in passage_terms:
            continue
        j = L.first_seen.get(t)
        if j is None or j in in_passage or L.position[j] >= lo:
            continue
        w = _term_weight(t, query_terms) * (1.0 if chunk_role(retr.chunks[j]["text"]) == "definition" else 0.6)
        before.setdefault(j, []).append((w, t))
    ranked = sorted(((min(1.0, max(w for w, _ in v) + 0.1 * (len(v) - 1)), j, v)
                     for j, v in before.items()), key=lambda x: -x[0])
    chosen = sorted([(j, v) for s, j, v in ranked if s >= config.STUDY_MIN_LINK][:max_before],
                    key=lambda x: L.position[x[0]])
    out["learn_first"] = [_item(retr.chunks[j], _label([t for _, t in sorted(v, key=lambda x: (-x[0], " " not in x[1], x[1]))][:6]), data_dir)
                          for j, v in chosen]

    introduced = {t for t in passage_terms if L.first_seen.get(t) in in_passage}
    key_terms = introduced | (query_terms & passage_terms)
    after = []
    for p in range(hi + 1, len(order)):
        k = order[p]
        reused = key_terms & L.terms.get(k, set())
        if not reused:
            continue
        s = min(1.0, max(_term_weight(t, query_terms) for t in reused) + 0.1 * (len(reused) - 1))
        new_terms = sorted((t for t in L.terms.get(k, set()) if L.first_seen.get(t) == k),
                           key=lambda t: (" " not in t, t))
        after.append((s, k, _label(sorted(reused, key=lambda t: (" " not in t, t))),
                      _label(new_terms)[:2]))
    chosen = sorted([a for a in sorted(after, key=lambda a: -a[0]) if a[0] >= config.STUDY_MIN_LINK][:max_after],
                    key=lambda a: L.position[a[1]])
    out["comes_next"] = [dict(_item(retr.chunks[k], new or reused, data_dir), builds_on=reused)
                         for _, k, reused, new in chosen]
    out["status"] = "found"

    # ---- optional: summary + titles from the LLM (structure does not depend on it)
    if generate:
        prompt = STUDY_PROMPT.format(
            question=question, span=out["passage"]["time_label"],
            passage=out["passage"]["text"][:6000],
            before="\n".join(f"[{i}] ({x['time_label']}) {x['text'][:400]}"
                             for i, x in enumerate(out["learn_first"], 1)) or "(none)",
            after="\n".join(f"[{i}] ({x['time_label']}) {x['text'][:400]}"
                            for i, x in enumerate(out["comes_next"], 1)) or "(none)")
        try:
            raw = (llm_fn(STUDY_SYSTEM, prompt) if llm_fn else
                   llm.complete(STUDY_SYSTEM, prompt, backend=backend or config.LLM_BACKEND,
                                model=model, max_tokens=900))
            data = _parse_json(raw)
            out["summary"] = [str(p) for p in data.get("summary", [])][:6]
            for key in ("learn_first", "comes_next"):
                for item, title in zip(out[key], data.get(key, [])):
                    item["title"] = str(title)[:80]
        except Exception as e:
            out["metadata"]["llm_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            log.warning("study summary unavailable: %s", out["metadata"]["llm_error"])
    for key in ("learn_first", "comes_next"):
        for item in out[key]:
            item["title"] = item["title"] or ", ".join(item["terms"]) or "related part"
    return out


def print_study(r):
    if r["status"] == "not_covered":
        print("Not covered in the indexed lectures.", r["metadata"].get("reason", ""))
        for c in r.get("closest", []):
            print(f"  closest: {c['time_label']}  {c['text'][:90]}...")
        return
    p = r["passage"]
    print(f"\n📖 THE LECTURER'S EXPLANATION  ▶ {p['time_label']}"
          + (f"  {p['video_url']}" if p["video_url"] else ""))
    print(p["text"])
    if r["summary"]:
        print("\n✍️  SUMMARY")
        for s in r["summary"]:
            print(f"  - {s}")
    for key, label in (("learn_first", "🧱 LEARN FIRST"), ("comes_next", "➡️  COMES NEXT")):
        if r[key]:
            print(f"\n{label}")
            for x in r[key]:
                print(f"  ▶ {x['time_label']}  {x['title']}" + (f"  {x['video_url']}" if x["video_url"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--q", required=True)
    ap.add_argument("--lecture", action="append", default=None)
    ap.add_argument("--no-llm", action="store_true", help="structure only, no AI summary")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    from retrieval import Retriever
    try:
        retr = Retriever(args.index, verbose=False)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(str(e))
    r = study(retr, args.q, video_ids=args.lecture, generate=not args.no_llm)
    print(json.dumps(r, indent=2, ensure_ascii=False) if args.json else "", end="")
    if not args.json:
        print_study(r)


if __name__ == "__main__":
    main()
