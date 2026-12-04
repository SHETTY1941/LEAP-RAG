#!/usr/bin/env python3
"""
The query pipeline, end to end, in one place:

  question
    -> candidate retrieval   (retrieval.Retriever.retrieve: dense / BM25 / RRF / rerank)
    -> evidence selection    (top-k baseline, OR leap_path.build_evidence_path)
    -> sufficiency check     (refuse before calling the LLM if nothing relevant)
    -> context assembly      (ordered, budgeted, traceable numbered excerpts)
    -> grounded generation   (llm.answer)
    -> structured response   (answer, explanation, evidence, timestamps, slides, links)

The CLI (stage4_ask.py), the web app (app.py) and the evaluator
(stage9_evaluate.py) all call answer_question(), so the three systems being
compared differ ONLY in the method switch:

  dense   conventional RAG: dense top-k, ranked order
  hybrid  hybrid RAG: dense+BM25 -> RRF -> cross-encoder, top-k, ranked order
  leap    LEAP-RAG: the same hybrid candidates -> evidence path, taught order

All three share the corpus, the embedding model, the LLM and the context
word budget.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import config
import llm
from leap_path import build_evidence_path

log = logging.getLogger(__name__)

METHODS = {
    "dense": {"mode": "dense", "rerank": False, "path": False,
              "label": "Conventional RAG (dense top-k)"},
    "hybrid": {"mode": "hybrid", "rerank": True, "path": False,
               "label": "Hybrid RAG (FAISS+BM25, RRF, rerank, top-k)"},
    "leap": {"mode": "hybrid", "rerank": True, "path": True,
             "label": "LEAP-RAG (hybrid + evidence path)"},
}


# ---------------------------------------------------------------- links

def fmt_time(seconds: float) -> str:
    return llm.fmt(seconds)


def youtube_id(url):
    if not url:
        return None
    m = re.search(r"(?:v=|youtu\.be/|embed/|shorts/|live/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def timestamp_url(url, seconds):
    """
    A link that opens the source at `seconds`. YouTube links are normalised to
    watch?v=ID&t=Ns. Other http(s) URLs get a t= query parameter, which some
    players honour (NPTEL pages may ignore it). Local files return None - the
    app plays those directly.
    """
    if not url or seconds is None:
        return None
    t = max(0, int(seconds))
    vid = youtube_id(url)
    if vid:
        return f"https://www.youtube.com/watch?v={vid}&t={t}s"
    parts = urlparse(url)
    if parts.scheme not in ("http", "https"):
        return None
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "t"] + [("t", f"{t}s")]
    return urlunparse(parts._replace(query=urlencode(query)))


def slide_image(video_id, slide_id, data_dir=None):
    if slide_id is None:
        return None
    p = Path(data_dir or config.DATA_DIR) / video_id / "slides" / f"slide_{int(slide_id):03d}.jpg"
    return str(p) if p.exists() else None


# ---------------------------------------------------------------- selection

def _within_budget(evidence, word_budget):
    """Keep items in order until the word budget is used. The first item is always kept."""
    out, used = [], 0
    for e in evidence:
        w = len(e["text"].split())
        if out and used + w > word_budget:
            break
        out.append(e)
        used += w
    return out


def insufficient_reason(info, min_rerank_logit=None):
    """
    Why we should refuse without calling the LLM, or None. Uses the best
    cross-encoder score over ALL candidates (recorded by select_evidence).
    """
    if not info.get("candidates_returned"):
        return "no lecture segment matched the question"
    floor = config.MIN_RERANK_LOGIT if min_rerank_logit is None else min_rerank_logit
    best = info.get("best_rerank_score")
    if info.get("rerank_applied") and floor is not None and best is not None:
        if best < floor:
            return (f"the best-matching segment scored {best:.2f} with the "
                    f"cross-encoder, below the evidence threshold {floor:.2f}")
    return None


def select_evidence(retr, question, method="leap", k=None, candidates=None,
                    video_ids=None, word_budget=None, leap_cfg=None,
                    reranker_model=None, rerank=None, mode=None):
    """
    Returns (evidence, info, path). `evidence` is a list of chunk dicts in the
    order they will be shown to the LLM, each with 'role' and 'reasons'.
    `rerank` / `mode` override the method's defaults (ablations, or running
    LEAP without a cross-encoder when the model is unavailable).
    """
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}', use one of {list(METHODS)}")
    m = METHODS[method]
    k = k or config.TOP_K
    candidates = max(candidates or config.CANDIDATES, k)
    word_budget = word_budget or config.CONTEXT_WORD_BUDGET
    reranker_model = reranker_model or config.RERANKER_MODEL
    do_rerank = m["rerank"] if rerank is None else rerank

    t0 = time.perf_counter()
    hits, info = retr.retrieve(question, mode=mode or m["mode"], candidates=candidates,
                               rerank=do_rerank, reranker_model=reranker_model,
                               video_ids=video_ids)
    info["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    info["candidates_returned"] = len(hits)
    if info.get("rerank_applied") and hits:
        info["best_rerank_score"] = max(h["rerank_score"] for h in hits)

    path = None
    if not hits:
        return [], info, None
    if m["path"]:
        t1 = time.perf_counter()
        cfg = leap_cfg or config.LeapConfig()
        cfg.max_segments = k
        rerank_fn = ((lambda q, chunks: retr.rerank_scores(q, chunks, reranker_model))
                     if info.get("rerank_applied") else None)
        path = build_evidence_path(question, hits, retr, cfg, word_budget=word_budget,
                                   rerank_fn=rerank_fn)
        info["path_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        evidence = []
        for s in path.steps:
            e = dict(s.chunk)
            e.update(role=s.role, reasons=s.reasons, relevance=s.relevance,
                     origin=s.origin, pick_order=s.pick_order)
            evidence.append(e)
    else:
        evidence = []
        for rank, h in enumerate(hits[:k], 1):
            e = dict(h)
            e.update(role="retrieved", reasons=[f"rank {rank} by "
                     + ("cross-encoder" if "rerank_score" in h else info["mode"])],
                     origin="retrieved", pick_order=rank)
            evidence.append(e)
        evidence = _within_budget(evidence, word_budget)
    return evidence, info, path


# ---------------------------------------------------------------- context

def assemble_context(question, evidence, word_budget=None, show_roles=False):
    """
    Numbered excerpts in evidence order, each traceable to lecture, time range
    and slide. Stops at the word budget (the last excerpt is truncated rather
    than dropped when that keeps it meaningful).
    """
    word_budget = word_budget or config.CONTEXT_WORD_BUDGET
    blocks, used = [], 0
    for n, e in enumerate(evidence, 1):
        head = f"[{n}] {e['video_id']} ({fmt_time(e['start'])} - {fmt_time(e['end'])})"
        if e.get("slide_id") is not None:
            head += f" | slide {e['slide_id']}"
        if show_roles and e.get("role"):
            head += f" | role: {e['role']}"
        body = e["text"]
        if e.get("ocr_text"):
            body += f"\n(text visible on the slide: {e['ocr_text']})"
        words = body.split()
        remaining = word_budget - used
        if remaining <= 0:
            break
        if len(words) > remaining:
            if remaining < 25 and blocks:
                break
            body = " ".join(words[:remaining]) + " ..."
            words = words[:remaining]
        used += len(words)
        blocks.append(f"{head}\n{body}")
    prompt = ("Lecture excerpts:\n\n" + "\n\n".join(blocks)
              + f"\n\n---\n\nStudent's question: {question}")
    return prompt, len(blocks), used


# ---------------------------------------------------------------- answer

# ---------------------------------------------------------------- pages (PDF sources)
#
# A PDF is stored like a lecture whose "slides" are its pages: page n occupies
# [(n-1)*PAGE_SECONDS, n*PAGE_SECONDS). Reading order then plays the role of teaching
# order in the evidence path, and every label below shows pages instead of times.

PAGE_SECONDS = 60.0
_KIND = {}


def doc_kind(video_id, data_dir=None):
    """'pdf' for a PDF document, else 'video'."""
    import json as _json
    path = Path(data_dir or config.DATA_DIR) / str(video_id) / "source.json"
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return "video"
    if key not in _KIND:
        try:
            meta = _json.loads(path.read_text(encoding="utf-8"))
            _KIND[key] = "pdf" if meta.get("source_type") == "pdf" else "video"
        except (OSError, ValueError):
            _KIND[key] = "video"
    return _KIND[key]


def page_of(t):
    return int(max(0.0, t) // PAGE_SECONDS) + 1


def span_label(video_id, start, end, data_dir=None):
    """'p. 3' / 'pp. 3-4' for PDF pages, '01:10 - 01:39' for video time."""
    if doc_kind(video_id, data_dir) == "pdf":
        a, b = page_of(start), page_of(max(start, end - 0.01))
        return f"p. {a}" if a == b else f"pp. {a}–{b}"
    return f"{fmt_time(start)} - {fmt_time(end)}"


def point_label(video_id, t, data_dir=None):
    return f"p. {page_of(t)}" if doc_kind(video_id, data_dir) == "pdf" else fmt_time(t)


def length_label(video_id, end, data_dir=None):
    if doc_kind(video_id, data_dir) == "pdf":
        n = page_of(max(0.0, end - 0.01))
        return f"{n} page" + ("" if n == 1 else "s")
    return fmt_time(end)


def _evidence_view(n, e, cited, data_dir=None):
    scores = {k: round(float(e[k]), 4) for k in
              ("dense_score", "bm25_score", "rrf_score", "rerank_score", "relevance")
              if e.get(k) is not None}
    return {
        "n": n, "chunk_id": e["chunk_id"], "video_id": e["video_id"],
        "text": e["text"], "start": e["start"], "end": e["end"],
        "time_label": span_label(e["video_id"], e["start"], e["end"], data_dir),
        "slide_id": e.get("slide_id"), "slide_key": e.get("slide_key"),
        "slide_ids": e.get("slide_ids"),
        "slide_image": slide_image(e["video_id"], e.get("slide_id"), data_dir),
        "slide_text": e.get("ocr_text"),
        "video_url": timestamp_url(e.get("url"), e["start"]),
        "role": e.get("role"), "reasons": e.get("reasons", []),
        "origin": e.get("origin"), "cited": n in cited, "scores": scores,
    }


def answer_question(retr, question, method="leap", k=None, candidates=None,
                    video_ids=None, backend=None, model=None, detail="normal",
                    language="English", word_budget=None, generate=True,
                    llm_fn=None, leap_cfg=None, reranker_model=None,
                    min_rerank_logit=None, rerank=None, data_dir=None, mode=None,
                    stream=False):
    """
    Run the full pipeline and return a JSON-serialisable response:

    {
      "question", "status": answered | insufficient_evidence | error | retrieval_only,
      "answer", "explanation", "raw_answer",
      "evidence": [ {n, chunk_id, video_id, text, start, end, time_label,
                     slide_id, slide_image, video_url, role, reasons, cited, scores} ],
      "evidence_path": {...} (leap only) | None,
      "context": the exact prompt sent to the LLM,
      "metadata": {method, retrieval_mode, rerank_applied, timings, ...}
    }

    llm_fn(prompt, evidence_path: bool) -> str lets tests inject a fake LLM.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question is empty")
    backend = backend or config.LLM_BACKEND
    word_budget = word_budget or config.CONTEXT_WORD_BUDGET

    evidence, info, path = select_evidence(
        retr, question, method, k, candidates, video_ids, word_budget,
        leap_cfg, reranker_model, rerank, mode)
    is_path = METHODS[method]["path"]
    prompt, n_blocks, ctx_words = assemble_context(question, evidence, word_budget,
                                                   show_roles=is_path)
    evidence = evidence[:n_blocks]

    meta = {
        "method": method, "method_label": METHODS[method]["label"],
        "retrieval_mode": info["mode"], "rerank_requested": info["rerank_requested"],
        "rerank_applied": info["rerank_applied"], "rerank_error": info["rerank_error"],
        "candidates_returned": info.get("candidates_returned", 0),
        "evidence_count": len(evidence), "context_words": ctx_words,
        "word_budget": word_budget, "video_filter": info.get("video_filter"),
        "embed_model": retr.meta.get("embed_model"),
        "retrieval_ms": info.get("retrieval_ms"), "path_ms": info.get("path_ms"),
        "llm_backend": backend, "llm_model": model or llm.DEFAULT_MODELS.get(backend),
    }
    if path is not None:
        meta["evidence_path_length"] = len(path.steps)
        meta["relevance_source"] = path.relevance_source
        meta["path_stats"] = path.stats

    resp = {"question": question, "status": None, "answer": "", "explanation": "",
            "raw_answer": "", "evidence": [], "context": prompt,
            "evidence_path": path.as_dict() if path is not None else None,
            "metadata": meta}

    reason = insufficient_reason(info, min_rerank_logit)
    if reason is None and not evidence:
        reason = "no candidate passed evidence selection"
    if reason:
        resp.update(status="insufficient_evidence",
                    answer=llm.REFUSAL,
                    explanation=f"No answer was generated because {reason}.")
        resp["evidence"] = [_evidence_view(n, e, set(), data_dir)
                            for n, e in enumerate(evidence, 1)]
        meta["insufficient_reason"] = reason
        return resp

    if not generate:
        resp["status"] = "retrieval_only"
        resp["evidence"] = [_evidence_view(n, e, set(), data_dir)
                            for n, e in enumerate(evidence, 1)]
        return resp

    if stream:                       # the caller streams the LLM and calls finalize_answer()
        resp["status"] = "pending"
        resp["_evidence_raw"] = evidence
        return resp

    t0 = time.perf_counter()
    try:
        if llm_fn is not None:
            raw = llm_fn(prompt, is_path)
        else:
            raw = llm.answer(prompt, backend=backend, model=model, detail=detail,
                             language=language, evidence_path=is_path)
    except Exception as e:
        meta["generation_s"] = round(time.perf_counter() - t0, 3)
        resp.update(status="error", answer="",
                    explanation=f"Answer generation failed: {e}")
        resp["evidence"] = [_evidence_view(n, e, set(), data_dir)
                            for n, e in enumerate(evidence, 1)]
        meta["error"] = str(e)
        return resp
    meta["generation_s"] = round(time.perf_counter() - t0, 3)
    return finalize_answer(resp, raw, evidence, data_dir)


def finalize_answer(resp, raw, evidence=None, data_dir=None):
    """Turn the LLM's raw reply into the final response (citations, answer/explanation, status)."""
    evidence = evidence if evidence is not None else resp.pop("_evidence_raw", [])
    resp.pop("_evidence_raw", None)
    meta = resp["metadata"]
    raw = llm.normalize_citations(raw)           # 【1】 -> [1], so citations are checked and shown alike
    cited = llm.cited_numbers(raw)
    valid = {n for n in cited if 1 <= n <= len(evidence)}
    meta["cited"] = sorted(valid)
    meta["invalid_citations"] = [n for n in cited if n not in valid]
    if meta["invalid_citations"]:
        log.warning("LLM cited non-existent excerpts %s", meta["invalid_citations"])

    ans, expl = llm.split_answer(raw)
    if llm.is_refusal(raw):
        ans, expl = llm.REFUSAL, ("The model found nothing about this in the lecture. "
                                  "The closest parts of the lecture are shown below.")
    resp.update(raw_answer=raw, answer=ans, explanation=expl,
                status="insufficient_evidence" if llm.is_refusal(raw) else "answered")
    resp["evidence"] = [_evidence_view(n, e, valid, data_dir)
                        for n, e in enumerate(evidence, 1)]
    return resp
