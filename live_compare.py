#!/usr/bin/env python3
"""
Live comparison for ONE question: what evidence would Dense, BM25, Hybrid and LEAP-RAG each
give the language model, and how good is it?

The evaluation's accuracy scores (precision, recall) need a known gold answer location,
which only the prepared test questions have. For a question typed live these are measured
instead, the same way for every method:

  relevance          mean RELATIVE relevance of the passages: cross-encoder scores rescaled as
                     LEAP-RAG does (leap_path, ce_logit_span): 1 = the best passage any method
                     found for this question, 0 = 10 logits below it. On lecture transcripts the
                     cross-encoder's absolute scores are low even for the right passages, so an
                     absolute probability would show ~0 for everything.
  best_relevance     the most relevant passage (relative)
  relevant_passages  passages within 5 logits of the best (relative >= 0.5, LEAP's own bar)
  evidence_strength  absolute: the best passage's raw score against the evidence gate
  coverage           share of the question's key terms found in the evidence
  redundancy         repeated content between passages (lower is better; same function as
                     the evaluation, stage9_evaluate.redundancy)
  teaching_order     how far the evidence follows the lecture's order (stage9 function)
  connectivity       how far consecutive passages share concepts (stage9 function)
  learning_path      LEAP-RAG only: prerequisite / main / example steps

Caveat shown with the numbers: relevance is estimated by the same cross-encoder that
Hybrid and LEAP-RAG use for ranking, so it favours those two; it measures agreement with
that model, not ground truth. No language-model call is made here.
"""

from __future__ import annotations

import config
import pipeline
from leap_path import concept_terms

METHODS = ("dense", "bm25", "hybrid", "leap")


def _passage(c, name, prob, logits, cfg, comp):
    """One passage as shown: where it is, every raw score it has, and (LEAP) its four scores."""
    cid = c["chunk_id"]

    def r(x, n=3):
        return None if x is None else round(float(x), n)
    p = {"video_id": c["video_id"], "start": c["start"],
         "time_label": pipeline.span_label(c["video_id"], c["start"], c["end"]),
         "relevance": r(prob.get(cid)), "logit": r(logits.get(cid)),
         "cosine": r(c.get("dense_score")), "bm25": r(c.get("bm25_score")), "rrf": r(c.get("rrf_score"), 5),
         "role": c.get("role") if name == "leap" else None}
    if name == "leap" and comp:
        rel, con, tmp, red = (comp.get(x) or 0.0 for x in ("relevance", "concept", "temporal", "redundancy"))
        p["components"] = {"r": r(rel), "C": r(con), "T": r(tmp), "R": r(red),
                           "g": r(cfg.w_relevance * rel + cfg.w_concept * con + cfg.w_temporal * tmp
                                  - cfg.w_redundancy * red)}
    return p


def compare_methods(retr, question, leap_evidence, video_ids=None, k=None, leap_steps=None):
    """{"methods": {name: {"metrics": {...}, "passages": [...]}}, "scored_by", "k", "caveat"}."""
    import stage9_evaluate as ev
    k = k or config.TOP_K
    evidence = {
        "dense": retr.search(question, k=k, mode="dense", video_ids=video_ids),
        "bm25": retr.search(question, k=k, mode="bm25", video_ids=video_ids),
        "hybrid": retr.search(question, k=k, mode="hybrid", rerank=True, video_ids=video_ids),
        "leap": list(leap_evidence or []),
    }
    unique = {}
    for items in evidence.values():
        for c in items:
            unique.setdefault(c["chunk_id"], c)
    try:
        logits = dict(zip(unique, retr.rerank_scores(question, list(unique.values()))))
    except Exception:
        logits = {}
    cfg = config.LeapConfig()
    span = cfg.ce_logit_span
    top = max(logits.values()) if logits else None
    prob = {cid: min(1.0, max(0.0, (x - (top - span)) / span)) for cid, x in logits.items()}
    q_terms = {t for t in concept_terms(question) if " " not in t}

    out = {}
    for name in METHODS:
        items = evidence[name]
        rel = [prob[c["chunk_id"]] for c in items if c["chunk_id"] in prob]
        text = " ".join(c.get("text", "") for c in items).lower()
        found = {t for t in q_terms if t in text}
        roles = [c.get("role") for c in items] if name == "leap" else []
        metrics = {
            "relevance": round(sum(rel) / len(rel), 3) if rel else None,
            "best_relevance": round(max(rel), 3) if rel else None,
            "relevant_passages": sum(1 for r in rel if r >= 0.5) if rel else None,
            "passages": len(items),
            "coverage": round(len(found) / len(q_terms), 3) if q_terms else None,
            "redundancy": round(ev.redundancy(items), 3) if items else None,
            "teaching_order": (lambda v: None if v is None else round(v, 3))(ev.temporal_coherence(items)),
            "connectivity": (lambda v: None if v is None else round(v, 3))(ev.concept_connectivity(items)),
            "words": sum(len(c.get("text", "").split()) for c in items),
        }
        if name == "leap":
            metrics["learning_path"] = {
                "prerequisites": sum(1 for r in roles if r == "prerequisite"),
                "main": sum(1 for r in roles if r == "core"),
                "examples": sum(1 for r in roles if r == "example"),
                "background": sum(1 for r in roles if r in ("supporting", "continuation")),
            }
        out[name] = {
            "metrics": metrics,
            "passages": [_passage(c, name, prob, logits, cfg, (leap_steps or {}).get(c["chunk_id"]))
                         for c in items],
        }
    settings = {"k": k, "candidates": config.CANDIDATES, "rrf_k": config.RRF_K, "bm25_k1": 1.5,
                "bm25_b": 0.75, "embed_model": getattr(retr, "meta", {}).get("embed_model"),
                "reranker": config.RERANKER_MODEL, "ce_span": span, "gate": config.MIN_RERANK_LOGIT,
                "top_logit": round(top, 3) if top is not None else None,
                "leap": {"w_rel": cfg.w_relevance, "w_con": cfg.w_concept, "w_tmp": cfg.w_temporal,
                         "w_red": cfg.w_redundancy, "tau": cfg.temporal_tau, "min_gain": cfg.min_gain,
                         "min_relevance": cfg.min_relevance, "max_segments": cfg.max_segments}}
    strength = None
    if top is not None:
        gate = config.MIN_RERANK_LOGIT
        strength = {"best_logit": round(top, 2), "gate": gate,
                    "label": "strong" if top >= 2 else "moderate" if top >= -1 else "weak"}
    return {"methods": out, "k": k, "question_terms": sorted(q_terms),
            "scored_by": config.RERANKER_MODEL if prob else None, "evidence_strength": strength,
            "settings": settings,
            "caveat": ("Relevance is relative: 1 = the best passage any method found for this question "
                       "(cross-encoder scores rescaled as LEAP-RAG does), and 'relevant' means within 5 "
                       "points of it - LEAP-RAG's own bar. The cross-encoder is the one Hybrid and LEAP-RAG "
                       "also rank with, so it favours those two: it shows agreement with that model, not "
                       "ground-truth accuracy. Accuracy against known answers is on the Evaluation page.")}
