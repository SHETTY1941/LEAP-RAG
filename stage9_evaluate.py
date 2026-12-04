#!/usr/bin/env python3
"""
Stage 9 - measure it, or none of it counts.

Main experiment (--systems): the same questions through three systems that
share the corpus, embedding model, LLM and context word budget:

    dense   conventional RAG   dense top-k, ranked order
    hybrid  hybrid RAG         FAISS+BM25 -> RRF -> cross-encoder, top-k
    leap    LEAP-RAG           hybrid candidates -> evidence path, taught order

Retrieval ablation (--compare): dense / bm25 / hybrid, each +/- rerank, top-k.

Metric definitions (all per question, then averaged; see docs/EVALUATION.md):

  A returned segment is RELEVANT if it is from the question's lecture and its
  time span overlaps a gold span. Ranked order = rank for baselines, selection
  order (pick_order) for LEAP - its final order is chronological, which would
  make rank metrics meaningless.

  precision@k      relevant returned / returned (returned <= k; LEAP may return fewer)
  recall@k         gold spans hit by >= 1 returned segment / gold spans
  mrr              1 / rank of first relevant segment (0 if none)
  ndcg@k           binary-gain DCG / ideal DCG, ideal = min(k, #relevant chunks in index)
  temporal_iou     best IoU between a returned segment and a gold span
  grounding        first-ranked segment starts within +/- tolerance of a gold span

  evidence-path metrics (descriptive heuristics, NOT standard benchmarks):
  path_length          segments given to the LLM
  context_words        words given to the LLM
  redundancy           mean fraction of each segment's words in sentences that
                       near-duplicate an earlier segment (token Jaccard >= 0.6)
  temporal_coherence   fraction of consecutive same-lecture pairs in context
                       order that run forwards in time. LEAP = 1 BY CONSTRUCTION;
                       report it only to describe what baselines feed the LLM.
  evidence_coverage    fraction of gold-span seconds covered by returned segments
  concept_connectivity fraction of segments sharing >= 1 content term with another

  answer metrics (LLM-as-judge, RAGAS-style definitions implemented here,
  NOT the ragas package):
  faithfulness, answer_relevance, context_relevance          (no reference needed)
  correctness, completeness                                  (need reference_answer)
  citation_validity    cited [n] that exist / all cited [n]   (no judge)
  citation_precision   cited segments that are relevant / cited segments (no judge)
  correct_refusal_rate / false_refusal_rate                  (absent / answerable)

Usage:
  python3 stage9_evaluate.py --make-template questions.json --index index_slide
  python3 stage9_evaluate.py --questions questions.json --index index_slide --systems dense,hybrid,leap
  python3 stage9_evaluate.py --questions questions.json --index index_slide --systems leap --no-generate
  python3 stage9_evaluate.py --compare      # retrieval ablation (6 configurations)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import re
import statistics
import time
from pathlib import Path

import config
import llm
import pipeline
from leap_path import concept_terms, sentence_coverage
from retrieval import Retriever

JUDGE_SYSTEM = ("You are a strict evaluator of answers produced by a question-"
                "answering system. Follow the scoring instructions exactly and "
                "reply with only the number requested.")


# ---------------------------------------------------------------- template

def make_template(path: Path, index_dir: str, n=20):
    r = Retriever(index_dir, verbose=False)
    vids = sorted({c["video_id"] for c in r.chunks})
    out = {
        "_readme": [
            "Write real questions a student would ask. Mix three kinds:",
            "  factual  - answer sits in one place",
            "  multihop - needs two different moments in the lecture",
            "  absent   - genuinely NOT in the lectures. These matter most:",
            "             they measure whether the system refuses honestly",
            "             instead of hallucinating. Aim for ~20% absent.",
            "gold_start/gold_end are seconds. For multihop use gold_spans:",
            "  [[start, end], [start, end]]. Leave null for absent questions.",
            "reference_answer is optional; it enables correctness/completeness.",
            "Aim for 40-50 questions. Fewer than 20 and your numbers are noise.",
        ],
        "videos_in_index": vids,
        "questions": [
            {"id": f"q{i:03d}", "question": "", "type": "factual",
             "video_id": vids[0] if vids else "", "gold_start": None, "gold_end": None,
             "reference_answer": ""}
            for i in range(1, n + 1)
        ],
    }
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path} - now fill it in by hand. This is the slow part of "
          f"the project, so start today.")


# ---------------------------------------------------------------- retrieval metrics

def gold_spans(q):
    spans = q.get("gold_spans")
    if spans:
        return [(float(a), float(b)) for a, b in spans]
    if q.get("gold_start") is not None and q.get("gold_end") is not None:
        return [(float(q["gold_start"]), float(q["gold_end"]))]
    return []


def overlaps(seg, gs, ge, tol=0.0):
    return seg["start"] - tol < ge and seg["end"] + tol > gs


def is_relevant(seg, q, spans):
    if q.get("video_id") and seg["video_id"] != q["video_id"]:
        return False
    return any(overlaps(seg, a, b) for a, b in spans)


def temporal_iou(h, gs, ge):
    inter = max(0.0, min(h["end"], ge) - max(h["start"], gs))
    union = max(h["end"], ge) - min(h["start"], gs)
    return inter / union if union > 0 else 0.0


def precision_at_k(flags):
    return sum(flags) / len(flags) if flags else 0.0


def recall_at_k(segments, q, spans):
    if not spans:
        return None
    hit = sum(1 for a, b in spans
              if any((not q.get("video_id") or s["video_id"] == q["video_id"])
                     and overlaps(s, a, b) for s in segments))
    return hit / len(spans)


def mrr(flags):
    for i, f in enumerate(flags, 1):
        if f:
            return 1.0 / i
    return 0.0


def ndcg_at_k(flags, n_relevant_total, k):
    dcg = sum(1.0 / math.log2(i + 1) for i, f in enumerate(flags[:k], 1) if f)
    ideal = min(k, n_relevant_total)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evidence_coverage(segments, q, spans):
    """Fraction of gold-span seconds covered by the union of returned segments."""
    total = sum(b - a for a, b in spans)
    if total <= 0:
        return None
    covered = 0.0
    for a, b in spans:
        ivs = sorted((max(a, s["start"]), min(b, s["end"])) for s in segments
                     if (not q.get("video_id") or s["video_id"] == q["video_id"])
                     and overlaps(s, a, b))
        cur_s = cur_e = None
        for s, e in ivs:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    covered += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            covered += cur_e - cur_s
    return covered / total


# ---------------------------------------------------------------- path metrics

def redundancy(segments):
    if len(segments) < 2:
        return 0.0
    vals = [sentence_coverage(s["text"], [p["text"] for p in segments[:i]])
            for i, s in enumerate(segments) if i > 0]
    return sum(vals) / len(segments)


def temporal_coherence(segments):
    pairs = [(a, b) for a, b in zip(segments, segments[1:]) if a["video_id"] == b["video_id"]]
    if not pairs:
        return None
    return sum(1 for a, b in pairs if b["start"] >= a["start"]) / len(pairs)


def concept_connectivity(segments):
    if len(segments) < 2:
        return None
    terms = [{t for t in concept_terms(s["text"]) if " " not in t} for s in segments]
    linked = sum(1 for i, t in enumerate(terms)
                 if any(t & u for j, u in enumerate(terms) if j != i))
    return linked / len(segments)


# ---------------------------------------------------------------- judging

def _first_float(text, lo=0.0, hi=1.0):
    m = re.search(r"(\d+(?:\.\d+)?)", text or "")
    if not m:
        return None
    return max(lo, min(hi, float(m.group(1))))


class Judge:
    def __init__(self, backend="auto", model=None, fn=None):
        self.backend, self.model, self.fn = backend, model, fn
        self.errors = 0

    def score(self, prompt):
        try:
            out = (self.fn(prompt) if self.fn else
                   llm.complete(JUDGE_SYSTEM, prompt, self.backend, self.model, 50))
            return _first_float(out)
        except Exception as e:
            self.errors += 1
            if self.errors <= 3:
                print(f"    judge failed: {e}")
            return None

    def faithfulness(self, answer_text, segs):
        ctx = "\n\n".join(f"[{i}] {s['text']}" for i, s in enumerate(segs, 1))
        return self.score(
            f"Excerpts:\n{ctx}\n\nAnswer:\n{answer_text}\n\nBreak the answer into "
            f"individual factual claims. Count how many are directly supported by "
            f"the excerpts. Reply with ONLY a decimal between 0 and 1: supported "
            f"claims divided by total claims.")

    def answer_relevance(self, question, answer_text):
        return self.score(
            f"Question: {question}\n\nAnswer: {answer_text}\n\nHow well does the "
            f"answer address the question asked? Ignore factual correctness. Reply "
            f"with ONLY a decimal between 0 and 1.")

    def context_relevance(self, question, segs):
        ctx = "\n\n".join(f"[{i}] {s['text']}" for i, s in enumerate(segs, 1))
        return self.score(
            f"Question: {question}\n\nRetrieved excerpts:\n{ctx}\n\nWhat fraction of "
            f"these excerpts is actually useful for answering the question? Reply "
            f"with ONLY a decimal between 0 and 1.")

    def correctness(self, question, answer_text, reference):
        return self.score(
            f"Question: {question}\n\nReference answer: {reference}\n\nSystem answer: "
            f"{answer_text}\n\nIs the system answer factually consistent with the "
            f"reference? 1 = fully consistent, 0 = contradicts it or is wrong. Reply "
            f"with ONLY a decimal between 0 and 1.")

    def completeness(self, question, answer_text, reference):
        return self.score(
            f"Question: {question}\n\nReference answer: {reference}\n\nSystem answer: "
            f"{answer_text}\n\nList the key points of the reference answer. What "
            f"fraction of them does the system answer cover? Reply with ONLY a "
            f"decimal between 0 and 1.")


# ---------------------------------------------------------------- one run

def evaluate(questions, retr, method="leap", k=5, candidates=20, backend="auto",
             model=None, language="English", judge=None, generate=True,
             tolerance=15.0, word_budget=None, mode=None, rerank=None,
             llm_fn=None, verbose=True, leap_cfg=None):
    rows = []
    for q in questions:
        text = q.get("question", "").strip()
        if not text:
            continue
        absent = q.get("type") == "absent"
        spans = gold_spans(q)
        t0 = time.perf_counter()
        resp = pipeline.answer_question(
            retr, text, method=method, k=k, candidates=candidates, backend=backend,
            model=model, language=language, word_budget=word_budget,
            generate=generate, mode=mode, rerank=rerank, llm_fn=llm_fn,
            leap_cfg=copy.copy(leap_cfg) if leap_cfg is not None else None)
        wall = time.perf_counter() - t0
        md = resp["metadata"]
        ev = resp["evidence"]
        ranked = ev
        if method == "leap" and resp.get("evidence_path"):
            order = {s["chunk_id"]: s["pick_order"] for s in resp["evidence_path"]["steps"]}
            ranked = sorted(ev, key=lambda e: order.get(e["chunk_id"], 99))

        row = {"id": q.get("id"), "question": text, "type": q.get("type"),
               "system": method if mode is None else f"{mode}{'+rerank' if rerank else ''}",
               "status": resp["status"], "answer": resp["answer"],
               "explanation": resp["explanation"],
               "evidence_ids": [e["chunk_id"] for e in ev],
               "t_retrieval_ms": md.get("retrieval_ms"), "t_path_ms": md.get("path_ms"),
               "t_generation_s": md.get("generation_s"), "t_total_s": round(wall, 3),
               "rerank_applied": md.get("rerank_applied"),
               "path_length": len(ev), "context_words": md.get("context_words"),
               "redundancy": round(redundancy(ev), 4),
               "temporal_coherence": temporal_coherence(ev),
               "concept_connectivity": concept_connectivity(ev)}

        refused = resp["status"] == "insufficient_evidence"
        failed = resp["status"] == "error"          # the model call failed (rate limit, network):
        row["llm_error"] = failed                   # unknown outcome, not a wrong one
        if absent:
            row["correct_refusal"] = (None if failed else
                                      refused if generate or md.get("insufficient_reason") else None)
        elif spans:
            flags = [is_relevant(e, q, spans) for e in ranked]
            n_rel = sum(1 for c in retr.chunks if is_relevant(c, q, spans))
            row.update({
                "precision": round(precision_at_k(flags), 4),
                "recall": recall_at_k(ev, q, spans),
                "mrr": round(mrr(flags), 4),
                "ndcg": round(ndcg_at_k(flags, n_rel, k), 4),
                "temporal_iou": round(max((temporal_iou(e, a, b) for e in ev
                                           for a, b in spans), default=0.0), 4),
                "grounding": bool(ranked) and any(abs(ranked[0]["start"] - a) <= tolerance
                                                  or overlaps(ranked[0], a, b)
                                                  for a, b in spans),
                "evidence_coverage": evidence_coverage(ev, q, spans),
                "hit": any(flags),
            })
            if generate and not failed:
                row["false_refusal"] = refused
                cited = md.get("cited", [])
                n_cited = len(cited) + len(md.get("invalid_citations", []))
                row["citation_validity"] = len(cited) / n_cited if n_cited else None
                rel_cited = [is_relevant(ev[n - 1], q, spans) for n in cited if n <= len(ev)]
                row["citation_precision"] = (sum(rel_cited) / len(rel_cited)
                                             if rel_cited else None)

        if judge and generate and not absent and resp["status"] == "answered":
            full = (resp["answer"] + "\n" + resp["explanation"]).strip()
            row["faithfulness"] = judge.faithfulness(full, ev)
            row["answer_relevance"] = judge.answer_relevance(text, full)
            row["context_relevance"] = judge.context_relevance(text, ev)
            if q.get("reference_answer"):
                row["correctness"] = judge.correctness(text, full, q["reference_answer"])
                row["completeness"] = judge.completeness(text, full, q["reference_answer"])

        rows.append(row)
        if verbose:
            ok = row.get("hit", row.get("correct_refusal", True))
            flag = "ok  " if ok else ("----" if ok is None else "MISS")
            print(f"  {flag} {row['id']}  {row['status'][:12]:12s} "
                  f"len {row['path_length']}  {text[:52]}")
    return rows


SUMMARY_KEYS = ["n_questions", "hit_rate", "precision", "recall", "mrr", "ndcg",
                "temporal_iou", "grounding", "evidence_coverage", "path_length",
                "context_words", "redundancy", "temporal_coherence",
                "concept_connectivity", "citation_validity", "citation_precision",
                "faithfulness", "answer_relevance", "context_relevance",
                "correctness", "completeness", "correct_refusal_rate",
                "false_refusal_rate", "t_retrieval_ms", "t_generation_s"]


def summarise(rows):
    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))
                and not isinstance(r.get(key), bool)]
        return round(statistics.mean(vals), 4) if vals else None

    def rate(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), bool)]
        return round(sum(vals) / len(vals), 4) if vals else None

    s = {k: avg(k) for k in SUMMARY_KEYS}
    s.update(n_questions=len(rows), hit_rate=rate("hit"), grounding=rate("grounding"),
             correct_refusal_rate=rate("correct_refusal"),
             false_refusal_rate=rate("false_refusal"),
             llm_errors=sum(1 for r in rows if r.get("llm_error")))
    return s


def rescore_citations(run_dir, questions, index):
    """
    Recompute the citation metrics of a finished run from its saved answers (raw.json), with
    no model calls - e.g. after fixing how citations are read. Writes <run>_rescored/.
    Returns (outdir, table, number of rows whose citation score changed).
    """
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / "raw.json").read_text(encoding="utf-8"))
    qs = {q.get("id"): q for q in load_questions(questions)}
    idx = Path(index)
    if not (idx / "chunks.json").exists():
        idx = Path(config.INDEX_ROOT) / index
    chunks = {c["chunk_id"]: c for c in json.loads((idx / "chunks.json").read_text(encoding="utf-8"))}
    changed = 0
    for r in rows:
        q = qs.get(r.get("id"))
        if not q or q.get("type") == "absent" or r.get("status") != "answered":
            continue
        spans = gold_spans(q)
        ev = [chunks.get(i) for i in r.get("evidence_ids", [])]
        nums = llm.cited_numbers(f"{r.get('answer') or ''}\n{r.get('explanation') or ''}")
        valid = [n for n in nums if 1 <= n <= len(ev) and ev[n - 1]]
        rel = [is_relevant(ev[n - 1], q, spans) for n in valid] if spans else []
        new = (sum(rel) / len(rel)) if rel else None
        if new != r.get("citation_precision"):
            changed += 1
        r["citation_precision"] = new
        r["citation_validity"] = (len(valid) / len(nums)) if nums else None
        r["n_citations"] = len(valid)
    table = {}
    for label in dict.fromkeys(r["system"] for r in rows):
        table[label] = summarise([r for r in rows if r["system"] == label])
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    cfg["citations_rescored_from"] = str(run_dir)
    outdir = run_dir.parent / f"{run_dir.name}_rescored"
    write_outputs(table, rows, outdir, cfg)
    return outdir, table, changed


# settings that must match for runs to be compared question by question
MERGE_SAME = ("index", "n_questions", "embed_model", "k", "candidates", "word_budget",
              "llm_model", "judge", "leap_config", "reranker_requested")


def merge_runs(run_dirs, out=None):
    """
    Combine runs made separately (e.g. one system per day on a rate-limited API) into one
    run folder, so analysis.py can compare the systems question by question. Refuses when
    the runs differ in any setting that would make the comparison unfair.
    """
    runs, rows_by_system = [], {}
    for d in map(Path, run_dirs):
        try:
            cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
            raw = json.loads((d / "raw.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"{d}: not a finished evaluation run ({e})")
        runs.append((d, cfg))
        for r in raw:
            if r["system"] in rows_by_system and rows_by_system[r["system"]][0] is not d:
                raise ValueError(f"system '{r['system']}' appears in more than one run "
                                 f"({rows_by_system[r['system']][0]} and {d}); keep one of them")
            rows_by_system.setdefault(r["system"], (d, []))[1].append(r)
    if len(runs) < 2:
        raise ValueError("give at least two run folders to merge")
    differ = [k for k in MERGE_SAME
              if len({json.dumps(c.get(k), sort_keys=True) for _, c in runs}) > 1]
    if differ:
        detail = "; ".join(f"{k}: " + " vs ".join(str(c.get(k)) for _, c in runs) for k in differ)
        raise ValueError("these runs used different settings, so comparing them would not be "
                         f"fair - {detail}")
    qsets = [{r["id"] for r in rows} for _, rows in rows_by_system.values()]
    if any(q != qsets[0] for q in qsets):
        raise ValueError("the runs answered different questions; use the same questions file")
    table, all_rows = {}, []
    for label, (_, rows) in rows_by_system.items():
        table[label] = summarise(rows)
        all_rows.extend(rows)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(out or config.RESULTS_DIR) / f"{stamp}_merged"
    run_config = dict(runs[0][1])
    rates = [c.get("rerank_applied_rate") for _, c in runs if c.get("rerank_applied_rate") is not None]
    run_config.update(timestamp=stamp, name="merged", runs=list(table),
                      merged_from=[str(d) for d, _ in runs],
                      judge_errors=sum(c.get("judge_errors") or 0 for _, c in runs),
                      rerank_applied_rate=min(rates) if rates else None)
    write_outputs(table, all_rows, outdir, run_config)
    return outdir, table


def write_outputs(table, all_rows, outdir: Path, run_config):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    (outdir / "summary.json").write_text(json.dumps(table, indent=2))
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system"] + SUMMARY_KEYS)
        for label, s in table.items():
            w.writerow([label] + [s.get(k) for k in SUMMARY_KEYS])
    fields = sorted({k for r in all_rows for k in r})
    front = ["system", "id", "type", "status", "question"]
    fields = front + [f for f in fields if f not in front]
    with open(outdir / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    (outdir / "raw.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False))

    keys = [k for k in ["precision", "recall", "mrr", "ndcg", "evidence_coverage",
                        "path_length", "redundancy", "temporal_coherence",
                        "faithfulness", "correctness", "citation_precision",
                        "correct_refusal_rate"]
            if any(s.get(k) is not None for s in table.values())]
    lines = [f"Run: {run_config['timestamp']} | index `{run_config['index']}` | "
             f"embed `{run_config['embed_model']}` | k={run_config['k']} | "
             f"budget={run_config['word_budget']} words | n={next(iter(table.values()))['n_questions']}",
             "", "| system | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for label, s in table.items():
        lines.append(f"| {label} | " + " | ".join(
            "-" if s.get(k) is None else f"{s[k]:.3f}" if isinstance(s[k], float) else str(s[k])
            for k in keys) + " |")
    md = "\n".join(lines)
    (outdir / "summary.md").write_text(md + "\n")

    try:                                         # optional chart
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mk = [k for k in ("precision", "recall", "mrr", "ndcg", "evidence_coverage", "redundancy")
              if any(s.get(k) is not None for s in table.values())]
        fig, ax = plt.subplots(figsize=(8, 4))
        width = 0.8 / max(1, len(table))
        for n, (label, s) in enumerate(table.items()):
            ax.bar([i + n * width for i in range(len(mk))],
                   [s.get(k) or 0 for k in mk], width, label=label)
        ax.set_xticks([i + width * (len(table) - 1) / 2 for i in range(len(mk))])
        ax.set_xticklabels(mk)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title(f"n={next(iter(table.values()))['n_questions']} questions")
        fig.tight_layout()
        fig.savefig(outdir / "summary.png", dpi=120)
        plt.close(fig)
    except Exception:
        pass
    return md


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--make-template", metavar="PATH")
    ap.add_argument("--systems", default="dense,hybrid,leap",
                    help="comma list of: " + ", ".join(pipeline.METHODS))
    ap.add_argument("--compare", action="store_true",
                    help="retrieval ablation instead: dense/bm25/hybrid x rerank, top-k")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--candidates", type=int, default=config.CANDIDATES)
    ap.add_argument("--word-budget", type=int, default=config.CONTEXT_WORD_BUDGET)
    ap.add_argument("--no-rerank", action="store_true",
                    help="run hybrid/leap without the cross-encoder (e.g. model unavailable)")
    ap.add_argument("--backend", choices=["openai", "groq", "ollama", "auto"], default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge-backend", default=None, help="defaults to --backend")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--language", default="English")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM-judged metrics")
    ap.add_argument("--no-generate", action="store_true",
                    help="retrieval + evidence-path metrics only; no LLM calls at all")
    ap.add_argument("--out", default=str(config.RESULTS_DIR))
    args = ap.parse_args()

    if args.make_template:
        make_template(Path(args.make_template), args.index)
        return
    try:
        run_evaluation(args.questions, args.index, systems=args.systems.split(","),
                       compare=args.compare, k=args.k, candidates=args.candidates,
                       word_budget=args.word_budget, no_rerank=args.no_rerank,
                       backend=args.backend, model=args.model,
                       judge_backend=args.judge_backend, judge_model=args.judge_model,
                       language=args.language, no_judge=args.no_judge,
                       no_generate=args.no_generate, out=args.out)
    except ValueError as e:
        raise SystemExit(str(e))


def load_questions(questions):
    """A path to a questions.json file, or a list of question dicts."""
    if isinstance(questions, (str, Path)):
        questions = json.loads(Path(questions).read_text(encoding="utf-8"))["questions"]
    qs = [q for q in questions if q.get("question", "").strip()]
    if not qs:
        raise ValueError("the question set has no filled-in questions yet")
    return qs


def run_evaluation(questions, index="index_slide", systems=("dense", "hybrid", "leap"),
                   compare=False, k=config.TOP_K, candidates=config.CANDIDATES,
                   word_budget=config.CONTEXT_WORD_BUDGET, no_rerank=False,
                   backend="auto", model=None, judge_backend=None, judge_model=None,
                   language="English", no_judge=False, no_generate=False,
                   out=config.RESULTS_DIR, name=None, retriever=None, llm_fn=None,
                   judge_fn=None, verbose=True):
    """
    Run one evaluation and write its outputs. Returns (outdir, table, rows).
    `retriever`, `llm_fn` and `judge_fn` can be injected (tests, scripts).
    """
    qs = load_questions(questions)
    if verbose:
        print(f"{len(qs)} questions\n")
    retr = retriever or Retriever(index)
    judge = None if (no_judge or no_generate) else \
        Judge(judge_backend or backend, judge_model, fn=judge_fn)
    rerank_override = False if no_rerank else None

    if compare:
        runs = [(f"{m}{'+rerank' if rr else ''}", "hybrid", m, rr)
                for m in ("dense", "bm25", "hybrid") for rr in (False, True)]
    else:
        for s_ in systems:
            if s_ not in pipeline.METHODS:
                raise ValueError(f"unknown system '{s_}'")
        runs = [(s_, s_, None, rerank_override) for s_ in systems]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(out) / (f"{stamp}_{name}" if name else stamp)
    n = 1
    while outdir.exists():                      # two runs in the same second
        n += 1
        outdir = Path(out) / (f"{stamp}_{name or 'run'}_{n}")
    table, all_rows = {}, []
    for label, method, mode, rr in runs:
        if verbose:
            print(f"\n=== {label} ===")
        rows = evaluate(qs, retr, method=method, k=k, candidates=candidates,
                        backend=backend, model=model, language=language,
                        judge=judge, generate=not no_generate,
                        word_budget=word_budget, mode=mode, rerank=rr,
                        llm_fn=llm_fn, verbose=verbose)
        for r in rows:
            r["system"] = label
        table[label] = summarise(rows)
        all_rows.extend(rows)

    # what ACTUALLY happened, not what was requested: a reranker that failed
    # to load must not be reported as used
    # only variants that asked for reranking count ("hybrid" in the comparison grid is
    # deliberately the variant WITHOUT reranking)
    wants_rerank = {label for label, method, mode, rr in runs
                    if rr is True or (rr is None and not no_rerank and method in ("hybrid", "leap"))}
    reranked = [r["rerank_applied"] for r in all_rows if r.get("rerank_applied") is not None
                and r["system"] in wants_rerank]
    run_config = {
        "timestamp": stamp, "name": name,
        "index": str(index) if retriever is None else str(retr.dir),
        "questions": str(questions) if isinstance(questions, (str, Path)) else "in-memory",
        "n_questions": len(qs), "embed_model": retr.meta.get("embed_model"),
        "reranker_requested": None if no_rerank else config.RERANKER_MODEL,
        "rerank_applied_rate": round(sum(reranked) / len(reranked), 3) if reranked else None,
        "k": k, "candidates": candidates, "word_budget": word_budget,
        "llm_backend": None if no_generate else backend,
        "llm_model": None if no_generate else (model or llm.DEFAULT_MODELS.get(backend)),
        "judge": None if judge is None else f"{judge.backend}:{judge.model or 'default'}",
        "judge_errors": judge.errors if judge else 0,
        "leap_config": config.LeapConfig().as_dict(), "rrf_k": config.RRF_K,
        "min_rerank_logit": config.MIN_RERANK_LOGIT,
        "python": platform.python_version(), "runs": [r[0] for r in runs],
    }
    run_config["reranker"] = (run_config["reranker_requested"]
                              if run_config["rerank_applied_rate"] else None)
    md = write_outputs(table, all_rows, outdir, run_config)
    if verbose:
        print("\n" + md)
        print(f"\nwrote {outdir}/  (summary.md, summary.csv, per_question.csv, raw.json, "
              f"run_config.json)")
        failed = {lbl: t.get("llm_errors") for lbl, t in table.items() if t.get("llm_errors")}
        if failed:
            print(f"WARNING: model calls failed for {failed} (rate limit or network) - those "
                  f"questions are left out of the answer metrics. Rerun when the limit resets.")
        if run_config["reranker_requested"] and run_config["rerank_applied_rate"] == 0:
            print("WARNING: the cross-encoder never loaded - hybrid/leap ran WITHOUT "
                  "reranking. Fix it (python3 verify_setup.py) or use --no-rerank deliberately.")
        if judge and judge.errors:
            print(f"WARNING: {judge.errors} judge calls failed - those metrics are averaged "
                  f"over fewer questions.")
    return outdir, table, all_rows


if __name__ == "__main__":
    main()
