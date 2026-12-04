#!/usr/bin/env python3
"""
The whole experiment, in the order a sound study needs it.

  1. split   your annotated questions into dev and test, stratified by type
  2. tune    LEAP-RAG weights on DEV ONLY (retrieval metrics, no LLM cost)
  3. run     all three systems on TEST with the frozen settings, then the
             paired significance analysis, into one EXPERIMENT.md

    python3 run_experiment.py split --questions questions.json
    python3 run_experiment.py tune  --questions dev.json  --index index_slide
    #   copy the printed LEAP_* lines into .env
    python3 run_experiment.py run   --questions test.json --index index_slide --ablation

Tuning on the questions you report on would overstate every result. The test
set is touched exactly once, at the end.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import random
import time
from pathlib import Path

import config
import stage9_evaluate as ev
from analysis import analyse
from retrieval import Retriever


# ---------------------------------------------------------------- split

def split_questions(questions, dev_fraction=0.3, seed=13):
    """
    Deterministic split, stratified by question type so dev and test both
    contain factual, multihop and absent questions in similar proportions.
    """
    by_type = {}
    for q in questions:
        by_type.setdefault(q.get("type") or "factual", []).append(q)
    rng = random.Random(seed)
    dev, test = [], []
    for t in sorted(by_type):
        group = sorted(by_type[t], key=lambda q: str(q.get("id")))
        rng.shuffle(group)
        n_dev = round(len(group) * dev_fraction)
        if len(group) >= 2:
            n_dev = min(max(n_dev, 1), len(group) - 1)      # each type in both splits
        dev += group[:n_dev]
        test += group[n_dev:]
    return dev, test


def cmd_split(args):
    qs = ev.load_questions(args.questions)
    dev, test = split_questions(qs, args.dev_fraction, args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    note = (f"split of {args.questions} with seed {args.seed}, dev fraction "
            f"{args.dev_fraction}, stratified by type")
    for name, part in (("dev", dev), ("test", test)):
        (out / f"{name}.json").write_text(json.dumps(
            {"_readme": [note, f"{name.upper()} split - "
                         + ("tune on this" if name == "dev" else "report on this, touch once")],
             "questions": part}, indent=2, ensure_ascii=False), encoding="utf-8")
    count = lambda part: {t: sum(1 for q in part if (q.get("type") or "factual") == t)
                          for t in sorted({q.get("type") or "factual" for q in qs})}
    print(f"dev  {len(dev):3d}  {count(dev)}  -> {out / 'dev.json'}")
    print(f"test {len(test):3d}  {count(test)}  -> {out / 'test.json'}")
    if len(test) < 20:
        print("\nWARNING: fewer than 20 test questions. Differences between systems "
              "will rarely be distinguishable from noise. Annotate more.")


# ---------------------------------------------------------------- tune

GRID = {
    "w_concept": [0.15, 0.35, 0.6],
    "w_temporal": [0.0, 0.15, 0.3],
    "min_relevance": [0.35, 0.5, 0.65],
}


def _cache_retrieval(retr):
    """Candidate retrieval does not depend on LEAP weights: compute it once per question."""
    retrieve, rerank_scores = retr.retrieve, retr.rerank_scores
    cache, rcache = {}, {}

    def cached_retrieve(q, mode="hybrid", candidates=20, rerank=False, reranker_model=None,
                        video_ids=None, **kw):
        key = (q, mode, candidates, rerank, reranker_model, tuple(video_ids or ()))
        if key not in cache:
            cache[key] = retrieve(q, mode=mode, candidates=candidates, rerank=rerank,
                                  reranker_model=reranker_model or config.RERANKER_MODEL,
                                  video_ids=video_ids, **kw)
        hits, info = cache[key]
        return [dict(h) for h in hits], dict(info)

    def cached_rerank(q, chunks, model=None):
        key = (q, tuple(c["chunk_id"] for c in chunks))
        if key not in rcache:
            rcache[key] = rerank_scores(q, chunks, model or config.RERANKER_MODEL)
        return rcache[key]

    retr.retrieve, retr.rerank_scores = cached_retrieve, cached_rerank
    return retr


def objective(summary, name):
    if name == "recall+coverage":
        vals = [summary.get("recall"), summary.get("evidence_coverage")]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else 0.0
    return summary.get(name) or 0.0


def tune(questions, retr, k=config.TOP_K, candidates=config.CANDIDATES,
         word_budget=config.CONTEXT_WORD_BUDGET, no_rerank=False,
         objective_name="recall+coverage", grid=None, verbose=True):
    """Grid search over LEAP weights with retrieval-only evaluation. Returns (best, rows)."""
    grid = grid or GRID
    _cache_retrieval(retr)
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k_] for k_ in keys)):
        cfg = config.LeapConfig()
        for k_, v in zip(keys, values):
            setattr(cfg, k_, v)
        res = ev.evaluate(questions, retr, method="leap", k=k, candidates=candidates,
                          generate=False, word_budget=word_budget,
                          rerank=False if no_rerank else None, leap_cfg=cfg, verbose=False)
        s = ev.summarise(res)
        row = dict(zip(keys, values))
        row.update({m: s.get(m) for m in ("recall", "evidence_coverage", "precision",
                                         "ndcg", "redundancy", "path_length")})
        row["objective"] = round(objective(s, objective_name), 4)
        rows.append(row)
        if verbose:
            print("  " + "  ".join(f"{k_}={v}" for k_, v in zip(keys, values))
                  + f"  ->  {objective_name} {row['objective']:.4f}")
    defaults = config.LeapConfig()
    # best objective; ties broken by precision, then by closeness to the defaults
    best = max(rows, key=lambda r: (r["objective"], r.get("precision") or 0,
                                    -sum(abs(r[k_] - getattr(defaults, k_)) for k_ in keys)))
    return best, rows


def cmd_tune(args):
    qs = ev.load_questions(args.questions)
    if "test" in Path(args.questions).name.lower():
        raise SystemExit("refusing to tune on a file named like a test split. "
                         "Tune on dev.json; touch test.json only in `run`.")
    retr = Retriever(args.index)
    print(f"tuning on {len(qs)} dev questions, objective = {args.objective}, "
          f"{len(list(itertools.product(*GRID.values())))} configurations\n")
    best, rows = tune(qs, retr, args.k, args.candidates, args.word_budget,
                      args.no_rerank, args.objective)
    out = Path(args.out) / f"tuning_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "leap_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    env = "\n".join(f"LEAP_{k_.upper()}={best[k_]}" for k_ in GRID)
    (out / "best.env").write_text(env + "\n")
    (out / "tuning_config.json").write_text(json.dumps({
        "questions": args.questions, "index": args.index, "objective": args.objective,
        "grid": GRID, "best": best, "embed_model": retr.meta.get("embed_model")}, indent=2))
    print(f"\nbest: {best}\n\nput these in .env, then run the test set:\n{env}")
    print(f"\nwrote {out}/ (leap_tuning.csv, best.env)")
    flat = sum(1 for r in rows if r["objective"] == best["objective"])
    if flat > len(rows) // 2:
        print("NOTE: most configurations tie. The dev set is probably too small or too "
              "easy to separate them; keep the defaults and say so in the report.")


# ---------------------------------------------------------------- run

def cmd_run(args):
    if "dev" in Path(args.questions).name.lower():
        print("NOTE: you are running on a file named like the dev split. Report results "
              "from the test split only.\n")
    common = dict(k=args.k, candidates=args.candidates, word_budget=args.word_budget,
                  no_rerank=args.no_rerank, backend=args.backend, model=args.model,
                  judge_backend=args.judge_backend, judge_model=args.judge_model,
                  no_judge=args.no_judge, no_generate=args.no_generate, out=args.out)
    exp = Path(args.out) / f"experiment_{time.strftime('%Y%m%d-%H%M%S')}"
    exp.mkdir(parents=True, exist_ok=True)
    sections = [f"# LEAP-RAG experiment `{exp.name}`", "",
                f"Questions: `{args.questions}` · main index: `{args.index}`", ""]

    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    main_dir, table, _ = ev.run_evaluation(args.questions, args.index, systems=systems,
                                           name="systems", **common)
    md = analyse(main_dir)
    sections += ["## Main comparison: dense vs hybrid vs LEAP-RAG", "",
                 (main_dir / "summary.md").read_text(), "", md.split("\n", 2)[2], ""]

    if args.ablation:
        sections += ["## Retrieval / chunking ablation (top-k, no evidence path)", ""]
        for idx in args.ablation_indexes.split(","):
            if not (Path(idx) / "index.faiss").exists() and not (config.INDEX_ROOT / idx / "index.faiss").exists():
                sections += [f"(skipped `{idx}`: not built)", ""]
                continue
            path = idx if Path(idx).exists() else str(config.INDEX_ROOT / idx)
            # retrieval metrics only: answers are not needed to compare retrievers,
            # and skipping them saves hundreds of LLM calls
            d, _, _ = ev.run_evaluation(args.questions, path, compare=True,
                                        name=f"ablation_{Path(idx).name}",
                                        **{**common, "no_judge": True, "no_generate": True})
            sections += [f"### `{idx}`", "", (d / "summary.md").read_text(), ""]

    cfg = json.loads((main_dir / "run_config.json").read_text())
    sections += ["## Settings (frozen for this run)", "", "```json",
                 json.dumps({k_: cfg[k_] for k_ in ("embed_model", "reranker",
                             "rerank_applied_rate", "llm_model", "judge", "judge_errors",
                             "k", "candidates", "word_budget", "leap_config")}, indent=2),
                 "```", "",
                 f"Raw outputs: `{main_dir}`", ""]
    if "hash" in str(cfg.get("embed_model")):
        sections.insert(2, "> **WARNING: built with the `hash` test embedder - "
                           "a smoke test, not results.**\n")
    (exp / "EXPERIMENT.md").write_text("\n".join(sections), encoding="utf-8")
    print(f"\nwrote {exp / 'EXPERIMENT.md'}")


def cmd_pairwise(args):
    import compare_answers
    s, out = compare_answers.pairwise(args.run, args.questions, args.a, args.b,
                                      backend=args.backend, model=args.model)
    print("\n" + (out / "SUMMARY.md").read_text())
    if s["judge_errors"]:
        print(f"\nWARNING: {s['judge_errors']} questions left out because the judge failed "
              f"(rate limit?) - run again later for all of them.")
    print(f"\nwrote {out}/ (SUMMARY.md, summary.json, per_question.csv)")


def cmd_blind_sheet(args):
    import compare_answers
    out, n = compare_answers.blind_sheet(args.run, args.questions, args.a, args.b)
    print(f"{n} answer pairs -> {out}/rating_sheet.csv and rating_sheet.html\n"
          f"Give each classmate a copy of rating_sheet.csv (or print the .html) and keep "
          f"KEY_do_not_share.json to yourself. Score them with:\n"
          f"  python3 run_experiment.py blind-score {out}/ratings_*.csv")


def cmd_blind_score(args):
    import compare_answers
    s = compare_answers.blind_score(args.ratings, args.key)
    print(json.dumps(s, indent=2))


def cmd_rescore(args):
    out, table, changed = ev.rescore_citations(args.run, args.questions, args.index)
    md = analyse(out)
    exp = Path(args.run).parent / f"experiment_{time.strftime('%Y%m%d-%H%M%S')}_rescored"
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "EXPERIMENT.md").write_text("\n".join([
        f"# LEAP-RAG experiment `{exp.name}` (citations re-read from saved answers)", "",
        f"Re-scored from `{args.run}` - no model calls; {changed} answers' citation scores changed.",
        "", "## Main comparison", "", (out / "summary.md").read_text(), "",
        md.split("\n", 2)[2], ""]), encoding="utf-8")
    print((out / "summary.md").read_text())
    print(f"\n{changed} answers' citation scores changed\nwrote {exp / 'EXPERIMENT.md'}")


def cmd_merge(args):
    try:
        merged, table = ev.merge_runs(args.runs, out=args.out)
    except ValueError as e:
        sys.exit(f"cannot merge: {e}")
    md = analyse(merged)
    failed = {s: t.get("llm_errors") for s, t in table.items() if t.get("llm_errors")}
    exp = Path(args.out) / f"experiment_{time.strftime('%Y%m%d-%H%M%S')}_merged"
    exp.mkdir(parents=True, exist_ok=True)
    sections = [f"# LEAP-RAG experiment `{exp.name}` (merged runs)", "",
                "Combined from: " + ", ".join(f"`{d}`" for d in args.runs), ""]
    if failed:
        sections += [f"> **WARNING: model calls failed for {failed}** - those questions are left "
                     f"out of the answer metrics; rerun those systems for complete results.", ""]
    sections += ["## Main comparison", "", (merged / "summary.md").read_text(), "",
                 md.split("\n", 2)[2], ""]
    (exp / "EXPERIMENT.md").write_text("\n".join(sections), encoding="utf-8")
    print((merged / "summary.md").read_text())
    print(f"\nwrote {exp / 'EXPERIMENT.md'}")


# ---------------------------------------------------------------- main

def _eval_args(p):
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--candidates", type=int, default=config.CANDIDATES)
    p.add_argument("--word-budget", type=int, default=config.CONTEXT_WORD_BUDGET)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--out", default=str(config.RESULTS_DIR))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split", help="stratified dev/test split")
    p.add_argument("--questions", required=True)
    p.add_argument("--dev-fraction", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out-dir", default=".")
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("tune", help="grid-search LEAP weights on the dev split")
    p.add_argument("--questions", required=True)
    p.add_argument("--index", default="index_slide")
    p.add_argument("--objective", default="recall+coverage",
                   choices=["recall+coverage", "recall", "evidence_coverage", "ndcg", "precision"])
    _eval_args(p)
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("run", help="final run on the test split + significance")
    p.add_argument("--questions", required=True)
    p.add_argument("--index", default="index_slide")
    p.add_argument("--ablation", action="store_true",
                   help="also run the dense/bm25/hybrid x rerank ablation")
    p.add_argument("--ablation-indexes", default="index_fixed,index_slide")
    p.add_argument("--backend", choices=["openai", "groq", "ollama", "auto"], default="auto")
    p.add_argument("--model", default=None)
    p.add_argument("--judge-backend", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--no-generate", action="store_true")
    p.add_argument("--systems", default="dense,hybrid,leap",
                   help="which systems to run, e.g. 'leap' alone on a rate-limited free API, "
                        "then the others later and combine them with 'merge'")
    _eval_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("pairwise", help="blind judge: which system's answer helps a student more")
    p.add_argument("run", help="the run folder: results/<stamp>_systems")
    p.add_argument("--questions", required=True)
    p.add_argument("--a", default="leap")
    p.add_argument("--b", default="hybrid")
    p.add_argument("--backend", choices=["openai", "groq", "ollama", "auto"], default="auto")
    p.add_argument("--model", default=None, help="judge model, e.g. openai/gpt-oss-20b")
    p.set_defaults(fn=cmd_pairwise)

    p = sub.add_parser("blind-sheet", help="unlabeled answer pairs for classmates to rate")
    p.add_argument("run")
    p.add_argument("--questions", required=True)
    p.add_argument("--a", default="leap")
    p.add_argument("--b", default="hybrid")
    p.set_defaults(fn=cmd_blind_sheet)

    p = sub.add_parser("blind-score", help="score filled-in rating sheets")
    p.add_argument("ratings", nargs="+", help="filled-in rating_sheet CSV files, one per rater")
    p.add_argument("--key", default=None)
    p.set_defaults(fn=cmd_blind_score)

    p = sub.add_parser("rescore", help="recompute citation metrics of a finished run (no model calls)")
    p.add_argument("run", help="the run folder: results/<stamp>_systems")
    p.add_argument("--questions", required=True)
    p.add_argument("--index", default="index_slide")
    p.set_defaults(fn=cmd_rescore)

    p = sub.add_parser("merge", help="combine separate runs (e.g. one system per day) and test significance")
    p.add_argument("runs", nargs="+", help="the run folders: results/<stamp>_systems ...")
    p.add_argument("--out", default=str(config.RESULTS_DIR))
    p.set_defaults(fn=cmd_merge)

    args = ap.parse_args()
    try:
        args.fn(args)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
