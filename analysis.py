#!/usr/bin/env python3
"""
Is the difference real? Paired statistics over an evaluation run.

stage9_evaluate.py gives per-question scores for every system on the SAME
questions, so systems can be compared pairwise, question by question. That is
far more sensitive than comparing two averages.

For each metric and each pair (e.g. leap vs hybrid):

  mean diff      average of (score_A - score_B) over questions scored for both
  95% CI         paired bootstrap: resample questions with replacement
                 10,000 times (fixed seed), take the 2.5/97.5 percentiles
  p (Wilcoxon)   Wilcoxon signed-rank test on the paired differences
                 (needs scipy; reported as "-" without it)
  wins/ties/losses  per-question comparison

Read it like this: if the 95% CI contains 0, you cannot claim a difference.
With 40 questions, only fairly large effects will show up. Say so honestly.

Usage:
  python3 analysis.py results/20261103-102742
  python3 analysis.py results/<run> --pairs leap:hybrid,leap:dense --metrics recall,faithfulness
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

DEFAULT_METRICS = ["precision", "recall", "mrr", "ndcg", "evidence_coverage",
                   "redundancy", "path_length", "faithfulness", "correctness",
                   "completeness", "citation_precision"]
# metrics where LOWER is better (for the wins/losses wording only)
LOWER_IS_BETTER = {"redundancy"}
# metrics with no "better" direction: differences shown, no win/loss verdict
NEUTRAL = {"path_length", "context_words"}


def paired_bootstrap(diffs, n=10000, seed=13, alpha=0.05):
    """Mean of paired differences with a percentile bootstrap CI (deterministic)."""
    if not diffs:
        return None, None, None
    import numpy as np
    d = np.asarray(diffs, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


def wilcoxon_p(diffs):
    """Two-sided Wilcoxon signed-rank p-value, or None if unavailable/undefined."""
    nonzero = [d for d in diffs if d != 0]
    if len(nonzero) < 5:
        return None                       # too few non-tied pairs to mean anything
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    try:
        return float(wilcoxon(nonzero).pvalue)
    except ValueError:
        return None


def _num(v):
    if v in (None, "", "None"):
        return None
    if isinstance(v, bool):
        return float(v)
    if v in ("True", "False"):
        return 1.0 if v == "True" else 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows(run_dir: Path):
    raw = run_dir / "raw.json"
    if raw.exists():
        return json.loads(raw.read_text(encoding="utf-8"))
    with open(run_dir / "per_question.csv", newline="") as f:
        return list(csv.DictReader(f))


def compare(rows, a, b, metric, n_boot=10000, seed=13):
    """Paired comparison of system a vs b on one metric."""
    by = {}
    for r in rows:
        v = _num(r.get(metric))
        if v is not None:
            by.setdefault(r["system"], {})[r["id"]] = v
    A, B = by.get(a, {}), by.get(b, {})
    ids = sorted(set(A) & set(B))
    diffs = [A[i] - B[i] for i in ids]
    mean, lo, hi = paired_bootstrap(diffs, n_boot, seed)
    sign = -1 if metric in LOWER_IS_BETTER else 1
    return {
        "metric": metric, "a": a, "b": b, "n": len(ids),
        "mean_a": round(statistics.mean(A[i] for i in ids), 4) if ids else None,
        "mean_b": round(statistics.mean(B[i] for i in ids), 4) if ids else None,
        "mean_diff": None if mean is None else round(mean, 4),
        "ci_low": None if lo is None else round(lo, 4),
        "ci_high": None if hi is None else round(hi, 4),
        "p_wilcoxon": (lambda p: None if p is None else round(p, 4))(wilcoxon_p(diffs)),
        "a_better": None if metric in NEUTRAL else sum(1 for d in diffs if sign * d > 0),
        "ties": sum(1 for d in diffs if d == 0),
        "b_better": None if metric in NEUTRAL else sum(1 for d in diffs if sign * d < 0),
        "ci_excludes_zero": (lo is not None and (lo > 0 or hi < 0)),
    }


def by_type(rows, metric):
    """Mean of a metric per (system, question type)."""
    out = {}
    for r in rows:
        v = _num(r.get(metric))
        if v is not None:
            out.setdefault((r["system"], r.get("type") or "?"), []).append(v)
    return {k: (round(statistics.mean(v), 4), len(v)) for k, v in out.items()}


def _fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def analyse(run_dir, pairs=None, metrics=None, n_boot=10000, seed=13):
    """Write significance.csv and analysis.md into the run folder. Returns the markdown."""
    run_dir = Path(run_dir)
    rows = load_rows(run_dir)
    systems = list(dict.fromkeys(r["system"] for r in rows))
    if pairs is None:
        pairs = [(a, b) for a in ("leap",) for b in ("hybrid", "dense")
                 if a in systems and b in systems] or \
                [(systems[i], systems[j]) for i in range(len(systems))
                 for j in range(i + 1, len(systems))]
    metrics = [m for m in (metrics or DEFAULT_METRICS)
               if any(_num(r.get(m)) is not None for r in rows)]

    results = [compare(rows, a, b, m, n_boot, seed) for a, b in pairs for m in metrics]
    with open(run_dir / "significance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]) if results else ["metric"])
        w.writeheader()
        w.writerows(results)

    cfg = {}
    if (run_dir / "run_config.json").exists():
        cfg = json.loads((run_dir / "run_config.json").read_text())
    lines = [f"# Analysis of run `{run_dir.name}`", ""]
    if cfg:
        lines += [f"Index `{cfg.get('index')}` · embeddings `{cfg.get('embed_model')}` · "
                  f"reranker `{cfg.get('reranker')}` · LLM `{cfg.get('llm_model')}` · "
                  f"judge `{cfg.get('judge')}` · k={cfg.get('k')} · "
                  f"budget={cfg.get('word_budget')} words · questions={cfg.get('n_questions')}", ""]
        if "hash" in str(cfg.get("embed_model")):
            lines += ["> **WARNING: this run used the lexical `hash` test embedder. "
                      "These numbers are a pipeline smoke test, not results.**", ""]
        if cfg.get("judge_errors"):
            lines += [f"> {cfg['judge_errors']} judge calls failed; judged metrics use fewer questions.", ""]

    lines += ["## Paired comparisons", "",
              "Mean diff = A − B per question. 95% CI from a paired bootstrap "
              f"({n_boot} resamples, seed {seed}). A difference is only supported "
              "when the CI excludes 0.", "",
              "| A vs B | metric | n | mean A | mean B | diff | 95% CI | p (Wilcoxon) | A better / tie / B better |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        star = " **✱**" if r["ci_excludes_zero"] else ""
        lines.append(f"| {r['a']} vs {r['b']} | {r['metric']} | {r['n']} | {_fmt(r['mean_a'])} | "
                     f"{_fmt(r['mean_b'])} | {_fmt(r['mean_diff'])}{star} | "
                     f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] | {_fmt(r['p_wilcoxon'])} | "
                     + ("n/a (no better direction)" if r["metric"] in NEUTRAL else
                        f"{r['a_better']} / {r['ties']} / {r['b_better']}") + " |")
    lines += ["", "✱ = 95% CI excludes zero. Lower is better for: "
              + ", ".join(sorted(LOWER_IS_BETTER)) + ".", ""]

    types = sorted({r.get("type") or "?" for r in rows})
    for m in [m for m in ("recall", "faithfulness", "completeness") if m in metrics]:
        bt = by_type(rows, m)
        lines += [f"## {m} by question type", "", "| system | " + " | ".join(types) + " |",
                  "|---" * (len(types) + 1) + "|"]
        for s in systems:
            lines.append(f"| {s} | " + " | ".join(
                f"{bt[(s, t)][0]:.3f} (n={bt[(s, t)][1]})" if (s, t) in bt else "-"
                for t in types) + " |")
        lines.append("")
    md = "\n".join(lines)
    (run_dir / "analysis.md").write_text(md + "\n", encoding="utf-8")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a results/<timestamp> folder from stage9_evaluate.py")
    ap.add_argument("--pairs", default=None, help="e.g. leap:hybrid,leap:dense")
    ap.add_argument("--metrics", default=None, help="comma list; default: all available")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")] if args.pairs else None
    metrics = args.metrics.split(",") if args.metrics else None
    print(analyse(args.run_dir, pairs, metrics, args.bootstrap, args.seed))
    print(f"\nwrote {Path(args.run_dir) / 'analysis.md'} and significance.csv")


if __name__ == "__main__":
    main()
