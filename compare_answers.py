#!/usr/bin/env python3
"""
Head-to-head answer comparison: which system's answer helps a student more?

Gold-passage metrics (recall, precision, citation precision) only ask whether one
pre-chosen passage was found. LEAP-RAG's purpose is a better explanation for a student,
so this compares the ANSWERS directly, two ways, both blind to which system wrote which:

  pairwise     a judge model sees the same question with answer A and answer B (system
               names hidden) and picks the one that would help a student understand the
               topic better, using the reference answer to check correctness. Every pair is
               judged in BOTH orders; if the two verdicts disagree the pair is a tie (this
               cancels the judge's position bias). Reports wins / ties / losses and a
               two-sided sign test.
  blind-sheet  the same pairs for human raters (classmates): a CSV and a printable HTML
               page with answers shuffled and unlabeled, plus a separate key file.
  blind-score  reads the filled-in rating sheets back with the key and reports the result.

Uses answers already saved by an evaluation run (results/<run>_systems/raw.json), so
no answer has to be generated again.

    python3 run_experiment.py pairwise    results/<run>_systems --questions test.json --model openai/gpt-oss-20b
    python3 run_experiment.py blind-sheet results/<run>_systems --questions test.json
    python3 run_experiment.py blind-score results/<run>_systems/blind/ratings_*.csv
"""

from __future__ import annotations

import csv
import html
import json
import math
import random
import re
from pathlib import Path

import llm

JUDGE_SYSTEM = """You compare two answers to a student's question about a recorded lecture.
Decide which answer would help a student understand and revise the topic better.
Judge: correctness against the reference answer, completeness, clarity, and whether it
explains the ideas the topic builds on. Ignore length for its own sake and ignore formatting.
Reply with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"}"""


def _answer_text(row):
    parts = [row.get("answer") or "", row.get("explanation") or ""]
    text = "\n\n".join(p for p in parts if p.strip())
    return llm.normalize_citations(text).strip()


def load_pairs(run_dir, questions, a="leap", b="hybrid"):
    """[(question dict, answer of a, answer of b)] for answerable questions both answered."""
    import stage9_evaluate as ev
    rows = json.loads((Path(run_dir) / "raw.json").read_text(encoding="utf-8"))
    qs = {q.get("id"): q for q in ev.load_questions(questions)}
    by = {}
    for r in rows:
        by.setdefault(r.get("id"), {})[r.get("system")] = r
    pairs = []
    for qid, systems in by.items():
        q = qs.get(qid)
        ra, rb = systems.get(a), systems.get(b)
        if (not q or q.get("type") == "absent" or not ra or not rb
                or ra.get("status") != "answered" or rb.get("status") != "answered"):
            continue
        ta, tb = _answer_text(ra), _answer_text(rb)
        if ta and tb:
            pairs.append((q, ta, tb))
    return pairs


def _verdict(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    w = str(d.get("winner", "")).strip().upper()
    return (w if w in ("A", "B", "TIE") else "TIE"), str(d.get("reason", ""))[:300]


def _prompt(q, first, second):
    ref = (q.get("reference_answer") or "").strip() or "(none given)"
    return (f"Student's question: {q['question']}\n\nReference answer (from the lecture): {ref}\n\n"
            f"Answer A:\n{first[:4000]}\n\nAnswer B:\n{second[:4000]}")


def sign_test(wins, losses):
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pairwise(run_dir, questions, a="leap", b="hybrid", judge_fn=None, backend="auto", model=None,
             verbose=True):
    """Judge every pair in both orders. Returns a summary dict and writes pairwise_<a>_vs_<b>.*"""
    judge = judge_fn or (lambda user: llm.complete(JUDGE_SYSTEM, user, backend=backend,
                                                   model=model, max_tokens=300))
    rows, wins, ties, losses, errors = [], 0, 0, 0, 0
    for q, ta, tb in load_pairs(run_dir, questions, a, b):
        try:
            v1, r1 = _verdict(judge(_prompt(q, ta, tb)))        # a shown first
            v2, r2 = _verdict(judge(_prompt(q, tb, ta)))        # b shown first
        except Exception as e:
            errors += 1
            if verbose:
                print(f"  {q.get('id')}: judge failed ({str(e)[:80]}) - left out")
            continue
        a_first = {"A": a, "B": b, "TIE": "tie"}[v1]
        b_first = {"A": b, "B": a, "TIE": "tie"}[v2]
        result = a_first if a_first == b_first else "tie"        # disagreement = position bias
        wins += result == a
        losses += result == b
        ties += result == "tie"
        rows.append({"id": q.get("id"), "type": q.get("type"), "question": q["question"],
                     "result": result, "verdict_a_first": a_first, "verdict_b_first": b_first,
                     "reason_a_first": r1, "reason_b_first": r2})
        if verbose:
            print(f"  {q.get('id')}: {result:7s} ({a_first} / {b_first})  {q['question'][:60]}")
    n = wins + ties + losses
    summary = {"a": a, "b": b, "n": n, "wins": wins, "ties": ties, "losses": losses,
               "win_rate": round(wins / n, 3) if n else None,
               "sign_test_p": round(sign_test(wins, losses), 4), "judge_errors": errors,
               "judge_model": model or "default", "both_orders": True}
    out = Path(run_dir) / f"pairwise_{a}_vs_{b}"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    md = [f"## Head-to-head: {a} vs {b} (blind judge, both orders)", "",
          f"Judge `{summary['judge_model']}` · {n} answerable questions both systems answered"
          + (f" · {errors} left out (judge failed)" if errors else ""), "",
          f"| {a} better | tie | {b} better | {a} win rate | sign test p |", "|---|---|---|---|---|",
          f"| {wins} | {ties} | {losses} | {summary['win_rate']} | {summary['sign_test_p']} |", "",
          "A pair counts as a tie when the judge picks different answers in the two orders.",
          "The difference is supported only when p < 0.05."]
    (out / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    return summary, out


def blind_sheet(run_dir, questions, a="leap", b="hybrid", seed=13):
    """Shuffled, unlabeled answer pairs for human raters, plus a separate key."""
    rng = random.Random(seed)
    out = Path(run_dir) / "blind"
    out.mkdir(exist_ok=True)
    rows, key, cards = [], [], []
    for n, (q, ta, tb) in enumerate(load_pairs(run_dir, questions, a, b), 1):
        first_is_a = rng.random() < 0.5
        one, two = (ta, tb) if first_is_a else (tb, ta)
        rows.append({"pair": n, "question": q["question"], "answer_1": one, "answer_2": two,
                     "better (1, 2 or same)": ""})
        key.append({"pair": n, "id": q.get("id"), "answer_1": a if first_is_a else b,
                    "answer_2": b if first_is_a else a})
        cards.append(f"<section><h3>Pair {n}. {html.escape(q['question'])}</h3>"
                     f"<div class='g'><div><h4>Answer 1</h4><p>{html.escape(one)}</p></div>"
                     f"<div><h4>Answer 2</h4><p>{html.escape(two)}</p></div></div>"
                     f"<p class='ask'>Which answer would help you understand and revise this better? "
                     f"&nbsp; 1 &nbsp; ☐ &nbsp;&nbsp; 2 &nbsp; ☐ &nbsp;&nbsp; same &nbsp; ☐</p></section>")
    with open(out / "rating_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["pair"])
        w.writeheader()
        w.writerows(rows)
    (out / "KEY_do_not_share.json").write_text(json.dumps(key, indent=2))
    page = ("<!doctype html><meta charset='utf-8'><title>Answer rating</title><style>"
            "body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px}"
            ".g{display:grid;grid-template-columns:1fr 1fr;gap:16px}.g div{border:1px solid #ccc;"
            "border-radius:8px;padding:8px 12px;white-space:pre-wrap}section{page-break-inside:avoid;"
            "margin-bottom:28px}.ask{font-weight:600}</style>"
            "<h1>Which answer helps you learn more?</h1><p>For each question, read both answers and "
            "mark the one that would help you understand and revise the topic better, or 'same'. "
            "The answers come from two different systems; you are not told which is which.</p>"
            + "".join(cards))
    (out / "rating_sheet.html").write_text(page, encoding="utf-8")
    return out, len(rows)


def blind_score(rating_files, key_file=None):
    """Combine filled-in rating sheets (CSV) with the key. Returns a summary dict."""
    rating_files = [Path(f) for f in rating_files]
    key_file = Path(key_file) if key_file else rating_files[0].parent / "KEY_do_not_share.json"
    key = {str(k["pair"]): k for k in json.loads(key_file.read_text())}
    systems = sorted({key[p]["answer_1"] for p in key} | {key[p]["answer_2"] for p in key})
    counts, raters = {s: 0 for s in systems}, 0
    counts["same"] = 0
    for f in rating_files:
        raters += 1
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                choice = str(row.get("better (1, 2 or same)", "")).strip().lower()
                k = key.get(str(row.get("pair")))
                if not k or choice not in ("1", "2", "same"):
                    continue
                counts["same" if choice == "same" else k[f"answer_{choice}"]] += 1
    a, b = (systems + ["", ""])[:2]
    return {"raters": raters, "counts": counts,
            "sign_test_p": round(sign_test(counts.get(a, 0), counts.get(b, 0)), 4)}
