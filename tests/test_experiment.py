"""Experiment workflow: split, tuning, honest run configs, significance analysis, setup check."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import analysis
import run_experiment as rx
import stage9_evaluate as ev
from conftest import FakeCrossEncoder
from embedders import HashEmbedder
from retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]


def _qs(n_fact=10, n_multi=6, n_abs=4):
    out = []
    for t, n in (("factual", n_fact), ("multihop", n_multi), ("absent", n_abs)):
        out += [{"id": f"{t}{i}", "question": f"q {t} {i}", "type": t} for i in range(n)]
    return out


# ---------------------------------------------------------------- split

def test_split_is_stratified_deterministic_and_disjoint():
    qs = _qs()
    dev, test = rx.split_questions(qs, 0.3, seed=13)
    assert {q["id"] for q in dev}.isdisjoint({q["id"] for q in test})
    assert len(dev) + len(test) == len(qs)
    for t in ("factual", "multihop", "absent"):
        assert any(q["type"] == t for q in dev) and any(q["type"] == t for q in test)
    assert rx.split_questions(qs, 0.3, seed=13) == (dev, test)          # deterministic
    assert rx.split_questions(qs, 0.3, seed=99) != (dev, test)


# ---------------------------------------------------------------- statistics

def test_paired_bootstrap_known_cases():
    mean, lo, hi = analysis.paired_bootstrap([0.2] * 30)
    assert mean == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    mean, lo, hi = analysis.paired_bootstrap([1, -1] * 20)
    assert mean == 0 and lo < 0 < hi                                      # no effect
    assert analysis.paired_bootstrap([]) == (None, None, None)


def test_compare_counts_and_directions():
    rows = []
    for i in range(10):
        rows.append({"system": "leap", "id": i, "recall": 1.0, "redundancy": 0.0, "path_length": 3})
        rows.append({"system": "hybrid", "id": i, "recall": 0.5 if i < 6 else 1.0,
                     "redundancy": 0.2, "path_length": 5})
    r = analysis.compare(rows, "leap", "hybrid", "recall")
    assert (r["a_better"], r["ties"], r["b_better"]) == (6, 4, 0)
    assert r["ci_excludes_zero"] and r["mean_diff"] == pytest.approx(0.3)
    red = analysis.compare(rows, "leap", "hybrid", "redundancy")
    assert red["a_better"] == 10                                         # lower is better
    pl = analysis.compare(rows, "leap", "hybrid", "path_length")
    assert pl["a_better"] is None                                        # neutral metric


def test_wilcoxon_needs_enough_pairs():
    assert analysis.wilcoxon_p([0.1, 0.2]) is None
    p = analysis.wilcoxon_p([0.1 * (i + 1) for i in range(12)])
    assert p is None or 0 <= p < 0.05


# ---------------------------------------------------------------- end to end

@pytest.fixture
def retr_fake(slide_index):
    return Retriever(slide_index, verbose=False, embedder=HashEmbedder(),
                     reranker=FakeCrossEncoder())


def test_run_evaluation_and_analysis(retr_fake, fixture_root, tmp_path, fake_llm):
    qs = fixture_root / "questions.json"
    d1, table, rows = ev.run_evaluation(qs, retriever=retr_fake, out=tmp_path, name="x",
                                        llm_fn=fake_llm, judge_fn=lambda p: "0.5",
                                        verbose=False, k=4)
    d2, _, _ = ev.run_evaluation(qs, retriever=retr_fake, out=tmp_path, name="x",
                                 no_generate=True, verbose=False, k=4)
    assert d1 != d2                                                       # no collision
    cfg = json.loads((d1 / "run_config.json").read_text())
    assert cfg["rerank_applied_rate"] == 1.0 and cfg["reranker"]
    md = analysis.analyse(d1, n_boot=500)
    assert (d1 / "analysis.md").exists() and (d1 / "significance.csv").exists()
    assert "leap vs hybrid" in md and "hash" in md and "WARNING" in md


def test_failed_reranker_is_not_reported_as_used(slide_index, fixture_root, tmp_path):
    from conftest import BrokenCrossEncoder
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder(),
                  reranker=BrokenCrossEncoder())
    d, _, _ = ev.run_evaluation(fixture_root / "questions.json", retriever=r, out=tmp_path,
                                no_generate=True, verbose=False)
    cfg = json.loads((d / "run_config.json").read_text())
    assert cfg["rerank_applied_rate"] == 0.0 and cfg["reranker"] is None


def test_tune_grid_returns_best_and_caches_retrieval(retr_fake, fixture_root):
    qs = ev.load_questions(fixture_root / "questions.json")
    grid = {"w_concept": [0.0, 0.35], "min_relevance": [0.5, 0.9]}
    underlying = {"n": 0}
    real = retr_fake.retrieve

    def counting(*a, **k):
        underlying["n"] += 1
        return real(*a, **k)
    retr_fake.retrieve = counting
    best, rows = rx.tune(qs, retr_fake, k=4, grid=grid, verbose=False)
    assert len(rows) == 4 and best in rows
    assert best["objective"] == max(r["objective"] for r in rows)
    # 4 configurations, but candidate retrieval runs once per question
    assert underlying["n"] == len(qs)


def test_tune_refuses_test_split(tmp_path):
    f = tmp_path / "test.json"
    f.write_text(json.dumps({"questions": [{"id": 1, "question": "q", "type": "factual"}]}))
    r = subprocess.run([sys.executable, str(ROOT / "run_experiment.py"), "tune",
                        "--questions", str(f)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "refusing to tune" in r.stderr


def test_verify_setup_quick_runs(tmp_path):
    out = tmp_path / "check.json"
    subprocess.run([sys.executable, str(ROOT / "verify_setup.py"), "--quick", "--json",
                    str(out)], capture_output=True, text=True, cwd=ROOT, timeout=120)
    checks = {c["check"]: c["status"] for c in json.loads(out.read_text())}
    assert checks["python"] == "PASS" and checks["models"] == "SKIP"
    assert "import faiss" in checks


def test_comparison_grid_with_a_working_reranker_is_not_flagged(retr_fake, fixture_root, tmp_path, capsys):
    # found in a real run: the grid's "hybrid" is the variant WITHOUT reranking on purpose,
    # which used to trigger "the cross-encoder never loaded" although it had loaded
    d, _, _ = ev.run_evaluation(fixture_root / "questions.json", retriever=retr_fake, out=tmp_path,
                                name="ablation", compare=True, no_generate=True, verbose=True, k=4)
    cfg = json.loads((d / "run_config.json").read_text())
    assert cfg["rerank_applied_rate"] == 1.0 and cfg["reranker"]
    assert "never loaded" not in capsys.readouterr().out


def test_rate_limited_answers_are_unknown_not_wrong(retr_fake, fixture_root, tmp_path, capsys):
    # found in a real run: Groq's daily limit made every LEAP answer fail, and the failed
    # calls on unanswerable questions were scored as "did not refuse"
    def rate_limited(system, user, *a, **k):
        raise RuntimeError("All LLM backends failed. groq: Error code: 429 rate_limit_exceeded")
    d, table, rows = ev.run_evaluation(fixture_root / "questions.json", retriever=retr_fake,
                                       out=tmp_path, systems=("leap",), llm_fn=rate_limited,
                                       judge_fn=lambda p: "0.5", verbose=True, k=4)
    failed = [r for r in rows if r["status"] == "error"]
    assert failed and all(r.get("correct_refusal") is None and r.get("false_refusal") is None
                          for r in failed)
    assert table["leap"]["llm_errors"] == len(failed)
    assert "model calls failed" in capsys.readouterr().out


def _run(retr, qs, tmp, systems, fake_llm, **kw):
    d, _, _ = ev.run_evaluation(qs, retriever=retr, out=tmp, systems=systems, name="systems",
                                llm_fn=fake_llm, judge_fn=lambda p: "0.5", verbose=False, **kw)
    return d


def test_runs_made_on_different_days_merge_into_one_fair_comparison(retr_fake, fixture_root,
                                                                     tmp_path, fake_llm):
    qs = fixture_root / "questions.json"
    leap = _run(retr_fake, qs, tmp_path, ("leap",), fake_llm, k=4)          # day 1
    others = _run(retr_fake, qs, tmp_path, ("dense", "hybrid"), fake_llm, k=4)  # day 2
    merged, table = ev.merge_runs([leap, others], out=tmp_path)
    assert set(table) == {"leap", "dense", "hybrid"}
    md = analysis.analyse(merged, n_boot=300)
    assert "leap vs hybrid" in md
    with pytest.raises(ValueError, match="more than one run"):
        ev.merge_runs([leap, leap], out=tmp_path)


def test_runs_with_different_settings_are_not_merged(retr_fake, fixture_root, tmp_path, fake_llm):
    qs = fixture_root / "questions.json"
    a = _run(retr_fake, qs, tmp_path, ("leap",), fake_llm, k=4)
    b = _run(retr_fake, qs, tmp_path, ("hybrid",), fake_llm, k=3)
    with pytest.raises(ValueError, match="different settings.*k:"):
        ev.merge_runs([a, b], out=tmp_path)


def test_fullwidth_citations_are_read():
    # found in a real run: gpt-oss cites as 【1】, which the evaluator did not count
    import llm
    assert llm.cited_numbers("Keys identify rows 【1】 and 【2, 3】; also [4] and [^5].") == [1, 2, 3, 4, 5]
    assert llm.normalize_citations("rows 【1】.") == "rows [1]."


def test_rescore_recovers_citations_from_saved_answers(retr_fake, fixture_root, tmp_path, fake_llm):
    qs = fixture_root / "questions.json"
    d = _run(retr_fake, qs, tmp_path, ("leap",), fake_llm, k=4)
    rows = json.loads((d / "raw.json").read_text())
    answered = [r for r in rows if r["status"] == "answered" and r.get("type") != "absent"]
    assert answered
    for r in answered:                                   # as saved by the old reader
        r["answer"] = "A deadlock is a permanent wait 【1】."
        r["explanation"] = ""
        r["citation_precision"] = None
    (d / "raw.json").write_text(json.dumps(rows))
    index = retr_fake.dir
    out, table, changed = ev.rescore_citations(d, qs, index)
    re_rows = json.loads((out / "raw.json").read_text())
    scored = [r for r in re_rows if r.get("citation_precision") is not None]
    assert changed >= 1 and scored and all(r["n_citations"] == 1 for r in scored)
    assert table["leap"]["citation_precision"] is not None
    assert (out / "summary.md").exists()
