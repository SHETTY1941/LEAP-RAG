"""Head-to-head answer comparison (blind judge, both orders) and blind rating sheets."""

import csv
import json

import pytest

import compare_answers as ca
import stage9_evaluate as ev
from conftest import FakeCrossEncoder
from embedders import HashEmbedder
from retrieval import Retriever


@pytest.fixture
def retr_fake(slide_index):
    return Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())


def _run_with_answers(retr_fake, fixture_root, tmp_path, fake_llm):
    d, _, _ = ev.run_evaluation(fixture_root / "questions.json", retriever=retr_fake, out=tmp_path,
                                systems=("leap", "hybrid"), name="systems", llm_fn=fake_llm,
                                judge_fn=lambda p: "0.5", verbose=False, k=4)
    rows = json.loads((d / "raw.json").read_text())
    for r in rows:                                  # mark each system's answers
        if r["status"] == "answered":
            r["answer"] = ("LEAPMARK explains it step by step" if r["system"] == "leap"
                           else "HYBRIDMARK short answer")
            r["explanation"] = ""
    (d / "raw.json").write_text(json.dumps(rows))
    return d


def _judge_preferring(marker):
    def judge(user):
        a = user.split("Answer A:")[1].split("Answer B:")[0]
        return json.dumps({"winner": "A" if marker in a else "B", "reason": "x"})
    return judge


def test_consistent_preference_counts_as_wins(retr_fake, fixture_root, tmp_path, fake_llm):
    d = _run_with_answers(retr_fake, fixture_root, tmp_path, fake_llm)
    s, out = ca.pairwise(d, fixture_root / "questions.json", judge_fn=_judge_preferring("LEAPMARK"),
                         verbose=False)
    assert s["n"] > 0 and s["wins"] == s["n"] and s["losses"] == 0
    assert (out / "SUMMARY.md").exists() and (out / "per_question.csv").exists()


def test_position_bias_becomes_ties(retr_fake, fixture_root, tmp_path, fake_llm):
    d = _run_with_answers(retr_fake, fixture_root, tmp_path, fake_llm)
    always_first = lambda user: json.dumps({"winner": "A", "reason": "first"})
    s, _ = ca.pairwise(d, fixture_root / "questions.json", judge_fn=always_first, verbose=False)
    assert s["ties"] == s["n"] and s["wins"] == s["losses"] == 0


def test_failed_judge_calls_are_left_out(retr_fake, fixture_root, tmp_path, fake_llm):
    d = _run_with_answers(retr_fake, fixture_root, tmp_path, fake_llm)
    def broken(user):
        raise RuntimeError("429 rate limit")
    s, _ = ca.pairwise(d, fixture_root / "questions.json", judge_fn=broken, verbose=False)
    assert s["n"] == 0 and s["judge_errors"] > 0


def test_blind_sheet_hides_systems_and_scores_back(retr_fake, fixture_root, tmp_path, fake_llm):
    d = _run_with_answers(retr_fake, fixture_root, tmp_path, fake_llm)
    out, n = ca.blind_sheet(d, fixture_root / "questions.json")
    sheet = (out / "rating_sheet.csv").read_text()
    assert n > 0 and "leap" not in sheet.lower().replace("leapmark", "")   # no system names
    key = {k["pair"]: k for k in json.loads((out / "KEY_do_not_share.json").read_text())}
    rows = list(csv.DictReader(open(out / "rating_sheet.csv", encoding="utf-8")))
    for r in rows:                                   # a rater who prefers the LEAP answers
        r["better (1, 2 or same)"] = "1" if key[int(r["pair"])]["answer_1"] == "leap" else "2"
    filled = out / "ratings_alice.csv"
    with open(filled, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = ca.blind_score([filled])
    assert s["raters"] == 1 and s["counts"]["leap"] == n and s["counts"]["hybrid"] == 0


def test_sign_test():
    assert ca.sign_test(10, 0) < 0.01 and ca.sign_test(3, 3) == 1.0 and ca.sign_test(0, 0) == 1.0
