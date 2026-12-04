"""Drafting evaluation questions from a lecture (LLM mocked)."""

import json

import make_questions as mq
import stage9_evaluate as ev


def fake_llm(prompt):
    if "BOTH excerpts" in prompt:
        return json.dumps({"question": "How do the two parts relate?", "answer": "They connect."})
    if "does NOT cover" in prompt:
        return "```json\n" + json.dumps({"questions": ["What is virtual memory thrashing?",
                                                       "How does RAID 5 work?"]}) + "\n```"
    if "Thank you." in prompt and len(prompt) < 400:
        return json.dumps({"question": None})
    return "Sure: " + json.dumps({"question": "What does the lecturer say here?", "answer": "Something."})


def test_draft_types_gold_spans_and_format(retr, tmp_path):
    qs = mq.draft_questions(retr, "synthetic_os_deadlock", n_factual=5, n_multihop=3, n_absent=2,
                            llm_fn=fake_llm, verbose=False)
    types = [q["type"] for q in qs]
    assert types.count("factual") == 5 and types.count("multihop") == 3 and types.count("absent") == 2
    chunks = {c["chunk_id"]: c for c in retr.chunks}
    for q in qs:
        assert q["_review"] and q["id"].startswith("q")
        if q["type"] == "factual":
            cid = q["_source"].split()[-1]
            assert (q["gold_start"], q["gold_end"]) == (chunks[cid]["start"], chunks[cid]["end"])
        if q["type"] == "multihop":
            a, b = q["gold_spans"]
            order = [c["start"] for c in retr.chunks if c["video_id"] == "synthetic_os_deadlock"]
            assert order.index(b[0]) - order.index(a[0]) >= 2      # genuinely separate parts
        if q["type"] == "absent":
            assert q["gold_start"] is None and ev.gold_spans(q) == []
    f = tmp_path / "q.json"
    mq.write_questions(qs, f, "index_slide")
    loaded = ev.load_questions(f)                                  # usable by the evaluator as-is
    assert len(loaded) == len(qs) and "REVIEW" in json.loads(f.read_text())["_readme"][0]


def test_factual_questions_spread_over_lecture(retr):
    qs = mq.draft_questions(retr, "synthetic_os_deadlock", n_factual=3, n_multihop=0, n_absent=0,
                            llm_fn=fake_llm, verbose=False)
    starts = [q["gold_start"] for q in qs]
    assert starts == sorted(starts) and starts[0] < 120 and starts[-1] > 300


def test_model_errors_are_skipped_not_fatal(retr):
    calls = {"n": 0}

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] % 2:
            raise RuntimeError("rate limited")
        return fake_llm(prompt)
    qs = mq.draft_questions(retr, "synthetic_os_deadlock", n_factual=4, n_multihop=2, n_absent=2,
                            llm_fn=flaky, verbose=False)
    assert 0 < len(qs) < 8


def test_unknown_lecture(retr):
    import pytest
    with pytest.raises(ValueError, match="no chunks"):
        mq.draft_questions(retr, "nope", llm_fn=fake_llm, verbose=False)
