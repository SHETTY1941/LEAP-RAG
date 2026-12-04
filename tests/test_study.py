"""Study mode: the lecturer's full explanation, learn-first and comes-next, with timestamps."""

import json

import pytest

import study
from leap_path import defined_terms


def _ids(items):
    return [x["chunk_id"][-4:] for x in items]


def test_defined_terms():
    assert defined_terms("A resource is anything a process needs.") == {"resource"}
    assert "banker algorithm" in defined_terms("The banker's algorithm is a deadlock avoidance algorithm.")
    assert defined_terms("Each process waits for the other, so we have circular wait.") == set()


def test_prerequisite_chain_for_circular_wait(retr_ce):
    r = study.study(retr_ce, "Explain circular wait with an example.", generate=False)
    assert r["status"] == "found"
    p = r["passage"]
    assert p["chunk_ids"][0].endswith("0003") and p["chunk_ids"][-1].endswith("0004")   # conditions + example
    assert _ids(r["learn_first"]) == ["0001", "0002"]          # resource -> deadlock, in lecture order
    assert all(x["end"] <= p["start"] for x in r["learn_first"])
    assert all(x["start"] >= p["end"] for x in r["comes_next"])


def test_first_taught_explanation_preferred_over_recap(retr_ce):
    r = study.study(retr_ce, "What is a deadlock?", generate=False)
    assert r["passage"]["chunk_ids"][0].endswith("0002")       # 01:50 definition, not the 04:40 recap
    assert _ids(r["learn_first"]) == ["0001"]                  # where 'resource' is defined
    assert r["learn_first"][0]["terms"][0] == "resource"
    assert "0005" in _ids(r["comes_next"])                     # the recap comes later


def test_passage_is_contiguous_bounded_and_traceable(retr_ce):
    r = study.study(retr_ce, "What is a deadlock?", generate=False, max_passage=2)
    p = r["passage"]
    order = [c["chunk_id"] for c in retr_ce.chunks if c["video_id"] == p["video_id"]]
    pos = [order.index(c) for c in p["chunk_ids"]]
    assert len(pos) <= 2 and pos == list(range(pos[0], pos[0] + len(pos)))
    assert p["video_url"].startswith("https://www.youtube.com/watch?v=AAAAAAAAAAA&t=")
    assert p["anchor_chunk_id"] in p["chunk_ids"] and p["slide_ids"]


def test_not_covered_does_not_call_llm(retr_ce):
    def boom(system, user):
        raise AssertionError("LLM must not be called")
    r = study.study(retr_ce, "How does round robin scheduling choose a quantum?", llm_fn=boom)
    assert r["status"] == "not_covered" and r["closest"] and "threshold" in r["metadata"]["reason"]


def test_llm_titles_and_summary(retr_ce):
    seen = {}

    def fake(system, user):
        seen["prompt"] = user
        return "Here you go:\n" + json.dumps({"summary": ["Circular wait is a cycle of waiting processes."],
                                              "learn_first": ["What a resource is", "Deadlock definition"],
                                              "comes_next": []})
    r = study.study(retr_ce, "Explain circular wait with an example.", llm_fn=fake)
    assert r["summary"] == ["Circular wait is a cycle of waiting processes."]
    assert [x["title"] for x in r["learn_first"]] == ["What a resource is", "Deadlock definition"]
    assert "THE LECTURER'S EXPLANATION (02:50 - 04:39)" in seen["prompt"]


def test_llm_failure_keeps_the_structure(retr_ce):
    def broken(system, user):
        raise RuntimeError("groq down")
    r = study.study(retr_ce, "Explain circular wait with an example.", llm_fn=broken)
    assert r["status"] == "found" and r["summary"] == []
    assert all(x["title"] for x in r["learn_first"])           # fallback titles from terms
    assert "groq down" in r["metadata"]["llm_error"]


def test_lecture_filter(retr_ce):
    r = study.study(retr_ce, "What is a TLB hit?", video_ids=["synthetic_os_paging"], generate=False)
    assert r["passage"]["video_id"] == "synthetic_os_paging"
    assert r["learn_first"] and r["learn_first"][0]["terms"][0] == "page table"


def test_empty_question(retr_ce):
    with pytest.raises(ValueError):
        study.study(retr_ce, "  ")


def test_anchor_at_a_known_moment(retr_ce):
    """A topic from the lecture's topic list: start the explanation at its time, even if search misses."""
    r = study.study(retr_ce, "so for me tomorrow imp topics lets learn them", generate=False,
                    anchor_at=("synthetic_os_deadlock", 330))      # banker's algorithm at 05:30
    assert r["status"] == "found"
    assert r["passage"]["chunk_ids"][0].endswith("0006") or "0006" in "".join(r["passage"]["chunk_ids"])
    assert all(x["end"] <= r["passage"]["start"] for x in r["learn_first"])
