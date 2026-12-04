"""Context assembly, links, grounded answering, insufficient evidence, LLM backend, evaluation."""

import json

import pytest

import config
import llm
import pipeline
import stage9_evaluate as ev


# ---------------------------------------------------------------- links

@pytest.mark.parametrize("url,expected", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"),
    ("https://youtu.be/dQw4w9WgXcQ?t=5", "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1&t=9s",
     "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"),
    ("https://example.org/lecture?id=3", "https://example.org/lecture?id=3&t=125s"),
    ("lectures/local.mp4", None),
    (None, None),
])
def test_timestamp_url(url, expected):
    assert pipeline.timestamp_url(url, 125.9) == expected


# ---------------------------------------------------------------- context

def _ev(n, start, words=10, vid="v", slide=None, role=None):
    return {"chunk_id": f"c{n}", "video_id": vid, "start": start, "end": start + 9,
            "text": " ".join(f"w{n}" for _ in range(words)), "slide_id": slide, "role": role}


def test_context_preserves_order_and_traceability():
    evidence = [_ev(1, 300, slide=4, role="prerequisite"), _ev(2, 60, role="core")]
    prompt, n, used = pipeline.assemble_context("q?", evidence, 500, show_roles=True)
    assert prompt.index("[1] v (05:00 - 05:09) | slide 4 | role: prerequisite") < prompt.index("[2] v (01:00")
    assert n == 2 and used == 20 and prompt.endswith("Student's question: q?")


def test_context_respects_word_budget():
    evidence = [_ev(i, i * 10, words=100) for i in range(5)]
    prompt, n, used = pipeline.assemble_context("q", evidence, 250)
    assert used <= 250 and n == 3                       # third block truncated
    assert prompt.count("...") == 1


# ---------------------------------------------------------------- end to end

@pytest.mark.parametrize("method", ["dense", "hybrid", "leap"])
def test_answer_question_all_methods(retr_ce, fake_llm, method):
    r = pipeline.answer_question(retr_ce, "What is a deadlock?", method=method, k=4,
                                 llm_fn=fake_llm, word_budget=900)
    assert r["status"] == "answered"
    assert r["answer"].startswith("A deadlock is")
    assert r["explanation"].startswith("Each process")
    assert 1 <= len(r["evidence"]) <= 4
    e = r["evidence"][0]
    for key in ("chunk_id", "start", "end", "time_label", "slide_id", "video_url", "role", "reasons"):
        assert key in e
    md = r["metadata"]
    assert md["method"] == method and md["context_words"] <= 900
    assert md["cited"] == [1, 2] and md["invalid_citations"] == []
    assert r["evidence"][0]["cited"] is True
    assert (r["evidence_path"] is not None) == (method == "leap")
    assert fake_llm.calls[-1][1] == (method == "leap")       # path-aware prompt only for LEAP
    json.dumps(r)                                           # response is serialisable


def test_youtube_link_and_slide_on_evidence(retr_ce, fake_llm):
    r = pipeline.answer_question(retr_ce, "Explain circular wait with an example.", "leap",
                                 k=4, llm_fn=fake_llm)
    dl = [e for e in r["evidence"] if e["video_id"] == "synthetic_os_deadlock"]
    assert dl and all(e["video_url"].startswith("https://www.youtube.com/watch?v=AAAAAAAAAAA&t=")
                      for e in dl)
    assert all(e["slide_id"] is not None for e in dl)
    assert all(e["video_url"].endswith(f"t={int(e['start'])}s") for e in dl)


def test_paging_lecture_has_no_url_so_no_link(retr_ce, fake_llm):
    r = pipeline.answer_question(retr_ce, "What does the page table do?", "leap", k=3,
                                 llm_fn=fake_llm, video_ids=["synthetic_os_paging"])
    assert r["evidence"] and all(e["video_url"] is None for e in r["evidence"])


def test_insufficient_evidence_refuses_without_calling_llm(retr_ce, fake_llm):
    r = pipeline.answer_question(retr_ce, "How does the round robin scheduler pick a quantum?",
                                 "leap", llm_fn=fake_llm)
    assert r["status"] == "insufficient_evidence"
    assert r["answer"] == llm.REFUSAL and "threshold" in r["explanation"]
    assert fake_llm.calls == []


def test_llm_refusal_is_reported_as_insufficient(retr_ce):
    r = pipeline.answer_question(retr_ce, "What is a deadlock?", "hybrid",
                                 llm_fn=lambda p, e: "That wasn’t covered in the indexed lectures.")
    assert r["status"] == "insufficient_evidence"


def test_invalid_citations_are_flagged(retr_ce):
    r = pipeline.answer_question(retr_ce, "What is a deadlock?", "hybrid", k=2,
                                 llm_fn=lambda p, e: "Answer: it is X [1][7].\nExplanation: see [9].")
    assert r["metadata"]["invalid_citations"] == [7, 9]
    assert r["metadata"]["cited"] == [1]


def test_generation_error_is_explicit(retr_ce):
    def boom(p, e):
        raise RuntimeError("Both backends failed")
    r = pipeline.answer_question(retr_ce, "What is a deadlock?", "leap", llm_fn=boom)
    assert r["status"] == "error" and "Both backends failed" in r["explanation"]
    assert r["evidence"]                                     # evidence still shown


def test_retrieval_only_mode(retr, fake_llm):
    r = pipeline.answer_question(retr, "What is a deadlock?", "leap", generate=False,
                                 rerank=False, llm_fn=fake_llm)
    assert r["status"] == "retrieval_only" and fake_llm.calls == []


def test_empty_question_rejected(retr):
    with pytest.raises(ValueError):
        pipeline.answer_question(retr, "   ")


def test_leap_and_baselines_share_budget(retr_ce, fake_llm):
    for m in ("dense", "hybrid", "leap"):
        r = pipeline.answer_question(retr_ce, "What is a deadlock?", m, k=5,
                                     word_budget=200, llm_fn=fake_llm)
        assert r["metadata"]["context_words"] <= 200


# ---------------------------------------------------------------- llm module

def test_split_answer_and_refusal_detection():
    assert llm.split_answer("**Answer:** yes [1]\n**Explanation:** because [2]") == ("yes [1]", "because [2]")
    assert llm.split_answer("no labels at all") == ("no labels at all", "")
    assert llm.is_refusal("That wasn’t covered in the indexed lectures.")
    assert not llm.is_refusal("Deadlock was covered at 02:00 [1].")
    assert llm.cited_numbers("x [1] y [2, 3] z [4-5] [1]") == [1, 2, 3, 4, 5]


class _Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._p, self.headers = status, payload, headers or {}
        self.text = json.dumps(payload) if payload else "error body"

    def json(self):
        return self._p


def test_openai_backend_success_and_retry(monkeypatch):
    import requests
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-123")
    calls = []
    responses = [_Resp(429, headers={"Retry-After": "0"}),
                 _Resp(200, {"choices": [{"message": {"content": "Answer: ok"}}]})]

    def post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        return responses.pop(0)
    monkeypatch.setattr(requests, "post", post)
    assert llm._openai("sys", "user", "my-model") == "Answer: ok"
    assert calls[0][0] == "https://llm.example/v1/chat/completions"
    assert calls[0][1]["model"] == "my-model" and len(calls) == 2
    assert calls[0][2]["Authorization"] == "Bearer sk-secret-123"


def test_openai_backend_errors_do_not_leak_key(monkeypatch):
    import requests
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-123")
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(401))
    with pytest.raises(RuntimeError) as e:
        llm._openai("s", "u", "m")
    assert "LLM_API_KEY" in str(e.value) and "sk-secret-123" not in str(e.value)


def test_openai_backend_requires_configuration(monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        llm._openai("s", "u", "m")


def test_auto_reports_every_backend_failure(monkeypatch):
    def fail(name):
        def f(*a):
            raise RuntimeError(f"{name} down")
        return f
    monkeypatch.setattr(llm, "auto_order", lambda: ["openai", "ollama"])
    monkeypatch.setitem(llm.BACKENDS, "openai", fail("openai"))
    monkeypatch.setitem(llm.BACKENDS, "ollama", fail("ollama"))
    with pytest.raises(RuntimeError) as e:
        llm.answer("p", backend="auto")
    assert "openai down" in str(e.value) and "ollama down" in str(e.value)


# ---------------------------------------------------------------- evaluation

def test_rank_metrics_by_hand():
    assert ev.precision_at_k([True, False, True, False]) == 0.5
    assert ev.mrr([False, False, True]) == pytest.approx(1 / 3)
    # one relevant at rank 2, two relevant exist: DCG = 1/log2(3), IDCG = 1 + 1/log2(3)
    assert ev.ndcg_at_k([False, True, False], 2, 3) == pytest.approx(0.6309 / 1.6309, abs=1e-3)
    assert ev.ndcg_at_k([], 0, 3) == 0.0


def test_recall_and_coverage_by_hand():
    q = {"video_id": "v"}
    spans = [(0, 10), (100, 110)]
    segs = [{"video_id": "v", "start": 5, "end": 20}, {"video_id": "x", "start": 100, "end": 110}]
    assert ev.recall_at_k(segs, q, spans) == 0.5                 # other lecture doesn't count
    assert ev.evidence_coverage(segs, q, spans) == pytest.approx(5 / 20)


def test_path_metrics_by_hand():
    a = {"video_id": "v", "start": 50, "end": 60, "text": "A deadlock is a permanent wait among processes here."}
    b = {"video_id": "v", "start": 10, "end": 20, "text": "A deadlock is a permanent wait among processes here."}
    assert ev.temporal_coherence([a, b]) == 0.0 and ev.temporal_coherence([b, a]) == 1.0
    assert ev.redundancy([a, b]) == pytest.approx(0.5)            # 2nd of 2 fully repeats


def test_evaluation_run_writes_reproducible_outputs(slide_index, fixture_root, tmp_path, fake_llm):
    from conftest import FakeCrossEncoder
    from embedders import HashEmbedder
    from retrieval import Retriever
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())
    qs = json.loads((fixture_root / "questions.json").read_text())["questions"]
    judge = ev.Judge(fn=lambda prompt: "0.75")
    table, rows = {}, []
    for system in ("dense", "hybrid", "leap"):
        rr = ev.evaluate(qs, r, method=system, k=4, judge=judge, llm_fn=fake_llm, verbose=False)
        for x in rr:
            x["system"] = system
        table[system] = ev.summarise(rr)
        rows += rr
    s = table["leap"]
    assert s["n_questions"] == len(qs)
    assert 0 <= s["precision"] <= 1 and 0 <= s["ndcg"] <= 1
    assert s["temporal_coherence"] == 1.0                        # by construction (documented)
    assert s["faithfulness"] == 0.75 and s["correct_refusal_rate"] is not None
    md = ev.write_outputs(table, rows, tmp_path, {
        "timestamp": "t", "index": "i", "embed_model": "hash", "k": 4, "word_budget": 900})
    for f in ("summary.md", "summary.csv", "summary.json", "per_question.csv", "raw.json",
              "run_config.json"):
        assert (tmp_path / f).exists()
    assert "| leap |" in md


def test_judge_failures_are_counted_not_fatal():
    def bad(prompt):
        raise RuntimeError("no key")
    j = ev.Judge(fn=bad)
    assert j.faithfulness("a", [{"text": "x"}]) is None and j.errors == 1
