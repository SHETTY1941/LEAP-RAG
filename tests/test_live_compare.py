"""Live per-question comparison of Dense, BM25, Hybrid and LEAP-RAG."""

import pytest

import live_compare
import pipeline
from conftest import FakeCrossEncoder
from embedders import HashEmbedder
from retrieval import Retriever


@pytest.fixture
def retr(slide_index):
    return Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())


def test_all_four_methods_measured_the_same_way(retr):
    q = "Explain circular wait with an example"
    resp = pipeline.answer_question(retr, q, method="leap", stream=True)
    out = live_compare.compare_methods(retr, q, resp["_evidence_raw"])
    assert set(out["methods"]) == {"dense", "bm25", "hybrid", "leap"}
    for name, m in out["methods"].items():
        mt = m["metrics"]
        assert 0 <= mt["relevance"] <= 1 and 0 <= mt["best_relevance"] <= 1
        assert 0 <= mt["relevant_passages"] <= mt["passages"] == len(m["passages"])
        assert mt["coverage"] is None or 0 <= mt["coverage"] <= 1
        assert all(p["time_label"] for p in m["passages"])
    lp = out["methods"]["leap"]["metrics"]["learning_path"]
    assert lp["main"] >= 1                                     # LEAP's path has a main explanation
    assert "learning_path" not in out["methods"]["hybrid"]["metrics"]
    assert out["scored_by"] and "favours those two" in out["caveat"]
    best = max(m["metrics"]["best_relevance"] for m in out["methods"].values())
    assert best == 1.0                                         # relative: the best passage found = 1
    assert out["evidence_strength"]["label"] in ("strong", "moderate", "weak")


def test_low_absolute_scores_still_separate_the_methods(retr, monkeypatch):
    # found on a real lecture: the cross-encoder's absolute scores were all very low (about -4),
    # so a probability scale showed 0.01 for every method; the relative scale still compares them
    q = "Explain circular wait with an example"
    resp = pipeline.answer_question(retr, q, method="leap", stream=True)
    real = retr.rerank_scores
    monkeypatch.setattr(retr, "rerank_scores", lambda query, hits, *a, **k: [x - 8.0 for x in real(query, hits)])
    out = live_compare.compare_methods(retr, q, resp["_evidence_raw"])
    rel = [m["metrics"]["relevance"] for m in out["methods"].values()]
    assert max(m["metrics"]["best_relevance"] for m in out["methods"].values()) == 1.0
    assert all(r is not None and r > 0.05 for r in rel)       # not all ~0
    assert out["evidence_strength"]["label"] == "weak"


def test_without_a_reranker_relevance_is_left_empty(slide_index):
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder())
    r._load_reranker = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model"))
    out = live_compare.compare_methods(r, "What is a deadlock?", [])
    assert out["methods"]["dense"]["metrics"]["relevance"] is None and out["scored_by"] is None


def test_every_number_can_be_recomputed_from_what_is_shown(retr):
    # the panel shows raw scores and settings so a reviewer can check the values by hand
    q = "Explain circular wait with an example"
    resp = pipeline.answer_question(retr, q, method="leap", stream=True)
    steps = {s["chunk_id"]: s.get("components") or {} for s in resp["evidence_path"]["steps"]}
    out = live_compare.compare_methods(retr, q, resp["_evidence_raw"], leap_steps=steps)
    st = out["settings"]
    assert st["rrf_k"] == 60 and st["bm25_k1"] == 1.5 and st["leap"]["w_con"] == 0.35
    for name, m in out["methods"].items():
        for p in m["passages"]:                                  # relative relevance from the raw score
            want = min(1, max(0, (p["logit"] - (st["top_logit"] - st["ce_span"])) / st["ce_span"]))
            assert abs(p["relevance"] - want) < 0.002
        rel = [p["relevance"] for p in m["passages"]]
        assert abs(m["metrics"]["relevance"] - sum(rel) / len(rel)) < 0.002
    assert all(p["cosine"] is not None for p in out["methods"]["dense"]["passages"])
    assert all(p["bm25"] is not None for p in out["methods"]["bm25"]["passages"])
    assert all(p["rrf"] is not None for p in out["methods"]["hybrid"]["passages"])
    lw = st["leap"]
    for p in out["methods"]["leap"]["passages"]:                 # LEAP's gain from its four scores
        c = p["components"]
        g = lw["w_rel"] * c["r"] + lw["w_con"] * c["C"] + lw["w_tmp"] * c["T"] - lw["w_red"] * c["R"]
        assert abs(c["g"] - g) < 0.002
