"""LEAP-RAG evidence path construction."""

from config import LeapConfig
from leap_path import (build_evidence_path, chunk_role, concept_terms,
                       sentence_coverage)


def _cands(retr, q, n=20, rerank=False):
    hits, _ = retr.retrieve(q, mode="hybrid", candidates=n, rerank=rerank)
    return hits


def _by_id(retr, suffix):
    return next(i for i, c in enumerate(retr.chunks) if c["chunk_id"].endswith(suffix))


# ---------------------------------------------------------------- building blocks

def test_concept_terms_drop_stopwords_and_singularise():
    t = concept_terms("The processes are waiting for resources in a circular wait")
    assert {"process", "resource", "circular wait", "circular"} <= t
    assert "the" not in t and "are" not in t


def test_roles():
    assert chunk_role("For example, consider two processes") == "example"
    assert chunk_role("A deadlock is a situation where processes wait") == "definition"
    assert chunk_role("The algorithm checks the matrix") == "explanation"


def test_sentence_coverage_detects_recaps():
    original = "A deadlock is a permanent wait among processes. It needs four conditions."
    recap = "To repeat, a deadlock is a permanent wait among processes. Learn this."
    assert sentence_coverage(recap, [original]) > 0.5
    assert sentence_coverage("Paging uses fixed size frames for memory.", [original]) == 0.0


# ---------------------------------------------------------------- the algorithm

def test_empty_candidates_give_empty_path(retr):
    path = build_evidence_path("anything", [], retr)
    assert path.steps == [] and path.stats["pool"] == 0


def test_anchor_is_most_relevant_and_marked_core(retr):
    cands = _cands(retr, "Explain circular wait with an example.")
    path = build_evidence_path("Explain circular wait with an example.", cands, retr)
    anchor = next(s for s in path.steps if s.pick_order == 1)
    assert anchor.role == "core" and anchor.relevance == 1.0
    assert "anchor" in anchor.reasons[0]


def test_path_is_in_lecture_order(retr):
    q = "What steps does a process follow to use a resource, and why does that matter for deadlock?"
    path = build_evidence_path(q, _cands(retr, q), retr)
    starts = [s.chunk["start"] for s in path.steps if s.chunk["video_id"] == path.steps[0].chunk["video_id"]]
    assert starts == sorted(starts) and len(path.steps) >= 3


def test_prerequisite_is_included_before_the_example(retr):
    q = "Explain circular wait with an example."
    path = build_evidence_path(q, _cands(retr, q), retr)
    roles = [s.role for s in path.steps]
    ids = [s.chunk["chunk_id"] for s in path.steps]
    conditions = next(c["chunk_id"] for c in retr.chunks if "four conditions hold" in c["text"])
    assert conditions in ids and "prerequisite" in roles
    # the chunk that introduces 'circular wait' precedes the worked example
    example = next(s for s in path.steps if "For example" in s.chunk["text"])
    assert ids.index(conditions) < ids.index(example.chunk["chunk_id"])
    assert any("circular wait" in r for s in path.steps for r in s.reasons)


def test_prerequisite_expansion_adds_chunks_outside_candidates(retr):
    """Give the path ONLY the example chunk; it must pull in where the terms were introduced."""
    q = "Explain circular wait with an example."
    cands = _cands(retr, q)
    example = next(h for h in cands if "For example" in h["text"])
    path = build_evidence_path(q, [example], retr)
    origins = {s.origin for s in path.steps}
    assert path.stats["expanded_prerequisites"] + path.stats["expanded_neighbours"] > 0
    assert origins - {"retrieved"}
    assert all("expansion" in " ".join(s.reasons) for s in path.steps if s.origin != "retrieved")


def test_relevance_floor_stops_cross_topic_padding(retr):
    q = "What does the page table do?"
    path = build_evidence_path(q, _cands(retr, q), retr, LeapConfig(max_segments=5))
    assert {s.chunk["video_id"] for s in path.steps} == {"synthetic_os_paging"}
    assert len(path.steps) < 5            # does not pad to k like top-k does


def test_redundant_recap_is_rejected_when_near_duplicate(retr):
    """Feed the original definition and a pure copy of it; only one survives."""
    q = "What is a deadlock?"
    orig = _by_id(retr, "__0002")
    dup = dict(retr.chunks[orig])
    # simulate an exact re-recording: same text, later time, distinct id
    retr.chunks.append(dict(dup, chunk_id="dup", start=dup["start"] + 400, end=dup["end"] + 400))
    import numpy as np
    retr.vectors = np.vstack([retr.vectors, retr.vectors[orig]])
    v, _ = retr.position[orig]
    new_idx = len(retr.chunks) - 1
    retr.video_order[v].append(new_idx)
    retr.position[new_idx] = (v, len(retr.video_order[v]) - 1)
    cands = [dict(retr.chunks[orig], _idx=orig), dict(retr.chunks[new_idx], _idx=new_idx)]
    path = build_evidence_path(q, cands, retr)
    ids = [s.chunk["chunk_id"] for s in path.steps]
    assert ids.count("dup") + ids.count(retr.chunks[orig]["chunk_id"]) == 1
    assert path.rejected
    reason = path.rejected[0]["reason"]
    assert "duplicate" in reason or "repeat" in reason


def test_bounded_by_max_segments_and_word_budget(retr):
    q = "What is a deadlock?"
    cands = _cands(retr, q)
    assert len(build_evidence_path(q, cands, retr, LeapConfig(max_segments=2)).steps) <= 2
    small = build_evidence_path(q, cands, retr, LeapConfig(max_segments=5), word_budget=150)
    assert small.stats["words"] <= 150 or len(small.steps) == 1


def test_every_step_is_explained_and_scored(retr):
    q = "How does the banker's algorithm decide whether to grant a request?"
    path = build_evidence_path(q, _cands(retr, q), retr)
    for s in path.steps:
        assert s.reasons and s.role in {"core", "prerequisite", "example", "continuation", "supporting"}
        assert set(s.components) == {"relevance", "concept", "temporal", "redundancy"}
        assert s.chunk["start"] is not None and "slide_id" in s.chunk
    d = path.as_dict()
    assert d["steps"] and "edges" in d and d["relevance_source"] == "dense-cosine"


def test_uses_cross_encoder_relevance_when_reranked(retr_ce):
    q = "What is a safe state in the banker's algorithm?"
    cands = _cands(retr_ce, q, rerank=True)
    path = build_evidence_path(q, cands, retr_ce,
                               rerank_fn=lambda qq, cs: retr_ce.rerank_scores(qq, cs))
    assert path.relevance_source == "cross-encoder"
    assert "banker" in next(s for s in path.steps if s.role == "core").chunk["text"].lower()


def test_weights_are_configurable(retr):
    q = "Explain circular wait with an example."
    cands = _cands(retr, q)
    relevance_only = LeapConfig(w_concept=0, w_temporal=0, w_redundancy=0, min_relevance=0.0,
                                min_gain=-1, max_segments=4)
    path = build_evidence_path(q, cands, retr, relevance_only)
    picked = sorted(path.steps, key=lambda s: s.pick_order)
    rels = [s.relevance for s in picked]
    assert rels == sorted(rels, reverse=True)          # degenerates to relevance top-k


def test_small_filtered_pool_is_not_collapsed_by_minmax(retr):
    """Regression: with 2 candidates, min-max forced the 2nd to relevance 0."""
    q = "What does the page table do?"
    hits, _ = retr.retrieve(q, mode="hybrid", candidates=20, video_ids=["synthetic_os_paging"])
    assert len(hits) == 2
    path = build_evidence_path(q, hits, retr)
    assert len(path.steps) == 2
    assert all(s.relevance > 0 for s in path.steps)


def test_question_coverage_adds_the_part_for_an_uncovered_question_concept(slide_index):
    # 5th principle: every concept the question names should be covered by some step
    import config
    import pipeline
    from conftest import FakeCrossEncoder
    from embedders import HashEmbedder
    from retrieval import Retriever
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())
    q = "What is starvation and what is the banker's algorithm?"
    strict = dict(min_relevance=0.99, min_support_relevance=0.0)
    v1 = config.LeapConfig(**strict); v1.cover_question = False
    v2 = config.LeapConfig(**strict); v2.cover_question = True
    _, _, p1 = pipeline.select_evidence(r, q, method="leap", leap_cfg=v1)
    _, _, p2 = pipeline.select_evidence(r, q, method="leap", leap_cfg=v2)
    text = lambda p: " ".join(s.chunk["text"].lower() for s in p.steps)
    assert len(p2.steps) > len(p1.steps)
    assert "starvation" in text(p2) and "banker" in text(p2)
    added = [s for s in p2.steps if any("from the question" in x for x in s.reasons)]
    assert added and all(s.role in ("supporting", "prerequisite", "example", "continuation") for s in added)
    assert len(p2.steps) <= 5


def test_question_coverage_never_exceeds_the_limits(slide_index):
    import config
    import pipeline
    from conftest import FakeCrossEncoder
    from embedders import HashEmbedder
    from retrieval import Retriever
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())
    cfg = config.LeapConfig(min_relevance=0.99, min_support_relevance=0.0)
    ev, info, path = pipeline.select_evidence(
        r, "resource deadlock conditions banker starvation printer scanner TLB paging",
        method="leap", leap_cfg=cfg, word_budget=250)
    assert len(path.steps) <= cfg.max_segments and path.stats["words"] <= 250
