"""Chunking, FAISS, BM25, RRF, reranking, and index integrity."""

import json
import shutil

import numpy as np
import pytest

import stage3_index as s3
from conftest import BrokenCrossEncoder
from embedders import HashEmbedder
from retrieval import Retriever, reciprocal_rank_fusion, tokenize


def _video(segs, slides=None, vid="v"):
    return {"video_id": vid, "url": None, "segments": segs, "slides": slides, "pdf_pages": None}


# ---------------------------------------------------------------- chunking

def test_fixed_chunking_keeps_single_segment_lecture():
    # regression: the original code produced 0 chunks here
    v = _video([{"start": 0, "end": 5, "text": "short lecture"}])
    assert len(s3.chunk_fixed(v)) == 1


def test_slide_chunking_keeps_transcript_past_last_slide():
    # regression: original code silently dropped everything after the last slide's t_end
    segs = [{"start": i * 10, "end": i * 10 + 9, "text": f"w{i} " * 30} for i in range(10)]
    slides = [{"slide_id": 0, "t_start": 0, "t_end": 40}, {"slide_id": 1, "t_start": 40, "t_end": 60}]
    chunks = s3.chunk_by_slide(_video(segs, slides))
    covered = " ".join(c["text"] for c in chunks)
    assert all(f"w{i}" in covered for i in range(10))
    assert max(c["end"] for c in chunks) == 99


def test_slide_chunking_without_slides_falls_back():
    segs = [{"start": i * 10, "end": i * 10 + 9, "text": "word " * 50} for i in range(6)]
    chunks = s3.chunk_by_slide(_video(segs, None))
    assert chunks and all(c["slide_id"] is None for c in chunks)


def test_slide_chunks_carry_slide_references_and_timestamps():
    segs = [{"start": i * 10, "end": i * 10 + 9, "text": "word " * 40} for i in range(6)]
    slides = [{"slide_id": i, "t_start": i * 20, "t_end": i * 20 + 20} for i in range(3)]
    chunks = s3.chunk_by_slide(_video(segs, slides), min_words=60)
    for c in chunks:
        assert c["slide_ids"] and c["slide_id"] == c["slide_ids"][0]
        assert c["slide_key"] == f"v__slide_{c['slide_id']:03d}"
        assert c["start"] < c["end"]
    assert [c["start"] for c in chunks] == sorted(c["start"] for c in chunks)


def test_long_slide_is_split_but_keeps_slide_reference():
    segs = [{"start": i * 5, "end": i * 5 + 4, "text": "word " * 40} for i in range(20)]
    slides = [{"slide_id": 0, "t_start": 0, "t_end": 100}]
    chunks = s3.chunk_by_slide(_video(segs, slides), max_words=200)
    assert len(chunks) > 1 and all(c["slide_id"] == 0 for c in chunks)
    assert all(len(c["text"].split()) <= 200 for c in chunks)


def test_fixed_chunks_get_display_slide_reference():
    segs = [{"start": i * 10, "end": i * 10 + 9, "text": "word " * 40} for i in range(6)]
    slides = [{"slide_id": 0, "t_start": 0, "t_end": 25}, {"slide_id": 1, "t_start": 25, "t_end": 60}]
    for c in s3.chunk_fixed(_video(segs, slides), target_words=80):
        assert c["slide_id"] in (0, 1)


def test_dedupe_drops_near_duplicates_within_lecture_only():
    a = {"video_id": "v1", "text": "a deadlock is a permanent wait among processes"}
    b = {"video_id": "v1", "text": "a deadlock is a permanent wait among processes ."}
    c = {"video_id": "v2", "text": "a deadlock is a permanent wait among processes"}
    kept, dropped = s3.dedupe_chunks([a, b, c])
    assert dropped == 1 and kept == [a, c]


def test_chunk_ids_unique_across_lectures(retr):
    ids = [c["chunk_id"] for c in retr.chunks]
    assert len(ids) == len(set(ids))
    assert len(retr.video_ids) == 2


# ---------------------------------------------------------------- tokenizer / RRF

def test_tokenizer_keeps_indic_words_intact():
    assert tokenize("डेडलॉक क्या है?") == ["डेडलॉक", "क्या", "है"]
    assert tokenize("Banker's algorithm") == ["banker", "s", "algorithm"]


def test_rrf_formula():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)                      # only one retriever
    assert [i for i, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1]])] == [1, 3, 2]


# ---------------------------------------------------------------- retriever

def test_dense_and_bm25_return_scored_candidates(retr):
    hits, info = retr.retrieve("banker's algorithm safe state", mode="dense", candidates=5)
    assert hits and all("dense_score" in h and h["dense_rank"] == r for r, h in enumerate(hits, 1))
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    hits, _ = retr.retrieve("banker's algorithm safe state", mode="bm25", candidates=5)
    assert "banker" in hits[0]["text"].lower()
    assert all(h["bm25_score"] > 0 for h in hits)


def test_hybrid_preserves_both_rankings(retr):
    hits, info = retr.retrieve("translation lookaside buffer TLB", mode="hybrid", candidates=6)
    ids = [h["chunk_id"] for h in hits]
    assert len(ids) == len(set(ids))                               # no duplicates
    top = hits[0]
    assert "rrf_score" in top and top["video_id"] == "synthetic_os_paging"
    assert any("dense_rank" in h for h in hits) and any("bm25_rank" in h for h in hits)


def test_video_filter(retr):
    hits, info = retr.retrieve("deadlock", mode="hybrid", candidates=20,
                               video_ids=["synthetic_os_paging"])
    assert hits and {h["video_id"] for h in hits} == {"synthetic_os_paging"}
    assert info["video_filter"] == ["synthetic_os_paging"]


def test_rerank_reorders_and_is_recorded(retr_ce):
    hits, info = retr_ce.retrieve("what is a page table", mode="hybrid", candidates=8, rerank=True)
    assert info["rerank_applied"] is True
    scores = [h["rerank_score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all("rrf_score" in h for h in hits)                      # fused score kept


def test_rerank_failure_degrades_gracefully(slide_index):
    r = Retriever(slide_index, verbose=False, embedder=HashEmbedder(),
                  reranker=BrokenCrossEncoder())
    hits, info = r.retrieve("deadlock", mode="hybrid", candidates=5, rerank=True)
    assert hits and info["rerank_applied"] is False
    assert "model weights missing" in info["rerank_error"]


def test_search_is_backwards_compatible(retr):
    hits = retr.search("deadlock", k=3, mode="hybrid")
    assert len(hits) == 3 and all("chunk_id" in h and "_idx" in h for h in hits)


def test_vectors_are_normalised(retr):
    norms = np.linalg.norm(retr.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_dimension_mismatch_detected(slide_index):
    with pytest.raises(RuntimeError, match="dimension mismatch"):
        Retriever(slide_index, verbose=False, embedder=HashEmbedder(dim=128))


def test_inconsistent_index_detected(slide_index, tmp_path):
    bad = tmp_path / "idx"
    shutil.copytree(slide_index, bad)
    chunks = json.loads((bad / "chunks.json").read_text())
    (bad / "chunks.json").write_text(json.dumps(chunks[:-1]))
    with pytest.raises(RuntimeError, match="inconsistent"):
        Retriever(bad, verbose=False, embedder=HashEmbedder())


def test_corrupt_index_detected(slide_index, tmp_path):
    bad = tmp_path / "idx"
    shutil.copytree(slide_index, bad)
    (bad / "index.faiss").write_bytes(b"garbage")
    with pytest.raises(RuntimeError, match="corrupt"):
        Retriever(bad, verbose=False, embedder=HashEmbedder())


def test_missing_index_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="stage3_index"):
        Retriever(tmp_path, verbose=False)


def test_index_meta_records_model_and_prefixes(slide_index):
    meta = json.loads((slide_index / "meta.json").read_text())
    assert meta["embed_model"] == "hash-bow-384" and meta["dim"] == 384
    assert meta["n_chunks"] == len(json.loads((slide_index / "chunks.json").read_text()))
    assert not list(slide_index.glob(".*.tmp"))                    # atomic write cleaned up


def test_build_index_rejects_empty(tmp_path):
    with pytest.raises(ValueError):
        s3.build_index([], tmp_path, embed_key="hash", embedder=HashEmbedder())
