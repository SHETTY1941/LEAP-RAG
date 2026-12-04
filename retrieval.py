#!/usr/bin/env python3
"""
Retrieval: dense + BM25, fused with RRF, optionally reranked.

Why three stages instead of one:

  DENSE      embeddings understand meaning. "circular wait" finds a chunk
             that says "cyclic dependency". But they blur exact terms -
             "Banker's algorithm" and "banker algorithm" and "bankers
             algorithm" all land in roughly the same fuzzy place, and so
             does half the rest of the lecture.

  BM25       keyword matching. Terrible at synonyms, excellent at exact
             technical terms and rare words. Also partly rescues garbled
             ASR: if Whisper wrote "semaphore" correctly even once, BM25
             finds it.

  RERANK     the first two are fast and approximate - they compare a query
             vector to a chunk vector independently. A cross-encoder reads
             the query AND the chunk together and scores the pair properly.
             Far more accurate, far too slow to run on everything, which is
             why it only sees the top ~20 candidates.

This is the standard production pattern: cheap wide net, expensive precise
filter. Say that in your viva.
"""

import json
import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RRF_K = 60          # standard constant from the original RRF paper
RERANKER_DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Tokenise by SPLITTING ON SEPARATORS, not by matching word characters.
#
# The obvious `re.findall(r"\w+")` is broken for Indian scripts: Python's \w
# excludes Unicode combining marks (the vowel signs), so "डेडलॉक" shatters
# into ['ड','डल','क'] - meaningless fragments. Splitting on punctuation and
# whitespace instead leaves every script intact, including the danda (।) used
# as a full stop in Devanagari.
_SEP = re.compile(
    r"[\s\.,;:!\?\(\)\[\]\{\}<>\"'`~@#\$%\^&\*\+=\|\\/…—–\-\u0964\u0965\u00AB\u00BB]+"
)


def tokenize(text: str):
    return [t for t in _SEP.split(text.lower()) if t]


def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """
    Combine several ranked lists without needing their scores to be
    comparable. A chunk ranked 1st by BM25 and 3rd by dense search scores
    1/(60+1) + 1/(60+3).

    Why not just average the scores? Because a cosine similarity of 0.7 and
    a BM25 score of 14.2 are not on the same scale and never will be. RRF
    only uses POSITION, which sidesteps the problem entirely.
    """
    scores = {}
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class Retriever:
    """
    Loads one index directory and runs dense, BM25 and hybrid retrieval.

    `embedder` / `reranker` can be injected (tests, offline runs). By default
    the embedder named in meta.json is loaded, and the reranker is loaded
    lazily the first time rerank=True is requested.
    """

    def __init__(self, index_dir, verbose=True, embedder=None, reranker=None):
        import faiss
        from embedders import load_embedder

        d = Path(index_dir)
        for f in ("index.faiss", "chunks.json", "meta.json"):
            if not (d / f).exists():
                raise FileNotFoundError(f"{d / f} missing - run stage3_index.py")

        self.dir = d
        try:
            self.meta = json.loads((d / "meta.json").read_text())
            self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
            self.index = faiss.read_index(str(d / "index.faiss"))
        except Exception as e:
            raise RuntimeError(f"index at {d} is corrupt or unreadable ({e}). "
                               f"Rebuild it with stage3_index.py") from e
        if not self.chunks:
            raise RuntimeError(f"index at {d} contains no chunks")
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(
                f"index at {d} is inconsistent: {self.index.ntotal} vectors but "
                f"{len(self.chunks)} chunks. Rebuild it with stage3_index.py")

        self.embedder = embedder or load_embedder(self.meta["embed_model"])
        self.query_prefix = self.meta.get("query_prefix", "")
        dim = (getattr(self.embedder, "get_embedding_dimension", None)
               or getattr(self.embedder, "get_sentence_embedding_dimension", lambda: None))()
        if dim is not None and dim != self.index.d:
            raise RuntimeError(
                f"embedding dimension mismatch: index has {self.index.d}, model "
                f"'{self.meta['embed_model']}' produces {dim}. Rebuild the index.")

        # chunk vectors, needed by the evidence-path stage to measure
        # chunk-to-chunk similarity. IndexFlatIP stores them exactly.
        try:
            self.vectors = self.index.reconstruct_n(0, self.index.ntotal)
        except Exception:
            self.vectors = None

        # lecture order: for each video, chunk positions sorted by start time
        self.video_order = {}
        for i, c in enumerate(self.chunks):
            self.video_order.setdefault(c["video_id"], []).append(i)
        for v in self.video_order:
            self.video_order[v].sort(key=lambda i: self.chunks[i]["start"])
        self.position = {i: (v, p) for v, idxs in self.video_order.items()
                         for p, i in enumerate(idxs)}

        # BM25 is rebuilt at load rather than persisted. For a few thousand
        # chunks this takes well under a second and avoids pickle files that
        # silently go stale when you re-index.
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c["text"] + " " + (c.get("ocr_text") or ""))
                               for c in self.chunks])

        self._reranker = reranker
        self._reranker_name = "injected" if reranker is not None else None
        if verbose:
            print(f"loaded {len(self.chunks)} chunks | "
                  f"{self.meta['embed_model'].split('/')[-1]} | BM25 ready")

    @property
    def video_ids(self):
        return sorted(self.video_order)

    # ------------------------------------------------------------ reranker

    def _load_reranker(self, model_name):
        if self._reranker is None or (self._reranker_name not in (model_name, "injected")):
            from sentence_transformers import CrossEncoder
            print(f"loading reranker '{model_name}' (first run downloads it)")
            self._reranker = CrossEncoder(model_name, max_length=512)
            self._reranker_name = model_name
        return self._reranker

    def rerank_scores(self, query, hits, reranker_model=RERANKER_DEFAULT):
        """Cross-encoder logits for (query, chunk) pairs. Raises on failure."""
        ce = self._load_reranker(reranker_model)
        pairs = [(query, h["text"]) for h in hits]
        return [float(s) for s in ce.predict(pairs, show_progress_bar=False)]

    # ------------------------------------------------------------ searches

    def query_vector(self, query):
        qv = self.embedder.encode([self.query_prefix + query],
                                  normalize_embeddings=True)
        return np.ascontiguousarray(qv, dtype="float32")

    def _allowed(self, video_ids):
        if not video_ids:
            return None
        allowed = {i for v in video_ids for i in self.video_order.get(v, [])}
        return allowed

    def _dense_scored(self, query, n, allowed=None):
        qv = self.query_vector(query)
        # with a lecture filter, rank everything then filter (exact, and cheap
        # at this scale) - otherwise a filtered lecture can come back empty
        n_search = len(self.chunks) if allowed is not None else min(n, len(self.chunks))
        scores, ids = self.index.search(qv, n_search)
        out = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1
               and (allowed is None or int(i) in allowed)]
        return out[:n]

    def _sparse_scored(self, query, n, allowed=None):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1]
        out = [(int(i), float(scores[i])) for i in order
               if scores[i] > 0 and (allowed is None or int(i) in allowed)]
        return out[:n]

    # backwards-compatible helpers (ids only)
    def _dense(self, query, n):
        return [i for i, _ in self._dense_scored(query, n)]

    def _sparse(self, query, n):
        return [i for i, _ in self._sparse_scored(query, n)]

    def retrieve(self, query, mode="hybrid", candidates=20, rerank=False,
                 reranker_model=RERANKER_DEFAULT, video_ids=None, rrf_k=RRF_K):
        """
        The candidate-retrieval stage: returns (hits, info).

        hits  every candidate (up to `candidates`), each a copy of its chunk
              plus the scores that produced it:
                dense_rank / dense_score   cosine similarity (if retrieved densely)
                bm25_rank  / bm25_score    raw BM25 (if retrieved lexically)
                rrf_score                  hybrid only
                rerank_score               cross-encoder logit, if reranked
                score                      the score the list is ordered by
        info  {"mode", "rerank_requested", "rerank_applied", "rerank_error", ...}
        """
        allowed = self._allowed(video_ids)
        info = {"mode": mode, "candidates": candidates, "rerank_requested": rerank,
                "rerank_applied": False, "rerank_error": None,
                "video_filter": list(video_ids) if video_ids else None}

        dense = sparse = []
        if mode in ("dense", "hybrid"):
            dense = self._dense_scored(query, candidates, allowed)
        if mode in ("bm25", "hybrid"):
            sparse = self._sparse_scored(query, candidates, allowed)
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"unknown mode: {mode}")

        details = {}
        for r, (i, s) in enumerate(dense, 1):
            details.setdefault(i, {})["dense_rank"], details[i]["dense_score"] = r, s
        for r, (i, s) in enumerate(sparse, 1):
            details.setdefault(i, {})["bm25_rank"], details[i]["bm25_score"] = r, s

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = sparse
        else:
            ranked = reciprocal_rank_fusion([[i for i, _ in dense],
                                             [i for i, _ in sparse]], k=rrf_k)
            for i, s in ranked:
                details[i]["rrf_score"] = s

        hits = []
        for idx, score in ranked[:candidates]:
            h = dict(self.chunks[idx])
            h.update(details.get(idx, {}))
            h["score"] = float(score)
            h["_idx"] = idx
            hits.append(h)

        if rerank and hits:
            try:
                for h, s in zip(hits, self.rerank_scores(query, hits, reranker_model)):
                    h["rerank_score"] = s
                hits.sort(key=lambda h: -h["rerank_score"])
                info["rerank_applied"] = True
            except Exception as e:
                # degrade to the fused order rather than failing the question
                info["rerank_error"] = f"{type(e).__name__}: {e}"
                log.warning("reranking skipped: %s", info["rerank_error"])
        return hits, info

    def search(self, query, k=5, mode="hybrid", candidates=20,
               rerank=False, reranker_model=RERANKER_DEFAULT, video_ids=None):
        """
        mode: 'dense' | 'bm25' | 'hybrid'

        Keep all three switchable. Running the same questions through each is
        an ablation table you can put straight into your report, and it takes
        one afternoon.
        """
        hits, _ = self.retrieve(query, mode=mode, candidates=max(candidates, k),
                                rerank=rerank, reranker_model=reranker_model,
                                video_ids=video_ids)
        return hits[:k]


def merge_adjacent(hits, gap=30.0):
    """
    Two retrieved chunks 10 seconds apart are one moment in the lecture.
    Merging gives the LLM continuous context instead of a jump cut.
    """
    key = "rerank_score" if hits and "rerank_score" in hits[0] else "score"
    ordered = sorted(hits, key=lambda h: (h["video_id"], h["start"]))
    merged = []
    for h in ordered:
        prev = merged[-1] if merged else None
        if prev and prev["video_id"] == h["video_id"] and h["start"] - prev["end"] <= gap:
            prev["end"] = max(prev["end"], h["end"])
            prev["text"] = prev["text"] + " " + h["text"]
            prev[key] = max(prev[key], h[key])
        else:
            merged.append(dict(h))
    return sorted(merged, key=lambda h: -h[key])
