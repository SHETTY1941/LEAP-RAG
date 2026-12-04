#!/usr/bin/env python3
"""
Embedding models behind one tiny interface: `encode(list[str]) -> np.ndarray`
returning L2-normalised float32 rows.

Two kinds:

  SentenceTransformer models (BGE-small, multilingual-E5)  - the real system.
  HashEmbedder                                              - TESTS / SMOKE RUNS ONLY.

HashEmbedder is a hashed bag of words + bigrams. It is deterministic, needs no
download and no torch, so the whole pipeline can be exercised in CI or on a
machine with no internet. It captures lexical overlap, NOT meaning: "circular
wait" and "cyclic dependency" are unrelated to it. Never report retrieval
quality numbers produced with it as if they came from a semantic model.

The index records which embedder built it (meta.json); `load_embedder(meta)`
rebuilds the identical one at query time, so index and query vectors always
come from the same model.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

# Prefixes matter: each model was trained with specific instruction strings.
EMBED_MODELS = {
    "en": {
        "name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
    },
    "multi": {
        "name": "intfloat/multilingual-e5-small",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    "hash": {
        "name": "hash-bow-384",
        "query_prefix": "",
        "passage_prefix": "",
    },
}

_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


class HashEmbedder:
    """Deterministic hashed bag-of-words (+bigrams). Lexical only - see module doc."""

    name = "hash-bow-384"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str):
        toks = [t.lower() for t in _TOKEN.findall(text)]
        toks = [t for t in toks if len(t) > 2]
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(hashlib.md5(f.encode("utf-8")).digest()[:4], "little")
                out[row, h % self.dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out /= norms
        return out

    def get_sentence_embedding_dimension(self):
        return self.dim


def load_embedder(model_name: str):
    """Return an embedder for the model name recorded in an index's meta.json."""
    if model_name == HashEmbedder.name:
        return HashEmbedder()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: python start.py --reinstall "
            "(or pip install sentence-transformers after the CPU torch wheel).") from e
    try:
        return SentenceTransformer(model_name)
    except Exception as e:
        raise RuntimeError(
            f"could not load embedding model '{model_name}'. The first run "
            f"downloads it from huggingface.co - check your internet, or set "
            f"HF_HUB_OFFLINE=1 if it is already cached. Cause: {e}") from e
