"""
Shared test fixtures. Everything here is deterministic and offline:

  HashEmbedder        lexical hashing instead of a downloaded embedding model
  FakeCrossEncoder    scores (query, passage) by shared content terms
  fake_llm            returns a fixed, citation-bearing answer

So the tests check the PIPELINE LOGIC (ids, ordering, fusion, path
construction, error handling), not the quality of real models.
"""

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fixtures"))

import make_synthetic  # noqa: E402
import stage3_index as s3  # noqa: E402
from embedders import HashEmbedder  # noqa: E402
from leap_path import concept_terms  # noqa: E402
from retrieval import Retriever  # noqa: E402


class FakeCrossEncoder:
    """logit = 3 * (#shared content terms) - 6, so unrelated pairs score -6."""

    def __init__(self):
        self.calls = 0

    def predict(self, pairs, show_progress_bar=False):
        self.calls += 1
        out = []
        for q, text in pairs:
            qt = {t for t in concept_terms(q) if " " not in t}
            out.append(3.0 * len(qt & concept_terms(text)) - 6.0)
        return out


class BrokenCrossEncoder:
    def predict(self, pairs, show_progress_bar=False):
        raise RuntimeError("model weights missing")


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    make_synthetic.write(root)
    return root


@pytest.fixture(scope="session")
def slide_index(fixture_root):
    return s3.run(data=fixture_root / "data", chunking="slide", embed_key="hash",
                  out=fixture_root / "index_slide", min_words=40, verbose=False)


@pytest.fixture(scope="session")
def fixed_index(fixture_root):
    return s3.run(data=fixture_root / "data", chunking="fixed", embed_key="hash",
                  out=fixture_root / "index_fixed", target_words=60, verbose=False)


@pytest.fixture
def retr(slide_index):
    return Retriever(slide_index, verbose=False, embedder=HashEmbedder())


@pytest.fixture
def retr_ce(slide_index):
    return Retriever(slide_index, verbose=False, embedder=HashEmbedder(),
                     reranker=FakeCrossEncoder())


@pytest.fixture
def fake_llm():
    calls = []

    def fn(prompt, evidence_path):
        calls.append((prompt, evidence_path))
        return ("Answer: A deadlock is a permanent wait among processes [1].\n\n"
                "Explanation: Each process waits for a resource held by another [1], "
                "and circular wait is one condition [2].")
    fn.calls = calls
    return fn


@pytest.fixture
def scratch(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)
