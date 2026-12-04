#!/usr/bin/env python3
"""
Central configuration. Every tunable lives here, read from environment
variables (and `.env` if python-dotenv is installed), with sensible defaults.

Paths default to folders next to this file, NOT the current working directory,
so the scripts work no matter where you launch them from.

Nothing here is secret-bearing in code: API keys are only ever read from the
environment and never logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:          # dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parent

# Tools the launcher (start.py) provides: the bundled ffmpeg in .leap/bin and the
# project's own environment (pip-installed yt-dlp etc.). Putting them on PATH here
# means every script finds them, however it was started.
for _bin in (PROJECT_ROOT / ".leap" / "bin", PROJECT_ROOT / ".venv" / "Scripts",
             PROJECT_ROOT / ".venv" / "bin"):
    if _bin.is_dir() and str(_bin) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")


def _env(name, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"environment variable {name}={raw!r} is not a valid {cast.__name__}")


def _path(name, default):
    p = Path(_env(name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


DATA_DIR = _path("LEAP_DATA_DIR", "data")
LECTURES_DIR = _path("LEAP_LECTURES_DIR", "lectures")
INDEX_ROOT = _path("LEAP_INDEX_ROOT", ".")
RESULTS_DIR = _path("LEAP_RESULTS_DIR", "results")
HISTORY_DIR = _path("LEAP_HISTORY_DIR", "history")     # chat app conversations (Colab: in Drive)

# ---------------------------------------------------------------- models
WHISPER_MODEL = _env("WHISPER_MODEL", "small")
TRANSCRIBE_ENGINE = _env("LEAP_TRANSCRIBE_ENGINE", "auto")
# PDFs: read pages with figures / formulas / tables (or scanned pages) with a vision model
PDF_VISION = _env("LEAP_PDF_VISION", "auto")      # auto | all | off   # auto = Groq if a key is set, else local
EMBED_KEY = _env("EMBED_KEY", "en")                       # en | multi | hash
RERANKER_MODEL = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---------------------------------------------------------------- preprocessing
SSIM_THRESHOLD = _env("SSIM_THRESHOLD", 0.85, float)
SSIM_INTERVAL = _env("SSIM_INTERVAL", 1.0, float)
SSIM_MIN_DURATION = _env("SSIM_MIN_DURATION", 4.0, float)
SSIM_MAX_KEYFRAME_GAP = _env("SSIM_MAX_KEYFRAME_GAP", 5.0, float)   # use fast keyframe-only decoding below this
CHUNK_TARGET_WORDS = _env("CHUNK_TARGET_WORDS", 130, int)    # fixed mode
CHUNK_MIN_WORDS = _env("CHUNK_MIN_WORDS", 60, int)           # slide mode
CHUNK_MAX_WORDS = _env("CHUNK_MAX_WORDS", 320, int)          # slide mode
DEDUP_THRESHOLD = _env("CHUNK_DEDUP_JACCARD", 0.9, float)    # near-duplicate chunks

# ---------------------------------------------------------------- retrieval
RRF_K = _env("RRF_K", 60, int)
CANDIDATES = _env("RETRIEVAL_CANDIDATES", 20, int)
TOP_K = _env("TOP_K", 5, int)
CONTEXT_WORD_BUDGET = _env("CONTEXT_WORD_BUDGET", 900, int)


@dataclass
class LeapConfig:
    """
    Weights and thresholds for evidence-path construction (leap_path.py).

    These are HEURISTIC STARTING VALUES, not tuned or validated. Tune them on
    a held-out set of annotated questions and report the values you used.
    """
    max_segments: int = field(default_factory=lambda: _env("LEAP_MAX_SEGMENTS", TOP_K, int))
    w_relevance: float = field(default_factory=lambda: _env("LEAP_W_RELEVANCE", 1.0, float))
    w_concept: float = field(default_factory=lambda: _env("LEAP_W_CONCEPT", 0.35, float))
    w_temporal: float = field(default_factory=lambda: _env("LEAP_W_TEMPORAL", 0.15, float))
    w_redundancy: float = field(default_factory=lambda: _env("LEAP_W_REDUNDANCY", 0.8, float))
    # a candidate must reach this normalised relevance to be admitted on its own...
    min_relevance: float = field(default_factory=lambda: _env("LEAP_MIN_RELEVANCE", 0.5, float))
    # ...or this much if it has a prerequisite / example link to the path
    min_support_relevance: float = field(default_factory=lambda: _env("LEAP_MIN_SUPPORT_RELEVANCE", 0.05, float))
    # stop adding segments when the best marginal score falls below this
    min_gain: float = field(default_factory=lambda: _env("LEAP_MIN_GAIN", 0.2, float))
    # embedding cosine above which two chunks count as partly redundant ...
    redundancy_soft: float = field(default_factory=lambda: _env("LEAP_REDUNDANCY_SOFT", 0.75, float))
    # ... and above which the later one is rejected outright
    redundancy_hard: float = field(default_factory=lambda: _env("LEAP_REDUNDANCY_HARD", 0.93, float))
    temporal_tau: float = field(default_factory=lambda: _env("LEAP_TEMPORAL_TAU", 120.0, float))
    expand_seeds: int = field(default_factory=lambda: _env("LEAP_EXPAND_SEEDS", 3, int))
    max_prerequisites: int = field(default_factory=lambda: _env("LEAP_MAX_PREREQUISITES", 2, int))
    # a term appearing in more than this fraction of a lecture's chunks is too
    # common to signal a conceptual link
    max_term_df: float = field(default_factory=lambda: _env("LEAP_MAX_TERM_DF", 0.5, float))

    # pools smaller than this are normalised against a reference, not min-max
    small_pool: int = field(default_factory=lambda: _env("LEAP_SMALL_POOL", 5, int))
    # cross-encoder: a candidate this many logits below the best scores 0
    ce_logit_span: float = field(default_factory=lambda: _env("LEAP_CE_LOGIT_SPAN", 10.0, float))
    cover_question: bool = _env("LEAP_COVER_QUESTION", "1") != "0"   # 5th principle

    def as_dict(self):
        return dict(self.__dict__)


# ---------------------------------------------------------------- answering
# "Insufficient evidence" gate applied BEFORE calling the LLM. A cross-encoder
# logit below this for the best candidate means nothing relevant was found.
# ms-marco MiniLM logits: clearly irrelevant pairs are typically far below
# zero. -4 is deliberately lenient; tune it with your 'absent' questions.
MIN_RERANK_LOGIT = _env("MIN_RERANK_LOGIT", -4.0, float)

# ---------------------------------------------------------------- study mode
STUDY_MAX_PASSAGE_CHUNKS = _env("STUDY_MAX_PASSAGE_CHUNKS", 6, int)   # longest explanation
STUDY_CE_DROP = _env("STUDY_CE_DROP", 4.0, float)    # neighbour kept if within this many logits of the best
STUDY_COS_DROP = _env("STUDY_COS_DROP", 0.06, float) # same, for dense cosine when no reranker
STUDY_MIN_LINK = _env("STUDY_MIN_LINK", 0.6, float)
# segments this close to the best match count as "equally good"; the earliest wins
STUDY_ANCHOR_MARGIN_CE = _env("STUDY_ANCHOR_MARGIN_CE", 1.0, float)
STUDY_ANCHOR_MARGIN_COS = _env("STUDY_ANCHOR_MARGIN_COS", 0.02, float)  # strength needed for a learn-first / comes-next link

LLM_BACKEND = _env("LLM_BACKEND", "auto")      # auto | openai | groq | ollama
LLM_BASE_URL = _env("LLM_BASE_URL", "")        # any OpenAI-compatible /v1 endpoint
LLM_MODEL = _env("LLM_MODEL", "")
LLM_TEMPERATURE = _env("LLM_TEMPERATURE", 0.2, float)
LLM_TIMEOUT = _env("LLM_TIMEOUT", 120, int)


def llm_api_key():
    """Read at call time so a key added to the environment later is picked up."""
    key = os.getenv("LLM_API_KEY", "")
    return "" if "paste_your" in key else key


def index_dir(chunking: str, embed_key: str = "en") -> Path:
    suffix = "" if embed_key == "en" else f"_{embed_key}"
    return INDEX_ROOT / f"index_{chunking}{suffix}"
