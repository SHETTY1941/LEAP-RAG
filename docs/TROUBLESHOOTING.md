# Troubleshooting

Installation problems (venv, ffmpeg, PEP 668, yt-dlp 403, disk space, slow
Whisper) are covered in [RUNNING_LOCALLY.md](../RUNNING_LOCALLY.md#when-it-breaks).
This page covers the pipeline.

## Indexes

**`index_slide/index.faiss missing - run stage3_index.py`** — no index yet.
Ingest a lecture (`python3 ingest.py ...` or the app's Ingest tab), or run
`python3 stage3_index.py --chunking slide`.

**`embedding dimension mismatch`** / **`index ... is inconsistent`** /
**`corrupt or unreadable`** — the index was built with another embedding
model, or a build was interrupted on an old version. Rebuild:
`rm -rf index_slide && python3 stage3_index.py --chunking slide`. Rebuilding
does not re-transcribe.

**Old index from before the LEAP-RAG update** — rebuild it. Old `chunks.json`
lacks `slide_key` and may be missing the transcript tail lost by the old
slide-chunking bug.

**`could not load embedding model`** — the first run downloads it from
huggingface.co. Check the connection. If it is already cached and you are
offline: `export HF_HUB_OFFLINE=1`.

## Retrieval and answers

**`reranking skipped: ...`** — the cross-encoder could not load (no network on
first use, or sentence-transformers missing). Queries still work without it.
For evaluation, either fix it or run every system with `--no-rerank` so the
comparison stays fair.

**Every question returns "That wasn't covered in the indexed lectures."** —
check `metadata.insufficient_reason` (CLI: `--json`). If it mentions the
cross-encoder threshold, `MIN_RERANK_LOGIT` is too strict for your lectures —
tune it with your `absent` questions. A multilingual question against the
English reranker also scores low: use the BGE-m3 reranker or `--no-rerank`.

**Answers are wrong** — run with `--show-chunks`. If the evidence does not
contain the answer, it is a retrieval problem, not an LLM problem. Try a
larger `--k`, `--candidates 40`, or rebuilding with other chunk sizes.

**LEAP picks fewer segments than k** — intended when the rest fall below the
relevance floor. Lower `LEAP_MIN_RELEVANCE` if it is too strict for your data
(tune on the dev split, not the test split).

**LEAP includes a segment that looks unrelated** — read its reasons in the
evidence-path inspector. A wrong "prerequisite" usually means a term was
mentioned in passing early in the lecture. Raise `LEAP_MIN_SUPPORT_RELEVANCE`
or lower `LEAP_W_CONCEPT`.

**`All LLM backends failed`** — no backend is configured or reachable. Set
`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` or `GROQ_API_KEY` in `.env`, or start
Ollama (`ollama serve`). The placeholder key from `.env.example` counts as unset.

**`LLM endpoint rejected the API key (HTTP 401)`** — wrong key, or a key for a
different provider than `LLM_BASE_URL`.

**`LLM endpoint returned HTTP 404`** — `LLM_BASE_URL` should end in `/v1`
(the code appends `/chat/completions`), and `LLM_MODEL` must be a model that
provider serves.

**Rate limits (HTTP 429)** — retried twice automatically. For evaluation runs,
use `--no-judge` first, or a smaller question set.

**The answer cites `[7]` but there are 5 excerpts** — shown as
`invalid_citations` in the metadata and as a warning in the UI; counted by
the evaluator's citation-validity metric.

## Ingestion

**`captions requested but unavailable`** — the video has no captions in English;
use `--transcript auto` or `whisper`.

**`could not read that URL`** — private, region-blocked, age-restricted or
removed video, or an outdated yt-dlp (`pip install -U yt-dlp`). LEAP-RAG does
not bypass platform restrictions; download the file legitimately and use `--file`.

**`has no audio track`** / **`no speech was recognised`** — the file is silent
or video-only; nothing is cached, so fix the file and re-run.

**Too many / too few slides** — tune `--ssim-threshold` (lower = fewer slides).
Template-similar slides can score ≈0.85–0.88 against each other, so decks with a
fixed layout may need ≈0.9. Then re-run with `--force`.

**Upload fails for large files in the app** — Streamlit's default upload limit
is 200 MB: `streamlit run app.py --server.maxUploadSize 2000`, or use
`python3 ingest.py --file ...` for big lectures.

**App shows an ingestion as done but the lecture is missing** — press
**🔄 Reload index** in the sidebar.
