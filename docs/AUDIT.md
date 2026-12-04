# Implementation audit (before LEAP-RAG completion work)

Audited from the source in `lecture-rag.zip`. Every source file was read; the
chunking bugs below were reproduced by executing the original code, not
inferred from reading it.

Status keys: **OK** implemented and working · **INCOMPLETE** · **BROKEN** present
but wrong · **MISSING** · **VERIFY** cannot be verified without network/models.

## Component matrix

| # | Architecture stage | Original file | Status | Notes |
|---|---|---|---|---|
| 1 | Video input / metadata | `fetch_lecture.py` | OK / VERIFY | yt-dlp probe + download, URL saved to `lectures/<id>.url.txt`. No local-file ingestion path, no URL validation beyond yt-dlp failing. |
| 1b | Existing transcript (captions) | — | MISSING | Always re-transcribes, even when YouTube has captions. |
| 2 | Whisper transcription | `stage1_transcribe.py` | INCOMPLETE | faster-whisper local + Groq hosted, real timestamps preserved. No caching (re-transcribes every run), no text normalisation, empty audio writes an empty transcript silently, errors `sys.exit` (unusable from the app). |
| 3 | SSIM slide detection | `stage2_slides.py` | OK | Compares against the frame that *started* the slide (catches gradual drift), min-duration debounce. Slide IDs are per-video integers only (no global key / source id). No OCR. |
| 4 | Slide-aware chunking | `stage3_index.py` | BROKEN (edge cases) | (a) transcript after the last slide's `t_end` silently dropped — reproduced: 40 of 99 s lost; (b) single-segment lecture yields 0 fixed chunks; (c) any lecture without `slides.json` aborts the whole multi-lecture build; (d) fixed chunks never carry slide references; (e) no duplicate-chunk handling. |
| 5 | Embeddings + FAISS | `stage3_index.py` | OK | BGE-small / multilingual-E5 with correct prefixes, normalised vectors, `IndexFlatIP`, meta.json. No dimension check at load; non-atomic writes. |
| 6 | BM25 | `retrieval.py` | OK | Indic-safe tokeniser (good). Scores discarded after ranking. |
| 7 | RRF | `retrieval.py` | OK | Correct `1/(k+rank)`. Per-retriever ranks/scores not preserved. |
| 8 | Cross-encoder rerank | `retrieval.py` | INCOMPLETE | Works, but a model load failure crashes the query; no per-lecture filtering. |
| 9 | **LEAP-RAG evidence path** | — | **MISSING** | The central contribution did not exist. Closest thing was `merge_adjacent`, which merges chunks <30 s apart and then *re-sorts by score*, discarding temporal order. No conceptual relation, no redundancy control. |
| 10 | Context assembly | `llm.build_prompt` | INCOMPLETE | Numbered excerpts with timestamps; no budget, no slide refs, no ordering guarantees. |
| 11 | Grounded LLM | `llm.py` | OK / VERIFY | Groq + Ollama + auto fallback, refusal string, [n] citations, 11 output languages. No generic OpenAI-compatible endpoint. Refusal check fails on curly apostrophes. |
| 12 | Student-facing response | `app.py`, `stage4_ask.py` | INCOMPLETE | Timestamp links + slide images work. No structured response object, no citation validation, no evidence-path view. |
| — | Web UI | `app.py` (Streamlit) | INCOMPLETE | Ask / Compare / Lectures / System tabs work. No ingestion from the UI, no lecture selection for queries. |
| — | Evaluation | `stage9_evaluate.py` | INCOMPLETE | hit@k, MRR, temporal IoU, grounding, refusal, LLM-judge. Missing Precision/Recall/nDCG@k, evidence-path metrics, LEAP vs baseline. Judge errors crash the run. |
| — | PDF slide text | `stage10_pdf.py` | OK | Monotonic DP alignment. Limitation: every page is forced to match a window (title pages can steal one); `min_sim` mitigates. |
| — | Revision notes | `stage11_notes.py` | OK | Map-reduce with citation-checked points. |
| — | Tests | — | MISSING | No test suite. |
| — | Config | `.env.example` | INCOMPLETE | Only `GROQ_API_KEY`; paths are cwd-relative. |

## Honest-claims issues found in the docs
- `UPGRADING.md` says chunk text "now includes OCR output". No OCR exists; the
  `ocr_text` field holds *PDF* text from `stage10_pdf.py`. Kept the field name
  for compatibility, corrected the docs.

## What was preserved unchanged in behaviour
Flat script layout, CLI flags, index format (`index.faiss` / `chunks.json` /
`meta.json`), embedding prefixes, Indic tokeniser, Groq/Ollama backends,
multilingual answering, Streamlit tabs, PDF alignment, notes generator.
