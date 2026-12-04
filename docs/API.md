# API reference

LEAP-RAG has no separate HTTP server. The Streamlit app, the CLI and the
evaluator all call the same Python function, which is the project's API. A
REST layer would add a second process and deployment without changing any
behaviour; if you need one later, wrap `pipeline.answer_question` in a single
FastAPI route — the response is already JSON-serialisable.

## Python API

```python
from retrieval import Retriever
import pipeline

retr = Retriever("index_slide")                 # loads FAISS, chunks, BM25, embedder
resp = pipeline.answer_question(
    retr, "Explain circular wait with an example.",
    method="leap",            # "leap" | "hybrid" | "dense"
    k=5,                      # max evidence segments (all methods)
    candidates=20,            # candidates retrieved before selection
    video_ids=["os_lec01"],   # optional lecture filter
    backend="auto",           # "auto" | "openai" | "groq" | "ollama"
    model=None, detail="normal", language="English",
    word_budget=900,          # context words given to the LLM (all methods)
    generate=True,            # False = retrieval + evidence only, no LLM call
)
```

Other entry points:

| Function | Purpose |
|---|---|
| `Retriever.retrieve(q, mode, candidates, rerank, video_ids)` | candidate retrieval → `(hits, info)` with all per-retriever scores |
| `Retriever.search(q, k, ...)` | backwards-compatible: top-k hits |
| `leap_path.build_evidence_path(q, hits, retr, cfg, word_budget, rerank_fn)` | the evidence path → `EvidencePath` |
| `assistant.respond(retr, question, video_ids=None, allow_general=True)` | any question → `{kind: overview \| answer \| not_in_lecture \| error, ...}` |
| `llm.stream_answer(prompt, ...)` / `llm.stream_complete(system, user, ...)` | answers in pieces (Groq, OpenAI-compatible, Ollama) |
| `pipeline.answer_question(..., stream=True)` + `pipeline.finalize_answer(resp, raw)` | grounded answer with streaming in between |
| `history.ChatStore(dir)`, `chat_to_pdf`, `chat_to_markdown`, `history_zip` | chat storage and exports |
| `study.study(retr, question, video_ids=None)` | study mode → `{passage, learn_first, comes_next, summary, status}` |
| `make_questions.draft_questions(retr, video_id, ...)` | draft an evaluation question set |
| `stage11_notes.make_notes(retr, video_id, backend, model, language)` | whole-lecture revision notes (markdown) |
| `pipeline.select_evidence(...)` | retrieval + selection without context or LLM |
| `pipeline.assemble_context(q, evidence, word_budget)` | the exact prompt text |
| `pipeline.timestamp_url(url, seconds)` | YouTube / web link at a time |
| `ingest.ingest(url=... or file=..., ...)` | full preprocessing for one lecture |
| `ingest.JobManager().start(**kwargs)` | the same, on a background thread |
| `stage3_index.run(data, chunking, embed_key, out)` | rebuild an index |
| `llm.answer(prompt, backend, ...)` / `llm.complete(system, user, ...)` | LLM calls |

Errors: `FileNotFoundError` (missing index), `RuntimeError` (corrupt index,
model load, dimension mismatch), `ValueError` (empty question, unknown
method), `ingest.IngestError` (any ingestion failure, user-readable).
`answer_question` itself does not raise for LLM failures; it returns
`status: "error"` with the evidence still attached.

## Response schema

Trimmed real output (one evidence item and one path step shown):

```json
{
  "question": "Explain circular wait with an example.",
  "status": "answered",
  "answer": "Circular wait is a cycle of processes each waiting for the next [1].",
  "explanation": "The four conditions include circular wait [1]; in the printer and scanner example [2] ...",
  "raw_answer": "Answer: ...\nExplanation: ...",
  "evidence": [
    {
      "n": 1,
      "chunk_id": "synthetic_os_deadlock__0001",
      "video_id": "synthetic_os_deadlock",
      "text": "A resource is anything a process needs ...",
      "start": 40.0, "end": 109.5, "time_label": "00:40 - 01:49",
      "slide_id": 1, "slide_key": "synthetic_os_deadlock__slide_001", "slide_ids": [1],
      "slide_image": "data/.../slides/slide_001.jpg  (null if no image)",
      "slide_text": null,
      "video_url": "https://www.youtube.com/watch?v=AAAAAAAAAAA&t=40s",
      "role": "prerequisite",
      "reasons": ["relevance 0.33 (cross-encoder, rank 6 of 11)",
                  "first introduces 'non sharable', 'cycle', used in step 3"],
      "origin": "retrieved",
      "cited": true,
      "scores": {"dense_score": 0.0195, "bm25_score": 0.3117, "rrf_score": 0.0301,
                 "rerank_score": -3.0, "relevance": 0.3333}
    }
  ],
  "context": "Lecture excerpts:\n\n[1] synthetic_os_deadlock (00:40 - 01:49) | slide 1 | role: prerequisite\n...",
  "evidence_path": {
    "steps": [{"chunk_id": "...", "role": "prerequisite", "origin": "retrieved",
               "relevance": 0.3333, "raw_relevance": -3.0, "marginal_score": 0.7977,
               "components": {"relevance": 0.3333, "concept": 0.9, "temporal": 0.9958,
                              "redundancy": 0.0},
               "pick_order": 4, "reasons": ["..."]}],
    "rejected": [{"chunk_id": "...", "reason": "near-duplicate of ... (cosine 0.95)"}],
    "edges": [{"from": 2, "to": 3, "type": "prerequisite", "weight": 1.0}],
    "stats": {"pool": 11, "retrieved": 11, "expanded_neighbours": 0,
              "expanded_prerequisites": 0, "rejected_redundant": 0,
              "below_relevance_floor": 7, "selected": 4, "words": 362},
    "config": {"...": "LeapConfig values used"},
    "relevance_source": "cross-encoder"
  },
  "metadata": {
    "method": "leap", "retrieval_mode": "hybrid",
    "rerank_requested": true, "rerank_applied": true, "rerank_error": null,
    "candidates_returned": 11, "evidence_count": 4, "evidence_path_length": 4,
    "context_words": 362, "word_budget": 900, "video_filter": null,
    "embed_model": "BAAI/bge-small-en-v1.5",
    "retrieval_ms": 1.3, "path_ms": 13.1, "generation_s": 1.8,
    "llm_backend": "auto", "llm_model": "...",
    "cited": [1, 2], "invalid_citations": []
  }
}
```

| `status` | Meaning |
|---|---|
| `answered` | LLM answered from the evidence |
| `insufficient_evidence` | nothing relevant was retrieved (no LLM call; `metadata.insufficient_reason` says why), or the LLM replied with the refusal sentence |
| `error` | the LLM call failed; `explanation` has the message; evidence is still present |
| `retrieval_only` | `generate=False` |

`evidence` is in the order shown to the LLM: rank order for `dense`/`hybrid`,
lecture order for `leap`. `n` is the citation number. `video_url` is null for
local files and for sources with no URL. `slide_image` is null when no image
exists. `evidence_path` is null for the baselines. API keys never appear in the
response or logs.

## Command line

| Command | Purpose |
|---|---|
| `python start.py [--setup \| --check \| --add FILE_OR_URL \| --console \| --colab \| --reinstall]` | the launcher (Windows/macOS/Linux) |
| `python3 ingest.py --url URL [--name ID]` / `--file PATH` | add a lecture; `--transcript auto\|captions\|whisper`, `--whisper-model`, `--engine local\|groq`, `--no-slides`, `--ssim-threshold`, `--chunking slide\|fixed`, `--force` |
| `python3 stage4_ask.py --index DIR [--q Q]` | ask; `--method leap\|hybrid\|dense`, `--lecture ID`, `--show-chunks`, `--json`, `--retrieval-only`, `--no-rerank`, `--language`, legacy `--mode`/`--rerank` |
| `python3 stage9_evaluate.py ...` | one evaluation run, see EVALUATION.md |
| `python3 run_experiment.py split\|tune\|run ...` | the full experiment protocol |
| `python3 make_questions.py --index DIR --out questions.json` | draft evaluation questions |
| `python3 study.py --index DIR --q "..."` | study mode in the terminal (also `stage4_ask.py --study`) |
| `python3 analysis.py RUN_DIR` | paired significance for a run |
| `python3 verify_setup.py [--whisper] [--quick]` | check tools, packages, real models, LLM, indexes |
| `python3 stage1_transcribe.py`, `stage2_slides.py`, `stage3_index.py`, `stage10_pdf.py`, `stage11_notes.py` | individual stages; `--help` on each |
| `streamlit run chat_app.py` | the student chat app |
| `streamlit run app.py` | research console |
