# Architecture

![LEAP-RAG architecture](architecture.png)

The diagram is the design target. This document maps each box to code, and
states where the implementation differs from the diagram.

## 1. Offline preprocessing (once per lecture)

```
URL / file ──► ingest.py ──► transcript.json ──┐
                    │                          ├──► stage3_index.py ──► index_<chunking>/
                    └──► stage2 SSIM ─► slides.json ┘        (chunks.json, index.faiss, meta.json)
```

| Stage | Code | Output (under `data/<video_id>/`) |
|---|---|---|
| Validate input, metadata | `ingest.validate_source`, `fetch_lecture.probe` | `source.json` (url, title, duration) |
| Captions (YouTube, if published) | `ingest.fetch_captions`, `ingest.parse_json3` | `transcript.json` (`model: youtube-captions:<lang>`) |
| Whisper | `stage1_transcribe.run` → `transcribe` / `transcribe_groq` | `transcript.json`, `transcript.txt`, `audio.wav` |
| Transcript cleaning | `stage1_transcribe.clean_segments` | removes `[Music]`-style tags and Whisper repetition loops; never alters real timestamps |
| SSIM slides | `stage2_slides.run` → `detect_slides` | `slides.json`, `slides/slide_NNN.jpg` |
| PDF slide text (optional) | `stage10_pdf.py` | `pdf_pages.json` |
| Chunking | `stage3_index.chunk_by_slide` / `chunk_fixed`, `dedupe_chunks` | in memory |
| Embedding + FAISS | `stage3_index.build_index`, `embedders.py` | `index_slide/index.faiss`, `chunks.json`, `meta.json` |
| Status | `ingest._status` | `ingest_status.json` |

Caching: `transcript.json` and `slides.json` are reused unless `--force`.
Index files are written to temporary names and renamed, so a crash cannot
leave vectors and chunks out of step. BM25 is rebuilt at load (sub-second at
this scale) instead of being persisted.

### SSIM slide detection
One frame per `interval` seconds, downscaled to 320×180 grayscale, compared
with the frame that **started** the current slide (so gradual drift is
caught). A new slide starts when `SSIM < threshold` and the current slide has
lasted `min_duration`. SSIM measures visual change only; it does not
understand slide content. No OCR is performed.

Measured on generated test videos (`tests/test_preprocessing.py`): frames of
one slide with a moving cursor score ≈0.995; two different slides that share a
template score ≈0.85–0.88. The default threshold 0.85 therefore merges
template-similar slides; ≈0.92 separates them. Tune per lecture series.

### Slide-aware chunking
Each transcript segment is assigned to the slide on screen at the segment's
midpoint (segments before the first slide go to the first, after the last to
the last). Consecutive slides are merged until a chunk has `CHUNK_MIN_WORDS`
words (animated builds otherwise create tiny chunks); slides spoken over for
longer than `CHUNK_MAX_WORDS` are split at segment boundaries, keeping the
slide reference. Lectures without slides fall back to fixed chunking.

### Chunk data model (`chunks.json`)

```json
{
  "chunk_id": "os_lec01__0002",          // "<video_id>__<NNNN>", unique across lectures
  "video_id": "os_lec01",
  "url": "https://www.youtube.com/watch?v=...",   // null for local files
  "start": 110.0, "end": 169.5,          // seconds, from the transcript
  "slide_id": 2,                          // int, unique within the lecture (image file name)
  "slide_key": "os_lec01__slide_002",     // globally unique slide id
  "slide_ids": [2],                        // every slide the chunk spans
  "ocr_text": null,                        // slide text from the lecture PDF, if any (name kept for compatibility)
  "text": "A deadlock is a situation where ..."
}
```

## 2. Query time

```
question
  │ retrieval.Retriever.retrieve
  ├─ dense:  FAISS IndexFlatIP over L2-normalised embeddings (cosine)
  ├─ BM25:   rank_bm25 over the same chunks
  ├─ RRF:    score(d) = Σ_r 1/(k + rank_r(d)),  k = 60
  └─ rerank: cross-encoder logit for each (question, chunk) pair
  │
  │ pipeline.select_evidence
  ├─ dense / hybrid: top-k in ranked order                       (baselines)
  └─ leap:  leap_path.build_evidence_path                         (contribution)
  │
  │ pipeline.insufficient_reason  → refuse without calling the LLM
  │ pipeline.assemble_context     → numbered, ordered, budgeted excerpts
  │ llm.answer                    → "Answer: ... Explanation: ..." with [n] citations
  ▼
structured response (docs/API.md)
```

Every candidate keeps `dense_rank/dense_score`, `bm25_rank/bm25_score`,
`rrf_score` and `rerank_score`, so the evaluator and the UI can show exactly
how each piece of evidence was found. Raw dense and BM25 scores are never
added together; RRF uses ranks only.

If the cross-encoder cannot be loaded, retrieval continues with the fused
order and records `rerank_error`; the response metadata says reranking was
skipped.

## 3. LEAP-RAG evidence path (`leap_path.py`)

**Input:** the reranked candidate list (default 20) and the retriever (for all
chunks, chunk vectors and lecture order). **Output:** an `EvidencePath` of at
most `max_segments` steps, each with role, origin, scores and reasons.

### Step 1 — expansion
- *Neighbours:* the chunk immediately before and after each of the top
  `expand_seeds` candidates, in lecture order.
- *Prerequisites:* for the top candidate, salient terms whose first
  occurrence in the lecture is in an earlier chunk, restricted to terms that
  appear in the question or whose first chunk reads as a definition; up to
  `max_prerequisites` such chunks.

The "first introduced earlier" signal follows the ordering features used by
Pan et al. (ACL 2017) to learn concept prerequisites in MOOCs; here it is a
single unsupervised heuristic applied at question time, not a trained model.

Salient terms (`concept_terms`): content words (stopwords removed, plurals
singularised) and bigrams of adjacent content words, keeping only terms that
occur in at most `max_term_df` of the lecture's chunks.

### Step 2 — relevance
`raw_i` = cross-encoder logit if the candidates were reranked (expansion chunks
are scored by the same cross-encoder), otherwise dense cosine. Normalised to
`r_i ∈ [0,1]`:
- pool ≥ `small_pool`: min-max over the pool;
- smaller pool: `(raw_i − floor)/(raw_max − floor)` with floor = the
  question's median cosine over the whole index (dense) or
  `raw_max − ce_logit_span` (cross-encoder). This avoids min-max forcing the
  second of two candidates to 0.

### Step 3 — greedy selection
With selected set `S`, each remaining candidate `i` scores

```
g(i|S) = w_rel·r_i + w_con·C(i,S) + w_tmp·T(i,S) − w_red·R(i,S)
```

| Term | Definition |
|---|---|
| `C(i,S)` | `max_{j∈S} c(i,j)`; `c(i,j)` = max of: shared salient terms `min(1, Jaccard/0.2)`; **prerequisite** strength if the earlier of the two first introduces a term the later uses — per term 1.0 if in the question, 0.5 for a bigram, 0.25 for a word, ×0.6 unless the earlier chunk reads as a definition, strength = min(1, best + 0.1·(n−1)); 0.8 for an **example** chunk sharing a salient term |
| `T(i,S)` | `max_{j∈S, same lecture} exp(−gap/τ)` |
| `R(i,S)` | max of sentence coverage (fraction of i's words in sentences with token Jaccard ≥ 0.6 to a selected sentence) and `max(0,(maxcos−soft)/(1−soft))` |

Hard rejection: embedding cosine ≥ `redundancy_hard`, sentence coverage ≥ 0.8,
or ≥50% time overlap with a selected segment of the same lecture.

Admission: `r_i ≥ min_relevance`, or `r_i ≥ min_support_relevance` **and** a
prerequisite/example link to a step that itself has `r ≥ min_relevance`
(prevents chains of weak links). Stop at `max_segments`, when the word budget
is full, or when the best `g < min_gain`. The first pick (anchor) is the most
relevant candidate.

The redundancy threshold is deliberately soft: related chunks are similar by
definition, so penalising all similarity would cancel the concept term. Only
near-paraphrases are penalised. Lexical sentence coverage is used because a
recap sentence inside a long chunk barely moves the whole-chunk embedding.

### Step 4 — ordering and explanation
Selected chunks are grouped by lecture (lectures ordered by best relevance) and
sorted by start time. Roles: `core` (anchor), `prerequisite`, `example`,
`continuation` (neighbour), `supporting`. Each step lists its reasons, e.g.
"first introduces 'circular wait', used in step 3". Rejected candidates and the
link edges between selected steps are returned for inspection.

### Parameters (defaults, all overridable via `LEAP_*` environment variables)

| Parameter | Default | Meaning |
|---|---|---|
| `max_segments` | `TOP_K` (5) | path length bound, equal to baseline k |
| `w_relevance, w_concept, w_temporal, w_redundancy` | 1.0, 0.35, 0.15, 0.8 | weights in g |
| `min_relevance` | 0.5 | standalone admission floor |
| `min_support_relevance` | 0.05 | floor for linked prerequisites/examples |
| `min_gain` | 0.2 | stop threshold |
| `redundancy_soft / hard` | 0.75 / 0.93 | cosine thresholds |
| `temporal_tau` | 120 s | temporal decay |
| `expand_seeds` | 3 | seeds for neighbour expansion |
| `max_prerequisites` | 2 | prerequisite expansion bound |
| `max_term_df` | 0.5 | salient-term document-frequency cap |
| `small_pool` / `ce_logit_span` | 5 / 10 | small-pool normalisation |

These are heuristic starting values chosen so the behaviour is sensible on the
test fixture. They are **not** tuned on real data. Tune on a held-out split of
your annotated questions and report the final values.

### Known failure modes
- "First occurrence" is not always "definition": a term mentioned in passing
  early can be mistaken for its introduction.
- Lexical concept terms miss synonyms and ASR-garbled terms.
- With the cross-encoder off, relevance falls back to dense cosine and BM25
  evidence no longer influences selection.
- Paths are bounded by k for fairness, so a long derivation may be cut.

## 4. Fairness of the comparison
All three methods share the index, embedding model, candidate count,
reranker, LLM, prompt rules and context word budget. They differ only in how
evidence is selected and ordered. LEAP may use fewer than k segments, and can
include expansion chunks that were not in the candidate list; both are part of
the method and are reported (`path_length`, `origin`).

## 5. Where the implementation differs from the diagram
- The diagram's "Candidate Retrieval" (box 6) is the reranked list returned by
  `Retriever.retrieve`; it is not a separate component.
- "Conceptual Relationship" uses lexical term statistics, not a knowledge graph.
- "Student's Language" is implemented as answer translation (11 languages)
  plus optional multilingual embeddings; lectures are indexed in their
  original language.
