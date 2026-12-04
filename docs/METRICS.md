# The per-question comparison panel: what every number means

Under each chat answer, **📊 How Dense, BM25, Hybrid and LEAP-RAG handled this question**
compares the evidence the four methods would give the language model for that question.
Code: `live_compare.py` (measures), `retrieval.py` (dense, BM25, hybrid), `leap_path.py`
(LEAP-RAG), `stage9_evaluate.py` (redundancy, teaching order, connectivity - the same
functions as the evaluation). No language-model call is made; it takes about a second.

## How each method ranks the lecture's chunks (top k = 5)

| Method | Score | Formula |
|---|---|---|
| Dense RAG | cosine similarity of normalised embeddings (bge-small-en-v1.5, FAISS inner product) | cos(q,d) = q·d / (‖q‖‖d‖) |
| BM25 | Okapi BM25, k1 = 1.5, b = 0.75 | Σ_t IDF(t) · f(t,d)(k1+1) / (f(t,d) + k1(1 − b + b·|d|/avgdl)) |
| Hybrid RAG | Reciprocal Rank Fusion of the top 20 of each list (k = 60), then reranked by the cross-encoder ms-marco-MiniLM-L-6-v2, score s(q,d) | RRF(d) = Σ_r 1/(60 + rank_r(d)) |
| LEAP-RAG | hybrid candidates + neighbours + first-introduction prerequisites, chosen greedily | g(i|S) = 1.0·r + 0.35·C + 0.15·T − 0.8·R; T = max exp(−gap/120 s); stop at 5 passages or g < 0.2; ordered by time |

## The measures (same formulas for all four methods)

| Measure | Formula | Plain meaning |
|---|---|---|
| Relative relevance | r_d = clip((s(q,d) − (s_max − 10)) / 10, 0, 1); row = mean r_d | 1 = as good as the best passage any method found |
| Best passage | max r_d | its strongest passage |
| Relevant passages | count of r_d ≥ 0.5 (within 5 reranker points of the best) | passages close to the best |
| Question coverage | |T(q) ∩ T(E)| / |T(q)|, T = content words | question's key words found in the evidence |
| Redundancy | (1/n) Σ_{i≥2} cov(d_i, earlier passages); cov = share of words in sentences with Jaccard ≥ 0.6 to an earlier sentence | repetition (lower is better) |
| Teaching order | share of consecutive same-lecture pairs with start_{i+1} ≥ start_i | follows the lecture's order |
| Concept links | share of passages sharing ≥ 1 concept term with another passage | one connected explanation |
| Evidence strength | s_max ≥ 2 strong, ≥ −1 moderate, else weak; answers need s_max ≥ −4.0 | how strongly the lecture covers the question |

Why relative relevance: on spoken lecture transcripts the cross-encoder's absolute scores are
low even for the right passages, so a probability scale shows about 0 for every method. The
relative scale is the one LEAP-RAG itself uses (`ce_logit_span = 10`).

**Caveat.** Relevance is estimated by the cross-encoder that Hybrid and LEAP-RAG also rank with,
so it favours those two: it measures agreement with that model, not ground truth. Accuracy
against known answers comes from the evaluation (`run_experiment.py`, Evaluation page).

**Checking a number by hand.** The panel's "This question's numbers" lists every passage's
raw scores (cosine, BM25, RRF, reranker s) and, for LEAP-RAG, path r, C, T, R and the gain g.
`tests/test_live_compare.py::test_every_number_can_be_recomputed_from_what_is_shown` checks
that the displayed values follow from these formulas.
