# Results template

Fill this from `results/<timestamp>/` after running on your **test** split.
Do not fill any cell by hand or from the synthetic fixture.

## Setup (copy from run_config.json)

| Item | Value |
|---|---|
| Lectures (series, count, total duration) | |
| Transcript source (Whisper model / captions) | |
| Chunking (slide / fixed, min/max words) | |
| Embedding model | |
| Reranker | |
| LLM (answering) / judge | |
| k / candidates / word budget | |
| LEAP weights (final, after dev tuning) | |
| Questions (test): total / factual / multihop / absent | |

## Table 1 — Retrieval (test set)

| System | P@k | R@k | MRR | nDCG@k | Hit rate | Evidence coverage |
|---|---|---|---|---|---|---|
| Dense top-k | | | | | | |
| Hybrid top-k | | | | | | |
| LEAP-RAG | | | | | | |

## Table 2 — Evidence path

| System | Path length | Context words | Redundancy | Temporal coherence* | Concept connectivity |
|---|---|---|---|---|---|
| Dense top-k | | | | | |
| Hybrid top-k | | | | | |
| LEAP-RAG | | | | | |

\* LEAP-RAG is 1.0 by construction.

## Table 3 — Answers

| System | Faithfulness | Correctness | Completeness | Citation precision | Correct refusal | False refusal |
|---|---|---|---|---|---|---|
| Dense top-k | | | | | | |
| Hybrid top-k | | | | | | |
| LEAP-RAG | | | | | | |

Judge agreement with hand scores on a sample of __ answers: ____

## Table 4 — By question type (LEAP − hybrid, per metric)

| Type | n | Δ R@k | Δ faithfulness | Δ completeness |
|---|---|---|---|---|
| factual | | | | |
| multihop | | | | |

## Significance
Copy from `analysis.md` (paired bootstrap 95% CI + Wilcoxon). Primary metrics,
chosen before looking at test results: ______

## Qualitative examples
1. A question where the evidence path helped (show both evidence lists).
2. A question where it hurt, and why.

## Ablation (optional, `--compare`, fixed vs slide index)

| Index | dense | dense+rr | bm25 | bm25+rr | hybrid | hybrid+rr |
|---|---|---|---|---|---|---|
| index_fixed (R@k) | | | | | | |
| index_slide (R@k) | | | | | | |
