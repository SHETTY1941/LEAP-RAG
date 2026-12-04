# Evaluation methodology

The research question: **does evidence-path selection (LEAP-RAG) give better
evidence and better-grounded answers than top-k selection, when everything
else is held fixed?**

## Systems compared

| System | Candidates | Selection | Context order |
|---|---|---|---|
| `dense` — conventional RAG | FAISS dense | top-k | rank |
| `hybrid` — hybrid RAG | FAISS + BM25 → RRF → cross-encoder | top-k | rank |
| `leap` — LEAP-RAG | same as hybrid | evidence path (`leap_path.py`) | lecture order |

Held fixed: index (same chunks), embedding model, candidate count (20),
reranker, k (max 5 segments), context word budget (900), LLM and its
settings, prompt rules, question set. `hybrid` vs `leap` isolates the
evidence-path stage; `dense` vs `hybrid` isolates the retrieval front end.

A secondary ablation (`--compare`) runs dense / BM25 / hybrid, each with and
without reranking, all top-k. Run it on both `index_fixed` and `index_slide`
for the chunking ablation.

## Building the question set

**Drafting from your lecture** (`make_questions.py`, notebook step 10a):

- *factual*: one segment → one question it answers; gold span = that segment.
- *multihop*: two segments at least two apart, **chosen at random** (not with
  LEAP-RAG's concept links, which would bias the test towards LEAP); gold =
  both spans.
- *absent*: same-subject questions the lecture does not cover.

This is an **LLM-drafted silver standard**. Review every question: delete
unclear ones, check a sample of gold time ranges by watching them, and confirm
that the "absent" topics really are absent. Questions written from a segment
tend to reuse its words, which favours keyword retrieval, so paraphrase those.
In the report, write "LLM-drafted, reviewed by the author" and give the number
of questions changed or removed.

**Or write them by hand:**

```bash
python3 stage9_evaluate.py --make-template questions.json --index index_slide
```

Or draft questions from real chunks in the app (Lectures → Question generator)
and edit them. For each question record:

| Field | Meaning |
|---|---|
| `question` | what a student would actually type |
| `type` | `factual` (one place), `multihop` (needs ≥ 2 moments), `absent` (not in the lectures) |
| `video_id` | the lecture it is about |
| `gold_start`, `gold_end` | seconds of the moment that answers it; or |
| `gold_spans` | `[[s, e], [s, e]]` for multihop |
| `reference_answer` | optional; enables correctness and completeness |

Protocol:
1. 40–50 questions per lecture series; about 20% `absent`, at least 20% `multihop`.
   LEAP is designed for multi-part and "explain with example" questions, so
   include them — but do not write questions *to suit* LEAP.
2. Mark gold spans by watching the video, not by looking at what the system
   retrieved. Two annotators on a sample and report agreement if you can.
3. Split: use ~15 questions as a **dev set** for tuning SSIM threshold, chunk
   sizes and LEAP weights; report results only on the remaining **test set**.
4. Freeze `.env` settings before running the test set. `run_config.json`
   records them.

## Running

The whole protocol, step by step:

```bash
python3 verify_setup.py                                   # real models + LLM work?
python3 run_experiment.py split --questions questions.json             # -> dev.json, test.json
python3 run_experiment.py tune  --questions dev.json  --index index_slide
#   -> results/tuning_<ts>/leap_tuning.csv and best.env; copy the LEAP_* lines into .env
python3 run_experiment.py run   --questions test.json --index index_slide --ablation
#   -> results/experiment_<ts>/EXPERIMENT.md
```

`split` is stratified by question type and deterministic (seed 13). `tune`
grid-searches `w_concept`, `w_temporal` and `min_relevance` (27 settings) with
retrieval-only metrics (objective: mean of recall@k and evidence coverage), so
it costs no LLM calls; candidate retrieval is computed once per question. It
refuses files named like a test split. If most settings tie, the dev set is too
small to tune on: keep the defaults and say so. `run` evaluates the three
systems on test, runs the significance analysis, optionally runs the
retrieval/chunking ablation on `index_fixed` and `index_slide`, and writes one
report.

Single runs are still available:

```bash
python3 stage9_evaluate.py --questions test.json --index index_slide --systems dense,hybrid,leap
python3 stage9_evaluate.py --questions test.json --index index_slide --no-generate   # retrieval only, free
python3 analysis.py results/<run>                                                  # significance
```

Outputs per run in `results/<timestamp>/`: `summary.md`, `summary.csv`,
`per_question.csv`, `raw.json` (answers + evidence ids), `run_config.json`
(models, k, budget, LEAP weights, judge, and what *actually* ran - e.g.
`rerank_applied_rate`, which is 0 if the cross-encoder failed to load),
`summary.png`, and after `analysis.py`: `analysis.md`, `significance.csv`.

## Metric definitions

A returned segment is **relevant** if it is from the question's lecture and its
time span overlaps a gold span. For ranking metrics, baselines use rank order;
LEAP uses *selection order* (`pick_order`), because its final order is
chronological by design.

### Retrieval (standard IR metrics, binary relevance)

| Metric | Definition |
|---|---|
| precision@k | relevant returned ÷ returned (returned ≤ k; LEAP may return fewer) |
| recall@k | gold spans touched by ≥ 1 returned segment ÷ gold spans |
| MRR | 1 ÷ rank of the first relevant segment (0 if none) |
| nDCG@k | DCG with gain 1 for relevant, ÷ ideal DCG with min(k, #relevant chunks in the index) relevant items |
| hit rate | share of questions with ≥ 1 relevant segment |
| temporal IoU | best intersection-over-union between a returned segment and a gold span |
| grounding | first-ranked segment overlaps or starts within ±15 s of a gold span |

### Evidence path (descriptive heuristics defined for this project — not standard benchmarks)

| Metric | Definition |
|---|---|
| path length | segments given to the LLM |
| context words | words given to the LLM |
| evidence coverage | fraction of gold-span seconds covered by the union of returned segments |
| redundancy | mean over segments of the fraction of words in sentences that near-duplicate (token Jaccard ≥ 0.6) a sentence of an *earlier* segment |
| temporal coherence | share of consecutive same-lecture pairs that run forward in time. **LEAP scores 1.0 by construction**; report it only to show what order baselines feed the LLM |
| concept connectivity | share of segments sharing ≥ 1 content word with another segment |

Note: LEAP's own selection uses the same sentence-coverage measure as the
redundancy metric. A lower redundancy score for LEAP is therefore expected and
is partly circular. Say so, and back it with the answer-quality metrics.

### Answers

| Metric | Definition | Needs |
|---|---|---|
| citation validity | cited `[n]` that exist ÷ all cited `[n]` | nothing |
| citation precision | cited segments that are relevant ÷ cited segments | gold spans |
| correct refusal rate | `absent` questions answered with the refusal | nothing |
| false refusal rate | answerable questions refused | nothing |
| faithfulness | judge: supported claims ÷ claims, against the given excerpts | judge LLM |
| answer relevance | judge: does it address the question (0–1) | judge LLM |
| context relevance | judge: useful fraction of the excerpts | judge LLM |
| correctness | judge: consistent with the reference answer (0–1) | reference + judge |
| completeness | judge: fraction of reference key points covered | reference + judge |

The judge metrics follow RAGAS definitions but are implemented directly in
`stage9_evaluate.py` (not the `ragas` package). Write "RAGAS-style metrics,
independently implemented". Judge calls use a neutral evaluator prompt
(`llm.complete`), not the answering prompt. Failed judge calls are counted in
`run_config.json` and excluded from averages.

**Validate the judge:** hand-score faithfulness and correctness for ~20
answers and report agreement with the judge. Prefer a judge model different
from the answering model.

## Reporting

- Report n, and the spread, not just means. With 40 questions a difference of a
  few points is noise. `analysis.py` gives, for each metric and system pair,
  the paired mean difference, a 95% bootstrap CI (10,000 resamples), a Wilcoxon
  signed-rank p-value, and per-question wins/ties/losses. Claim a difference
  only when the CI excludes 0. With many metrics, some will cross that line by
  chance - decide your primary metrics (e.g. recall@k and faithfulness) before
  looking at test results.
- Report negative results honestly. If LEAP does not beat hybrid top-k on your
  data, that is a valid finding; analyse which question types it helps or hurts
  (`type` column).
- Show 2–3 qualitative examples of evidence paths, including one failure.

## Threats to validity

- Gold spans written by the same person who built the system.
- Small question sets; one lecture series; one LLM.
- Heuristic weights tuned on dev data from the same series.
- Automatic captions vs Whisper transcripts change everything downstream —
  use one source consistently.
- LLM-as-judge bias.

## Smoke test (not a result)

`fixtures/synthetic/` contains two hand-written lectures and 11 questions so
the whole evaluation can run offline:

```bash
python3 fixtures/make_synthetic.py
python3 stage3_index.py --data fixtures/synthetic/data --chunking slide --embed hash --min-words 40 --out /tmp/idx_smoke
python3 stage9_evaluate.py --index /tmp/idx_smoke --questions fixtures/synthetic/questions.json --no-generate --no-rerank --k 4 --out /tmp/results_smoke
```

It uses a lexical hash embedder and no reranker. Its numbers say nothing about
LEAP-RAG and must not appear in the report.

## Head-to-head answer comparison (compare_answers.py)

Gold-passage metrics only check whether one pre-chosen passage was retrieved. To compare
what students actually read, two blind comparisons reuse the answers saved by a run:

    python3 run_experiment.py pairwise    results/<run>_systems --questions test.json --model openai/gpt-oss-20b
    python3 run_experiment.py blind-sheet results/<run>_systems --questions test.json
    python3 run_experiment.py blind-score results/<run>_systems/blind/ratings_*.csv

`pairwise` asks a judge model which of two unlabeled answers would help a student more,
in both orders; a pair whose verdict flips with the order is a tie (position bias). It
reports wins / ties / losses and a two-sided sign test. `blind-sheet` produces the same
pairs, shuffled and unlabeled, for human raters, with a separate key.
