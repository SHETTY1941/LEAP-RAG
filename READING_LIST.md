# Reading list — which paper goes where

You do not need to read all of these. Read the four marked **[READ]** properly.
Skim the rest and cite them where indicated.

BibTeX for everything is in `references.bib`.

---

## Read these four properly

**[READ] Hemmat et al. 2025 — Adaptive Chunking for VideoRAG Pipelines**
DOI 10.1109/CSICC65765.2025.10967455 · `prismaticlab.github.io/Video-RAC/`

Your project is a reimplementation of this. Read it end to end. Note their
method (CLIP+SSIM hybrid, OpenAI embeddings, GPT-4o), their dataset
(EduViQA, on HuggingFace), and their scores: 0.87 answer relevance, 0.82
context relevance, 0.91 faithfulness, versus 0.75/0.70/0.80 for simple
slicing. Those are the numbers you benchmark against.

**[READ] Lewis et al. 2020 — Retrieval-Augmented Generation**
The original. Two pages of skimming gives you the vocabulary your report needs.

**[READ] Es et al. 2024 — RAGAS**
Read the metric definitions carefully, because you are computing them. You
must be able to explain what faithfulness measures when asked.

**[READ] Bhogale et al. 2023 — Vistaar**
Interspeech 2023, pp. 4384–4388 · arXiv:2305.15386

Indian language ASR benchmarks. Also look up AI4Bharat's **Svarah**, which
benchmarks Indian-accented *English* — that is exactly your setting, and it
gives you a citable reason to expect Whisper to underperform on NPTEL.

---

## Cite these next to specific code

| Where in your code | Citation |
|---|---|
| `stage2_slides.py`, SSIM comparison | Wang et al. 2004 |
| `stage1_transcribe.py` | Radford et al. 2023 (Whisper) |
| `stage3_index.py`, English embeddings | Xiao et al. 2024 (BGE) |
| `stage3_index.py --embed multi` | Wang et al. 2024 (multilingual-e5) |
| `retrieval.py`, the `1/(60+rank)` formula | Cormack et al. 2009 (RRF) |
| `retrieval.py`, BM25 | Robertson & Zaragoza 2009 |
| `retrieval.py`, cross-encoder rerank | Nogueira & Cho 2019 |
| `retrieval.py`, dense search | Karpukhin et al. 2020 (DPR) |
| `stage9_evaluate.py` | Es et al. 2024 (RAGAS) |

Citing the RRF paper directly beside the line of code that implements it is
the kind of detail that makes an examiner trust the rest of your report.

---

## Report structure and what each chapter cites

**Introduction** — Lewis 2020, Gao 2023 survey

**Literature review** — Gao 2023, Jeong 2025 (VideoRAG), Hemmat 2025
(Video-RAC), Bhogale 2023. Be explicit that slide-aware chunking is prior
work. State your delta plainly: CPU-only with free models, Indian-accented
NPTEL content, animated slide decks, Indic-script tokenization.

**Methodology** — Radford 2023, Wang 2004, Xiao 2024, Wang 2024,
Karpukhin 2020, Robertson 2009, Cormack 2009, Nogueira 2019

**Results** — Es 2024. Report against Hemmat 2025's published numbers.

**Future work** — Faysse 2025 (ColPali, OCR-free slide retrieval),
Asai 2024 (Self-RAG), Saad-Falcon 2024 (ARES)

---

## Gaps in the literature you can honestly claim

Things none of the above address, that you have hit in practice:

1. **Animated slide builds** break single-threshold boundary detection.
   You measured 116 detections on a 29-minute lecture that has roughly 18
   real slides.
2. **Romanized Indic queries.** Students type "java program ela compile
   cheyali", not native script. Multilingual embedding models are trained on
   native script. Nobody evaluates the romanized case.
3. **Indic tokenization for BM25.** Python's `\w+` splits Devanagari and
   Telugu words at combining vowel marks. Silent, and it destroys sparse
   retrieval for those scripts.
4. **ASR error propagation into answers.** Whisper writes "Java C" for
   *javac*; the error survives into generated answers even when the model is
   instructed to correct it. Measurable, and fixable with a domain glossary.
5. **CPU-only cost.** All the prior work assumes paid APIs or a GPU.

Any two of these, measured, make a solid contribution section.

---

## Before you submit

Verify every citation. Search the title on Google Scholar, click "Cite",
copy the BibTeX from there rather than trusting `references.bib`. Only the
Hemmat and Bhogale entries in that file were checked against the publisher
directly; the others are well-known papers written from memory, and details
like page numbers may be wrong.

Fabricated or mangled citations are the fastest way to lose an examiner's
trust. Half an hour of checking protects the whole report.
