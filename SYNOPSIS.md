# Project Synopsis

**Title**

LEAP-RAG: Lecture Evidence-Aware Path Retrieval for Interactive Learning

*(Earlier working titles: "Multilingual Multimodal Retrieval-Augmented Question
Answering over Lecture Videos with Temporal Grounding"; "Slide-Aware
Retrieval-Augmented Generation for Cross-Lingual Lecture Video Question
Answering".)*

**Domain** — Retrieval-Augmented Generation, Information Retrieval, Educational
Video Understanding, Explainable AI

**Team** — [names, roll numbers]
**Guide** — [name]

---

## 1. Problem statement

Recorded lectures are the primary learning resource for Indian engineering
students, with NPTEL alone hosting tens of thousands of hours. But video is
not searchable. A student who wants to revise one concept must scrub through
a 50-minute timeline guessing where it was discussed.

Retrieval-augmented generation (RAG) can answer questions from lecture
transcripts, but conventional RAG retrieves the top-k chunks independently and
passes them to the language model in score order. A lecture builds concepts in
sequence - a definition, then the idea that depends on it, then an example -
and independent top-k retrieval can return three recaps of the same point while
missing the earlier segment that introduced the concept the answer depends on.
Students also need to verify an answer against the lecture rather than trust it.

Two further barriers make this worse in the Indian context. NPTEL lectures are
delivered in English, while many students are more comfortable formulating
questions in their regional language. And existing lecture-search products are
institutional commercial licences, while published research pipelines assume
paid embedding APIs or GPU hardware — neither available to a typical student.

## 2. Objectives

1. Build a system that answers natural-language questions about lecture videos
   using only content from those lectures, refusing when the content is absent.
2. Select supporting evidence as a coherent, ordered path of lecture segments,
   using semantic relevance, conceptual relationship, temporal order and
   redundancy control, rather than as independent top-k chunks.
3. Return the exact timestamp and the slide that was on screen for every piece
   of evidence, so every answer is verifiable against the source.
4. Accept questions in Indian languages and answer in the same language, while
   retaining English technical terminology.
5. Run entirely on commodity CPU hardware with freely available models.
6. Measure whether evidence-path selection improves on dense and hybrid top-k
   RAG under identical conditions.

## 3. Existing work and identified gap

Slide-aware chunking for lecture RAG is established prior work:

> Hemmat, A., Vadaei, K., Shirian, M., Heydari, M. H., & Fatemi, A. (2025).
> Adaptive Chunking for VideoRAG Pipelines with a Newly Gathered Bilingual
> Educational Dataset. *29th International Computer Conference, Computer
> Society of Iran (CSICC)*, 1-7. DOI: 10.1109/CSICC65765.2025.10967455

Their system used CLIP+SSIM boundary detection, OpenAI embeddings and GPT-4o,
evaluated on Persian and English lectures. Commercial systems (Panopto,
Kaltura) offer similar features under licence.

Prerequisite relations between course concepts have been learned from MOOC
material, using features that include the order in which concepts are first
introduced across videos and sentences (Pan et al., 2017); later work extends
this line. That work builds prerequisite graphs offline, for curriculum and
learning-path purposes.

RAG pipelines, by contrast, usually select context by ranking chunks
independently (top-k). Diversity-aware selection such as Maximal Marginal
Relevance (Carbonell & Goldstein, 1998) reduces redundancy, but does not use
prerequisite relationships or the teaching order of a lecture.

**Gap.** (a) We investigate using prerequisite and teaching-order signals *at
question time*, to select and order the evidence a RAG system grounds its answer
in. Our literature search so far has not found this combination for lecture
QA; this must be confirmed with a fuller search (prerequisite-chain learning,
graph-based RAG, context selection for long-form RAG) before submission.
(b) No existing work we know of addresses this task under the constraints that
matter for Indian students: CPU-only commodity hardware with free models,
Indian-accented English speech, animated slide decks, and Indian-language
querying. Each of these produces measurable failures we intend to quantify.

## 4. Proposed methodology

| Stage | Method | Tools |
|---|---|---|
| Transcription | timestamped ASR | Whisper (local + hosted) |
| Slide detection | SSIM frame comparison | OpenCV, scikit-image |
| Chunking | one slide + speech over it, with word-budget merging | Python |
| Indexing | dense embeddings + sparse keyword index | BGE, multilingual-E5, FAISS, BM25 |
| Retrieval | Reciprocal Rank Fusion, cross-encoder reranking | sentence-transformers |
| **Evidence path (LEAP-RAG)** | **greedy selection by relevance + concept link + temporal continuity − redundancy, prerequisite expansion, ordered as taught** | **Python (`leap_path.py`)** |
| Generation | grounded answering with citations, pre-generation evidence check | any OpenAI-compatible LLM, Groq, or Ollama offline |
| Interface | web application | Streamlit |
| Evaluation | P/R/MRR/nDCG@k, evidence-path metrics, answer quality, paired significance | RAGAS-style metrics, paired bootstrap, Wilcoxon |

## 5. Expected contributions

**Primary contribution under investigation — evidence-path selection.**
LEAP-RAG keeps an established hybrid retrieval front end and adds a stage that
(i) expands the candidates with neighbouring segments and with the segment where
a key term was first introduced, (ii) selects segments greedily by normalised
relevance, a conceptual-link score (shared salient terms, prerequisite and
example links), temporal continuity and a redundancy penalty, and (iii) orders
the result as the lecture taught it, labelling each segment's role and the
reason it was chosen. Its weights are heuristic and tuned on a development
split. Whether it improves evidence coverage and answer quality over top-k
selection is the research question; a negative result will be reported as such.

The individual techniques (Whisper, SSIM, BM25, dense retrieval, RRF,
cross-encoders, MMR-style redundancy control) are established and are not
claimed as novel. The first-introduction prerequisite heuristic follows the
first-occurrence ordering features of Pan et al. (2017); the contribution
investigated is its use for question-time evidence selection.

**Student-facing study mode.** The same prerequisite and teaching-order
signals drive a study view: for a question such as "What is 2NF?" the system
returns the lecturer's complete explanation of the concept, the earlier parts
of the lecture to learn first (e.g. normalization, 1NF) and the later parts
that build on it (e.g. 3NF), each with a clickable timestamp.

Secondary findings, measured alongside:

1. **Over-segmentation of animated slides.** Single-threshold SSIM detection
   produced 116 boundaries on a 29-minute lecture containing roughly 18 real
   slides. We propose word-budget chunk merging as a compute-free mitigation
   and quantify the effect, in contrast to the CLIP-based approach of prior
   work, which is expensive on CPU.
2. **ASR error propagation.** Whisper transcribes *javac* as "Java C"; the
   error survives into generated answers even when the model is explicitly
   instructed to correct transcription errors. We measure the rate and
   evaluate a domain-glossary correction step.
3. **Indic tokenization for sparse retrieval.** Standard `\w+` tokenization
   splits Devanagari and Telugu words at combining vowel marks, silently
   degrading BM25 for those scripts. We identify and correct this.
4. **Romanized versus native-script queries.** Students type "java program
   ela compile cheyali", not native script. Multilingual embedding models are
   trained on native script. We evaluate both.

## 6. Evaluation plan

A question set of 40-50 items per lecture: factual, multi-hop, and ~20%
deliberately absent questions that test honest refusal. Each carries a gold
timestamp.

Three systems compared under identical corpus, embedding model, reranker, LLM
and context budget: dense top-k (conventional RAG), hybrid top-k (BM25 + dense,
RRF, rerank), and LEAP-RAG. Questions are split into a development set (for
tuning SSIM thresholds, chunk sizes and LEAP weights) and a test set used once
for the reported results.

Metrics — retrieval: precision@k, recall@k, MRR, nDCG@k, temporal IoU,
grounding within ±15 s. Evidence path: path length, evidence coverage of the
gold spans, redundancy, temporal coherence (by construction 1.0 for LEAP-RAG;
reported to describe the baselines). Answer quality: faithfulness, answer
relevance, context relevance, and — with reference answers — correctness and
completeness (RAGAS definitions, independently implemented; judge validated
against hand scores on a sample); citation validity and precision; correct and
false refusal rates. Cost: preprocessing time per lecture-minute, query latency.

Differences are tested per question with a paired bootstrap 95% confidence
interval and the Wilcoxon signed-rank test, overall and by question type.
A secondary ablation compares dense / BM25 / hybrid retrieval, with and without
reranking, on fixed-size and slide-aware chunks. Where comparable, results are
discussed alongside the published scores of Hemmat et al. (verify the figures
against the paper before quoting them).

## 7. Deliverables

1. Working system: ingestion pipeline, retrieval library, LEAP-RAG evidence-path
   module, a ChatGPT-style student chat app (history, PDF export), a research
   console with an evidence-path inspector, and a test suite
2. Annotated evaluation dataset for NPTEL lectures
3. Results with ablation tables and comparison to published work
4. Project report and a paper draft

## 8. Current status

Implemented: lecture ingestion from YouTube or local files (captions or
Whisper), SSIM slide detection, slide-aware chunking, hybrid retrieval with
reranking, the LEAP-RAG evidence-path stage, grounded answering with citation
checking and insufficient-evidence refusal, cross-lingual answering in 11
languages, offline fallback, the web application, and the evaluation and
significance-testing workflow. An automated test suite covers the pipeline
offline.

Remaining: verification of the full system with the real models on the target
hardware, the annotated evaluation set, LEAP weight tuning on the development
split, and the quantitative study. No comparative results exist yet.

## 9. Feasibility

Hardware: one 4-core laptop, no GPU. Software: entirely free and open source;
the hosted LLM is used within a free tier. Data: publicly available NPTEL
lectures. The highest-effort item is manual question annotation, which is
already underway.

## 10. Key references

1. Hemmat et al. (2025), CSICC — DOI 10.1109/CSICC65765.2025.10967455
2. Lewis et al. (2020), *Retrieval-Augmented Generation*, NeurIPS
3. Jeong et al. (2025), *VideoRAG*, Findings of ACL
4. Radford et al. (2023), *Whisper*, ICML
5. Es et al. (2024), *RAGAS*, EACL
6. Bhogale et al. (2023), *Vistaar*, Interspeech, 4384-4388
7. Cormack et al. (2009), *Reciprocal Rank Fusion*, SIGIR
8. Wang et al. (2004), *SSIM*, IEEE TIP 13(4)
9. Carbonell & Goldstein (1998), *MMR diversity-based reranking*, SIGIR
10. Pan et al. (2017), *Prerequisite Relation Learning for Concepts in MOOCs*, ACL, 1447-1456

Full BibTeX in `references.bib`. Verify each entry on Google Scholar before
submission.
