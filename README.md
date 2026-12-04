# LEAP-RAG — Lecture Evidence-Aware Path Retrieval for Interactive Learning

Ask a question about a recorded lecture. Get an answer grounded in a **coherent
path of lecture evidence** (prerequisite → core idea → example, in the order it
was taught), with the slide that was on screen and a jump-to-timestamp link for
every piece of evidence.

Runs on a CPU-only laptop with free models. Only the final answer-writing step
needs a network LLM, and that can be swapped for local Ollama.

![LEAP-RAG architecture](docs/architecture.png)

**Start here:** install Python 3.10–3.13, download this project, then run
`python start.py` (Windows: double-click `start.bat`, macOS: `start.command`). It
installs everything, asks for your AI key and where to keep your chats, and opens
the chat in your browser. No install: [open it in Google Colab](#no-install-google-colab).
Details in [Quick start](#quick-start-windows-macos-linux).

---

## Abstract

Students revise from long lecture videos, but keyword search and conventional
retrieval-augmented generation (RAG) return isolated chunks ranked by score.
Those chunks often lack the prerequisite that makes the answer understandable,
repeat each other, and reach the language model as jump cuts out of teaching
order. LEAP-RAG keeps a standard hybrid retrieval front end (FAISS dense search
+ BM25, Reciprocal Rank Fusion, cross-encoder reranking over slide-aware,
timestamped chunks) and adds an **evidence-path construction** stage that
selects a bounded sequence of segments by semantic relevance, conceptual
relationship, temporal order and redundancy control, then orders them as the
lecture taught them. Answers cite the numbered evidence; every citation maps to
a timestamp and a slide so a student can verify it against the original
lecture. The system is evaluated against dense-only and hybrid top-k RAG under
identical corpus, model and context budget.

## Problem statement and motivation

- Lecture video is not searchable. Revising one concept means scrubbing a
  50-minute timeline.
- Conventional RAG picks the top-k chunks independently. It can return three
  recaps of the same definition and miss the earlier segment that introduced
  the concept the answer depends on.
- An LLM answer is only useful for learning if the student can check it. Every
  claim should lead back to a moment in the lecture.

## Objectives

1. Answer natural-language questions about lectures using only lecture content.
2. Select evidence as a coherent, ordered path rather than independent chunks.
3. Return timestamps, slide references and playable links for every source.
4. Refuse honestly when the lectures do not contain the answer.
5. Run on commodity CPU hardware with free models; answer in 11 languages.
6. Measure the effect of the evidence path against fair baselines.

## Existing approaches and their limitations

| Approach | Limitation addressed here |
|---|---|
| Keyword search in transcripts | misses paraphrase; returns a moment, not an explanation |
| Dense top-k RAG | independent chunks; redundancy; ranked (not taught) order |
| Hybrid top-k RAG (BM25+dense, RRF, rerank) | better candidates, same independent-chunk selection |
| Slide-aware chunking (Hemmat et al., 2025) | better chunk boundaries; selection still top-k |

## What is established and what is the contribution

| Component | Status |
|---|---|
| Whisper ASR, SSIM, FAISS, BM25, RRF, cross-encoders | established techniques, used as published |
| Slide-aware chunking | established (Hemmat et al., 2025); reimplemented for CPU with word-budget merging |
| Integration: CPU-only, free models, Indian-language answers, timestamp/slide grounding | system contribution |
| Prerequisite signal from first-introduction order | follows Pan et al. (ACL 2017), who used such ordering features to learn concept prerequisites in MOOCs |
| **Evidence-path construction** (`leap_path.py`): using relevance, prerequisite and teaching-order signals to select and order evidence at question time | **the specific contribution under investigation** |

The evidence-path stage is a transparent heuristic. Its weights are starting
values, not tuned or validated; whether it helps is an empirical question the
evaluation must answer.

---

## Pipeline

| # | Stage | File |
|---|---|---|
| 1 | Input: YouTube/NPTEL URL or local file, validation, metadata | `ingest.py`, `fetch_lecture.py` |
| 2 | Transcript: published captions, else Whisper (local or Groq); cleaned, cached | `ingest.py`, `stage1_transcribe.py` |
| 3 | Slides: frame sampling + SSIM change detection, stable slide keys | `stage2_slides.py` |
| — | (optional) clean slide text from the lecture PDF | `stage10_pdf.py` |
| 4 | Slide-aware chunking (slide + speech over it, merged/split by word budget) | `stage3_index.py` |
| 5 | Embeddings (BGE-small / multilingual-E5) → FAISS `IndexFlatIP` | `stage3_index.py`, `embedders.py` |
| 6 | BM25 over the same chunks (Indic-safe tokenizer) | `retrieval.py` |
| 7 | Reciprocal Rank Fusion, `1/(60+rank)` | `retrieval.py` |
| 8 | Cross-encoder reranking (MiniLM, CPU) | `retrieval.py` |
| 9 | **LEAP-RAG evidence path** | `leap_path.py` |
| 10 | Context assembly: ordered, budgeted, traceable excerpts | `pipeline.py` |
| 11 | Grounded generation with citations, insufficient-evidence refusal | `llm.py`, `pipeline.py` |
| 12 | Answer + explanation + evidence + slide + timestamp link | `pipeline.py`, `app.py`, `stage4_ask.py` |

Full detail, including the scoring formula: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

### The web app (React) - the default

`python start.py` opens a chat in the style of ChatGPT / Claude at http://localhost:8501,
served by `server.py` (FastAPI) from the prebuilt `web/dist` - no Node.js needed to use it.

- Chats in a sidebar (search, grouped by date, rename, delete); **New chat** (Ctrl+K).
- Answers stream in word by word; **Stop** (Esc) keeps what was written; **Copy**,
  **Regenerate**, **Read aloud** on answers; **Edit** and resend a question.
- **Ask by voice**: the browser's speech recognition (Chrome, Edge), otherwise the
  recording is transcribed by Whisper (`/api/transcribe`).
- **Light / dark / system** theme; works on phones.
- Every answer has **timestamp chips**: click one to watch that moment inside the chat - the
  slide and the video, seeking to that time (YouTube or your uploaded file).
- **🧭 Learning path** and **🔍 Why these parts?** (the four LEAP-RAG scores per part).
- **📊 How Dense, BM25, Hybrid and LEAP-RAG handled this question**, under every answer:
  estimated relevance, question coverage, redundancy, teaching order, concept links and the
  learning path, measured the same way for all four (`live_compare.py`; no extra model calls;
  `LEAP_LIVE_COMPARE=0` turns it off).
- **Add lecture**: drag and drop a video, see upload and processing progress, then *Chat about it*.
- Download a chat as **PDF** or Markdown, all chats as a **ZIP**.
- **📊 Evaluation results** (sidebar, or http://localhost:8501/#results): every evaluation run on
  screen - LEAP-RAG vs hybrid cards with significance, bar charts of all metrics, the blind
  head-to-head, and each question's answers side by side.

Changing the interface: `cd web && npm install && npm run dev` (http://localhost:5173, talking to
`python server.py`), then `npm run build` to update `web/dist`. The same answering logic
(`engine.py`) drives both this app and the Streamlit chat (`python start.py --classic`).

### PDFs: notes, textbook chapters, slides

Add a PDF exactly like a lecture (web app **Add lecture**, Streamlit sidebar, Colab step 7, or
`python start.py --add notes.pdf`). Each page is read with its text; pages with **images or
graphs, formulas, tables, or scanned text** are also read by a **vision model** (Groq's, chosen
from those your account offers - `VISION_MODEL` in `.env` overrides; `LEAP_PDF_VISION=all|off`),
which writes formulas in LaTeX and describes figures. Pages then work like slides: choose the PDF
in *This chat is about* and answers come **only from it**, explained simply, with formulas rendered,
citing **p. 7** chips that show the page. Code: `pdf_ingest.py`.

### The chat app (for students)

```bash
streamlit run chat_app.py        # http://localhost:8501   (in Colab: notebook step 12)
```

A ChatGPT-style chat over your lectures. Each chat is about one lecture (a new
chat starts on the newest one; switch in the sidebar). Answers appear word by word.

- **A concept question gets the LEAP-RAG answer**, built from the real evidence path
  (`leap_path.py`: relevance, concept links, teaching order, redundancy): a simple
  explanation written from the path with [n] citations; the **🧭 learning path** (each
  part with its role and timestamp, in teaching order); **🔍 Why these parts?** showing
  each part's four scores; **learn this first** (earlier
  topics, with timestamps); **where the lecturer explains it**, with the full passage;
  **comes next**. If the lecture only mentions the topic, a short general-knowledge
  explanation follows, clearly marked and interpreted in the lecture's subject.
  *Lecturer's words only* in the sidebar shows exactly what was said, no rewording.
- **Finding the topic**: the full question first, then just its subject words
  ("...imp topics are indexes lets learn them" -> "indexes"), then the lecture's own
  topic list - before ever saying "not covered".
- **Whole-lecture requests**: "what does it contain" gives topics with timestamps;
  "summarize in detail" gives section-by-section notes; "summary in 5 points" (or any
  style) follows your wording. Overview and notes are prepared in the background
  when a lecture is opened, so they answer instantly.
- **▶ Watch here** under every answer: pick a moment and see its slide and the video
  from that time, inside the chat ("play it", "show the slide" open it directly).
- **Questions about the system** ("how does LEAP-RAG work", "how is this different from
  normal RAG") get an explanation of the method; **a time in the question** ("what does he
  say at 11:10") opens the lecturer's explanation at that moment; **practice requests**
  ("give me 5 interview questions", "quiz me") and open questions ("what should I focus
  on") are answered from the whole lecture's notes.
- **"Make it simplified", "shorter", "in points", "explain in Hindi", "again"** re-explain the
  previous answer from the same lecture parts (or restyle the previous summary) - never a new search.
- Greetings get a short reply; follow-ups ("give an example", "what should I learn
  first for this") use the previous question; questions about the lecture that find
  nothing show the lecture's topics, never a general answer.
- **History**: chats are saved (Colab: `My Drive/leap-rag/work/history`), listed in the
  sidebar, downloadable as **PDF** or Markdown; all chats as a **ZIP**.
- **Add a lecture** from the sidebar; it is processed in the background.

`app.py` remains the research console (method comparison, lecture browser, system view).

### Study mode: learn one concept from the lecture

`study("What is 2NF?")` (notebook), the **📖 Study** tab (web app), or
`python3 stage4_ask.py --study --q "..."` returns:

1. **The lecturer's explanation**: the complete stretch where the concept is
   taught, in the lecturer's own words, from the best-matching segment extended
   while the lecture stays on topic. When an explanation and a later recap match
   equally well, the place where it was **first taught** wins.
2. **Learn first**: earlier segments that **define** terms the explanation uses
   ("A resource is …"), or first introduce them (normalization → 1NF before 2NF).
3. **Comes next**: later segments that build on the terms introduced here.

Each has a timestamp link and slide; an optional AI summary adds key points
and short titles. Code: `study.py`.

### The evidence path in one paragraph

From the reranked candidates, LEAP-RAG (1) adds the neighbours of the top
results and the earlier chunk where a key term was *first introduced*;
(2) scores relevance with the cross-encoder (or dense cosine); (3) picks
segments greedily by `relevance + concept link + temporal continuity −
redundancy`, admitting weakly relevant segments only when they are a
prerequisite or example of a strongly relevant one; (4) orders the result as
the lecture taught it. Each selected segment is labelled (prerequisite / core /
example / continuation / supporting) with the reasons it was chosen, visible in
the app's evidence-path inspector.

---

## Technology stack

Python 3.12 · faster-whisper · yt-dlp · OpenCV + scikit-image (SSIM) ·
sentence-transformers (BGE-small-en-v1.5, multilingual-E5-small,
ms-marco-MiniLM cross-encoder) · FAISS (CPU) · rank-bm25 · Streamlit ·
any OpenAI-compatible LLM endpoint, Groq, or Ollama · pytest.

## Project structure

```
lecture-rag/
├── start.py               launcher for Windows/macOS/Linux: install, setup wizard, open the chat
├── start.bat / start.command / start.sh   double-click / one-word starters
├── server.py              web server for the React app (streaming answers, chats, media, voice)
├── web/                   the React chat app (source in web/src, built app in web/dist)
├── engine.py              the answering engine shared by both chat apps
├── chat_app.py            the Streamlit version of the student chat
├── assistant.py           overview, small talk, labelled general answers
├── tutor.py               the chat's tutor logic: kind of message, follow-ups, LEAP answer prompt, summaries
├── history.py             chat storage and PDF / Markdown / ZIP export
├── app.py                 research console (Study, Ask, Compare, Lectures, Ingest, System)
├── ingest.py              URL/file -> transcript -> slides -> index, background jobs
├── fetch_lecture.py       yt-dlp download + metadata
├── stage1_transcribe.py   Whisper (local / Groq), transcript cleaning, caching
├── stage2_slides.py       SSIM slide detection
├── stage3_index.py        chunking (fixed / slide-aware), embeddings, FAISS
├── retrieval.py           dense, BM25, RRF, reranking
├── leap_path.py           LEAP-RAG evidence path construction
├── pipeline.py            the query pipeline shared by CLI, app and evaluator
├── llm.py                 LLM backends, prompts, answer parsing
├── stage4_ask.py          terminal Q&A
├── stage9_evaluate.py     dense vs hybrid vs LEAP evaluation
├── pdf_ingest.py          PDFs: page text + vision model for figures, formulas, tables, scans
├── study.py               study mode: full explanation + learn first + comes next
├── make_questions.py      drafts an evaluation question set from your lecture
├── run_experiment.py      split -> tune on dev -> final test run
├── analysis.py            paired significance tests over a run
├── verify_setup.py        checks real models, LLM key and indexes on your machine
├── stage10_pdf.py         align lecture slide PDF pages to the video
├── stage11_notes.py       timestamped revision notes
├── config.py              every setting, read from the environment / .env
├── embedders.py           embedding models (+ offline hash embedder for tests)
├── colab/                 LEAP_RAG_Colab.ipynb - run everything on Google Colab
├── fixtures/              SYNTHETIC test lectures and questions (not a benchmark)
├── tests/                 pytest suite (offline, CPU, ~10 s)
├── docs/                  architecture, API, evaluation, testing, troubleshooting, audit
├── data/  lectures/       your processed lectures (git-ignored)
└── index_*/  results/     built indexes and evaluation runs (git-ignored)
```

---

## Quick start (Windows, macOS, Linux)

You need **Python 3.10–3.13** ([python.org](https://www.python.org/downloads/); on
Windows tick *"Add python.exe to PATH"*) and an internet connection the first time.

1. **Get the project**: `git clone https://github.com/<you>/<repo>.git`, or on GitHub
   *Code → Download ZIP* and unzip it.
2. **Start it**, from inside the project folder:

| System | Do this |
|---|---|
| Windows | double-click **`start.bat`**, or in a terminal: `py start.py` |
| macOS | double-click **`start.command`** (first time: right-click → *Open*), or `python3 start.py` |
| Linux | `bash start.sh` or `python3 start.py` (Ubuntu may need `sudo apt install python3-venv` first) |

The first run takes 5–15 minutes. It:

- creates a private environment in `.venv` and installs everything into it
  (the right PyTorch build for your system; nothing is installed system-wide);
- uses a bundled **ffmpeg** if your computer has none (no admin rights needed);
- asks **which AI service** writes the answers - **Groq** (free key at
  console.groq.com/keys), **any OpenAI-compatible service** (OpenAI, OpenRouter,
  Together, LM Studio ...) or **Ollama** offline - **tests your key** and saves it
  in `.env` (never printed; `.env` is git-ignored);
- asks **where to keep your chats**: this computer, your **Google Drive** folder
  (found automatically when *Google Drive for desktop* is installed - Drive then
  syncs your chats to your account) or any folder;
- downloads the search models once (~220 MB) and **opens the chat in your browser**.

Later runs open the chat straight away. Other commands:

```bash
python start.py --add lecture.mp4     # add a lecture (or a YouTube link)
python start.py --setup               # change the AI service or chat folder
python start.py --check               # check that everything works
python start.py --console             # research console (method comparison, system view)
python start.py --colab               # open the project in Google Colab instead
```

Use `python3` instead of `python` on macOS/Linux, `py` on Windows.

### No install: Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<you>/<repo>/blob/main/colab/LEAP_RAG_Colab.ipynb)

Replace `<you>/<repo>` in this link with your GitHub path (or run
`python start.py --colab`, which builds it for you). The notebook contains the
whole project; it asks for your Groq key in Colab's 🔑 Secrets and for Google Drive
access, and step 12 opens the same chat app. Phones and tablets (iOS, Android)
cannot run the project themselves - use Colab in the browser.

### Behind a college or office proxy

If installing fails with `ProxyError` or `407`, the network blocks downloads. Use a
mobile hotspot, or set `HTTPS_PROXY=http://user:password@proxy:port` first.

### Manual install (advanced, Ubuntu)

`./setup.sh` installs system packages with apt, creates `venv/` and runs the tests;
then `source venv/bin/activate` and `streamlit run chat_app.py`.

## Running it

All commands run from `lecture-rag/` with the venv active.

```bash
# 1. add a lecture (captions if published, else Whisper; slides; index)
python3 ingest.py --url "https://www.youtube.com/watch?v=..." --name os_lec01
python3 ingest.py --file ~/Videos/lecture3.mp4                 # local file

# 2a. web app
streamlit run app.py                    # http://localhost:8501

# 2b. terminal
python3 stage4_ask.py --index index_slide --q "Explain circular wait with an example" --show-chunks
python3 stage4_ask.py --index index_slide --method hybrid      # top-k baseline
python3 stage4_ask.py --index index_slide --lecture os_lec01 --json
```

The individual stages still work on their own, e.g. for tuning:

```bash
python3 stage1_transcribe.py --video lectures/os_lec01.mp4 --model small
python3 stage2_slides.py     --video lectures/os_lec01.mp4 --threshold 0.85 --force
python3 stage3_index.py --chunking slide      # and --chunking fixed for the chunking ablation
```

### Example

```
$ python3 stage4_ask.py --index index_slide --q "Explain circular wait with an example" --show-chunks
[1] 02:50 - 03:49  slide 3  prerequisite  first introduces 'circular wait', used in step 2
[2] 03:50 - 04:39  slide 4  core          anchor: most relevant segment
--- answer ---
Circular wait means ... [1]. In the printer/scanner example ... [2].
--- sources ---
*[1] 02:50  https://www.youtube.com/watch?v=...&t=170s
```

(Illustrative output shape; real text depends on your lecture and LLM.)

### Run it on Google Colab (free GPU)

Upload `colab/LEAP_RAG_Colab.ipynb` to Colab (File → Upload notebook), choose a
T4 GPU runtime, add `GROQ_API_KEY` in Colab's 🔑 Secrets, then run the cells in
order. Two ways to provide files:

- **Google Drive** (`USE_DRIVE = True`): put `lecture-rag-leap.zip` and your videos
  in `My Drive/leap-rag/`. Work is saved to Drive and restored automatically.
- **Direct upload** (`USE_DRIVE = False`): step 2 shows a Choose Files button.
  Step 11 downloads `leap-rag-work.zip`; upload it next session to continue.
`ask("...")` and `compare("...")` show answers, evidence paths, slides and the
video at the right timestamp inside the notebook. Upload lecture files rather
than YouTube links: YouTube usually blocks downloads from cloud servers.

### Offline answering

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b-instruct
python3 stage4_ask.py --index index_slide --backend ollama
```

### Answers in Indian languages

```bash
python3 stage3_index.py --chunking slide --embed multi
python3 stage4_ask.py --index index_slide_multi --language Telugu
```

---

## Evaluation

```bash
# 1. draft ~40 questions from your lecture, then REVIEW them (fix or delete bad ones)
python3 make_questions.py --index index_slide --out questions.json
#    (or write them by hand: python3 stage9_evaluate.py --make-template questions.json)
# 2. stratified dev/test split
python3 run_experiment.py split --questions questions.json
# 3. tune LEAP weights on dev only (retrieval metrics, no LLM cost); copy LEAP_* into .env
python3 run_experiment.py tune --questions dev.json --index index_slide
# 4. one final run on test: three systems + ablation + paired significance
python3 run_experiment.py run --questions test.json --index index_slide --ablation
```

Step 4 writes `results/experiment_<timestamp>/EXPERIMENT.md`. Each evaluation run
writes a `results/<timestamp>/` folder with `summary.md`, `summary.csv`,
`per_question.csv`, `raw.json`, `run_config.json` and `summary.png`, and
`python3 analysis.py results/<run>` adds paired bootstrap confidence intervals
and Wilcoxon tests (`analysis.md`, `significance.csv`). Metrics,
fairness controls and the annotation protocol are in
**[docs/EVALUATION.md](docs/EVALUATION.md)**; a report table template is in
[docs/RESULTS_TEMPLATE.md](docs/RESULTS_TEMPLATE.md).

**No results are reported in this repository.** The bundled `fixtures/` are
hand-written synthetic lectures for testing the code paths only.

## Testing

```bash
python3 -m pytest              # offline, no API keys, no model downloads
```

See [docs/TESTING.md](docs/TESTING.md) for what is and is not covered.

---

## Processing speed

- Transcription with `--engine groq` (Groq Whisper API): about a minute for a
  30-minute lecture.
- Slide detection decodes only the video's keyframes when they are at most 5 s
  apart (typical for YouTube/NPTEL files): measured 5.6 s instead of 27 s for
  10 minutes of 720p video. Boundaries are then accurate to within one keyframe
  gap. Other files fall back to one frame per second.
- Transcription and slide detection run at the same time.
- The chat app loads the search models when it opens, so the first question is not slowed down.

## Known limitations

- Evidence-path weights are untuned heuristics. Concept links use lexical
  term statistics, not a knowledge graph; prerequisite detection is "where a
  term first appears", which can be wrong when a lecture mentions a term in
  passing before defining it.
- Temporal coherence of LEAP output is 1.0 by construction; it is reported to
  describe baselines, not as evidence for LEAP.
- SSIM with one global threshold over-segments animated slides and can
  merge template-similar slides; tune per lecture series.
- The PDF export draws Latin, Greek and Cyrillic text; answers in Indian
  scripts are complete in the Markdown export but not in the PDF.
- No OCR of video frames. Slide text comes only from lecture PDFs (`stage10_pdf.py`).
- LLM-as-judge metrics inherit the judge model's biases; validate a sample by hand.
- Published auto-captions can be worse than Whisper on technical terms.
- Whisper `small` on a 4-core CPU runs at roughly 1.5–2× real time.

## Future enhancements

Learned or tuned path weights; definition detection with an NLP parser; OCR of
frames (Tesseract) for lectures without PDFs; CLIP-assisted slide boundaries;
presenter-inset cropping before SSIM; a graph view of the evidence path;
evaluation on the EduViQA dataset for comparison with published scores.

## Related work — cite this

> Hemmat, A., Vadaei, K., Shirian, M., Heydari, M. H., & Fatemi, A. (2025).
> *Adaptive Chunking for VideoRAG Pipelines with a Newly Gathered Bilingual
> Educational Dataset.* 29th CSICC, pp. 1–7. DOI: 10.1109/CSICC65765.2025.10967455

Also: Lewis et al. (2020) RAG; Cormack et al. (2009) RRF; Wang et al. (2004)
SSIM; Radford et al. (2023) Whisper; Carbonell & Goldstein (1998) MMR, the
ancestor of the redundancy term; Pan et al. (2017), *Prerequisite Relation
Learning for Concepts in MOOCs* (ACL), whose first-introduction ordering
features the prerequisite heuristic follows. BibTeX in `references.bib`; reading guide in
`READING_LIST.md`.
