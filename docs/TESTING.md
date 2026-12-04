# Testing

```bash
cd lecture-rag && source venv/bin/activate
python3 -m pytest                 # whole suite, offline, ~10 s on a laptop
python3 -m pytest tests/test_leap_path.py -v
```

No network, API keys, GPU or model downloads are needed. The suite uses:

- `fixtures/make_synthetic.py` — two **hand-written** lectures (deadlocks with a
  deliberate prerequisite → definition → example structure and a near-duplicate
  recap; paging as an unrelated second lecture) and 11 questions.
- `embedders.HashEmbedder` — deterministic lexical hashing in place of BGE.
- `FakeCrossEncoder` — scores pairs by shared content terms (logit = 3·shared − 6).
- A fake LLM function returning a fixed, citation-bearing answer.
- Generated MP4 files for real SSIM runs (OpenCV writes them during the test).

| File | Covers |
|---|---|
| `test_preprocessing.py` | transcript cleaning, caching, empty audio, caption parsing, URL/file validation, local-file ingestion end to end (Whisper mocked, real SSIM and index build), SSIM on generated video (cursor ignored, threshold behaviour, static video, corrupt file) |
| `test_retrieval.py` | chunking regressions (single segment, transcript after last slide, no slides), slide references, long-slide splitting, dedup, unique ids, Indic tokenizer, RRF formula, dense/BM25/hybrid scores, lecture filter, rerank order, rerank failure, dimension mismatch, inconsistent/corrupt/missing index |
| `test_leap_path.py` | concept terms, roles, sentence coverage, anchor, lecture order, prerequisite before example, expansion beyond candidates, relevance floor (no cross-topic padding), small-pool normalisation, redundancy rejection, max segments and word budget, explanations, cross-encoder relevance, weights degenerate to top-k |
| `test_pipeline.py` | timestamp links (YouTube variants, other URLs, local), context order and budget, all three methods end to end, YouTube link + slide on evidence, insufficient-evidence refusal *without* calling the LLM, LLM refusal, invalid citations, generation errors, OpenAI-compatible backend (success, 429 retry, 401 without leaking the key, missing config), auto fallback, metric formulas by hand, evaluation outputs, judge failures |
| `test_experiment.py` | stratified deterministic split, bootstrap/Wilcoxon on known cases, win/tie/loss directions, end-to-end run + analysis, failed reranker not reported as used, tuning grid with cached retrieval, refusal to tune on a test split, `verify_setup.py --quick` |
| `test_study.py` | study mode: the resource → deadlock → circular-wait chain, first-taught explanation preferred over a recap, contiguous bounded passage, not-covered without an LLM call, LLM titles, LLM failure keeps the structure, lecture filter |
| `test_make_questions.py` | drafted question types and gold spans, multihop parts genuinely separate, spread over the lecture, evaluator-compatible output, model errors skipped |
| `test_notes.py` | revision notes use their own instructions (not the Q&A rules), parse JSON wrapped in text, survive unparseable replies, translation |
| `test_pdf.py` | generated PDFs (plain page, chart image page, formula + table page): vision model used only where needed, page slots and images, source metadata and junk titles, no vision model available, page labels, PDF through ingest to the LEAP answer with the figure text searchable, vision model choice |
| `test_server.py` | the React app's server: streamed answer events, chat saved and follow-ups, new chat on the newest lecture, rename / truncate / delete, PDF / Markdown / ZIP exports, video byte-range seeking, slide at a time, uploads as background jobs, voice transcription, empty question and no-lecture states |
| `test_chat_app.py` | the chat app run headlessly: welcome, streamed answer saved with title and sources, follow-up context, overview, labelled general answer, Study style, new chat and reopening, no-lecture state |
| `test_history.py` | chat storage, damaged files skipped, unsafe ids rejected, Markdown export, valid PDF with clickable timestamp links, ZIP of all chats |
| `test_streaming.py` | streaming for Groq and OpenAI-compatible endpoints (incl. ones that ignore streaming), fallback only before the first piece, streamed answer identical to the normal one |
| `test_tutor.py` | what kind of message it is (real student phrasings, typos), follow-ups only without their own subject, coverage line, lecture subject for general answers, topic list |
| `test_assistant.py` | whole-video question detection (and concept questions left alone), overview topics snapped to real timestamps and cached, labelled general answers, strict mode unchanged |
| `test_start.py` | the launcher: right PyTorch build per OS (Windows/macOS/Linux, simulated), install skipped when unchanged, network/proxy help on failure, missing venv module explained, bundled ffmpeg used when none is installed, `.env` updated without losing other lines, Google Drive folder detection (macOS/Linux), the setup wizard (Groq + Drive, OpenAI-compatible with retry, skip, input ending, giving up after 3 failed key tests), Colab link from a GitHub remote, never touching the real `.env` |
| `test_app.py` | the real Streamlit app run headlessly (`streamlit.testing.AppTest`): loads, answers with each method, compare tab, no-index state, Study tab including the "Study this →" follow-up |

The key LEAP tests were checked by deliberately breaking the code
(disabling redundancy rejection, the relevance floor, chronological ordering,
expansion, the slide-tail fix, the evidence gate, small-pool normalisation,
the answer display, the tuning cache, honest reranker reporting): each break
made the corresponding test fail.

## Not covered by automated tests

Run `python3 verify_setup.py --whisper` on your machine: it loads the real
models and checks they behave sensibly, and tests your LLM key.

- Real model quality: BGE / E5 embeddings, the MiniLM cross-encoder, Whisper.
- yt-dlp downloads and real YouTube captions (network, changes often).
- A real LLM provider. Check with
  `python3 stage4_ask.py --index index_slide --q "..." --show-chunks`.
- Upload widget and background ingestion inside the browser.
- Groq Whisper transcription.

Manual smoke test after installing models:

```bash
python3 ingest.py --file path/to/short_lecture.mp4 --whisper-model tiny
python3 stage4_ask.py --index index_slide --q "<something the lecture explains>" --show-chunks
streamlit run app.py
```
