# Running this on Ubuntu 24.04 LTS

Verified against Ubuntu 24.04.4 LTS with Python 3.12.3, CPU only.

---

## 1. System packages

Ubuntu 24.04 ships Python 3.12, which is what we want — do not install a
different Python version. But `venv` and `pip` are separate packages, and
`python3 -m venv` fails with a confusing "ensurepip is not available" error
if they are missing.

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg
```

Verify:

```bash
python3 --version     # 3.12.x
ffmpeg -version       # must print version info
nproc                 # how many CPU cores you have - remember this number
```

Note there is no `python` command on Ubuntu, only `python3`. Every command in
this project uses `python3`.

---

## 2. Virtual environment (not optional on 24.04)

Ubuntu 24.04 enforces PEP 668. If you run `pip install` outside a venv you get:

```
error: externally-managed-environment
```

That is Ubuntu protecting its own Python from being broken by pip. Do **not**
work around it with `--break-system-packages` — just use the venv.

```bash
cd lecture-rag
python3 -m venv venv
source venv/bin/activate
```

Your prompt now starts with `(venv)`. Every time you open a new terminal to
work on this project, run `source venv/bin/activate` again. Forgetting this is
the number one cause of `ModuleNotFoundError`.

---

## 3. Install PyTorch CPU FIRST — this step saves you ~3GB

This matters and it is easy to miss.

`sentence-transformers` depends on PyTorch. The default PyTorch wheel on PyPI
is the CUDA build, so a plain `pip install -r requirements.txt` will download
the whole NVIDIA stack — `cuda-toolkit`, `cudnn`, `cublas`, `cusparse`,
`nccl`, `triton` — around **3GB of GPU libraries that will never run on your
laptop.**

Install the CPU-only build first, and pip will then treat the requirement as
already satisfied:

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

That is roughly 200MB instead of 3GB. Then:

```bash
pip install -r requirements.txt
```

Sanity check — this must print `False`, and that is correct and expected:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 4. API key

```bash
cp .env.example .env
nano .env
```

Paste your free key from https://console.groq.com. `.env` is already in
`.gitignore` — never commit it, never screenshot it into your report.

---

## 5. Run

```bash
python3 fetch_lecture.py "https://www.youtube.com/watch?v=XXXXXXXX" --name os_lec08
python3 stage1_transcribe.py --video lectures/os_lec08.mp4
python3 stage2_slides.py     --video lectures/os_lec08.mp4
python3 stage3_index.py      --chunking fixed
python3 stage4_ask.py        --index index_fixed --show-chunks
```

Start with a **15-minute** lecture. You can skip stage 2 on the first pass —
transcript-only Q&A does not need slides.

---

## Speeding up Whisper on your CPU

On a 4-core machine, let `faster-whisper` use all four when you are running
unattended — do not cap it. Only cap it if you need the laptop for other work
while it transcribes:

```bash
OMP_NUM_THREADS=2 python3 stage1_transcribe.py --video lectures/os_lec08.mp4
```

That roughly doubles the transcription time but keeps the machine usable.

RAM matters too. Whisper `small` needs about 2GB free with int8. If you have
8GB total and a browser open, close the browser before a long run — swapping
will make it far slower than the numbers below.

---

## Timing on Ubuntu, CPU only

### One-time preprocessing, per 15-minute lecture

Times below are for a **4-core** CPU. More cores scale this down roughly
linearly for the Whisper step.

| Step | Time (4 cores) |
|---|---|
| `fetch_lecture.py` | 1-3 min (your internet) |
| audio extraction | 10-20 sec |
| Whisper `base` | 3-5 min |
| Whisper `small` | 8-15 min |
| Whisper `medium` | 30-50 min — avoid on 4 cores |
| `stage2_slides.py` | 2-4 min |
| `stage3_index.py` | 15-40 sec |

**Roughly 12-25 minutes per 15-minute lecture using `small`.** A 50-minute
lecture is 40-80 minutes. Ten full-length lectures is 8+ hours — that is a
real overnight job, not a figure of speech.

If that becomes your bottleneck, Groq serves Whisper large-v3-turbo on the
same free API key at roughly 200x real time. Ten lectures becomes minutes
instead of hours. Run Whisper locally first so you understand what it does and
can write about it, then switch for the bulk run.

First run adds a few minutes for model downloads: Whisper `small` is ~500MB,
the embedding model ~130MB. Cached afterwards under `~/.cache/`.

### Per question — what the demo audience waits for

| Step | Time |
|---|---|
| Embed the question | 20-60 ms |
| FAISS search | under 5 ms |
| Groq generates the answer | 1-2 sec |
| **Total, warm** | **~1.5-3 sec** |

The first question of each session takes 10-20 seconds extra while the
embedding model loads into RAM. Once you build the Streamlit UI, cache it with
`@st.cache_resource` and only the very first query pays that.

---

## When it breaks

**`error: externally-managed-environment`**
The venv is not active. Run `source venv/bin/activate`.

**`ensurepip is not available`**
`sudo apt install -y python3-venv`

**`ModuleNotFoundError` right after a successful install**
The venv is not active. Check for `(venv)` in your prompt.

**`ffmpeg: command not found`**
`sudo apt install -y ffmpeg`

**yt-dlp HTTP 403 / "unable to download video data"**
YouTube changed something. This happens often:
```bash
pip install -U yt-dlp
```

**Disk filling up**
Model caches live in `~/.cache/huggingface/` and `~/.cache/torch/`. The
`audio.wav` files under `data/*/` are safe to delete once `transcript.json`
exists — they are just intermediates.

**Whisper unbearably slow**
Sanity-check the pipeline with `--model base` first, then move to `small`.
Only use `medium` if technical terms are genuinely garbled.

**Answers wrong, or "wasn't covered in the indexed lectures"**
Run with `--show-chunks` and read what came back. If the retrieved text does
not contain the answer, the problem is retrieval, not the LLM. Try `--k 8`, or
rebuild with a different `--target-words`. Debug retrieval first, always.
