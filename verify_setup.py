#!/usr/bin/env python3
"""
Check that everything LEAP-RAG needs actually works on THIS machine.

The automated tests run offline with stand-in models. This script checks the
real ones: system tools, packages, the embedding model, the cross-encoder,
Whisper, your LLM key, and your built indexes - and says how to fix each
failure.

    python3 verify_setup.py              # everything except Whisper
    python3 verify_setup.py --whisper    # also load Whisper and transcribe a test clip
    python3 verify_setup.py --quick      # tools, packages and config only (no downloads)
    python3 verify_setup.py --skip-llm   # do not call the LLM

First run downloads the models (~130 MB embeddings, ~90 MB reranker).
Exit code 0 = no failures (warnings allowed).
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import config

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
results = []


def report(name, status, detail="", hint=""):
    results.append({"check": name, "status": status, "detail": detail, "hint": hint})
    mark = {"PASS": "✓", "WARN": "!", "FAIL": "✗", "SKIP": "-"}[status]
    print(f"  {mark} {status:4s}  {name:28s} {detail}")
    if hint and status in (WARN, FAIL):
        print(f"{'':38s}fix: {hint}")


def check(name, hint=""):
    """Decorator: run a check, turning an unexpected exception into FAIL."""
    def wrap(fn):
        def run(*a, **k):
            try:
                fn(*a, **k)
            except Exception as e:
                missing = isinstance(e, ImportError) or "not installed" in str(e)
                report(name, FAIL, f"{type(e).__name__}: {str(e)[:160]}",
                       "python start.py --reinstall"
                       if missing else hint)
        return run
    return wrap


# ---------------------------------------------------------------- tools / packages

def check_tools():
    v = sys.version_info
    report("python", PASS if v >= (3, 10) else FAIL, f"{v.major}.{v.minor}.{v.micro}",
           "Python 3.10+ is required (Ubuntu 24.04 ships 3.12)")
    report("ffmpeg", PASS if shutil.which("ffmpeg") else FAIL,
           shutil.which("ffmpeg") or "not found", "sudo apt install -y ffmpeg")
    if shutil.which("yt-dlp"):
        js = next((r for r in ("deno", "node", "bun", "qjs") if shutil.which(r)), None)
        report("yt-dlp", PASS if js else WARN,
               "found" + (f", JS runtime: {js}" if js else ", no JavaScript runtime"),
               "YouTube downloads need a JS runtime: sudo apt install -y nodejs")
    else:
        report("yt-dlp", WARN, "not found (URL ingestion unavailable)", "pip install yt-dlp")


PACKAGES = [("numpy", True), ("faiss", True), ("rank_bm25", True), ("cv2", True),
            ("skimage", True), ("sentence_transformers", True), ("torch", True),
            ("faster_whisper", False), ("streamlit", True), ("requests", True),
            ("dotenv", False), ("pdfplumber", False), ("groq", False),
            ("matplotlib", False), ("scipy", False), ("pytest", False)]


def check_packages():
    for mod, required in PACKAGES:
        try:
            m = importlib.import_module(mod)
            extra = ""
            if mod == "torch":
                extra = f", CUDA {'available' if m.cuda.is_available() else 'not used (CPU, fine)'}"
            report(f"import {mod}", PASS, getattr(m, "__version__", "ok") + extra)
        except Exception as e:
            report(f"import {mod}", FAIL if required else WARN, type(e).__name__,
                   "python start.py --reinstall"
                   + ("; scipy is needed only for Wilcoxon p-values" if mod == "scipy" else ""))


# ---------------------------------------------------------------- config

def check_config():
    env = config.PROJECT_ROOT / ".env"
    import llm
    order = llm.auto_order()
    if env.exists():
        report(".env", PASS, str(env))
    elif any(b != "ollama" for b in order):
        report(".env", PASS, "not needed - keys come from the environment (e.g. Colab Secrets)")
    else:
        report(".env", WARN, "missing", "cp .env.example .env  and add an LLM key")
    configured = [b for b in order if b != "ollama"]
    report("LLM configured", PASS if configured else WARN,
           f"auto order: {' -> '.join(order)}",
           "set LLM_BASE_URL/LLM_API_KEY/LLM_MODEL or GROQ_API_KEY in .env, or install Ollama")
    for d in (config.DATA_DIR, config.LECTURES_DIR, config.INDEX_ROOT):
        ok = d.exists() and d.is_dir()
        report(f"dir {d.name}/", PASS if ok else WARN, str(d), f"mkdir -p {d}")


# ---------------------------------------------------------------- models

@check("embedding model", "first use downloads from huggingface.co - check the connection")
def check_embedding():
    import numpy as np
    from embedders import EMBED_MODELS, load_embedder
    key = config.EMBED_KEY if config.EMBED_KEY in EMBED_MODELS else "en"
    if key == "hash":
        report("embedding model", WARN, "EMBED_KEY=hash is the TEST embedder",
               "set EMBED_KEY=en (or multi) for real runs")
        return
    cfg = EMBED_MODELS[key]
    t0 = time.time()
    m = load_embedder(cfg["name"])
    q = m.encode([cfg["query_prefix"] + "what is circular wait?"], normalize_embeddings=True)
    p = m.encode([cfg["passage_prefix"] + t for t in (
        "Processes form a cycle, each one waiting for a resource held by the next process.",
        "Paging divides physical memory into fixed size frames.")], normalize_embeddings=True)
    sims = (np.asarray(p) @ np.asarray(q)[0]).tolist()
    ok = sims[0] > sims[1]
    report("embedding model", PASS if ok else FAIL,
           f"{cfg['name']} dim {q.shape[1]} ({time.time() - t0:.1f}s); paraphrase "
           f"{sims[0]:.3f} > unrelated {sims[1]:.3f}" if ok else
           f"paraphrase {sims[0]:.3f} <= unrelated {sims[1]:.3f}",
           "the model loaded but ranks wrongly - wrong model or prefixes?")


@check("cross-encoder", "first use downloads from huggingface.co - check the connection")
def check_reranker():
    from sentence_transformers import CrossEncoder
    t0 = time.time()
    ce = CrossEncoder(config.RERANKER_MODEL, max_length=512)
    q = "What is a deadlock?"
    rel, irr = [float(s) for s in ce.predict([
        (q, "A deadlock is a situation where a set of processes wait forever for "
            "resources held by each other."),
        (q, "The effective access time depends on the TLB hit ratio.")])]
    ok = rel > irr
    report("cross-encoder", PASS if ok else FAIL,
           f"{config.RERANKER_MODEL.split('/')[-1]} ({time.time() - t0:.1f}s); "
           f"relevant {rel:+.2f} vs irrelevant {irr:+.2f}",
           "reranker scores look inverted")
    floor = config.MIN_RERANK_LOGIT
    if ok and not (irr < floor < rel):
        report("MIN_RERANK_LOGIT", WARN,
               f"{floor} is not between these scores ({irr:+.2f} .. {rel:+.2f})",
               "calibrate MIN_RERANK_LOGIT with your 'absent' dev questions")
    elif ok:
        report("MIN_RERANK_LOGIT", PASS, f"{floor} separates this example pair "
               "(still calibrate on your dev set)")


@check("whisper", "pip install faster-whisper; first use downloads the model")
def check_whisper():
    from faster_whisper import WhisperModel
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "tone.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=2", "-ar", "16000", "-ac", "1",
                        str(wav)], check=True)
        from stage1_transcribe import load_wav, pick_device
        device, compute = pick_device()
        t0 = time.time()
        model = WhisperModel("tiny", device=device, compute_type=compute)
        segs, info = model.transcribe(load_wav(wav), vad_filter=True)   # same path as stage 1
        list(segs)
    report("whisper", PASS, f"faster-whisper tiny ran on {device} ({time.time() - t0:.1f}s); "
           f"use WHISPER_MODEL={config.WHISPER_MODEL} for real lectures")


def check_llm():
    import llm
    for name in llm.auto_order():
        t0 = time.time()
        try:
            out = llm.complete("You are a test endpoint.", "Reply with exactly: OK",
                               backend=name, max_tokens=5)
            if not (out or "").strip():
                raise RuntimeError("the model returned an empty reply")
            report(f"LLM {name}", PASS, f"replied {out.strip()[:20]!r} in "
                   f"{time.time() - t0:.1f}s (model {llm.DEFAULT_MODELS.get(name)})")
            return
        except Exception as e:
            report(f"LLM {name}", WARN if name == "ollama" else FAIL, str(e).splitlines()[0][:150],
                   "check .env (key, base URL ending in /v1, model name)" if name != "ollama"
                   else "optional offline backend: ollama serve && ollama pull qwen2.5:3b-instruct")
    report("LLM (any)", FAIL, "no backend answered",
           "answers cannot be generated; retrieval still works (--retrieval-only)")


# ---------------------------------------------------------------- data / indexes

def check_indexes(load_models=True):
    idxs = sorted(p for p in config.INDEX_ROOT.glob("index_*") if (p / "index.faiss").exists())
    if not idxs:
        report("indexes", WARN, f"none under {config.INDEX_ROOT}",
               "python3 ingest.py --url ... (or stage3_index.py --chunking slide)")
    for p in idxs:
        meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
        if "hash" in str(meta.get("embed_model")):
            report(f"index {p.name}", WARN, "built with the TEST hash embedder",
                   f"rebuild: python3 stage3_index.py --chunking ... --out {p.name}")
            continue
        chunks = json.loads((p / "chunks.json").read_text(encoding="utf-8"))
        if chunks and "slide_key" not in chunks[0]:
            report(f"index {p.name}", WARN, "built by the old version",
                   "rebuild it (UPGRADING.md) - the old slide chunking lost transcript text")
            continue
        if not load_models:
            report(f"index {p.name}", PASS, f"{len(chunks)} chunks (not loaded: --quick)")
            continue
        try:
            from retrieval import Retriever
            r = Retriever(p, verbose=False)
            hits, _ = r.retrieve("introduction", mode="hybrid", candidates=3)
            report(f"index {p.name}", PASS, f"{len(r.chunks)} chunks, {len(r.video_ids)} "
                   f"lecture(s), {meta.get('embed_model')}, query OK ({len(hits)} hits)")
        except Exception as e:
            report(f"index {p.name}", FAIL, str(e)[:160], "see docs/TROUBLESHOOTING.md")

    lectures = sorted(d for d in config.DATA_DIR.glob("*") if d.is_dir())
    for d in lectures:
        has = {f: (d / f).exists() for f in ("transcript.json", "slides.json", "source.json")}
        st = PASS if has["transcript.json"] else WARN
        report(f"lecture {d.name}"[:28], st,
               ", ".join(f"{k.split('.')[0]} {'yes' if v else 'no'}" for k, v in has.items()),
               f"python3 ingest.py --file lectures/{d.name}.mp4")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="no model loading or downloads")
    ap.add_argument("--whisper", action="store_true", help="also test Whisper")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--json", metavar="PATH", help="also write the results as JSON")
    args = ap.parse_args()

    print("\n[tools]"); check_tools()
    print("\n[packages]"); check_packages()
    print("\n[configuration]"); check_config()
    print("\n[models]")
    if args.quick:
        report("models", SKIP, "--quick")
    else:
        check_embedding()
        check_reranker()
        check_whisper() if args.whisper else report("whisper", SKIP, "add --whisper to test")
    print("\n[LLM]")
    if args.skip_llm or args.quick:
        report("LLM", SKIP, "--skip-llm / --quick")
    else:
        check_llm()
    print("\n[indexes and lectures]"); check_indexes(load_models=not args.quick)

    n = {s: sum(1 for r in results if r["status"] == s) for s in (PASS, WARN, FAIL, SKIP)}
    print(f"\n{n[PASS]} passed, {n[WARN]} warnings, {n[FAIL]} failed, {n[SKIP]} skipped")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    sys.exit(1 if n[FAIL] else 0)


if __name__ == "__main__":
    main()
