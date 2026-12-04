#!/usr/bin/env python3
"""
LEAP-RAG web server: the API behind the React chat app (web/), plus the built app itself.

    python server.py                      # http://localhost:8501
    python server.py --port 8000 --host 0.0.0.0

Answers come from the same engine as the Streamlit app (engine.py), streamed to the
browser as Server-Sent Events.

    GET    /api/status                       ready?, lectures, chats folder, LLM configured
    GET    /api/lectures                     lectures, newest first (with video kind)
    GET    /api/chats                        saved chats (newest first)
    GET    /api/chats/{id}                   one chat
    PATCH  /api/chats/{id}                   {"title"?, "lectures"?}
    DELETE /api/chats/{id}
    POST   /api/chats/{id}/truncate          {"keep": n}  - drop messages after n (regenerate)
    POST   /api/ask                          {"question", "chat_id"?, "lectures"?, "style"?,
                                              "allow_general"?}  ->  text/event-stream of events
    GET    /api/chats/{id}/export?fmt=pdf|md
    GET    /api/export.zip                   all chats (json + md + pdf)
    POST   /api/upload                       multipart "file" - add a lecture (background job)
    POST   /api/ingest_url                   {"url"} - add a lecture from a link
    GET    /api/jobs                         processing jobs
    GET    /api/video/{lecture}              the lecture video (supports seeking)
    GET    /api/slide/{lecture}?t=SECONDS    the slide on screen at that time
    POST   /api/transcribe                   multipart "audio" - a spoken question as text
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

import config
import history
import ingest
import llm

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web" / "dist"

app = FastAPI(title="LEAP-RAG", docs_url="/api/docs", openapi_url="/api/openapi.json")
_state = {"key": None, "engine": None, "loading": False, "error": None}
_lock = threading.Lock()
_jobs = ingest.JobManager()
_backed = set()


# ---------------------------------------------------------------- engine + store

def _index_dir():
    d = Path(config.INDEX_ROOT) / config.index_dir("slide", config.EMBED_KEY).name
    if (d / "index.faiss").exists():
        return d
    found = sorted(Path(config.INDEX_ROOT).glob("index_slide*"))
    return next((p for p in found if (p / "index.faiss").exists()), None)


def _index_key(d):
    return (str(d), tuple(sorted((f.name, f.stat().st_mtime_ns) for f in d.glob("*") if f.is_file())))


def get_engine():
    """The engine for the current index, reloaded when the index changes (new lecture)."""
    d = _index_dir()
    if d is None:
        return None
    key = _index_key(d)
    with _lock:
        if _state["key"] != key:
            from engine import Engine
            from retrieval import Retriever
            _state["loading"] = True
            try:
                eng = Engine(Retriever(d, verbose=False))
            except Exception as e:
                _state.update(loading=False, error=f"{type(e).__name__}: {e}")
                raise
            _state.update(key=key, engine=eng, loading=False, error=None)
            eng.prepare_in_background(eng.newest_first()[:3])
            threading.Thread(target=_warm, args=(eng,), daemon=True).start()
        return _state["engine"]


def _warm(eng):
    try:                                   # load the reranker now, not on the first question
        eng.retr.rerank_scores("warm up", [eng.retr.chunks[0]], config.RERANKER_MODEL)
    except Exception:
        pass


def store():
    return history.ChatStore(config.HISTORY_DIR)


def _engine_or_409():
    eng = get_engine()
    if eng is None:
        raise HTTPException(409, "No lectures yet - add one first.")
    return eng


def _summary(c):
    return {"id": c["id"], "title": c.get("title", "Chat"), "updated": c.get("updated", ""),
            "lectures": c.get("lectures", [])}


# ---------------------------------------------------------------- status + lectures

def load_in_background():
    """Start loading the search models at once, so the first page load does not wait."""
    def work():
        try:
            get_engine()
        except Exception as e:
            print(f"  could not load the lectures: {e}", flush=True)
    threading.Thread(target=work, daemon=True).start()


@app.get("/api/health")
def health():
    """Cheap check that the server is up (does not load anything)."""
    return {"ok": True}


@app.get("/api/status")
def status():
    d = _index_dir()
    if d is not None and _state["key"] != _index_key(d) and (_state["loading"] or _lock.locked()):
        return {"ready": False, "loading": True, "lectures": [], "history_dir": str(config.HISTORY_DIR),
                "llm_configured": bool(llm.auto_order()), "groq": bool(llm.groq_key())}
    eng = get_engine()
    return {"ready": eng is not None, "loading": False, "lectures": eng.lectures() if eng else [],
            "history_dir": str(config.HISTORY_DIR), "llm_configured": bool(llm.auto_order()),
            "groq": bool(llm.groq_key())}


@app.get("/api/lectures")
def lectures():
    eng = get_engine()
    if not eng:
        return []
    out = []
    for lec in eng.lectures():
        kind, src = eng.video_for(lec["id"])
        video = None
        if kind == "youtube":
            video = {"kind": "youtube", "id": src.rsplit("/", 1)[-1]}
        elif kind == "file":
            video = {"kind": "file", "url": f"/api/video/{lec['id']}"}
        out.append({**lec, "video": video})
    return out


# ---------------------------------------------------------------- chats

@app.get("/api/chats")
def chats():
    return store().list()


def _load(chat_id):
    try:
        return store().load(chat_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "chat not found")


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str):
    return _load(chat_id)


@app.patch("/api/chats/{chat_id}")
def patch_chat(chat_id: str, body: dict = Body(...)):
    c = _load(chat_id)
    if isinstance(body.get("title"), str) and body["title"].strip():
        c["title"] = body["title"].strip()[:100]
    if isinstance(body.get("lectures"), list):
        c["lectures"] = [str(v) for v in body["lectures"]]
    return _summary(store().save(c))


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    store().delete(chat_id)
    return {"ok": True}


@app.post("/api/chats/{chat_id}/truncate")
def truncate_chat(chat_id: str, body: dict = Body(...)):
    c = _load(chat_id)
    keep = max(0, int(body.get("keep", len(c["messages"]))))
    c["messages"] = c["messages"][:keep]
    store().save(c)
    return {"ok": True, "messages": len(c["messages"])}


# ---------------------------------------------------------------- asking

def _sse(event):
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/api/ask")
def ask(body: dict = Body(...)):
    q = str(body.get("question") or "").strip()
    if not q:
        raise HTTPException(400, "question is empty")
    eng = _engine_or_409()
    st = store()
    if body.get("chat_id"):
        chat = _load(body["chat_id"])
    else:
        chat = st.new()
        wanted = body.get("lectures")
        chat["lectures"] = ([v for v in wanted if v in eng.retr.video_ids] if isinstance(wanted, list)
                            else eng.newest_first()[:1])
    if isinstance(body.get("lectures"), list) and body.get("chat_id"):
        chat["lectures"] = [v for v in body["lectures"] if v in eng.retr.video_ids]
    history.ChatStore.add(chat, "user", q)
    style = body.get("style") if body.get("style") in ("Simplified", "Lecturer's words only") else "Simplified"
    allow_general = bool(body.get("allow_general", True))

    def events():
        streamed, done = [], False
        yield _sse({"t": "chat", "chat": {"id": chat["id"], "title": chat.get("title"),
                                          "lectures": chat.get("lectures", [])}})
        try:
            for ev in eng.answer(chat, q, style=style, allow_general=allow_general):
                if ev["t"] == "token":
                    streamed.append(ev["text"])
                if ev["t"] == "done":
                    history.ChatStore.add(chat, "assistant", ev["text"], **ev["msg"])
                    saved = st.save(chat)
                    done = True
                    yield _sse({**ev, "chat": _summary(saved), "index": len(chat["messages"]) - 1})
                else:
                    yield _sse(ev)
        finally:
            if not done:                       # Stop pressed / connection lost: keep what we have
                history.ChatStore.add(chat, "assistant", "".join(streamed) + "\n\n*(stopped)*",
                                      kind="stopped")
                st.save(chat)
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- exports

def _safe_name(title):
    return re.sub(r"[^\w-]+", "_", title or "chat")[:40].strip("_") or "chat"


@app.get("/api/chats/{chat_id}/export")
def export_chat(chat_id: str, fmt: str = "pdf"):
    c = _load(chat_id)
    name = _safe_name(c.get("title"))
    if fmt == "md":
        return Response(history.chat_to_markdown(c), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{name}.md"'})
    return Response(history.chat_to_pdf(c), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})


@app.get("/api/export.zip")
def export_all():
    return Response(history.history_zip(store()), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="leap-rag-chats.zip"'})


# ---------------------------------------------------------------- adding lectures

def _engine_name():
    engine = config.TRANSCRIBE_ENGINE
    return ("groq" if llm.groq_key() else "local") if engine == "auto" else engine


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ingest.VIDEO_EXT | ingest.AUDIO_EXT | ingest.PDF_EXT:
        raise HTTPException(400, f"unsupported file type {suffix or '(none)'}")
    config.LECTURES_DIR.mkdir(parents=True, exist_ok=True)
    stem = ingest.slugify(Path(file.filename).stem)
    dest = Path(config.LECTURES_DIR) / f"{stem}{suffix}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    job = _jobs.start(file=dest, name=stem, engine=_engine_name(), embed_key=config.EMBED_KEY)
    return {"job": job, "lecture": stem}


@app.post("/api/ingest_url")
def ingest_url(body: dict = Body(...)):
    url = str(body.get("url") or "").strip()
    try:
        ingest.validate_source(url, None)
    except ingest.IngestError as e:
        raise HTTPException(400, str(e))
    return {"job": _jobs.start(url=url, engine=_engine_name(), embed_key=config.EMBED_KEY)}


def _backup():
    dest = os.environ.get("LEAP_BACKUP_DIR")
    if not dest:
        return
    for src in [config.DATA_DIR] + sorted(Path(config.INDEX_ROOT).glob("index_*")):
        if Path(src).is_dir():
            shutil.copytree(src, Path(dest) / Path(src).name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.wav"))


@app.get("/api/jobs")
def jobs():
    out = []
    for j in sorted(_jobs.all(), key=lambda j: -j["started"]):
        if j["state"] == "done" and j["id"] not in _backed:
            _backed.add(j["id"])
            threading.Thread(target=_backup, daemon=True).start()
        out.append({"id": j["id"], "state": j["state"], "error": j.get("error"),
                    "name": Path(str(j["args"].get("file") or j["args"].get("url"))).name,
                    "message": j["log"][-1]["message"] if j.get("log") else "starting",
                    "lecture": (j.get("result") or {}).get("video_id")})
    return out


# ---------------------------------------------------------------- media

@app.get("/api/video/{lecture}")
def video(lecture: str, request: Request):
    eng = _engine_or_409()
    kind, path = eng.video_for(lecture)
    if kind != "file":
        raise HTTPException(404, "no video file for this lecture")
    size = os.path.getsize(path)
    ctype = mimetypes.guess_type(path)[0] or "video/mp4"
    rng = request.headers.get("range")
    if not rng:
        return FileResponse(path, media_type=ctype, headers={"Accept-Ranges": "bytes"})
    m = re.match(r"bytes=(\d*)-(\d*)", rng)
    if not m:
        raise HTTPException(416, "bad range")
    start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
    end = min(int(m.group(2)) if m.group(1) and m.group(2) else size - 1, start + 2 * 1024 * 1024 - 1, size - 1)
    if start >= size:
        raise HTTPException(416, "range not satisfiable")
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start + 1)
    return Response(data, status_code=206, media_type=ctype, headers={
        "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
        "Content-Length": str(len(data))})


@app.get("/api/slide/{lecture}")
def slide(lecture: str, t: float = 0.0):
    eng = _engine_or_409()
    if lecture not in eng.retr.video_ids:
        raise HTTPException(404, "unknown lecture")
    img = eng.slide_at(lecture, t)
    if not img or not Path(img).exists():
        raise HTTPException(404, "no slide image for this moment")
    return FileResponse(img, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------- voice

@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """A spoken question as text: Groq Whisper when a key is set, else Whisper on this machine."""
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty recording")
    name = audio.filename or "question.webm"
    if llm.groq_key():
        try:
            from groq import Groq
            out = Groq(api_key=llm.groq_key(), max_retries=3, timeout=120).audio.transcriptions.create(
                file=(name, data), model="whisper-large-v3-turbo", response_format="json")
            return {"text": (getattr(out, "text", None) or out.get("text", "")).strip()}
        except Exception as e:
            if not os.environ.get("LEAP_LOCAL_VOICE_FALLBACK", "1") == "1":
                raise HTTPException(502, f"transcription failed: {e}")
    try:
        import subprocess
        from faster_whisper import WhisperModel
        with tempfile.TemporaryDirectory() as tmp:
            src, wav = Path(tmp) / name, Path(tmp) / "q.wav"
            src.write_bytes(data)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                            str(wav)], check=True)
            segs, _ = WhisperModel("base", device="cpu", compute_type="int8").transcribe(str(wav))
            return {"text": " ".join(s.text.strip() for s in segs).strip()}
    except Exception as e:
        raise HTTPException(502, f"transcription failed: {e}")


# ---------------------------------------------------------------- evaluation results

def _results_root():
    return Path(config.RESULTS_DIR)


def _run_kind(name):
    for k in ("rescored", "merged", "ablation", "systems"):
        if k in name:
            return k
    return "run"


@app.get("/api/results")
def results_list():
    """Finished evaluation runs (folders with summary.json), newest first."""
    root = _results_root()
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        if not (d / "summary.json").exists():
            continue
        try:
            cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
            table = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"name": d.name, "kind": _run_kind(d.name), "timestamp": cfg.get("timestamp"),
                    "systems": list(table), "n_questions": next(iter(table.values()), {}).get("n_questions"),
                    "llm_model": cfg.get("llm_model"), "judge": cfg.get("judge"),
                    "pairwise": sorted(p.name for p in (list(d.glob("pairwise_*")) or list(
                        (root / Path(str(cfg.get("citations_rescored_from") or "-")).name).glob("pairwise_*")))
                        if (p / "summary.json").exists()),
                    "rescored": (root / f"{d.name}_rescored" / "summary.json").exists()})
    return out


def _read_csv(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/api/results/{name}")
def results_detail(name: str):
    if not re.fullmatch(r"[\w.\-]+", name):
        raise HTTPException(400, "bad run name")
    d = _results_root() / name
    if not (d / "summary.json").exists():
        raise HTTPException(404, "no such run")
    cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    table = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    if not (d / "significance.csv").exists() and len(table) > 1:
        try:                                         # compute once, saved for next time
            import analysis
            analysis.analyse(d)
        except Exception:
            pass
    sig = []
    if (d / "significance.csv").exists():
        for r in _read_csv(d / "significance.csv"):
            sig.append({k: (None if v in ("", "None") else v) for k, v in r.items()})
    pairwise = []
    folders = list(d.glob("pairwise_*"))
    source = cfg.get("citations_rescored_from")          # a re-scored copy: same answers, so the
    if not folders and source:                            # original run's head-to-head applies
        src = _results_root() / Path(source).name
        folders = list(src.glob("pairwise_*")) if src.is_dir() else []
    for p in sorted(folders):
        if (p / "summary.json").exists():
            item = json.loads((p / "summary.json").read_text(encoding="utf-8"))
            if (p / "per_question.csv").exists():
                item["questions"] = _read_csv(p / "per_question.csv")
            pairwise.append(item)
    questions = {}
    raw = json.loads((d / "raw.json").read_text(encoding="utf-8")) if (d / "raw.json").exists() else []
    for r in raw:
        q = questions.setdefault(r.get("id"), {"id": r.get("id"), "type": r.get("type"),
                                               "question": r.get("question"), "systems": {}})
        q["systems"][r.get("system")] = {
            k: r.get(k) for k in ("status", "hit", "recall", "precision", "mrr", "evidence_coverage",
                                  "citation_precision", "correct_refusal", "false_refusal", "path_length")}
        text = "\n\n".join(x for x in (r.get("answer"), r.get("explanation")) if x)
        q["systems"][r.get("system")]["answer"] = llm.normalize_citations(text)[:6000] if text else None
    return {"name": name, "kind": _run_kind(name), "config": cfg, "summary": table,
            "significance": sig, "pairwise": pairwise, "questions": list(questions.values())}


# ---------------------------------------------------------------- the web app

@app.get("/{path:path}", include_in_schema=False)
def web(path: str):
    if path.startswith("api/"):
        raise HTTPException(404)
    target = (WEB / path).resolve()
    if path and target.is_file() and WEB.resolve() in target.parents:
        return FileResponse(target)
    index = WEB / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return HTMLResponse("<h3>LEAP-RAG API is running.</h3><p>The web app is not built: "
                        "run <code>npm install && npm run build</code> in <code>web/</code>, "
                        "or use the Streamlit app: <code>streamlit run chat_app.py</code>.</p>")


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description="LEAP-RAG web server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()
    url = f"http://localhost:{args.port}"
    print(f"\n  LEAP-RAG web app starting at {url}", flush=True)
    if _index_dir() is not None:
        print("  loading your lectures and the search models "
              "(first start: about 20-60 seconds) ...", flush=True)
        load_in_background()
    else:
        print("  no lectures yet - open the app and use 'Add lecture'.", flush=True)
    print("  keep this window open while you use the app; press Ctrl+C here to stop it.\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
