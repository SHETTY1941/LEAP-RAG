#!/usr/bin/env python3
"""
Lecture ingestion: one command from a URL or a local file to a searchable index.

    URL  -> metadata -> transcript (YouTube captions if available, else Whisper)
         -> video download -> SSIM slides -> rebuild index
    file -> copy into lectures/ -> Whisper -> SSIM slides (video only) -> rebuild index

Every expensive step is cached on disk (data/<video_id>/transcript.json,
slides.json), so re-running ingestion only does missing work. Use --force to
redo transcription and slide detection.

Captions vs Whisper: published captions (manual or YouTube auto-generated) are
used when transcript="auto" or "captions" because they are free and instant.
Auto-captions can be worse than Whisper on technical terms - compare both
for a lecture and say which you used. This does not bypass any platform
restriction: if yt-dlp cannot access a video, ingestion fails with a message.

    python3 ingest.py --url "https://www.youtube.com/watch?v=..." --name os_lec01
    python3 ingest.py --file ~/Videos/lecture3.mp4
    python3 ingest.py --file lecture.mp3 --transcript whisper --whisper-model tiny
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from urllib.parse import urlparse

import config

log = logging.getLogger(__name__)

VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"}
PDF_EXT = {".pdf"}                      # notes / textbook chapters / slides as documents
INDEX_LOCK = threading.Lock()       # one index rebuild at a time


class IngestError(RuntimeError):
    pass


# ---------------------------------------------------------------- validation

def slugify(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", text or "").strip().lower()
    return re.sub(r"[\s_-]+", "_", text)[:50].strip("_") or "lecture"


def validate_source(url=None, file=None):
    """Return ("url", str) or ("file", Path); raise IngestError if invalid."""
    if bool(url) == bool(file):
        raise IngestError("give exactly one of a URL or a local file")
    if url:
        url = url.strip()
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.netloc:
            raise IngestError(f"not a valid http(s) URL: {url!r}")
        return "url", url
    path = Path(file).expanduser()
    if not path.exists():
        raise IngestError(f"no such file: {path}")
    if path.suffix.lower() not in VIDEO_EXT | AUDIO_EXT | PDF_EXT:
        raise IngestError(f"unsupported file type '{path.suffix}'. Supported: "
                          + ", ".join(sorted(VIDEO_EXT | AUDIO_EXT | PDF_EXT)))
    if path.stat().st_size == 0:
        raise IngestError(f"{path.name} is empty")
    return "file", path


def is_youtube(url):
    host = urlparse(url).netloc.lower()
    return any(h in host for h in ("youtube.com", "youtu.be"))


# ---------------------------------------------------------------- captions

def parse_json3(data: dict, max_span=15.0):
    """
    YouTube json3 captions -> [{"start","end","text"}].

    json3 events carry tStartMs/dDurationMs and a list of text pieces. Auto
    captions arrive as many short fragments (plus 'aAppend' line-continuation
    events that repeat no new words), so fragments are merged into segments
    that end at sentence punctuation or after `max_span` seconds. Timestamps
    come from the captions; nothing is interpolated.
    """
    pieces = []
    for ev in data.get("events", []):
        if "segs" not in ev or ev.get("aAppend"):
            continue
        text = "".join(s.get("utf8", "") for s in ev["segs"]).replace("\n", " ")
        text = " ".join(text.split())
        if not text:
            continue
        start = ev.get("tStartMs", 0) / 1000.0
        end = start + ev.get("dDurationMs", 0) / 1000.0
        pieces.append((start, max(end, start), text))

    segs, buf, b_start, b_end = [], [], None, None
    for start, end, text in pieces:
        if b_start is None:
            b_start = start
        buf.append(text)
        b_end = max(b_end or end, end)
        if re.search(r"[.!?]$", text) or (b_end - b_start) >= max_span:
            segs.append({"start": round(b_start, 2), "end": round(b_end, 2),
                         "text": " ".join(buf)})
            buf, b_start, b_end = [], None, None
    if buf:
        segs.append({"start": round(b_start, 2), "end": round(b_end, 2), "text": " ".join(buf)})
    return segs


def fetch_captions(url, langs="en.*,en"):
    """Try to fetch captions with yt-dlp. Returns (segments, kind) or (None, reason)."""
    import fetch_lecture
    if shutil.which("yt-dlp") is None:
        return None, "yt-dlp not installed"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["yt-dlp", "--skip-download", "--write-subs", "--write-auto-subs",
               "--sub-langs", langs, "--sub-format", "json3", "--no-playlist",
               *fetch_lecture.js_runtime_args(), "-o", f"{tmp}/cap.%(ext)s", url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        files = sorted(Path(tmp).glob("cap*.json3"))
        if r.returncode != 0 or not files:
            return None, "no captions available"
        # yt-dlp writes manual subs when they exist for a language, auto otherwise
        f = files[0]
        segs = parse_json3(json.loads(f.read_text(encoding="utf-8")))
        kind = "youtube-captions:" + f.name.split(".")[-2]
        return (segs or None), kind


# ---------------------------------------------------------------- the pipeline

_STATUS_LOCK = threading.Lock()


def _status(vdir: Path, progress, step, message, state="running"):
    entry = {"time": time.strftime("%H:%M:%S"), "step": step, "message": message,
             "state": state}
    if progress:
        progress(entry)
    log.info("[%s] %s", step, message)
    try:
        _STATUS_LOCK.acquire()
        vdir.mkdir(parents=True, exist_ok=True)
        path = vdir / "ingest_status.json"
        hist = json.loads(path.read_text()) if path.exists() else []
        hist.append(entry)
        path.write_text(json.dumps(hist[-50:], indent=2))
    except Exception:
        pass
    finally:
        _STATUS_LOCK.release()


def ingest(url=None, file=None, name=None, transcript="auto", whisper_model=None,
           engine="local", language=None, slides=True, chunking="slide",
           embed_key=None, rebuild=True, force=False, progress=None,
           data_dir=None, ssim_threshold=None, index_out=None):
    """
    Ingest one lecture and (by default) rebuild the index. Returns a summary
    dict. Raises IngestError with a user-readable message on failure.
    """
    import stage1_transcribe as s1
    import stage2_slides as s2
    import stage3_index as s3

    data_dir = Path(data_dir or config.DATA_DIR)
    whisper_model = whisper_model or config.WHISPER_MODEL
    embed_key = embed_key or config.EMBED_KEY
    kind, src = validate_source(url, file)
    summary = {"source": str(src), "kind": kind, "steps": []}

    def step(name_, msg, state="running"):
        summary["steps"].append({"step": name_, "message": msg, "state": state})
        _status(data_dir / video_id, progress, name_, msg, state)

    video_path = None
    if kind == "url":
        import fetch_lecture
        try:
            info = fetch_lecture.probe(src) if shutil.which("yt-dlp") else None
        except fetch_lecture.FetchError as e:
            raise IngestError(str(e))
        if info is None:
            raise IngestError("yt-dlp is not installed: pip install yt-dlp")
        video_id = slugify(name or info.get("title", "lecture"))
        vdir = data_dir / video_id
        step("metadata", f"{info.get('title')} ({(info.get('duration') or 0) // 60} min)")
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "source.json").write_text(json.dumps({
            "video_id": video_id, "url": src, "title": info.get("title"),
            "duration": info.get("duration"), "uploader": info.get("uploader"),
            "source_type": "url"}, indent=2), encoding="utf-8")
        config.LECTURES_DIR.mkdir(parents=True, exist_ok=True)
        (config.LECTURES_DIR / f"{video_id}.url.txt").write_text(src, encoding="utf-8")

        have_transcript = (vdir / "transcript.json").exists() and not force
        if have_transcript:
            step("transcript", "cached transcript found, skipping")
        elif transcript in ("auto", "captions") and is_youtube(src):
            step("transcript", "looking for published captions")
            segs, how = fetch_captions(src)
            if segs:
                segs = s1.clean_segments(segs)
            if segs:
                (vdir / "transcript.json").write_text(json.dumps({
                    "video": src, "video_id": video_id, "model": how,
                    "segments": segs}, indent=2, ensure_ascii=False), encoding="utf-8")
                have_transcript = True
                step("transcript", f"used {how} ({len(segs)} segments)")
            elif transcript == "captions":
                raise IngestError(f"captions requested but unavailable ({how})")
            else:
                step("transcript", f"captions unavailable ({how}); will use Whisper")

        if slides or not have_transcript:
            step("download", "downloading " + ("video" if slides else "audio"))
            try:
                video_path, _ = fetch_lecture.download(src, video_id, audio_only=not slides,
                                                       info=info)
            except fetch_lecture.FetchError as e:
                if have_transcript:
                    step("download", f"download failed, continuing without slides: {e}",
                         "warning")
                    slides = False
                else:
                    raise IngestError(str(e))
    else:
        video_id = slugify(name or src.stem)
        vdir = data_dir / video_id
        config.LECTURES_DIR.mkdir(parents=True, exist_ok=True)
        video_path = config.LECTURES_DIR / f"{video_id}{src.suffix.lower()}"
        if src.resolve() != video_path.resolve():
            if not video_path.exists() or force:
                shutil.copy2(src, video_path)
        step("copy", f"using {video_path}")
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "source.json").write_text(json.dumps({
            "video_id": video_id, "url": None, "title": src.stem,
            "local_path": str(video_path), "source_type": "file"}, indent=2), encoding="utf-8")
        have_transcript = (vdir / "transcript.json").exists() and not force
        if src.suffix.lower() in AUDIO_EXT:
            slides = False

    summary["video_id"] = video_id

    if video_path is not None and video_path.suffix.lower() in PDF_EXT:
        # a document: read it page by page (text + vision for figures/formulas), then index
        import pdf_ingest
        if not have_transcript:
            step("pdf", "reading the PDF page by page")
            try:
                info = pdf_ingest.process(video_path, video_id, data_dir,
                                          progress=lambda m: step("pdf", m))
            except pdf_ingest.PdfError as e:
                raise IngestError(str(e))
            summary["pdf"] = info
            note = (f", {info['vision_pages']} with formulas/figures read by the vision model"
                    if info["vision_pages"] else "")
            if info.get("vision_off"):
                note += " (no vision model available: figures were not described)"
            step("pdf", f"{info['pages']} pages read{note}")
        have_transcript, slides = True, False

    if not have_transcript and transcript == "captions":
        raise IngestError("captions are only available for YouTube URLs")

    def do_transcript():
        how = "Groq Whisper API" if engine == "groq" else f"Whisper ({whisper_model}) on this machine"
        step("transcript", f"transcribing with {how}")
        try:
            s1.run(video_path, data_dir, whisper_model, language, engine, force=force,
                   verbose=False)
        except s1.TranscriptionError as e:
            raise IngestError(f"transcription failed: {e}")
        step("transcript", "transcript ready")

    def do_slides():
        step("slides", "detecting slide changes with SSIM")
        try:
            out = s2.run(video_path, data_dir, threshold=ssim_threshold or config.SSIM_THRESHOLD,
                         interval=config.SSIM_INTERVAL, min_duration=config.SSIM_MIN_DURATION,
                         force=force, verbose=False)
            n = len(json.loads(out.read_text())["slides"])
            step("slides", f"{n} slide(s) detected")
        except s2.SlideDetectionError as e:
            step("slides", f"slide detection failed, continuing without slides: {e}", "warning")

    want_slides = bool(slides and video_path is not None and video_path.suffix.lower() in VIDEO_EXT)
    if not want_slides and not (video_path is not None and video_path.suffix.lower() in PDF_EXT):
        step("slides", "no video frames - slide detection skipped", "warning")
    t0 = time.time()
    if not have_transcript and want_slides:
        # independent work: Groq transcription waits on the network while slide
        # detection uses the CPU, so run them at the same time
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(do_transcript), pool.submit(do_slides)]
            for j in jobs:
                j.result()              # re-raises a transcription failure
    elif not have_transcript:
        do_transcript()
    elif want_slides:
        do_slides()
    summary["processing_seconds"] = round(time.time() - t0, 1)

    if rebuild:
        step("index", f"rebuilding {chunking} index")
        with INDEX_LOCK:
            try:
                out = s3.run(data_dir, chunking, embed_key, out=index_out, verbose=False)
            except Exception as e:
                raise IngestError(f"index build failed: {e}")
        summary["index"] = str(out)
        step("index", f"index ready at {out.name}")
    step("done", f"{video_id} is ready to query", "done")
    return summary


# ---------------------------------------------------------------- background jobs

class JobManager:
    """Runs ingestions on background threads so the web UI never blocks."""

    def __init__(self):
        self.jobs = {}
        self.lock = threading.Lock()

    def start(self, **kwargs):
        job_id = uuid.uuid4().hex[:8]
        job = {"id": job_id, "state": "running", "log": [], "error": None,
               "result": None, "started": time.time(), "args": {
                   k: str(v) for k, v in kwargs.items() if k in ("url", "file", "name")}}
        with self.lock:
            self.jobs[job_id] = job

        def progress(entry):
            with self.lock:
                job["log"].append(entry)

        def work():
            try:
                job["result"] = ingest(progress=progress, **kwargs)
                job["state"] = "done"
            except IngestError as e:
                job["error"], job["state"] = str(e), "failed"
            except Exception as e:                      # unexpected: keep the trace
                job["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
                job["state"] = "failed"

        threading.Thread(target=work, daemon=True).start()
        return job_id

    def get(self, job_id):
        with self.lock:
            j = self.jobs.get(job_id)
            return json.loads(json.dumps(j)) if j else None

    def all(self):
        with self.lock:
            return [json.loads(json.dumps(j)) for j in self.jobs.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url")
    src.add_argument("--file")
    ap.add_argument("--name", default=None, help="short id for the lecture")
    ap.add_argument("--transcript", choices=["auto", "captions", "whisper"], default="auto",
                    help="auto = captions if published, else Whisper")
    ap.add_argument("--whisper-model", default=config.WHISPER_MODEL)
    ap.add_argument("--engine", choices=["local", "groq"], default="local")
    ap.add_argument("--language", default=None)
    ap.add_argument("--no-slides", action="store_true")
    ap.add_argument("--ssim-threshold", type=float, default=config.SSIM_THRESHOLD)
    ap.add_argument("--chunking", choices=["slide", "fixed"], default="slide")
    ap.add_argument("--embed", default=config.EMBED_KEY)
    ap.add_argument("--no-index", action="store_true", help="skip the index rebuild")
    ap.add_argument("--force", action="store_true", help="redo cached steps")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        s = ingest(url=args.url, file=args.file, name=args.name,
                   transcript=args.transcript, whisper_model=args.whisper_model,
                   engine=args.engine, language=args.language,
                   slides=not args.no_slides, chunking=args.chunking,
                   embed_key=args.embed, rebuild=not args.no_index, force=args.force,
                   ssim_threshold=args.ssim_threshold)
    except IngestError as e:
        sys.exit(f"ingestion failed: {e}")
    print(json.dumps({k: v for k, v in s.items() if k != "steps"}, indent=2))


if __name__ == "__main__":
    main()
