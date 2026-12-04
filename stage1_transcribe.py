#!/usr/bin/env python3
"""
Stage 1 - Lecture video  ->  timestamped transcript

What this does:
  1. Pulls the audio track out of the video with ffmpeg (16 kHz mono, what Whisper wants)
  2. Runs faster-whisper speech-to-text on it
  3. Saves every spoken segment with its start and end time to transcript.json

Why the timestamps matter:
  They are the whole point of this project. Later, when retrieval picks a piece
  of transcript, the timestamp attached to it becomes the "jump to 20:47" link.
  Without them you just have a text RAG over a subtitle file.

Usage:
  python stage1_transcribe.py --video lectures/lecture08.mp4
  python stage1_transcribe.py --video lectures/lecture08.mp4 --model small --language en
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


class TranscriptionError(RuntimeError):
    """Raised for any failure the caller should show to the user."""


def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise TranscriptionError(
            "ffmpeg not found.\n"
            "  Ubuntu/Colab : sudo apt-get install -y ffmpeg\n"
            "  Mac          : brew install ffmpeg\n"
            "  Windows      : download from ffmpeg.org and add it to PATH"
        )


def extract_audio(video_path: Path, out_wav: Path) -> Path:
    """Strip the video, keep mono 16 kHz audio. Whisper is trained on exactly this."""
    print(f"[1/3] extracting audio -> {out_wav.name}")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn",              # drop the video stream
        "-ac", "1",         # mono
        "-ar", "16000",     # 16 kHz
        "-f", "wav",
        str(out_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = result.stderr[-600:]
        if "does not contain any stream" in tail or "Output file #0 does not contain" in tail:
            raise TranscriptionError(f"{video_path.name} has no audio track")
        raise TranscriptionError(f"ffmpeg could not read {video_path.name} - is the "
                                 f"file a valid video/audio file?\n{tail}")
    if not out_wav.exists() or out_wav.stat().st_size < 1000:
        raise TranscriptionError(f"{video_path.name}: extracted audio is empty")
    return out_wav


def pick_device():
    """Use the GPU if there is one. On CPU everything still works, just slower."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def load_wav(path: Path):
    """
    Read the 16 kHz mono 16-bit WAV written by extract_audio() into a float32
    array in [-1, 1].

    Whisper is given this array instead of a file path, so faster-whisper never
    calls PyAV to decode audio. PyAV 19 (Sept 2026) removed an argument that
    faster-whisper 1.2.1 passes ('metadata_errors'), which breaks file-path
    transcription on fresh installs; reading the WAV here avoids that entirely.
    """
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise TranscriptionError(
                f"{Path(path).name}: expected 16 kHz mono 16-bit WAV, got "
                f"{w.getframerate()} Hz, {w.getnchannels()} channel(s), "
                f"{8 * w.getsampwidth()}-bit. Delete it and re-run to re-extract.")
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


_GPU_LIB_ERRORS = ("libcublas", "libcudnn", "cuda", "cudnn", "cublas")


def _run_whisper(WhisperModel, audio, model_size, language, device, compute_type):
    print(f"[2/3] loading whisper '{model_size}' on {device} ({compute_type})")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    print("[3/3] transcribing - this is the slow part, be patient")
    segments, info = model.transcribe(
        audio,                      # samples, not a path: no PyAV decoding
        language=language,          # None = auto-detect
        vad_filter=True,            # skip silence, big speed win on lectures
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
    )
    out = []
    for seg in segments:            # decoding happens lazily, inside this loop
        text = seg.text.strip()
        if not text:
            continue
        out.append({"id": len(out), "start": round(seg.start, 2),
                    "end": round(seg.end, 2), "text": text})
        if len(out) % 20 == 0:      # live progress so you can see it working
            print(f"      {len(out)} segments  (up to {fmt(seg.end)})")
    return out, info


def transcribe(wav_path: Path, model_size: str, language):
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise TranscriptionError("faster-whisper is not installed: pip install faster-whisper") from e

    audio = load_wav(wav_path)
    device, compute_type = pick_device()
    t0 = time.time()
    try:
        out, info = _run_whisper(WhisperModel, audio, model_size, language, device, compute_type)
    except (RuntimeError, OSError) as e:
        # e.g. Colab on CUDA 13 while faster-whisper's engine needs CUDA 12:
        # "Library libcublas.so.12 is not found". Fall back to the CPU.
        if device == "cpu" or not any(k in str(e).lower() for k in _GPU_LIB_ERRORS):
            raise
        print(f"      GPU Whisper unavailable ({str(e)[:90]}) - falling back to CPU (slower). "
              f"Tip: --engine groq is much faster.")
        out, info = _run_whisper(WhisperModel, audio, model_size, language, "cpu", "int8")

    print(f"\ndetected language : {info.language} (confidence {info.language_probability:.2f})")
    print(f"took              : {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------- groq api

CHUNK_SECONDS = 600      # 10 min per request. At 32kbps mono that is ~2.4MB,
                         # far under the 25MB free-tier upload cap, and quick to
                         # upload on a slow connection; 3 requests for a 30-min
                         # lecture is nothing against the daily allowance.
AUDIO_BITRATE = os.getenv("LEAP_AUDIO_BITRATE", "32k")       # speech stays clear at 32k
UPLOAD_TIMEOUT = float(os.getenv("GROQ_AUDIO_TIMEOUT", "300"))  # seconds per chunk upload


def _compress(wav_path: Path, start: float, dur: float, out_mp3: Path):
    """16 kHz mono mp3. Whisper downsamples to this anyway, so almost no loss."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(dur),
         "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-b:a", AUDIO_BITRATE,
         str(out_mp3)],
        check=True,
    )


def _audio_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def transcribe_groq(wav_path: Path, language, model="whisper-large-v3-turbo"):
    """
    Same Whisper, run on Groq's hardware at ~200x real time.

    A 30-minute lecture takes about 10 seconds instead of 20 minutes, uses the
    API key you already have, and downloads nothing. The only reason to run it
    locally is if you need to work offline or want to write about the
    local-vs-hosted tradeoff (which is worth a paragraph in your report).
    """
    import tempfile
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise TranscriptionError("GROQ_API_KEY not set. Put it in .env, or use --engine local")
    # a slow upload link (college Wi-Fi) needs far more than the client's default 60 s
    client = Groq(api_key=key, timeout=UPLOAD_TIMEOUT, max_retries=4)

    total = _audio_duration(wav_path)
    n_chunks = max(1, math.ceil(total / CHUNK_SECONDS))
    print(f"[3/3] transcribing via Groq '{model}' - {n_chunks} chunk(s), "
          f"{total/60:.1f} min of audio")

    segments = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_chunks):
            offset = i * CHUNK_SECONDS
            dur = min(CHUNK_SECONDS, total - offset)
            piece = Path(tmp) / f"part{i}.mp3"
            _compress(wav_path, offset, dur, piece)
            size_mb = piece.stat().st_size / 1e6
            print(f"      chunk {i+1}/{n_chunks}  {size_mb:.1f}MB  "
                  f"offset {fmt(offset)}", flush=True)

            with open(piece, "rb") as fh:
                audio = fh.read()
            try:
                resp = client.audio.transcriptions.create(
                    file=(piece.name, audio),
                    model=model,
                    response_format="verbose_json",
                    language=language,          # None = auto-detect
                )
            except Exception as e:
                name = type(e).__name__
                if "Timeout" in name or "Connection" in name:
                    raise TranscriptionError(
                        f"uploading the audio to Groq timed out ({name}) - the internet "
                        f"connection is too slow or unstable. Try a mobile hotspot and add the "
                        f"lecture again, or transcribe on this computer instead "
                        f"(LEAP_TRANSCRIBE_ENGINE=local in .env; slower, no upload).") from e
                raise
            data = resp if isinstance(resp, dict) else resp.model_dump()
            for s in data.get("segments", []):
                # offset every timestamp back into whole-lecture time, or every
                # jump link after the first 10 minutes would be wrong
                segments.append({
                    "start": round(float(s["start"]) + offset, 2),
                    "end": round(float(s["end"]) + offset, 2),
                    "text": s["text"].strip(),
                })

    print(f"\ntook              : {time.time() - t0:.0f}s")
    return segments


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# --------------------------------------------------------------- cleaning

# non-speech tags Whisper and caption tracks emit: [Music], (applause), [BLANK_AUDIO]
_TAG = re.compile(r"\[[^\]]{1,30}\]|\((?:music|applause|laughter|silence|inaudible|"
                  r"background noise|noise)\)|♪+", re.I)


def clean_segments(segments, max_repeats=2):
    """
    Normalise a transcript without inventing anything:
      - collapse whitespace, strip non-speech tags ([Music], (applause), ...)
      - drop segments that end up empty
      - drop runs of the SAME text repeated more than `max_repeats` times in a
        row (Whisper's well-known looping failure on silence/music)
      - clamp negative times, fix end < start, sort by start, renumber ids
    Real timestamps are kept exactly as given.
    """
    out, last, run = [], None, 0
    for s in sorted(segments, key=lambda s: float(s["start"])):
        text = " ".join(_TAG.sub(" ", str(s.get("text", ""))).split())
        if not text or not re.search(r"\w", text):
            continue
        key = text.lower()
        run = run + 1 if key == last else 1
        last = key
        if run > max_repeats:
            continue
        start = max(0.0, float(s["start"]))
        end = max(start, float(s["end"]))
        out.append({"id": len(out), "start": round(start, 2), "end": round(end, 2),
                    "text": text})
    return out


def run(video, outdir="data", model="small", language=None, engine="local",
        api_model="whisper-large-v3-turbo", force=False, verbose=True):
    """
    Transcribe one lecture. Returns the path of transcript.json.

    Cached: if data/<video_id>/transcript.json already exists it is reused
    unless force=True, because transcription is the most expensive step.
    Raises TranscriptionError on any failure.
    """
    video = Path(video)
    if not video.exists():
        raise TranscriptionError(f"no such file: {video}")
    vdir = Path(outdir) / video.stem
    out_json = vdir / "transcript.json"
    if out_json.exists() and not force:
        if verbose:
            print(f"transcript already exists, reusing {out_json} (use --force to redo)")
        return out_json

    check_ffmpeg()
    vdir.mkdir(parents=True, exist_ok=True)
    wav = extract_audio(video, vdir / "audio.wav")

    if engine == "groq":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        segments = transcribe_groq(wav, language, api_model)
        model_used = f"groq:{api_model}"
    else:
        segments = transcribe(wav, model, language)
        model_used = f"local:{model}"

    segments = clean_segments(segments)
    if not segments:
        raise TranscriptionError(
            f"no speech was recognised in {video.name}. Is the audio silent, or "
            f"in a language the model does not support?")

    payload = {"video": str(video), "video_id": video.stem, "model": model_used,
               "segments": segments}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    # human-readable version, handy for eyeballing quality
    lines = [f"[{fmt(s['start'])} - {fmt(s['end'])}] {s['text']}" for s in segments]
    (vdir / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
    if verbose:
        print(f"\nwrote {len(segments)} segments\n  {out_json}\n  {vdir / 'transcript.txt'}")
    return out_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to the lecture video")
    ap.add_argument("--outdir", default="data", help="where to write results")
    ap.add_argument("--model", default="small",
                    help="tiny | base | small | medium | large-v3  (start with small)")
    ap.add_argument("--language", default=None,
                    help="force a language e.g. en, hi. omit to auto-detect")
    ap.add_argument("--engine", choices=["local", "groq"], default="local",
                    help="'groq' is ~200x faster and uses the key you already "
                         "have. 'local' works offline.")
    ap.add_argument("--api-model", default="whisper-large-v3-turbo",
                    help="groq engine only: whisper-large-v3-turbo or whisper-large-v3")
    ap.add_argument("--force", action="store_true",
                    help="re-transcribe even if transcript.json already exists")
    args = ap.parse_args()

    try:
        run(args.video, args.outdir, args.model, args.language, args.engine,
            args.api_model, args.force)
    except TranscriptionError as e:
        sys.exit(str(e))
    print("\nOpen transcript.txt and read a few lines. If the technical terms are")
    print("garbled, re-run with --model medium --force before moving to stage 2.")


if __name__ == "__main__":
    main()
