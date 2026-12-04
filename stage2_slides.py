#!/usr/bin/env python3
"""
Stage 2 - Lecture video  ->  one image per slide, with the time it appeared

How it works (this is the bit you will be asked about in the viva):
  Sample one frame per second. Compare each frame against the frame that started
  the current slide, using SSIM (structural similarity - a score from 0 to 1
  where 1 means identical images). While the lecturer is just talking, the score
  stays near 1. The moment the slide flips, the score collapses. That drop is
  your slide boundary.

Why SSIM and not a plain pixel difference:
  A plain difference reacts to the lecturer's webcam bubble moving, the mouse
  cursor, a laser pointer, compression noise. SSIM compares local structure
  (edges, texture, layout) so it largely ignores small moving objects but fires
  hard when the whole layout changes. Try --metric absdiff to see the difference
  for yourself - that comparison is a free paragraph in your report.

Usage:
  python stage2_slides.py --video lectures/lecture08.mp4
  python stage2_slides.py --video lectures/lecture08.mp4 --threshold 0.80
"""

import argparse
import json
import re
import sys
from pathlib import Path


class SlideDetectionError(RuntimeError):
    pass

import cv2
import numpy as np


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def preprocess(frame):
    """Small grayscale version - faster to compare and less sensitive to noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)


def similarity(a, b, metric: str) -> float:
    if metric == "ssim":
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b))
    # crude baseline, kept so you can compare the two in your report
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
    return float(1.0 - diff / 255.0)


# ---------------------------------------------------------------- frame sources
#
# Decoding EVERY frame dominates slide detection (measured: 27 s for 10 min of
# 720p video), although only one frame per second is compared. Keyframes are
# complete frames the codec stores every few seconds and can be decoded alone:
# reading only those took 1.6 s for the same 10 minutes (keyframe every 2 s).
# "auto" uses keyframes when they are at most SSIM_MAX_KEYFRAME_GAP seconds
# apart (typical for YouTube/NPTEL files); slide boundaries are then accurate
# to within one keyframe gap. Otherwise ffmpeg decodes one frame per interval;
# if ffmpeg fails, the original OpenCV reader is used.

import shutil as _shutil
import subprocess as _sp


def _probe(video_path):
    """(duration, width, height, keyframe times) via ffprobe; raises on unreadable files."""
    info = _sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=width,height:format=duration", "-of", "json", str(video_path)],
                   capture_output=True, text=True)
    if info.returncode != 0:
        raise SlideDetectionError(f"ffprobe could not read {video_path.name} - corrupt file?")
    import json as _json
    meta = _json.loads(info.stdout or "{}")
    streams = meta.get("streams") or []
    if not streams:
        raise SlideDetectionError(f"{video_path.name} has no video stream (audio-only?)")
    w, h = int(streams[0]["width"]), int(streams[0]["height"])
    duration = float((meta.get("format") or {}).get("duration") or 0)
    kf = _sp.run(["ffprobe", "-v", "error", "-skip_frame", "nokey", "-select_streams", "v:0",
                  "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(video_path)],
                 capture_output=True, text=True)
    times = []
    for line in kf.stdout.splitlines():
        v = line.strip().strip(",")
        try:
            times.append(float(v))
        except ValueError:
            pass
    return duration, w, h, times


def _ffmpeg_frames(video_path, w, h, keyframes_only, interval):
    """Yield BGR frames (keeping aspect, at most 960 px wide) from an ffmpeg pipe."""
    tw = min(960, w)
    th = max(2, int(round(h * tw / w / 2)) * 2)
    vf = f"scale={tw}:{th}" if keyframes_only else f"fps=1/{interval},scale={tw}:{th}"
    cmd = ["ffmpeg", "-loglevel", "error"]
    if keyframes_only:
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-i", str(video_path), "-an", "-vf", vf]
    if keyframes_only:
        cmd += ["-fps_mode", "passthrough"]
    cmd += ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.PIPE)
    size = tw * th * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(th, tw, 3)
    finally:
        p.stdout.close()
        p.wait()


def _opencv_frames(video_path, interval):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SlideDetectionError(f"opencv could not open {video_path} - corrupt "
                                  f"file, or an audio-only download?")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * interval)))
    idx = 0
    try:
        while True:
            if not cap.grab():                 # grab is cheap, retrieve is expensive
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx / fps, frame
            idx += 1
    finally:
        cap.release()


def _cv2_meta(video_path):
    """(duration, width, height) from OpenCV - used when ffprobe is not installed."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SlideDetectionError(f"could not open {video_path.name} - corrupt file, or audio-only?")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not w or not h:
        raise SlideDetectionError(f"{video_path.name} has no readable video frames")
    return (total / fps if total else 0.0), w, h


_PTS = re.compile(r"pts_time:\s*([0-9.]+)")


def _showinfo_keyframes(video_path, w, h, seconds=None):
    """
    Keyframes and their timestamps from ffmpeg alone (no ffprobe needed - the
    ffmpeg bundled by the installer has no ffprobe). ffmpeg's showinfo filter
    logs each frame's pts_time on stderr while the pixels arrive on stdout.
    With seconds set, only that much of the video is scanned (gap estimate).
    """
    import queue, threading
    tw = min(960, w)
    th = max(2, int(round(h * tw / w / 2)) * 2)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-skip_frame", "nokey",
           "-i", str(video_path)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-an", "-vf", f"showinfo,scale={tw}:{th}", "-fps_mode", "passthrough",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.PIPE)
    times = queue.Queue()

    def read_err():
        for line in iter(p.stderr.readline, b""):
            m = _PTS.search(line.decode("utf-8", "ignore"))
            if m and "showinfo" in line.decode("utf-8", "ignore"):
                times.put(float(m.group(1)))
        times.put(None)
    threading.Thread(target=read_err, daemon=True).start()
    size = tw * th * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            t = times.get(timeout=30)
            if t is None:
                break
            yield t, np.frombuffer(buf, np.uint8).reshape(th, tw, 3)
    finally:
        p.stdout.close()
        p.wait()


def frame_source(video_path, interval, sampler="auto", max_keyframe_gap=None):
    """Return (description, duration, iterator of (t, frame))."""
    if max_keyframe_gap is None:
        try:
            import config
            max_keyframe_gap = config.SSIM_MAX_KEYFRAME_GAP
        except Exception:
            max_keyframe_gap = 5.0
    have_ffmpeg = bool(_shutil.which("ffmpeg"))
    if sampler != "opencv" and have_ffmpeg and _shutil.which("ffprobe"):
        try:
            duration, w, h, kf = _probe(video_path)
        except SlideDetectionError:
            if sampler != "auto":
                raise
            kf = None
        if kf is not None:
            gaps = sorted(b - a for a, b in zip(kf, kf[1:]))
            median = gaps[len(gaps) // 2] if gaps else float("inf")
            use_kf = sampler == "keyframes" or (sampler == "auto" and len(kf) >= 2
                                                 and median <= max_keyframe_gap)
            if use_kf:
                frames = _ffmpeg_frames(video_path, w, h, True, interval)
                return (f"keyframes only (median gap {median:.1f}s) - fast",
                        duration, zip(kf, frames))
            frames = _ffmpeg_frames(video_path, w, h, False, interval)
            return (f"ffmpeg, one frame every {interval}s",
                    duration, ((i * interval, f) for i, f in enumerate(frames)))
    if sampler != "opencv" and have_ffmpeg:
        # ffmpeg without ffprobe (e.g. the bundled one): size from OpenCV,
        # keyframe times from ffmpeg's showinfo filter
        duration, w, h = _cv2_meta(video_path)
        use_kf = sampler == "keyframes"
        median = None
        if sampler == "auto":
            sample = [t for t, _ in _showinfo_keyframes(video_path, w, h, seconds=90)]
            gaps = sorted(b - a for a, b in zip(sample, sample[1:]))
            median = gaps[len(gaps) // 2] if gaps else float("inf")
            use_kf = len(sample) >= 2 and median <= max_keyframe_gap
        if use_kf:
            gap = f"median gap {median:.1f}s" if median is not None else "forced"
            return (f"keyframes only ({gap}, ffmpeg showinfo) - fast", duration,
                    _showinfo_keyframes(video_path, w, h))
        if sampler in ("auto", "fps"):
            frames = _ffmpeg_frames(video_path, w, h, False, interval)
            return (f"ffmpeg, one frame every {interval}s", duration,
                    ((i * interval, f) for i, f in enumerate(frames)))
    cap = cv2.VideoCapture(str(video_path))
    ok = cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0 if ok else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if ok else 0
    cap.release()
    if not ok:
        raise SlideDetectionError(f"opencv could not open {video_path} - corrupt "
                                  f"file, or an audio-only download?")
    return (f"opencv, one frame every {interval}s", total / fps if total else 0.0,
            _opencv_frames(video_path, interval))


def detect_slides(video_path: Path, outdir: Path, interval: float,
                  threshold: float, min_duration: float, metric: str, sampler: str = "auto"):
    how, duration, frames = frame_source(video_path, interval, sampler)
    print(f"video    : {fmt(duration)} long")
    print(f"sampling : {how}, metric={metric}, threshold={threshold}")

    frames_dir = outdir / "slides"
    frames_dir.mkdir(parents=True, exist_ok=True)

    slides = []
    ref_small = None       # the small grayscale image that defines the current slide
    cur_start = 0.0
    cur_frame = None       # frame to save for the current slide
    video_id = video_path.stem
    last_t, prev_t = 0.0, 0.0
    for t, frame in frames:
        prev_t, last_t = last_t, t
        small = preprocess(frame)
        if ref_small is None:
            ref_small, cur_start, cur_frame = small, t, frame.copy()
            continue
        score = similarity(ref_small, small, metric)
        long_enough = (t - cur_start) >= min_duration
        if score < threshold and long_enough:
            slides.append(save_slide(frames_dir, len(slides), cur_frame, cur_start, t, video_id))
            print(f"  slide {len(slides):>3}  {fmt(cur_start)} -> {fmt(t)}   (similarity dropped to {score:.2f})")
            ref_small, cur_start, cur_frame = small, t, frame.copy()

    if cur_frame is None:
        raise SlideDetectionError(f"no frames could be decoded from {video_path.name}")

    # close out the final slide. Never end before the last frame we decoded.
    step = max(interval, last_t - prev_t)
    end = max(duration or 0.0, last_t + step)
    duration = end
    slides.append(save_slide(frames_dir, len(slides), cur_frame, cur_start, end, video_id))
    print(f"  slide {len(slides):>3}  {fmt(cur_start)} -> {fmt(end)}   (end of video)")
    return slides, duration


def save_slide(frames_dir: Path, slide_id: int, frame, t_start: float, t_end: float,
               video_id: str = None):
    """
    slide_id   integer, unique within the lecture (image file name uses it)
    slide_key  globally unique and stable: "<video_id>__slide_<NNN>"
    timestamp  when the slide first appeared (= t_start)
    No OCR is performed: slide text, when present, comes from stage10_pdf.py.
    """
    name = f"slide_{slide_id:03d}.jpg"
    if not cv2.imwrite(str(frames_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise SlideDetectionError(f"could not write {frames_dir / name}")
    return {
        "slide_id": slide_id,
        "slide_key": f"{video_id}__slide_{slide_id:03d}" if video_id else None,
        "source_video_id": video_id,
        "timestamp": round(t_start, 2),
        "t_start": round(t_start, 2),
        "t_end": round(t_end, 2),
        "duration": round(t_end - t_start, 2),
        "image": f"slides/{name}",
    }


def run(video, outdir="data", interval=1.0, threshold=0.85, min_duration=4.0,
        metric="ssim", force=False, verbose=True):
    """Detect slides for one video; returns slides.json path. Cached unless force."""
    video = Path(video)
    if not video.exists():
        raise SlideDetectionError(f"no such file: {video}")
    vdir = Path(outdir) / video.stem
    out = vdir / "slides.json"
    if out.exists() and not force:
        if verbose:
            print(f"slides already detected, reusing {out} (use --force to redo)")
        return out
    vdir.mkdir(parents=True, exist_ok=True)
    slides, duration = detect_slides(video, vdir, interval, threshold, min_duration, metric)
    payload = {
        "video": str(video), "video_id": video.stem, "duration": round(duration, 2),
        "params": {"interval": interval, "threshold": threshold,
                   "min_duration": min_duration, "metric": metric},
        "slides": slides,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nfound {len(slides)} slides\n  {out}")
        if len(slides) == 1:
            print("Only one slide: this may be a talking-head or board lecture with no "
                  "slide changes. Chunking will still work (one slide window).")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between sampled frames")
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="similarity below this = slide changed. lower = fewer slides")
    ap.add_argument("--min-duration", type=float, default=4.0,
                    help="ignore slide changes closer together than this (kills animation flicker)")
    ap.add_argument("--metric", choices=["ssim", "absdiff"], default="ssim")
    ap.add_argument("--force", action="store_true", help="redo even if slides.json exists")
    args = ap.parse_args()

    try:
        out = run(args.video, args.outdir, args.interval, args.threshold,
                  args.min_duration, args.metric, args.force)
    except SlideDetectionError as e:
        sys.exit(str(e))
    print(f"  {out.parent / 'slides'}/")
    print("\nNow open the slides folder and flip through the images.")
    print("  Too many near-identical images  -> lower --threshold (try 0.78)")
    print("  Slides being missed / merged    -> raise --threshold (try 0.90)")
    print("Write down the value that works and why. That tuning is a result in your report.")


if __name__ == "__main__":
    main()
