"""Transcript cleaning, captions parsing, SSIM slide detection, ingestion validation."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import ingest
import stage1_transcribe as s1
import stage2_slides as s2


# ---------------------------------------------------------------- transcript

def test_clean_segments_normalises_without_inventing():
    segs = [
        {"start": 5.0, "end": 9.0, "text": "  second   line "},
        {"start": 0.0, "end": 4.5, "text": "[Music] first line"},
        {"start": 10.0, "end": 11.0, "text": "(applause)"},
        {"start": 12.0, "end": 11.0, "text": "end before start"},
    ]
    out = s1.clean_segments(segs)
    assert [s["text"] for s in out] == ["first line", "second line", "end before start"]
    assert [s["start"] for s in out] == [0.0, 5.0, 12.0]          # real times kept, sorted
    assert out[2]["end"] == 12.0                                  # end clamped to start
    assert [s["id"] for s in out] == [0, 1, 2]


def test_clean_segments_drops_whisper_loops_only():
    segs = [{"start": i, "end": i + 1, "text": "Thank you."} for i in range(6)]
    segs.append({"start": 7, "end": 8, "text": "Real content."})
    out = s1.clean_segments(segs, max_repeats=2)
    assert [s["text"] for s in out] == ["Thank you.", "Thank you.", "Real content."]


def test_transcription_is_cached(scratch, monkeypatch):
    video = scratch / "lec.mp4"
    video.write_bytes(b"x")
    vdir = scratch / "data" / "lec"
    vdir.mkdir(parents=True)
    (vdir / "transcript.json").write_text(json.dumps({"segments": [{"start": 0, "end": 1, "text": "hi"}]}))
    monkeypatch.setattr(s1, "extract_audio", lambda *a: pytest.fail("should not re-extract"))
    assert s1.run(video, scratch / "data", verbose=False) == vdir / "transcript.json"


def test_transcription_rejects_missing_file(scratch):
    with pytest.raises(s1.TranscriptionError):
        s1.run(scratch / "nope.mp4", scratch / "data", verbose=False)


def test_empty_transcription_raises(scratch, monkeypatch):
    video = scratch / "silent.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(s1, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(s1, "extract_audio", lambda v, w: w)
    monkeypatch.setattr(s1, "transcribe", lambda *a: [{"start": 0, "end": 1, "text": "[Music]"}])
    with pytest.raises(s1.TranscriptionError, match="no speech"):
        s1.run(video, scratch / "data", verbose=False)
    assert not (scratch / "data" / "silent" / "transcript.json").exists()


def test_parse_json3_merges_fragments_and_keeps_times():
    data = {"events": [
        {"tStartMs": 1000, "dDurationMs": 1500, "segs": [{"utf8": "a deadlock"}]},
        {"tStartMs": 2500, "dDurationMs": 100, "aAppend": 1, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 2600, "dDurationMs": 1400, "segs": [{"utf8": " is a permanent wait."}]},
        {"tStartMs": 9000, "dDurationMs": 2000, "segs": [{"utf8": "next idea"}]},
    ]}
    segs = ingest.parse_json3(data)
    assert segs[0] == {"start": 1.0, "end": 4.0, "text": "a deadlock is a permanent wait."}
    assert segs[1]["start"] == 9.0 and segs[1]["text"] == "next idea"


# ---------------------------------------------------------------- ingestion

def test_validate_source(scratch):
    assert ingest.validate_source(url="https://youtu.be/abcdefghijk")[0] == "url"
    for bad in ["ftp://x/y", "not a url", "https://"]:
        with pytest.raises(ingest.IngestError):
            ingest.validate_source(url=bad)
    with pytest.raises(ingest.IngestError):
        ingest.validate_source(file=scratch / "missing.mp4")
    (scratch / "notes.docx").write_bytes(b"PK")
    with pytest.raises(ingest.IngestError, match="unsupported"):
        ingest.validate_source(file=scratch / "notes.docx")
    (scratch / "notes.pdf").write_bytes(b"%PDF")                     # PDFs are supported documents
    assert ingest.validate_source(file=scratch / "notes.pdf")[0] == "file"
    (scratch / "empty.mp4").write_bytes(b"")
    with pytest.raises(ingest.IngestError, match="empty"):
        ingest.validate_source(file=scratch / "empty.mp4")
    with pytest.raises(ingest.IngestError):
        ingest.validate_source()


def test_ingest_local_file_end_to_end(scratch, monkeypatch, tmp_path):
    """Local video -> (mocked) Whisper -> real SSIM -> real index build."""
    import config
    video = _make_video(tmp_path / "My Lecture.mp4", ["Deadlocks", "Banker"], seconds=4)
    monkeypatch.setattr(config, "LECTURES_DIR", scratch / "lectures")

    def fake_transcribe_run(video, outdir, *a, **k):
        vdir = Path(outdir) / Path(video).stem
        vdir.mkdir(parents=True, exist_ok=True)
        segs = [{"start": i * 2.0, "end": i * 2.0 + 1.5,
                 "text": f"sentence {i} about deadlock and resources"} for i in range(4)]
        (vdir / "transcript.json").write_text(json.dumps({"video_id": vdir.name, "segments": segs}))
        return vdir / "transcript.json"
    monkeypatch.setattr(s1, "run", fake_transcribe_run)

    log = []
    out = ingest.ingest(file=video, data_dir=scratch / "data", embed_key="hash",
                        progress=log.append, ssim_threshold=0.92,
                        index_out=scratch / "idx")
    assert out["video_id"] == "my_lecture"
    slides = json.loads((scratch / "data/my_lecture/slides.json").read_text())["slides"]
    assert len(slides) == 2
    assert Path(out["index"], "index.faiss").exists()
    assert log[-1]["state"] == "done"
    assert (scratch / "data/my_lecture/ingest_status.json").exists()


# ---------------------------------------------------------------- slides (real SSIM)

def _make_video(path, titles, seconds=6, fps=5, moving_cursor=True):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for s, txt in enumerate(titles):
        for f in range(seconds * fps):
            img = np.full((360, 640, 3), 255, np.uint8)
            cv2.putText(img, txt, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
            for k in range(4):
                cv2.rectangle(img, (40 + s * 30, 130 + k * 45), (560 - s * 60, 150 + k * 45),
                              (60, 60, 60), -1)
            if moving_cursor:
                cv2.circle(img, (100 + f * 8, 300), 6, (0, 0, 255), -1)
            w.write(img)
    w.release()
    return path


@pytest.fixture(scope="module")
def three_slide_video(tmp_path_factory):
    return _make_video(tmp_path_factory.mktemp("v") / "lec.mp4",
                       ["Deadlocks", "Four conditions", "Banker's algorithm"])


@pytest.mark.parametrize("sampler", ["fps", "opencv"])
def test_ssim_detects_slide_changes_and_ignores_cursor(three_slide_video, tmp_path, sampler):
    slides, duration = s2.detect_slides(three_slide_video, tmp_path, 1.0, 0.92, 2.0, "ssim", sampler)
    assert len(slides) == 3
    assert [s["t_start"] for s in slides] == [0.0, 6.0, 12.0]
    assert slides[-1]["t_end"] >= 17.0
    assert [s["slide_key"] for s in slides] == [f"lec__slide_{i:03d}" for i in range(3)]
    assert all(s["timestamp"] == s["t_start"] and s["source_video_id"] == "lec" for s in slides)
    assert all((tmp_path / s["image"]).exists() for s in slides)


def test_keyframe_mode_finds_the_same_slides_within_one_keyframe_gap(three_slide_video, tmp_path):
    how, _, frames = s2.frame_source(three_slide_video, 1.0, "keyframes")
    times = [t for t, _ in frames]
    gap = max(b - a for a, b in zip(times, times[1:]))
    slides, _ = s2.detect_slides(three_slide_video, tmp_path, 1.0, 0.92, 2.0, "ssim", "keyframes")
    assert "keyframes" in how and len(slides) == 3
    for got, true in zip([s["t_start"] for s in slides], [0.0, 6.0, 12.0]):
        assert true <= got <= true + gap


def test_auto_uses_keyframes_when_they_are_close(three_slide_video):
    how, _, _ = s2.frame_source(three_slide_video, 1.0, "auto")
    assert "keyframes" in how


def test_ssim_threshold_merges_similar_template_slides(three_slide_video, tmp_path):
    # measured SSIM between these template-similar slides is ~0.85-0.88, so the
    # default threshold under-segments them: a real property worth reporting
    slides, _ = s2.detect_slides(three_slide_video, tmp_path, 1.0, 0.80, 2.0, "ssim")
    assert len(slides) == 1


def test_static_video_gives_one_slide(tmp_path):
    v = _make_video(tmp_path / "static.mp4", ["Only slide"], seconds=5, moving_cursor=False)
    slides, _ = s2.detect_slides(v, tmp_path, 1.0, 0.85, 2.0, "ssim")
    assert len(slides) == 1


def test_corrupt_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all")
    with pytest.raises(s2.SlideDetectionError):
        s2.detect_slides(bad, tmp_path, 1.0, 0.85, 2.0, "ssim")


def test_transcription_and_slides_run_at_the_same_time(scratch, monkeypatch, tmp_path):
    """Both steps sleep 1.5 s; run in parallel the whole ingestion takes well under 3 s."""
    import time as _t
    import config
    video = _make_video(tmp_path / "par.mp4", ["A", "B"], seconds=4)
    monkeypatch.setattr(config, "LECTURES_DIR", scratch / "lectures")
    real_slides = s2.run

    def slow_transcribe(video, outdir, *a, **k):
        _t.sleep(1.5)
        vdir = Path(outdir) / Path(video).stem
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "transcript.json").write_text(json.dumps({"segments": [
            {"start": 0, "end": 2, "text": "words about deadlock " * 5}]}))
        return vdir / "transcript.json"

    def slow_slides(*a, **k):
        _t.sleep(1.5)
        return real_slides(*a, **k)
    monkeypatch.setattr(s1, "run", slow_transcribe)
    monkeypatch.setattr(s2, "run", slow_slides)
    t0 = _t.time()
    out = ingest.ingest(file=video, data_dir=scratch / "data", embed_key="hash", rebuild=False)
    assert _t.time() - t0 < 2.8 and out["processing_seconds"] < 2.8


def test_transcription_failure_still_reported_when_parallel(scratch, monkeypatch, tmp_path):
    import config
    video = _make_video(tmp_path / "bad.mp4", ["A"], seconds=3)
    monkeypatch.setattr(config, "LECTURES_DIR", scratch / "lectures")

    def fail(*a, **k):
        raise s1.TranscriptionError("Groq rejected the key")
    monkeypatch.setattr(s1, "run", fail)
    with pytest.raises(ingest.IngestError, match="Groq rejected the key"):
        ingest.ingest(file=video, data_dir=scratch / "data", embed_key="hash", rebuild=False)


def test_keyframes_without_ffprobe_like_the_bundled_ffmpeg(three_slide_video, tmp_path, monkeypatch):
    real = s2._shutil.which
    monkeypatch.setattr(s2._shutil, "which", lambda n: None if n == "ffprobe" else real(n))
    how, _, frames = s2.frame_source(three_slide_video, 1.0, "auto")
    assert "showinfo" in how
    slides, _ = s2.detect_slides(three_slide_video, tmp_path, 1.0, 0.92, 2.0, "ssim")
    assert len(slides) == 3
    monkeypatch.setattr(s2._shutil, "which", real)
    _, _, with_probe = s2.frame_source(three_slide_video, 1.0, "keyframes")
    monkeypatch.setattr(s2._shutil, "which", lambda n: None if n == "ffprobe" else real(n))
    _, _, without = s2.frame_source(three_slide_video, 1.0, "keyframes")
    assert [t for t, _ in with_probe] == [t for t, _ in without]
