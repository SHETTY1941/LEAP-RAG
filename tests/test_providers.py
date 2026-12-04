"""Whisper audio input (no PyAV) and Groq model handling (retired models, reasoning models)."""

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import llm
import stage1_transcribe as s1


# ---------------------------------------------------------------- whisper

def _wav(path, rate=16000, channels=1, seconds=1):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-ar", str(rate),
                    "-ac", str(channels), str(path)], check=True)
    return path


def test_load_wav_gives_float_samples(tmp_path):
    a = s1.load_wav(_wav(tmp_path / "a.wav"))
    assert a.dtype == np.float32 and a.shape == (16000,)
    assert -1.0 <= a.min() < 0 < a.max() <= 1.0


def test_load_wav_rejects_wrong_format(tmp_path):
    with pytest.raises(s1.TranscriptionError, match="16 kHz mono"):
        s1.load_wav(_wav(tmp_path / "b.wav", rate=44100, channels=2))


def test_whisper_receives_samples_not_a_path(tmp_path, monkeypatch):
    """Regression: a file path makes faster-whisper 1.2.1 decode with PyAV, which fails on PyAV 19."""
    seen = {}

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, audio, **kw):
            seen["audio"] = audio
            seg = types.SimpleNamespace(start=0.0, end=1.0, text=" hello ")
            info = types.SimpleNamespace(language="en", language_probability=0.99)
            return iter([seg]), info

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(s1, "pick_device", lambda: ("cpu", "int8"))
    out = s1.transcribe(_wav(tmp_path / "c.wav"), "tiny", None)
    assert isinstance(seen["audio"], np.ndarray) and seen["audio"].dtype == np.float32
    assert out == [{"id": 0, "start": 0.0, "end": 1.0, "text": "hello"}]


# ---------------------------------------------------------------- groq

class _FakeGroq:
    """Records requests; replies from a script of (content, finish_reason) or an exception."""
    script, calls, served = [], [], []

    def __init__(self, api_key, **kwargs):
        _FakeGroq.client_kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        self.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(
            data=[types.SimpleNamespace(id=m) for m in _FakeGroq.served]))

    def _create(self, **kw):
        _FakeGroq.calls.append(kw)
        item = _FakeGroq.script.pop(0)
        if isinstance(item, Exception):
            raise item
        content, finish = item
        msg = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish)])


@pytest.fixture
def fake_groq(monkeypatch):
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=_FakeGroq))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    _FakeGroq.script, _FakeGroq.calls, _FakeGroq.served = [], [], []
    llm._groq_substitute.clear()
    return _FakeGroq


def test_default_groq_model_is_current():
    assert llm.GROQ_DEFAULT_MODEL == "openai/gpt-oss-120b"
    assert "llama-3.3-70b-versatile" not in llm.DEFAULT_MODELS.values()


def test_reasoning_model_gets_low_effort_and_token_floor(fake_groq):
    fake_groq.script = [("OK", "stop")]
    assert llm._groq("sys", "Reply OK", "openai/gpt-oss-120b", max_tokens=5) == "OK"
    kw = fake_groq.calls[0]
    assert kw["extra_body"] == {"include_reasoning": False, "reasoning_effort": "low"}
    assert kw["max_tokens"] >= 1024                      # 5 tokens would be eaten by reasoning
    assert fake_groq.client_kwargs.get("max_retries", 0) >= 5      # rides out rate limits


def test_ordinary_model_request_unchanged(fake_groq):
    fake_groq.script = [("hi", "stop")]
    llm._groq("sys", "u", "some-other-model", max_tokens=50)
    assert fake_groq.calls[0]["extra_body"] is None and fake_groq.calls[0]["max_tokens"] == 50


def test_empty_reply_from_reasoning_is_retried_with_more_tokens(fake_groq):
    fake_groq.script = [("", "length"), ("final answer", "stop")]
    assert llm._groq("s", "u", "openai/gpt-oss-120b", 50) == "final answer"
    assert fake_groq.calls[1]["max_tokens"] > fake_groq.calls[0]["max_tokens"]


RETIRED = Exception("Error code: 404 - {'error': {'message': 'The model `llama-3.3-70b-versatile` "
                    "does not exist', 'code': 'model_not_found'}}")


def test_retired_model_switches_to_a_served_model(fake_groq, capsys):
    fake_groq.served = ["whisper-large-v3-turbo", "openai/gpt-oss-safeguard-20b",
                        "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
    fake_groq.script = [RETIRED, ("answer", "stop"), ("second", "stop")]
    assert llm._groq("s", "u", "llama-3.3-70b-versatile", 100) == "answer"
    assert fake_groq.calls[1]["model"] == "openai/gpt-oss-120b"
    assert "no longer available" in capsys.readouterr().out
    llm._groq("s", "u", "llama-3.3-70b-versatile", 100)          # remembered: no extra 404
    assert fake_groq.calls[2]["model"] == "openai/gpt-oss-120b" and len(fake_groq.calls) == 3


def test_pick_groq_model_skips_non_chat_models():
    assert llm.pick_groq_model(["whisper-large-v3", "openai/gpt-oss-safeguard-20b",
                                "qwen/qwen3.8-27b"]) == "qwen/qwen3.8-27b"
    assert llm.pick_groq_model(["whisper-large-v3"]) is None


def test_retired_model_gives_actionable_error(fake_groq):
    fake_groq.served = []                                           # nothing to switch to
    fake_groq.script = [RETIRED]
    with pytest.raises(RuntimeError) as e:
        llm._groq("s", "u", "llama-3.3-70b-versatile", 100)
    assert "GROQ_MODEL" in str(e.value) and "openai/gpt-oss-120b" in str(e.value)


def test_openai_compatible_groq_url_gets_reasoning_params(monkeypatch):
    import requests
    import config
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.groq.com/openai/v1")
    sent = {}

    class R:
        status_code, headers, text = 200, {}, ""
        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def post(url, json=None, headers=None, timeout=None):
        sent.update(json)
        return R()
    monkeypatch.setattr(requests, "post", post)
    assert llm._openai("s", "u", "openai/gpt-oss-20b", 5) == "ok"
    assert sent["include_reasoning"] is False and sent["max_tokens"] >= 1024


def test_openai_compatible_missing_model_message(monkeypatch):
    import requests
    import config
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://llm.example/v1")

    class R:
        status_code, headers = 404, {}
        text = '{"error": {"message": "The model `x` does not exist", "code": "model_not_found"}}'
    monkeypatch.setattr(requests, "post", lambda *a, **k: R())
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        llm._openai("s", "u", "x", 100)


def test_whisper_falls_back_to_cpu_when_gpu_libraries_missing(tmp_path, monkeypatch):
    devices = []

    class FakeModel:
        def __init__(self, size, device, compute_type):
            self.device = device
            devices.append(device)

        def transcribe(self, audio, **kw):
            def gen():
                if self.device == "cuda":
                    raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
                yield types.SimpleNamespace(start=0.0, end=1.0, text=" ok ")
            return gen(), types.SimpleNamespace(language="en", language_probability=0.9)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(s1, "pick_device", lambda: ("cuda", "float16"))
    out = s1.transcribe(_wav(tmp_path / "g.wav"), "tiny", None)
    assert devices == ["cuda", "cpu"] and out[0]["text"] == "ok"


def test_unrelated_whisper_errors_are_not_hidden(tmp_path, monkeypatch):
    class Bad:
        def __init__(self, *a, **k):
            raise RuntimeError("model file corrupt")
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Bad))
    monkeypatch.setattr(s1, "pick_device", lambda: ("cuda", "float16"))
    with pytest.raises(RuntimeError, match="corrupt"):
        s1.transcribe(_wav(tmp_path / "h.wav"), "tiny", None)


def test_groq_upload_timeout_gives_a_clear_message(tmp_path, monkeypatch):
    # found in a real run: a slow connection made the Groq audio upload time out with a
    # long traceback; it now waits longer, sends smaller audio and explains what to do
    import shutil
    import sys
    import types
    import wave
    import pytest
    import stage1_transcribe as s1
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * 3)                       # 3 s of silence
    seen = {}

    class APITimeoutError(Exception):
        pass

    class FakeGroq:
        def __init__(self, api_key, **kw):
            seen.update(kw)
            def create(**k):
                seen["bytes"] = len(k["file"][1])
                raise APITimeoutError("Request timed out.")
            self.audio = types.SimpleNamespace(transcriptions=types.SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=FakeGroq))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    with pytest.raises(s1.TranscriptionError, match="hotspot"):
        s1.transcribe_groq(wav, None)
    assert seen["timeout"] >= 300 and seen["max_retries"] >= 4
    assert seen["bytes"] < 3 * 32000 / 8 * 1.5                       # ~32 kbps, not 64
