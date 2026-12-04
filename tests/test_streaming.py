"""Word-by-word answers for the chat app: every backend, fallback rules, and identical final results."""

import json
import sys
import types

import pytest

import config
import llm
import pipeline


def _chunk(text):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))])


def test_groq_stream(monkeypatch):
    sent = {}

    class G:
        def __init__(self, api_key, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        def create(self, **kw):
            sent.update(kw)
            return iter([_chunk("Answer: "), _chunk(None), _chunk("javac compiles [1].")])
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=G))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    assert "".join(llm._stream_groq("s", "u", "openai/gpt-oss-120b", 100)) == "Answer: javac compiles [1]."
    assert sent["stream"] is True and sent["extra_body"]["include_reasoning"] is False


class _SSE:
    status_code = 200

    def __init__(self, lines, ctype="text/event-stream"):
        self.lines, self.headers = lines, {"Content-Type": ctype}

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)

    def json(self):
        return {"choices": [{"message": {"content": "whole reply"}}]}


def test_openai_compatible_sse_stream(monkeypatch):
    import requests
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://x.example/v1")
    lines = ["", "data: " + json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
             ": keep-alive", "data: " + json.dumps({"choices": [{"delta": {"content": "lo"}}]}),
             "data: [DONE]", "data: " + json.dumps({"choices": [{"delta": {"content": "IGNORED"}}]})]
    monkeypatch.setattr(requests, "post", lambda *a, **k: _SSE(lines))
    assert list(llm._stream_openai("s", "u", "m", 50)) == ["Hel", "lo"]


def test_endpoint_that_ignores_streaming(monkeypatch):
    import requests
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://x.example/v1")
    monkeypatch.setattr(requests, "post", lambda *a, **k: _SSE([], ctype="application/json"))
    assert list(llm._stream_openai("s", "u", "m", 50)) == ["whole reply"]


def test_auto_falls_back_only_before_first_piece(monkeypatch):
    def dead(*a):
        raise RuntimeError("down")
        yield

    def ok(*a):
        yield "fine"
    monkeypatch.setattr(llm, "auto_order", lambda: ["openai", "ollama"])
    monkeypatch.setitem(llm.STREAMERS, "openai", dead)
    monkeypatch.setitem(llm.STREAMERS, "ollama", ok)
    assert list(llm.stream_complete("s", "u")) == ["fine"]

    def breaks_midway(*a):
        yield "half"
        raise RuntimeError("connection lost")
    monkeypatch.setitem(llm.STREAMERS, "openai", breaks_midway)
    with pytest.raises(RuntimeError, match="connection lost"):
        list(llm.stream_complete("s", "u"))          # no silent switch after text was shown


def test_streamed_answer_equals_normal_answer(retr_ce):
    raw = "Answer: A deadlock is a permanent wait [1].\nExplanation: Processes wait [1][2]."
    normal = pipeline.answer_question(retr_ce, "What is a deadlock?", "leap", llm_fn=lambda p, e: raw)
    pending = pipeline.answer_question(retr_ce, "What is a deadlock?", "leap", stream=True)
    assert pending["status"] == "pending" and "Lecture excerpts" in pending["context"]
    final = pipeline.finalize_answer(pending, raw)
    for key in ("status", "answer", "explanation"):
        assert final[key] == normal[key]
    assert [e["chunk_id"] for e in final["evidence"]] == [e["chunk_id"] for e in normal["evidence"]]
    assert final["metadata"]["cited"] == normal["metadata"]["cited"] == [1, 2]
    assert "_evidence_raw" not in final
    json.dumps(final)


def test_stream_mode_still_refuses_before_any_llm_call(retr_ce):
    r = pipeline.answer_question(retr_ce, "How does round robin scheduling pick a quantum?", "leap", stream=True)
    assert r["status"] == "insufficient_evidence"


def test_groq_stream_switches_away_from_a_retired_model(monkeypatch):
    """Regression: the chat app streams, and a retired GROQ_MODEL used to break every answer."""
    sent = []

    class G:
        def __init__(self, api_key, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
            self.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(
                data=[types.SimpleNamespace(id=m) for m in ("whisper-large-v3", "openai/gpt-oss-120b")]))

        def create(self, **kw):
            sent.append(kw["model"])
            if kw["model"] == "llama-3.3-70b-versatile":
                raise Exception("Error code: 404 - The model `llama-3.3-70b-versatile` does not exist "
                                "(code: model_not_found)")
            return iter([_chunk("Answer: ok [1].")])
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=G))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    llm._groq_substitute.clear()
    assert "".join(llm._stream_groq("s", "u", "llama-3.3-70b-versatile", 100)) == "Answer: ok [1]."
    assert sent == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    "".join(llm._stream_groq("s", "u", "llama-3.3-70b-versatile", 100))
    assert sent[-1] == "openai/gpt-oss-120b" and len(sent) == 3        # remembered: no second 404
    llm._groq_substitute.clear()
