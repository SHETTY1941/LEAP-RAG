"""Whole-lecture revision notes (stage11): uses plain instructions and survives messy replies."""

import json

import pytest

import llm
import stage11_notes as notes


def _fake_complete(wrap):
    calls = []

    def fn(system, user, backend="auto", model=None, max_tokens=400):
        calls.append((system, user))
        if "section summaries" in user:
            body = {"overview": "This lecture covers deadlocks and paging.",
                    "questions": ["What is a deadlock?", "What is a page table?"]}
        else:
            body = {"heading": "Section heading",
                    "points": [{"text": "A key point from this section.", "from": 1},
                               {"text": "A point citing a missing excerpt.", "from": 99}],
                    "terms": [{"term": "deadlock", "definition": "permanent wait"}]}
        text = json.dumps(body)
        return f"Answer: {text}\nExplanation: done" if wrap else text
    fn.calls = calls
    return fn


@pytest.mark.parametrize("wrap", [False, True])
def test_notes_use_plain_instructions_and_parse(retr, monkeypatch, wrap):
    fake = _fake_complete(wrap)
    monkeypatch.setattr(llm, "complete", fake)
    monkeypatch.setattr(llm, "answer", lambda *a, **k: pytest.fail("notes must not use llm.answer"))
    md = notes.make_notes(retr, "synthetic_os_deadlock", "auto", None, "English", verbose=False)
    assert all(system == notes.NOTES_SYSTEM for system, _ in fake.calls)
    assert "This lecture covers deadlocks and paging." in md
    assert "## Section heading" in md and "A key point from this section." in md
    assert "missing excerpt" not in md                  # invented citation dropped
    assert "[`00:00`](https://www.youtube.com/watch?v=AAAAAAAAAAA&t=0s)" in md   # clickable timestamp
    assert "**deadlock**" in md and "1. What is a deadlock?" in md


def test_notes_survive_unparseable_reply(retr, monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "Sorry, here are notes:\n- point one\n- point two")
    md = notes.make_notes(retr, "synthetic_os_deadlock", "auto", None, "English", verbose=False)
    assert "point one" in md


def test_translation_uses_plain_instructions(retr, monkeypatch):
    seen = []

    def fake(system, user, backend="auto", model=None, max_tokens=400):
        seen.append(user)
        if user.startswith("Translate"):
            return "TRANSLATED"
        return json.dumps({"heading": "h", "points": [{"text": "p", "from": 1}], "terms": []})
    monkeypatch.setattr(llm, "complete", fake)
    assert notes.make_notes(retr, "synthetic_os_paging", "auto", None, "Hindi", verbose=False) == "TRANSLATED"
    assert any("into Hindi" in u for u in seen)
