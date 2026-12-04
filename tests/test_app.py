"""Run the real Streamlit app headlessly (streamlit.testing.AppTest) on the fixture index."""

from pathlib import Path

import pytest

import config
import llm

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app_env(monkeypatch, fixture_root, slide_index):
    monkeypatch.setattr(config, "INDEX_ROOT", fixture_root)
    monkeypatch.setattr(config, "DATA_DIR", fixture_root / "data")
    monkeypatch.setattr(config, "LECTURES_DIR", fixture_root / "lectures")
    monkeypatch.setattr(llm, "answer", lambda *a, **k:
                        "Answer: Circular wait is a cycle of waiting processes [1].\n"
                        "Explanation: See the example [2].")


def _run():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_loads_with_index(app_env):
    at = _run()
    assert at.title[0].value == "🎓 LEAP-RAG"
    assert "index_slide" in at.sidebar.selectbox[0].options


@pytest.mark.parametrize("method", ["leap", "hybrid", "dense"])
def test_app_answers_a_question(app_env, method):
    at = _run()
    at.sidebar.radio[0].set_value(method).run()
    at.text_input(key="q_ask").input("Explain circular wait with an example.").run()
    at.button(key="ask_btn").click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Circular wait is a cycle" in text
    assert ("Evidence path" if method == "leap" else "Retrieved evidence") in \
        [s.value for s in at.subheader]


def test_app_compare_tab(app_env):
    at = _run()
    at.text_input(key="q_cmp").input("What is a deadlock?").run()
    at.button(key="cmp_btn").click().run()
    assert not at.exception, at.exception
    assert any("Shared segments" in i.value for i in at.info)


def test_app_without_index_still_offers_ingest(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INDEX_ROOT", tmp_path)
    at = _run()
    assert any("Ingest" in w.value for w in at.sidebar.warning)


def test_app_study_tab_and_follow_up(app_env, monkeypatch):
    import json as _json
    monkeypatch.setattr(llm, "complete", lambda *a, **k: _json.dumps(
        {"summary": ["Circular wait is a cycle of waiting processes."],
         "learn_first": ["What a resource is", "Deadlock definition"], "comes_next": []}))
    at = _run()
    at.text_input(key="q_study").input("Explain circular wait with an example.").run()
    at.button(key="study_btn").click().run()
    assert not at.exception, at.exception
    heads = [s.value for s in at.subheader]
    assert "📖 The lecturer's explanation" in heads and "🧱 Learn these first" in heads
    text = " ".join(m.value for m in at.markdown)
    assert "What a resource is" in text and "Circular wait is a cycle" in text
    follow = next(b for b in at.button if b.key and b.key.startswith("lf_1_"))
    follow.click().run()                                   # "Study this ->" on the first prerequisite
    assert not at.exception, at.exception
    assert at.text_input(key="q_study").value == "What a resource is"
    assert "📖 The lecturer's explanation" in [s.value for s in at.subheader]


def test_app_overview_and_general_answers(app_env, monkeypatch, tmp_path):
    import json as _json
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    def fake_complete(system, user, *a, **k):
        if "describe what a recorded lecture covers" in system:
            return _json.dumps({"summary": "A lecture about deadlocks.",
                                "topics": [{"title": "Resources", "start": "00:40"}]})
        return "In general, round robin gives each process a time slice."
    monkeypatch.setattr(llm, "complete", fake_complete)
    # no reranker in this environment, so the LLM itself refuses (as a real model would)
    monkeypatch.setattr(llm, "answer", lambda *a, **k: "That wasn't covered in the indexed lectures.")
    at = _run()
    at.text_input(key="q_ask").input("what contains in this video").run()
    at.button(key="ask_btn").click().run()
    assert not at.exception, at.exception
    assert any("covers" in s.value for s in at.subheader)
    assert "Resources" in " ".join(m.value for m in at.markdown)
    at.text_input(key="q_ask").input("How does round robin scheduling pick a quantum?").run()
    at.button(key="ask_btn").click().run()
    assert not at.exception, at.exception
    assert any("NOT from your lecture" in i.value for i in at.info)
