"""The chat app, run headlessly (streamlit.testing.AppTest), following a real student's conversation."""

import json
from pathlib import Path

import pytest

import config
import llm
import study
import tutor

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "chat_app.py")


SEEN = {}


def _pieces(text):
    for i in range(0, len(text), 7):
        yield text[i:i + 7]


@pytest.fixture
def env(monkeypatch, fixture_root, slide_index, tmp_path):
    data = tmp_path / "data"
    import shutil
    shutil.copytree(fixture_root / "data", data)          # notes/overview caches go here, not the fixture
    monkeypatch.setattr(config, "INDEX_ROOT", fixture_root)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "LECTURES_DIR", tmp_path / "lectures")
    monkeypatch.setattr(config, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setenv("LEAP_PREBUILD", "0")              # no background LLM work in tests
    SEEN.clear()
    SEEN["systems"] = []
    seen = SEEN

    def stream_complete(system, user, *a, **k):
        seen["systems"].append(system)
        if system in (tutor.CONCEPT_SYSTEM, tutor.PATH_SYSTEM):
            partial = "acid" in user.lower()
            yield from _pieces("ACID is only mentioned briefly [1].\nCOVERAGE: partial" if partial else
                               "A deadlock is a permanent wait between processes [1]. "
                               "First understand resources [2].\nTITLES: [1] What a deadlock is; [2] Resources"
                               "\nCOVERAGE: full")
        elif system == tutor.SUMMARY_SYSTEM:
            yield from _pieces("1. Resources [00:40]\n2. Deadlock [01:50]\n3. Conditions [02:50]")
        else:                                              # general answer
            seen["general_system"] = system
            yield from _pieces("In general, round robin uses a time quantum.")
    monkeypatch.setattr(llm, "stream_complete", stream_complete)

    def complete(system, user, *a, **k):
        if "describe what a recorded lecture covers" in system:
            return json.dumps({"summary": "A lecture about deadlocks.",
                               "topics": [{"title": "Resources", "start": "00:40"},
                                          {"title": "Deadlock", "start": "01:50"}]})
        if "revision notes" in system:                     # stage11 notes (map / reduce)
            if "section summaries" in user:
                return json.dumps({"overview": "Deadlocks, their conditions and avoidance.",
                                   "questions": ["What is a deadlock?"]})
            return json.dumps({"heading": "Section", "points": [{"text": "A key point.", "from": 1}],
                               "terms": []})
        return json.dumps({"summary": [], "learn_first": ["What a resource is", "Deadlock definition"],
                           "comes_next": ["Banker's algorithm"]})
    monkeypatch.setattr(llm, "complete", complete)
    return tmp_path


def _run():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def _ask(at, q):
    at.chat_input[0].set_value(q).run()
    assert not at.exception, at.exception
    return at


def _scope(at, value):
    box = next(s for s in at.sidebar.selectbox if s.key and s.key.startswith("scope_"))
    box.set_value(value).run()
    assert not at.exception, at.exception
    return at


def _deadlock():
    return _scope(_run(), "synthetic_os_deadlock")


def _no_path(monkeypatch, when=lambda q: True):
    """Make the evidence-path stage find nothing for questions where when(q) is true."""
    import pipeline
    real = pipeline.answer_question

    def fake(retr, q, *a, **k):
        r = real(retr, q, *a, **k)
        if when(q):
            r.update(status="insufficient_evidence")
            r.pop("_evidence_raw", None)
        return r
    monkeypatch.setattr(pipeline, "answer_question", fake)


def _chat_json(env):
    return json.loads(next((env / "history").glob("*.json")).read_text())


# ---------------------------------------------------------------- basics

def test_empty_chat_shows_welcome(env):
    at = _run()
    assert "What do you want to learn?" in _texts(at)


def test_hi_is_a_greeting_not_a_search(env):
    at = _ask(_run(), "hi")
    assert "study assistant for" in _texts(at) and "▶" not in _texts(at)
    at = _ask(at, "What does the page table do?")
    assert _chat_json(env)["title"] == "What does the page table do?"


# ---------------------------------------------------------------- the LEAP-RAG answer

def test_concept_answer_is_built_from_the_leap_evidence_path(env):
    at = _ask(_deadlock(), "Explain circular wait with an example")
    t = _texts(at)
    assert "permanent wait between processes [1]" in t                  # explanation, cited
    assert "COVERAGE" not in t                                          # control line removed
    assert "Learning path" in t and "main explanation" in t             # the path, in teaching order
    assert tutor.PATH_SYSTEM in SEEN["systems"]                         # written from the evidence path
    msg = _chat_json(env)["messages"][1]
    starts = [s["start"] for s in msg["sources"]]
    assert starts == sorted(starts)                                     # teaching order
    assert "core" in {s["role"] for s in msg["sources"]}
    assert [s["n"] for s in msg["sources"]] == list(range(1, len(starts) + 1))
    why = msg["why"]                                                    # the four LEAP scores per step
    assert {"relevance", "concept", "temporal", "redundancy"} <= set(why[0])
    assert msg["path_stats"]["selected"] == len(msg["sources"])
    assert "Why these parts?" in " ".join(e.label for e in at.expander)
    assert "TITLES" not in t and msg["sources"][0]["label"] == "What a deadlock is"   # readable titles


def test_brief_mention_adds_labelled_general_knowledge_in_the_lectures_subject(env):
    at = _ask(_deadlock(), "what is acid properties")
    t = _texts(at)
    assert "only mentioned briefly" in t and "More on this - general knowledge, not from your lecture" in t
    assert "synthetic os deadlock" in SEEN["general_system"].lower()   # interpreted in the lecture's subject
    assert _chat_json(env)["messages"][1]["coverage"] == "partial"


def test_lecturers_words_only(env):
    at = _deadlock()
    at.sidebar.radio(key="style").set_value("Lecturer's words only").run()
    at = _ask(at, "What is a deadlock?")
    t = _texts(at)
    assert "Learning path" in t and "A deadlock is a situation" in t
    assert tutor.PATH_SYSTEM not in SEEN["systems"] and tutor.CONCEPT_SYSTEM not in SEEN["systems"]


def test_not_covered_gets_general_answer(env, monkeypatch):
    _no_path(monkeypatch)
    real = study.study
    monkeypatch.setattr(study, "study", lambda *a, **k: {**real(*a, **k), "status": "not_covered",
                                                          "closest": [], "metadata": {"reason": "x"}})
    at = _ask(_deadlock(), "How does round robin scheduling pick a quantum?")
    t = _texts(at)
    assert "This isn't covered in your lecture." in t and "time quantum" in t


def test_lecture_question_not_found_shows_contents_not_general_answer(env, monkeypatch):
    _no_path(monkeypatch)
    real = study.study
    monkeypatch.setattr(study, "study", lambda *a, **k: {**real(*a, **k), "status": "not_covered",
                                                          "closest": [], "metadata": {"reason": "x"}})
    at = _ask(_deadlock(), "what does the lecturer say about kubernetes in this video")
    t = _texts(at)
    assert "couldn't find that exact thing" in t and "Topics and timestamps" in t
    assert "General answer" not in t


# ---------------------------------------------------------------- the real conversation

def test_contents_then_timestamps_then_a_new_question(env):
    at = _ask(_deadlock(), "what topics it conatins")
    t = _texts(at)
    assert "Topics and timestamps" in t and "1. **" in t and "Resources" in t
    at = _ask(at, "give time stamps of those every topic")
    assert _chat_json(env)["messages"][3]["kind"] == "overview"          # the list again, not "no access"
    at = _ask(at, "what is acid properties")
    msg = _chat_json(env)["messages"][5]
    assert "context_query" not in msg                                    # a new question, not merged


@pytest.mark.parametrize("q", ["list of contents..",
                               "now provide what content does this video conatin list them and give"])
def test_real_student_overview_questions(env, q):
    t = _texts(_ask(_deadlock(), q))
    assert "covers" in t and "Resources" in t and "General answer" not in t


def test_summary_styles_differ(env):
    at = _ask(_deadlock(), "summarize in detail")
    detailed = _chat_json(env)["messages"][1]["content"]
    assert "Revision notes" in detailed and "A key point." in detailed  # section-by-section notes
    at = _ask(at, "summary in 5 points")
    short = _chat_json(env)["messages"][3]["content"]
    assert short.startswith("1. Resources [00:40]") and short != detailed
    assert tutor.SUMMARY_SYSTEM in SEEN["systems"]


def test_follow_up_learn_first_uses_previous_question(env):
    at = _ask(_deadlock(), "What is a deadlock?")
    at = _ask(at, "to learn this what topic should we laern firest")
    t = _texts(at)
    assert "Searched together with your previous question" in t
    assert _chat_json(env)["messages"][3]["context_query"].startswith("What is a deadlock?")


# ---------------------------------------------------------------- chats and lectures

def test_new_chat_is_about_the_newest_lecture_only(env):
    at = _run()
    assert "synthetic os paging" in _texts(at).lower()
    _ask(at, "What does the page table do?")
    chat = _chat_json(env)
    assert chat["lectures"] == ["synthetic_os_paging"]
    assert {s["video_id"] for s in chat["messages"][1]["sources"]} == {"synthetic_os_paging"}


def test_switching_lecture_is_saved_and_restored(env):
    at = _ask(_deadlock(), "What is a deadlock?")
    assert _chat_json(env)["lectures"] == ["synthetic_os_deadlock"]
    at.sidebar.button(key="new_chat").click().run()
    assert "synthetic os paging" in _texts(at).lower()
    next(b for b in at.sidebar.button if b.key and b.key.startswith("open_")).click().run()
    assert "synthetic os deadlock" in _texts(at).lower()


def test_all_lectures_option(env):
    at = _ask(_scope(_run(), "__all__"), "what contains in this video")
    assert _texts(at).count("covers") >= 2
    assert _chat_json(env)["lectures"] == []


def test_no_lectures_yet(env, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INDEX_ROOT", tmp_path / "nothing")
    assert "Add a lecture to start" in _texts(_run())


# ---------------------------------------------------------------- finding the topic, and watching it

def test_question_wrapped_in_chat_words_still_finds_the_topic(env, monkeypatch):
    _no_path(monkeypatch, when=lambda q: "tomorrow" in q)           # the chatty sentence finds nothing
    real = study.study

    def fussy(retr, q, *a, **k):                          # the full chatty sentence matches nothing
        if "tomorrow" in q:
            return {**real(retr, q, *a, **k), "status": "not_covered", "closest": [], "metadata": {"reason": "x"}}
        return real(retr, q, *a, **k)
    monkeypatch.setattr(study, "study", fussy)
    at = _ask(_deadlock(), "so for me tomorrow example so imp topics are banker algorithm lets learn them")
    msg = _chat_json(env)["messages"][1]
    assert msg["kind"] == "answer" and msg["sources"]                     # found via "banker algorithm"
    assert "isn't covered" not in _texts(at)


def test_the_lectures_topic_list_is_the_last_resort(env, monkeypatch):
    _no_path(monkeypatch)
    real = study.study
    used = {}

    def only_by_topic(retr, q, *a, **k):                  # search never works; only the topic list can
        if k.get("anchor_at"):
            used["anchor"] = k["anchor_at"]
            return real(retr, q, *a, **k)
        return {**real(retr, q, *a, **k), "status": "not_covered", "closest": [], "metadata": {"reason": "x"}}
    monkeypatch.setattr(study, "study", only_by_topic)
    _ask(_deadlock(), "tomorrow is my exam, teach me resources please")
    msg = _chat_json(env)["messages"][1]
    assert used["anchor"] == ("synthetic_os_deadlock", 40.0)              # "Resources" topic at 00:40
    assert msg["kind"] == "answer" and msg["sources"][0]["start"] <= 40.0 < msg["sources"][0]["start"] + 120


def test_play_request_shows_slide_and_video_in_the_chat(env, tmp_path):
    import cv2
    import numpy as np
    vid = "synthetic_os_deadlock"
    slides = env / "data" / vid / "slides"
    slides.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        cv2.imwrite(str(slides / f"slide_{i:03d}.jpg"), np.full((90, 160, 3), 200, np.uint8))
    lectures = env / "lectures"
    lectures.mkdir(exist_ok=True)
    w = cv2.VideoWriter(str(lectures / f"{vid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 90))
    for _ in range(10):
        w.write(np.zeros((90, 160, 3), np.uint8))
    w.release()
    at = _ask(_deadlock(), "What is a deadlock?")
    at = _ask(at, "give timestamps video to play")
    assert _chat_json(env)["messages"][3]["kind"] == "play"
    assert any(s.key and s.key.startswith("moment_") for s in at.selectbox)   # pick a moment
    assert at.get("video"), "the video plays inside the chat"
    assert at.get("image"), "the slide for that moment is shown"


def test_for_playing_video_only_give_slide(env):
    at = _ask(_deadlock(), "What is a deadlock?")
    at = _ask(at, "for playing video in this chat only give slide")
    assert _chat_json(env)["messages"][3]["kind"] == "play"
    assert "isn't covered" not in _texts(at) and "couldn't find" not in _texts(at)


# ---------------------------------------------------------------- a reviewer's session

REVIEWER_SESSION = [
    ("hello", "small_talk"), ("How does LEAP-RAG work?", "about"),
    ("How is this different from normal RAG?", "about"),
    ("what does this lecture cover", "overview"), ("give timestamps of every topic", "overview"),
    ("what is a deadlock", "answer"), ("explain it in simple words", "answer"),
    ("give an example", "answer"), ("what should I learn before this", "answer"),
    ("what comes after deadlock in the lecture", "answer"), ("what is circular wait", "answer"),
    ("explain the four conditions of deadlock", "answer"), ("what is the bankers algorithm?", "answer"),
    ("compare deadlock and starvation", "answer"), ("well make it simplified", "answer"),
    ("in points please", "answer"), ("explain in hindi", "answer"), ("what does he say at 02:50", "answer"),
    ("play it", "play"), ("show me the slide", "play"), ("summarize in detail", "summary"),
    ("summary in 3 points", "summary"), ("give me 5 interview questions from this video", "summary"),
    ("quiz me on this", "summary"), ("what should I focus on", None), ("is this good for beginners", None),
    ("wat is mutual exclusion", "answer"), ("explain hold and wait plz", "answer"),
    ("So for my exam tomorrow, what is a safe state?", "answer"),
    ("what is polymorphism in java", None), ("who is the prime minister of india", None),
    ("thanks", "small_talk"), ("ok", "small_talk"), ("what is in this video", "overview"),
    ("list of contents..", "overview"), ("summarize whole thing", "summary"),
    ("what does the lecturer say about kubernetes in this video", None),
    ("at what time does he explain the bankers algorithm", "answer"),
    ("why is it important", "answer"), ("can you explain more", "answer"),
    ("what is resource", "answer"), ("define deadlock", "answer"), ("deadlock?", "answer"),
    ("DEADLOCK", "answer"), ("  ", None), ("explain like I'm 5: deadlock", "answer"),
    ("what is your architecture", "about"), ("bye", "small_talk")]


def test_reviewer_session_every_question_gets_a_sensible_reply(env):
    at = _deadlock()
    for q, want in REVIEWER_SESSION:
        before = len(_chat_json(env)["messages"]) if list((env / "history").glob("*.json")) else 0
        at.chat_input[0].set_value(q).run()
        assert not at.exception, (q, at.exception)
        if not q.strip():
            continue                                        # an empty message is simply ignored
        msgs = _chat_json(env)["messages"]
        assert len(msgs) == before + 2, f"no reply to {q!r}"
        reply = msgs[-1]
        assert reply["role"] == "assistant" and reply["content"].strip(), f"empty reply to {q!r}"
        assert "Traceback" not in reply["content"]
        if want:
            assert reply.get("kind") == want, f"{q!r} -> {reply.get('kind')} (wanted {want})"
    kinds = {m.get("kind") for m in _chat_json(env)["messages"] if m["role"] == "assistant"}
    assert {"about", "overview", "answer", "summary", "play", "small_talk"} <= kinds
    at_time = next(m for i, m in enumerate(_chat_json(env)["messages"])
                   if m["role"] == "assistant" and _chat_json(env)["messages"][i - 1]["content"] ==
                   "what does he say at 02:50")
    assert at_time["sources"][0]["start"] <= 170 < at_time["sources"][0]["start"] + 120


# ---------------------------------------------------------------- "well make it simplified"

def test_make_it_simplified_re_explains_the_previous_answer(env):
    at = _ask(_deadlock(), "what is a deadlock")
    at = _ask(at, "well make it simplified")
    at = _ask(at, "make it shorter")
    msgs = _chat_json(env)["messages"]
    for reply in (msgs[3], msgs[5]):
        assert reply["kind"] == "answer" and reply["query"] == "what is a deadlock"   # same question, same parts
        assert reply["context_query"] == "what is a deadlock"
    assert "isn't covered" not in msgs[3]["content"] + msgs[5]["content"]
    assert "General answer" not in _texts(at)


def test_restyle_after_a_summary_restyles_the_summary(env):
    at = _ask(_deadlock(), "summarize in detail")
    at = _ask(at, "make it shorter")
    msgs = _chat_json(env)["messages"]
    assert msgs[3]["kind"] == "summary" and msgs[3]["content"].startswith("1. Resources [00:40]")


def test_general_answers_use_what_the_lecture_covers_not_its_file_name(env, monkeypatch):
    _no_path(monkeypatch)
    real = study.study
    monkeypatch.setattr(study, "study", lambda *a, **k: {**real(*a, **k), "status": "not_covered",
                                                          "closest": [], "metadata": {"reason": "x"}})
    _ask(_deadlock(), "How does round robin scheduling pick a quantum?")
    assert "A lecture about deadlocks." in SEEN["general_system"]          # the overview, not just "os_lec01"
    assert "may be just a file name" in SEEN["general_system"]
