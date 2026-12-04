"""The student-facing assistant: overview questions, grounded answers, labelled general answers."""

import json

import pytest

import assistant
import stage3_index as s3

OVERVIEW_Q = ["what contains in this video", "give summary of entire video", "What is in this video?",
              "what does this lecture cover", "what topics are covered", "what is this video about",
              "explain the whole video", "what did the lecturer teach", "what are the key concepts",
              # real student messages, typos included
              "list of contents..", "now provide what content does this video conatin list them and give",
              "topics?", "table of contents", "contnts of the video", "summery of video",
              "what all things are taught in this class", "give me the syllabus of this lecture"]
NORMAL_Q = ["What is a topic in Kafka?", "How do I set JAVA_HOME?", "what is javac", "What is 2NF?",
            "What is the content of a .class file?", "what does javac do", "Explain arrays in this lecture",
            "how is java covered in this lecture", "what does the lecturer say about JAVA_HOME",
            "summary statistics in pandas", "list the steps to compile java"]


@pytest.mark.parametrize("q", OVERVIEW_Q)
def test_detects_whole_video_questions(q):
    assert assistant.is_overview_question(q)


@pytest.mark.parametrize("q", NORMAL_Q)
def test_leaves_concept_questions_alone(q):
    assert not assistant.is_overview_question(q)


def _overview_llm(calls):
    def fn(system, user):
        calls.append(system)
        if "describe what a recorded lecture covers" in system:
            return "Sure! " + json.dumps({"summary": "This lecture covers deadlocks.", "topics": [
                {"title": "Resources", "start": "00:40"},
                {"title": "Deadlock definition", "start": "01:52"},       # snapped to 01:50
                {"title": "Invented topic", "start": "59:00"},            # not in the lecture: dropped
                {"title": "Four conditions", "start": "02:50"}]})
        return "In general, round robin gives each process a fixed time slice."
    return fn


def test_overview_topics_use_real_timestamps_and_are_cached(retr, tmp_path):
    calls = []
    o = assistant.lecture_overview(retr, "synthetic_os_deadlock", llm_fn=_overview_llm(calls), data_dir=tmp_path)
    assert o["summary"] == "This lecture covers deadlocks."
    assert [t["title"] for t in o["topics"]] == ["Resources", "Deadlock definition", "Four conditions"]
    assert [t["start"] for t in o["topics"]] == [40.0, 110.0, 170.0]
    assert o["topics"][0]["video_url"].endswith("t=40s")
    again = assistant.lecture_overview(retr, "synthetic_os_deadlock", llm_fn=_overview_llm(calls), data_dir=tmp_path)
    assert again["topics"] == o["topics"] and len(calls) == 1          # cached, no second LLM call


def test_respond_overview(retr, monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    r = assistant.respond(retr, "what contains in this video", video_ids=["synthetic_os_deadlock"],
                          assistant_llm=_overview_llm([]))
    assert r["kind"] == "overview" and r["overviews"][0]["topics"]


def test_respond_grounded_answer(retr_ce, fake_llm):
    r = assistant.respond(retr_ce, "What is a deadlock?", llm_fn=fake_llm,
                          assistant_llm=lambda s, u: pytest.fail("no general answer needed"))
    assert r["kind"] == "answer" and r["response"]["status"] == "answered"


def test_not_in_lecture_gets_labelled_general_answer(retr_ce, fake_llm):
    r = assistant.respond(retr_ce, "How does round robin scheduling pick a quantum?", llm_fn=fake_llm,
                          assistant_llm=_overview_llm([]))
    assert r["kind"] == "not_in_lecture"
    assert r["response"]["status"] == "insufficient_evidence"          # grounded part still refuses
    assert "round robin" in r["general_answer"]
    assert fake_llm.calls == []                                        # grounded LLM never called


def test_general_answer_can_be_switched_off(retr_ce, fake_llm):
    r = assistant.respond(retr_ce, "How does round robin scheduling pick a quantum?", llm_fn=fake_llm,
                          allow_general=False, assistant_llm=lambda s, u: pytest.fail("must not be called"))
    assert r["kind"] == "not_in_lecture" and "general_answer" not in r


def test_overview_failure_falls_back_to_answering(retr_ce, fake_llm, monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)

    def broken(system, user):
        raise RuntimeError("groq down")
    r = assistant.respond(retr_ce, "what is this video about", llm_fn=fake_llm, assistant_llm=broken,
                          allow_general=False)
    assert r["kind"] in ("answer", "not_in_lecture") and "groq down" in r["overview_error"]


def test_tiny_closing_words_join_the_previous_chunk():
    segs = [{"start": i * 10, "end": i * 10 + 9, "text": "word " * 70} for i in range(4)]
    segs.append({"start": 40, "end": 41, "text": "Thank you."})
    slides = [{"slide_id": i, "t_start": i * 10, "t_end": i * 10 + 10} for i in range(4)] + \
             [{"slide_id": 4, "t_start": 40, "t_end": 42}]
    chunks = s3.chunk_by_slide({"video_id": "v", "url": None, "segments": segs, "slides": slides,
                                "pdf_pages": None}, min_words=60)
    assert all(len(c["text"].split()) > 5 for c in chunks)
    assert chunks[-1]["text"].endswith("Thank you.") and chunks[-1]["end"] == 41


def test_question_about_the_lecture_never_gets_a_general_answer(retr_ce, fake_llm, monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    r = assistant.respond(retr_ce, "what does the lecturer say about kubernetes in this video",
                          llm_fn=fake_llm, assistant_llm=_overview_llm([]))
    assert r["kind"] == "not_in_lecture" and "general_answer" not in r
    assert r["overviews"] and r["overviews"][0]["topics"]               # what the lecture covers instead


SMALL = {"hi": "greeting", "Hi!": "greeting", "hello sir": "greeting", "hii": "greeting",
         "good morning": "greeting", "hey there": "greeting", "thanks": "thanks",
         "thank you so much": "thanks", "bye": "bye", "ok": "ack", "got it": "ack",
         "who are you": "help", "what can you do?": "help"}
REAL = ["hi what is 2nf", "hello, what is a deadlock?", "ok so what is javac", "what is hi in java?",
        "thanks, now explain arrays", "good explanation of deadlock please", "How do I print hi?"]


@pytest.mark.parametrize("q", list(SMALL))
def test_small_talk_detected(q):
    assert assistant.small_talk(q) == SMALL[q]
    assert assistant.small_talk_reply(SMALL[q], "Java basics")


@pytest.mark.parametrize("q", REAL)
def test_real_questions_are_not_small_talk(q):
    assert assistant.small_talk(q) is None
