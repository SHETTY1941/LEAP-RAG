"""Tutor logic: what kind of message it is, follow-ups, coverage, context for general answers."""

import pytest

import tutor

INTENTS = [("hi", None, "small_talk"), ("ok", None, "small_talk"),
           ("what topics it conatins", None, "contents"), ("summaraize", "contents", "summary"),
           ("summarize in detail", "summary", "summary"), ("summary in 5 points", None, "summary"),
           ("give time stamps of those every topic", "summary", "timestamps"),
           ("timestamps please", "contents", "timestamps"),
           ("what is acid properties", "timestamps", "concept"),
           ("to learn this what topic should we laern firest", "concept", "concept"),
           ("what are the timestamps of indexing", None, "concept"),
           ("when does he explain normalization", None, "concept"),
           ("explain normalization with an example", None, "concept"),
           ("well make it simplified", "answer", "restyle"), ("make it shorter", "answer", "restyle"),
           ("explain in hindi", "answer", "restyle"), ("in points please", "answer", "restyle"),
           ("what is a table in dbms", "answer", "concept"),
           ("explain normalization in hindi", "answer", "concept"),
           ("summarize in detail", "answer", "summary"), ("summarize it", "answer", "restyle")]


@pytest.mark.parametrize("q,prev,want", INTENTS)
def test_intent(q, prev, want):
    assert tutor.intent(q, prev, has_previous=prev is not None) == want


@pytest.mark.parametrize("q,prev,merged", [
    ("to learn this what topic should we laern firest", "what is acid properties", True),
    ("give an example", "explain normalization", True),
    ("explain it more simply", "what is 2NF", True),
    ("what is acid properties", "give time stamps of those every topic", False),
    ("what is sharding", "explain normalization", False)])
def test_follow_ups_only_without_their_own_subject(q, prev, merged):
    query, used = tutor.search_query(q, prev)
    assert used is merged and (query.startswith(prev) if merged else query == q)


def test_summary_style():
    assert tutor.summary_style("summarize in detail") == "detailed"
    assert tutor.summary_style("give full notes") == "detailed"
    assert tutor.summary_style("summary in 5 points") == "custom"


def test_coverage_line_is_removed_and_read():
    assert tutor.split_coverage("Text [1].\nCOVERAGE: partial") == ("Text [1].", "partial")
    assert tutor.split_coverage("Text.\n COVERAGE: full.") == ("Text.", "full")
    assert tutor.split_coverage("No tag here.") == ("No tag here.", "full")


def test_general_answers_know_the_lectures_subject():
    s = tutor.general_system("DBMS interview questions", "databases, transactions")
    assert "DBMS interview questions" in s and "databases, transactions" in s
    assert "never say you lack access" in s
    assert "lecture titled" not in tutor.general_system()


def test_concept_prompt_numbers_match_the_sources():
    r = {"passage": {"time_label": "01:50 - 03:49", "text": "A deadlock is..."},
         "learn_first": [{"title": "Resources", "time_label": "00:40 - 01:49", "text": "A resource is..."}],
         "comes_next": [{"title": "Banker", "time_label": "05:30 - 06:39", "text": "The banker..."}]}
    p = tutor.concept_prompt("What is a deadlock?", r)
    assert "[1] THE LECTURER'S EXPLANATION (01:50 - 03:49)" in p
    assert "[2] LEARN FIRST - Resources" in p and "[3] COMES NEXT - Banker" in p


def test_topics_markdown():
    md = tutor.topics_markdown({"topics": [
        {"title": "Resources", "time_label": "00:40", "video_url": "https://www.youtube.com/watch?v=A&t=40s"},
        {"title": "Deadlock", "time_label": "01:50", "video_url": None}]})
    assert md == ("1. **[00:40](https://www.youtube.com/watch?v=A&t=40s)** - Resources\n"
                  "2. **01:50** - Deadlock")


REVIEWER = [("How does LEAP-RAG work?", "about"), ("what is this project", "about"),
            ("How is this different from normal RAG?", "about"), ("explain your architecture", "about"),
            ("what does he say at 11:10", "at_time"), ("explain what is taught at 1:02:30", "at_time"),
            ("give me 5 interview questions from this video", "summary"), ("quiz me on this", "summary"),
            ("what should I focus on", "summary"), ("is this good for beginners", "summary"),
            ("what is a b tree", "concept"), ("compare primary key and foreign key", "concept"),
            ("at what time does he talk about sharding", "concept")]


@pytest.mark.parametrize("q,want", REVIEWER)
def test_reviewer_questions(q, want):
    assert tutor.intent(q) == want


def test_time_in():
    assert tutor.time_in("what does he say at 11:10") == 670
    assert tutor.time_in("at 1:02:30 please") == 3750
    assert tutor.time_in("what is 2NF") is None


def test_titles_line_is_removed_and_read():
    text, titles = tutor.split_titles("Explanation [1].\nTITLES: [1] What SQL is; [2] DBMS vs database")
    assert text == "Explanation [1]." and titles == {1: "What SQL is", 2: "DBMS vs database"}
    assert tutor.split_titles("No titles.") == ("No titles.", {})


@pytest.mark.parametrize("q", ["i have doubt in 2nf explain", "does my video wont caontain 2nf"])
def test_2nf_questions_search_for_2nf(q):
    assert tutor.intent(q, "answer", has_previous=True) == "concept" and tutor.focus_query(q) == "2nf"


def test_markdown_wrapped_control_lines_and_odd_citations_from_a_real_answer():
    raw = ("IPR protects creators 【1】 and works abroad [2].\n\n** [1] Objectives;\n"
           "**TITLES:** [1] Objectives of IPR; [2] Paris Convention; [3] Indian IPR history\n\n**COVERAGE: full**")
    body, cov = tutor.split_coverage(raw)
    body, titles = tutor.split_titles(body)
    assert cov == "full" and "COVERAGE" not in body and "TITLES" not in body and "【" not in body
    assert titles == {1: "Objectives of IPR", 2: "Paris Convention", 3: "Indian IPR history"}
    assert "[1]" in body


@pytest.mark.parametrize("q,prev,want", [
    ("what is there in this pdf", None, "contents"), ("what does this unit contain", None, "contents"),
    ("give gist", "contents", "summary"), ("give titles and sub titles", "summary", "summary"),
    ("make a mind map of this document", None, "summary"), ("what is ipr", "summary", "concept"),
    ("what is the structure of a patent application", None, "concept")])
def test_document_questions(q, prev, want):
    assert tutor.intent(q, prev, has_previous=prev is not None) == want


def test_summaries_keep_pages_as_pages():
    assert "never turn pages into times" in tutor.SUMMARY_SYSTEM


def test_step_labels_skip_the_figures_marker():
    e = {"text": "(Figures, formulas and tables on this page:) **OBJECTIVE OF INTELLECTUAL PROPERTY RIGHTS** "
                 "The following are the objectives", "reasons": []}
    assert tutor.step_label(e).startswith("OBJECTIVE OF INTELLECTUAL PROPERTY")
