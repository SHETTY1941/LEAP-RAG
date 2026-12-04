#!/usr/bin/env python3
"""
The student-facing assistant: one entry point for ANY natural-language question.

    respond(retr, "what is in this video?")      -> kind "overview"
    respond(retr, "how do I set JAVA_HOME?")     -> kind "answer"    (LEAP-RAG, grounded)
    respond(retr, "what is polymorphism?")       -> kind "not_in_lecture"
                                                    + a clearly labelled general answer

1. OVERVIEW questions ("what does this video contain", "summarise the lecture",
   "what topics are covered") cannot be answered by retrieving a few segments.
   They get a summary and a list of topics, each with a start time. The model
   may only use start times that exist in the lecture; others are dropped.
   The overview is cached per lecture (data/<id>/overview.json).
2. Everything else goes to the grounded LEAP-RAG pipeline (pipeline.py).
3. If the lecture does not cover the question, the reply says so first and
   then - only if allow_general=True - adds a short answer from the model's
   general knowledge, marked as NOT from the lecture.

The evaluation (stage9_evaluate.py) does not use this module: it measures the
strict pipeline, which must refuse when the lecture does not cover a question.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import config
import llm
import pipeline

OVERVIEW_PATTERNS = re.compile(
    r"\b(summar(y|ise|ize|ies)|overview|outline of|"
    r"(main|key|important|all|which|what) (topics|concepts|contents|parts)|"
    r"(topics|concepts|contents) (covered|discussed|taught|explained|in (this|the))|"
    r"what('s| is| are)? (there )?(in|covered in|taught in|discussed in|there in) (this|the|my) "
    r"(video|lecture|class|session|pdf|document|notes|unit|chapter|file|book)|"
    r"(video|lecture|class|session|pdf|document|notes|unit|chapter|file|book) (is )?(about|contain|contains|cover|covers)|"
    r"(contain|contains|cover|covers|covered|discuss|discusses|teach|teaches|explain|explains) "
    r"(in )?(this|the|whole|entire) (video|lecture|class|session)|"
    r"what (does|do|did) (this|the) (video|lecture|class|session|teacher|lecturer)|"
    r"(whole|entire|full|complete) (video|lecture|class|session))\b", re.I)


SELF_REF = re.compile(r"\b(video|videos|lecture|lectures|class|session|recording|lesson|"
                      r"lecturer|teacher|professor|sir|madam|pdf|pdfs|document|documents|doc|docs|"
                      r"notes|book|textbook|chapter|unit|module|material|handout|ppt|slides|paper)\b",
                      re.I)
# words that mean "what is in it" / "give me all of it"
_OVERVIEW_STRONG = {"contents", "summary", "summarise", "summarize", "summarized", "summarised",
                    "overview", "outline", "syllabus", "agenda", "topics", "highlights", "recap"}
_OVERVIEW_WEAK = {"content", "contain", "contains", "contained", "cover", "covers", "covered",
                  "about", "discussed", "discuss", "discusses", "taught", "teach", "teaches",
                  "explained", "list", "everything", "whole", "entire", "full", "complete", "all",
                  "points", "parts", "sections", "index", "chapters"}
# filler that carries no subject ("now provide what ... does this video ... and give")
_FILLER = {"what", "which", "whats", "is", "are", "was", "were", "does", "do", "did", "the", "this",
           "that", "these", "those", "a", "an", "of", "in", "on", "for", "to", "me", "us", "it", "its",
           "them", "they", "and", "or", "please", "pls", "plz", "now", "can", "could", "would", "you",
           "give", "provide", "show", "tell", "say", "says", "said", "list", "explain", "describe",
           "write", "make", "get", "i", "want", "need", "know", "so", "just", "here", "there", "with",
           "from", "by", "be", "been", "has", "have", "had", "will", "shall", "should", "about", "all",
           "main", "key", "important", "major", "brief", "briefly", "short", "detail", "detailed",
           "details", "of", "my", "your", "today", "today's", "same", "given", "like", "type", "kind"}
# generic nouns that are not a subject ("what all things are taught")
_NOUNS = {"things", "thing", "stuff", "concepts", "concept", "ideas", "idea", "lessons", "lesson",
          "subjects", "areas", "headings", "titles", "matter", "material", "information", "info"}
_KEYWORDS = sorted(_OVERVIEW_STRONG | _OVERVIEW_WEAK)


def _normal_tokens(question):
    """Lower-case words with obvious typos mapped to overview keywords ("conatin" -> "contain")."""
    import difflib
    out = []
    for tok in re.findall(r"[a-z0-9']+", (question or "").lower()):     # keep "2nf", "3nf", "b2b"
        if tok in _KEYWORDS or len(tok) < 6:
            out.append(tok)
            continue
        match = difflib.get_close_matches(tok, _KEYWORDS, n=1, cutoff=0.8)
        # a typo, not a different word: same length +-1 and not just a plural/singular
        if match and abs(len(match[0]) - len(tok)) <= 1 and match[0].rstrip("s") != tok.rstrip("s"):
            out.append(match[0])
        else:
            out.append(tok)
    return out


def refers_to_lecture(question: str) -> bool:
    """Does the question talk about the video/lecture itself ("in this video", "the lecturer")?"""
    return bool(SELF_REF.search(question or ""))


def is_overview_question(question: str) -> bool:
    """
    Questions about the lecture as a whole rather than one concept in it.
    The test: an overview word ("contents", "summary", "topics", "covered in this
    video" ...) and NO subject of its own. "How is java covered in this lecture"
    names java, so it is a concept question; "list of contents.." is not.
    """
    q = re.sub(r"\btable of\b", " ", question or "", flags=re.I)
    toks = _normal_tokens(q)
    words = set(toks)
    subject = [t for t in toks if t not in _FILLER and t not in _KEYWORDS and t not in _NOUNS
               and not SELF_REF.fullmatch(t)]
    if subject:
        return False
    if OVERVIEW_PATTERNS.search(q):
        return True
    if words & _OVERVIEW_STRONG:
        return True                      # "list of contents..", "topics?", "give summary"
    if refers_to_lecture(q) and words & (_OVERVIEW_WEAK | _NOUNS):
        return True                      # "now provide what content does this video conatin"
    return False


# ---------------------------------------------------------------- small talk
#
# "hi" is not a question about the lecture: searching for it finds the lecturer
# printing "hi" in a Java demo. Greetings, thanks and goodbyes get a short reply.

_GREET = {"hi", "hii", "hiii", "hiiii", "hello", "helo", "hellow", "hey", "heyy", "hai", "namaste",
          "namaskar", "hola", "yo", "greetings"}
_GREET_TAIL = {"there", "sir", "madam", "mam", "maam", "bro", "buddy", "all", "everyone", "guys",
               "friend", "team", "again", "morning", "afternoon", "evening", "good", "night", "dear",
               "assistant", "bot", "leap", "rag", "claude", "chatgpt"}
_THANKS = {"thanks", "thank", "thankyou", "thx", "ty", "tq", "tqs", "thanku"}
_THANKS_TAIL = {"you", "so", "much", "a", "lot", "very", "sir", "madam", "bro", "buddy", "again", "for",
                "the", "help", "answer", "it", "that"}
_BYE = {"bye", "goodbye", "byee", "cya", "tata"}
_ACK = {"ok", "okay", "k", "kk", "cool", "nice", "great", "good", "fine", "understood", "hmm", "hmmm",
        "alright", "done", "noted", "super", "awesome", "perfect", "wow"}
_HELP = ("how are you", "who are you", "what can you do", "what are you", "help", "how does this work",
         "how to use", "what is this app", "what is leap rag", "what is leap-rag")


def small_talk(question: str):
    """'greeting' | 'thanks' | 'bye' | 'ack' | 'help' | None for a real question."""
    q = (question or "").strip().lower()
    toks = re.findall(r"[a-z']+", q)
    if not toks:
        return None
    if q.rstrip("?!. ") in _HELP:
        return "help"
    first, rest = toks[0], set(toks[1:])
    if (first in _GREET or (first == "good" and rest & {"morning", "afternoon", "evening"})) \
            and rest <= _GREET_TAIL:
        return "greeting"
    if (first in _THANKS or q.startswith("thank you")) and rest <= _THANKS_TAIL:
        return "thanks"
    if (first in _BYE or q.startswith("see you")) and len(toks) <= 4:
        return "bye"
    if all(t in _ACK or t in {"got", "it", "thanks", "thank", "you"} for t in toks) and len(toks) <= 3:
        return "ack"
    return None


def small_talk_reply(kind, title):
    about = f"**{title}**" if title else "your lectures"
    return {
        "greeting": (f"Hi! 👋 I'm your study assistant for {about}. Ask me anything about it - for "
                     f"example *\"What does this lecture cover?\"*, *\"summarize it\"*, or any concept "
                     f"from it. For a concept I explain it simply, tell you what to learn first, and "
                     f"show where the lecturer explains it."),
        "thanks": f"You're welcome! Ask me anything else about {about}.",
        "bye": "Good luck with your studies! This chat is saved - open it any time from **Your chats**.",
        "ack": f"Great. What would you like to learn next from {about}?",
        "help": (f"I answer questions about {about} using what the lecturer actually said, and every "
                 f"answer links to the exact moment in the lecture. Try *\"What does this lecture "
                 f"cover?\"*, *\"summarize in detail\"*, or ask about any concept: you get a simple "
                 f"explanation, what to learn first, and the lecturer's own words."),
    }[kind]


OVERVIEW_SYSTEM = ("You describe what a recorded lecture covers, for a student deciding what "
                   "to study. Use only the transcript you are given and reply with JSON only.")
OVERVIEW_PROMPT = """Below is a lecture transcript as numbered parts, each with its start time.

{outline}

Reply with ONLY a JSON object:
{{
  "summary": "3-4 sentences on what this lecture covers, for a student",
  "topics": [{{"title": "short topic name (2-6 words)", "start": "MM:SS - must be one of the start times above"}}]
}}
List the 5 to 10 main topics in lecture order."""

GENERAL_SYSTEM = ("You are a helpful tutor. The student's lecture does not cover their question. "
                  "Give a short, correct answer from general knowledge in 3 to 6 sentences. "
                  "Do not claim the lecture says anything.")


def _json(raw):
    s = (raw or "").strip().strip("`")
    if s.startswith("json"):
        s = s[4:]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise


def _to_seconds(t):
    parts = [int(p) for p in re.findall(r"\d+", str(t))]
    if not parts:
        return None
    secs = 0
    for p in parts[-3:]:
        secs = secs * 60 + p
    return secs


def lecture_overview(retr, video_id, backend=None, model=None, llm_fn=None,
                     refresh=False, data_dir=None):
    """{"video_id", "summary", "topics": [{title, start, time_label, video_url}]} - cached."""
    data_dir = Path(data_dir or config.DATA_DIR)
    cache = data_dir / video_id / "overview.json"
    chunks = sorted((c for c in retr.chunks if c["video_id"] == video_id), key=lambda c: c["start"])
    if not chunks:
        raise ValueError(f"no chunks for lecture '{video_id}'")
    stamp = f"{len(chunks)}:{chunks[-1]['end']}"
    if cache.exists() and not refresh:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("_stamp") == stamp:
            return cached

    outline = "\n".join(f"[{i}] {llm.fmt(c['start'])} {' '.join(c['text'].split()[:60])}"
                        for i, c in enumerate(chunks, 1))
    prompt = OVERVIEW_PROMPT.format(outline=outline[:14000])
    raw = (llm_fn(OVERVIEW_SYSTEM, prompt) if llm_fn else
           llm.complete(OVERVIEW_SYSTEM, prompt, backend=backend or config.LLM_BACKEND,
                        model=model, max_tokens=1200))
    data = _json(raw)

    starts = [c["start"] for c in chunks]
    topics = []
    for t in data.get("topics", []):
        sec = _to_seconds(t.get("start"))
        title = str(t.get("title", "")).strip()
        if sec is None or not title:
            continue
        # snap to a real segment start; reject times the lecture does not have
        nearest = min(range(len(starts)), key=lambda i: abs(starts[i] - sec))
        if abs(starts[nearest] - sec) > 15:
            continue
        c = chunks[nearest]
        topics.append({"title": title[:80], "start": c["start"],
                       "time_label": pipeline.point_label(video_id, c["start"], data_dir),
                       "video_url": pipeline.timestamp_url(c.get("url"), c["start"])})
    topics.sort(key=lambda t: t["start"])
    out = {"video_id": video_id, "summary": str(data.get("summary", "")).strip(),
           "topics": topics, "_stamp": stamp,
           "length": pipeline.length_label(video_id, chunks[-1]["end"], data_dir)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def general_answer(question, backend=None, model=None, llm_fn=None, language="English"):
    user = question if language == "English" else f"{question}\n\n(Answer in {language}.)"
    return (llm_fn(GENERAL_SYSTEM, user) if llm_fn else
            llm.complete(GENERAL_SYSTEM, user, backend=backend or config.LLM_BACKEND,
                         model=model, max_tokens=700)).strip()


def respond(retr, question, video_ids=None, allow_general=True, method="leap",
            backend=None, model=None, language="English", assistant_llm=None, **kwargs):
    """
    Answer any question. Returns {"kind": overview | answer | not_in_lecture | error, ...}.
    For kind "answer"/"not_in_lecture" the grounded pipeline response is in "response".
    assistant_llm(system, user) -> str replaces the LLM for overview/general calls
    (tests); pipeline options such as llm_fn pass through **kwargs.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question is empty")

    if is_overview_question(question):
        vids = list(video_ids or retr.video_ids)
        try:
            overviews = [lecture_overview(retr, v, backend, model, assistant_llm) for v in vids]
            return {"kind": "overview", "question": question, "overviews": overviews}
        except Exception as e:
            # fall through to normal answering rather than failing the student
            overview_error = f"{type(e).__name__}: {str(e)[:200]}"
    else:
        overview_error = None

    resp = pipeline.answer_question(retr, question, method=method, video_ids=video_ids,
                                    backend=backend, model=model, language=language, **kwargs)
    out = {"kind": "answer", "question": question, "response": resp}
    if overview_error:
        out["overview_error"] = overview_error
    if resp["status"] == "insufficient_evidence":
        out["kind"] = "not_in_lecture"
        if refers_to_lecture(question):
            # general knowledge cannot answer a question about THIS lecture:
            # offer what the lecture covers instead
            try:
                vids = list(video_ids or retr.video_ids)
                out["overviews"] = [lecture_overview(retr, v, backend, model, assistant_llm) for v in vids]
            except Exception as e:
                out["overview_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            return out
        if allow_general:
            try:
                out["general_answer"] = general_answer(question, backend, model, assistant_llm, language)
            except Exception as e:
                out["general_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    elif resp["status"] == "error":
        out["kind"] = "error"
    return out
