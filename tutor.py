#!/usr/bin/env python3
"""
The chat's tutor logic, independent of the interface (chat_app.py draws it).

What kind of message is this?
    small_talk   "hi", "thanks", "ok"                      -> short reply
    timestamps   "give timestamps of those topics"         -> topics with times
    summary      "summarize", "summarize in detail",       -> a summary IN THE ASKED STYLE,
                 "notes", "summary in 5 points"               built from section notes
    contents     "what topics does it contain"             -> overview + topic list
    concept      anything else                             -> the LEAP-RAG answer:

The LEAP-RAG answer for a concept (the architecture's evidence path, for a student):
    1. a SIMPLE explanation written from the lecture's own content, cited [n]
    2. learn first   - earlier parts the explanation builds on, with timestamps
    3. what the lecturer says - the full passage, with its time range
    4. comes next    - later parts that build on it
    5. if the lecture only MENTIONS the topic: a short general-knowledge
       explanation, clearly marked, in the lecture's subject (ACID in a databases
       lecture = database transactions, not chemistry)
    If the lecture does not cover it at all: said plainly, then a general answer
    in the lecture's subject.

Follow-ups ("give an example", "what should I learn first for this") borrow the
previous question only when they name no subject of their own - "what is ACID
properties" is a new question, not a follow-up.
"""

from __future__ import annotations

import re
from pathlib import Path

import assistant
import config

# ---------------------------------------------------------------- intents

_TIMES = re.compile(r"\b(time\s*-?\s*stamps?|timings?|time\s*codes?|at what (time|minute)|which minute|"
                    r"minutes?|times)\b", re.I)
_SUMMARY = {"summary", "summarise", "summarize", "summarised", "summarized", "summery", "summaraize",
            "summarise", "recap", "notes", "note", "gist", "brief", "explanation"}
_SUMMARY_PHRASE = re.compile(r"\b(summar\w*|summer\w*|recap|notes?|gist|in short|tl;?dr|"
                             r"explain (the )?(whole|entire|full|complete) (video|lecture|class|session))\b", re.I)
# words that make a request a follow-up rather than a new subject
_FOLLOW = {"learn", "first", "before", "prerequisite", "prerequisites", "need", "needed", "should",
           "topic", "topics", "more", "example", "examples", "explain", "elaborate", "detail", "details",
           "simple", "simpler", "simply", "easy", "easier", "again", "why", "how", "means", "meaning",
           "mean", "next", "after", "then", "continue", "further", "deeper", "clearly", "understand",
           "related", "part", "use", "used", "uses", "important", "difference", "advantages",
           "disadvantages", "real", "life", "short", "long", "points", "point", "step", "steps",
           "also", "too", "same", "other", "another", "one", "ones", "those", "these", "each", "every"}
_STYLE_DETAIL = re.compile(r"\b(detail\w*|in depth|full|complete|long|elaborate\w*|notes|everything|"
                           r"section by section|thorough\w*)\b", re.I)


_TIME_WORDS = {"time", "times", "stamp", "stamps", "timestamp", "timestamps", "timing", "timings",
               "minute", "minutes", "second", "seconds", "when", "where", "start", "starts", "begin",
               "begins", "point"}
# chat words around a question: "so for me tomorrow imp topics are indexes lets learn them"
_CHATTY = {"tomorrow", "today", "tonight", "yesterday", "exam", "exams", "test", "tests", "imp", "impt",
           "important", "lets", "let", "start", "teach", "study", "studying", "prepare", "preparing",
           "preparation", "revise", "revision", "ok", "okay", "so", "now", "want", "wanna", "gonna",
           "going", "plz", "pls", "please", "must", "can", "could", "would", "will", "shall", "quick",
           "quickly", "fast", "easy", "simple", "help", "understand", "know", "get", "got", "sure",
           "actually", "really", "basically", "tell", "show", "give", "need", "needed", "like", "want",
           # judging the lecture rather than naming a topic: "what should I focus on", "is it good for beginners"
           "focus", "good", "bad", "best", "worst", "useful", "worth", "hard", "hardest", "difficult",
           "tough", "level", "beginner", "beginners", "advanced", "most", "least", "overall", "whole",
           "watch", "skip", "time", "enough", "covered", "missing", "remember", "revise",
           # doubts and negations: "i have doubt in 2nf", "does my video wont contain 2nf"
           "doubt", "doubts", "confused", "confusing", "confusion", "clarify", "clear", "query",
           "queries", "wont", "won't", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't", "not",
           "no", "yes", "does", "did", "will", "there", "anything", "something"}
# media words: "give timestamps video to play", "show the slide"
_MEDIA = {"play", "playing", "played", "watch", "watching", "video", "videos", "clip", "slide", "slides",
          "screen", "chat", "here", "inside", "open", "only", "frame", "picture", "image"}
_PLAY = re.compile(r"\b(play\w*|watch\w*|clip|slides?)\b", re.I)
_PRONOUNS = {"we", "i", "you", "us", "he", "she", "they", "them", "it", "this", "that", "these",
             "those", "his", "her", "its", "our", "their"}


def _fix_typo(tok, vocab):
    """Map a misspelt follow-up word to the real one ("laern" -> "learn", "firest" -> "first")."""
    import difflib
    if tok in vocab or len(tok) < 4:
        return tok
    m = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.75)
    if m and abs(len(m[0]) - len(tok)) <= 1 and m[0].rstrip("s") != tok.rstrip("s"):
        return m[0]
    return tok


def subject_words(question):
    """Words that name a subject (not question words, filler, follow-up or time words)."""
    vocab = sorted(_FOLLOW | _TIME_WORDS | _CHATTY | _MEDIA)
    toks = [_fix_typo(t, vocab) for t in assistant._normal_tokens(question)]
    return [t for t in toks if t not in assistant._FILLER and t not in assistant._KEYWORDS
            and t not in assistant._NOUNS and t not in _FOLLOW and t not in _SUMMARY
            and t not in _TIME_WORDS and t not in _PRONOUNS and t not in _CHATTY and t not in _MEDIA
            and not assistant.SELF_REF.fullmatch(t) and len(t) > 1 and not t.isdigit()]


_ABOUT = re.compile(r"\b(leap[\s-]?rag|evidence[\s-]?path|(this|your) (app|system|tool|project|model|"
                    r"chat ?bot|bot|assistant|architecture|pipeline)|how (do|does) (you|this|it) work|"
                    r"what are you|who (made|built) (you|this)|how (are|were) (you|these|the) answers?|"
                    r"different from (normal|plain|standard|regular|other) (rag|chatbots?|chatgpt)|"
                    r"why (should|would) (i|we|anyone) use (this|you))\b", re.I)
_AT_TIME = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")
_QUIZ = re.compile(r"\b(quiz|mcqs?|practice questions?|interview questions?|exam questions?|"
                   r"important questions?|questions? (from|on|about) (this|the|it)|test me|ask me)\b", re.I)

ABOUT = """**LEAP-RAG** - *Lecture Evidence-Aware Path Retrieval* - answers questions about recorded lectures using only what the lecturer said, and shows where it was said.

For every question it:

1. **Finds candidate parts of the lecture** - meaning-based search (FAISS embeddings) and keyword search (BM25), merged with Reciprocal Rank Fusion and re-ranked by a cross-encoder.
2. **Builds an evidence path** - not just the top matches, but the part where the concept is explained, the **earlier parts it depends on** (found from where its terms are first introduced or defined), in the **order they were taught**, without repeated parts.
3. **Writes a simple explanation from that path only**, citing each part [1], [2] with its timestamp and slide.

That is why each answer shows **🧱 Learn this first**, **📖 Where the lecturer explains it** and **➡️ Comes next**, with ▶ links and **▶ Watch here** for the slide and video. Normal RAG would return the top few matching chunks in any order; LEAP-RAG returns a learning path.

Try a concept from the lecture, *"what does this lecture cover?"*, or *"summarize it in 5 points"*."""


# "make it simplified", "shorter", "in points", "explain in Hindi", "again": change HOW the
# previous answer is explained - never a new search
_STYLE_WORDS = {"simplified", "simplify", "simplifies", "simpler", "simplest", "simple", "simply", "easier",
                "easy", "short", "shorter", "shorten", "brief", "briefly", "concise", "points", "point",
                "bullets", "bullet", "elaborate", "elaborated", "detail", "detailed", "details", "longer",
                "deeper", "rephrase", "rephrased", "rewrite", "reword", "again", "differently", "better",
                "clearer", "clearly", "step", "steps", "eli5", "analogy", "example", "examples", "words",
                "way", "well", "make", "translate", "language", "hindi", "telugu", "tamil", "kannada",
                "malayalam", "marathi", "bengali", "gujarati", "punjabi", "urdu", "odia", "english",
                "child", "kid", "beginner", "layman", "laymans", "story", "summarise", "summarize", "more",
                "less", "version", "form", "format", "style", "understandable", "plain", "basic", "basics"}
_RESTYLE = re.compile(r"\b(simplif\w*|simpl(er|est|y|e)|easier|easy|short\w*|brief\w*|concise|points?|"
                      r"bullets?|elaborat\w*|detail\w*|longer|deeper|rephras\w*|rewrit\w*|reword\w*|again|"
                      r"differently|clearer|step by step|eli5|like i'?m|analogy|examples?|translat\w*|"
                      r"in (hindi|telugu|tamil|kannada|malayalam|marathi|bengali|gujarati|punjabi|urdu|odia|"
                      r"english)|layman|understandable|plain words|in short|"
                      r"(summari[sz]e|recap|shorten) (it|this|that))\b", re.I)


def is_restyle(question):
    """Asks to change how the previous answer is explained, without naming a new subject."""
    q = question or ""
    if not _RESTYLE.search(q):
        return False
    return not [w for w in subject_words(q) if w not in _STYLE_WORDS]


_STRUCTURE = re.compile(r"\b(titles?|sub\s*-?\s*titles?|headings?|sub\s*-?\s*headings?|outline|structure|"
                        r"table of contents|toc|index|chapters|sections|units|syllabus|mind ?map|flow ?chart)\b",
                        re.I)
_STRUCTURE_WORDS = {"title", "titles", "sub", "subtitle", "subtitles", "heading", "headings", "subheading",
                    "subheadings", "outline", "structure", "toc", "index", "chapters", "sections", "units",
                    "syllabus", "mind", "map", "mindmap", "flow", "chart", "flowchart", "table", "contents"}


def time_in(question):
    """Seconds for a time like 11:10 or 1:02:30 in the question, or None."""
    m = _AT_TIME.search(question or "")
    if not m:
        return None
    h, mnt, sec = int(m.group(1) or 0), int(m.group(2)), int(m.group(3))
    return h * 3600 + mnt * 60 + sec if sec < 60 else None


def intent(question, previous_kind=None, has_previous=False):
    q = question or ""
    if assistant.small_talk(q):
        return "small_talk"
    if _ABOUT.search(q):
        return "about"                   # "how does LEAP-RAG work", "how is this different from RAG"
    about_previous = re.search(r"\b(summari[sz]e|recap|shorten)\s+(it|this|that)\b", q, re.I)
    if has_previous and is_restyle(q) and (about_previous or not _SUMMARY_PHRASE.search(q)):
        return "restyle"                 # "well make it simplified" - re-explain the previous answer
    if time_in(q) is not None:
        return "at_time"                 # "what does he say at 11:10"
    if _QUIZ.search(q):
        return "summary"                 # questions to practise, written from the whole lecture
    if _STRUCTURE.search(q) and not [w for w in subject_words(q) if w not in _STRUCTURE_WORDS]:
        return "summary"                 # "give titles and sub titles", "headings", "outline" of it
    subject = subject_words(q)
    if _PLAY.search(q):
        return "play"                    # "play it", "show the slide", "play the indexes part"
    if _TIMES.search(q) and not subject:
        return "timestamps"
    if _SUMMARY_PHRASE.search(q) and not subject:
        return "summary"
    if assistant.is_overview_question(q):
        return "contents"
    if previous_kind == "contents" and _TIMES.search(q):
        return "timestamps"
    if not subject and not has_previous:
        return "summary"                 # an open question about the whole lecture ("what should I focus on")
    return "concept"


def search_query(question, previous_question):
    """The question to search with: follow-ups without a subject borrow the previous one."""
    if previous_question and not subject_words(question):
        return f"{previous_question} {question}", True
    return question, False


def focus_query(question):
    """Just the subject words ("so for me tomorrow imp topics are indexes lets learn them" -> "indexes")."""
    words = list(dict.fromkeys(subject_words(question)))
    return " ".join(words) or None


def _stem(w):
    w = w.lower()
    for suf in ("ization", "isation", "ing", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def match_topic(question, overview):
    """The lecture topic (from its topic list) that the question is about, or None."""
    want = {_stem(w) for w in subject_words(question)}
    if not want:
        return None
    best, best_score = None, 0
    for t in overview.get("topics", []):
        have = {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z0-9+#-]*", t["title"])}
        score = len(want & have)
        if score > best_score:
            best, best_score = t, score
    return best


def summary_style(question):
    return "detailed" if _STYLE_DETAIL.search(question or "") else "custom"


# ---------------------------------------------------------------- concept answers

CONCEPT_SYSTEM = """You are a friendly tutor helping a student understand a recorded lecture.

You get numbered excerpts from the lecture: [1] is the part where the lecturer explains
the topic; others are parts the student should learn first, or that come next.

Rules:
- Explain the answer in simple, clear words, as a good teacher would to a student
  revising for an exam. Do not copy the transcript; rewrite it so it is easy to follow.
- Use ONLY the excerpts for what the lecture says. Cite excerpts like [1] or [2].
- Follow the student's request for style or length (short, detailed, points, example...).
- Write every formula in LaTeX: $...$ inline, $$...$$ on its own line.
- If the excerpts only mention the topic without explaining it, say what the lecture
  does say, honestly and briefly.
- End with one final line, exactly one of:
  COVERAGE: full      (the excerpts explain the topic)
  COVERAGE: partial   (the excerpts only mention or briefly touch it)"""

PATH_SYSTEM = """You are a friendly tutor helping a student understand a recorded lecture.

You get the LEAP-RAG evidence path for the question: numbered excerpts from the lecture, in
the order the lecture teaches them. Each has a role: "prerequisite" (what to understand first),
"core" (where the topic is explained), "example", or "supporting".

Rules:
- Explain the answer in simple, clear words, as a good teacher would to a student revising
  for an exam. Build it up in the path's order: first what the student needs to know, then
  the main idea, then examples. Do not copy the transcript; rewrite it so it is easy to follow.
- Use ONLY the excerpts for what the lecture says. Cite excerpts like [1] or [2].
- Follow the student's request for style or length (short, detailed, points, a language...).
- Write every formula in LaTeX: $...$ inline, $$...$$ on its own line.
- Excerpts may come from a PDF (cited by page) - treat them the same way.
- If the excerpts only mention the topic without explaining it, say what the lecture does
  say, honestly and briefly.
- After the answer, add one line naming what each excerpt is about, 2-5 words each:
  TITLES: [1] title; [2] title; ...
- End with one final line, exactly one of:
  COVERAGE: full      (the excerpts explain the topic)
  COVERAGE: partial   (the excerpts only mention or briefly touch it)"""

_TITLES = re.compile(r"^[\s*_>#-]*TITLES[\s*_]*:[\s*_]*(.+?)\s*$\n?", re.I | re.M)


def split_titles(text):
    """(text without the TITLES line, {n: title})."""
    titles = {}
    m = _TITLES.search(text or "")
    if not m:
        return text, titles
    for n, title in re.findall(r"[\[【](\d+)[\]】]\s*([^;\[\]【】]+)", tidy_citations(m.group(1))):
        title = title.strip(" .;,-")
        if title:
            titles[int(n)] = title[:60]
    return (text[:m.start()] + text[m.end():]).rstrip(), titles


ROLE_LABEL = {"prerequisite": "learn first", "core": "main explanation", "example": "example",
              "supporting": "background", "continuation": "continues"}


def path_prompt(question, evidence):
    """The evidence path as numbered excerpts in teaching order, each with its role and time."""
    parts = [f"[{n}] {e.get('role') or 'supporting'} ({e['time_label']}):\n{e['text'][:2500]}"
             for n, e in enumerate(evidence, 1)]
    return ("LEAP-RAG evidence path (in teaching order):\n\n" + "\n\n".join(parts)
            + f"\n\n---\n\nStudent's question: {question}")


def step_label(e):
    """A short topic label for a path step: the terms its reason names, else its first words."""
    for r in e.get("reasons") or []:
        terms = re.findall(r"'([^']{2,40})'", r)
        if terms and ("introduces" in r or "linked" in r or "builds on" in r or "shares" in r):
            return ", ".join(dict.fromkeys(terms[:2]))
    words = re.sub(r"\(Figures, formulas and tables on this page:\)|\[On this page[^\]]*\]|[*#`]", " ",
                   e.get("text") or "").split()
    return " ".join(words[:7]) + ("..." if len(words) > 7 else "")


_COVERAGE = re.compile(r"^[\s*_>#-]*COVERAGE[\s*_]*:[\s*_]*(full|partial|none)\b[^\n]*$\n?", re.I | re.M)


def concept_prompt(question, study_result):
    p = study_result["passage"]
    parts = [f"[1] THE LECTURER'S EXPLANATION ({p['time_label']}):\n{p['text'][:5000]}"]
    n = 1
    for label, key in (("LEARN FIRST", "learn_first"), ("COMES NEXT", "comes_next")):
        for x in study_result.get(key, []):
            n += 1
            parts.append(f"[{n}] {label} - {x.get('title') or ''} ({x['time_label']}):\n{x['text'][:1200]}")
    return "Lecture excerpts:\n\n" + "\n\n".join(parts) + f"\n\n---\n\nStudent's question: {question}"


def tidy_citations(text):
    """Models sometimes cite as 【1】 or [^1]; show them all as [1]."""
    return re.sub(r"[【\[]\^?(\d{1,2})[】\]]", r"[\1]", text or "")


def split_coverage(raw):
    """(text without the COVERAGE line, 'full' | 'partial')."""
    raw = tidy_citations(raw)
    found = _COVERAGE.findall(raw)
    coverage = found[-1].lower() if found else "full"
    text = _COVERAGE.sub("", raw).rstrip()
    return text, ("partial" if coverage == "none" else coverage)


def general_system(title=None, summary=None):
    """General-knowledge answers interpreted in the lecture's subject."""
    ctx = ""
    if title or summary:
        ctx = ("\nThe student is studying a lecture" + (f" saved as \"{title}\"" if title else "")
               + (f". What the lecture actually covers: {summary}" if summary else "") +
               ". Interpret the question in that subject (for example, in a databases lecture "
               "'ACID' means database transaction properties, not chemistry). The lecture's title may "
               "be just a file name (\"os_lec01\" is not necessarily about operating systems) - trust "
               "what it covers, and never describe the lecture itself.")
    return ("You are a helpful tutor. Give a short, correct explanation from general knowledge "
            "in 3 to 8 sentences or a few bullet points. Do not claim the lecture says anything, "
            "and never say you lack access to the lecture." + ctx)


def lecture_context(retr, video_id, title):
    """(title, what the lecture covers) - from its overview, built once if needed (one LLM call)."""
    try:
        summary = assistant.lecture_overview(retr, video_id).get("summary")
    except Exception:
        summary = None
    return title, (summary or "")[:500]


# ---------------------------------------------------------------- summaries

SUMMARY_SYSTEM = ("You write revision summaries of a lecture or document for a student. Use only the "
                  "notes you are given. Keep every reference exactly as the notes give it - a time like "
                  "02:19 or a page like p. 3 - next to each point; never turn pages into times. Follow "
                  "the student's requested style exactly (gist, points, titles and subtitles, outline...). "
                  "Write any formula in LaTeX ($...$).")


def notes_for(retr, video_id, backend=None, model=None, refresh=False):
    """Section-by-section revision notes (stage11), cached in data/<id>/notes.md."""
    import stage11_notes
    path = Path(config.DATA_DIR) / video_id / "notes.md"
    chunks = [c for c in retr.chunks if c["video_id"] == video_id]
    stamp = f"<!-- {len(chunks)}:{max((c['end'] for c in chunks), default=0)} -->"
    if path.exists() and not refresh:
        text = path.read_text(encoding="utf-8")
        if text.startswith(stamp):
            return text[len(stamp):].lstrip()
    md = stage11_notes.make_notes(retr, video_id, backend or config.LLM_BACKEND, model,
                                  "English", verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stamp + "\n" + md, encoding="utf-8")
    return md


def summary_prompt(question, notes):
    return (f"Lecture notes (with timestamps):\n\n{notes[:12000]}\n\n---\n\n"
            f"Student's request: {question}\n\nWrite the summary the student asked for.")


# ---------------------------------------------------------------- timestamps

def topics_markdown(overview):
    """Numbered topic list with timestamps (links when the lecture has a URL)."""
    lines = []
    for i, t in enumerate(overview.get("topics", []), 1):
        when = f"[{t['time_label']}]({t['video_url']})" if t.get("video_url") else t["time_label"]
        lines.append(f"{i}. **{when}** - {t['title']}")
    return "\n".join(lines)
