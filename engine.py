#!/usr/bin/env python3
"""
The answering engine shared by every interface (chat_app.py for Streamlit, server.py for
the React web app). It decides how to answer a message and produces EVENTS; the interface
only draws them, so both behave identically.

    eng = Engine(retriever)
    for ev in eng.answer(chat, "what is 2NF", style="Simplified"):
        ...  # {"t": "status" | "note" | "token" | "general_start" | "general_token" | "done", ...}

    status          what it is doing ("Building the evidence path...")
    note            a remark to show above the answer ("Searched together with ...")
    token           the answer text as it is generated (draw it as it arrives)
    general_start   a labelled general-knowledge answer begins (label in "label")
    general_token   its text as it is generated
    done            the finished message: {"text": markdown, "msg": {...}} - replace what was
                    streamed with this (sources, learning path, why, general answer ...)

What kind of message it is, and how each is answered, is described in tutor.py.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import assistant
import config
import ingest
import llm
import pipeline
import study as study_mod
import tutor

NOT_FOUND_NOTE = ("I couldn't find that exact thing in your lecture, so here is what the "
                  "lecture covers - pick a topic to ask about.")
MORE_LABEL = "More on this - general knowledge, not from your lecture"
GENERAL_LABEL = "General answer - not from your lecture"
FRIENDLY_ROLE = {"core": "main explanation", "prerequisite": "learn first", "example": "example",
                 "comes next": "comes next"}


class Engine:
    def __init__(self, retr):
        self.retr = retr
        self._locks = {}
        self._started = set()
        self._guard = threading.Lock()

    # ---------------------------------------------------------------- lectures

    def lecture_title(self, vid):
        """The lecture's real title (from source.json) or a readable form of its id."""
        try:
            title = json.loads((Path(config.DATA_DIR) / vid / "source.json").read_text(
                encoding="utf-8")).get("title")
            if title and title != vid:
                return str(title)
        except (OSError, ValueError):
            pass
        readable = vid.replace("_", " ").strip()
        return readable[:1].upper() + readable[1:]

    def newest_first(self, video_ids=None):
        def added(v):
            p = Path(config.DATA_DIR) / v / "transcript.json"
            return p.stat().st_mtime if p.exists() else 0
        return sorted(video_ids or self.retr.video_ids, key=lambda v: (added(v), v), reverse=True)

    def lectures(self):
        out = []
        for v in self.newest_first():
            chunks = [c for c in self.retr.chunks if c["video_id"] == v]
            out.append({"id": v, "title": self.lecture_title(v), "kind": pipeline.doc_kind(v),
                        "length": pipeline.length_label(v, max((c["end"] for c in chunks), default=0)),
                        "has_video": self.video_for(v)[0] is not None})
        return out

    def lock(self, vid):
        with self._guard:
            return self._locks.setdefault(vid, threading.Lock())

    def prepare_in_background(self, vids):
        """Build overview + notes ahead of time so whole-lecture requests answer instantly."""
        import os
        if os.environ.get("LEAP_PREBUILD", "1") == "0":
            return
        for vid in vids or []:
            with self._guard:
                if vid in self._started:
                    continue
                self._started.add(vid)

            def work(v=vid):
                with self.lock(v):
                    try:
                        assistant.lecture_overview(self.retr, v)
                        tutor.notes_for(self.retr, v)
                    except Exception:
                        pass
            threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- media

    def slide_at(self, vid, t):
        p = Path(config.DATA_DIR) / vid / "slides.json"
        try:
            slides = json.loads(p.read_text(encoding="utf-8")).get("slides", [])
        except (OSError, ValueError):
            return None
        hit = next((s for s in slides if s["t_start"] <= t < s["t_end"]), slides[-1] if slides else None)
        return pipeline.slide_image(vid, hit["slide_id"]) if hit else None

    def video_for(self, vid):
        """("youtube", url) | ("file", path) | (None, None)."""
        url = next((c.get("url") for c in self.retr.chunks if c["video_id"] == vid and c.get("url")), None)
        yt = pipeline.youtube_id(url)
        if yt:
            return "youtube", f"https://youtu.be/{yt}"
        local = next((p for p in sorted(Path(config.LECTURES_DIR).glob(f"{vid}.*"))
                      if p.suffix.lower() in ingest.VIDEO_EXT), None)
        return ("file", str(local)) if local else (None, None)

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _source(e, label=None):
        return {"n": e.get("n"), "video_id": e["video_id"], "start": e["start"],
                "time_label": e["time_label"], "video_url": e.get("video_url"),
                "role": e.get("role"), "text": (e.get("text") or "")[:900],
                "slide_image": e.get("slide_image"), "label": label}

    def _scope(self, chat):
        return [v for v in chat.get("lectures", []) if v in self.retr.video_ids] or None

    @staticmethod
    def _previous(chat):
        msgs = chat["messages"][:-1]
        prev_q = next((m["content"] for i, m in reversed(list(enumerate(msgs)))
                       if m["role"] == "user" and not assistant.small_talk(m["content"])
                       and not (i + 1 < len(msgs) and msgs[i + 1].get("kind") in ("overview", "summary"))),
                      None)
        prev_kind = next((m.get("kind") for m in reversed(msgs) if m["role"] == "assistant"), None)
        return prev_q, ("contents" if prev_kind == "overview" else prev_kind)

    @staticmethod
    def _stream(system, user, max_tokens=1400, kind="token"):
        """Yield token events; return the full text."""
        parts = []
        for piece in llm.stream_complete(system, user, backend=config.LLM_BACKEND, max_tokens=max_tokens):
            parts.append(piece)
            yield {"t": kind, "text": piece}
        return "".join(parts)

    # ---------------------------------------------------------------- replies

    def overview(self, video_ids, note=None):
        yield {"t": "status", "text": "Reading the whole lecture..."}
        out = assistant.respond(self.retr, "what does this lecture cover", video_ids=video_ids,
                                allow_general=False)
        if out["kind"] != "overview":
            return None
        parts, sources = [], []
        many = len(out["overviews"]) > 1
        for o in out["overviews"]:
            parts.append(f"**What {self.lecture_title(o['video_id'])} covers** ({o['length']}"
                         f"{'' if 'page' in o['length'] else ' long'})\n\n"
                         f"{o['summary']}\n\n**Topics and timestamps**\n\n{tutor.topics_markdown(o)}")
            sources += [{"video_id": o["video_id"], "start": t["start"], "time_label": t["time_label"],
                         "video_url": t["video_url"], "role": None, "text": "",
                         "label": t["title"] + (f" ({self.lecture_title(o['video_id'])})" if many else "")}
                        for t in o["topics"]]
        text = ((note + "\n\n") if note else "") + "\n\n".join(parts) + \
            "\n\nAsk about any topic to get its explanation, what to learn first, and what comes next."
        return text, {"kind": "overview", "sources": sources}

    def summary(self, q, video_ids, style=None):
        style = style or tutor.summary_style(q)
        texts = []
        for vid in (video_ids or self.newest_first()[:1]):
            yield {"t": "status", "text": f"Reading {self.lecture_title(vid)} section by section "
                                          f"(first time: about a minute, then instant)..."}
            try:
                with self.lock(vid):
                    notes = tutor.notes_for(self.retr, vid)
            except (Exception, SystemExit) as e:
                texts.append(f"I couldn't build the notes for {self.lecture_title(vid)}: {e}")
                continue
            if style == "detailed":
                texts.append(notes)
                yield {"t": "token", "text": notes}
            else:
                try:
                    texts.append((yield from self._stream(tutor.SUMMARY_SYSTEM, tutor.summary_prompt(q, notes))))
                except Exception as e:
                    texts.append(f"I couldn't reach the language model: {e}")
        return "\n\n".join(texts), {"kind": "summary", "request": q}

    def general(self, q, video_ids, label, allow):
        if not allow:
            return None
        title, summary = (tutor.lecture_context(self.retr, video_ids[0], self.lecture_title(video_ids[0]))
                          if video_ids and len(video_ids) == 1 else (None, None))
        yield {"t": "general_start", "label": label}
        try:
            return (yield from self._stream(tutor.general_system(title, summary), q, 800, "general_token"))
        except Exception as e:
            yield {"t": "note", "text": f"(general answer unavailable: {e})"}
            return None

    def path_answer(self, q, query, resp, video_ids, style, allow_general):
        """The LEAP-RAG answer from the evidence path: explanation + learning path + why."""
        evidence = resp["_evidence_raw"]
        views = [pipeline._evidence_view(n, e, set()) for n, e in enumerate(evidence, 1)]
        steps = {s["chunk_id"]: s for s in resp["evidence_path"]["steps"]}
        sources = [{**self._source(v, tutor.step_label(v)), "n": v["n"]} for v in views]

        def when(v):
            return f"[{v['time_label']}]({v['video_url']})" if v.get("video_url") else v["time_label"]

        def path_text(titles):
            lines = ["", "**🧭 Learning path** - the parts used, in the order they are taught:"]
            for v in views:
                lines.append(f"{v['n']}. {when(v)} · *{tutor.ROLE_LABEL.get(v.get('role'), 'background')}* - "
                             f"{titles.get(v['n']) or tutor.step_label(v)}")
            return "\n".join(lines)

        if style == "Lecturer's words only":
            text = "\n\n".join(f"**[{v['n']}] {v['time_label']} - "
                               f"{tutor.ROLE_LABEL.get(v.get('role'), 'background')}**\n\n{v['text']}"
                               for v in views) + "\n" + path_text({})
            return text, {"kind": "study", "query": query, "sources": sources}

        try:
            raw = yield from self._stream(tutor.PATH_SYSTEM, tutor.path_prompt(q, views))
        except Exception as e:
            return f"I couldn't reach the language model: {e}", {"kind": "error", "query": query,
                                                                  "sources": sources}
        body, coverage = tutor.split_coverage(raw)
        body, titles = tutor.split_titles(body)
        for s in sources:
            s["label"] = titles.get(s["n"]) or s["label"]
        why = []
        for v in views:
            c = (steps.get(v["chunk_id"]) or {}).get("components") or {}
            why.append({"n": v["n"], "time": v["time_label"], "role": v.get("role"),
                        "relevance": c.get("relevance"), "concept": c.get("concept"),
                        "temporal": c.get("temporal"), "redundancy": c.get("redundancy"),
                        "reasons": v.get("reasons", [])})
        stats = resp["evidence_path"].get("stats", {})
        g = None
        if coverage == "partial":
            g = yield from self.general(q, video_ids, MORE_LABEL, allow_general)
        compare = None
        if os.environ.get("LEAP_LIVE_COMPARE", "1") != "0":
            yield {"t": "status", "text": "Comparing with Dense, BM25 and Hybrid retrieval..."}
            try:
                import live_compare
                compare = live_compare.compare_methods(
                    self.retr, query, evidence, video_ids,
                    leap_steps={cid: s.get("components") or {} for cid, s in steps.items()})
            except Exception:
                compare = None                     # the answer never depends on the comparison
        return body + "\n" + path_text(titles), {
            "kind": "answer", "query": query, "sources": sources, "general": g, "coverage": coverage,
            "general_label": MORE_LABEL if g else None, "why": why, "compare": compare,
            "path_stats": {k: stats.get(k) for k in ("pool", "rejected_redundant", "selected")}}

    def concept(self, q, query, video_ids, style, allow_general, anchor=None):
        """LEAP-RAG evidence path first; the lecturer's full explanation around a known
        moment (study mode) for named times and the lecture's own topic list."""
        if not anchor:
            yield {"t": "status", "text": "Building the evidence path from your lecture..."}
            resp = pipeline.answer_question(self.retr, query, method="leap", video_ids=video_ids, stream=True)
            focus = tutor.focus_query(q)
            if resp["status"] != "pending" and focus and focus != query:
                resp = pipeline.answer_question(self.retr, focus, method="leap", video_ids=video_ids,
                                                stream=True)
            if resp["status"] == "pending" and resp.get("_evidence_raw"):
                return (yield from self.path_answer(q, query, resp, video_ids, style, allow_general))
        yield {"t": "status", "text": "Finding where your lecture teaches this..."}
        if anchor:
            r = study_mod.study(self.retr, query, video_ids=[anchor[0]], anchor_at=anchor)
        else:
            r = study_mod.study(self.retr, query, video_ids=video_ids)
        focus = tutor.focus_query(q)
        if r["status"] == "not_covered" and focus and focus != query and not anchor:
            r = study_mod.study(self.retr, focus, video_ids=video_ids)
        if r["status"] == "not_covered":
            for vid in (video_ids or self.retr.video_ids):
                try:
                    topic = tutor.match_topic(q, assistant.lecture_overview(self.retr, vid))
                except Exception:
                    topic = None
                if topic:
                    r = study_mod.study(self.retr, focus or q, video_ids=[vid], anchor_at=(vid, topic["start"]))
                    break
        if r["status"] == "not_covered":
            if assistant.refers_to_lecture(q):
                reply = yield from self.overview(video_ids, NOT_FOUND_NOTE)
                if reply:
                    return reply
            g = yield from self.general(q, video_ids, GENERAL_LABEL, allow_general)
            return "This isn't covered in your lecture.", {"kind": "not_in_lecture", "query": query, "general": g,
                                                           "general_label": GENERAL_LABEL if g else None}

        p = r["passage"]
        sources = [{**self._source(dict(p, role="core"), "what the lecturer says"), "n": 1}]
        n = 1
        for x in r["learn_first"]:
            n += 1
            sources.append({**self._source(dict(x, role="prerequisite"), x["title"]), "n": n})
        for x in r["comes_next"]:
            n += 1
            sources.append({**self._source(dict(x, role="comes next"), x["title"]), "n": n})

        def when(x):
            return f"[{x['time_label']}]({x['video_url']})" if x.get("video_url") else x["time_label"]
        extra = []
        if r["learn_first"]:
            extra += ["", "**🧱 Learn this first**"] + [f"{i}. {x['title']} - {when(x)}"
                                                       for i, x in enumerate(r["learn_first"], 1)]
        extra += ["", f"**📖 Where the lecturer explains it:** {when(p)}"]
        if r["comes_next"]:
            extra += ["", "**➡️ Comes next**"] + [f"{i}. {x['title']} - {when(x)}"
                                                 for i, x in enumerate(r["comes_next"], 1)]
        if style == "Lecturer's words only":
            return (f"**What the lecturer says** ({p['time_label']})\n\n{p['text']}" + "\n".join(extra),
                    {"kind": "study", "query": query, "sources": sources})
        try:
            raw = yield from self._stream(tutor.CONCEPT_SYSTEM, tutor.concept_prompt(q, r))
        except Exception as e:
            return f"I couldn't reach the language model: {e}", {"kind": "error", "sources": sources}
        body, coverage = tutor.split_coverage(raw)
        g = None
        if coverage == "partial":
            g = yield from self.general(q, video_ids, MORE_LABEL, allow_general)
        return body + "\n" + "\n".join(extra), {
            "kind": "answer", "query": query, "sources": sources, "general": g, "coverage": coverage,
            "general_label": MORE_LABEL if g else None}

    def play(self, chat, q, video_ids, allow_general):
        if tutor.focus_query(q):
            text, msg = yield from self.concept(q, tutor.focus_query(q), video_ids, "Lecturer's words only",
                                                allow_general)
            return text, dict(msg, kind="play")
        prev = next((m for m in reversed(chat["messages"][:-1])
                     if m["role"] == "assistant" and m.get("sources")), None)
        if not prev:
            reply = yield from self.overview(video_ids)
            if reply:
                return reply[0], dict(reply[1], kind="play")
        return ("Pick a moment below to watch it here - the slide and the video from that time.",
                {"kind": "play", "sources": prev["sources"] if prev else []})

    # ---------------------------------------------------------------- one turn

    def _turn(self, chat, q, style, allow_general):
        video_ids = self._scope(chat)
        kind = assistant.small_talk(q)
        if kind:
            title = self.lecture_title(video_ids[0]) if video_ids and len(video_ids) == 1 else None
            return assistant.small_talk_reply(kind, title), {"kind": "small_talk"}
        prev_q, prev_kind = self._previous(chat)
        has_previous = any(m["role"] == "assistant" and m.get("kind") not in ("small_talk", "about")
                           for m in chat["messages"][:-1])
        kind = tutor.intent(q, prev_kind, has_previous=has_previous)
        if kind == "about":
            return tutor.ABOUT, {"kind": "about"}
        if kind == "restyle":
            last = next((m for m in reversed(chat["messages"][:-1]) if m["role"] == "assistant"
                         and m.get("kind") not in ("small_talk", "about", "play")), None)
            if last and last.get("kind") in ("summary", "overview"):
                req = last.get("request") or "summary of the lecture"
                return (yield from self.summary(f"{q} (about my earlier request: {req})", video_ids,
                                                style=tutor.summary_style(q)))
            if last and last.get("query"):
                yield {"t": "note", "text": f"Explaining your earlier question again: “{last['query']}”"}
                text, msg = yield from self.concept(f"{last['query']} ({q})", last["query"], video_ids,
                                                    style, allow_general)
                return text, dict(msg, context_query=last["query"])
            return (yield from self.summary(q, video_ids))
        if kind == "at_time":
            vid = (video_ids or self.newest_first())[0]
            return (yield from self.concept(q, tutor.focus_query(q) or q, video_ids, style, allow_general,
                                            anchor=(vid, float(tutor.time_in(q)))))
        if kind == "play":
            return (yield from self.play(chat, q, video_ids, allow_general))
        if kind in ("contents", "timestamps"):
            reply = yield from self.overview(video_ids)
            if reply:
                return reply
        if kind == "summary":
            return (yield from self.summary(q, video_ids))
        query, used = tutor.search_query(q, prev_q)
        if used:
            yield {"t": "note", "text": f"Searched together with your previous question: “{query}”"}
        text, msg = yield from self.concept(q, query, video_ids, style, allow_general)
        return text, (dict(msg, context_query=query) if used else msg)

    def answer(self, chat, q, style="Simplified", allow_general=True):
        """Events for answering q in chat (q must already be the chat's last user message).
        The last event is {"t": "done", "text": ..., "msg": ...}."""
        try:
            text, msg = yield from self._turn(chat, q, style, allow_general)
        except Exception as e:                       # never leave the student without a reply
            text, msg = f"Something went wrong while answering: {type(e).__name__}: {e}", {"kind": "error"}
        yield {"t": "done", "text": text, "msg": msg}
