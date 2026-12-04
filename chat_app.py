#!/usr/bin/env python3
"""
LEAP-RAG chat - the student-facing app.

    streamlit run chat_app.py

A chat window over your lectures, like ChatGPT, but every answer comes from the
lecture and links to the exact moment it was taught:

  * ask anything: "what is in this video?" (overview with topics), a concept
    question (grounded answer + evidence path), or something the lecture does not
    cover (said plainly, plus a general answer marked NOT from the lecture)
  * Study style: the lecturer's full explanation + learn first + comes next
  * follow-ups ("give an example", "explain it more") use the previous question
  * chats are saved (in Colab: in your Google Drive) - reopen, delete, download
    one as PDF / Markdown, or all as a ZIP
  * add a lecture from the sidebar; it is processed in the background

The research console (method comparison, evaluation views, system info) is the
other app: streamlit run app.py
"""

import os
import re
import shutil
import threading
from pathlib import Path

import streamlit as st

import assistant
import config
import history
import ingest
import llm
import pipeline
import tutor
from retrieval import Retriever

st.set_page_config(page_title="LEAP-RAG chat", page_icon=str(Path(__file__).resolve().parent / "web" / "public" / "logo-64.png"), layout="centered",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.ts {display:inline-block; padding:1px 10px; margin:2px 6px 2px 0; border-radius:999px;
     background:#FEF3C7; color:#92400E !important; border:1px solid #F3D9A4;
     font-size:0.82rem; text-decoration:none !important; white-space:nowrap;}
a.ts:hover {background:#FDE68A;}
.ts-role {color:#5B6472; font-size:0.78rem; margin-right:10px;}
.general {border-left:3px solid #94A3B8; padding:0.5rem 0.9rem; background:#F6F8FB;
          color:#334155; border-radius:0 6px 6px 0; margin-top:0.4rem;}
.general b {color:#1F3A5F;}
.hint {color:#5B6472; font-size:0.85rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- resources

def _index_dir():
    d = Path(config.INDEX_ROOT) / config.index_dir("slide", config.EMBED_KEY).name
    if (d / "index.faiss").exists():
        return d
    found = sorted(Path(config.INDEX_ROOT).glob("index_slide*"))
    return next((p for p in found if (p / "index.faiss").exists()), None)


def _fingerprint(d):
    return tuple(sorted((f.name, f.stat().st_mtime_ns) for f in d.glob("*") if f.is_file()))


@st.cache_resource(show_spinner="Loading your lectures...")
def get_retriever(path, fp):
    r = Retriever(path, verbose=False)

    def warm():                                   # load the reranker now, not on the first question
        try:
            r.rerank_scores("warm up", [r.chunks[0]], config.RERANKER_MODEL)
        except Exception:
            pass
    threading.Thread(target=warm, daemon=True).start()
    return r


@st.cache_resource
def get_store(path):
    return history.ChatStore(path)


@st.cache_resource
def job_manager():
    return ingest.JobManager()


def backup_work():
    """In Colab the notebook sets LEAP_BACKUP_DIR (Drive); lectures added here are copied there."""
    dest = os.environ.get("LEAP_BACKUP_DIR")
    if not dest:
        return
    dest = Path(dest)
    for src in [config.DATA_DIR] + sorted(Path(config.INDEX_ROOT).glob("index_*")):
        if Path(src).is_dir():
            shutil.copytree(src, dest / Path(src).name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.wav"))


def lecture_title(vid):
    """The lecture's real title (from source.json) or a readable form of its id."""
    src = Path(config.DATA_DIR) / vid / "source.json"
    try:
        import json as _json
        title = _json.loads(src.read_text(encoding="utf-8")).get("title")
        if title and title != vid:
            return str(title)
    except (OSError, ValueError):
        pass
    readable = vid.replace("_", " ").strip()            # uploaded files: make the id readable
    return readable[:1].upper() + readable[1:]


def newest_first(video_ids):
    """Most recently added lecture first (by when its transcript was written)."""
    def added(v):
        p = Path(config.DATA_DIR) / v / "transcript.json"
        return p.stat().st_mtime if p.exists() else 0
    return sorted(video_ids, key=lambda v: (added(v), v), reverse=True)


index_path = _index_dir()
retr = get_retriever(index_path, _fingerprint(index_path)) if index_path else None
store = get_store(str(config.HISTORY_DIR))

def new_chat(lecture=None):
    """A new chat about one lecture: the given one, or the newest."""
    c = store.new()
    if retr:
        c["lectures"] = [lecture or newest_first(retr.video_ids)[0]]
    return c


if "chat" not in st.session_state:
    chats = store.list()
    st.session_state.chat = store.load(chats[0]["id"]) if chats else new_chat()
chat = st.session_state.chat
chat.setdefault("lectures", [])          # chats from before per-chat lectures: all lectures


# ---------------------------------------------------------------- media: slide + video at a moment

def slide_at(vid, t):
    """Path of the slide on screen at time t (from slides.json), or None."""
    import json as _json
    p = Path(config.DATA_DIR) / vid / "slides.json"
    try:
        slides = _json.loads(p.read_text(encoding="utf-8")).get("slides", [])
    except (OSError, ValueError):
        return None
    hit = next((s for s in slides if s["t_start"] <= t < s["t_end"]), slides[-1] if slides else None)
    return pipeline.slide_image(vid, hit["slide_id"]) if hit else None


def video_for(vid):
    """("youtube", url) or ("file", path) or (None, None)."""
    url = next((c.get("url") for c in retr.chunks if c["video_id"] == vid and c.get("url")), None)
    yt = pipeline.youtube_id(url)
    if yt:
        return "youtube", f"https://youtu.be/{yt}"
    local = next((p for p in sorted(Path(config.LECTURES_DIR).glob(f"{vid}.*"))
                  if p.suffix.lower() in ingest.VIDEO_EXT), None)
    return ("file", str(local)) if local else (None, None)


def watch_panel(sources, key, expanded=False):
    """Pick a moment from this answer and watch it here: the slide and the video from that time."""
    moments = [s for s in sources if s.get("start") is not None and s.get("video_id")]
    if not moments:
        return
    with st.expander("▶ Watch here - slide and video at that moment", expanded=expanded):
        labels = [(f"[{s['n']}] " if s.get("n") else "") + f"{s['time_label']}"
                  + (f" · {s.get('label') or FRIENDLY_ROLE.get(s.get('role') or '', '')}"
                     if (s.get("label") or FRIENDLY_ROLE.get(s.get("role") or "")) else "")
                  for s in moments]
        i = st.selectbox("Moment", range(len(moments)), format_func=lambda k: labels[k],
                         key=f"moment_{key}")
        s = moments[i]
        start = int(s["start"])
        img = s.get("slide_image") or slide_at(s["video_id"], s["start"])
        kind, src = video_for(s["video_id"])
        left, right = st.columns([2, 3])
        with left:
            if img and Path(img).exists():
                st.image(img, caption=(f"page {pipeline.page_of(start)}" if pipeline.doc_kind(s["video_id"]) == "pdf"
                                       else f"slide at {pipeline.fmt_time(start)}"))
            else:
                st.caption("no slide image for this moment")
        with right:
            if pipeline.doc_kind(s["video_id"]) == "pdf":
                st.caption(f"Page {pipeline.page_of(s['start'])} of the document (shown on the left)")
            elif kind:
                st.video(src, start_time=start)
            else:
                st.caption("The video file isn't on this computer - only its transcript was processed.")


# ---------------------------------------------------------------- rendering helpers

FRIENDLY_ROLE = {"core": "main explanation", "prerequisite": "learn first", "example": "example",
                 "comes next": "comes next"}


def chip(s):
    num = f"[{s['n']}] " if s.get("n") else ""
    label = f"{num}▶ {s['time_label'].replace(' - ', '–')}"
    extra = s.get("label") or FRIENDLY_ROLE.get(s.get("role") or "")
    if extra:
        label += f" · {extra}"
    if s.get("video_url"):
        return f'<a class="ts" href="{s["video_url"]}" target="_blank">{label}</a>'
    return f'<span class="ts">{label}</span>'


def show_sources(msg, key):
    sources = msg.get("sources") or []
    if not sources:
        return
    st.markdown(" ".join(chip(s) for s in sources), unsafe_allow_html=True)
    if not any(s.get("text") for s in sources):
        return
    is_pdf = all(pipeline.doc_kind(s["video_id"]) == "pdf" for s in sources if s.get("text"))
    with st.expander("From the document" if is_pdf else "What the lecturer says"):
        for i, s in enumerate(sources):
            title = s.get("label") or FRIENDLY_ROLE.get(s.get("role") or "") or "From the lecture"
            st.markdown(f"**{title}** · {s.get('video_id', '')} · {s['time_label']}")
            if s.get("slide_image") and Path(s["slide_image"]).exists():
                st.image(s["slide_image"], width=280)
            if s.get("text"):
                st.write(s["text"])
            vid = pipeline.youtube_id(s.get("video_url"))
            local = next((p for p in Path(config.LECTURES_DIR).glob(f"{s.get('video_id', '')}.*")
                          if p.suffix.lower() in ingest.VIDEO_EXT), None) if not vid else None
            if vid:
                st.video(f"https://youtu.be/{vid}", start_time=int(s.get("start", 0)))
            elif local is not None:
                flag = f"play_{key}_{i}"
                if st.button(f"Play from {pipeline.fmt_time(s.get('start', 0))}", key=f"btn_{flag}"):
                    st.session_state[flag] = True
                if st.session_state.get(flag):
                    st.video(str(local), start_time=int(s.get("start", 0)))
            st.divider()


def show_general(text, label=None):
    st.markdown(f'<div class="general"><b>{label or "General answer - not from your lecture"}</b> '
                f'(the AI model\'s own knowledge; check it in your textbook)<br>{text}</div>',
                unsafe_allow_html=True)


def show_why(msg):
    """The LEAP-RAG mechanism, visible: each path step's four scores and why it was chosen."""
    why = msg.get("why")
    if not why:
        return
    with st.expander("🔍 Why these parts? - the LEAP-RAG evidence path"):
        st.caption("Each part was scored on relevance to the question, conceptual link to the other "
                   "parts (prerequisite / example / shared concepts), closeness in the lecture's "
                   "teaching order, and redundancy (repeated content is penalised or rejected).")

        def f(x):
            return "-" if x is None else f"{x:.2f}"
        rows = ["| # | time | role | relevance | concept link | teaching order | redundancy | why |",
                "|---|---|---|---|---|---|---|---|"]
        for w in why:
            reason = "; ".join(w.get("reasons") or [])[:140].replace("|", "/")
            rows.append(f"| {w['n']} | {w['time']} | {tutor.ROLE_LABEL.get(w.get('role'), w.get('role') or '')} | "
                        f"{f(w.get('relevance'))} | {f(w.get('concept'))} | {f(w.get('temporal'))} | "
                        f"{f(w.get('redundancy'))} | {reason} |")
        st.markdown("\n".join(rows))
        s = msg.get("path_stats") or {}
        if s.get("pool") is not None:
            st.caption(f"{s.get('pool')} candidate parts considered, {s.get('selected')} kept, "
                       f"{s.get('rejected_redundant') or 0} rejected as redundant.")


def show_compare(msg):
    """How Dense, BM25, Hybrid and LEAP-RAG each handled this question (no gold answer needed)."""
    data = msg.get("compare") or {}
    methods = data.get("methods") or {}
    if not methods:
        return
    names = [n for n in ("dense", "bm25", "hybrid", "leap") if n in methods]
    label = {"dense": "Dense RAG", "bm25": "BM25", "hybrid": "Hybrid RAG", "leap": "LEAP-RAG"}
    rows = [("relevance", "Estimated relevance"), ("best_relevance", "Best passage"),
            ("relevant_passages", "Relevant passages"), ("coverage", "Question coverage"),
            ("redundancy", "Redundancy (lower is better)"), ("teaching_order", "Teaching order"),
            ("connectivity", "Concept links"), ("passages", "Passages used")]
    with st.expander("📊 How Dense, BM25, Hybrid and LEAP-RAG handled this question"):
        lines = ["| Measure | " + " | ".join(label[n] for n in names) + " |",
                 "|---|" + "---|" * len(names)]
        for k, title in rows:
            vals = [methods[n]["metrics"].get(k) for n in names]
            lines.append(f"| {title} | " + " | ".join("-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                                      for v in vals) + " |")
        lp = methods.get("leap", {}).get("metrics", {}).get("learning_path") or {}
        lines.append("| Learning path | " + " | ".join(
            (f"{lp.get('prerequisites', 0)} learn first, {lp.get('main', 0)} main, {lp.get('examples', 0)} example"
             if n == "leap" and lp else "-") for n in names) + " |")
        st.markdown("\n".join(lines))
        st.caption(data.get("caveat", ""))


def show_message(msg, key):
    with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🎓"):
        if msg.get("context_query"):
            st.caption(f"Searched together with your previous question: “{msg['context_query']}”")
        st.markdown(msg["content"])
        if msg.get("general"):
            show_general(msg["general"], msg.get("general_label"))
        if msg["role"] == "assistant":
            show_sources(msg, key)
            show_why(msg)
            show_compare(msg)
            watch_panel(msg.get("sources") or [], key, expanded=msg.get("kind") == "play")


def _source(e, label=None):
    return {"n": e.get("n"), "video_id": e["video_id"], "start": e["start"],
            "time_label": e["time_label"], "video_url": e.get("video_url"),
            "role": e.get("role"), "text": (e.get("text") or "")[:900],
            "slide_image": e.get("slide_image"), "label": label}


# ---------------------------------------------------------------- one assistant turn

@st.cache_resource
def get_engine(path, fp):
    import engine as engine_mod
    return engine_mod.Engine(get_retriever(path, fp))


def answer_turn(q):
    """Draw the shared engine's events: progress, streamed text, then the finished message."""
    eng = get_engine(index_path, _fingerprint(index_path))
    status = st.empty()
    notes, final = [], {}

    def tokens():
        for ev in eng.answer(chat, q, style=st.session_state.get("style", "Simplified"),
                             allow_general=st.session_state.get("allow_general", True)):
            t = ev["t"]
            if t == "status":
                status.caption("⏳ " + ev["text"])
            elif t == "note":
                notes.append(ev["text"])
            elif t == "token":
                yield ev["text"]
            elif t == "general_start":
                yield f"\n\n**{ev['label']}:**\n\n"
            elif t == "general_token":
                yield ev["text"]
            elif t == "done":
                final.update(ev)
    holder = st.empty()
    with holder.container():
        st.write_stream(tokens())
    holder.empty()
    status.empty()
    text, msg = final["text"], dict(final["msg"])
    for n in notes:
        st.caption(n)
    st.markdown(text)
    if msg.get("general"):
        show_general(msg["general"], msg.get("general_label"))
    show_sources(msg, "new")
    return text, msg


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("## 🎓 LEAP-RAG")
    if st.button("New chat", type="primary", key="new_chat"):
        st.session_state.chat = new_chat()
        st.rerun()

    st.radio("Answer style", ["Simplified", "Lecturer's words only"], key="style",
             help="Simplified: an easy explanation written from the lecture, plus what to learn "
                  "first and what comes next. Lecturer's words only: exactly what the lecturer said.")
    if retr:
        ALL = "__all__"
        options = newest_first(retr.video_ids) + [ALL]
        current = chat["lectures"][0] if chat.get("lectures") and chat["lectures"][0] in options else ALL
        picked = st.selectbox("This chat is about", options, index=options.index(current),
                              format_func=lambda v: "All lectures" if v == ALL else lecture_title(v),
                              key=f"scope_{chat['id']}")
        wanted = [] if picked == ALL else [picked]
        if wanted != chat.get("lectures"):
            chat["lectures"] = wanted
            if chat["messages"]:
                store.save(chat)
    st.checkbox("General answers when the lecture doesn't cover it", value=True, key="allow_general")

    st.markdown("#### Your chats")
    chats = store.list()
    if not chats:
        st.caption("No saved chats yet.")
    for c in chats[:40]:
        current = c["id"] == chat["id"]
        if st.button(("● " if current else "") + c["title"], key=f"open_{c['id']}",
                     type="secondary", disabled=current):
            st.session_state.chat = store.load(c["id"])
            st.rerun()

    if chat["messages"]:
        st.markdown("#### This chat")
        safe = re.sub(r"[^\w-]+", "_", chat["title"])[:40].strip("_") or "chat"
        st.download_button("Download PDF", history.chat_to_pdf(chat), f"{safe}.pdf",
                           "application/pdf", on_click="ignore", key="dl_pdf")
        st.download_button("Download Markdown", history.chat_to_markdown(chat), f"{safe}.md",
                           "text/markdown", on_click="ignore", key="dl_md")
        if st.button("Delete this chat", key="del_chat"):
            store.delete(chat["id"])
            st.session_state.chat = store.new()
            st.rerun()
    if chats:
        st.markdown("#### All chats")
        if st.button("Prepare ZIP of all chats", key="zip_btn"):
            st.session_state.zip_bytes = history.history_zip(store)
        if st.session_state.get("zip_bytes"):
            st.download_button("Download ZIP", st.session_state.zip_bytes, "leap-rag-chats.zip",
                               "application/zip", on_click="ignore", key="dl_zip")
    st.caption(f"Chats are saved in `{config.HISTORY_DIR}`")

    with st.expander("Add a lecture"):
        upload = st.file_uploader("Video, audio or PDF file", type=sorted(
            e.lstrip(".") for e in ingest.VIDEO_EXT | ingest.AUDIO_EXT | ingest.PDF_EXT), key="upload")
        url = st.text_input("…or a YouTube link", key="url",
                            help="Works on your own computer; YouTube usually blocks cloud servers.")
        if st.button("Process lecture", key="process"):
            try:
                engine = config.TRANSCRIBE_ENGINE
                if engine == "auto":
                    engine = "groq" if llm.groq_key() else "local"
                if upload is not None:
                    config.LECTURES_DIR.mkdir(parents=True, exist_ok=True)
                    stem = ingest.slugify(Path(upload.name).stem)
                    dest = config.LECTURES_DIR / f"{stem}{Path(upload.name).suffix.lower()}"
                    dest.write_bytes(upload.getbuffer())
                    kwargs = {"file": dest, "name": stem}
                elif url.strip():
                    kwargs = {"url": url.strip()}
                else:
                    raise ingest.IngestError("choose a file or paste a link first")
                ingest.validate_source(kwargs.get("url"), kwargs.get("file"))
                job_manager().start(engine=engine, embed_key=config.EMBED_KEY, **kwargs)
                st.success("Processing started - you can keep chatting.")
            except ingest.IngestError as e:
                st.error(str(e))

        @st.fragment(run_every=3)
        def jobs_panel():
            for j in sorted(job_manager().all(), key=lambda j: -j["started"]):
                name = Path(str(j["args"].get("file") or j["args"].get("url"))).name
                if j["state"] == "running":
                    last = j["log"][-1]["message"] if j["log"] else "starting"
                    st.caption(f"⏳ {name}: {last}")
                elif j["state"] == "done":
                    st.caption(f"✅ {name} is ready")
                    if not st.session_state.get(f"backed_{j['id']}"):
                        backup_work()
                        st.session_state[f"backed_{j['id']}"] = True
                    if st.button("Chat about it", key=f"load_{j['id']}"):
                        st.cache_resource.clear()
                        vid = (j.get("result") or {}).get("video_id")
                        st.session_state.chat = store.new()
                        st.session_state.chat["lectures"] = [vid] if vid else []
                        st.rerun()
                else:
                    st.caption(f"❌ {name}: {j['error']}")
        jobs_panel()


# ---------------------------------------------------------------- main

if retr is None:
    st.markdown("### Add a lecture to start")
    st.markdown("Open **Add a lecture** in the sidebar and choose a lecture video. "
                "It is transcribed, its slides are found, and then you can ask anything about it.")
    st.stop()

scope = [v for v in chat.get("lectures", []) if v in retr.video_ids]
get_engine(index_path, _fingerprint(index_path)).prepare_in_background(
    scope or newest_first(retr.video_ids)[:3])
scope_title = lecture_title(scope[0]) if len(scope) == 1 else None
st.caption(f"📚 Chatting about **{scope_title}**" if scope_title else
           f"📚 Chatting about **all {len(retr.video_ids)} lectures**")

for i, m in enumerate(chat["messages"]):
    show_message(m, f"{chat['id']}_{i}")

pending = st.session_state.pop("pending_prompt", None)
if not chat["messages"] and not pending:
    about = f"**{scope_title}**" if scope_title else "your lectures"
    st.markdown(f"### What do you want to learn?\nAsk anything about {about}. Every answer links "
                f"to the moment in the lecture it comes from.")
    cols = st.columns(2)
    suggestions = ["What does this lecture cover?", "Summarise the lecture"]
    for col, s in zip(cols, suggestions):
        if col.button(s, key=f"sug_{s}"):
            st.session_state.pending_prompt = s
            st.rerun()

prompt = st.chat_input("Ask anything about your lecture…") or pending
if prompt:
    history.ChatStore.add(chat, "user", prompt)
    show_message(chat["messages"][-1], f"{chat['id']}_{len(chat['messages']) - 1}")
    with st.chat_message("assistant", avatar="🎓"):
        kind = assistant.small_talk(prompt)
        if kind:
            text, extra = assistant.small_talk_reply(kind, scope_title), {"kind": "small_talk"}
            st.markdown(text)
        else:
            text, extra = answer_turn(prompt)
    history.ChatStore.add(chat, "assistant", text, **extra)
    store.save(chat)
    st.rerun()
