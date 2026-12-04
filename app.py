#!/usr/bin/env python3
"""
LEAP-RAG - web application

    streamlit run app.py

Tabs:
    Ask       question -> grounded answer, evidence path, slide, video at the timestamp
    Compare   same question through two methods side by side (dense / hybrid / LEAP)
    Lectures  browse slides and transcript, draft questions, revision notes
    Ingest    add a lecture from a URL or an uploaded file (runs in the background)
    System    what is actually running, for the viva

Every query goes through pipeline.answer_question(), the same code the CLI
and the evaluator use, so what you demo is what you measured.
"""

import json
import random
from pathlib import Path

import streamlit as st

import config
import ingest
import llm
import assistant
import pipeline
import study
from retrieval import Retriever

st.set_page_config(page_title="LEAP-RAG", page_icon=str(Path(__file__).resolve().parent / "web" / "public" / "logo-64.png"), layout="wide")

RERANKERS = {
    "MiniLM · English · 90MB": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BGE-m3 · multilingual · 2.2GB": "BAAI/bge-reranker-v2-m3",
}
METHOD_LABELS = {"leap": "LEAP-RAG (evidence path)",
                 "hybrid": "Hybrid top-k (FAISS+BM25, RRF, rerank)",
                 "dense": "Dense top-k (conventional RAG)"}
ROLE_ICON = {"prerequisite": "🧱", "core": "🎯", "example": "💡", "continuation": "➡️",
             "supporting": "📎", "retrieved": "🔎"}


# ---------------------------------------------------------------- helpers

def index_dirs():
    root = Path(config.INDEX_ROOT)
    return sorted(p.name for p in root.glob("index_*") if (p / "index.faiss").exists())


def fingerprint(d):
    p = Path(config.INDEX_ROOT) / d
    return tuple(sorted((f.name, f.stat().st_mtime_ns) for f in p.glob("*") if f.is_file()))


@st.cache_resource(show_spinner="Loading index and models...")
def get_retriever(index_dir, fp):
    return Retriever(Path(config.INDEX_ROOT) / index_dir, verbose=False)


@st.cache_resource
def job_manager():
    return ingest.JobManager()


@st.cache_data
def load_slides(video_id):
    p = Path(config.DATA_DIR) / video_id / "slides.json"
    if not p.exists():
        return []
    return json.loads(p.read_text()).get("slides", [])


def slide_path(video_id, slide_id):
    p = pipeline.slide_image(video_id, slide_id)
    return Path(p) if p else None


def play(ev):
    """Embedded player seeking to an evidence segment."""
    vid = pipeline.youtube_id(ev.get("video_url"))
    local = next((p for p in Path(config.LECTURES_DIR).glob(f"{ev['video_id']}.*")
                  if p.suffix.lower() in ingest.VIDEO_EXT | ingest.AUDIO_EXT), None)
    if vid:
        st.video(f"https://youtu.be/{vid}", start_time=int(ev["start"]))
    elif local:
        st.video(str(local), start_time=int(ev["start"]))
    else:
        st.info(f"No playable source for `{ev['video_id']}`. Ingest it from a URL, or "
                f"put the file in `lectures/`.")


def stamp_link(ev):
    if ev.get("video_url"):
        return f"[▶ {ev['time_label']}]({ev['video_url']})"
    return ev["time_label"]


def evidence_row(ev, show_text=True):
    c1, c2 = st.columns([1, 4])
    with c1:
        img = slide_path(ev["video_id"], ev.get("slide_id"))
        if img:
            st.image(str(img), caption=f"slide {ev['slide_id']}")
        else:
            st.markdown(f"### [{ev['n']}]")
    with c2:
        icon = ROLE_ICON.get(ev.get("role"), "")
        cited = " · ✅ cited" if ev.get("cited") else ""
        slide = f" · slide {ev['slide_id']}" if ev.get("slide_id") is not None else ""
        st.markdown(f"**[{ev['n']}] {icon} {ev.get('role', '')}** · `{ev['video_id']}` · "
                    f"{stamp_link(ev)}{slide}{cited}")
        for r in ev.get("reasons", []):
            st.caption(f"• {r}")
        if show_text:
            t = ev["text"]
            st.write(t[:400] + ("..." if len(t) > 400 else ""))


def render_answer(resp):
    status = resp["status"]
    if status == "error":
        st.error(resp["explanation"])
    elif status == "insufficient_evidence":
        st.warning("**This isn't covered in your lecture.**")
        st.caption(resp["metadata"].get("insufficient_reason") or resp["explanation"])
    elif status == "answered":
        st.markdown(f"**Answer.** {resp['answer']}")
        if resp["explanation"]:
            st.markdown(resp["explanation"])
        bad = resp["metadata"].get("invalid_citations")
        if bad:
            st.caption(f"⚠ the model cited excerpts that do not exist: {bad}")


# ---------------------------------------------------------------- sidebar

st.sidebar.title("⚙️ Configuration")
available = index_dirs()
retr = None
if available:
    default_idx = next((i for i, n in enumerate(available) if n.startswith("index_slide")), 0)
    index_dir = st.sidebar.selectbox("Index", available, index=default_idx)
    retr = get_retriever(index_dir, fingerprint(index_dir))
    videos = retr.video_ids
    lecture_filter = st.sidebar.multiselect(
        "Lectures to search", videos, default=[],
        help="Empty = search every indexed lecture")
else:
    st.sidebar.warning("No index yet. Use the **Ingest** tab to add a lecture.")
    index_dir, videos, lecture_filter = None, [], []

st.sidebar.subheader("Retrieval")
method = st.sidebar.radio("Method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
rerank = st.sidebar.checkbox("Cross-encoder rerank", value=method != "dense",
                             help="Hybrid and LEAP use it by default. If the model is "
                                  "unavailable the query still runs, without reranking.")
reranker = RERANKERS[st.sidebar.selectbox("Reranker model", list(RERANKERS),
                                          disabled=not rerank)]
k = st.sidebar.slider("Max evidence segments (k)", 1, 10, config.TOP_K)
budget = st.sidebar.slider("Context budget (words)", 200, 2000, config.CONTEXT_WORD_BUDGET, 100)

st.sidebar.subheader("Answer")
backends = ["auto", "openai", "groq", "ollama"]
backend = st.sidebar.radio("Backend", backends, index=backends.index(config.LLM_BACKEND)
                           if config.LLM_BACKEND in backends else 0,
                           help="auto = configured endpoint, then Groq, then local Ollama")
model = st.sidebar.text_input("Model", llm.DEFAULT_MODELS.get(backend, "") or "")
detail = st.sidebar.select_slider("Length", list(llm.DETAIL_PROMPTS), value="normal")

st.sidebar.divider()
if st.sidebar.button("🔄 Reload index"):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()
if retr:
    st.sidebar.caption(f"**{retr.meta['n_chunks']}** chunks · "
                       f"{retr.meta['embed_model'].split('/')[-1]}")
    for v in videos:
        st.sidebar.caption(f"• {v} ({len(retr.video_order[v])})")


def query(question, meth, language="English", r=None):
    return pipeline.answer_question(
        r or retr, question, method=meth, k=k, video_ids=lecture_filter or None,
        backend=backend, model=model or None, detail=detail, language=language,
        word_budget=budget, reranker_model=reranker,
        rerank=None if (rerank or meth == "dense") else False)


# ---------------------------------------------------------------- header

st.title("🎓 LEAP-RAG")
st.caption("Lecture Evidence-Aware Path Retrieval · answers grounded in the lecture, "
           "built from a coherent path of evidence, with the slide and the exact "
           "moment it came from.")

tab_study, tab_ask, tab_cmp, tab_lec, tab_ing, tab_sys = st.tabs(
    ["📖 Study", "🔍 Ask", "⚖️ Compare", "📚 Lectures", "➕ Ingest", "🛠️ System"])


# ================================================================ STUDY

def study_item(x, n, key):
    """One learn-first / comes-next entry, with a button to study it next."""
    when = (f"[▶ {x['time_label']}]({x['video_url']})" if x.get("video_url") else f"▶ {x['time_label']}")
    c1, c2 = st.columns([5, 1])
    c1.markdown(f"**{n}. {x['title']}** · {when}")
    if c2.button("Study this →", key=key):
        st.session_state["study_next"] = x["title"]
        st.rerun()
    with st.expander("What the lecturer says here"):
        if x.get("slide_image"):
            st.image(x["slide_image"], width=260)
        st.write(x["text"])


with tab_study:
    if not retr:
        st.info("Ingest a lecture first (➕ Ingest tab).")
    else:
        st.caption("Learn one concept from the lecture: the lecturer's own explanation, "
                   "what to learn first, and what comes next - all with timestamps.")
        auto = False
        if "study_next" in st.session_state:          # a "Study this" button was pressed
            st.session_state["q_study"] = st.session_state.pop("study_next")
            auto = True
        sq = st.text_input("What do you want to learn?", key="q_study",
                           placeholder="e.g. What is 2NF?  /  Explain circular wait")
        go_s = st.button("Study", type="primary", key="study_btn")
        if (go_s or auto) and sq.strip():
            with st.spinner("Finding where the lecturer teaches this..."):
                st.session_state["study_result"] = study.study(
                    retr, sq, video_ids=lecture_filter or None, reranker_model=reranker,
                    backend=backend, model=model or None, rerank=rerank)
        # kept in the session so the "Study this" buttons still exist on the next run
        r = st.session_state.get("study_result")
        if r:
            if r["status"] == "not_covered":
                st.warning("This doesn't seem to be taught in the indexed lectures.")
                if r.get("closest"):
                    st.caption("Closest parts of the lecture:")
                    for c in r["closest"]:
                        st.caption(f"▶ {c['time_label']} · {c['text'][:160]}...")
            else:
                p = r["passage"]
                when = f"[▶ {p['time_label']}]({p['video_url']})" if p["video_url"] else f"▶ {p['time_label']}"
                st.subheader("📖 The lecturer's explanation")
                st.markdown(f"`{p['video_id']}` · {when}"
                            + (f" · slides {', '.join(map(str, p['slide_ids'][:6]))}" if p["slide_ids"] else ""))
                left, right = st.columns([3, 2])
                with left:
                    st.write(p["text"])
                with right:
                    play(p)
                    if p.get("slide_image"):
                        st.image(p["slide_image"], caption="slide at the start of the explanation")
                if r["summary"]:
                    st.subheader("✍️ Key points")
                    st.markdown("\n".join(f"- {s}" for s in r["summary"]))
                elif r["metadata"].get("llm_error"):
                    st.caption(f"(AI summary unavailable: {r['metadata']['llm_error'][:120]})")
                if r["learn_first"]:
                    st.subheader("🧱 Learn these first")
                    for i, x in enumerate(r["learn_first"], 1):
                        study_item(x, i, f"lf_{i}_{x['chunk_id']}")
                if r["comes_next"]:
                    st.subheader("➡️ Comes next in the lecture")
                    for i, x in enumerate(r["comes_next"], 1):
                        study_item(x, i, f"cn_{i}_{x['chunk_id']}")
                st.download_button("⬇ Save this study page (JSON)",
                                   json.dumps(r, indent=2, ensure_ascii=False),
                                   "study.json", "application/json", on_click="ignore")


# ================================================================ ASK

with tab_ask:
    if not retr:
        st.info("Ingest a lecture first (➕ Ingest tab).")
    else:
        c1, c2 = st.columns([3, 1])
        question = c1.text_input("Your question", key="q_ask",
                                 placeholder="e.g. explain circular wait with an example")
        language = c2.selectbox("Answer in", list(llm.LANGUAGES), key="lang_ask")
        if language != "English" and "multi" not in index_dir:
            st.info("This index is English-only: the answer will be translated, but a "
                    "question written in another language will retrieve poorly. Build "
                    "`stage3_index.py --chunking slide --embed multi` for cross-lingual search.")
        a1, a2 = st.columns([1, 4])
        go = a1.button("Ask", type="primary", key="ask_btn")
        compare_norag = a2.checkbox("Also show the no-retrieval answer",
                                    help="Same model with no lecture context")

        allow_general = st.checkbox("If the lecture doesn't cover it, also give a general answer "
                                    "(clearly marked as not from the lecture)", value=True)
        if go and question.strip() and assistant.is_overview_question(question):
            with st.spinner("Reading the whole lecture..."):
                out = assistant.respond(retr, question, video_ids=lecture_filter or None,
                                        backend=backend, model=model or None, language=language)
            if out["kind"] == "overview":
                for o in out["overviews"]:
                    st.subheader(f"📚 What `{o['video_id']}` covers ({o['length']})")
                    st.write(o["summary"])
                    st.markdown("\n".join(
                        f"- **{t['title']}** · " + (f"[▶ {t['time_label']}]({t['video_url']})"
                                                    if t["video_url"] else f"▶ {t['time_label']}")
                        for t in o["topics"]))
                st.caption("Use the 📖 Study tab to learn any of these topics in detail.")
                go = False
        if go and question.strip():
            with st.spinner("Retrieving evidence and answering..."):
                resp = query(question, method, language)
            if resp["status"] == "insufficient_evidence" and allow_general:
                with st.spinner("Not in the lecture - preparing a general answer..."):
                    try:
                        resp["general_answer"] = assistant.general_answer(
                            question, backend, model or None, language=language)
                    except Exception as e:
                        resp["general_answer_error"] = str(e)
            st.session_state.setdefault("history", []).insert(0, resp)
            md = resp["metadata"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval", f"{md.get('retrieval_ms') or 0:.0f} ms")
            m2.metric("Evidence path" if method == "leap" else "Evidence",
                      f"{md.get('path_ms') or 0:.0f} ms" if method == "leap"
                      else len(resp["evidence"]))
            m3.metric("Generation", f"{md.get('generation_s') or 0:.1f} s")
            m4.metric("Segments used", len(resp["evidence"]))
            if md.get("rerank_requested") and not md.get("rerank_applied"):
                st.caption(f"⚠ reranking skipped: {md.get('rerank_error')}")

            left, right = st.columns([3, 2])
            with left:
                st.subheader("Answer")
                render_answer(resp)
                if resp.get("general_answer"):
                    st.info("**🌐 General answer - NOT from your lecture** (from the AI model's own "
                            "knowledge; check it in your textbook):\n\n" + resp["general_answer"])
                if resp["status"] == "answered":
                    notes = (f"# {question}\n\n{resp['answer']}\n\n{resp['explanation']}\n\n"
                             "## Sources\n" + "\n".join(
                                 f"- [{e['n']}] {e['video_id']} {e['time_label']}"
                                 + (f" {e['video_url']}" if e["video_url"] else "")
                                 for e in resp["evidence"]))
                    st.download_button("⬇ Save as notes", notes, "revision_note.md",
                                       "text/markdown", on_click="ignore")
                st.download_button("⬇ Full response (JSON)",
                                   json.dumps(resp, indent=2, ensure_ascii=False),
                                   "response.json", "application/json", on_click="ignore")
            with right:
                if resp["evidence"]:
                    focus = next((e for e in resp["evidence"] if e.get("role") == "core"),
                                 resp["evidence"][0])
                    st.subheader("Watch it")
                    play(focus)
                    st.caption(f"{focus['video_id']} · from {focus['time_label']}")

            if compare_norag:
                st.divider()
                st.subheader("Without retrieval")
                with st.spinner("Asking the same model with no context..."):
                    try:
                        st.warning(llm.raw_answer(question, backend=backend,
                                                  model=model or None, language=language))
                    except Exception as e:
                        st.error(str(e))

            if resp["evidence"]:
                st.divider()
                st.subheader("Evidence path" if method == "leap" else "Retrieved evidence")
                if method == "leap":
                    st.caption("Segments in the order the lecture taught them. Each one "
                               "says why it was selected.")
                for ev in resp["evidence"]:
                    evidence_row(ev)

            path = resp.get("evidence_path")
            if path:
                with st.expander("🧭 Evidence path inspector"):
                    st.json({"stats": path["stats"], "relevance_source": path["relevance_source"],
                             "rejected": path["rejected"], "edges": path["edges"]})
                    st.caption("Scores of each selected step (relevance, concept link, "
                               "temporal continuity, redundancy penalty):")
                    st.dataframe([{"step": i + 1, "chunk": s["chunk_id"], "role": s["role"],
                                   "picked": s["pick_order"], **s["components"],
                                   "g": s["marginal_score"]}
                                  for i, s in enumerate(path["steps"])])
            with st.expander("🔬 Exactly what the LLM saw"):
                st.code(resp["context"], language="text")

        if st.session_state.get("history"):
            with st.expander(f"🕘 This session ({len(st.session_state['history'])})"):
                for item in st.session_state["history"][:10]:
                    st.markdown(f"**{item['question']}** · {item['metadata']['method']} · "
                                f"{item['status']}")
                    st.caption((item["answer"] or "")[:220])


# ================================================================ COMPARE

with tab_cmp:
    st.subheader("One question, two methods")
    st.caption("Same corpus, embedding model, LLM and context budget - only the "
               "method changes. Note where the evidence differs.")
    if not retr:
        st.info("Ingest a lecture first.")
    else:
        cq = st.text_input("Question", key="q_cmp")
        cA, cB = st.columns(2)
        mA = cA.selectbox("Method A", list(METHOD_LABELS), index=1, format_func=METHOD_LABELS.get)
        mB = cB.selectbox("Method B", list(METHOD_LABELS), index=0, format_func=METHOD_LABELS.get)
        iA = cA.selectbox("Index A", available, index=available.index(index_dir), key="iA")
        iB = cB.selectbox("Index B", available, index=available.index(index_dir), key="iB")
        if st.button("Compare", type="primary", key="cmp_btn") and cq.strip():
            out = []
            for meth, idx in ((mA, iA), (mB, iB)):
                with st.spinner(f"Running {METHOD_LABELS[meth]}..."):
                    out.append((meth, idx, query(cq, meth, r=get_retriever(idx, fingerprint(idx)))))
            for col, (meth, idx, resp) in zip(st.columns(2), out):
                with col:
                    st.markdown(f"### {METHOD_LABELS[meth]}\n`{idx}`")
                    md = resp["metadata"]
                    st.caption(f"retrieval {md.get('retrieval_ms') or 0:.0f} ms · generation "
                               f"{md.get('generation_s') or 0:.1f} s · "
                               f"{md['context_words']} context words")
                    render_answer(resp)
                    st.markdown("**Evidence**")
                    for ev in resp["evidence"]:
                        st.caption(f"[{ev['n']}] {ROLE_ICON.get(ev['role'], '')} "
                                   f"{ev['time_label']} · slide {ev.get('slide_id')} · {ev['role']}")
            ids = [{e["chunk_id"] for e in r["evidence"]} for _, _, r in out]
            st.info(f"Shared segments: {len(ids[0] & ids[1])} · only A: "
                    f"{len(ids[0] - ids[1])} · only B: {len(ids[1] - ids[0])}")


# ================================================================ LECTURES

with tab_lec:
    if not retr:
        st.info("Ingest a lecture first.")
    else:
        vid = st.selectbox("Lecture", videos, key="lec_pick")
        slides = load_slides(vid)
        vchunks = [retr.chunks[i] for i in retr.video_order[vid]]
        m1, m2, m3 = st.columns(3)
        m1.metric("Slides detected", len(slides))
        m2.metric("Chunks", len(vchunks))
        m3.metric("Length", llm.fmt(max(c["end"] for c in vchunks)))

        sub1, sub2, sub3, sub4 = st.tabs(["Slides", "Transcript", "Question generator",
                                          "Revision notes"])
        with sub1:
            if not slides:
                st.info("No slides for this lecture (audio-only, or stage2 not run).")
            for i in range(0, len(slides), 4):
                for col, sl in zip(st.columns(4), slides[i:i + 4]):
                    with col:
                        p = slide_path(vid, sl["slide_id"])
                        if p:
                            st.image(str(p))
                        st.caption(f"#{sl['slide_id']} · {llm.fmt(sl['t_start'])} "
                                   f"({sl.get('duration', 0):.0f}s)")
        with sub2:
            needle = st.text_input("Find in transcript", key="tsearch")
            for c in vchunks:
                if needle and needle.lower() not in c["text"].lower():
                    continue
                with st.expander(f"{llm.fmt(c['start'])} – {llm.fmt(c['end'])} · "
                                 f"slide {c.get('slide_id')}"):
                    cc1, cc2 = st.columns([1, 3])
                    p = slide_path(vid, c.get("slide_id"))
                    if p:
                        cc1.image(str(p))
                    cc2.write(c["text"])
        with sub3:
            st.caption("Drafts questions from real chunks with the gold timestamps filled "
                       "in. You still edit and verify every one.")
            n_q = st.slider("How many", 5, 30, 10)
            if st.button("Draft questions"):
                picks = random.sample(vchunks, min(n_q, len(vchunks)))
                drafted, bar = [], st.progress(0.0)
                for i, c in enumerate(picks):
                    try:
                        q = llm.complete(
                            "You write exam questions.",
                            f"Lecture excerpt:\n{c['text'][:900]}\n\nWrite ONE exam-style "
                            f"question a student could ask that this excerpt answers. "
                            f"Output only the question.", backend, model or None, 120)
                    except Exception as e:
                        st.error(str(e))
                        break
                    drafted.append({"id": f"q{i + 1:03d}", "question": q.strip(),
                                    "type": "factual", "video_id": vid,
                                    "gold_start": c["start"], "gold_end": c["end"],
                                    "reference_answer": ""})
                    bar.progress((i + 1) / len(picks))
                if drafted:
                    st.session_state["drafted"] = drafted
            if st.session_state.get("drafted"):
                st.json(st.session_state["drafted"][:3])
                st.download_button("⬇ questions.json seed", json.dumps(
                    {"questions": st.session_state["drafted"]}, indent=2, ensure_ascii=False),
                    "questions.json", "application/json", on_click="ignore")
                st.warning("Add ~20% 'absent' questions by hand - ones genuinely NOT in "
                           "the lectures - to measure honest refusal.")
        with sub4:
            nc1, nc2 = st.columns(2)
            note_lang = nc1.selectbox("Notes language", list(llm.LANGUAGES), key="note_lang")
            if nc2.button("Generate notes", type="primary"):
                import stage11_notes
                with st.spinner("Reading the lecture section by section..."):
                    try:
                        st.session_state["notes"] = stage11_notes.make_notes(
                            retr, vid, backend, model or None, note_lang, verbose=False)
                    except (Exception, SystemExit) as e:
                        st.error(str(e))
            if st.session_state.get("notes"):
                st.download_button("⬇ Download notes", st.session_state["notes"],
                                   f"{vid}_notes.md", "text/markdown", on_click="ignore")
                st.markdown(st.session_state["notes"])


# ================================================================ INGEST

with tab_ing:
    st.subheader("Add a lecture")
    st.caption("Runs in the background - you can keep asking questions. Transcripts and "
               "slides are cached, so re-ingesting only redoes missing work. Only process "
               "media you are allowed to use.")
    src_kind = st.radio("Source", ["YouTube / web URL", "Upload a file"], horizontal=True)
    url = upload = None
    if src_kind.startswith("YouTube"):
        url = st.text_input("URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        upload = st.file_uploader("Video or audio file", type=sorted(
            e.lstrip(".") for e in ingest.VIDEO_EXT | ingest.AUDIO_EXT))
    o1, o2, o3 = st.columns(3)
    name = o1.text_input("Short name (optional)", placeholder="os_lec01")
    transcript = o2.selectbox("Transcript", ["auto", "captions", "whisper"],
                              help="auto = published captions if available, else Whisper")
    whisper_model = o3.selectbox("Whisper model", ["tiny", "base", "small", "medium"],
                                 index=["tiny", "base", "small", "medium"].index(
                                     config.WHISPER_MODEL) if config.WHISPER_MODEL in
                                 ("tiny", "base", "small", "medium") else 2)
    p1, p2, p3, p4 = st.columns(4)
    engine = p1.selectbox("Whisper engine", ["local", "groq"])
    do_slides = p2.checkbox("Detect slides (SSIM)", value=True)
    thr = p3.number_input("SSIM threshold", 0.5, 0.99, config.SSIM_THRESHOLD, 0.01)
    chunking = p4.selectbox("Index", ["slide", "fixed"])
    embed_key = (retr.meta.get("embed_key") if retr else None) or config.EMBED_KEY
    st.caption(f"The index is rebuilt with embedding model key `{embed_key}`.")

    if st.button("Process lecture", type="primary"):
        try:
            if upload is not None:
                config.LECTURES_DIR.mkdir(parents=True, exist_ok=True)
                stem = ingest.slugify(name or Path(upload.name).stem)
                dest = config.LECTURES_DIR / f"{stem}{Path(upload.name).suffix.lower()}"
                dest.write_bytes(upload.getbuffer())
                kwargs = {"file": dest, "name": stem}
            elif url:
                kwargs = {"url": url, "name": name or None}
            else:
                raise ingest.IngestError("enter a URL or choose a file")
            ingest.validate_source(kwargs.get("url"), kwargs.get("file"))
            job_manager().start(transcript=transcript, whisper_model=whisper_model,
                                engine=engine, slides=do_slides, chunking=chunking,
                                embed_key=embed_key, ssim_threshold=thr, **kwargs)
            st.success("Started. Progress appears below.")
        except ingest.IngestError as e:
            st.error(str(e))

    @st.fragment(run_every=3)
    def jobs_panel():
        jobs = job_manager().all()
        if not jobs:
            st.caption("No ingestion jobs in this session.")
            return
        for j in sorted(jobs, key=lambda j: -j["started"]):
            label = j["args"].get("url") or j["args"].get("file")
            icon = {"running": "⏳", "done": "✅", "failed": "❌"}[j["state"]]
            with st.expander(f"{icon} {label}", expanded=j["state"] == "running"):
                for e in j["log"]:
                    st.caption(f"{e['time']} · {e['step']} · {e['message']}")
                if j["error"]:
                    st.error(j["error"])
                if j["state"] == "done":
                    st.success("Ready - press 🔄 Reload index in the sidebar.")

    jobs_panel()


# ================================================================ SYSTEM

with tab_sys:
    st.subheader("What is actually running")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("""
**Pipeline**

1. Whisper (or published captions) → timestamped transcript
2. SSIM frame comparison → slide boundaries
3. Slide-aware chunking (slide + what was said over it)
4. Embeddings → FAISS, plus a BM25 index
5. Dense + BM25 fused with RRF `1/(60+rank)`
6. Cross-encoder rerank of the candidates
7. **LEAP-RAG evidence path**: relevance + conceptual links + temporal
   order − redundancy, then ordered as taught
8. LLM answers from the ordered evidence only, citing [n]
""")
        if retr:
            st.markdown(f"""
**Live configuration**

- Index `{index_dir}` · {retr.meta['n_chunks']} chunks · {len(videos)} lecture(s)
- Embeddings `{retr.meta['embed_model']}`
- Method `{method}` · rerank `{rerank}` · k={k} · budget {budget} words
- Backend `{backend}` · model `{model or 'default'}`
""")
    with s2:
        st.markdown("**LEAP-RAG parameters** (heuristic defaults - tune on held-out questions)")
        st.json(config.LeapConfig().as_dict())
        if retr:
            spans = [c["end"] - c["start"] for c in retr.chunks]
            words = [len(c["text"].split()) for c in retr.chunks]
            st.markdown(f"""
**Chunk statistics**: mean span `{sum(spans) / len(spans):.0f}s` · mean length
`{sum(words) / len(words):.0f}` words · with slide reference
`{sum(1 for c in retr.chunks if c.get('slide_id') is not None)}`/{len(retr.chunks)}
""")
    st.divider()
    st.caption("Slide-aware chunking follows prior work: Hemmat et al. (2025), CSICC, "
               "DOI 10.1109/CSICC65765.2025.10967455. FAISS, BM25, RRF and cross-encoder "
               "reranking are established techniques; this project's contribution under "
               "study is the evidence-path selection stage.")
