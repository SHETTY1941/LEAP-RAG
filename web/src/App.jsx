import { useCallback, useEffect, useRef, useState } from "react";
import { askStream, getJSON, sendJSON } from "./api.js";
import Composer from "./Composer.jsx";
import { AssistantMessage, UserMessage } from "./Message.jsx";
import Sidebar from "./Sidebar.jsx";
import UploadDialog from "./UploadDialog.jsx";
import Results from "./Results.jsx";
import { IconMenu, IconMore, IconPlus } from "./icons.jsx";

const DEFAULTS = { theme: "system", style: "Simplified", allowGeneral: true };
const loadSettings = () => {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("leap-settings") || "{}") }; }
  catch { return DEFAULTS; }
};
const EMPTY_CHAT = { id: null, title: "New chat", lectures: [], messages: [] };

const SUGGESTIONS = [
  ["What does this lecture cover?", "topics with timestamps"],
  ["Summarize it in 5 points", "a quick revision summary"],
  ["Give me 5 exam questions from this lecture", "practise before the exam"],
  ["How does LEAP-RAG work?", "how answers are built"],
];

export default function App() {
  const [settings, setSettings] = useState(loadSettings);
  const [status, setStatus] = useState(null);
  const [lectures, setLectures] = useState([]);
  const [chats, setChats] = useState([]);
  const [chat, setChat] = useState(EMPTY_CHAT);
  const [streaming, setStreaming] = useState(null);
  const [busy, setBusy] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [sideOpen, setSideOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [toast, setToast] = useState("");
  const [view, setView] = useState(() => (window.location.hash === "#results" ? "results" : "chat"));
  useEffect(() => {
    const onHash = () => setView(window.location.hash === "#results" ? "results" : "chat");
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const showView = (v) => { window.location.hash = v === "results" ? "results" : ""; setView(v); setSideOpen(false); };
  const [error, setError] = useState("");
  const abortRef = useRef(null);
  const streamedRef = useRef("");
  const composer = useRef(null);
  const scroller = useRef(null);
  const stick = useRef(true);

  // ---- theme + settings
  useEffect(() => {
    localStorage.setItem("leap-settings", JSON.stringify(settings));
    const root = document.documentElement;
    if (settings.theme === "system") delete root.dataset.theme;
    else root.dataset.theme = settings.theme;
  }, [settings]);

  const notify = (t) => { setToast(t); setTimeout(() => setToast(""), 2200); };

  const refresh = useCallback(async () => {
    const s = await getJSON("/api/status");
    setStatus(s);
    setChats(await getJSON("/api/chats"));
    if (s.loading) {                         // models still loading: look again shortly
      await new Promise((r) => setTimeout(r, 1500));
      return refresh();
    }
    setLectures(await getJSON("/api/lectures"));
    return s;
  }, []);

  useEffect(() => {
    refresh()
      .then((s) => { if (s.lectures.length) setChat((c) => (c.id || c.lectures.length ? c : { ...c, lectures: [s.lectures[0].id] })); })
      .catch((e) => setError(`Can't reach the LEAP-RAG server: ${e.message}`));
  }, [refresh]);

  // ---- keyboard: Ctrl/Cmd+K new chat
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newChat(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // ---- keep the newest text in view while it streams (unless the student scrolled up)
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [chat.messages, streaming]);
  const onScroll = () => {
    const el = scroller.current;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
  };

  // ---- chats
  const newChat = (lecture) => {
    if (busy) return;
    if (view !== "chat") showView("chat");
    setChat({ ...EMPTY_CHAT, lectures: [lecture || lectures[0]?.id].filter(Boolean) });
    setSideOpen(false);
    setTimeout(() => composer.current?.focus(), 0);
  };

  const openChat = async (id) => {
    if (busy) return;
    if (view !== "chat") showView("chat");
    try {
      const c = await getJSON(`/api/chats/${id}`);
      setChat({ ...c, lectures: c.lectures || [] });
      setSideOpen(false);
      stick.current = true;
    } catch (e) { notify(e.message); }
  };

  const renameChat = async (id, title) => {
    await sendJSON(`/api/chats/${id}`, "PATCH", { title });
    if (chat.id === id) setChat((c) => ({ ...c, title }));
    setChats(await getJSON("/api/chats"));
  };

  const deleteChat = async (id) => {
    await fetch(`/api/chats/${id}`, { method: "DELETE" });
    if (chat.id === id) newChat();
    setChats(await getJSON("/api/chats"));
  };

  const setScope = async (value) => {
    const wanted = value ? [value] : [];
    setChat((c) => ({ ...c, lectures: wanted }));
    if (chat.id) await sendJSON(`/api/chats/${chat.id}`, "PATCH", { lectures: wanted });
  };

  // ---- asking
  const send = async (question, base) => {
    const msgs = [...(base ?? chat.messages), { role: "user", content: question }];
    setChat((c) => ({ ...c, messages: msgs }));
    setBusy(true);
    stick.current = true;
    streamedRef.current = "";
    setStreaming({ status: "Thinking…", text: "", notes: [], generalLabel: null, generalText: "" });
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      await askStream(
        { question, chat_id: chat.id, lectures: chat.lectures, style: settings.style,
          allow_general: settings.allowGeneral },
        (ev) => {
          if (ev.t === "chat") setChat((c) => ({ ...c, id: ev.chat.id, lectures: ev.chat.lectures }));
          else if (ev.t === "status") setStreaming((s) => ({ ...s, status: ev.text }));
          else if (ev.t === "note") setStreaming((s) => ({ ...s, notes: [...s.notes, ev.text] }));
          else if (ev.t === "token") { streamedRef.current += ev.text; setStreaming((s) => ({ ...s, text: s.text + ev.text })); }
          else if (ev.t === "general_start") setStreaming((s) => ({ ...s, generalLabel: ev.label }));
          else if (ev.t === "general_token") setStreaming((s) => ({ ...s, generalText: s.generalText + ev.text }));
          else if (ev.t === "done") {
            setChat((c) => ({ ...c, title: ev.chat.title, messages: [...msgs, { role: "assistant", content: ev.text, ...ev.msg }] }));
            setStreaming(null);
          }
        },
        ctrl.signal,
      );
    } catch (e) {
      const stopped = e.name === "AbortError";
      setChat((c) => ({ ...c, messages: [...msgs, { role: "assistant", kind: stopped ? "stopped" : "error",
        content: stopped ? `${streamedRef.current}\n\n*(stopped)*` : `Something went wrong: ${e.message}` }] }));
    } finally {
      setBusy(false);
      setStreaming(null);
      abortRef.current = null;
      getJSON("/api/chats").then(setChats).catch(() => {});
    }
  };

  const stop = () => abortRef.current?.abort();

  const regenerate = async () => {
    const i = chat.messages.length - 1;
    const q = chat.messages[i - 1]?.content;
    if (!q) return;
    if (chat.id) await sendJSON(`/api/chats/${chat.id}/truncate`, "POST", { keep: i - 1 });
    send(q, chat.messages.slice(0, i - 1));
  };

  const editQuestion = async (i) => {
    if (busy) return;
    const text = chat.messages[i].content;
    if (chat.id) await sendJSON(`/api/chats/${chat.id}/truncate`, "POST", { keep: i });
    setChat((c) => ({ ...c, messages: c.messages.slice(0, i) }));
    composer.current?.setText(text);
  };

  // ---- render
  const ready = status?.ready;
  const hero = view === "chat" && ready && chat.messages.length === 0 && !streaming;
  const scopeValue = chat.lectures?.length === 1 ? chat.lectures[0] : "";
  const scopeTitle = lectures.find((l) => l.id === scopeValue)?.title;
  const lastAssistant = chat.messages.length - 1;

  const composerEl = (
    <Composer ref={composer} onSend={(q) => send(q)} onStop={stop} busy={busy} disabled={!ready}
              onAttach={() => setUploadOpen(true)} centered={hero}
              placeholder={scopeTitle ? `Ask anything about ${scopeTitle}…` : undefined} />
  );

  return (
    <div className={"app" + (sideOpen ? " side-open" : "")}>
      <Sidebar chats={chats} currentId={chat.id} onOpen={openChat} onNew={() => newChat()} onRename={renameChat}
               onDelete={deleteChat} settings={settings} setSettings={setSettings} historyDir={status?.history_dir}
               onResults={() => showView(view === "results" ? "chat" : "results")} resultsOpen={view === "results"} />
      <main className="main">
        <header className="header">
          <button className="icon-btn hamburger" onClick={() => setSideOpen(!sideOpen)} aria-label="Chats"><IconMenu /></button>
          {ready && (
            <select className="lecture-select" value={scopeValue} onChange={(e) => setScope(e.target.value)}
                    aria-label="This chat is about" disabled={busy}>
              {lectures.map((l) => <option key={l.id} value={l.id}>{l.kind === "pdf" ? "📄" : "📚"} {l.title} ({l.length})</option>)}
              <option value="">📚 All lectures</option>
            </select>
          )}
          <span className="spacer" />
          <button className="btn small ghost" onClick={() => setUploadOpen(true)}><IconPlus size={15} /> Add lecture</button>
          <div className="menu">
            <button className="icon-btn" onClick={() => setMenuOpen(!menuOpen)} aria-label="More"><IconMore /></button>
            {menuOpen && (
              <div className="menu-pop" onClick={() => setMenuOpen(false)}>
                {chat.id ? (
                  <>
                    <a href={`/api/chats/${chat.id}/export?fmt=pdf`} download>Download this chat (PDF)</a>
                    <a href={`/api/chats/${chat.id}/export?fmt=md`} download>Download this chat (Markdown)</a>
                  </>
                ) : <button disabled>Ask something to download this chat</button>}
                <a href="/api/export.zip" download>Download all chats (ZIP)</a>
                <button onClick={() => newChat()}>New chat (Ctrl+K)</button>
              </div>
            )}
          </div>
        </header>

        <div className="scroll" ref={scroller} onScroll={onScroll}>
          {view === "results" && <Results onBack={() => showView("chat")} />}
          {view === "chat" && error && <div className="empty"><div><h1>Not connected</h1><p>{error}</p></div></div>}
          {view === "chat" && !error && (!status || status.loading) && (
            <div className="empty">
              <div>
                <div className="status-line" style={{ justifyContent: "center" }}><span className="dot" /> Loading your lectures…</div>
                <p>The first start loads the search models - about 20 to 60 seconds.</p>
              </div>
            </div>
          )}
          {view === "chat" && !error && status && !status.loading && !ready && (
            <div className="empty">
              <div>
                <h1>Add your first lecture</h1>
                <p>Upload a lecture video. It is transcribed, its slides are found, and then you can ask anything about it.</p>
                <button className="btn primary" onClick={() => setUploadOpen(true)}><IconPlus size={16} /> Add a lecture</button>
              </div>
            </div>
          )}
          {hero && (
            <div className="empty hero">
              <div className="hero-inner">
                <img src="/logo-192.png" alt="LEAP-RAG" className="hero-logo" />
                <h1>What do you want to learn?</h1>
                <p>Ask anything about <b>{scopeTitle || "your lectures"}</b>. Every answer links to the moment in the lecture it comes from.</p>
                {composerEl}
                <div className="suggestions">
                  {SUGGESTIONS.map(([q, sub]) => (
                    <button key={q} className="suggestion" onClick={() => send(q)}>{q}<small>{sub}</small></button>
                  ))}
                </div>
              </div>
            </div>
          )}
          {view === "chat" && ready && (chat.messages.length > 0 || streaming) && (
            <div className="column">
              <div className="messages">
                {scopeTitle && <div className="note" style={{ textAlign: "center" }}>📚 Chatting about <b>{scopeTitle}</b></div>}
                {chat.messages.map((m, i) => m.role === "user"
                  ? <UserMessage key={i} msg={m} onEdit={!busy ? () => editQuestion(i) : null} />
                  : <AssistantMessage key={i} msg={m} lectures={lectures}
                                      isLast={i === lastAssistant && !busy} onRegenerate={regenerate} />)}
                {streaming && <AssistantMessage msg={{}} lectures={lectures} streaming={streaming} />}
              </div>
            </div>
          )}
        </div>

        {view === "chat" && !hero && composerEl}
      </main>

      {uploadOpen && (
        <UploadDialog onClose={() => { setUploadOpen(false); refresh(); }}
                      onReady={async (lec) => { await refresh(); setUploadOpen(false); newChat(lec); notify("Lecture ready - ask away!"); }} />
      )}
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
