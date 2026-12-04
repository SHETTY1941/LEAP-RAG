import { useMemo, useState } from "react";
import { IconEdit, IconTrash } from "./icons.jsx";

function groupOf(updated) {
  const d = new Date(updated);
  if (isNaN(d)) return "Older";
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const day = 86400000;
  if (d >= today) return "Today";
  if (d >= today - day) return "Yesterday";
  if (d >= today - 7 * day) return "Previous 7 days";
  return "Older";
}
const ORDER = ["Today", "Yesterday", "Previous 7 days", "Older"];

export default function Sidebar({ chats, currentId, onOpen, onNew, onRename, onDelete, settings, setSettings,
                                   historyDir, onResults, resultsOpen }) {
  const [query, setQuery] = useState("");
  const [editing, setEditing] = useState(null);
  const [draft, setDraft] = useState("");
  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = {};
    for (const c of chats) {
      if (q && !(c.title || "").toLowerCase().includes(q)) continue;
      (out[groupOf(c.updated)] ||= []).push(c);
    }
    return out;
  }, [chats, query]);

  const save = (c) => { if (draft.trim()) onRename(c.id, draft.trim()); setEditing(null); };
  const set = (k, v) => setSettings({ ...settings, [k]: v });

  return (
    <aside className="sidebar" aria-label="Chats">
      <div className="brand"><img src="/logo-64.png" alt="" className="brand-logo" /> LEAP-RAG <small>study chat</small></div>
      <div className="side-actions">
        <button className="btn new-chat" onClick={onNew} title="New chat (Ctrl+K)"><IconEdit size={16} /> New chat</button>
        <input className="search" placeholder="Search chats" value={query} onChange={(e) => setQuery(e.target.value)}
               aria-label="Search chats" />
        {onResults && (
          <button className={"btn" + (resultsOpen ? " primary" : "")} onClick={onResults}>📊 Evaluation results</button>
        )}
      </div>
      <nav className="chat-list">
        {chats.length === 0 && <div className="group-label">No chats yet</div>}
        {ORDER.filter((g) => groups[g]).map((g) => (
          <div key={g}>
            <div className="group-label">{g}</div>
            {groups[g].map((c) => (
              <div key={c.id} className={"chat-item" + (c.id === currentId ? " active" : "")}>
                {editing === c.id ? (
                  <input autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} onBlur={() => save(c)}
                         onKeyDown={(e) => { if (e.key === "Enter") save(c); if (e.key === "Escape") setEditing(null); }}
                         aria-label="Chat name" />
                ) : (
                  <button className="title" onClick={() => onOpen(c.id)} title={c.title}>{c.title}</button>
                )}
                <button className="icon-btn" title="Rename" aria-label="Rename"
                        onClick={() => { setEditing(c.id); setDraft(c.title); }}><IconEdit size={14} /></button>
                <button className="icon-btn" title="Delete" aria-label="Delete"
                        onClick={() => { if (confirm(`Delete "${c.title}"?`)) onDelete(c.id); }}><IconTrash size={14} /></button>
              </div>
            ))}
          </div>
        ))}
      </nav>
      <div className="side-footer">
        <label>Theme</label>
        <div className="seg" role="group" aria-label="Theme">
          {["system", "light", "dark"].map((t) => (
            <button key={t} className={settings.theme === t ? "on" : ""} onClick={() => set("theme", t)}>
              {t[0].toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
        <label>Answer style</label>
        <div className="seg two" role="group" aria-label="Answer style">
          <button className={settings.style === "Simplified" ? "on" : ""} onClick={() => set("style", "Simplified")}
                  title="An easy explanation written from the lecture">Simplified</button>
          <button className={settings.style !== "Simplified" ? "on" : ""}
                  onClick={() => set("style", "Lecturer's words only")} title="Exactly what the lecturer said">
            Lecturer's words</button>
        </div>
        <label className="toggle">
          <input type="checkbox" checked={settings.allowGeneral} onChange={(e) => set("allowGeneral", e.target.checked)} />
          General answers when the lecture doesn't cover it
        </label>
        {historyDir && <div className="storage">Chats are saved in {historyDir}</div>}
      </div>
    </aside>
  );
}
