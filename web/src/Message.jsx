import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import { PLAIN_MEASURES, formulaMarkdown, simpleMarkdown } from "./explain.js";
import { IconCheck, IconCopy, IconEdit, IconPlay, IconRedo, IconSpeak, IconClose } from "./icons.jsx";

const ROLE = { core: "main explanation", prerequisite: "learn first", example: "example",
               supporting: "background", continuation: "continues", "comes next": "comes next" };

export function Markdown({ text }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}
        components={{ a: ({ node, ...p }) => <a {...p} target="_blank" rel="noreferrer" /> }}>
        {text || ""}
      </ReactMarkdown>
    </div>
  );
}

function plain(md) {
  return (md || "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/[*_`#>|]/g, "").replace(/\n{2,}/g, "\n");
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.value = text;
    document.body.appendChild(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}

function CopyButton({ text, label = "Copy" }) {
  const [done, setDone] = useState(false);
  return (
    <button className="icon-btn" title={label} aria-label={label}
      onClick={async () => { await copyText(text); setDone(true); setTimeout(() => setDone(false), 1400); }}>
      {done ? <IconCheck size={15} /> : <IconCopy size={15} />} {done ? "Copied" : label}
    </button>
  );
}

function ReadAloud({ text }) {
  const [on, setOn] = useState(false);
  if (!("speechSynthesis" in window)) return null;
  const toggle = () => {
    if (on) { window.speechSynthesis.cancel(); setOn(false); return; }
    const u = new SpeechSynthesisUtterance(plain(text));
    u.onend = () => setOn(false);
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
    setOn(true);
  };
  return (
    <button className="icon-btn" onClick={toggle} title="Read aloud" aria-label="Read aloud">
      <IconSpeak size={15} /> {on ? "Stop reading" : "Read aloud"}
    </button>
  );
}

function fmt(t) {
  const s = Math.max(0, Math.floor(t || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return (h ? `${h}:${String(m).padStart(2, "0")}` : String(m).padStart(2, "0")) + ":" + String(r).padStart(2, "0");
}

/** The slide and the video at a moment, inside the chat. */
export function WatchPanel({ source, lecture, onClose }) {
  const video = useRef(null);
  const [slideOk, setSlideOk] = useState(true);
  const start = Math.floor(source.start || 0);
  useEffect(() => { setSlideOk(true); }, [source]);
  useEffect(() => {
    const v = video.current;
    if (v && v.readyState >= 1) v.currentTime = start;
  }, [start]);
  const v = lecture?.video;
  return (
    <div className="watch">
      <div className="watch-head">
        <span><b>{lecture?.kind === "pdf" ? `📄 page ${Math.floor(start / 60) + 1}` : `▶ ${fmt(start)}`}</b> {source.label ? `· ${source.label}` : ""}</span>
        <button className="icon-btn" onClick={onClose} aria-label="Close"><IconClose size={16} /></button>
      </div>
      <div className="watch-grid">
        <div>
          {slideOk ? (
            <img alt={lecture?.kind === "pdf" ? `page ${Math.floor(start / 60) + 1}` : `slide at ${fmt(start)}`} src={`/api/slide/${encodeURIComponent(source.video_id)}?t=${start}`}
                 onError={() => setSlideOk(false)} />
          ) : <div className="muted">No slide image for this moment.</div>}
        </div>
        <div>
          {lecture?.kind === "pdf" && (
            <div className="muted">Page {Math.floor(start / 60) + 1} of <b>{lecture.title}</b> - shown on the left.
              Ask about anything on it.</div>
          )}
          {v?.kind === "youtube" && (
            <iframe title="lecture video" allow="autoplay; encrypted-media; picture-in-picture" allowFullScreen
                    src={`https://www.youtube.com/embed/${v.id}?start=${start}&autoplay=1`} />
          )}
          {v?.kind === "file" && (
            <video ref={video} controls autoPlay preload="metadata" src={v.url}
                   onLoadedMetadata={(e) => { e.currentTarget.currentTime = start; }} />
          )}
          {!v && lecture?.kind !== "pdf" && <div className="muted">The video isn't available on this computer - only its transcript was processed.</div>}
        </div>
      </div>
    </div>
  );
}

function Bar({ value, red }) {
  const v = Math.max(0, Math.min(1, value || 0));
  return <span className={"bar" + (red ? " red" : "")}><i style={{ width: `${v * 100}%` }} /></span>;
}

function WhyTable({ why, stats }) {
  const f = (x) => (x == null ? "-" : x.toFixed(2));
  return (
    <details className="details">
      <summary>🔍 Why these parts? - the LEAP-RAG evidence path</summary>
      <div className="inner">
        <div className="note">Each part was scored on relevance to the question, conceptual link to the other parts
          (prerequisite / example / shared concepts), closeness in the lecture's teaching order, and redundancy
          (repeated content is penalised or rejected).</div>
        <div style={{ overflowX: "auto" }}>
          <table className="why-table">
            <thead><tr><th>#</th><th>where</th><th>role</th><th>relevance</th><th>concept link</th>
              <th>teaching order</th><th>redundancy</th><th>why</th></tr></thead>
            <tbody>
              {why.map((w) => (
                <tr key={w.n}>
                  <td>{w.n}</td><td style={{ whiteSpace: "nowrap" }}>{w.time}</td><td>{ROLE[w.role] || w.role}</td>
                  <td><Bar value={w.relevance} />{f(w.relevance)}</td>
                  <td><Bar value={w.concept} />{f(w.concept)}</td>
                  <td><Bar value={w.temporal} />{f(w.temporal)}</td>
                  <td><Bar value={w.redundancy} red />{f(w.redundancy)}</td>
                  <td style={{ color: "var(--muted)" }}>{(w.reasons || []).join("; ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {stats?.pool != null && (
          <div className="note" style={{ marginTop: 8 }}>
            {stats.pool} candidate parts considered, {stats.selected} kept, {stats.rejected_redundant || 0} rejected as redundant.
          </div>
        )}
      </div>
    </details>
  );
}

const CMP_NAMES = { dense: "Dense RAG", bm25: "BM25", hybrid: "Hybrid RAG", leap: "LEAP-RAG" };
const CMP_ROWS = [
  ["relevance", "Relative relevance", "average; 1 = the best passage any method found", true, "bar"],
  ["best_relevance", "Best passage", "its strongest passage, on the same scale", true, "bar"],
  ["relevant_passages", "Relevant passages", "within 5 points of the best passage", true, "count"],
  ["coverage", "Question coverage", "key terms of the question found in the evidence", true, "pct"],
  ["redundancy", "Redundancy", "repeated content (lower is better)", false, "bar"],
  ["teaching_order", "Teaching order", "evidence follows the lecture's order", true, "bar"],
  ["connectivity", "Concept links", "consecutive passages share concepts", true, "bar"],
];

function ComparePanel({ data, onWatch }) {
  const names = ["dense", "bm25", "hybrid", "leap"].filter((n) => data.methods?.[n]);
  const val = (n, k) => data.methods[n].metrics[k];
  const best = (k, higher) => {
    const vs = names.map((n) => val(n, k)).filter((v) => v != null);
    if (!vs.length || vs.every((v) => Math.abs(v - vs[0]) < 1e-9)) return null;   // all tie: no star
    return higher ? Math.max(...vs) : Math.min(...vs);
  };
  const show = (v, kind, n) => v == null ? "–" : kind === "pct" ? `${Math.round(v * 100)}%`
    : kind === "count" ? `${v} of ${data.methods[n].metrics.passages}` : Number(v).toFixed(2);
  const lp = data.methods.leap?.metrics.learning_path;
  const dot = (r) => r == null ? "cmp-dot none" : r >= 0.5 ? "cmp-dot hi" : r >= 0.2 ? "cmp-dot mid" : "cmp-dot lo";
  return (
    <details className="details" open>
      <summary>📊 How Dense, BM25, Hybrid and LEAP-RAG handled this question</summary>
      <div className="inner">
        {data.evidence_strength && (
          <p className="note">Lecture evidence for this question: <b>{data.evidence_strength.label}</b> (best
            reranker score {data.evidence_strength.best_logit}; answers need at least {data.evidence_strength.gate}).
            {data.evidence_strength.label === "weak" ? " The lecture only touches on this question." : ""}</p>
        )}
        <div style={{ overflowX: "auto" }}>
          <table className="cmp-table">
            <thead><tr><th>Measure</th>{names.map((n) => <th key={n} className={n === "leap" ? "cmp-leap" : ""}>{CMP_NAMES[n]}</th>)}</tr></thead>
            <tbody>
              {CMP_ROWS.map(([k, label, desc, higher, kind]) => {
                const b = best(k, higher);
                return (
                  <tr key={k}>
                    <td><b>{label}</b> <span className="cmp-info" title={PLAIN_MEASURES[k]}>ⓘ</span><small>{desc}</small></td>
                    {names.map((n) => {
                      const v = val(n, k);
                      const isBest = v != null && b != null && Math.abs(v - b) < 1e-9 && names.length > 1;
                      const w = v == null ? 0 : kind === "count" ? v / Math.max(1, data.methods[n].metrics.passages) : Math.max(0, Math.min(1, v));
                      return (
                        <td key={n} className={"cmp-num " + (n === "leap" ? "cmp-leap " : "") + (isBest ? "cmp-best" : "")}>
                          <span className={"bar" + (!higher ? " red" : "")}><i style={{ width: `${w * 100}%` }} /></span>
                          {show(v, kind, n)}{isBest ? " ★" : ""}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
              <tr>
                <td><b>Passages used</b><small>number of passages and words given to the model</small></td>
                {names.map((n) => <td key={n} className={n === "leap" ? "cmp-leap" : ""}>{val(n, "passages")} · {val(n, "words")} words</td>)}
              </tr>
              <tr>
                <td><b>Learning path</b><small>what to learn first, then the main explanation</small></td>
                {names.map((n) => <td key={n} className={n === "leap" ? "cmp-leap" : ""}>
                  {n === "leap" && lp ? [lp.prerequisites && `${lp.prerequisites} learn first`, lp.main && `${lp.main} main`,
                    lp.examples && `${lp.examples} example`, lp.background && `${lp.background} background`].filter(Boolean).join(" → ") || "–" : "–"}
                </td>)}
              </tr>
            </tbody>
          </table>
        </div>
        <div className="cmp-passages">
          <div className="note">Passages each method used (colour = estimated relevance; click to watch):</div>
          {names.map((n) => (
            <div key={n} className="cmp-prow">
              <span className="cmp-pname">{CMP_NAMES[n]}</span>
              {data.methods[n].passages.map((p, i) => (
                <button key={i} className="chip cmp-chip" onClick={() => onWatch(p)}
                        title={`relevance ${p.relevance ?? "–"}${p.role ? " · " + p.role : ""}`}>
                  <span className={dot(p.relevance)} /> {p.time_label.replace(" - ", "–")}{p.role === "prerequisite" ? " · learn first" : p.role === "core" ? " · main" : ""}
                </button>
              ))}
            </div>
          ))}
        </div>
        {data.settings && <Explain data={data} names={names} />}
        <p className="note">{data.caveat}</p>
      </div>
    </details>
  );
}

function Explain({ data, names }) {
  const [tab, setTab] = useState("simple");
  const s = data.settings;
  const f = (v, n = 3) => (v == null ? "–" : Number(v).toFixed(n));
  const ex = data.methods.leap?.passages?.find((p) => p.logit != null) || data.methods[names[0]]?.passages?.[0];
  return (
    <>
      <details className="details">
        <summary>ℹ️ How is this calculated?</summary>
        <div className="inner">
          <div className="seg two" style={{ maxWidth: 320, marginBottom: 10 }}>
            <button className={tab === "simple" ? "on" : ""} onClick={() => setTab("simple")}>Simple explanation</button>
            <button className={tab === "formulas" ? "on" : ""} onClick={() => setTab("formulas")}>Formulas</button>
          </div>
          <Markdown text={tab === "simple" ? simpleMarkdown(s) : formulaMarkdown(s)} />
        </div>
      </details>
      <details className="details">
        <summary>🔢 This question's numbers</summary>
        <div className="inner">
          {ex && s.top_logit != null && (
            <p className="note">Best reranker score among all passages: s<sub>max</sub> = {f(s.top_logit, 2)}. Example: the passage at {ex.time_label} has
              s = {f(ex.logit, 2)}, so r = ({f(ex.logit, 2)} − ({f(s.top_logit, 2)} − {s.ce_span})) / {s.ce_span} = {f(ex.relevance)}.</p>
          )}
          {names.map((n) => {
            const ps = data.methods[n].passages;
            const own = { dense: ["cosine", "cos(q,d)"], bm25: ["bm25", "BM25"], hybrid: ["rrf", "RRF"] }[n];
            return (
              <div key={n} style={{ overflowX: "auto", marginBottom: 10 }}>
                <b>{CMP_NAMES[n]}</b>
                <table className="cmp-table nums">
                  <thead><tr><th>Passage</th>{own && <th>{own[1]}</th>}<th>reranker s</th><th>relative r</th>
                    {n === "leap" && <><th>role</th><th>path r</th><th>C</th><th>T</th><th>R</th><th>gain g</th></>}</tr></thead>
                  <tbody>
                    {ps.map((p, i) => (
                      <tr key={i}>
                        <td>{p.time_label}</td>
                        {own && <td>{f(p[own[0]], own[0] === "rrf" ? 4 : 3)}</td>}
                        <td>{f(p.logit, 2)}</td><td>{f(p.relevance)}</td>
                        {n === "leap" && <><td>{p.role || "–"}</td><td>{f(p.components?.r, 2)}</td><td>{f(p.components?.C, 2)}</td><td>{f(p.components?.T, 2)}</td>
                          <td>{f(p.components?.R, 2)}</td><td>{f(p.components?.g, 2)}</td></>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })}
          <p className="note">LEAP's gain g = {s.leap.w_rel}·(path r) + {s.leap.w_con}·C + {s.leap.w_tmp}·T − {s.leap.w_red}·R, where path r is the relevance
            LEAP computed when building its path (relative to its own candidates). Hybrid ranks by the reranker score s; dense by cos(q,d); BM25 by its BM25 score.</p>
        </div>
      </details>
    </>
  );
}

export function AssistantMessage({ msg, lectures, isLast, onRegenerate, streaming }) {
  const [open, setOpen] = useState(null);           // index of the source being watched
  const [cmpWatch, setCmpWatch] = useState(null);    // a passage chosen in the comparison panel
  const sources = (msg.sources || []).filter((s) => s.video_id && s.start != null);
  const lectureOf = (vid) => lectures.find((l) => l.id === vid);
  const texts = sources.filter((s) => s.text);
  const fromPdf = texts.length > 0 && texts.every((s) => lectureOf(s.video_id)?.kind === "pdf");
  useEffect(() => { if (msg.kind === "play" && sources.length && open === null) setOpen(0); }, [msg.kind]); // eslint-disable-line
  return (
    <div className="msg assistant">
      <img className="avatar" src="/logo-64.png" alt="" aria-hidden="true" />
      <div className="assistant-body">
        {streaming?.notes?.map((n, i) => <div key={i} className="note">{n}</div>)}
        {msg.context_query && <div className="note">Searched together with your previous question: “{msg.context_query}”</div>}
        {streaming && streaming.status && !streaming.text && (
          <div className="status-line"><span className="dot" /> {streaming.status}</div>
        )}
        <div className={streaming && !streaming.generalLabel ? "cursor" : ""}>
          <Markdown text={streaming ? streaming.text : msg.content} />
        </div>
        {(streaming?.generalLabel || msg.general) && (
          <div className="general">
            <div className="general-label">
              {streaming?.generalLabel || msg.general_label || "General answer - not from your lecture"}{" "}
              <small>(the AI model's own knowledge; check it in your textbook)</small>
            </div>
            <div className={streaming ? "cursor" : ""}><Markdown text={streaming ? streaming.generalText : msg.general} /></div>
          </div>
        )}
        {!streaming && sources.length > 0 && (
          <div className="chips">
            {sources.map((s, i) => (
              <button key={i} className={"chip" + (open === i ? " on" : "")} onClick={() => setOpen(open === i ? null : i)}
                title="Watch this moment here">
                {s.n ? `[${s.n}] ` : ""}{(s.time_label || "").startsWith("p") ? "📄" : "▶"} {(s.time_label || "").replace(" - ", "–")}
                {s.label ? ` · ${s.label}` : s.role && ROLE[s.role] ? ` · ${ROLE[s.role]}` : ""}
              </button>
            ))}
          </div>
        )}
        {!streaming && open !== null && sources[open] && (
          <WatchPanel source={sources[open]} lecture={lectureOf(sources[open].video_id)} onClose={() => setOpen(null)} />
        )}
        {!streaming && (
          <div className="actions">
            <CopyButton text={msg.content + (msg.general ? `\n\n${msg.general}` : "")} />
            {isLast && onRegenerate && (
              <button className="icon-btn" onClick={onRegenerate} title="Regenerate" aria-label="Regenerate">
                <IconRedo size={15} /> Regenerate
              </button>
            )}
            <ReadAloud text={msg.content} />
            {sources.length > 0 && open === null && (
              <button className="icon-btn" onClick={() => setOpen(0)} title="Watch here"><IconPlay size={14} /> Watch here</button>
            )}
          </div>
        )}
        {!streaming && msg.why?.length > 0 && <WhyTable why={msg.why} stats={msg.path_stats} />}
        {!streaming && msg.compare?.methods && (
          <ComparePanel data={msg.compare} onWatch={(p) => setCmpWatch(p)} />
        )}
        {!streaming && cmpWatch && (
          <WatchPanel source={cmpWatch} lecture={lectureOf(cmpWatch.video_id)} onClose={() => setCmpWatch(null)} />
        )}
        {!streaming && texts.length > 0 && (
          <details className="details">
            <summary>{fromPdf ? "From the document" : "What the lecturer says"}</summary>
            <div className="inner">
              {texts.map((s, i) => (
                <div key={i} className="source">
                  <b>{s.n ? `[${s.n}] ` : ""}{s.time_label}{s.label ? ` · ${s.label}` : ""}</b>
                  <Markdown text={s.text.replace("(Figures, formulas and tables on this page:)", "\n\n**Figures, formulas and tables on this page:**\n\n")} />
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    </div>
  );
}

export function UserMessage({ msg, onEdit }) {
  return (
    <div className="msg user">
      <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", maxWidth: "85%" }}>
        <div className="bubble-user">{msg.content}</div>
        <div className="actions">
          <CopyButton text={msg.content} />
          {onEdit && (
            <button className="icon-btn" onClick={onEdit} title="Edit and resend" aria-label="Edit">
              <IconEdit size={15} /> Edit
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
