import { useEffect, useMemo, useState } from "react";
import { getJSON } from "./api.js";
import { Markdown } from "./Message.jsx";

const NAMES = { dense: "Dense RAG", hybrid: "Hybrid RAG", leap: "LEAP-RAG" };
const nice = (s) => NAMES[s] || s.replace("+rerank", " + reranker").replace("bm25", "BM25")
  .replace(/^dense/, "Dense").replace(/^hybrid/, "Hybrid");

// label, higher is better?, short explanation
const METRICS = [
  ["precision", true, "Precision@k", "share of retrieved passages that are relevant"],
  ["recall", true, "Recall@k", "share of the needed passages that were found"],
  ["mrr", true, "MRR", "how early the first relevant passage appears"],
  ["ndcg", true, "nDCG@k", "ranking quality of the retrieved passages"],
  ["evidence_coverage", true, "Evidence coverage", "share of the needed lecture parts covered"],
  ["citation_precision", true, "Citation precision", "share of cited passages that are relevant"],
  ["correct_refusal_rate", true, "Correct refusals", "questions the lecture does not cover, honestly declined"],
  ["faithfulness", true, "Faithfulness", "answer supported by the evidence (judge)"],
  ["answer_relevance", true, "Answer relevance", "answer addresses the question (judge)"],
  ["correctness", true, "Correctness", "agrees with the reference answer (judge)"],
  ["completeness", true, "Completeness", "covers the reference answer (judge)"],
  ["temporal_coherence", true, "Teaching order", "evidence follows the lecture's order (LEAP: by design)"],
  ["redundancy", false, "Redundancy", "repeated passages (lower is better)"],
  ["path_length", null, "Passages used", "average number of passages given to the model"],
];
const CARD_KEYS = ["precision", "mrr", "recall", "evidence_coverage", "citation_precision", "correct_refusal_rate"];

const f3 = (v) => (v == null || v === "" ? "–" : Number(v).toFixed(3));
const order = (systems) => [...systems].sort((a, b) => {
  const rank = (s) => (s === "dense" ? 0 : s === "hybrid" ? 1 : s === "leap" ? 3 : 2);
  return rank(a) - rank(b) || a.localeCompare(b);
});

function sigRow(sig, metric, a = "leap", b = "hybrid") {
  return sig.find((r) => r.metric === metric && r.a === a && r.b === b);
}

function Card({ k, label, desc, summary, sig }) {
  const leap = summary.leap?.[k], hyb = summary.hybrid?.[k];
  if (leap == null) return null;
  const diff = hyb == null ? null : leap - hyb;
  const row = sigRow(sig, k);
  const sigText = row ? (String(row.ci_excludes_zero) === "True" ? "significant" : "not significant") : null;
  const cls = diff == null || Math.abs(diff) < 0.0005 ? "eq" : diff > 0 ? "up" : "down";
  return (
    <div className="r-card" title={desc}>
      <div className="r-card-label">{label}</div>
      <div className="r-card-value">{f3(leap)}</div>
      <div className="r-card-sub">
        {hyb != null && <>hybrid {f3(hyb)} <span className={"r-delta " + cls}>
          {cls === "eq" ? "= same" : `${diff > 0 ? "▲ +" : "▼ "}${diff.toFixed(3)}`}</span></>}
      </div>
      {sigText && <div className={"r-badge " + (sigText === "significant" ? "yes" : "")}>{sigText}</div>}
    </div>
  );
}

function Bars({ summary, systems }) {
  const rows = METRICS.filter(([k]) => systems.some((s) => summary[s]?.[k] != null));
  const maxLen = Math.max(1, ...systems.map((s) => summary[s]?.path_length || 0));
  return (
    <div className="r-bars">
      {rows.map(([k, better, label, desc]) => (
        <div key={k} className="r-bar-group">
          <div className="r-bar-title">{label} <small>{desc}</small></div>
          {systems.map((s) => {
            const v = summary[s]?.[k];
            const w = v == null ? 0 : k === "path_length" ? v / maxLen : Math.max(0, Math.min(1, v));
            return (
              <div key={s} className="r-bar-row">
                <span className="r-bar-name">{nice(s)}</span>
                <span className="r-bar-track"><i className={"sys-" + s.replace(/\W/g, "")} style={{ width: `${w * 100}%` }} /></span>
                <span className="r-bar-val">{v == null ? "–" : k === "path_length" ? Number(v).toFixed(2) : f3(v)}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

function HeadToHead({ p }) {
  const n = p.n || 1;
  const seg = (v) => `${(100 * v) / n}%`;
  return (
    <div className="r-h2h">
      <div className="r-h2h-bar">
        {p.wins > 0 && <i className="sys-leap" style={{ width: seg(p.wins) }}>{p.wins}</i>}
        {p.ties > 0 && <i className="tie" style={{ width: seg(p.ties) }}>{p.ties}</i>}
        {p.losses > 0 && <i className="sys-hybrid" style={{ width: seg(p.losses) }}>{p.losses}</i>}
      </div>
      <div className="r-h2h-legend">
        <span><b className="dot sys-leap" /> {nice(p.a)} preferred: {p.wins}</span>
        <span><b className="dot tie" /> tie: {p.ties}</span>
        <span><b className="dot sys-hybrid" /> {nice(p.b)} preferred: {p.losses}</span>
        <span>sign test p = {p.sign_test_p}</span>
      </div>
      <p className="note">Blind judge ({p.judge_model}) over {p.n} questions; every pair was judged in both
        orders, and a pair whose verdict changed with the order counts as a tie (this cancels position bias).
        A difference is supported only when p &lt; 0.05.</p>
    </div>
  );
}

function Mark({ s, type }) {
  if (!s) return <span className="r-mark none">–</span>;
  if (type === "absent") return s.correct_refusal === true ? <span className="r-mark ok">✓ declined</span>
    : s.correct_refusal === false ? <span className="r-mark bad">✗ answered</span> : <span className="r-mark none">–</span>;
  if (s.status === "insufficient_evidence") return <span className="r-mark bad">✗ declined</span>;
  if (s.status === "error") return <span className="r-mark none">failed</span>;
  const found = s.hit === true || (s.recall != null && Number(s.recall) > 0);
  return found ? <span className="r-mark ok">✓ {s.recall != null && Number(s.recall) < 1 ? `${Math.round(s.recall * 100)}%` : "found"}</span>
    : <span className="r-mark bad">✗ missed</span>;
}

function Questions({ questions, systems, pairwise }) {
  const [open, setOpen] = useState(null);
  const [type, setType] = useState("all");
  const verdict = {};
  for (const p of pairwise) for (const q of p.questions || []) verdict[q.id] = q.result;
  const shown = questions.filter((q) => type === "all" || q.type === type);
  return (
    <>
      <div className="r-filter">
        {["all", "factual", "multihop", "absent"].map((t) => (
          <button key={t} className={"btn small" + (type === t ? " primary" : "")} onClick={() => setType(t)}>
            {t === "multihop" ? "multi-hop" : t === "absent" ? "not in lecture" : t}
          </button>
        ))}
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="r-table">
          <thead><tr><th>Question</th><th>Type</th>{systems.map((s) => <th key={s}>{nice(s)}</th>)}
            {pairwise.length > 0 && <th>Judge</th>}</tr></thead>
          <tbody>
            {shown.map((q) => (
              <>
                <tr key={q.id} className="r-q" onClick={() => setOpen(open === q.id ? null : q.id)}>
                  <td>{open === q.id ? "▾" : "▸"} {q.question}</td>
                  <td>{q.type}</td>
                  {systems.map((s) => <td key={s}><Mark s={q.systems[s]} type={q.type} /></td>)}
                  {pairwise.length > 0 && <td>{verdict[q.id] ? (verdict[q.id] === "tie" ? "tie" : nice(verdict[q.id])) : "–"}</td>}
                </tr>
                {open === q.id && (
                  <tr key={q.id + "-a"}><td colSpan={systems.length + 3}>
                    <div className="r-answers">
                      {systems.map((s) => (
                        <div key={s}><h4>{nice(s)}</h4>
                          {q.systems[s]?.answer ? <Markdown text={q.systems[s].answer} />
                            : <p className="note">{q.systems[s]?.status === "insufficient_evidence" ? "Declined: not enough evidence in the lecture." : "No answer saved (retrieval-only run)."}</p>}
                        </div>
                      ))}
                    </div>
                  </td></tr>
                )}
              </>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export default function Results({ onBack }) {
  const [runs, setRuns] = useState(null);
  const [name, setName] = useState("");
  const [run, setRun] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getJSON("/api/results").then((r) => {
      setRuns(r);
      const main = r.find((x) => x.kind === "rescored" && x.systems.includes("leap"))
        || r.find((x) => x.systems.includes("leap")) || r[0];
      if (main) setName(main.name);
    }).catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!name) return;
    setRun(null);
    getJSON(`/api/results/${encodeURIComponent(name)}`).then(setRun).catch((e) => setError(e.message));
  }, [name]);

  const systems = useMemo(() => (run ? order(Object.keys(run.summary)) : []), [run]);
  const sigRows = (run?.significance || []).filter((r) => r.a === "leap");
  const cfg = run?.config || {};
  const n = run && Object.values(run.summary)[0]?.n_questions;

  return (
    <div className="column r-page">
      <div className="r-head">
        <button className="btn small" onClick={onBack}>← Back to chat</button>
        <h1>Evaluation results</h1>
        {runs?.length > 0 && (
          <select className="lecture-select" value={name} onChange={(e) => setName(e.target.value)} aria-label="Run">
            {runs.map((r) => <option key={r.name} value={r.name}>{r.name} · {r.systems.length} systems</option>)}
          </select>
        )}
      </div>
      {error && <p className="error">{error}</p>}
      {runs && runs.length === 0 && (
        <div className="r-empty"><p>No evaluation runs yet. Run the experiment first:</p>
          <pre>python3 run_experiment.py run --questions test.json --index index_slide --no-judge</pre></div>
      )}
      {!run && runs?.length > 0 && !error && <div className="status-line"><span className="dot" /> Loading results…</div>}
      {run && (
        <>
          <p className="note">{n} test questions · index {cfg.index} · k = {cfg.k} · generator {cfg.llm_model || "–"}
            {cfg.judge ? ` · judge ${cfg.judge}` : ""} · run {cfg.timestamp}
            {cfg.citations_rescored_from ? " · citations re-scored" : ""}</p>

          {systems.includes("leap") && systems.includes("hybrid") && (
            <section>
              <h2>LEAP-RAG compared with Hybrid RAG</h2>
              <div className="r-cards">
                {CARD_KEYS.map((k) => {
                  const m = METRICS.find((x) => x[0] === k);
                  return <Card key={k} k={k} label={m[2]} desc={m[3]} summary={run.summary} sig={run.significance} />;
                })}
                {run.pairwise[0] && (
                  <div className="r-card">
                    <div className="r-card-label">Blind head-to-head</div>
                    <div className="r-card-value">{run.pairwise[0].wins} : {run.pairwise[0].losses}</div>
                    <div className="r-card-sub">LEAP : hybrid preferred · {run.pairwise[0].ties} ties</div>
                    <div className={"r-badge " + (run.pairwise[0].sign_test_p < 0.05 ? "yes" : "")}>
                      {run.pairwise[0].sign_test_p < 0.05 ? "significant" : "not significant"}</div>
                  </div>
                )}
              </div>
            </section>
          )}

          <section>
            <h2>All metrics</h2>
            <div className="r-legend">{systems.map((s) => <span key={s}><b className={"dot sys-" + s.replace(/\W/g, "")} /> {nice(s)}</span>)}</div>
            <Bars summary={run.summary} systems={systems} />
          </section>

          {run.pairwise.map((p) => (
            <section key={p.a + p.b}><h2>Which answer helps a student more?</h2><HeadToHead p={p} /></section>
          ))}

          {sigRows.length > 0 && (
            <section>
              <h2>Statistical significance</h2>
              <div style={{ overflowX: "auto" }}>
                <table className="r-table">
                  <thead><tr><th>Comparison</th><th>Metric</th><th>Difference</th><th>95% CI</th><th>Wilcoxon p</th>
                    <th>Better / tie / worse</th><th>Supported?</th></tr></thead>
                  <tbody>
                    {sigRows.map((r, i) => (
                      <tr key={i}>
                        <td>{nice(r.a)} vs {nice(r.b)}</td>
                        <td>{(METRICS.find((m) => m[0] === r.metric) || [0, 0, r.metric])[2]}</td>
                        <td>{r.mean_diff == null ? "–" : (r.mean_diff > 0 ? "+" : "") + Number(r.mean_diff).toFixed(3)}</td>
                        <td>{r.ci_low == null ? "–" : `[${Number(r.ci_low).toFixed(3)}, ${Number(r.ci_high).toFixed(3)}]`}</td>
                        <td>{r.p_wilcoxon ?? "n/a"}</td>
                        <td>{r.a_better == null ? "–" : `${r.a_better} / ${r.ties} / ${r.b_better}`}</td>
                        <td>{String(r.ci_excludes_zero) === "True" ? <span className="r-badge yes">yes</span> : <span className="r-badge">no</span>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="note">Paired bootstrap (10,000 resamples). A difference is supported only when its 95% interval excludes zero.</p>
            </section>
          )}

          {run.questions.length > 0 && (
            <section>
              <h2>Question by question</h2>
              <p className="note">Click a question to read every system's answer side by side.</p>
              <Questions questions={run.questions} systems={systems} pairwise={run.pairwise} />
            </section>
          )}

          <section>
            <h2>Settings of this run</h2>
            <Markdown text={"```json\n" + JSON.stringify({ embed_model: cfg.embed_model, reranker: cfg.reranker,
              llm_model: cfg.llm_model, judge: cfg.judge, k: cfg.k, word_budget: cfg.word_budget,
              leap_config: cfg.leap_config }, null, 2) + "\n```"} />
          </section>
        </>
      )}
    </div>
  );
}
