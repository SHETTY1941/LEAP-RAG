import { useEffect, useRef, useState } from "react";
import { getJSON, sendJSON, uploadLecture } from "./api.js";

const ACCEPT = "video/*,audio/*,application/pdf,.pdf,.mkv,.webm,.mp4,.mov,.avi,.m4a,.mp3,.wav,.flac,.ogg";

/** Add a lecture: drop or choose a file (or paste a YouTube link); it is processed in the background. */
export default function UploadDialog({ onClose, onReady }) {
  const [over, setOver] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState("");
  const [url, setUrl] = useState("");
  const [jobs, setJobs] = useState([]);
  const input = useRef(null);

  useEffect(() => {                              // follow processing while the dialog is open
    let alive = true;
    const tick = async () => {
      try { const j = await getJSON("/api/jobs"); if (alive) setJobs(j); } catch { /* server busy */ }
    };
    tick();
    const id = setInterval(tick, 2000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  const send = async (file) => {
    setError("");
    setProgress(0);
    try {
      await uploadLecture(file, setProgress);
      setProgress(null);
      setJobs(await getJSON("/api/jobs"));
    } catch (e) {
      setProgress(null);
      setError(String(e.message || e));
    }
  };

  const sendUrl = async () => {
    setError("");
    try { await sendJSON("/api/ingest_url", "POST", { url }); setUrl(""); setJobs(await getJSON("/api/jobs")); }
    catch (e) { setError(String(e.message || e)); }
  };

  return (
    <div className="overlay" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog" role="dialog" aria-label="Add a lecture">
        <h2>Add a lecture or PDF</h2>
        <p>A video is transcribed and its slides are found; a PDF is read page by page (formulas, graphs and
          images included). Then you can ask anything about it.</p>
        <div className={"drop" + (over ? " over" : "")}
             onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
             onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) send(f); }}>
          Drop a lecture video, audio file or PDF here, or{" "}
          <button className="btn small" onClick={() => input.current?.click()}>choose a file</button>
          <input ref={input} type="file" accept={ACCEPT} hidden onChange={(e) => e.target.files?.[0] && send(e.target.files[0])} />
        </div>
        {progress !== null && (
          <>
            <div className="progress"><i style={{ width: `${Math.round(progress * 100)}%` }} /></div>
            <div className="job">Uploading… {Math.round(progress * 100)}%</div>
          </>
        )}
        <div className="row" style={{ marginTop: 12 }}>
          <input className="field" placeholder="…or a YouTube link" value={url} onChange={(e) => setUrl(e.target.value)} />
          <button className="btn" onClick={sendUrl} disabled={!url.trim()}>Add</button>
        </div>
        <div className="job">YouTube links work on your own computer; cloud servers are usually blocked - upload the file there.</div>
        {error && <div className="error">{error}</div>}
        {jobs.length > 0 && (
          <div style={{ marginTop: 10 }}>
            {jobs.map((j) => (
              <div key={j.id} className="job row" style={{ justifyContent: "space-between" }}>
                <span>
                  {j.state === "running" ? "⏳" : j.state === "done" ? "✅" : "❌"} <b>{j.name}</b>{" "}
                  {j.state === "running" ? j.message : j.state === "done" ? "is ready" : j.error}
                </span>
                {j.state === "done" && j.lecture && (
                  <button className="btn small primary" onClick={() => onReady(j.lecture)}>Chat about it</button>
                )}
              </div>
            ))}
          </div>
        )}
        <div className="row" style={{ justifyContent: "flex-end", marginTop: 14 }}>
          <button className="btn" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
