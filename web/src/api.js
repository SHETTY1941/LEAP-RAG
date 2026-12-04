// Talking to server.py. Answers arrive as Server-Sent Events from POST /api/ask.

async function errorText(r) {
  try {
    const j = await r.json();
    return j.detail || r.statusText;
  } catch {
    return r.statusText;
  }
}

export async function getJSON(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await errorText(r));
  return r.json();
}

export function sendJSON(url, method, body) {
  return getJSON(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

/** Ask a question; calls onEvent for every event; resolves when the answer is complete. */
export async function askStream(payload, onEvent, signal) {
  const r = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!r.ok) throw new Error(await errorText(r));
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
      }
    }
  }
}

/** Upload a lecture file with progress (0..1). Resolves with {job, lecture}. */
export function uploadLecture(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body.detail || `upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("upload failed - is the server running?"));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export async function transcribe(blob) {
  const form = new FormData();
  const type = (blob.type || "").toLowerCase();       // name the file by what the browser recorded
  const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") || type.includes("aac") ? "m4a"
    : type.includes("wav") ? "wav" : "webm";
  form.append("audio", blob, `question.${ext}`);
  const r = await fetch("/api/transcribe", { method: "POST", body: form });
  if (!r.ok) throw new Error(await errorText(r));
  return (await r.json()).text;
}
