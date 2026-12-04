import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { transcribe } from "./api.js";
import { IconClip, IconMic, IconSend, IconStop } from "./icons.jsx";

const Recognition = typeof window !== "undefined" && (window.SpeechRecognition || window.webkitSpeechRecognition);

/** The message box: Enter sends, Shift+Enter new line, mic for spoken questions. */
const Composer = forwardRef(function Composer({ onSend, onStop, busy, onAttach, disabled, placeholder, centered }, ref) {
  const [text, setText] = useState("");
  const [rec, setRec] = useState(null);          // "speech" | "record" | null
  const [voiceMsg, setVoiceMsg] = useState("");
  const area = useRef(null);
  const recognizer = useRef(null);
  const recorder = useRef(null);
  const base = useRef("");

  useImperativeHandle(ref, () => ({
    focus: () => area.current?.focus(),
    setText: (t) => { setText(t); setTimeout(() => area.current?.focus(), 0); },
  }));

  useEffect(() => {                              // grow with the text
    const a = area.current;
    if (!a) return;
    a.style.height = "auto";
    a.style.height = Math.min(a.scrollHeight, 220) + "px";
  }, [text]);

  const send = () => {
    const q = text.trim();
    if (!q || busy || disabled) return;
    onSend(q);
    setText("");
  };

  const timer = useRef(null);
  const [secs, setSecs] = useState(0);

  const stopVoice = () => {
    recognizer.current?.stop();
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
  };

  const micProblem = (err) => {
    const name = err?.name || "";
    if (name === "NotAllowedError" || name === "SecurityError")
      return "The microphone is blocked - click the icon at the left of the address bar, allow the microphone, and try again.";
    if (name === "NotFoundError" || name === "OverconstrainedError")
      return "No microphone was found - plug one in or check your sound settings.";
    if (name === "NotReadableError")
      return "Another app is using the microphone - close it and try again.";
    return `Microphone problem: ${err?.message || name || err}`;
  };

  // Default: record and let Whisper (on the server) turn it into text - works in every
  // browser. The browser's own speech recognition is used only where recording is impossible.
  const startVoice = async () => {
    setVoiceMsg("");
    if (!window.isSecureContext) {
      setVoiceMsg("Voice needs the app opened as http://localhost:8501 (browsers block the microphone on other addresses).");
      return;
    }
    if (navigator.mediaDevices?.getUserMedia && window.MediaRecorder) {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (err) {
        setVoiceMsg(micProblem(err));
        return;
      }
      const chunks = [];
      const mr = new MediaRecorder(stream);
      mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      mr.onstop = async () => {
        clearInterval(timer.current);
        stream.getTracks().forEach((t) => t.stop());
        setRec(null);
        const blob = new Blob(chunks, { type: mr.mimeType || "audio/webm" });
        if (blob.size < 2000) { setVoiceMsg("That was too short - hold the mic a little longer and speak your question."); return; }
        setVoiceMsg("Turning your voice into text…");
        try {
          const said = (await transcribe(blob)).trim();
          if (!said) { setVoiceMsg("I couldn't hear any words - try again a little closer to the microphone."); return; }
          setText((t) => (t ? t.trimEnd() + " " : "") + said);
          setVoiceMsg("Check the text, then press Enter to send.");
          area.current?.focus();
        } catch (err) {
          setVoiceMsg(`Couldn't turn the recording into text: ${err.message || err}`);
        }
      };
      recorder.current = mr;
      mr.start();
      setSecs(0);
      timer.current = setInterval(() => setSecs((s) => {
        if (s + 1 >= 60) stopVoice();                    // one question, at most a minute
        return s + 1;
      }), 1000);
      setRec("record");
      return;
    }
    if (Recognition) {                                   // no recording support: browser speech recognition
      const r = new Recognition();
      r.lang = navigator.language || "en-US";
      r.interimResults = true;
      base.current = text ? text.trimEnd() + " " : "";
      r.onresult = (e) => {
        let said = "";
        for (let i = 0; i < e.results.length; i++) said += e.results[i][0].transcript;
        setText(base.current + said);
      };
      r.onerror = (e) => setVoiceMsg(e.error === "not-allowed" ? "The microphone is blocked - allow it in the address bar."
        : `Voice input failed (${e.error}).`);
      r.onend = () => { setRec(null); area.current?.focus(); };
      recognizer.current = r;
      r.start();
      setRec("speech");
      return;
    }
    setVoiceMsg("This browser can't record audio - try Chrome, Edge or Firefox.");
  };

  return (
    <div className={"composer-wrap" + (centered ? " centered" : "")}>
      <div className={centered ? "" : "column"}>
        <div className="composer">
          <button className="round" title="Add a lecture" aria-label="Add a lecture" onClick={onAttach}>
            <IconClip />
          </button>
          <textarea
            ref={area} rows={1} value={text} disabled={disabled}
            placeholder={placeholder || "Ask anything about your lecture…"}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); }
              if (e.key === "Escape" && busy) onStop();
            }}
            aria-label="Your question"
          />
          <button className={"round" + (rec ? " rec" : "")} onClick={rec ? stopVoice : startVoice}
                  title={rec ? "Stop listening" : "Ask by voice"} aria-label={rec ? "Stop listening" : "Ask by voice"}
                  disabled={disabled}>
            <IconMic />
          </button>
          {busy ? (
            <button className="round send" onClick={onStop} title="Stop (Esc)" aria-label="Stop"><IconStop /></button>
          ) : (
            <button className="round send" onClick={send} disabled={!text.trim() || disabled}
                    title="Send (Enter)" aria-label="Send"><IconSend /></button>
          )}
        </div>
        <div className="hint">
          {rec === "record" ? `🔴 Recording ${secs}s - click the mic again when you've finished your question.` :
            voiceMsg || (rec ? "Listening… click the mic again to stop." :
            "Answers come from your lecture or PDF, with timestamps and pages. Enter to send · Shift+Enter for a new line")}
        </div>
      </div>
    </div>
  );
});

export default Composer;
