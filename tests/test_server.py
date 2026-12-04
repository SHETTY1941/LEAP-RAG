"""The web server behind the React app (FastAPI TestClient, stand-in LLM)."""

import io
import json
import shutil
import sys
import types

import pytest

pytest.importorskip("fastapi")
try:
    from fastapi.testclient import TestClient  # noqa: E402
except (ImportError, RuntimeError) as e:        # the test client needs httpx/httpx2
    pytest.skip(f"FastAPI test client unavailable: {e}", allow_module_level=True)

import config  # noqa: E402
import llm  # noqa: E402
import tutor  # noqa: E402


def _pieces(text):
    for i in range(0, len(text), 9):
        yield text[i:i + 9]


@pytest.fixture
def client(monkeypatch, fixture_root, slide_index, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(fixture_root / "data", data)
    monkeypatch.setattr(config, "INDEX_ROOT", fixture_root)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "LECTURES_DIR", tmp_path / "lectures")
    monkeypatch.setattr(config, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setenv("LEAP_PREBUILD", "0")

    def stream_complete(system, user, *a, **k):
        if system == tutor.PATH_SYSTEM:
            yield from _pieces("A deadlock is a permanent wait [1].\nTITLES: [1] Deadlock\nCOVERAGE: full")
        else:
            yield from _pieces("In general, it works like this.")
    monkeypatch.setattr(llm, "stream_complete", stream_complete)
    monkeypatch.setattr(llm, "complete", lambda system, user, *a, **k: json.dumps(
        {"summary": "A lecture about deadlocks.", "topics": [{"title": "Resources", "start": "00:40"}]}))
    import server
    server._state.update(key=None, engine=None)
    c = TestClient(server.app)
    c.tmp = tmp_path
    return c


def _ask(client, question, **extra):
    events = []
    with client.stream("POST", "/api/ask", json={"question": question, **extra}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_status_and_lectures(client):
    s = client.get("/api/status").json()
    assert s["ready"] and [lec["id"] for lec in s["lectures"]] == ["synthetic_os_paging", "synthetic_os_deadlock"]
    lec = client.get("/api/lectures").json()[1]
    assert lec["video"] == {"kind": "youtube", "id": "AAAAAAAAAAA"} and lec["title"]


def test_ask_streams_the_leap_answer_and_saves_the_chat(client):
    ev = _ask(client, "What is a deadlock?", lectures=["synthetic_os_deadlock"])
    kinds = [e["t"] for e in ev]
    assert kinds[0] == "chat" and "status" in kinds and "token" in kinds and kinds[-1] == "done"
    done = ev[-1]
    msg = done["msg"]
    assert msg["kind"] == "answer" and msg["why"] and msg["sources"][0]["label"] == "Deadlock"
    assert "TITLES" not in done["text"] and "Learning path" in done["text"]
    chat = client.get(f"/api/chats/{done['chat']['id']}").json()
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["lectures"] == ["synthetic_os_deadlock"] and chat["title"] == "What is a deadlock?"
    # a follow-up in the same chat
    ev2 = _ask(client, "well make it simplified", chat_id=done["chat"]["id"])
    assert ev2[-1]["msg"]["kind"] == "answer" and ev2[-1]["msg"]["context_query"] == "What is a deadlock?"
    assert len(client.get(f"/api/chats/{done['chat']['id']}").json()["messages"]) == 4


def test_new_chat_defaults_to_newest_lecture_and_small_talk(client):
    ev = _ask(client, "hi")
    assert ev[0]["chat"]["lectures"] == ["synthetic_os_paging"] and ev[-1]["msg"]["kind"] == "small_talk"


def test_chat_management(client):
    cid = _ask(client, "What is a deadlock?", lectures=["synthetic_os_deadlock"])[-1]["chat"]["id"]
    assert client.get("/api/chats").json()[0]["id"] == cid
    assert client.patch(f"/api/chats/{cid}", json={"title": "Deadlocks"}).json()["title"] == "Deadlocks"
    assert client.post(f"/api/chats/{cid}/truncate", json={"keep": 1}).json()["messages"] == 1
    assert client.delete(f"/api/chats/{cid}").json()["ok"] and client.get("/api/chats").json() == []
    assert client.get(f"/api/chats/{cid}").status_code == 404


def test_exports(client):
    cid = _ask(client, "What is a deadlock?")[-1]["chat"]["id"]
    pdf = client.get(f"/api/chats/{cid}/export?fmt=pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content[:5] == b"%PDF-"
    assert "## You" in client.get(f"/api/chats/{cid}/export?fmt=md").text
    z = client.get("/api/export.zip")
    import zipfile
    assert any(n.endswith(".pdf") for n in zipfile.ZipFile(io.BytesIO(z.content)).namelist())


def test_video_supports_seeking_and_slides(client):
    lect = client.tmp / "lectures"
    lect.mkdir()
    (lect / "synthetic_os_paging.mp4").write_bytes(bytes(range(256)) * 40)      # 10240 bytes
    whole = client.get("/api/video/synthetic_os_paging")
    assert whole.status_code == 200 and len(whole.content) == 10240
    part = client.get("/api/video/synthetic_os_paging", headers={"Range": "bytes=1000-1099"})
    assert part.status_code == 206 and part.headers["content-range"] == "bytes 1000-1099/10240"
    assert part.content == (bytes(range(256)) * 40)[1000:1100]
    assert client.get("/api/video/synthetic_os_deadlock").status_code == 404     # YouTube lecture, no file
    import cv2
    import numpy as np
    sd = client.tmp / "data" / "synthetic_os_paging" / "slides"
    sd.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        cv2.imwrite(str(sd / f"slide_{i:03d}.jpg"), np.full((20, 30, 3), 100, np.uint8))
    img = client.get("/api/slide/synthetic_os_paging?t=75")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get("/api/slide/nope?t=0").status_code == 404


def test_upload_starts_a_background_job(client, monkeypatch):
    import ingest
    monkeypatch.setattr(ingest, "ingest", lambda **k: {"video_id": k.get("name"), "status": "ready"})
    r = client.post("/api/upload", files={"file": ("My Lecture.mp4", b"0" * 100, "video/mp4")})
    assert r.status_code == 200 and r.json()["lecture"] == "my_lecture"
    import time
    for _ in range(50):
        jobs = client.get("/api/jobs").json()
        if jobs and jobs[0]["state"] != "running":
            break
        time.sleep(0.05)
    assert jobs[0]["state"] == "done" and jobs[0]["lecture"] == "my_lecture"
    bad = client.post("/api/upload", files={"file": ("notes.txt", b"x", "text/plain")})
    assert bad.status_code == 400


def test_voice_question_is_transcribed(client, monkeypatch):
    class FakeGroq:
        def __init__(self, api_key, **k):
            self.audio = types.SimpleNamespace(transcriptions=types.SimpleNamespace(
                create=lambda **kw: types.SimpleNamespace(text=" what is a deadlock ")))
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=FakeGroq))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    r = client.post("/api/transcribe", files={"audio": ("q.webm", b"fake-audio", "audio/webm")})
    assert r.status_code == 200 and r.json()["text"] == "what is a deadlock"


def test_empty_question_and_no_lectures(client, monkeypatch, tmp_path):
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400
    import server
    monkeypatch.setattr(config, "INDEX_ROOT", tmp_path / "none")
    server._state.update(key=None, engine=None)
    assert client.get("/api/status").json()["ready"] is False
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 409


def test_web_app_or_helpful_page(client):
    r = client.get("/")
    assert r.status_code == 200 and ("LEAP-RAG" in r.text)


def test_health_is_instant_and_status_reports_loading(client, monkeypatch):
    import server
    assert client.get("/api/health").json() == {"ok": True}
    monkeypatch.setitem(server._state, "loading", True)          # models still loading
    s = client.get("/api/status").json()
    assert s["ready"] is False and s["loading"] is True            # answers at once instead of blocking
    monkeypatch.setitem(server._state, "loading", False)
    s = client.get("/api/status").json()
    assert s["ready"] is True and s["loading"] is False


def test_results_page_data(client, monkeypatch, fixture_root, slide_index, tmp_path):
    import compare_answers as ca
    import stage9_evaluate as ev
    from conftest import FakeCrossEncoder
    from embedders import HashEmbedder
    from retrieval import Retriever
    retr = Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())
    res = tmp_path / "results"
    monkeypatch.setattr(config, "RESULTS_DIR", res)
    d, _, _ = ev.run_evaluation(fixture_root / "questions.json", retriever=retr, out=res, name="systems",
                                llm_fn=lambda p, e: "Answer: A deadlock is a wait 【1】.\n\nExplanation: x [1].",
                                judge_fn=lambda p: "0.8", verbose=False, k=4)
    ca.pairwise(d, fixture_root / "questions.json",
                judge_fn=lambda u: '{"winner": "A", "reason": "r"}', verbose=False)
    runs = client.get("/api/results").json()
    assert runs[0]["name"] == d.name and runs[0]["pairwise"] == ["pairwise_leap_vs_hybrid"]
    detail = client.get(f"/api/results/{d.name}").json()
    assert set(detail["summary"]) == {"dense", "hybrid", "leap"}
    assert detail["significance"] and detail["pairwise"][0]["n"] > 0          # computed on demand
    q = detail["questions"][0]
    assert set(q["systems"]) == {"dense", "hybrid", "leap"}
    answered = [s for x in detail["questions"] for s in x["systems"].values() if s.get("answer")]
    assert answered and all("【" not in s["answer"] for s in answered)        # citations shown as [1]
    assert client.get("/api/results/..%2F..%2Fetc").status_code in (400, 404)
    assert client.get("/api/results/nope").status_code == 404


def test_rescored_run_shows_the_original_head_to_head(client, monkeypatch, fixture_root, slide_index, tmp_path):
    # found on a real screen: the re-scored copy was made before the head-to-head ran
    import compare_answers as ca
    import stage9_evaluate as ev
    from conftest import FakeCrossEncoder
    from embedders import HashEmbedder
    from retrieval import Retriever
    retr = Retriever(slide_index, verbose=False, embedder=HashEmbedder(), reranker=FakeCrossEncoder())
    res = tmp_path / "results"
    monkeypatch.setattr(config, "RESULTS_DIR", res)
    d, _, _ = ev.run_evaluation(fixture_root / "questions.json", retriever=retr, out=res, name="systems",
                                llm_fn=lambda p, e: "Answer: x 【1】.", judge_fn=lambda p: "0.8", verbose=False, k=4)
    out, _, _ = ev.rescore_citations(d, fixture_root / "questions.json", slide_index)      # copy first
    ca.pairwise(d, fixture_root / "questions.json",
                judge_fn=lambda u: '{"winner": "A", "reason": "r"}', verbose=False)         # then judge
    runs = {r["name"]: r for r in client.get("/api/results").json()}
    assert runs[out.name]["pairwise"] == ["pairwise_leap_vs_hybrid"]
    assert client.get(f"/api/results/{out.name}").json()["pairwise"][0]["n"] > 0


def test_each_answer_carries_the_method_comparison(client, monkeypatch):
    ev = _ask(client, "What is a deadlock?", lectures=["synthetic_os_deadlock"])
    cmp = ev[-1]["msg"]["compare"]
    assert set(cmp["methods"]) == {"dense", "bm25", "hybrid", "leap"}
    assert any(e["t"] == "status" and "Comparing" in e["text"] for e in ev)
    monkeypatch.setenv("LEAP_LIVE_COMPARE", "0")
    assert _ask(client, "What is a deadlock?", lectures=["synthetic_os_deadlock"])[-1]["msg"]["compare"] is None


def test_logo_and_icons_are_served(client):
    for path in ("/logo-64.png", "/logo-192.png", "/favicon-32.png", "/apple-touch-icon.png"):
        r = client.get(path)
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG", path
    page = client.get("/").text
    assert "favicon-32.png" in page and "apple-touch-icon.png" in page
