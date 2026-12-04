"""Chat history: storage, titles, exports (Markdown, PDF, ZIP)."""

import io
import json
import zipfile

import pytest

import history


def _chat(store):
    c = store.new()
    store.add(c, "user", "How do I set JAVA_HOME & PATH <on Windows>?")
    store.add(c, "assistant", "**Answer.** Set JAVA_HOME to the JDK folder [1].", kind="answer",
              sources=[{"n": 1, "video_id": "os_lec01", "start": 193.0, "time_label": "03:13 - 03:57",
                        "video_url": "https://www.youtube.com/watch?v=AAAAAAAAAAA&t=193s", "role": "core"}])
    store.add(c, "user", "Explain polymorphism 😀 and देवनागरी")
    store.add(c, "assistant", "This isn't covered in your lecture.", kind="not_in_lecture",
              general="Polymorphism lets one interface have many forms.")
    return store.save(c)


def test_store_roundtrip_title_and_order(tmp_path):
    s = history.ChatStore(tmp_path)
    a = _chat(s)
    assert a["title"].startswith("How do I set JAVA_HOME")
    b = s.save(s.new() | {"id": "zzz-later", "messages": [{"role": "user", "content": "second", "time": ""}]})
    ids = [c["id"] for c in s.list()]
    assert set(ids) == {a["id"], b["id"]}
    assert s.load(a["id"])["messages"][1]["sources"][0]["time_label"] == "03:13 - 03:57"
    s.delete(a["id"])
    assert [c["id"] for c in s.list()] == [b["id"]]


def test_damaged_file_is_skipped(tmp_path):
    s = history.ChatStore(tmp_path)
    (tmp_path / "broken.json").write_text("{not json")
    _chat(s)
    assert len(s.list()) == 1


def test_bad_chat_id_rejected(tmp_path):
    with pytest.raises(ValueError):
        history.ChatStore(tmp_path).load("../../etc/passwd")


def test_markdown_export_labels_general_answers(tmp_path):
    md = history.chat_to_markdown(_chat(history.ChatStore(tmp_path)))
    assert "## You" in md and "## LEAP-RAG" in md
    assert "[03:13 - 03:57](https://www.youtube.com/watch?v=AAAAAAAAAAA&t=193s)" in md
    assert "NOT from your lecture" in md


def test_pdf_export_is_valid_with_links_and_odd_characters(tmp_path):
    pdf = history.chat_to_pdf(_chat(history.ChatStore(tmp_path)))
    assert pdf[:5] == b"%PDF-" and len(pdf) > 2000
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(pdf))
    text = "".join(p.extract_text() for p in reader.pages)
    assert "JAVA_HOME" in text and "NOT from your lecture" in text and "03:13" in text
    links = [a.get_object()["/A"]["/URI"] for p in reader.pages for a in p.get("/Annots", [])]
    assert "https://www.youtube.com/watch?v=AAAAAAAAAAA&t=193s" in links


def test_history_zip(tmp_path):
    s = history.ChatStore(tmp_path)
    _chat(s)
    z = zipfile.ZipFile(io.BytesIO(history.history_zip(s)))
    names = z.namelist()
    assert any(n.endswith(".json") for n in names) and any(n.endswith(".md") for n in names)
    assert any(n.endswith(".pdf") for n in names) and "README.txt" in names
    data = json.loads(z.read(next(n for n in names if n.endswith(".json"))))
    assert data["messages"][0]["role"] == "user"
