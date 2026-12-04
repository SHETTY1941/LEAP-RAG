#!/usr/bin/env python3
"""
Chat history for the chat app: one JSON file per conversation, plus exports.

    store = ChatStore(config.HISTORY_DIR)      # in Colab: My Drive/leap-rag/history
    chat = store.new(); store.add(chat, "user", "What is javac?"); store.save(chat)
    chat_to_markdown(chat) / chat_to_pdf(chat) / history_zip(store)

A message is {"role": "user"|"assistant", "content": markdown text, "time",
              "kind": answer|overview|study|not_in_lecture|error,
              "sources": [{n, video_id, start, time_label, video_url, role, text, slide_image}],
              "general": optional general-knowledge answer (shown as NOT from the lecture)}
"""

from __future__ import annotations

import io
import json
import re
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import config


class ChatStore:
    def __init__(self, root=None):
        self.root = Path(root or config.HISTORY_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, chat_id):
        if not re.fullmatch(r"[\w-]+", chat_id or ""):
            raise ValueError(f"bad chat id {chat_id!r}")
        return self.root / f"{chat_id}.json"

    def new(self):
        now = datetime.now().isoformat(timespec="seconds")
        return {"id": datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
                "title": "New chat", "created": now, "updated": now, "messages": []}

    def list(self):
        chats = []
        for p in self.root.glob("*.json"):
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
                chats.append({"id": c["id"], "title": c.get("title", "Chat"),
                              "updated": c.get("updated", ""), "n": len(c.get("messages", []))})
            except (ValueError, KeyError):
                continue                       # a damaged file must not break the app
        return sorted(chats, key=lambda c: c["updated"], reverse=True)

    def load(self, chat_id):
        return json.loads(self._path(chat_id).read_text(encoding="utf-8"))

    def save(self, chat):
        chat["updated"] = datetime.now().isoformat(timespec="seconds")
        if chat.get("title", "New chat") == "New chat":
            msgs = chat["messages"]
            # name the chat after the first real question, not a greeting like "hi"
            first = next((m["content"] for i, m in enumerate(msgs) if m["role"] == "user"
                          and not (i + 1 < len(msgs) and msgs[i + 1].get("kind") == "small_talk")), None)
            if first:
                chat["title"] = (first[:57] + "...") if len(first) > 60 else first
        tmp = self._path(chat["id"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(chat, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path(chat["id"]))      # never leave a half-written chat
        return chat

    def delete(self, chat_id):
        p = self._path(chat_id)
        if p.exists():
            p.unlink()

    @staticmethod
    def add(chat, role, content, **extra):
        msg = {"role": role, "content": content, "time": datetime.now().isoformat(timespec="seconds")}
        msg.update({k: v for k, v in extra.items() if v is not None})
        chat["messages"].append(msg)
        return msg


# ---------------------------------------------------------------- markdown

def _nice_date(iso):
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return iso or ""


def _source_line(s):
    when = f"[{s['time_label']}]({s['video_url']})" if s.get("video_url") else s["time_label"]
    extra = s.get("label") or (s["role"] if s.get("role") and s["role"] not in ("retrieved", "supporting") else "")
    num = f"[{s['n']}] " if s.get("n") else ""
    return f"- {num}{s.get('video_id', '')} {when}" + (f" - {extra}" if extra else "")


def chat_to_markdown(chat):
    """The conversation as Markdown (keeps every script, including Indian languages)."""
    out = [f"# {chat.get('title', 'Chat')}", "",
           f"*LEAP-RAG study chat, {_nice_date(chat.get('created'))}*", ""]
    for m in chat["messages"]:
        if m["role"] == "user":
            out += ["## You", "", m["content"], ""]
        else:
            out += ["## LEAP-RAG", "", m["content"], ""]
            if m.get("general"):
                out += ["> **General answer - NOT from your lecture:**", ">",
                        "> " + m["general"].replace("\n", "\n> "), ""]
            if m.get("sources"):
                out += ["**From the lecture:**", ""] + [_source_line(s) for s in m["sources"]] + [""]
    return "\n".join(out)


# ---------------------------------------------------------------- pdf

_FONTS = {}


def _fonts():
    """Register a Unicode font (DejaVu, shipped with matplotlib); fall back to Helvetica."""
    if _FONTS:
        return _FONTS
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    try:
        import matplotlib
        d = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(d / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(d / "DejaVuSans-Bold.ttf")))
        from reportlab.lib.fonts import addMapping
        addMapping("DejaVu", 0, 0, "DejaVu")          # so <b> inside a paragraph uses the bold face
        addMapping("DejaVu", 1, 0, "DejaVu-Bold")
        addMapping("DejaVu", 0, 1, "DejaVu")
        addMapping("DejaVu", 1, 1, "DejaVu-Bold")
        from matplotlib.ft2font import FT2Font
        cmap = set(FT2Font(str(d / "DejaVuSans.ttf")).get_charmap())
        _FONTS.update(regular="DejaVu", bold="DejaVu-Bold", charset=cmap)
    except Exception:
        _FONTS.update(regular="Helvetica", bold="Helvetica-Bold", charset=set(range(32, 256)))
    return _FONTS


def _pdf_text(text, inline=True):
    """Escape for reportlab Paragraph markup, drop glyphs the font cannot draw, keep **bold**."""
    f = _fonts()
    keep = "".join(ch if (ord(ch) in f["charset"] or ch in "\n\t") else "" for ch in (text or ""))
    keep = keep.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    keep = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", keep)
    keep = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<link href="\2" color="#1F3A5F">\1</link>', keep)
    return keep.replace("\n", "<br/>")


def chat_to_pdf(chat):
    """The conversation as PDF bytes, with clickable lecture timestamps.
    Uses DejaVu Sans: Latin, Greek and Cyrillic are drawn; characters it has no
    glyph for (e.g. Devanagari, Telugu) are left out - use the Markdown export
    for answers in Indian languages."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    f = _fonts()
    ink, amber, grey = HexColor("#1F3A5F"), HexColor("#B45309"), HexColor("#5B6472")
    base = ParagraphStyle("base", fontName=f["regular"], fontSize=10.5, leading=15)
    title = ParagraphStyle("title", parent=base, fontName=f["bold"], fontSize=17, leading=22,
                           textColor=ink, spaceAfter=4)
    meta = ParagraphStyle("meta", parent=base, fontSize=8.5, textColor=grey, spaceAfter=10)
    who = ParagraphStyle("who", parent=base, fontName=f["bold"], fontSize=10, textColor=ink,
                         spaceBefore=10, spaceAfter=2)
    src = ParagraphStyle("src", parent=base, fontSize=9, leading=13, textColor=amber, leftIndent=8)
    gen = ParagraphStyle("gen", parent=base, fontSize=10, leftIndent=10, textColor=grey,
                         borderPadding=4)

    story = [Paragraph(_pdf_text(chat.get("title", "Chat")), title),
             Paragraph(_pdf_text(f"LEAP-RAG study chat - {_nice_date(chat.get('created'))}"), meta)]
    for m in chat["messages"]:
        story.append(Paragraph("You" if m["role"] == "user" else "LEAP-RAG", who))
        story.append(Paragraph(_pdf_text(m["content"]), base))
        if m.get("general"):
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>General answer - NOT from your lecture:</b><br/>"
                                   + _pdf_text(m["general"]), gen))
        for s in m.get("sources", []) or []:
            extra = s.get("label") or (s["role"] if s.get("role") and s["role"] not in ("retrieved", "supporting") else "")
            label = (f"[{s['n']}] " if s.get("n") else "") + f"{s.get('video_id', '')}  {s['time_label']}" + \
                (f"  - {extra}" if extra else "")
            link = (f'<link href="{s["video_url"]}" color="#B45309">{_pdf_text(label)}</link>'
                    if s.get("video_url") else _pdf_text(label))
            story.append(Paragraph("&#9654; " + link if 0x25B6 in f["charset"] else link, src))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                      topMargin=16 * mm, bottomMargin=16 * mm,
                      title=chat.get("title", "Chat"), author="LEAP-RAG").build(story)
    return buf.getvalue()


def history_zip(store, with_pdf=True):
    """Every conversation as .json + .md (+ .pdf) in one ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for c in store.list():
            chat = store.load(c["id"])
            safe = re.sub(r"[^\w-]+", "_", chat.get("title", "chat"))[:40].strip("_") or "chat"
            name = f"{chat['id']}_{safe}"
            z.writestr(f"{name}.json", json.dumps(chat, indent=2, ensure_ascii=False))
            z.writestr(f"{name}.md", chat_to_markdown(chat))
            if with_pdf:
                try:
                    z.writestr(f"{name}.pdf", chat_to_pdf(chat))
                except Exception:
                    pass
        z.writestr("README.txt", f"LEAP-RAG chat history, exported {time.strftime('%Y-%m-%d %H:%M')}.\n"
                                 "Each chat: .json (data), .md (readable), .pdf (printable).\n")
    return buf.getvalue()
