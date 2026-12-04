#!/usr/bin/env python3
"""
One interface, three backends.

  openai  ANY OpenAI-compatible /chat/completions endpoint (OpenAI, Groq,
          OpenRouter, Together, a local vLLM / LM Studio server ...).
          Configured only through LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
  groq    fast, free tier, needs internet (GROQ_API_KEY)
  ollama  runs on your laptop, no internet, no API key, slower

Having both is not just insurance against the college wifi dying during your
demo - it lets you claim the system is model-agnostic and can run fully
offline, which matters for institutions that cannot send lecture content to
a third-party API.
"""

import logging
import os
import re
import time

import config

log = logging.getLogger(__name__)

REFUSAL = "That wasn't covered in the indexed lectures."

SYSTEM_PROMPT = f"""You are a teaching assistant answering questions about recorded lectures.

Rules:
- Answer using ONLY the numbered lecture excerpts given to you.
- Refuse only if NONE of the excerpts is about the topic of the question. Then
  reply with exactly this English sentence and nothing else (do not translate
  it): "{REFUSAL}"
- If the excerpts are about the topic but do not answer the question fully
  (for example the lecture uses or demonstrates a concept without formally
  defining it), do NOT refuse: answer with what the lecturer does say, with
  citations, and then state plainly what the lecture does not cover.
- Do not add outside knowledge, even if you are confident it is correct.
- Cite the excerpt number in square brackets after each claim, like [2].
  Only cite numbers that exist. Never invent timestamps.
- If you connect two excerpts with your own reasoning rather than something
  the lecturer said, mark that sentence with "(inference)".
- The excerpts come from automatic speech recognition and may contain
  transcription errors. Interpret obvious errors sensibly and use the correct
  technical term.

Format (keep these two labels in English even when answering in another language):
Answer: <the direct answer in one to three sentences, with citations>
Explanation: <the fuller explanation, following the order of the excerpts, with citations>"""

EVIDENCE_PATH_NOTE = """The excerpts are an EVIDENCE PATH: they are listed in the order they were
taught, and each is labelled with its role (prerequisite, core, example,
continuation, supporting). Use that order to build the explanation - introduce
prerequisites first, then the core idea, then examples."""

DETAIL_PROMPTS = {
    "brief": "Be direct and concise. Two or three sentences.",
    "normal": "Explain properly in one or two paragraphs. Define any technical "
              "term you use.",
    "detailed": "Explain thoroughly, as if writing revision notes. Use two to "
                "four paragraphs. Define technical terms, give the reasoning "
                "behind each point, and include any example the lecturer used.",
}

# The lectures stay in English. Only the ANSWER is translated. This is the
# whole point of cross-lingual retrieval: a student who can follow an English
# lecture but struggles to phrase a question in English can ask in their own
# language and read the explanation in their own language.
LANGUAGES = {
    "English": None,
    "Hindi": "Hindi (Devanagari script)",
    "Telugu": "Telugu",
    "Tamil": "Tamil",
    "Kannada": "Kannada",
    "Malayalam": "Malayalam",
    "Bengali": "Bengali",
    "Marathi": "Marathi",
    "Gujarati": "Gujarati",
    "Punjabi": "Punjabi",
    "Odia": "Odia",
}


def build_system_prompt(detail="normal", language="English", evidence_path=False):
    parts = [SYSTEM_PROMPT, DETAIL_PROMPTS[detail]]
    if evidence_path:
        parts.append(EVIDENCE_PATH_NOTE)
    target = LANGUAGES.get(language)
    if target:
        parts.append(
            f"Write your entire answer in {target}. Keep established technical "
            f"terms in English inside brackets the first time you use them, "
            f"for example: प्रक्रिया (process). Students need to recognise the "
            f"English term in their textbook and exam."
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------- backends

def groq_key():
    """GROQ_API_KEY, treating the .env.example placeholder as unset."""
    key = os.getenv("GROQ_API_KEY", "")
    return "" if (not key or "paste_your" in key) else key


GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"   # Groq's replacement for the retired llama-3.3-70b-versatile


def is_reasoning_model(model):
    return "gpt-oss" in (model or "").lower()


def reasoning_extras(model):
    """
    Request parameters for reasoning models (GPT-OSS on Groq): low effort, and
    no reasoning text in the reply. Their hidden reasoning still uses output
    tokens, so short requests (the judge, the setup check) get a token floor.
    """
    if not is_reasoning_model(model):
        return {}
    return {"include_reasoning": False, "reasoning_effort": "low"}


def _token_budget(model, max_tokens):
    return max(max_tokens, 1024) if is_reasoning_model(model) else max_tokens


def model_unavailable_message(model, err_text, setting):
    return (f"model '{model}' is not available ({err_text[:120]}). Providers retire models "
            f"regularly: set {setting} to a current model (Groq: https://console.groq.com/docs/models, "
            f"e.g. {GROQ_DEFAULT_MODEL}).")


def _looks_like_missing_model(text):
    t = text.lower()
    return "model_not_found" in t or "does not exist" in t or "decommissioned" in t


GROQ_PREFERRED = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
NON_CHAT = ("whisper", "guard", "tts", "orpheus", "compound", "embed", "distil")
_groq_substitute = {}          # retired model -> replacement found this session


def pick_groq_model(available, exclude=()):
    """Best chat model among the IDs Groq currently serves (None if nothing suitable)."""
    ids = [m for m in available if m not in exclude and not any(x in m.lower() for x in NON_CHAT)]
    for m in GROQ_PREFERRED:
        if m in ids:
            return m
    for family in ("gpt-oss", "qwen", "llama"):
        match = sorted(m for m in ids if family in m.lower())
        if match:
            return match[0]
    return sorted(ids)[0] if ids else None


def _groq(system, user, model, max_tokens=1200):
    from groq import Groq

    key = groq_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY not set. Put it in .env (or Colab Secrets)")
    client = Groq(api_key=key, max_retries=5)    # waits and retries on rate limits
    model = _groq_substitute.get(model, model)
    budget = _token_budget(model, max_tokens)
    switched = False
    attempt = 0
    while attempt < 2:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0.2,
                max_tokens=budget,
                extra_body=reasoning_extras(model) or None,
            )
        except Exception as e:
            if not _looks_like_missing_model(str(e)):
                raise
            if switched:
                raise RuntimeError(model_unavailable_message(model, str(e), "GROQ_MODEL")) from None
            # the model was retired: ask Groq what it serves now and switch, once
            try:
                available = [m.id for m in client.models.list().data]
            except Exception:
                available = []
            new = pick_groq_model(available, exclude=(model,))
            if not new:
                raise RuntimeError(model_unavailable_message(model, str(e), "GROQ_MODEL")) from None
            print(f"[groq] '{model}' is no longer available - using '{new}' instead "
                  f"(set GROQ_MODEL to choose a different one)")
            _groq_substitute[model] = new
            model, budget, switched = new, _token_budget(new, max_tokens), True
            continue
        choice = resp.choices[0]
        text = choice.message.content or ""
        if text.strip() or choice.finish_reason != "length":
            return text
        budget = min(budget * 4, 8192)          # reasoning used up the budget: retry once
        attempt += 1
    raise RuntimeError(f"{model} returned no answer within {budget} tokens")


def _ollama(system, user, model, max_tokens=1200):
    """
    Talks to a local Ollama server over plain HTTP - no extra SDK needed.

    Setup:
        curl -fsSL https://ollama.com/install.sh | sh
        ollama pull qwen2.5:3b-instruct      # ~2GB, works on 4 cores
    """
    import requests

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    try:
        r = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": max_tokens},
            },
            timeout=600,      # generous: a 3B model on 4 CPU cores is slow
        )
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {host}. Is it running? Try: ollama serve")
    return r.json()["message"]["content"]


def _openai(system, user, model, max_tokens=1200):
    """
    Any OpenAI-compatible chat endpoint over plain HTTP. Retries twice on
    HTTP 429 (rate limit), honouring Retry-After. The API key is sent only in
    the Authorization header and never appears in errors or logs.
    """
    import requests

    base = config.LLM_BASE_URL.rstrip("/")
    if not base:
        raise RuntimeError("LLM_BASE_URL is not set. Put an OpenAI-compatible "
                           "base URL (ending in /v1) in .env")
    model = model or config.LLM_MODEL
    if not model:
        raise RuntimeError("LLM_MODEL is not set. Put the model name in .env")
    headers = {"Content-Type": "application/json"}
    key = config.llm_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": _token_budget(model, max_tokens)}
    if "groq.com" in base:                      # these parameters are Groq-specific
        body.update(reasoning_extras(model))
    for attempt in range(3):
        try:
            r = requests.post(f"{base}/chat/completions", json=body,
                              headers=headers, timeout=config.LLM_TIMEOUT)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"cannot reach LLM endpoint {base}: {type(e).__name__}") from None
        if r.status_code == 429 and attempt < 2:
            wait = float(r.headers.get("Retry-After", 2 * 2 ** attempt))
            log.warning("LLM rate limited, retrying in %.0fs", wait)
            time.sleep(min(wait, 30))
            continue
        if r.status_code in (401, 403):
            raise RuntimeError(f"LLM endpoint rejected the API key (HTTP {r.status_code}). "
                               f"Check LLM_API_KEY in .env")
        if r.status_code >= 400 and _looks_like_missing_model(r.text):
            raise RuntimeError(model_unavailable_message(model, r.text, "LLM_MODEL"))
        if r.status_code >= 400:
            raise RuntimeError(f"LLM endpoint returned HTTP {r.status_code}: {r.text[:300]}")
        try:
            return r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError):
            raise RuntimeError(f"unexpected response from LLM endpoint: {r.text[:300]}")
    raise RuntimeError("LLM endpoint kept rate-limiting; try again shortly")


BACKENDS = {"openai": _openai, "groq": _groq, "ollama": _ollama}

DEFAULT_MODELS = {
    "openai": config.LLM_MODEL,
    "groq": os.getenv("GROQ_MODEL") or GROQ_DEFAULT_MODEL,
    "ollama": "qwen2.5:3b-instruct",     # multilingual and small enough for CPU
}


def auto_order():
    """Backends 'auto' will try, in order: configured endpoint, Groq, Ollama."""
    order = []
    if config.LLM_BASE_URL:
        order.append("openai")
    if groq_key():
        order.append("groq")
    order.append("ollama")
    return order


DEFAULT_MODELS["auto"] = DEFAULT_MODELS[auto_order()[0]]


def _auto(system, user, model, max_tokens):
    errors = []
    for n, name in enumerate(auto_order()):
        try:
            return BACKENDS[name](system, user,
                                  (model if n == 0 else None) or DEFAULT_MODELS[name],
                                  max_tokens)
        except Exception as e:
            errors.append(f"  {name}: {e}")
            log.warning("[%s unavailable: %s] trying next backend", name, type(e).__name__)
    raise RuntimeError("All LLM backends failed.\n" + "\n".join(errors)
                       + "\nSet LLM_BASE_URL/LLM_API_KEY/LLM_MODEL or GROQ_API_KEY "
                         "in .env, or start ollama: ollama serve")


def answer(user_prompt, backend="groq", model=None, detail="normal",
           language="English", max_tokens=1200, evidence_path=False):
    """
    backend:
      groq    online, ~2s, needs internet and a key
      ollama  offline, runs here, slow on CPU but always available
      openai  any OpenAI-compatible endpoint from LLM_BASE_URL
      auto    configured endpoint, then groq, then local ollama

    Note what does NOT need the network: embedding the question, BM25, FAISS
    search and reranking all run locally. Only the final text generation calls
    out. So with 'auto' the system degrades gracefully rather than dying -
    retrieval still works, only the writing gets slower.
    """
    system = build_system_prompt(detail, language, evidence_path)
    if backend == "auto":
        return _auto(system, user_prompt, model, max_tokens)
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend '{backend}'. use: openai, groq, ollama, auto")
    model = model or DEFAULT_MODELS[backend]
    return BACKENDS[backend](system, user_prompt, model, max_tokens)


def complete(system, user, backend="auto", model=None, max_tokens=400):
    """
    A raw call with YOUR system prompt - no teaching-assistant rules added.
    Used by the evaluator's judge, which must not be told to refuse.
    """
    if backend == "auto":
        return _auto(system, user, model, max_tokens)
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend '{backend}'")
    return BACKENDS[backend](system, user, model or DEFAULT_MODELS[backend], max_tokens)


def raw_answer(question, backend="groq", model=None, language="English",
               max_tokens=600):
    """
    Answer with NO retrieved context at all.

    This exists purely to demonstrate what your project adds. Ask the same
    question with and without retrieval: without it the model either refuses
    or invents plausible-sounding lecture content. Side by side, that is the
    most convincing fifteen seconds of any RAG demo.
    """
    system = ("You are answering a student's question about a specific "
              "recorded lecture that you have NOT been given access to. "
              "Answer from general knowledge only. Be brief.")
    target = LANGUAGES.get(language)
    if target:
        system += f" Write your answer in {target}."

    if backend == "auto":
        return _auto(system, question, model, max_tokens)
    return BACKENDS[backend](system, question,
                             model or DEFAULT_MODELS[backend], max_tokens)


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def build_prompt(query, hits):
    blocks = []
    for n, h in enumerate(hits, 1):
        head = f"[{n}] {h['video_id']} ({fmt(h['start'])} - {fmt(h['end'])})"
        body = h["text"]
        if h.get("ocr_text"):
            body += f"\n(text visible on the slide: {h['ocr_text']})"
        blocks.append(f"{head}\n{body}")
    return ("Lecture excerpts:\n\n" + "\n\n".join(blocks)
            + f"\n\n---\n\nStudent's question: {query}")


# ---------------------------------------------------------------- parsing

def is_refusal(text: str) -> bool:
    """True if the model gave the 'not covered' refusal (curly quotes tolerated)."""
    if not text:
        return False
    norm = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return "wasn't covered in the indexed lectures" in norm or "was not covered in the indexed lectures" in norm


_ANSWER = re.compile(r"^\s*\**answer\**\s*:\**\s*", re.I | re.M)
_EXPLAIN = re.compile(r"^\s*\**explanation\**\s*:\**\s*", re.I | re.M)


def split_answer(text: str):
    """
    Split 'Answer: ... Explanation: ...' into (answer, explanation).
    If the model ignored the format, everything is returned as the answer.
    """
    if not text:
        return "", ""
    m_e = _EXPLAIN.search(text)
    m_a = _ANSWER.search(text)
    if m_a and m_e and m_a.start() < m_e.start():
        return text[m_a.end():m_e.start()].strip(), text[m_e.end():].strip()
    if m_a:
        return text[m_a.end():].strip(), ""
    return text.strip(), ""


def normalize_citations(text: str):
    """Models (gpt-oss in particular) often cite as 【1】, ［1］ or [^1]; turn them all into [1]."""
    return re.sub(r"[【［\[]\s*\^?(\d+(?:\s*[,\-\u2013]\s*\d+)*)\s*[】］\]]", r"[\1]", text or "")


def cited_numbers(text: str):
    """Every [n] / [n, m] / [n-m] citation number in the text (also 【n】), in order of first use."""
    out = []
    for group in re.findall(r"\[(\d+(?:\s*[,\-\u2013]\s*\d+)*)\]", normalize_citations(text)):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[\-\u2013]", part):
                a, b = [int(x) for x in re.split(r"\s*[\-\u2013]\s*", part)]
                nums = range(min(a, b), max(a, b) + 1) if b - a < 20 else [a, b]
            else:
                nums = [int(part)]
            for n in nums:
                if n not in out:
                    out.append(n)
    return out


# ---------------------------------------------------------------- streaming
#
# The chat app shows answers word by word, like ChatGPT. Each backend streams
# its own way; stream_complete() yields text pieces. With backend "auto" the
# next backend is tried only if the previous one fails BEFORE its first piece.

def _stream_groq(system, user, model, max_tokens):
    from groq import Groq
    key = groq_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY not set. Put it in .env (or Colab Secrets)")
    client = Groq(api_key=key, max_retries=5)
    model = _groq_substitute.get(model, model)

    def create(m):
        return client.chat.completions.create(
            model=m, messages=[{"role": "system", "content": system},
                               {"role": "user", "content": user}],
            temperature=0.2, max_tokens=_token_budget(m, max_tokens),
            extra_body=reasoning_extras(m) or None, stream=True)
    try:
        resp = create(model)
    except Exception as e:
        if not _looks_like_missing_model(str(e)):
            raise
        # the model was retired: switch to one Groq still serves (same rule as _groq)
        try:
            available = [m.id for m in client.models.list().data]
        except Exception:
            available = []
        new = pick_groq_model(available, exclude=(model,))
        if not new:
            raise RuntimeError(model_unavailable_message(model, str(e), "GROQ_MODEL")) from None
        print(f"[groq] '{model}' is no longer available - using '{new}' instead "
              f"(set GROQ_MODEL to choose a different one)")
        _groq_substitute[model] = new
        resp = create(new)
    for chunk in resp:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def _stream_openai(system, user, model, max_tokens):
    import requests
    base = config.LLM_BASE_URL.rstrip("/")
    if not base:
        raise RuntimeError("LLM_BASE_URL is not set")
    model = model or config.LLM_MODEL
    headers = {"Content-Type": "application/json"}
    if config.llm_api_key():
        headers["Authorization"] = f"Bearer {config.llm_api_key()}"
    body = {"model": model, "stream": True, "temperature": config.LLM_TEMPERATURE,
            "max_tokens": _token_budget(model, max_tokens),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if "groq.com" in base:
        body.update(reasoning_extras(model))
    try:
        r = requests.post(f"{base}/chat/completions", json=body, headers=headers,
                          timeout=config.LLM_TIMEOUT, stream=True)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"cannot reach LLM endpoint {base}: {type(e).__name__}") from None
    if r.status_code >= 400:
        text = r.text
        if _looks_like_missing_model(text):
            raise RuntimeError(model_unavailable_message(model, text, "LLM_MODEL"))
        raise RuntimeError(f"LLM endpoint returned HTTP {r.status_code}: {text[:300]}")
    ctype = r.headers.get("Content-Type", "")
    if "text/event-stream" not in ctype:          # endpoint ignored stream=True
        content = r.json()["choices"][0]["message"]["content"]
        if content:
            yield content
        return
    import json as _json
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = _json.loads(data)["choices"][0].get("delta", {}).get("content")
        except (ValueError, KeyError, IndexError):
            continue
        if delta:
            yield delta


def _stream_ollama(system, user, model, max_tokens):
    import requests, json as _json
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    try:
        r = requests.post(f"{host}/api/chat", stream=True, timeout=600, json={
            "model": model, "stream": True,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0.2, "num_predict": max_tokens}})
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach Ollama at {host}. Is it running? Try: ollama serve")
    for line in r.iter_lines(decode_unicode=True):
        if line:
            piece = _json.loads(line).get("message", {}).get("content")
            if piece:
                yield piece


STREAMERS = {"groq": _stream_groq, "openai": _stream_openai, "ollama": _stream_ollama}


def stream_complete(system, user, backend="auto", model=None, max_tokens=1200):
    """Yield the reply in pieces as it is generated."""
    order = auto_order() if backend == "auto" else [backend]
    errors = []
    for n, name in enumerate(order):
        started = False
        try:
            for piece in STREAMERS[name](system, user, (model if n == 0 else None) or DEFAULT_MODELS[name],
                                         max_tokens):
                started = True
                yield piece
            return
        except Exception as e:
            if started:
                raise
            errors.append(f"  {name}: {e}")
    raise RuntimeError("All LLM backends failed.\n" + "\n".join(errors))


def stream_answer(user_prompt, backend="auto", model=None, detail="normal", language="English",
                  max_tokens=1200, evidence_path=False):
    """The grounded teaching-assistant answer (same rules as answer()), streamed."""
    system = build_system_prompt(detail, language, evidence_path)
    yield from stream_complete(system, user_prompt, backend, model, max_tokens)


# ---------------------------------------------------------------- vision (PDF pages)
#
# Pages with figures, graphs, tables or formulas are also read by a vision model, which
# writes formulas in LaTeX and describes figures. Groq's vision models change; we use the
# first of these that the account offers (VISION_MODEL in .env overrides it).

VISION_CANDIDATES = ["qwen/qwen3.8-27b", "meta-llama/llama-4-scout-17b-16e-instruct",
                     "meta-llama/llama-4-maverick-17b-128e-instruct"]
_vision_choice = {}


def vision_model():
    """(backend, model) able to read images, or (None, None)."""
    if "v" in _vision_choice:
        return _vision_choice["v"]
    choice = (None, None)
    if os.getenv("VISION_MODEL"):
        choice = ("openai" if config.LLM_BASE_URL else "groq", os.getenv("VISION_MODEL"))
    elif config.LLM_BASE_URL:
        choice = ("openai", config.LLM_MODEL)          # assume the configured model sees images
    elif groq_key():
        try:
            from groq import Groq
            served = {m.id for m in Groq(api_key=groq_key(), max_retries=2).models.list().data}
            name = next((m for m in VISION_CANDIDATES if m in served), None)
            choice = ("groq", name) if name else (None, None)
        except Exception:
            choice = ("groq", VISION_CANDIDATES[0])
    _vision_choice["v"] = choice
    return choice


def describe_image(image_bytes, prompt, max_tokens=1500, mime="image/jpeg"):
    """What a vision model reads in an image (raises if no vision model is available)."""
    import base64
    backend, model = vision_model()
    if not model:
        raise RuntimeError("no vision model available (set VISION_MODEL in .env)")
    url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
    if backend == "groq":
        from groq import Groq
        resp = Groq(api_key=groq_key(), max_retries=5).chat.completions.create(
            model=model, messages=messages, temperature=0.1, max_tokens=max_tokens)
        text = resp.choices[0].message.content or ""
    else:
        import requests
        headers = {"Content-Type": "application/json"}
        if config.llm_api_key():
            headers["Authorization"] = f"Bearer {config.llm_api_key()}"
        r = requests.post(f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions", headers=headers,
                          timeout=config.LLM_TIMEOUT,
                          json={"model": model, "messages": messages, "temperature": 0.1,
                                "max_tokens": max_tokens})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
