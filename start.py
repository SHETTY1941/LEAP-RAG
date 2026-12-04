#!/usr/bin/env python3
"""
LEAP-RAG launcher - the same one command on Windows, macOS and Linux.

    python start.py                 first time: install + setup, then open the chat app
    python start.py --setup         change the AI service or where chats are kept
    python start.py --check         check that everything works
    python start.py --add FILE|URL  add a lecture (video/audio file or YouTube link)
    python start.py --classic       the Streamlit version of the chat (instead of the React app)
    python start.py --console       open the research console instead of the chat
    python start.py --colab         open this project in Google Colab (no install)
    python start.py --reinstall     reinstall the packages

On Windows you can also double-click start.bat, on macOS start.command.
Use "python3" instead of "python" on macOS/Linux if "python" is not found.

What happens the first time:
  1. a private environment (.venv) is created and the packages are installed
     (the right PyTorch build for your system; nothing is installed system-wide)
  2. if ffmpeg is missing, a bundled copy is used - no admin rights needed
  3. a short setup asks which AI service writes the answers (Groq, any
     OpenAI-compatible service, or Ollama offline), tests your key, and saves
     it in .env (never printed); then where to keep your chats - this
     computer, your Google Drive folder, or any folder
  4. the search models are downloaded once (~220 MB)
  5. the chat opens in your browser
"""

import argparse
import getpass
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
ENV_FILE = ROOT / ".env"
MARKER = VENV / ".leap-installed"
WINDOWS = os.name == "nt"
MAC = sys.platform == "darwin"
SUPPORTED = ((3, 10), (3, 13))
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def say(msg=""):
    print(msg, flush=True)


def venv_python():
    return VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def in_project_venv():
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


# ---------------------------------------------------------------- python + install

def check_python():
    v = sys.version_info[:2]
    if v < SUPPORTED[0]:
        sys.exit(f"LEAP-RAG needs Python 3.10 or newer; this is {platform.python_version()}.\n"
                 f"Install Python 3.12 from https://www.python.org/downloads/ "
                 f"(on Windows tick 'Add python.exe to PATH'), then run this again.")
    if v > SUPPORTED[1]:
        say(f"Note: Python {platform.python_version()} is newer than tested (3.10-3.13). "
            f"If installing fails, install Python 3.12.")


def requirements_hash():
    data = (ROOT / "requirements.txt").read_bytes() + platform.platform().encode()
    return hashlib.sha1(data).hexdigest()


NETWORK_HELP = """
Installing failed. This is almost always the network, not the project:
  - On college/office Wi-Fi a proxy often blocks downloads ("ProxyError", "407").
    Use a mobile hotspot, or set your proxy first, e.g.
      Windows:     set HTTPS_PROXY=http://user:password@proxy:port
      macOS/Linux: export HTTPS_PROXY=http://user:password@proxy:port
  - Check that you are online, then run this again (finished parts are kept).
No install at all: python start.py --colab  (runs the project in Google Colab)."""


def pip(*args):
    return subprocess.run([str(venv_python()), "-m", "pip", *args, "--disable-pip-version-check"]).returncode


def install(force=False):
    """Create .venv and install everything. Skipped when nothing changed."""
    if not venv_python().exists():
        say("Creating a private Python environment in .venv ...")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as e:
            shutil.rmtree(VENV, ignore_errors=True)
            hint = ("Ubuntu/Debian: sudo apt install -y python3-venv" if sys.platform.startswith("linux")
                    else "reinstall Python from https://www.python.org/downloads/")
            sys.exit(f"Could not create the Python environment ({e}).\nFix: {hint}, then run this again.")
    if MARKER.exists() and MARKER.read_text().strip() == requirements_hash() and not force:
        return False
    say("\nInstalling the packages (first time: 5-15 minutes, about 1 GB) ...")
    pip("install", "--upgrade", "pip")
    if MAC:
        ok = pip("install", "torch") == 0                       # macOS wheels are CPU/Apple GPU
    else:
        ok = pip("install", "torch", "--index-url", TORCH_CPU_INDEX) == 0   # avoids ~3 GB of CUDA
        if not ok:
            say("The small CPU build of PyTorch could not be downloaded; trying the default one ...")
            ok = pip("install", "torch") == 0
    if ok:
        ok = pip("install", "-r", str(ROOT / "requirements.txt")) == 0
    if not ok:
        say(NETWORK_HELP)
        sys.exit(1)
    MARKER.write_text(requirements_hash())
    return True


# ---------------------------------------------------------------- ffmpeg

def ensure_ffmpeg():
    """Use the system ffmpeg if there is one, otherwise a bundled copy (no admin rights)."""
    bindir = ROOT / ".leap" / "bin"
    exe = bindir / ("ffmpeg.exe" if WINDOWS else "ffmpeg")
    if not exe.exists() and shutil.which("ffmpeg"):
        return "system"
    if not exe.exists():
        try:
            import imageio_ffmpeg
        except ImportError:
            say("ffmpeg is not installed and the bundled copy is missing - run: python start.py --reinstall")
            return None
        say("ffmpeg not found on this computer - using the bundled copy.")
        bindir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), exe)
        exe.chmod(0o755)
    os.environ["PATH"] = str(bindir) + os.pathsep + os.environ.get("PATH", "")
    return "bundled"


# ---------------------------------------------------------------- .env

def read_env(path=None):
    path = Path(path or ENV_FILE)
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$", line)
            if m and not line.lstrip().startswith("#"):
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                values[m.group(1)] = v
    return values


def _quote(v):
    v = str(v)
    return f'"{v}"' if re.search(r"[\s#\"']", v) else v


def update_env(values, path=None):
    """Set keys in .env, keeping every other line (comments, other settings) as it was."""
    path = Path(path or ENV_FILE)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines and (ROOT / ".env.example").exists() and path == Path(ENV_FILE):
        lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    done = set()
    out = []
    for line in lines:
        m = re.match(r"\s*#?\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        key = m.group(1) if m else None
        if key in values and key not in done:
            out.append(f"{key}={_quote(values[key])}")
            done.add(key)
        else:
            out.append(line)
    for key, v in values.items():
        if key not in done:
            out.append(f"{key}={_quote(v)}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    if not WINDOWS:
        try:
            path.chmod(0o600)                 # the file holds your API key
        except OSError:
            pass


def is_configured(env=None):
    if env is None:                      # .env, plus settings already in the environment
        env = {**{k: v for k, v in os.environ.items()
                  if k in ("GROQ_API_KEY", "LLM_BASE_URL", "LLM_BACKEND")}, **read_env()}
    groq = env.get("GROQ_API_KEY", "")
    return bool((groq and "paste_your" not in groq) or env.get("LLM_BASE_URL")
                or env.get("LLM_BACKEND") == "ollama")


# ---------------------------------------------------------------- Google Drive

def find_google_drive(home=None):
    """Folders where Google Drive for desktop (or a sync tool) keeps 'My Drive'."""
    home = Path(home or Path.home())
    found = []
    if WINDOWS:
        for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
            p = Path(f"{letter}:/My Drive")
            if p.is_dir():
                found.append(p)
        found += [p for p in (home / "Google Drive" / "My Drive", home / "My Drive") if p.is_dir()]
    elif MAC:
        found += sorted(home.glob("Library/CloudStorage/GoogleDrive-*/My Drive"))
        found += [p for p in (home / "Google Drive" / "My Drive",) if p.is_dir()]
    else:
        for name in ("GoogleDrive", "Google Drive", "google-drive", "gdrive"):
            p = home / name
            if p.is_dir():
                found.append(p / "My Drive" if (p / "My Drive").is_dir() else p)
    unique = []
    for p in found:
        if p not in unique:
            unique.append(p)
    return unique


# ---------------------------------------------------------------- setup wizard

class SetupCancelled(SystemExit):
    pass


CANCEL_MSG = ("\nSetup stopped (no more input). Run  python start.py --setup  in a terminal "
              "to finish it - your other settings are kept.")


def ask(prompt, default=None, choices=None, inp=input):
    hint = f" [{default}]" if default else ""
    for _ in range(5):
        try:
            answer = inp(f"{prompt}{hint}: ").strip()
        except (EOFError, KeyboardInterrupt):
            if default is not None and (not choices or default in choices):
                return default
            raise SetupCancelled(CANCEL_MSG)
        answer = answer or (default or "")
        if not choices or answer in choices:
            return answer
        say(f"  Please type one of: {', '.join(choices)}")
    raise SetupCancelled(CANCEL_MSG)


def _secret(secret, prompt):
    try:
        return secret(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise SetupCancelled(CANCEL_MSG)


def test_llm(values):
    """Send a tiny request with the chosen settings. Returns (ok, message)."""
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        import importlib
        import config
        import llm
        importlib.reload(config)
        importlib.reload(llm)
        backend = values.get("LLM_BACKEND", "auto")
        out = llm.complete("You are a test endpoint.", "Reply with exactly: OK", backend=backend,
                           max_tokens=5)
        return True, f"it answered: {out.strip()[:30]!r}"
    except Exception as e:
        return False, str(e).splitlines()[0][:200]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def wizard(inp=input, secret=getpass.getpass, tester=test_llm):
    env = read_env()
    say("\n=== LEAP-RAG setup ===  (press Enter to accept the [default])\n")
    say("1. Which AI service should write the answers?")
    say("   1) Groq - free, fast. Get a key at https://console.groq.com/keys")
    say("   2) Another OpenAI-compatible service (OpenAI, OpenRouter, Together, LM Studio, ...)")
    say("   3) Ollama on this computer - offline, no key (install from https://ollama.com)")
    attempts = 0
    while True:
        attempts += 1
        choice = ask("Choose 1, 2 or 3", "1", ["1", "2", "3"], inp)
        values = {}
        if choice == "1":
            key = _secret(secret, "   Paste your Groq API key (it stays hidden): ")
            if not key and is_configured(env) and env.get("GROQ_API_KEY"):
                key = env["GROQ_API_KEY"]
                say("   (keeping the key you saved before)")
            values = {"GROQ_API_KEY": key, "LLM_BASE_URL": "", "LLM_BACKEND": "auto"}
            model = ask("   Model (Enter = Groq's recommended model)", "", inp=inp)
            if model:
                values["GROQ_MODEL"] = model
        elif choice == "2":
            base = ask("   Base URL ending in /v1 (e.g. https://api.openai.com/v1)", env.get("LLM_BASE_URL"), inp=inp)
            key = _secret(secret, "   API key (it stays hidden; Enter if none): ")
            model = ask("   Model name (e.g. gpt-4o-mini)", env.get("LLM_MODEL"), inp=inp)
            values = {"LLM_BASE_URL": base.rstrip("/"), "LLM_API_KEY": key, "LLM_MODEL": model,
                      "LLM_BACKEND": "auto"}
        else:
            host = ask("   Ollama address", env.get("OLLAMA_HOST", "http://localhost:11434"), inp=inp)
            values = {"OLLAMA_HOST": host, "LLM_BACKEND": "ollama", "LLM_BASE_URL": ""}
            say("   Tip: run  ollama pull qwen2.5:3b-instruct  once to download the model.")
        say("   Testing ...")
        ok, msg = tester(values)
        if ok:
            say(f"   ✓ Works - {msg}")
            break
        say(f"   ✗ That did not work: {msg}")
        if attempts >= 3:
            say("   Keeping these settings for now - run  python start.py --setup  to change them.")
            break
        again = ask("   Try again (t), keep these settings anyway (k), or skip for now (s)?", "t",
                    ["t", "k", "s"], inp)
        if again == "k":
            break
        if again == "s":
            values = {}
            break

    say("\n2. Where should your chats be saved?")
    drives = find_google_drive()
    opts = ["1) In this project folder"]
    if drives:
        opts.append(f"2) In your Google Drive ({drives[0]}) - synced by Google Drive for desktop")
    else:
        opts.append("2) In your Google Drive - install 'Google Drive for desktop' first "
                    "(https://www.google.com/drive/download/), then choose this")
    opts.append("3) In another folder")
    for o in opts:
        say("   " + o)
    where = ask("Choose 1, 2 or 3", "1", ["1", "2", "3"], inp)
    base = None
    if where == "2":
        if drives:
            base = Path(drives[0])
        else:
            typed = ask("   Path of your Google Drive folder ('My Drive')", "", inp=inp)
            base = Path(typed).expanduser() if typed else None
    elif where == "3":
        typed = ask("   Folder path", "", inp=inp)
        base = Path(typed).expanduser() if typed else None
    if base is not None:
        if not base.exists():
            say(f"   {base} does not exist - keeping chats in the project folder.")
        else:
            target = base / "leap-rag"
            values["LEAP_HISTORY_DIR"] = str(target / "history")
            also = ask("   Keep your processed lectures there too, to use them on another "
                       "computer? (y/n)", "n", ["y", "n"], inp)
            if also == "y":
                values["LEAP_DATA_DIR"] = str(target / "data")
                values["LEAP_INDEX_ROOT"] = str(target)
            say(f"   Chats will be saved in {target / 'history'}")

    say("\n3. How should lectures be transcribed?")
    has_groq = bool(values.get("GROQ_API_KEY") or (env.get("GROQ_API_KEY") and "paste_your" not in env["GROQ_API_KEY"]))
    default = "1" if has_groq else "2"
    say("   1) Groq Whisper - about a minute per lecture (uses your Groq key)")
    say("   2) Whisper on this computer - offline, slower (roughly the lecture's length on a laptop)")
    eng = ask("Choose 1 or 2", default, ["1", "2"], inp)
    values["LEAP_TRANSCRIBE_ENGINE"] = "groq" if eng == "1" else "local"
    if eng == "2":
        values["WHISPER_MODEL"] = ask("   Whisper model: tiny, base, small", env.get("WHISPER_MODEL", "small"),
                                      ["tiny", "base", "small", "medium"], inp)
    update_env(values)
    say(f"\nSaved your settings in {ENV_FILE.name} (your key is not shown anywhere).")
    return values


# ---------------------------------------------------------------- models, app, colab

def download_models():
    say("\nDownloading the search models (one time, about 220 MB) ...")
    try:
        import config
        from embedders import EMBED_MODELS, load_embedder
        load_embedder(EMBED_MODELS.get(config.EMBED_KEY, EMBED_MODELS["en"])["name"])
        from sentence_transformers import CrossEncoder
        CrossEncoder(config.RERANKER_MODEL)
        say("   ✓ models ready")
    except Exception as e:
        say(f"   (not downloaded now: {str(e).splitlines()[0][:120]} - they will download on first use)")


def launch(app="server.py", port=8501, browser=True):
    """server.py = the React chat app (default); chat_app.py / app.py = the Streamlit apps."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if app == "server.py":
        cmd = [sys.executable, "server.py", "--port", str(port)]
        health = "/api/health"                 # answers at once; the page shows loading progress
    else:
        cmd = [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(port),
               "--server.headless", "true"]    # headless: no first-run e-mail prompt
        health = "/_stcore/health"
    url = f"http://localhost:{port}"

    def open_when_ready():
        for i in range(240):
            try:
                if urllib.request.urlopen(f"{url}{health}", timeout=2).status == 200:
                    say(f"\n  LEAP-RAG is open at {url}   (close it with Ctrl+C here)\n")
                    if browser:
                        webbrowser.open(url)
                    return
            except Exception:
                time.sleep(1)
                if i == 30:
                    say(f"  still starting ... you can also open {url} in your browser yourself")
        say(f"  The app did not answer at {url}. Check the messages above, or send them for help.")
    say(f"\nStarting LEAP-RAG ({'web app' if app == 'server.py' else app}) ...")
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        return subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    except KeyboardInterrupt:
        say("\nStopped.")
        return 0


def colab_url(remote=None, branch=None):
    """The Colab link for colab/LEAP_RAG_Colab.ipynb in this GitHub repo, or None."""
    if remote is None:
        try:
            remote = subprocess.run(["git", "config", "--get", "remote.origin.url"], cwd=str(ROOT),
                                    capture_output=True, text=True).stdout.strip()
            branch = branch or subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT),
                                              capture_output=True, text=True).stdout.strip()
        except OSError:
            remote = ""
    m = re.search(r"github\.com[:/]([^/]+)/([^/\s]+?)(?:\.git)?/?$", remote or "")
    if not m:
        return None
    branch = branch if branch and branch != "HEAD" else "main"
    return (f"https://colab.research.google.com/github/{m.group(1)}/{m.group(2)}/blob/"
            f"{branch}/colab/LEAP_RAG_Colab.ipynb")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="LEAP-RAG launcher (Windows, macOS, Linux)")
    ap.add_argument("--setup", action="store_true", help="change the AI service / storage settings")
    ap.add_argument("--check", action="store_true", help="check that everything works")
    ap.add_argument("--add", metavar="FILE_OR_URL", help="add a lecture")
    ap.add_argument("--console", action="store_true", help="open the research console")
    ap.add_argument("--classic", action="store_true", help="the Streamlit chat instead of the React app")
    ap.add_argument("--colab", action="store_true", help="open the project in Google Colab")
    ap.add_argument("--reinstall", action="store_true", help="reinstall the packages")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-launch", action="store_true", help="set up only, do not open the app")
    ap.add_argument("--here", action="store_true",
                    help="use the current Python instead of .venv (advanced; packages must be installed)")
    args = ap.parse_args(argv)

    if args.colab:
        url = colab_url()
        if url:
            say(f"Open this link to run LEAP-RAG in Google Colab:\n  {url}")
            webbrowser.open(url)
        else:
            say("Go to https://colab.research.google.com, choose File > Upload notebook, and pick\n"
                f"  {ROOT / 'colab' / 'LEAP_RAG_Colab.ipynb'}\n"
                "(Once this project is on GitHub, --colab prints a direct link.)")
        return 0

    check_python()
    if not args.here and not in_project_venv():
        install(force=args.reinstall)
        rest = [a for a in (argv if argv is not None else sys.argv[1:]) if a != "--reinstall"]
        return subprocess.run([str(venv_python()), str(Path(__file__).resolve()), *rest],
                              cwd=str(ROOT)).returncode

    # ---- running inside the project environment from here on
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    first_time = not is_configured()
    ensure_ffmpeg()
    if args.setup or first_time:
        wizard()
    if first_time:
        download_models()
    if args.check:
        return subprocess.run([sys.executable, "verify_setup.py"], cwd=str(ROOT)).returncode
    if args.add:
        src = args.add
        engine = read_env().get("LEAP_TRANSCRIBE_ENGINE", "groq" if is_configured() else "local")
        flag = "--url" if re.match(r"https?://", src) else "--file"
        return subprocess.run([sys.executable, "ingest.py", flag, src, "--engine", engine],
                              cwd=str(ROOT)).returncode
    if args.no_launch:
        return 0
    app = "app.py" if args.console else ("chat_app.py" if args.classic else "server.py")
    return launch(app, args.port, not args.no_browser)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nStopped.")
        sys.exit(130)
