"""The cross-platform launcher: install steps per OS, .env handling, Drive detection, wizard, Colab link."""

import importlib
import sys
from pathlib import Path

import pytest

import start


REAL_ENV = Path(start.__file__).resolve().parent / ".env"


@pytest.fixture(autouse=True)
def never_touch_real_env():
    before = REAL_ENV.read_bytes() if REAL_ENV.exists() else None
    yield
    after = REAL_ENV.read_bytes() if REAL_ENV.exists() else None
    assert before == after, "a test modified the real project .env"


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """Point the launcher at a throw-away project folder."""
    monkeypatch.setattr(start, "ROOT", tmp_path)
    monkeypatch.setattr(start, "VENV", tmp_path / ".venv")
    monkeypatch.setattr(start, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(start, "MARKER", tmp_path / ".venv" / ".leap-installed")
    (tmp_path / "requirements.txt").write_text("numpy\n")
    return tmp_path


# ---------------------------------------------------------------- .env

def test_update_env_keeps_other_lines_and_quotes(proj):
    f = proj / ".env"
    f.write_text("# my notes\nGROQ_API_KEY=old\n# LLM_MODEL=commented\nOTHER=keep me\n")
    start.update_env({"GROQ_API_KEY": "gsk_new", "LLM_MODEL": "gpt 4o", "LEAP_HISTORY_DIR": "/a b/c"}, f)
    text = f.read_text()
    assert "# my notes" in text and "OTHER=keep me" in text
    assert "GROQ_API_KEY=gsk_new" in text and "old" not in text
    assert 'LLM_MODEL="gpt 4o"' in text and "commented" not in text          # uncommented in place
    assert start.read_env(f)["LEAP_HISTORY_DIR"] == "/a b/c"
    start.update_env({"GROQ_API_KEY": "gsk_new"}, f)
    assert f.read_text().count("GROQ_API_KEY") == 1                          # idempotent


def test_new_env_starts_from_example(proj):
    (proj / ".env.example").write_text("# Groq key\nGROQ_API_KEY=gsk_paste_your_key_here\n# LLM_MODEL=x\n")
    start.update_env({"GROQ_API_KEY": "gsk_real"})
    text = (proj / ".env").read_text()
    assert "# Groq key" in text and "GROQ_API_KEY=gsk_real" in text


def test_is_configured():
    assert not start.is_configured({})
    assert not start.is_configured({"GROQ_API_KEY": "gsk_paste_your_key_here"})
    assert start.is_configured({"GROQ_API_KEY": "gsk_x"})
    assert start.is_configured({"LLM_BASE_URL": "https://x/v1"})
    assert start.is_configured({"LLM_BACKEND": "ollama"})


# ---------------------------------------------------------------- install per OS

@pytest.mark.parametrize("os_name,expect_index", [("linux", True), ("windows", True), ("mac", False)])
def test_install_uses_right_torch_build(proj, monkeypatch, os_name, expect_index):
    monkeypatch.setattr(start, "MAC", os_name == "mac")
    monkeypatch.setattr(start, "WINDOWS", os_name == "windows")
    calls = []
    monkeypatch.setattr(start.venv, "create", lambda d, with_pip: (Path(d) / ("Scripts" if os_name == "windows" else "bin")).mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(start, "venv_python", lambda: proj / ".venv" / "py")
    monkeypatch.setattr(start, "pip", lambda *a: calls.append(a) or 0)
    assert start.install() is True
    torch = next(c for c in calls if c[:2] == ("install", "torch"))
    assert (start.TORCH_CPU_INDEX in torch) == expect_index
    assert ("install", "-r", str(proj / "requirements.txt")) in calls
    calls.clear()
    assert start.install() is False and calls == []                          # nothing changed: skipped
    (proj / "requirements.txt").write_text("numpy\nnew-package\n")
    assert start.install() is True                                           # requirements changed


def test_install_failure_explains_the_network(proj, monkeypatch, capsys):
    monkeypatch.setattr(start, "MAC", False)
    monkeypatch.setattr(start.venv, "create", lambda d, with_pip: None)
    monkeypatch.setattr(start, "venv_python", lambda: proj / "py")
    monkeypatch.setattr(start, "pip", lambda *a: 1)
    with pytest.raises(SystemExit):
        start.install()
    out = capsys.readouterr().out
    assert "proxy" in out.lower() and "--colab" in out


def test_missing_venv_module_is_explained(proj, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("ensurepip is not available")
    monkeypatch.setattr(start.venv, "create", boom)
    monkeypatch.setattr(start, "venv_python", lambda: proj / "nope")
    with pytest.raises(SystemExit, match="python3-venv|python.org"):
        start.install()


# ---------------------------------------------------------------- ffmpeg

def test_bundled_ffmpeg_when_missing(proj, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(start.shutil, "which", lambda n: None)
    assert start.ensure_ffmpeg() == "bundled"
    exe = proj / ".leap" / "bin" / ("ffmpeg.exe" if start.WINDOWS else "ffmpeg")
    assert exe.exists() and str(exe.parent) in start.os.environ["PATH"]
    import subprocess
    assert subprocess.run([str(exe), "-version"], capture_output=True).returncode == 0


def test_system_ffmpeg_preferred(proj, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda n: "/usr/bin/ffmpeg")
    assert start.ensure_ffmpeg() == "system"


# ---------------------------------------------------------------- Google Drive

def test_find_google_drive_mac(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "MAC", True)
    monkeypatch.setattr(start, "WINDOWS", False)
    d = tmp_path / "Library" / "CloudStorage" / "GoogleDrive-me@gmail.com" / "My Drive"
    d.mkdir(parents=True)
    assert start.find_google_drive(tmp_path) == [d]


def test_find_google_drive_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "MAC", False)
    monkeypatch.setattr(start, "WINDOWS", False)
    assert start.find_google_drive(tmp_path) == []
    (tmp_path / "GoogleDrive" / "My Drive").mkdir(parents=True)
    assert start.find_google_drive(tmp_path) == [tmp_path / "GoogleDrive" / "My Drive"]


# ---------------------------------------------------------------- wizard

def _inputs(*answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_wizard_groq_with_google_drive(proj, monkeypatch, tmp_path):
    drive = tmp_path / "MyDriveFolder"
    drive.mkdir()
    monkeypatch.setattr(start, "find_google_drive", lambda: [drive])
    tested = []
    values = start.wizard(inp=_inputs("1", "", "2", "n", ""), secret=lambda p: "gsk_secret_123",
                          tester=lambda v: tested.append(v) or (True, "OK"))
    env = start.read_env()
    assert env["GROQ_API_KEY"] == "gsk_secret_123" and tested[0]["GROQ_API_KEY"] == "gsk_secret_123"
    assert env["LEAP_HISTORY_DIR"] == str(drive / "leap-rag" / "history")
    assert env["LEAP_TRANSCRIBE_ENGINE"] == "groq"                           # default with a Groq key
    assert "LEAP_DATA_DIR" not in env


def test_wizard_openai_compatible_retry_then_local_whisper(proj, monkeypatch):
    monkeypatch.setattr(start, "find_google_drive", lambda: [])
    results = iter([(False, "HTTP 401"), (True, "OK")])
    start.wizard(inp=_inputs("2", "https://api.example.com/v1/", "my-model", "t",
                             "2", "https://api.example.com/v1", "my-model",
                             "1", "2", "base"),
                 secret=lambda p: "sk-abc", tester=lambda v: next(results))
    env = start.read_env()
    assert env["LLM_BASE_URL"] == "https://api.example.com/v1" and env["LLM_MODEL"] == "my-model"
    assert env["LEAP_TRANSCRIBE_ENGINE"] == "local" and env["WHISPER_MODEL"] == "base"
    assert "LEAP_HISTORY_DIR" not in env                                     # project folder


def test_wizard_skip_keeps_going(proj, monkeypatch):
    monkeypatch.setattr(start, "find_google_drive", lambda: [])
    start.wizard(inp=_inputs("3", "", "s", "1", "2", ""), secret=lambda p: "",
                 tester=lambda v: (False, "Cannot reach Ollama"))
    env = start.read_env()
    assert "LLM_BACKEND" not in env and env["LEAP_TRANSCRIBE_ENGINE"] == "local"


# ---------------------------------------------------------------- colab link

@pytest.mark.parametrize("remote", ["https://github.com/student/leap-rag.git", "git@github.com:student/leap-rag.git",
                                    "https://github.com/student/leap-rag"])
def test_colab_url(remote):
    assert start.colab_url(remote, "main") == \
        "https://colab.research.google.com/github/student/leap-rag/blob/main/colab/LEAP_RAG_Colab.ipynb"


def test_colab_url_not_github():
    assert start.colab_url("https://gitlab.com/x/y.git", "main") is None


def test_wizard_stops_cleanly_when_input_ends(proj, monkeypatch):
    monkeypatch.setattr(start, "find_google_drive", lambda: [])

    def no_more(prompt=""):
        raise EOFError

    def secret_eof(prompt):
        raise EOFError
    with pytest.raises(SystemExit, match="start.py --setup"):
        start.wizard(inp=no_more, secret=secret_eof, tester=lambda v: (True, "OK"))


def test_wizard_gives_up_retrying_after_three_failures(proj, monkeypatch):
    monkeypatch.setattr(start, "find_google_drive", lambda: [])
    calls = []
    start.wizard(inp=_inputs("1", "", "t", "1", "", "t", "1", "", "1", "1"), secret=lambda p: "gsk_bad",
                 tester=lambda v: calls.append(1) or (False, "invalid key"))
    assert len(calls) == 3 and start.read_env()["GROQ_API_KEY"] == "gsk_bad"


@pytest.mark.parametrize("flags,app", [([], "server.py"), (["--classic"], "chat_app.py"), (["--console"], "app.py")])
def test_which_app_opens(monkeypatch, flags, app):
    opened = {}
    monkeypatch.setattr(start, "in_project_venv", lambda: True)
    monkeypatch.setattr(start, "check_python", lambda: None)
    monkeypatch.setattr(start, "ensure_ffmpeg", lambda: "system")
    monkeypatch.setattr(start, "is_configured", lambda env=None: True)
    monkeypatch.setattr(start, "launch", lambda a, port, browser: opened.update(app=a) or 0)
    monkeypatch.setattr(start.os, "chdir", lambda p: None)
    assert start.main(flags + ["--no-browser"]) == 0 and opened["app"] == app


def test_the_react_app_is_built_and_shipped():
    dist = start.ROOT / "web" / "dist"
    assert (dist / "index.html").exists() and list((dist / "assets").glob("*.js"))
