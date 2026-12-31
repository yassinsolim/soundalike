"""Regressions in small servers and scripts: the part-match demo, /api/stats, the v17 freeze tool, the installer."""

import importlib.util
import io
import os
import shutil
import socket
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw_status(port: int, target: str) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        connection.sendall(f"GET {target} HTTP/1.0\r\n\r\n".encode())
        return connection.makefile("rb").readline()


def test_part_match_demo_answers_a_malformed_target():
    demo = _load("part_match_demo", ROOT / "demo" / "part-match" / "serve.py")
    server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
    server.handle_error = lambda *args: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert b" 400 " in _raw_status(server.server_port, "http://[")
        assert b" 200 " in _raw_status(server.server_port, "/")
    finally:
        server.shutdown()
        server.server_close()


def test_part_match_demo_sends_no_second_answer_after_a_disconnect(monkeypatch):
    demo = _load("part_match_demo", ROOT / "demo" / "part-match" / "serve.py")
    monkeypatch.setattr(demo, "fetch", lambda url: b'{"preview": "https://cdn.test/a.mp3"}')
    handler = demo.Handler.__new__(demo.Handler)
    handler.path = "/preview?id=1"
    sent = []

    def send(code, body, kind):
        sent.append(code)
        raise ConnectionResetError

    handler._send = send
    with pytest.raises(ConnectionResetError):
        handler.do_GET()
    assert sent == [200]


@pytest.mark.parametrize("fails,status,cache", [(False, b" 200 ", b"public, max-age=300"), (True, b" 500 ", b"no-store")])
def test_library_stats_cache_only_a_good_answer(monkeypatch, fails, status, cache):
    def size():
        if fails:
            raise OSError("index missing")
        return 5

    monkeypatch.setitem(sys.modules, "_search", SimpleNamespace(_INDEX_VERSION="v", get_library_size=size))
    monkeypatch.setattr(sys, "path", list(sys.path))
    stats = _load("stats_under_test", ROOT / "webapp" / "api" / "stats.py")
    handler = stats.handler.__new__(stats.handler)
    handler.request_version, handler.requestline = "HTTP/1.0", "GET /api/stats HTTP/1.0"
    handler.client_address, handler.wfile = ("127.0.0.1", 0), io.BytesIO()
    handler.log_message = lambda *args: None
    handler.do_GET()
    head = handler.wfile.getvalue().split(b"\r\n\r\n")[0]
    assert status in head.splitlines()[0]
    assert b"Cache-Control: " + cache in head.splitlines()


def _freeze_copy(tmp_path, monkeypatch):
    goal = Path(".goals") / "human-quality-recommendations"
    folders = (goal / "protocol-v16-hosted-human-development", goal / "protocol-v17-submission-human-development",
               Path("webapp") / "evaluate", Path("webapp") / "evaluate-v1")
    for folder in folders:
        shutil.copytree(ROOT / folder, tmp_path / folder)
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "freeze_v17_submission.py", tmp_path / "tools")
    module = _load("freeze_v17_under_test", tmp_path / "tools" / "freeze_v17_submission.py")
    monkeypatch.setattr(module, "sign_state", lambda: None)

    def snapshot():
        return {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                for f in folders for p in (tmp_path / f).rglob("*") if p.is_file()}

    return module, snapshot


def test_refreezing_v17_reproduces_the_frozen_audit_and_leaves_the_live_page_alone(tmp_path, monkeypatch):
    module, snapshot = _freeze_copy(tmp_path, monkeypatch)
    before = snapshot()
    module.build()
    after = snapshot()
    assert sorted(after) == sorted(before)
    assert [name for name in before if after[name] != before[name]] == []


def test_v17_freeze_stops_before_writing_when_its_page_changed(tmp_path, monkeypatch):
    module, snapshot = _freeze_copy(tmp_path, monkeypatch)
    page = tmp_path / "webapp" / "evaluate-v1" / "index.html"
    page.write_bytes(page.read_bytes() + b"\n")
    before = snapshot()
    with pytest.raises(RuntimeError, match="v17 evaluator changed"):
        module.build()
    assert snapshot() == before


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="needs Windows PowerShell")
def test_installer_reports_a_python_without_the_packages(tmp_path):
    # Never a working Python here: the script would go on to register the scheduled task.
    python = tmp_path / "python.cmd"
    python.write_text("@echo ModuleNotFoundError: No module named librosa 1>&2\r\n@exit /b 1\r\n", encoding="ascii")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "integrations" / "spicetify" / "install-autostart.ps1"), "-PythonPath", str(python)],
        env={**os.environ, "LOCALAPPDATA": str(tmp_path)}, capture_output=True, text=True, errors="replace",
        timeout=120)
    output = "".join((result.stdout + result.stderr).split())
    assert result.returncode == 1
    assert "NousablePythonenvironmentfound" in output
    assert "NativeCommandError" not in output
