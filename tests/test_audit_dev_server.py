"""The local dev server must serve everything the home page asks for."""

import importlib.util
import json
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

WEBAPP = Path(__file__).resolve().parents[1] / "webapp"


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class _Engine(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def _answer(self, body=b""):
        self.seen.append((self.command, self.path, self.headers.get("Content-Type"), body))
        answer = json.dumps({"tracks": []}).encode()
        self.send_response(429 if "busy" in self.path else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def do_GET(self):
        self._answer()

    def do_POST(self):
        self._answer(self.rfile.read(int(self.headers["Content-Length"])))


@pytest.fixture
def site(monkeypatch):
    _Engine.seen.clear()
    engine, engine_url = _serve(_Engine)
    monkeypatch.setenv("SOUNDALIKE_ENGINE_URL", f"{engine_url}/api/anysong/")
    monkeypatch.syspath_prepend(str(WEBAPP / "api"))
    spec = importlib.util.spec_from_file_location("audit_dev_server", WEBAPP / "dev_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server, url = _serve(module.H)
    yield url
    for running in (server, engine):
        running.shutdown()
        running.server_close()


def test_every_local_file_the_home_page_loads_is_served(site):
    sources = "".join(
        (WEBAPP / name).read_text(encoding="utf-8") for name in ("index.html", "search.js")
    )
    assets = set(re.findall(r'"(/[\w./-]+\.(?:js|wasm))"', sources))
    assert {"/search.js", "/clip-tap.js", "/vendor/lame/mp3.wasm"} <= assets
    for asset in sorted(assets):
        with urllib.request.urlopen(site + asset, timeout=10) as response:
            assert response.read() == (WEBAPP / asset[1:]).read_bytes()


def test_engine_requests_are_forwarded_with_query_body_and_status(site):
    with urllib.request.urlopen(f"{site}/api/anysong/search?limit=8&q=a%20b", timeout=10) as response:
        assert json.load(response) == {"tracks": []}
    clip = b"\xff\xfb\x90not json"
    request = urllib.request.Request(
        f"{site}/api/anysong/excerpt?id=1", data=clip, headers={"Content-Type": "audio/mpeg"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(f"{site}/api/anysong/busy", timeout=10)
    assert refused.value.code == 429
    assert _Engine.seen == [
        ("GET", "/api/anysong/search?limit=8&q=a%20b", None, b""),
        ("POST", "/api/anysong/excerpt?id=1", "audio/mpeg", clip),
        ("GET", "/api/anysong/busy", None, b""),
    ]
