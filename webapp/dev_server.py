"""Local dev server that mimics the production routing for webapp/.

Serves index.html with the files it loads, and dispatches /api/search +
/api/recommend to the same `_reco` engine the API functions use — so you can
test the whole UI without deploying. /api/anysong/* is passed on to the engine
at SOUNDALIKE_ENGINE_URL (default: production), as tools/mobile-dev-server.js
does. Not used in production (the gateway runs api/*.py directly).

    set SOUNDALIKE_INDEX_PATH=../src/soundalike/data/deepvibe_index.npz
    python webapp/dev_server.py
"""
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).parent / "api"))
os.environ.setdefault(
    "SOUNDALIKE_INDEX_PATH",
    str(Path(__file__).resolve().parents[1] / "src" / "soundalike" / "data" / "deepvibe_index.npz"),
)
from _reco import get_recommender  # noqa: E402
from _search import get_library_size, get_search_catalog  # noqa: E402

WEBAPP = Path(__file__).parent
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/search.js": ("search.js", "text/javascript; charset=utf-8"),
    "/clip-tap.js": ("clip-tap.js", "text/javascript; charset=utf-8"),
    "/vendor/lame/WasmMediaEncoder.min.js": (
        "vendor/lame/WasmMediaEncoder.min.js", "text/javascript; charset=utf-8"),
    "/vendor/lame/mp3.wasm": ("vendor/lame/mp3.wasm", "application/wasm"),
}
ENGINE_PREFIX = "/api/anysong/"
ENGINE_URL = os.environ.get(
    "SOUNDALIKE_ENGINE_URL", "https://soundalike.yassin.app/api/anysong"
).rstrip("/")


def _split(q):
    for sep in (" — ", " – ", " :: ", " - ", " by "):
        if sep in q:
            a, b = q.split(sep, 1)
            return a.strip(), b.strip()
    return q.strip(), ""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, content_type, b):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _json(self, code, obj):
        self._send(code, "application/json", json.dumps(obj).encode())

    def _engine(self, u, body=None):
        url = f"{ENGINE_URL}/{u.path[len(ENGINE_PREFIX):]}" + (f"?{u.query}" if u.query else "")
        headers = {"User-Agent": "soundalike-dev-server"}
        if body is not None:
            headers["Content-Type"] = self.headers.get("Content-Type", "application/octet-stream")
        request = urllib.request.Request(url, data=body, headers=headers)
        try:
            try:
                answer = urllib.request.urlopen(request, timeout=60)
            except urllib.error.HTTPError as error:
                answer = error
            with answer:
                code, content_type = answer.status, answer.headers.get("Content-Type", "application/json")
                b = answer.read()
        except OSError:
            return self._json(502, {"ok": False, "error": "upstream"})
        self._send(code, content_type, b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in PAGES:
            name, content_type = PAGES[u.path]
            self._send(200, content_type, (WEBAPP / name).read_bytes())
        elif u.path.startswith(ENGINE_PREFIX):
            self._engine(u)
        elif u.path == "/api/search":
            q = parse_qs(u.query).get("q", [""])[0]
            results = get_search_catalog().search(q, 8) if q else []
            self._json(200, {"ok": True, "results": results})
        elif u.path == "/api/stats":
            from _reco import _INDEX_VERSION
            self._json(200, {"ok": True, "library_size": get_library_size(),
                             "version": _INDEX_VERSION})
        elif u.path == "/api/preview":
            tid = parse_qs(u.query).get("id", [""])[0]
            if not tid.isdigit():
                return self._json(400, {"ok": False, "error": "bad id"})
            try:
                with urllib.request.urlopen(f"https://api.deezer.com/track/{tid}", timeout=15) as r:
                    d = json.loads(r.read().decode())
                self._json(200, {"ok": bool(d.get("preview")), "preview": d.get("preview", ""),
                                 "cover": (d.get("album") or {}).get("cover_medium", "")})
            except Exception:
                self._json(502, {"ok": False, "error": "deezer"})
        else:
            self._json(404, {"ok": False})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(n)
        if u.path.startswith(ENGINE_PREFIX):
            # A clip of the listener's audio (/api/anysong/excerpt) is not JSON.
            self._engine(u, body)
        elif u.path == "/api/recommend":
            data = json.loads(body) if body else {}
            reco = get_recommender()
            row = data.get("row")
            if row is None:
                t, a = _split(data.get("query", ""))
                row = reco.find_row(t, a)
                if row is None:
                    return self._json(422, {"ok": False, "error": "not in hosted library"})
            self._json(200, reco.recommend(int(row), n=int(data.get("n", 20)),
                                           diversity=float(data.get("diversity", 0.15))))
        else:
            self._json(404, {"ok": False})


if __name__ == "__main__":
    print("Loading search catalog...")
    get_search_catalog()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8788
    print(f"webapp dev server at http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
