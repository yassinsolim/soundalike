"""HTTP function: POST /api/recommend

Body: {"query": "Title - Artist"}  or  {"row": <int>}  plus optional
      {"n", "alpha", "diversity", "max_per_artist"}.

Returns library-mode soundalikes (numpy only, no torch). Only songs already in
the 272,853-song library can be seeded here; the desktop app (`soundalike serve`) handles
arbitrary songs via on-the-fly neural embedding.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reco import get_recommender


def _split(q):
    q = (q or "").strip()
    for sep in (" — ", " – ", " :: ", " - ", " by "):
        if sep in q:
            a, b = q.split(sep, 1)
            return a.strip(), b.strip()
    return q, ""


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        except (ValueError, TypeError):
            data = None
        if not isinstance(data, dict):
            return self._send(400, {"ok": False, "error": "bad JSON body"})
        try:
            row = None if data.get("row") is None else int(data["row"])
            n = int(data.get("n", 20))
            alpha = None if data.get("alpha") is None else float(data["alpha"])
            diversity = float(data.get("diversity", 0.15))
            max_per_artist = int(data.get("max_per_artist", 1))
            valid = (
                1 <= n <= 100
                and (alpha is None or 0 <= alpha <= 1)
                and 0 <= diversity <= 1
                and max_per_artist >= 0
            )
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            return self._send(
                400, {"ok": False, "error": "invalid recommendation parameters"}
            )
        try:
            reco = get_recommender()
            if row is None:
                title, artist = _split(str(data.get("query") or ""))
                if not title:
                    return self._send(400, {"ok": False, "error": "empty query"})
                row = reco.find_row(title, artist)
                if row is None:
                    return self._send(422, {
                        "ok": False,
                        "error": f"“{title}” isn't in the hosted library. "
                                 "The hosted demo covers 272,853 songs; for anything else, "
                                 "run the desktop app (soundalike serve).",
                    })
            elif not 0 <= row < len(reco.track_ids):
                return self._send(400, {"ok": False, "error": "unknown song row"})
            res = reco.recommend(
                row, n=n, alpha=alpha, diversity=diversity,
                max_per_artist=max_per_artist)
            self._send(200, res)
        except Exception as e:
            self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
