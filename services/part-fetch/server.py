"""``GET /api/anysong/part?id=<Deezer track id>&start=<s>&end=<s>``: the soundalikes of any 10 to 30 second part
of a whole song, for clients that cannot send audio (the Spotify extension, the phone apps).

The song is found, checked and cut by ``partfetch``; the clip then goes to the engine's
``POST /api/anysong/excerpt`` with the track as its seed, and the engine's answer comes back unchanged with one
more key, ``fetch``: where the recording came from and how it was verified. Optional ``k``, ``dedupe``, ``lang``
and ``scene`` are the engine's own. A recording that cannot be verified against the catalog's preview is
refused (404): a wrong recording would be matched as if it were the song.

    python server.py --host <host> --port 8791 --cache /var/cache/soundalike-part-fetch \\
        --engine http://<engine>:8790
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import partfetch
from partfetch import PartError

PATH = "/api/anysong/part"
SEED_MAX = 2**53
PREFETCH_WAIT_S = 60  # how long a part waits for the search its song's info request started


def client_key(address: str) -> str:
    """Whom a request counts against, as in the engine: an IPv6 client is its /64 network, which one subscriber
    usually controls whole, so its addresses do not each get a budget."""
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return address
    if ip.version == 4:
        return str(ip)
    return str(ip.ipv4_mapped or ipaddress.IPv6Network((ip, 64), strict=False))


class Limiter:
    """A token bucket per client (``client_key``)."""

    def __init__(self, per_min: float, burst: int, clock=time.monotonic):
        self.rate, self.burst, self.clock = per_min / 60.0, burst, clock
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, client: str) -> bool:
        client, now = client_key(client), self.clock()
        with self.lock:
            tokens, at = self.buckets.get(client, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - at) * self.rate)
            if len(self.buckets) > 10_000:
                self.buckets = {c: b for c, b in self.buckets.items() if now - b[1] < 600}
            if tokens < 1:
                self.buckets[client] = (tokens, now)
                return False
            self.buckets[client] = (tokens - 1, now)
            return True


def _number(params: dict, name: str, low: float, high: float) -> float:
    try:
        value = float(params[name][0])
    except (KeyError, ValueError):
        raise PartError(400, f"{name} must be a number") from None
    if not low <= value <= high or value != value:
        raise PartError(400, f"{name} must be between {low:g} and {high:g}")
    return value


def engine_params(params: dict) -> dict[str, str]:
    """The engine's own list options, validated: nothing else a client sends goes on."""
    out: dict[str, str] = {}
    if "k" in params:
        out["k"] = str(int(_number(params, "k", 1, 50)))
    if "dedupe" in params:
        out["dedupe"] = str(int(_number(params, "dedupe", 0, 1)))
    if "scene" in params:
        out["scene"] = str(int(_number(params, "scene", 0, 1)))
    if "lang" in params:
        if params["lang"][0] not in ("same", "all"):
            raise PartError(400, "lang must be 'same' or 'all'")
        out["lang"] = params["lang"][0]
    return out


class Service:
    def __init__(self, engine: str, cache: Path, navidrome, per_min: float = 6, max_active: int = 2,
                 make=partfetch.make_part, opener=urllib.request.urlopen, clock=time.monotonic,
                 lookup=partfetch.deezer_track, find=partfetch.find_recording, background=None):
        self.engine, self.cache, self.navidrome = engine.rstrip("/"), Path(cache), navidrome
        self.limiter = Limiter(per_min, max(2, int(per_min // 3)), clock)
        self.info_limiter = Limiter(30, 10, clock)
        self.active = threading.BoundedSemaphore(max_active)
        self.make, self.opener, self.clock, self.lookup, self.find = make, opener, clock, lookup, find
        self.background = background or (lambda run: threading.Thread(target=run, daemon=True).start())
        self.tracks: dict[int, tuple[float, dict]] = {}
        # The recording that verified for a song, so its next part skips the searches (while its audio is cached).
        self.choices: dict[int, tuple[float, Path, dict]] = {}
        # Songs whose recording is being searched for because a client asked for their length (one at a time).
        self.prefetching: dict[int, threading.Event] = {}
        self.prefetch_slot = threading.BoundedSemaphore(1)
        self.lock = threading.Lock()

    def _finder(self, track_id: int, client: str):
        """The search for a song's recording, and whether its recording is known already (no preview needed). What it
        downloads counts against ``client``."""
        with self.lock:
            kept = self.choices.get(track_id)
        if kept and self.clock() - kept[0] < partfetch.CACHE_SECONDS and kept[1].exists():
            return (lambda *args: (kept[1], kept[2])), True

        def find(*args):
            found = partfetch.resolve(*args, client_key(client))
            with self.lock:
                self.choices[track_id] = (self.clock(), found[0], found[1])
                if len(self.choices) > 512:
                    self.choices.pop(next(iter(self.choices)))
            return found

        return find, False

    def _prefetch(self, track_id: int, track: dict, client: str) -> None:
        """Start finding the recording of a song whose timeline a client is about to show, so the first part it
        asks for is cut from audio already here instead of waiting for the searches and the download."""
        finder, known = self._finder(track_id, client)
        with self.lock:
            if known or track_id in self.prefetching or not self.prefetch_slot.acquire(blocking=False):
                return
            done = self.prefetching[track_id] = threading.Event()

        def run():
            try:
                self.find(track, self.cache, self.navidrome, finder=finder)
            except Exception:  # noqa: BLE001 - the part request searches again and reports what failed
                pass
            finally:
                with self.lock:
                    self.prefetching.pop(track_id, None)
                self.prefetch_slot.release()
                done.set()

        self.background(run)

    def _track(self, track_id: int) -> dict:
        """Deezer's record of a track, kept ten minutes so a busy page doesn't spend the engine's Deezer budget."""
        now = self.clock()
        with self.lock:
            kept = self.tracks.get(track_id)
        if kept and now - kept[0] < 600:
            return kept[1]
        track = self.lookup(track_id)
        with self.lock:
            self.tracks[track_id] = (now, track)
            if len(self.tracks) > 512:
                self.tracks.pop(next(iter(self.tracks)))
        return track

    def part(self, query: str, client: str, forwarded_for: str | None = None) -> tuple[int, dict]:
        try:
            params = urllib.parse.parse_qs(query, max_num_fields=12)
        except ValueError:
            raise PartError(400, "too many parameters") from None
        track_id = int(_number(params, "id", 1, SEED_MAX)) if "id" in params else None
        if track_id is None:
            raise PartError(400, "id must be a Deezer track id")
        if params.get("info") == ["1"]:
            # What a client needs to offer a timeline: the song's names and length (Deezer's), nothing is fetched.
            if not self.info_limiter.allow(client):
                raise PartError(429, "too many requests")
            track = self._track(track_id)
            duration = track.get("duration")
            if not isinstance(duration, int) or duration <= 0 or not track.get("title"):
                raise PartError(404, "the song's length is unknown")
            self._prefetch(track_id, track, client)
            return 200, {"ok": True, "duration": duration, "min_s": partfetch.MIN_PART_SECONDS,
                         "max_s": partfetch.MAX_PART_SECONDS}
        start, end = _number(params, "start", 0, partfetch.MAX_TRACK_SECONDS), \
            _number(params, "end", 0, partfetch.MAX_TRACK_SECONDS)
        options = engine_params(params)
        if not self.limiter.allow(client):
            raise PartError(429, "too many requests")
        with self.lock:
            pending = self.prefetching.get(track_id)
        if pending:
            pending.wait(PREFETCH_WAIT_S)
        if not self.active.acquire(blocking=False):
            raise PartError(503, "busy, retry shortly")
        try:
            finder, known = self._finder(track_id, client)
            wav, meta = self.make(track_id, start, end, self.cache, self.navidrome, lookup=self._track, finder=finder,
                                  **({"preview_fetcher": None} if known else {}))
            started = self.clock()
            answer = self._engine(wav, {"id": str(track_id)} | options, forwarded_for)
        finally:
            self.active.release()
        answer["fetch"] = meta | {"engine_s": round(self.clock() - started, 2)}
        return 200, answer

    def _engine(self, wav: bytes, options: dict[str, str], forwarded_for: str | None) -> dict:
        headers = {"Content-Type": "audio/wav", "Content-Length": str(len(wav)), "User-Agent": partfetch.USER_AGENT}
        if forwarded_for:  # the engine's own limits are per listener, not per this service
            headers["CF-Connecting-IP"] = forwarded_for
        request = urllib.request.Request(f"{self.engine}/api/anysong/excerpt?{urllib.parse.urlencode(options)}",
                                         data=wav, method="POST", headers=headers)
        try:
            with self.opener(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                message = json.load(exc).get("error", "the engine refused the clip")
            except ValueError:
                message = "the engine refused the clip"
            raise PartError(exc.code if exc.code in (400, 413, 415, 422, 429, 503) else 502, str(message)[:200]) \
                from None
        except (OSError, ValueError):
            raise PartError(502, "the engine is not answering") from None


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, fmt, *args):  # a request names a song and a time: only the status is logged
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        if self.server.cors_origin:
            self.send_header("Access-Control-Allow-Origin", self.server.cors_origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/healthz":
            return self._send(200, {"ok": True, "navidrome": self.server.service.navidrome is not None})
        if url.path != PATH:
            return self._send(404, {"ok": False, "error": "not found"})
        forwarded = self.headers.get(self.server.client_header) if self.server.client_header else None
        client = forwarded or self.client_address[0]
        try:
            status, body = self.server.service.part(url.query, client, forwarded)
        except PartError as exc:
            status, body = exc.status, {"ok": False, "error": exc.message}
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            status, body = 500, {"ok": False, "error": "internal error"}
        print(f"GET {PATH} -> {status}", flush=True)
        try:
            self._send(status, body)
        except ConnectionError:  # the listener left while the part was prepared
            self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, service: Service, client_header: str | None = None, cors_origin: str | None = None):
        super().__init__(addr, Handler)
        self.service, self.client_header, self.cors_origin = service, client_header, cors_origin


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--cache", type=Path, required=True, help="where whole recordings are kept for an hour")
    p.add_argument("--engine", required=True, help="the engine's address, e.g. http://<engine>:8790")
    p.add_argument("--per-min", type=float, default=6, help="parts a minute for one listener")
    p.add_argument("--max-active", type=int, default=2, help="parts prepared at once")
    p.add_argument("--client-ip-header", default=None, help="trusted proxy header with the listener's address")
    p.add_argument("--cors-origin", default=None)
    args = p.parse_args(argv)
    service = Service(args.engine, args.cache, partfetch.Navidrome.from_env(), args.per_min, args.max_active)
    server = Server((args.host, args.port), service, args.client_ip_header, args.cors_origin)
    print(f"part-fetch on http://{args.host}:{args.port} (library: {service.navidrome is not None})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
