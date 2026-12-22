"""Warm a running any-song service's result cache with its most popular songs.

The service keeps the lists of every song it has answered in memory (``api.AnySong.results``) and loses them
when it restarts. A song answered from there takes about 0.1 s, one that has to be searched about 3 s. Asking
for the most popular catalog songs after a restart (or a deploy) makes those first listeners' answers the fast
ones. Each song costs the service one search, so the pace is capped (``--per-min``, below the service's own
limit for one client) and the run stops when the service stays unwell.

    python -m soundalike.anysong.warm --base https://soundalike.yassin.app --popularity popularity.npz --top 3000
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

# Cloudflare refuses the default Python agent.
USER_AGENT = "Mozilla/5.0 (compatible; soundalike-warm/1.0)"
GIVE_UP_AFTER = 3  # failures in a row


def popular_ids(popularity: Path | str, top: int) -> list[int]:
    """The ``top`` ids with the highest rank (``--popularity``: npz with ``ids`` and ``rank``), most popular first;
    equal ranks keep the file's order."""
    data = np.load(popularity)
    ids = data["ids"]  # once: every access reads the whole array from the file again
    order = np.argsort(-data["rank"].astype(np.float64), kind="stable")[:top]
    return [int(ids[i]) for i in order]


def fetch(base: str, track_id: int, timeout: float = 90.0) -> tuple[int, dict | None, float | None]:
    """(HTTP status, JSON body or None, Retry-After seconds) of ``similar`` for one song, as the smallest list."""
    req = urllib.request.Request(f"{base.rstrip('/')}/api/anysong/similar?id={track_id}&k=1",
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp), None
    except urllib.error.HTTPError as exc:
        retry = exc.headers.get("Retry-After", "")
        return exc.code, None, float(retry) if retry.replace(".", "", 1).isdigit() else None
    except (OSError, ValueError, http.client.HTTPException):  # the last: an answer cut off halfway
        return 0, None, None


def warm(ids: Iterable[int], per_min: float, ask: Callable[[int], tuple[int, dict | None, float | None]],
         sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
         log: Callable[[str], None] = lambda line: None) -> dict[str, int]:
    """Ask for each id in turn. Only an answer that cost the service a search spends from the budget of
    ``per_min`` searches a minute; answers already cached are not waited for. 429 and 503 are waited out
    (``Retry-After``, else a few seconds) and the same song is asked again once."""
    gap = 60.0 / per_min
    done = {"warmed": 0, "cached": 0, "failed": 0, "refused": 0}
    failures = 0
    for track_id in ids:
        started = clock()
        status, body, retry = ask(track_id)
        if status in (429, 503):
            sleep(retry if retry is not None else 5.0)
            status, body, retry = ask(track_id)
        if status == 200 and body is not None and body.get("ok"):
            failures = 0
            if body.get("cached"):
                done["cached"] += 1
                continue
            done["warmed"] += 1
        else:
            refused = status in (404, 422)  # this song's own answer, not a sign that the service is unwell
            failures = 0 if refused else failures + 1
            done["refused" if refused else "failed"] += 1
            log(f"{track_id}: HTTP {status}")
            if failures >= GIVE_UP_AFTER:
                log(f"stopping: {failures} failures in a row")
                break
        wait = gap - (clock() - started)
        if wait > 0:
            sleep(wait)
    return done


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="warm", description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True, help="the service's address, e.g. https://soundalike.yassin.app")
    p.add_argument("--popularity", type=Path, required=True, help="npz with ids and rank (Deezer popularity)")
    p.add_argument("--top", type=int, default=3000, help="how many of the most popular songs (default 3000)")
    p.add_argument("--per-min", type=float, default=15.0,
                   help="searches a minute (default 15; the service allows 20 for one client)")
    args = p.parse_args(argv)
    if args.per_min <= 0 or args.top <= 0:
        p.error("--per-min and --top must be positive")
    started = time.monotonic()
    done = warm(popular_ids(args.popularity, args.top), args.per_min, lambda tid: fetch(args.base, tid),
                log=lambda line: print(line, file=sys.stderr, flush=True))
    print(json.dumps(done | {"seconds": round(time.monotonic() - started)}))
    return 0 if done["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
