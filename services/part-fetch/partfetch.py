"""Any part of any song, for clients that cannot send audio: resolve a recording, verify it, cut the part,
give it the catalog's own encode, and hand the clip to the engine.

A client names a Deezer track and a span of the whole song (``GET /api/anysong/part?id=…&start=…&end=…``,
``server.py``). This module finds a recording of that song (the music library first, YouTube second), checks
that it is the same recording as the catalog's 30 s preview (correlation of the two, at least 0.5), cuts the
span, encodes it as the catalog's audio was encoded (LAME MP3, 128 kbit/s, both channels at 44.1 kHz:
``anysong-lab`` ENCODE_REPORT.md, rank 1 at 22 % without it and 97 % with it) and decodes it to the 24 kHz mono
16-bit WAV that ``POST /api/anysong/excerpt`` takes. Nothing is stored beyond a one-hour cache of whole
recordings, and no more than ``NEW_SOURCES_PER_HOUR`` recordings are fetched an hour.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy import signal

USER_AGENT = "Mozilla/5.0 Soundalike-part-fetch/1.0"
# Verification runs an FFT over the whole recording at 8 kHz in float64, so memory grows with its length.
MAX_TRACK_SECONDS = 1200
MIN_PART_SECONDS, MAX_PART_SECONDS = 10, 30
CACHE_SECONDS = 3600
NEW_SOURCES_PER_HOUR = 40
NEW_SOURCES_PER_CLIENT_HOUR = 10  # of those, for one client
MAX_SOURCE_BYTES = 300 * 2**20
VERIFY_PEAK = 0.5
DURATION_TOLERANCE_S = 2.0
DEEZER_TRACK = "https://api.deezer.com/track/"


class PartError(Exception):
    """A request the service refuses or cannot serve; ``status`` is the HTTP status for it."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def ffmpeg(*args: str, timeout: float = 120) -> bytes:
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *map(str, args)],
            capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("ffmpeg took too long") from None
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", "replace")[-500:])
    return result.stdout


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,sample_rate,channels",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise ValueError("not audio")
    info = json.loads(result.stdout)
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise ValueError("source contains no audio stream")
    duration = float(info["format"].get("duration", "nan"))
    if not math.isfinite(duration) or not 0 < duration <= MAX_TRACK_SECONDS:
        raise ValueError(f"source must contain at most {MAX_TRACK_SECONDS // 60} minutes of audio")
    return {"duration": duration, "sample_rate": int(audio["sample_rate"]), "channels": audio["channels"]}


def load8(path: Path) -> np.ndarray:
    """Mono, 8 kHz, pre-emphasised: the form in which two recordings are compared."""
    pcm = ffmpeg("-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1")
    return signal.lfilter([1, -0.97], [1], np.frombuffer(pcm, dtype="<f4").astype(np.float64))


def align(source: np.ndarray, preview: np.ndarray) -> dict:
    """Where the whole preview lies in the source, and how well it fits (normalised correlation; only offsets at
    which the preview lies entirely inside the source count)."""
    n, m = len(source), len(preview)
    if m < 5 * 8000 or n < m:
        raise ValueError("verification needs a >=5 s preview entirely within the source")
    corr = signal.fftconvolve(source, preview[::-1], mode="valid")
    energy = np.concatenate(([0.0], np.cumsum(source * source)))
    denominator = np.sqrt(np.maximum(energy[m:] - energy[:-m], 0) * np.dot(preview, preview))
    scores = np.divide(corr, denominator, out=np.zeros_like(corr), where=denominator > 1e-9)
    index = int(np.argmax(np.abs(scores)))
    return {"peak": float(abs(scores[index])), "signed_peak": float(scores[index]), "preview_offset_s": index / 8000}


def encode_part(source: Path, start: float, end: float, output: Path) -> dict:
    """The span of ``source`` through the catalog's encode, as a mono 24 kHz 16-bit WAV at ``output``."""
    info = probe(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= info["duration"]
            and MIN_PART_SECONDS <= end - start <= MAX_PART_SECONDS):
        raise ValueError("part must be 10-30 seconds, nonnegative, and within source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="part-", dir=output.parent) as tmp:
        passed, wav = Path(tmp) / "passed.mp3", Path(tmp) / "part.wav"
        # Both channels at full bandwidth first; LAME at its default quality, constant 128 kbit/s.
        ffmpeg("-y", "-i", str(source), "-ss", str(start), "-t", str(end - start), "-map", "0:a:0", "-vn",
               "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k", str(passed))
        # The MP3 round trip can leave a few samples over (a 25 s part came out 600,006 of 600,000 samples with
        # ffmpeg 7.1): pad or trim to the exact count, so the check below and the engine's 30 s limit hold.
        samples = round((end - start) * 24000)
        ffmpeg("-y", "-i", str(passed), "-af", f"aresample=24000,apad=whole_len={samples},atrim=end_sample={samples}",
               "-ac", "1", "-c:a", "pcm_s16le", str(wav))
        actual = probe(wav)
        if abs(actual["duration"] - (end - start)) > 1 / 24000:
            raise ValueError("decoded excerpt duration differs from requested part")
        wav.replace(output)
    return {"source_audio": info, "output_audio": actual}


_downloads: dict[Path, Future] = {}  # recordings being downloaded now, by their place in the cache
_downloads_lock = threading.Lock()
_client_fetches: list[tuple[float, str]] = []  # when and for whom; in memory only, so no address is written to disk


def cached_download(cache: Path, key: str, download, client: str | None = None) -> Path:
    """One-hour cache of whole recordings; each new one is booked against a rolling hourly budget, of which one
    ``client`` gets a share. Requests for a recording that is being downloaded wait for that download and share its
    outcome."""
    cache.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in cache.glob("*.audio"):
        try:
            if now - old.stat().st_mtime >= CACHE_SECONDS:
                old.unlink()
        except FileNotFoundError:  # another request's clean-up was first
            pass
    dest = cache / (hashlib.sha256(key.encode()).hexdigest() + ".audio")
    with _downloads_lock:
        if dest.exists():
            return dest
        fut = _downloads.get(dest)
        owner = fut is None
        if owner:
            # Refused before others can wait for this download: the share is this client's alone.
            _client_fetches[:] = [kept for kept in _client_fetches if kept[0] > now - 3600]
            if client and sum(who == client for _, who in _client_fetches) >= NEW_SOURCES_PER_CLIENT_HOUR:
                raise PartError(429, "too many new recordings fetched for you this hour, try again later")
            fut = _downloads[dest] = Future()
    if not owner:
        return fut.result()
    try:
        _book_download(cache, now)
        if client:
            with _downloads_lock:
                _client_fetches.append((now, client))
        with tempfile.TemporaryDirectory(prefix="download-", dir=cache) as tmp:
            downloaded = download(Path(tmp))
            probe(downloaded)
            downloaded.touch()  # the cache's clock starts now, not at the download's own timestamps
            downloaded.replace(dest)
        fut.set_result(dest)
        return dest
    except BaseException as exc:
        fut.set_exception(exc)
        raise
    finally:
        with _downloads_lock:
            del _downloads[dest]


def _book_download(cache: Path, now: float) -> None:
    with closing(sqlite3.connect(cache / "budget.sqlite", timeout=30)) as connection, connection as db:
        db.execute("CREATE TABLE IF NOT EXISTS fetches (at REAL NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM fetches WHERE at <= ?", (now - 3600,))
        if db.execute("SELECT COUNT(*) FROM fetches").fetchone()[0] >= NEW_SOURCES_PER_HOUR:
            raise PartError(429, "too many new recordings fetched this hour, try again later")
        db.execute("INSERT INTO fetches VALUES (?)", (now,))


class Navidrome:
    """The music library, over Subsonic token authentication; the password never enters a log or an answer."""

    def __init__(self, url: str, user: str, password: str, rest_path: str = "/rest"):
        self.url, self.user, self.password, self.rest_path = url.rstrip("/"), user, password, rest_path

    @classmethod
    def from_env(cls) -> Navidrome | None:
        """``NAVIDROME_URL``, ``NAVIDROME_USER`` and ``NAVIDROME_PASSWORD_FILE`` (a root-only file with the
        password); None when the library is not configured."""
        url = os.environ.get("NAVIDROME_URL")
        if not url:
            return None
        user, password_file = os.environ.get("NAVIDROME_USER"), os.environ.get("NAVIDROME_PASSWORD_FILE")
        if not user or not password_file:
            raise ValueError("NAVIDROME_URL needs NAVIDROME_USER and NAVIDROME_PASSWORD_FILE")
        return cls(url, user, Path(password_file).read_text(encoding="utf-8").strip())

    @classmethod
    def from_local_config(cls) -> Navidrome | None:
        """The pilot account of a Windows PC: ``%USERPROFILE%/.soundalike-fetch`` with a DPAPI-protected password."""
        import ctypes
        import ctypes.wintypes as wt
        folder = Path(os.environ["USERPROFILE"]) / ".soundalike-fetch"
        if not (folder / "navidrome.json").exists():
            return None
        meta = json.loads((folder / "navidrome.json").read_text(encoding="utf-8"))

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        raw = bytes.fromhex((folder / meta["password_file"]).read_text(encoding="ascii").strip())
        source = Blob(len(raw), ctypes.cast(ctypes.create_string_buffer(raw, len(raw)), ctypes.POINTER(ctypes.c_char)))
        out = Blob()
        if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(source), None, None, None, None, 0,
                                                        ctypes.byref(out)):
            raise OSError("CryptUnprotectData failed (wrong Windows user?)")
        try:
            password = ctypes.string_at(out.pbData, out.cbData).decode("utf-16-le")
        finally:
            ctypes.windll.kernel32.LocalFree(out.pbData)
        return cls(meta["base_url"], meta["username"], password, meta["subsonic_path"])

    def request(self, method: str, **params):
        salt = secrets.token_hex(12)
        params.update(u=self.user, s=salt, t=hashlib.md5((self.password + salt).encode()).hexdigest(),
                      v="1.16.1", c="soundalike-part-fetch", f="json")
        # In the body, not the URL: the token stays out of any access log.
        return urllib.request.urlopen(urllib.request.Request(
            f"{self.url}{self.rest_path}/{method}.view", data=urllib.parse.urlencode(params).encode(),
            headers={"User-Agent": USER_AGENT}), timeout=30)

    def search(self, query: str) -> list[dict]:
        with self.request("search3", query=query, songCount=5, artistCount=0, albumCount=0) as response:
            data = json.load(response)["subsonic-response"]
        if data["status"] != "ok":
            raise ValueError(f"Navidrome API error {data.get('error', {}).get('code')}")
        return data.get("searchResult3", {}).get("song", [])

    def download(self, song_id: str, directory: Path) -> Path:
        dest = directory / "source"
        with self.request("download", id=song_id) as response:
            if "xml" in response.headers.get("Content-Type", "") or "json" in response.headers.get("Content-Type", ""):
                raise ValueError("Navidrome returned an API error instead of audio")
            size = 0
            with dest.open("wb") as out:
                while block := response.read(1 << 20):
                    size += len(block)
                    if size > MAX_SOURCE_BYTES:
                        raise ValueError("recording too large")
                    out.write(block)
        return dest


# Titles of other versions of a song: a hit with one of these words is not used unmatched unless the search asked for it.
OTHER_VERSION = re.compile(r"\b(cover|live|remix|karaoke|instrumental|sped\s*up|slowed|nightcore|reverb|8d|acoustic|"
                           r"lofi|lo-fi|tutorial|lesson|reaction|mashup|medley|version)\b|ライブ|カバー", re.I)


def resolve(query: str, preview: np.ndarray, cache: Path, duration: float | None, navidrome: Navidrome | None,
            client: str | None = None) -> tuple[Path, dict]:
    """A recording of the song that is the catalog's preview: the music library's first, then YouTube's. A
    search hit counts as verified when its length is within two seconds of ``duration`` and the preview is found in
    it. When no hit verifies, the first YouTube hit of the right length whose title names no other version (live,
    cover, remix...) is used, marked ``verified: false``: Deezer's master of a song is often not the one on YouTube,
    and the part is then cut from another master of the same song. New recordings count against ``client``."""
    rejected: list[dict] = []
    unmatched: list[tuple[Path, dict]] = []

    def verify(path: Path, metadata: dict):
        result = align(load8(path), preview)
        if result["peak"] < VERIFY_PEAK:
            if metadata.get("source") == "youtube" and not unmatched and not (
                    OTHER_VERSION.search(metadata.get("title") or "") and not OTHER_VERSION.search(query)):
                unmatched.append((path, {**metadata, "verified": False, "verification": result}))
            raise ValueError(f"recording not verified (peak {result['peak']:.3f})")
        return path, {**metadata, "verified": True, "verification": result, "rejected": rejected.copy()}

    def near(length) -> bool:
        return duration is None or (length and abs(float(length) - duration) <= DURATION_TOLERANCE_S)

    if navidrome:
        try:
            songs = navidrome.search(query)
        except (ValueError, OSError, urllib.error.URLError) as exc:
            rejected.append({"source": "navidrome", "reason": f"search failed: {type(exc).__name__}"})
            songs = []
        for song in songs:
            if not near(song.get("duration")):
                continue
            try:
                path = cached_download(cache, "navidrome:" + navidrome.url + ":" + song["id"],
                                       lambda tmp, song=song: navidrome.download(song["id"], tmp), client)
                # Not the library's id or title: an answer must not tell anyone what the library holds.
                return verify(path, {"source": "library"})
            except (ValueError, OSError, urllib.error.URLError) as exc:
                rejected.append({"source": "navidrome", "id": song["id"], "reason": str(exc)[:200]})
    import yt_dlp
    options = {"quiet": True, "noprogress": True, "noplaylist": True, "format": "bestaudio", "retries": 0,
               "fragment_retries": 0, "socket_timeout": 30, "max_filesize": MAX_SOURCE_BYTES}
    try:
        with yt_dlp.YoutubeDL({**options, "extract_flat": "in_playlist"}) as ydl:
            entries = ydl.extract_info("ytsearch5:" + query, download=False)["entries"]
    except yt_dlp.utils.DownloadError as exc:
        rejected.append({"source": "youtube", "reason": f"search failed: {str(exc)[:120]}"})
        entries = []
    for entry in entries:
        length = entry.get("duration")
        if not length or length > MAX_TRACK_SECONDS or not near(length):
            continue
        video_id = entry["id"]
        if not video_id.replace("-", "").replace("_", "").isalnum() or len(video_id) != 11:
            continue

        def download(tmp: Path, video_id=video_id):
            with yt_dlp.YoutubeDL({**options, "outtmpl": str(tmp / "%(id)s.%(ext)s")}) as ydl:
                info = ydl.extract_info("https://www.youtube.com/watch?v=" + video_id, download=True)
                return Path(ydl.prepare_filename(info))

        try:
            path = cached_download(cache, "youtube:" + video_id, download, client)
            return verify(path, {"source": "youtube", "id": video_id, "title": entry.get("title")})
        except (ValueError, OSError, yt_dlp.utils.DownloadError) as exc:
            rejected.append({"source": "youtube", "id": video_id, "reason": str(exc)[:200]})
    if unmatched:
        path, metadata = unmatched[0]
        return path, {**metadata, "rejected": rejected.copy()}
    raise PartError(404, "no recording of this song could be found for that part")


def deezer_track(track_id: int) -> dict:
    """Deezer's public track object: names, length and preview URL."""
    try:
        with urllib.request.urlopen(urllib.request.Request(
                f"{DEEZER_TRACK}{int(track_id)}", headers={"User-Agent": USER_AGENT}), timeout=15) as response:
            info = json.load(response)
    except (OSError, ValueError):
        raise PartError(502, "track lookup failed") from None
    if not isinstance(info, dict) or info.get("error") or type(info.get("id")) is not int:
        raise PartError(404, "unknown track")
    return info


def fetch_preview(info: dict, directory: Path) -> Path:
    """The 30 s catalog preview of a Deezer track object."""
    url = info.get("preview")
    parsed = urllib.parse.urlparse(url or "")
    if not url or parsed.scheme != "https" or not (parsed.hostname or "").endswith(".dzcdn.net"):
        raise PartError(404, "this track has no preview to check a recording against")
    path = directory / "preview.mp3"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=20) as r:
            path.write_bytes(r.read(5 * 2**20))
    except OSError:
        raise PartError(502, "preview download failed") from None
    return path


def find_recording(info: dict, cache: Path, navidrome: Navidrome | None, preview_fetcher=fetch_preview,
                   finder=resolve) -> tuple[Path, dict]:
    """A recording of the song of Deezer's record ``info`` (``finder``), checked against its preview. Without a
    ``preview_fetcher`` (the recording is known already) the preview is not fetched and ``finder`` gets None."""
    artist, title = (info.get("artist") or {}).get("name") or "", info.get("title") or ""
    if not title:
        raise PartError(404, "unknown track")
    reference = None
    if preview_fetcher is not None:
        with tempfile.TemporaryDirectory(prefix="partfetch-") as work:
            try:
                reference = load8(preview_fetcher(info, Path(work)))
            except ValueError:
                raise PartError(502, "the preview could not be read") from None
    return finder(f"{artist} {title}".strip(), reference, cache, float(info["duration"]), navidrome)


def make_part(track_id: int, start: float, end: float, cache: Path, navidrome: Navidrome | None,
              lookup=deezer_track, preview_fetcher=fetch_preview, finder=resolve) -> tuple[bytes, dict]:
    """The WAV of seconds ``start`` to ``end`` of the song Deezer calls ``track_id`` and where it came from."""
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end
            and MIN_PART_SECONDS <= end - start <= MAX_PART_SECONDS):
        raise PartError(400, f"the part must be {MIN_PART_SECONDS} to {MAX_PART_SECONDS} seconds, from 0 s on")
    info = lookup(track_id)
    duration = info.get("duration")
    if not isinstance(duration, int) or duration <= 0:
        raise PartError(404, "the song's length is unknown")
    if end > duration + DURATION_TOLERANCE_S:
        raise PartError(400, f"the song is {duration} s long")
    started = time.monotonic()
    source, meta = find_recording(info, cache, navidrome, preview_fetcher, finder)
    with tempfile.TemporaryDirectory(prefix="partfetch-") as work:
        out = Path(work) / "part.wav"
        try:
            _cut(source, start, end, out)
        except ValueError as exc:
            raise PartError(422, f"the recording could not be cut: {str(exc)[:120]}") from None
        wav = out.read_bytes()
    meta = {k: v for k, v in meta.items() if k != "rejected"} | {"seconds": round(end - start, 3),
                                                                    "prepared_s": round(time.monotonic() - started, 2)}
    return wav, meta


def _cut(source: Path, start: float, end: float, out: Path) -> None:
    """The span, clamped to the recording's own length (a recording may be a fraction of a second shorter than
    Deezer's); a span that would then be under ten seconds is moved earlier."""
    length = probe(source)["duration"]
    end = min(end, length)
    start = max(0.0, min(start, end - MIN_PART_SECONDS))
    encode_part(source, start, end, out)
