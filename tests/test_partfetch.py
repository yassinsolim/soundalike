import io
import json
import os
import shutil
import socket
import sqlite3
import struct
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "part-fetch"))

import partfetch  # noqa: E402
import server  # noqa: E402
from partfetch import PartError  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="no ffmpeg")


def test_a_recording_is_found_by_its_preview_wherever_it_lies_and_whatever_its_polarity():
    rng = np.random.default_rng(7)
    source = rng.normal(size=8000 * 17)
    found = partfetch.align(source, -source[8000 * 6:8000 * 13])
    assert found["preview_offset_s"] == 6 and found["peak"] > 0.99999 and found["signed_peak"] < 0


def test_another_recording_a_partial_overlap_and_silence_do_not_verify():
    rng = np.random.default_rng(8)
    assert partfetch.align(rng.normal(size=8000 * 15), rng.normal(size=8000 * 6))["peak"] < partfetch.VERIFY_PEAK
    preview, source = rng.normal(size=8000 * 7), rng.normal(size=8000 * 12)
    source[-8000:] = preview[:8000]  # only the last second of the source holds the start of the preview
    assert partfetch.align(source, preview)["peak"] < partfetch.VERIFY_PEAK
    assert partfetch.align(np.zeros(8000 * 12), np.zeros(8000 * 6))["peak"] == 0
    with pytest.raises(ValueError):
        partfetch.align(np.ones(8000 * 10), np.ones(8000))


@needs_ffmpeg
def test_the_cut_is_exactly_the_requested_part(tmp_path):
    import soundfile as sf
    rng = np.random.default_rng(10)  # no repeats: a shifted cut would not correlate
    source = tmp_path / "source.wav"
    sf.write(source, rng.normal(0, 0.08, size=(44100 * 22, 2)).astype("float32"), 44100, subtype="PCM_16")
    out = tmp_path / "out.wav"
    partfetch.encode_part(source, 7.125, 18.125, out)
    audio, rate = sf.read(out)
    assert (rate, audio.ndim, len(audio), sf.info(out).subtype) == (24000, 1, 11 * 24000, "PCM_16")
    where = partfetch.align(partfetch.load8(source), partfetch.load8(out))
    assert abs(where["preview_offset_s"] - 7.125) < 0.002 and where["peak"] > 0.8


@needs_ffmpeg
def test_a_part_outside_the_recording_is_refused_and_leaves_no_file(tmp_path):
    import soundfile as sf
    source, out = tmp_path / "s.wav", tmp_path / "o.wav"
    sf.write(source, np.zeros((44100 * 12, 2)), 44100)
    for start, end in [(-1, 10), (2, 13), (0, 9), (float("nan"), 10)]:
        with pytest.raises(ValueError):
            partfetch.encode_part(source, start, end, out)
        assert not out.exists()


@needs_ffmpeg
def test_a_recording_a_little_shorter_than_the_catalog_says_is_cut_at_its_end(tmp_path):
    import soundfile as sf
    source, out = tmp_path / "s.wav", tmp_path / "o.wav"
    sf.write(source, np.random.default_rng(1).normal(0, 0.05, size=(44100 * 100, 2)).astype("float32"), 44100)
    partfetch._cut(source, 75, 105, out)  # asked for 30 s from 1:15 in a song the recording ends 5 s early
    assert sf.info(out).duration == pytest.approx(25, abs=0.01)
    partfetch._cut(source, 95, 105, out)  # what is left is under 10 s: the span moves earlier
    assert sf.info(out).duration == pytest.approx(10, abs=0.01)


def _track(**kw):
    return {"id": 5, "title": "Song", "artist": {"name": "Band"}, "duration": 200, "preview": "x"} | kw


@pytest.mark.parametrize("start,end", [(0, 9), (10, 41), (30, 20), (float("nan"), 20), (190, 205)])
def test_the_part_must_be_ten_to_thirty_seconds_inside_the_song(tmp_path, start, end):
    called = []
    with pytest.raises(PartError) as err:
        partfetch.make_part(5, start, end, tmp_path, None, lookup=lambda i: _track(),
                            preview_fetcher=lambda *a: called.append(a), finder=lambda *a: called.append(a))
    assert err.value.status == 400 and not called


@pytest.mark.parametrize("info", [{"id": 5, "title": "Song", "duration": 0, "preview": "x"},
                                  {"id": 5, "duration": 200, "preview": "x"}])
def test_a_song_without_length_or_title_is_not_fetched(tmp_path, info):
    with pytest.raises(PartError) as err:
        partfetch.make_part(5, 10, 30, tmp_path, None, lookup=lambda i: info, finder=lambda *a: 1 / 0)
    assert err.value.status == 404


def test_only_deezers_own_preview_host_is_fetched(tmp_path):
    for url in ["http://cdnt-preview.dzcdn.net/a.mp3", "https://evil.example/a.mp3", "https://x.dzcdn.net.evil.com/a",
                "file:///etc/passwd", None]:
        with pytest.raises(PartError) as err:
            partfetch.fetch_preview({"preview": url}, tmp_path)
        assert err.value.status == 404


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Engine:
    def __init__(self, reply=None, error=None):
        self.sent, self.reply, self.error = [], reply or {"ok": True, "results": {}}, error

    def __call__(self, request, timeout=None):
        self.sent.append(request)
        if self.error:
            raise self.error
        return Reply(json.dumps(self.reply).encode())


def service(tmp_path, engine=None, **kw):
    made = []

    def fake_make(track_id, start, end, cache, navidrome, finder=None, **kw):
        made.append((track_id, start, end))
        svc.make_kw = kw
        if finder:
            finder("Band Song", None if kw.get("preview_fetcher", True) is None else "preview", cache, 200.0, navidrome)
        return b"RIFFwav", {"source": "youtube", "id": "abc", "seconds": end - start}

    svc = server.Service("http://engine:1", tmp_path, None, make=fake_make, opener=engine or Engine(), **kw)
    return svc, made


def test_a_part_goes_to_the_engine_with_the_track_as_seed_and_comes_back_with_its_source(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "resolve", lambda *a: (tmp_path / "x", {"source": "youtube"}))
    engine = Engine()
    svc, made = service(tmp_path, engine)
    status, body = svc.part("id=5&start=60&end=80&k=7&lang=all&scene=0&dedupe=1", "1.2.3.4", "9.9.9.9")
    assert status == 200 and made == [(5, 60.0, 80.0)]
    assert body["ok"] and body["fetch"]["source"] == "youtube" and "engine_s" in body["fetch"]
    sent = engine.sent[0]
    assert sent.get_method() == "POST" and sent.data == b"RIFFwav"
    assert sent.headers["Content-type"] == "audio/wav" and sent.headers["Cf-connecting-ip"] == "9.9.9.9"
    query = dict(p.split("=") for p in sent.full_url.split("?")[1].split("&"))
    assert query == {"id": "5", "k": "7", "lang": "all", "scene": "0", "dedupe": "1"}


@pytest.mark.parametrize("query", [
    "start=60&end=80", "id=abc&start=60&end=80", "id=0&start=60&end=80", "id=5&end=80", "id=5&start=60",
    "id=5&start=nan&end=80", "id=5&start=-1&end=20", "id=5&start=60&end=80&k=0", "id=5&start=60&end=80&k=51",
    "id=5&start=60&end=80&lang=fr", "id=5&start=60&end=80&scene=2",
    "id=5&start=60&end=80" + "&x=1" * 10])
def test_bad_requests_are_refused_before_anything_is_fetched(tmp_path, query):
    svc, made = service(tmp_path)
    with pytest.raises(PartError) as err:
        svc.part(query, "c")
    assert err.value.status == 400 and not made


def test_nothing_a_client_adds_reaches_the_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "resolve", lambda *a: (tmp_path / "x", {"source": "youtube"}))
    engine = Engine()
    svc, _ = service(tmp_path, engine)
    svc.part("id=5&start=60&end=80&title=x&artist=y&isrc=z&url=http://evil", "c")
    assert "title" not in engine.sent[0].full_url and "evil" not in engine.sent[0].full_url


def test_one_listener_is_limited_and_a_full_service_says_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "resolve", lambda *a: (tmp_path / "x", {"source": "youtube"}))
    now = [0.0]
    svc, made = service(tmp_path, per_min=6, clock=lambda: now[0])
    codes = []
    for _ in range(4):
        try:
            codes.append(svc.part("id=5&start=60&end=80", "same")[0])
        except PartError as exc:
            codes.append(exc.status)
    assert codes == [200, 200, 429, 429]  # a burst of two, then 6 a minute
    assert svc.part("id=5&start=60&end=80", "other")[0] == 200
    now[0] += 11
    assert svc.part("id=5&start=60&end=80", "same")[0] == 200
    svc.active.acquire()
    svc.active.acquire()
    with pytest.raises(PartError) as err:
        svc.part("id=5&start=60&end=80", "third")
    assert err.value.status == 503


def test_a_listener_cannot_get_a_new_budget_from_each_address_of_an_ipv6_network():
    limiter = server.Limiter(6, 2, clock=lambda: 0.0)
    assert [limiter.allow(f"2001:db8:1:2::{i}") for i in range(3)] == [True, True, False]
    assert limiter.allow("2001:db8:1:3::1")  # the next network
    assert [limiter.allow(a) for a in ("192.0.2.1", "::ffff:192.0.2.1", "192.0.2.1")] == [True, True, False]
    assert [limiter.allow("not an address") for _ in range(3)] == [True, True, False]


def test_a_listener_who_leaves_before_the_answer_is_not_an_error(tmp_path):
    asked, left, errors = threading.Event(), threading.Event(), []
    svc, _ = service(tmp_path)

    def part(*args):
        asked.set()
        assert left.wait(10)
        return 200, {"ok": True}

    class Quiet(server.Server):
        daemon_threads = False  # server_close waits for the answer

        def handle_error(self, request, client_address):
            errors.append(sys.exc_info()[1])

    svc.part = part
    with Quiet(("127.0.0.1", 0), svc) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        with socket.create_connection(httpd.server_address) as conn:
            conn.sendall(b"GET /api/anysong/part?id=5 HTTP/1.0\r\n\r\n")
            assert asked.wait(10)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                            struct.pack("HH" if os.name == "nt" else "ii", 1, 0))  # close with a reset
        left.set()
        httpd.shutdown()
    assert not errors


@pytest.mark.parametrize("raised,status", [
    (urllib.error.HTTPError("u", 413, "x", {}, io.BytesIO(b'{"error": "too large"}')), 413),
    (urllib.error.HTTPError("u", 422, "x", {}, io.BytesIO(b'{"error": "silent"}')), 422),
    (urllib.error.HTTPError("u", 500, "x", {}, io.BytesIO(b"<html>")), 502),
    (urllib.error.URLError("down"), 502)])
def test_what_the_engine_refuses_is_passed_on_and_a_dead_engine_is_a_bad_gateway(tmp_path, monkeypatch, raised, status):
    monkeypatch.setattr(partfetch, "resolve", lambda *a: (tmp_path / "x", {"source": "youtube"}))
    svc, _ = service(tmp_path, Engine(error=raised))
    with pytest.raises(PartError) as err:
        svc.part("id=5&start=60&end=80", "c")
    assert err.value.status == status


def test_the_recording_that_verified_serves_the_next_part_without_searching(tmp_path, monkeypatch):
    audio = tmp_path / "rec.audio"
    audio.write_bytes(b"x")
    searches = []
    monkeypatch.setattr(partfetch, "resolve", lambda *a: searches.append(a) or (audio, {"source": "navidrome"}))
    svc, _ = service(tmp_path)
    svc.part("id=5&start=10&end=30", "a")
    svc.part("id=5&start=100&end=120", "b")
    assert len(searches) == 1
    audio.unlink()  # gone from the cache: found again
    svc.part("id=5&start=100&end=120", "c")
    assert len(searches) == 2


def test_a_client_can_ask_for_the_songs_length_before_offering_a_timeline(tmp_path):
    svc, made = service(tmp_path, lookup=lambda i: _track(duration=215))
    status, body = svc.part("id=5&info=1", "c")
    assert (status, body) == (200, {"ok": True, "duration": 215, "min_s": 10, "max_s": 30}) and not made
    svc2, _ = service(tmp_path, lookup=lambda i: _track(duration=0))
    with pytest.raises(PartError) as err:
        svc2.part("id=5&info=1", "c")
    assert err.value.status == 404
    svc3, _ = service(tmp_path, lookup=lambda i: _track())
    for _ in range(10):
        svc3.part("id=5&info=1", "burst")
    with pytest.raises(PartError) as err:
        svc3.part("id=5&info=1", "burst")
    assert err.value.status == 429


def test_info_asks_deezer_once_for_a_song_within_ten_minutes(tmp_path):
    asked = []
    svc, _ = service(tmp_path, lookup=lambda i: asked.append(i) or _track(duration=215))
    for _ in range(5):
        svc.part("id=5&info=1", "c")
    assert asked == [5]


def test_asking_for_a_songs_length_starts_finding_its_recording_so_the_first_part_skips_the_search(
        tmp_path, monkeypatch):
    audio = tmp_path / "rec.audio"
    audio.write_bytes(b"x")
    searches, previews, later = [], [], []
    monkeypatch.setattr(partfetch, "resolve",
                        lambda q, preview, *a: searches.append(q) or previews.append(preview) or (audio, {}))

    def find(track, cache, navidrome, finder):
        return finder("Band Song", "preview", cache, 200.0, navidrome)

    svc, made = service(tmp_path, lookup=lambda i: _track(duration=215), find=find, background=later.append)
    svc.part("id=5&info=1", "c")
    svc.part("id=5&info=1", "c")
    svc.part("id=6&info=1", "c")  # one search at a time: this one is not started
    assert len(later) == 1 and 5 in svc.prefetching
    later.pop()()
    assert searches == ["Band Song"] and not svc.prefetching
    svc.part("id=5&start=60&end=80", "c")
    # The part is cut from the recording found, without searching or fetching the preview again.
    assert searches == ["Band Song"] and previews == ["preview"] and made == [(5, 60.0, 80.0)]
    assert svc.make_kw["preview_fetcher"] is None
    svc.part("id=5&info=1", "c")
    assert not later  # known already: nothing to find


@needs_ffmpeg
@pytest.mark.parametrize("length", [10, 25, 28.5, 30])
def test_a_part_is_exactly_its_length_in_samples(tmp_path, length):
    import soundfile as sf
    source, out = tmp_path / "s.wav", tmp_path / "o.wav"
    sf.write(source, np.random.default_rng(2).normal(0, 0.05, size=(44100 * 60, 2)).astype("float32"), 44100)
    partfetch.encode_part(source, 5, 5 + length, out)
    assert sf.info(out).frames == round(length * 24000)


def test_two_listeners_of_one_new_recording_share_its_download_and_one_place_in_the_hourly_budget(
        tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "probe", lambda path: {})
    started, finish, downloads = threading.Event(), threading.Event(), []

    def download(tmp):
        downloads.append(tmp)
        started.set()
        assert finish.wait(10)
        (tmp / "a").write_bytes(b"audio")
        return tmp / "a"

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(partfetch.cached_download, tmp_path, "youtube:a", download)
        assert started.wait(10)
        second = pool.submit(partfetch.cached_download, tmp_path, "youtube:a", download)
        with pytest.raises(FutureTimeout):
            second.result(0.3)
        finish.set()
        assert first.result(10) == second.result(10) and first.result().read_bytes() == b"audio"
    assert len(downloads) == 1
    with closing(sqlite3.connect(tmp_path / "budget.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM fetches").fetchone() == (1,)


def test_a_failed_download_can_be_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "probe", lambda path: {})

    def works(tmp):
        (tmp / "a").write_bytes(b"audio")
        return tmp / "a"

    with pytest.raises(OSError):
        partfetch.cached_download(tmp_path, "youtube:a", lambda tmp: (tmp / "missing").stat())
    assert partfetch.cached_download(tmp_path, "youtube:a", works).read_bytes() == b"audio"


def test_a_recording_is_never_in_the_cache_with_the_downloads_own_old_date(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "probe", lambda path: {})
    ages, replace = [], Path.replace

    def seen(self, target):
        ages.append(time.time() - self.stat().st_mtime)
        return replace(self, target)

    def download(tmp):
        (tmp / "a").write_bytes(b"audio")
        os.utime(tmp / "a", (1e9, 1e9))  # yt-dlp dates a file by its upload
        return tmp / "a"

    monkeypatch.setattr(Path, "replace", seen)
    partfetch.cached_download(tmp_path, "youtube:a", download)
    assert len(ages) == 1 and ages[0] < 60  # else another request's clean-up can delete it at once


def test_an_expired_recording_another_request_just_deleted_is_no_error(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "probe", lambda path: {})
    kept = partfetch.cached_download(tmp_path, "youtube:a", lambda tmp: (tmp / "a").write_bytes(b"x") and tmp / "a")
    glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern: [*glob(self, pattern), tmp_path / "gone.audio"])
    assert partfetch.cached_download(tmp_path, "youtube:a", lambda tmp: 1 / 0) == kept


def test_one_listener_cannot_use_up_the_hour_of_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(partfetch, "probe", lambda path: {})
    monkeypatch.setattr(partfetch, "_client_fetches", [])

    def download(tmp):
        (tmp / "a").write_bytes(b"audio")
        return tmp / "a"

    def find(query, preview, cache, duration, navidrome, client=None):
        return partfetch.cached_download(cache, "youtube:" + query, download, client), {}

    monkeypatch.setattr(partfetch, "resolve", find)
    now = [0.0]
    svc = server.Service("http://engine", tmp_path, None, clock=lambda: now[0], background=lambda run: run(),
                         lookup=lambda i: {"id": i, "title": str(i), "duration": 200},
                         find=lambda track, cache, navidrome, finder: finder(track["title"], None, cache, 200.0, None))
    for i in range(45):
        now[0] += 2
        svc.part(f"id={i + 1}&info=1", f"2001:db8::{i + 1:x}")  # one IPv6 network
    assert len(list(tmp_path.glob("*.audio"))) == partfetch.NEW_SOURCES_PER_CLIENT_HOUR
    with pytest.raises(PartError) as err:
        find("new", None, tmp_path, 200.0, None, server.client_key("2001:db8::1"))
    assert err.value.status == 429
    svc.part("id=100&info=1", "203.0.113.7")
    assert len(list(tmp_path.glob("*.audio"))) == partfetch.NEW_SOURCES_PER_CLIENT_HOUR + 1


def _youtube(monkeypatch, tmp_path, hits, peaks):
    """A fake YouTube: ``hits`` are (id, length, title) search results; ``peaks`` maps id to its verification score."""
    import sys
    import types

    class DownloadError(Exception):
        pass

    class YoutubeDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            return {"entries": [{"id": i, "duration": d, "title": t} for i, d, t in hits]}

    module = types.SimpleNamespace(YoutubeDL=YoutubeDL, utils=types.SimpleNamespace(DownloadError=DownloadError))
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    monkeypatch.setattr(partfetch, "cached_download", lambda cache, key, download, client: tmp_path / key.split(":")[1])
    monkeypatch.setattr(partfetch, "load8", lambda path: path.name)
    monkeypatch.setattr(partfetch, "align", lambda source, preview: {"peak": peaks[source], "preview_offset_s": 0.0})


def _find(tmp_path, query="Band Song"):
    return partfetch.resolve(query, None, tmp_path, 200.0, None)


def test_a_recording_that_does_not_verify_is_used_marked_unverified_when_it_is_the_right_length(tmp_path, monkeypatch):
    _youtube(monkeypatch, tmp_path, [("aaaaaaaaaaa", 201, "Band - Song (Live)"), ("bbbbbbbbbbb", 200, "Band - Song (Audio)"),
                                     ("ccccccccccc", 199, "Band - Song")],
             {"aaaaaaaaaaa": 0.03, "bbbbbbbbbbb": 0.03, "ccccccccccc": 0.04})
    path, meta = _find(tmp_path)
    # The live version is passed over; the first plain hit is taken.
    assert path.name == "bbbbbbbbbbb" and meta["verified"] is False and meta["source"] == "youtube"


def test_a_verified_recording_wins_over_an_earlier_unmatched_one(tmp_path, monkeypatch):
    _youtube(monkeypatch, tmp_path, [("aaaaaaaaaaa", 200, "Band - Song"), ("bbbbbbbbbbb", 200, "Band - Song (Topic)")],
             {"aaaaaaaaaaa": 0.03, "bbbbbbbbbbb": 0.9})
    path, meta = _find(tmp_path)
    assert path.name == "bbbbbbbbbbb" and meta["verified"] is True


def test_no_recording_of_the_right_length_and_name_is_still_a_404(tmp_path, monkeypatch):
    _youtube(monkeypatch, tmp_path, [("aaaaaaaaaaa", 260, "Band - Song"), ("bbbbbbbbbbb", 200, "Band - Song cover")],
             {"aaaaaaaaaaa": 0.03, "bbbbbbbbbbb": 0.03})
    with pytest.raises(PartError) as err:
        _find(tmp_path)
    assert err.value.status == 404
    # A search that asks for the live version may be answered with one.
    path, meta = _find(tmp_path, "Band Song cover")
    assert path.name == "bbbbbbbbbbb" and meta["verified"] is False
