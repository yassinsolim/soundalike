"""Regression tests for the any-song benchmark and table builders: failed lookups, interrupted writes and resuming."""

import argparse
import errno
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from soundalike.anysong import bench_build, scene_sources, tempo


class FakeDeezer:
    """Resolves every ISRC to its own number; ISRCs in ``busy`` fail as Deezer does with "service busy"."""

    busy: set = set()
    asked: list = []

    def __init__(self, *args, **kwargs):
        pass

    def track_by_isrc(self, isrc):
        type(self).asked.append(isrc)
        if isrc in self.busy:
            raise RuntimeError("deezer error {'type': 'Exception', 'message': 'Service busy', 'code': 700}")
        if isrc == "GONE":
            return {}
        return {"id": int(isrc), "title": f"Song {isrc}", "duration": 200, "preview": "https://example.test/p.mp3",
                "artist": {"name": "A"}, "isrc": isrc}

    def fetch_preview(self, track_id, meta=None):
        return Path("preview.mp3")


@pytest.fixture
def deezer(monkeypatch):
    monkeypatch.setattr(FakeDeezer, "busy", set())
    monkeypatch.setattr(FakeDeezer, "asked", [])
    monkeypatch.setattr(bench_build, "Deezer", FakeDeezer)
    return FakeDeezer


def entity(isrc, artist):
    return {"mbid": f"mb-{isrc}", "title": f"Song {isrc}", "artist": artist, "isrcs": [isrc], "length_ms": 200_000}


def samples_args(tmp_path):
    (tmp_path / "relations.jsonl").write_text(
        json.dumps({"entity0": entity("1", "Sampler"), "entity1": entity("2", "Source")}) + "\n", encoding="utf-8")
    return argparse.Namespace(relations=str(tmp_path / "relations.jsonl"), out=str(tmp_path / "pairs.json"),
                              previews=str(tmp_path), isrc_cache=str(tmp_path / "isrc_cache.json"), max_pairs=10,
                              cap_per_target=3, cap_per_query=2, rate=8.5, seed=0)


def test_a_failed_isrc_lookup_is_retried_by_the_next_run(tmp_path, deezer):
    args = samples_args(tmp_path)
    deezer.busy = {"2"}
    bench_build.build_mb_samples(args)
    assert json.loads(Path(args.out).read_text(encoding="utf-8"))["pairs"] == []
    deezer.busy = set()
    bench_build.build_mb_samples(args)
    pairs = json.loads(Path(args.out).read_text(encoding="utf-8"))["pairs"]
    assert [(p["query"]["deezer_id"], p["target"]["deezer_id"]) for p in pairs] == [(1, 2)]


def test_an_isrc_deezer_does_not_have_is_still_remembered(deezer):
    cache = {}
    for _ in range(2):
        assert bench_build._resolve_isrcs(deezer(), ["GONE"], "Song", None, cache) is None
    assert deezer.asked == ["GONE"]


def disk_full(monkeypatch):
    """Every ``Path.write_text`` stores half of its text and fails, as on a full disk."""
    def write_text(self, data, encoding=None, **kwargs):
        with open(self, "w", encoding=encoding) as fh:
            fh.write(data[:len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", write_text)


def test_a_failed_save_keeps_the_previous_isrc_cache(tmp_path, monkeypatch, deezer):
    args = samples_args(tmp_path)
    before = {"9": {"id": 9, "title": "Song 9"}}
    Path(args.isrc_cache).write_text(json.dumps(before), encoding="utf-8")
    with monkeypatch.context() as m:
        disk_full(m)
        with pytest.raises(OSError, match="No space"):
            bench_build.build_mb_samples(args)
    assert json.loads(Path(args.isrc_cache).read_text(encoding="utf-8")) == before
    bench_build.build_mb_samples(args)
    assert len(json.loads(Path(args.out).read_text(encoding="utf-8"))["pairs"]) == 1


def test_a_failed_save_keeps_the_previous_wikidata_values(tmp_path, monkeypatch):
    before = {"countries": {"Q1": {"label": "One", "iso": ["AA"], "parent_iso": []}}, "genres": {}}
    path = tmp_path / "wikidata_values.json"
    path.write_text(json.dumps(before), encoding="utf-8")
    with monkeypatch.context() as m:
        disk_full(m)
        with pytest.raises(OSError, match="No space"):
            scene_sources.label_values(tmp_path, query=lambda q: [])
    scene_sources.label_values(tmp_path, query=lambda q: [])
    assert json.loads(path.read_text(encoding="utf-8")) == before


def run_sources(monkeypatch, out, ids, phases):
    class Deezer:
        def __init__(self, *args, **kwargs):
            pass

        def track(self, tid):
            return {"id": tid, "artist": {"id": tid * 10, "name": "Beyoncé"}}

    monkeypatch.setattr(scene_sources, "Deezer", Deezer)
    monkeypatch.setattr(scene_sources.time, "sleep", lambda s: None)
    out.mkdir(exist_ok=True)
    np.save(out / "ids.npy", np.array(ids))
    (out / "known.json").write_text("{}", encoding="utf-8")
    scene_sources.main(["--ids", str(out / "ids.npy"), "--catalog-artists", str(out / "known.json"),
                        "--out", str(out), "--phases", *phases, "--workers", "1"])


# Where a full disk or a power cut ends the last row: inside an ASCII key, and between the two bytes of "é".
@pytest.mark.parametrize("cut_after", [b'{"track_id": 2, "art', "Beyoncé".encode()[:-1]])
def test_tracks_resume_after_a_torn_line_without_losing_a_row(tmp_path, monkeypatch, cut_after):
    from soundalike.anysong.scene import _jsonl

    path = tmp_path / "deezer_tracks.jsonl"
    run_sources(monkeypatch, tmp_path, [1, 2], ["tracks"])
    data = path.read_bytes()
    path.write_bytes(data[:data.rindex(cut_after) + len(cut_after)])
    run_sources(monkeypatch, tmp_path, [1, 2, 3], ["tracks"])
    assert scene_sources.catalog_artists([1, 2, 3], {}, tmp_path) == {1: 10, 2: 20, 3: 30}
    assert sorted(row["track_id"] for row in _jsonl(path)) == [1, 2, 3]


def test_wikidata_resumes_after_a_torn_line_without_losing_a_row(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_sources, "artist_facts", lambda ids: {
        i: {"dz": i, "items": [], **{p: [] for p in scene_sources.PROPS}} for i in ids})
    monkeypatch.setattr(scene_sources, "label_values", lambda out: None)
    path = tmp_path / "wikidata_artists.jsonl"
    run_sources(monkeypatch, tmp_path, [1, 2], ["tracks", "wikidata"])
    path.write_bytes(path.read_bytes()[:-20])
    run_sources(monkeypatch, tmp_path, [1, 2], ["wikidata"])
    assert sorted(row["dz"] for row in scene_sources._rows(path)) == [10, 20]


def test_a_dropped_wikidata_response_is_retried(monkeypatch):
    body = json.dumps({"results": {"bindings": [{"dz": {"value": "5"}}]}}).encode()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(1)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:10] if len(calls) == 1 else body)  # the first connection closes early

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(scene_sources, "WDQS", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setattr(scene_sources.time, "sleep", lambda s: None)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    try:
        assert scene_sources.sparql("SELECT") == [{"dz": {"value": "5"}}]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(calls) == 2


def test_tempo_table_is_saved_into_a_new_folder(tmp_path, monkeypatch):
    class Tracker:
        def beats(self, clips):
            return [np.arange(0, 10, 0.5) for _ in clips]

    monkeypatch.setattr(tempo, "decode22", lambda path: np.zeros(tempo.SR, np.float32))
    out = tmp_path / "new" / "tempo.npz"
    tempo.build(np.array([3, 4]), tmp_path, Tracker(), out, log=lambda m: None)
    table = tempo.TempoTable.load(out)
    assert table.bpm(3) == table.bpm(4) == pytest.approx(120)
