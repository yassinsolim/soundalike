"""Unit checks of the resumable JSONL plumbing in ``scene_sources``.

The scene tests pin ``artist_facts``; nothing pins the resume machinery:
torn lines are healed on append, errored rows are retried on the next run,
and a fetch error is recorded instead of losing the item.
"""

from __future__ import annotations

import json

import pytest

from soundalike.anysong import scene_sources as ss


def test_a_torn_final_line_is_ended_and_cannot_swallow_the_next_row(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"track_id": 1}\n{"track_id": 2')  # killed mid-write

    # Appending after a torn line ends it first, so the new row lands on its own line;
    # the torn bytes are skipped by _rows and get re-fetched on the next run.
    with ss._append(path) as fh:
        fh.write(json.dumps({"track_id": 3}) + "\n")

    rows = list(ss._rows(path))
    assert [r["track_id"] for r in rows] == [1, 3]
    assert path.read_bytes().endswith(b"\n")


def test_done_counts_only_rows_without_an_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"artist_id": 1}) + "\n"
                    + json.dumps({"artist_id": 2, "error": "connection reset"}) + "\n")
    assert ss._done(path, "artist_id") == {1}


def test_a_failing_fetch_is_recorded_as_an_error_row_and_the_run_finishes(tmp_path):
    path = tmp_path / "rows.jsonl"

    def fetch(item: int) -> dict:
        raise ConnectionError(f"upstream {item} died")

    ss._run([10, 20], fetch, path, "artist_id", workers=1, label="test")

    rows = list(ss._rows(path))
    assert sorted(r["artist_id"] for r in rows) == [10, 20]
    errors = {r["artist_id"]: r["error"] for r in rows if "error" in r}
    assert errors == {10: "upstream 10 died", 20: "upstream 20 died"}
    # And the same run retried would find everything done:
    assert ss._done(path, "artist_id") == set()


def test_sink_writes_survive_a_tear_between_rows(tmp_path):
    path = tmp_path / "sink.jsonl"
    sink = ss._Sink(path)
    sink.write({"n": 1})
    sink.write({"n": 2})
    sink.fh.close()  # no context exit: the next run repairs the tail
    with path.open("ab") as fh:
        fh.write(b'{"n": 3')  # torn mid-row
    with ss._append(path) as fh:
        fh.write(json.dumps({"n": 4}) + "\n")
    assert [r["n"] for r in ss._rows(path)] == [1, 2, 4]


def test_track_row_reports_a_missing_track_without_raising():
    class FakeDeezer:
        def track(self, tid: int) -> dict:
            return {}

    assert ss.track_row(FakeDeezer(), 5) == {"track_id": 5, "missing": True}


def test_catalog_artists_prefers_the_earlier_jsonl_row_and_known_wins_first():
    import numpy as np

    out = tmp = None  # appease linters; real paths built below
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        (out / "deezer_tracks.jsonl").write_text(
            json.dumps({"track_id": 1, "artist_id": 55}) + "\n"
            + json.dumps({"track_id": 1, "artist_id": 66}) + "\n")
        artists = ss.catalog_artists([1, 9], {1: 11, 9: 99}, out)
        assert artists == {1: 11, 9: 99}
        # Only rows for the ids being looked up are merged, and the first row wins.
        assert ss.catalog_artists([1], {}, out) == {1: 55}
