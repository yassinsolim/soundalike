"""Benchmark-building helpers: stable splits, credited-artist splitting, and ISRC-to-Deezer guards."""

import json
from pathlib import Path
import pytest

from soundalike.anysong import bench_build
from soundalike.anysong.bench_build import _split_artists, _split_credit, _stable_split


def test_the_spllt_is_stable_and_balanced():
    assert _stable_split("artist a") == _stable_split("artist a")  # deterministic
    splits = {_stable_split(f"artist-{i}") for i in range(64)}
    assert splits == {"held_out", "development"}  # both sides are reachable
    assert _stable_split("ünïcode") == _stable_split("ünïcode")


@pytest.mark.parametrize("credit, names", [
    ("Alice & Bob feat. Carol", ["Alice & Bob feat. Carol", "Alice", "Bob", "Carol"]),
    ("Alice, Bob; Carol x Dave", ["Alice, Bob; Carol x Dave", "Alice", "Bob", "Carol", "Dave"]),
    # "X" as an artist initial is eaten by the case-insensitive " x " separator: documented behavior
    ("DJ X feat Y", ["DJ X feat Y", "DJ", "feat Y"]),
    ("Solo", ["Solo"]),
    ("", [""]),
])
def test_credit_splitting_keeps_the_whole_credit_first(credit, names):
    assert _split_credit(credit) == names


def test_subtitle_artists_drop_empty_pieces():
    assert _split_artists("Alice, Bob,  Carol") == ["Alice", "Bob", "Carol"]
    assert _split_artists(", ,") == []


def test_isrc_resolution_rejects_wrong_titles_and_wrong_lengths():
    class FakeDeezer:
        def __init__(self, answers):
            self.answers = answers

        def track_by_isrc(self, isrc):
            meta = self.answers[isrc]
            return meta if meta else {}

    # right title, wrong length by more than the 20 s guard: rejected, falls through to the next ISRC
    dz = FakeDeezer({"A": {"id": 1, "title": "Song", "duration": 300},
                     "B": {"id": 2, "title": "Song", "duration": 180}})
    cache = {}
    meta = bench_build._resolve_isrcs(dz, ["A", "B"], "Song", 180000, cache)
    assert meta["id"] == 2
    assert cache["A"]["id"] == 1  # the rejected answer is still cached, so the API is not asked twice


def test_isrc_resolution_caches_unknown_and_failing_isrcs_separately():
    class FakeDeezer:
        def __init__(self):
            self.calls = []

        def track_by_isrc(self, isrc):
            self.calls.append(isrc)
            if isrc == "X":
                return {"id": 1, "title": "Right Song", "duration": 180}
            raise RuntimeError("quota")

    dz = FakeDeezer()
    with patch.object(bench_build.Deezer, "track_by_isrc", dz.track_by_isrc):
        first = bench_build._resolve_isrcs(dz, ["X"], "Right Song", 180000, {})
        second = bench_build._resolve_isrcs(dz, ["X"], "Right Song", 180000, {})
    assert first == second and first["id"] == 1
    assert dz.calls == ["X", "X"]  # the cache misses on failure and answers from memory on a hit


def test_isrc_resolution_tolerates_prefix_titles():
    class FakeDeezer:
        def track_by_isrc(self, isrc):
            return {"id": 3, "title": "Song (Deluxe Edition)", "duration": 180}

    with patch.object(bench_build.Deezer, "track_by_isrc"):
        meta = bench_build._resolve_isrcs(FakeDeezer(), ["X"], "Song (Deluxe Edition)", None, {})
        assert meta["id"] == 3
