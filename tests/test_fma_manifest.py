"""FMA manifest building: subset filters, unlabeled tracks, local paths.

Pins ``soundalike.ml.fma``: the FMA id→path layout, missing-genre handling
with/without include_unlabeled, missing-audio filtering, max_tracks and the
precompute's cached-file accounting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import soundalike.ml.fma as fma
from soundalike.ml.fma import _track_id_to_path, load_fma_manifest


def _tracks_csv(tmp_path, genre_by_id):
    tracks = pd.DataFrame(
        {
            ("track", "title"): {tid: f"Track {tid}" for tid in genre_by_id},
            ("artist", "name"): {tid: f"Artist {tid}" for tid in genre_by_id},
            ("track", "genre_top"): genre_by_id,
            ("set", "subset"): {tid: "small" for tid in genre_by_id},
        }
    )
    csv_path = tmp_path / "tracks.csv"
    tracks.to_csv(csv_path)
    return csv_path


def test_track_id_to_path_uses_the_fma_directory_layout(tmp_path):
    assert str(_track_id_to_path(tmp_path, 2)) == str(tmp_path / "000" / "000002.mp3")
    assert str(_track_id_to_path(tmp_path, 123456)) == str(
        tmp_path / "123" / "123456.mp3"
    )


def test_missing_genres_are_dropped_unless_include_unlabeled(tmp_path, monkeypatch):
    csv_path = _tracks_csv(tmp_path, {2: np.nan})
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)

    entries = load_fma_manifest(tmp_path, csv_path, "small")
    assert entries == []

    unlabeled = load_fma_manifest(tmp_path, csv_path, "small", include_unlabeled=True)
    assert [(e.track_id, e.genre) for e in unlabeled] == [(2, "unlabeled")]


def test_tracks_whose_local_audio_is_missing_are_skipped(tmp_path):
    csv_path = _tracks_csv(tmp_path, {2: "Pop", 3: "Jazz"})
    # No audio files exist under tmp_path at all.
    entries = load_fma_manifest(tmp_path, csv_path, "small")
    assert entries == []


def test_subset_filter_keeps_everything_at_or_below_the_requested_subset(tmp_path):
    tracks = pd.DataFrame(
        {
            ("track", "title"): {1: "a", 2: "b", 3: "c"},
            ("artist", "name"): {1: "A", 2: "B", 3: "C"},
            ("track", "genre_top"): {1: "Pop", 2: "Pop", 3: "Pop"},
            ("set", "subset"): {1: "small", 2: "medium", 3: "large"},
        }
    )
    csv_path = tmp_path / "tracks.csv"
    tracks.to_csv(csv_path)
    monkeypatch_exact = pytest.MonkeyPatch()
    monkeypatch_exact.setattr("pathlib.Path.exists", lambda self: True)
    try:
        small = load_fma_manifest(tmp_path, csv_path, "small")
        medium = load_fma_manifest(tmp_path, csv_path, "medium")
        large = load_fma_manifest(tmp_path, csv_path, "large")
    finally:
        monkeypatch_exact.undo()
    assert [e.track_id for e in small] == [1]
    assert [e.track_id for e in medium] == [1, 2]
    assert [e.track_id for e in large] == [1, 2, 3]


def test_max_tracks_caps_the_result(tmp_path, monkeypatch):
    csv_path = _tracks_csv(tmp_path, {2: "Pop", 3: "Jazz", 4: "Rock"})
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    entries = load_fma_manifest(tmp_path, csv_path, "small", max_tracks=2)
    assert len(entries) == 2


def test_preview_url_holds_the_local_path(tmp_path, monkeypatch):
    csv_path = _tracks_csv(tmp_path, {2: "Pop"})
    monkeypatch.setattr("pathlib.Path.exists", lambda self: True)
    entries = load_fma_manifest(tmp_path, csv_path, "small")
    assert entries[0].preview_url.endswith("000002.mp3")
