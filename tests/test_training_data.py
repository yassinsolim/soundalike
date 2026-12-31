"""Training-data collection and precompute when a download or write fails."""

from __future__ import annotations

import numpy as np
import pytest
import requests

from soundalike.audio.previews import DeezerTrack
from soundalike.ml import data
from soundalike.ml.collect import DatasetCollector, TrackEntry


class _Deezer:
    session = None

    def _get(self, path, params=None):
        if path == "/genre/1/artists":
            raise RuntimeError("Deezer rate limit: retries exhausted.")
        return {"data": [{"id": 20}, {"id": 21}]}

    def artist_top_tracks(self, artist_id, limit=25):
        if artist_id == 20:
            raise RuntimeError("Deezer API error: no data")
        return [DeezerTrack(5, "Song", "Artist", artist_id, "https://preview")]


def test_collect_keeps_going_past_a_failed_genre_and_artist(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    entries = DatasetCollector(client=_Deezer()).collect(
        genres={1: "broken", 2: "pop"}, progress=lambda _m: None
    )
    assert [(e.track_id, e.genre) for e in entries] == [(5, "pop")]


class _Previews:
    def get(self, url, timeout=None):
        response = requests.Response()
        response.status_code = 200
        response._content = b"mp3"
        return response


def _entry():
    return TrackEntry(1, "Song", "Artist", "pop", "https://preview")


@pytest.fixture
def decoded(monkeypatch):
    monkeypatch.setattr(data.requests, "Session", _Previews)
    monkeypatch.setattr(data, "load_audio", lambda *_a: np.zeros(8, np.float32))
    monkeypatch.setattr(data, "log_mel_full", lambda *_a: np.ones((2, 3), np.float32))


def test_interrupted_precompute_leaves_no_partial_spectrogram(tmp_path, monkeypatch, decoded):
    real_save = np.save

    def interrupted(target, array):
        handle = open(target, "wb") if not hasattr(target, "write") else target
        handle.write(b"\x93NUMPY partial")
        handle.flush()
        raise KeyboardInterrupt

    monkeypatch.setattr(data.np, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        data.precompute_spectrograms([_entry()], tmp_path, progress=lambda _m: None)
    assert list(tmp_path.iterdir()) == []

    # The next run must redo the track instead of trusting a damaged file.
    monkeypatch.setattr(data.np, "save", real_save)
    assert data.precompute_spectrograms([_entry()], tmp_path, progress=lambda _m: None) == 1
    (saved,) = tmp_path.iterdir()
    assert np.load(saved).shape == (2, 3)
