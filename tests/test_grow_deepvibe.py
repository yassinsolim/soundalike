"""grow_deepvibe: artist resolution, dedup, checkpointing without the network.

Pins ``soundalike.ml.grow_deepvibe``: ``_artist_id`` error swallowing, the
grow loop's re-embed guard against already-stored ids, per-track exception
survival, checkpoint saves and the final library write.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

import soundalike.ml.grow_deepvibe as gdv
from soundalike.ml.deepvibe import DeepVibeIndex
from soundalike.ml.grow_deepvibe import _artist_id, grow


def test_artist_id_returns_none_when_deezer_errors(tmp_path, monkeypatch):
    class BoomSession:
        def get(self, *a, **k):
            raise requests.RequestException("offline")

    assert _artist_id(BoomSession(), "anything") is None


def test_artist_id_reads_the_first_search_hit():
    class Session:
        def __init__(self, payload):
            self.payload = payload

        def get(self, url, params=None, timeout=None):
            return SimpleNamespace(json=lambda: self.payload)

    hit = Session({"data": [{"id": 4242}]})
    assert _artist_id(hit, "artist") == 4242
    empty = Session({"data": []})
    assert _artist_id(empty, "nobody") is None


class _FakeClient:
    def __init__(self, tracks):
        self.tracks = tracks

    def artist_top_tracks(self, artist_id, limit):
        return self.tracks

    def related_artists(self, artist_id, limit):
        return []

    def download_preview(self, track, dest):
        dest.write_bytes(b"mp3")
        return dest


class _FakeExtractor:
    def __init__(self):
        self.calls = 0

    def embed_spec(self, spec):
        self.calls += 1
        return np.full(8, float(self.calls), np.float32)


@pytest.fixture
def patched(tmp_path, monkeypatch):
    track = SimpleNamespace(
        id=99, title="T", artist="A", has_preview=True
    )
    client = _FakeClient([track])
    extractor = _FakeExtractor()
    monkeypatch.setattr(gdv, "DeezerClient", lambda: client)
    monkeypatch.setattr(gdv, "EncoderExtractor", lambda model_dir: extractor)
    monkeypatch.setattr(gdv, "vibe_from_file", lambda p: SimpleNamespace(vector=lambda: np.zeros(29, np.float32)))
    monkeypatch.setattr(gdv, "load_audio", lambda *a, **k: np.zeros(1000, np.float32))
    monkeypatch.setattr(gdv, "log_mel_full", lambda *a, **k: np.zeros((128, 10)))
    monkeypatch.setattr(gdv, "_fit_frames", lambda spec, frames: spec)
    monkeypatch.setattr(gdv.time, "sleep", lambda s: None)
    monkeypatch.setattr(gdv, "_artist_id", lambda session, name: 1)
    return client, extractor, tmp_path



def test_grow_skips_tracks_already_in_the_library(patched):
    client, extractor, tmp_path = patched
    index_path = tmp_path / "index.npz"
    DeepVibeIndex([99], ["T"], ["A"], np.zeros((1, 8), np.float32),
                  np.zeros((1, 29), np.float32)).save(index_path)
    result = grow(index_path, tmp_path, per_artist=5)
    assert list(result.track_ids) == [99]
    assert extractor.calls == 0, "already-present track was re-embedded"


def test_grow_appends_new_tracks_and_persists(patched):
    client, extractor, tmp_path = patched
    index_path = tmp_path / "index.npz"
    result = grow(index_path, tmp_path, per_artist=5, checkpoint_every=1)
    assert list(result.track_ids) == [99]
    assert extractor.calls == 1
    reloaded = DeepVibeIndex.load(index_path)
    assert list(reloaded.track_ids) == [99]
    assert reloaded.neural.shape[1] == 8


def test_grow_keeps_running_when_one_track_fails_to_embed(patched):
    client, extractor, tmp_path = patched

    def broken_embed(spec):
        raise RuntimeError("encoder exploded")

    extractor.embed_spec = broken_embed
    index_path = tmp_path / "index.npz"
    result = grow(index_path, tmp_path, per_artist=5)
    assert list(result.track_ids) == [], "failed track must not join the library"
    assert index_path.exists(), "final save still happens"


def test_grow_swallows_related_artist_fetch_failures(patched):
    client, extractor, tmp_path = patched

    def broken_top(artist_id, limit):
        raise RuntimeError("deezer is down")

    client.artist_top_tracks = broken_top
    result = grow(tmp_path / "index.npz", tmp_path, per_artist=5)
    assert len(result.track_ids) == 0
