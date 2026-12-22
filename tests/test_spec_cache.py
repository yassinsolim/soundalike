"""Tests for the harvest-once spec cache (data structure only, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from soundalike.ml import spec_cache
from soundalike.ml.spec_cache import SpecCache


def _spec():
    return np.random.randn(128, 256).astype(np.float32)


def _vibe():
    return np.random.randn(29).astype(np.float32)


def test_add_and_len():
    c = SpecCache()
    c.add(1, "Song A", "Artist A", _spec(), _vibe())
    c.add(2, "Song B", "Artist B", _spec(), _vibe())
    assert len(c) == 2
    assert c.has(1) and c.has(2) and not c.has(3)


def test_dedup_by_track_id():
    c = SpecCache()
    c.add(7, "First", "A", _spec(), _vibe())
    c.add(7, "Duplicate", "A", _spec(), _vibe())
    assert len(c) == 1
    assert c.titles[0] == "First"


def test_specs_stored_float16():
    c = SpecCache()
    c.add(1, "S", "A", _spec(), _vibe())
    assert c.specs[0].dtype == np.float16
    assert c.specs[0].shape == (128, 256)


def test_save_load_roundtrip(tmp_path):
    c = SpecCache()
    for i in range(5):
        c.add(i, f"T{i}", f"A{i}", _spec(), _vibe())
    p = tmp_path / "cache.npz"
    c.save(p)
    d = SpecCache.load(p)
    assert len(d) == 5
    assert list(d.track_ids) == [0, 1, 2, 3, 4]
    assert d.specs[0].shape == (128, 256)
    assert d.vibe[0].shape == (29,)
    # Loading a saved cache preserves dedup state.
    d.add(2, "dup", "x", _spec(), _vibe())
    assert len(d) == 5


def test_load_numpy_array_ids(tmp_path):
    # Regression: constructor must accept numpy arrays (from np.load) without
    # tripping the ambiguous-truth-value error.
    c = SpecCache()
    c.add(100, "T", "A", _spec(), _vibe())
    p = tmp_path / "c.npz"
    c.save(p)
    d = SpecCache.load(p)
    assert isinstance(d.track_ids[0], int)
    assert d.has(100)


def test_deduped_collapses_variants():
    c = SpecCache()
    c.add(1, "Bags", "Clairo", _spec(), _vibe())
    c.add(2, "Bags - Sped Up", "Clairo", _spec(), _vibe())
    c.add(3, "Bags (Remastered 2020)", "Clairo", _spec(), _vibe())
    c.add(4, "Bags (feat. Someone)", "Clairo", _spec(), _vibe())
    c.add(5, "Different Song", "Clairo", _spec(), _vibe())
    c.add(6, "Bags", "Other Artist", _spec(), _vibe())
    d = c.deduped()
    # The four Clairo "Bags" variants collapse to one; distinct title/artist kept.
    assert len(d) == 3
    keys = {(t, a) for t, a in zip(d.titles, d.artists)}
    assert ("Bags", "Clairo") in keys
    assert ("Different Song", "Clairo") in keys
    assert ("Bags", "Other Artist") in keys


def test_deduped_preserves_spec_shape():
    c = SpecCache()
    c.add(1, "X", "A", _spec(), _vibe())
    c.add(2, "Y", "B", _spec(), _vibe())
    d = c.deduped()
    assert len(d) == 2
    assert d.specs[0].shape == (128, 256)
    assert d.vibe[0].shape == (29,)


def test_deduped_keeps_different_non_latin_songs():
    c = SpecCache()
    c.add(1, "夜に駆ける", "YOASOBI", _spec(), _vibe())
    c.add(2, "群青", "YOASOBI", _spec(), _vibe())
    c.add(3, "群青 (Live)", "YOASOBI", _spec(), _vibe())
    c.add(4, "Кукушка", "Кино", _spec(), _vibe())
    c.add(5, "Группа крови", "Кино", _spec(), _vibe())
    assert list(c.deduped().track_ids) == [1, 2, 4, 5]


def test_interrupted_save_keeps_the_previous_cache(tmp_path, monkeypatch):
    path = tmp_path / "cache.npz"
    c = SpecCache()
    c.add(1, "Song", "Artist", _spec(), _vibe())
    c.save(path)

    def interrupted(target, **_arrays):
        handle = target if hasattr(target, "write") else open(target, "wb")
        handle.write(b"partial")
        handle.flush()
        raise KeyboardInterrupt

    monkeypatch.setattr(spec_cache.np, "savez", interrupted)
    with pytest.raises(KeyboardInterrupt):
        c.save(path)
    assert len(SpecCache.load(path)) == 1
    assert list(tmp_path.iterdir()) == [path]


def test_harvest_survives_a_failed_related_artist_lookup(tmp_path, monkeypatch):
    def rate_limited(*_args):
        raise RuntimeError("Deezer rate limit: retries exhausted.")

    asked = []
    monkeypatch.setattr(spec_cache, "_artist_id", lambda _session, _name: 7)
    monkeypatch.setattr(spec_cache.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(spec_cache.DeezerClient, "related_artists", rate_limited)
    monkeypatch.setattr(
        spec_cache.DeezerClient, "artist_top_tracks",
        lambda _self, artist_id, _limit: asked.append(artist_id) or [],
    )
    spec_cache.harvest_to_cache(tmp_path / "c.npz", ["Someone"], progress=lambda _m: None)
    assert asked == [7]
