"""Regression tests for the any-song preview downloader and the stem dissection cache."""

import errno
import json
from pathlib import Path

import numpy as np
import pytest

from soundalike.anysong import previews
from soundalike.anysong import stems as S


def test_save_meta_keeps_tracks_resolved_through_artist_batches(tmp_path, monkeypatch):
    class FakeDeezer:
        def __init__(self, path, **kwargs):
            self.path = Path(path)
            self.path.mkdir()

        def preview_path(self, tid):
            return self.path / f"{tid}.mp3"

        def _track(self, tid):
            return {"id": tid, "title": f"song {tid}", "duration": 200 + tid, "artist": {"id": 10, "name": "A"},
                    "preview": f"https://example.test/{tid}.mp3"}

        def artist_top_tracks(self, aid):
            return [self._track(tid) for tid in (1, 2)]

        def track(self, tid):
            return self._track(tid)

        def fetch_preview(self, tid, meta=None):
            self.preview_path(tid).write_bytes(b"x" * 10001)
            return self.preview_path(tid)

    monkeypatch.setattr(previews, "Deezer", FakeDeezer)
    ids, mapping, saved = tmp_path / "ids.txt", tmp_path / "artists.json", tmp_path / "tracks.jsonl"
    ids.write_text("1\n2\n3\n4\n")
    mapping.write_text(json.dumps({"1": 10, "2": 10, "3": 10}))
    previews.main(["--ids", str(ids), "--out", str(tmp_path / "cache"), "--artist-map", str(mapping),
                   "--save-meta", str(saved), "--workers", "2"])
    rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
    assert sorted((r["id"], r["title"], r["duration"]) for r in rows) == [
        (tid, f"song {tid}", 200 + tid) for tid in (1, 2, 3, 4)]


@pytest.mark.parametrize("step", ["write", "replace"])
def test_a_dissection_survives_a_failed_cache_write(tmp_path, monkeypatch, step):
    def full_disk(target, *args, **kwargs):
        if step == "write":
            Path(target).write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(*((S.np, "savez") if step == "write" else (S.os, "replace")), full_disk)
    row = {name: np.ones(shape, dtype) for name, (shape, dtype) in S.COLUMNS.items()}
    store = S.StemStore(None, tmp_path / "cache")
    store.put(1234, row)
    kept, source = store.get(1234)
    assert source == "cache"
    np.testing.assert_array_equal(kept["vec"], row["vec"])
    assert not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
