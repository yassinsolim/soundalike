"""The index check names a damaged file instead of crashing, and the parity check can always write its report."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
from soundalike.anysong import index_check, serve_check
from test_anysong_index_check import _index


def _problems(root):
    return " | ".join(index_check.check(root)[0])


def test_a_damaged_index_is_reported_and_not_a_crash(tmp_path):
    _index(tmp_path)
    assert index_check.check(tmp_path)[0] == []

    cooc = tmp_path / "playlists" / "cooc.npz"
    np.savez(cooc, rows=np.array([], dtype=np.int64))
    np.save(tmp_path / "playlists" / "cf128.npy", np.ones((0, 4), np.float32))
    assert "playlists: 0 graph rows" in _problems(tmp_path)

    path = tmp_path / "samples" / "meta.json"
    meta = json.loads(path.read_text())
    path.write_text(json.dumps({key: value for key, value in meta.items() if key not in ("model", "proj_dim")}))
    assert "lacks model, proj_dim" in _problems(tmp_path)
    path.write_text(json.dumps({**meta, "proj_bits": 2}))
    assert "proj_bits 2" in _problems(tmp_path)
    path.write_text("[]")
    assert "samples" in _problems(tmp_path)


def test_the_parity_report_directory_exists_before_the_run_starts(tmp_path, monkeypatch):
    class Started(Exception):
        pass

    def engine(*_args, **_kwargs):
        raise Started

    monkeypatch.setattr(serve_check, "Engine", engine)
    out = tmp_path / "reports" / "today" / "parity.json"
    with pytest.raises(Started):
        serve_check.main(["--index", "i", "--previews", "p", "--bench", "b", "--device", "cpu", "--out", str(out)])
    assert out.parent.is_dir()
