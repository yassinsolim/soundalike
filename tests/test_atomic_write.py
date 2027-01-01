"""Crash-safe writes: a failed body write must not touch the target or leave a temp file behind."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from soundalike._files import atomic_write


def test_atomic_write_replaces_target_with_written_bytes(tmp_path: Path):
    target = tmp_path / "cache.bin"
    with atomic_write(target) as fh:
        fh.write(b"payload")
    assert target.read_bytes() == b"payload"
    assert not list(tmp_path.glob(".*tmp")), "temp file left behind"


def test_atomic_write_overwrites_existing_file(tmp_path: Path):
    target = tmp_path / "cache.bin"
    target.write_bytes(b"stale")
    with atomic_write(target) as fh:
        fh.write(b"fresh")
    assert target.read_bytes() == b"fresh"


def test_failed_body_write_leaves_existing_file_untouched_and_no_temp(tmp_path: Path):
    target = tmp_path / "cache.bin"
    target.write_bytes(b"precious")

    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        with atomic_write(target) as fh:
            fh.write(b"half")
            raise Boom()

    assert target.read_bytes() == b"precious"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_first_write_cleans_up_temp_file(tmp_path: Path):
    target = tmp_path / "never-created.bin"
    with pytest.raises(RuntimeError):
        with atomic_write(target) as fh:
            raise RuntimeError("no bytes written either")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_accepts_string_paths(tmp_path: Path):
    target = tmp_path / "as-str.bin"
    with atomic_write(str(target)) as fh:
        fh.write(b"\x00\x01")
    assert target.read_bytes() == b"\x00\x01"


def test_atomic_write_refuses_to_clobber_when_open_is_denied(tmp_path: Path, monkeypatch):
    """O_EXCL + O_CREAT: an existing temp file makes os.open fail with EEXIST;
    the failure must propagate and no temp may be left behind."""
    target = tmp_path / "cache.bin"

    import soundalike._files as files_mod

    real_open = os.open
    seen = []

    def denying(path, flags, mode=0o777):
        seen.append(str(path))
        if str(path).endswith(".tmp"):
            raise FileExistsError(path)
        return real_open(path, flags, mode)

    monkeypatch.setattr(files_mod.os, "open", denying)
    with pytest.raises(FileExistsError):
        with atomic_write(target):
            pass
    assert seen, "os.open was never consulted"
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_mode_is_applied(tmp_path: Path):
    target = tmp_path / "secret.bin"
    with atomic_write(target, mode=0o600) as fh:
        fh.write(b"s")
    assert target.read_bytes() == b"s"
    if os.name == "posix":
        assert (target.stat().st_mode & 0o777) == 0o600
