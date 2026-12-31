"""Regressions in the encoder training tools: empty runs, unseeded weights, unlabeled tracks and torn datasets."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soundalike.ml import evaluate, pack, precompute, train_scale
from soundalike.ml.collect import DatasetCollector, TrackEntry
from soundalike.ml.spectrogram import augment


def _entries(n, genre="rock"):
    return [TrackEntry(i, f"song {i}", f"artist {i}", genre, "") for i in range(1, n + 1)]


def _dataset(tmp_path, n=10):
    """A manifest and its cached spectrograms."""
    manifest, specs = tmp_path / "manifest.csv", tmp_path / "specs"
    DatasetCollector.save(_entries(n), manifest)
    specs.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, n + 1):
        np.save(specs / f"{i}.npy", rng.standard_normal((128, 64)).astype(np.float32))
    return manifest, specs


def _quiet(*args):
    pass


@pytest.mark.parametrize("name", ["train", "train_scale"])
def test_training_refuses_a_batch_larger_than_the_dataset(tmp_path, name):
    pytest.importorskip("torch")
    import importlib

    module = importlib.import_module(f"soundalike.ml.{name}")
    manifest, specs = _dataset(tmp_path)
    options = {"epochs": 1, "batch_size": 64, "embedding_dim": 16, "progress": _quiet}
    if name == "train_scale":
        options.update(width=8, num_workers=0)
    with pytest.raises(ValueError, match="lower the batch size"):
        getattr(module, name)(manifest, specs, tmp_path / "out", **options)
    assert not (tmp_path / "out" / "encoder.pt").exists()


def _song_cache(path, artists):
    from soundalike.ml.spec_cache import SpecCache

    cache, rng = SpecCache(), np.random.default_rng(0)
    for i, artist in enumerate(artists, 1):
        cache.add(i, f"song {i}", artist, rng.standard_normal((128, 64)), np.zeros(4))
    cache.save(path)
    return path


def test_arcface_refuses_a_cache_where_no_artist_has_two_songs(tmp_path):
    pytest.importorskip("torch")
    from soundalike.ml.train_arcface import train_arcface

    cache = _song_cache(tmp_path / "cache.npz", [f"artist {i}" for i in range(20)])
    with pytest.raises(ValueError, match="Not enough artists"):
        train_arcface(cache, tmp_path / "out", epochs=1, crop=32, width=8, embedding_dim=16, progress=_quiet)


@pytest.mark.parametrize("name,function", [("train_fast", "train_packed"), ("train_vibe", "train_vibe"),
                                           ("train_artist", "train_artist"), ("train_arcface", "train_arcface")])
def test_a_training_seed_fixes_the_initial_weights(tmp_path, monkeypatch, name, function):
    torch = pytest.importorskip("torch")
    import importlib

    module = importlib.import_module(f"soundalike.ml.{name}")
    if name in ("train_fast", "train_vibe"):
        data, n = tmp_path / "packed.npz", 40
        np.savez(data, X=np.random.default_rng(0).standard_normal((n, 128, 64)).astype(np.float16),
                 genres=np.array(["rock", "jazz"] * (n // 2)), titles=np.array(["t"] * n),
                 artists=np.array(["a"] * n), track_ids=np.arange(n))
    else:
        data = _song_cache(tmp_path / "cache.npz", [f"artist {i // 4}" for i in range(40)])

    class Built(Exception):
        pass

    draws = []

    def encoder(**kwargs):
        draws.append(torch.rand(4).tolist())
        raise Built

    monkeypatch.setattr(module, "ResNetAudioEncoder", encoder)
    for seed in (0, 0, 1):
        torch.rand(1)  # whatever ran before in this process
        with pytest.raises(Built):
            getattr(module, function)(data, tmp_path / "out", seed=seed, progress=_quiet)
    assert draws[0] == draws[1] != draws[2]


def test_tracks_without_a_genre_are_not_scored(tmp_path, monkeypatch):
    path = tmp_path / "embeddings.npz"
    rng = np.random.default_rng(0)
    np.savez(path, embeddings=rng.standard_normal((30, 4)), labels=np.array(["rock", "jazz", "unlabeled"] * 10))
    seen = []

    def record(embeddings, labels, *args, **kwargs):
        seen.append((len(embeddings), set(labels.tolist())))
        return {}

    monkeypatch.setattr(evaluate, "knn_genre_probe", record)
    monkeypatch.setattr(evaluate, "nearest_neighbor_genre_match", lambda *a, **k: record(*a, **k) and 0.0)
    monkeypatch.setattr(evaluate, "silhouette", lambda *a, **k: record(*a, **k) and 0.0)
    report = evaluate.full_report(path)
    assert (report["n_tracks"], report["n_genres"]) == (20, 2)
    assert seen and all(entry == (20, {"rock", "jazz"}) for entry in seen)


def test_scaled_split_keeps_unlabeled_tracks_out_of_validation_and_test():
    entries = _entries(40, "unlabeled") + _entries(40, "rock")
    train, val, test = train_scale._stratified_split(entries)
    assert val and test
    assert {e.genre for e in val + test} == {"rock"}
    assert sum(e.genre == "unlabeled" for e in train) == 40


def test_genre_probe_works_on_fewer_tracks_than_neighbours():
    pytest.importorskip("sklearn")
    embeddings = np.random.default_rng(0).standard_normal((10, 4)).astype(np.float32)
    probe = evaluate.knn_genre_probe(embeddings, np.array(["rock", "jazz"] * 5), k=10)
    assert 0.0 <= probe["knn_accuracy"] <= 1.0


def test_a_failed_repack_keeps_the_previous_dataset(tmp_path, monkeypatch):
    manifest, specs = _dataset(tmp_path, 3)
    path = pack.pack(manifest, specs, tmp_path / "packed.npz", progress=_quiet)
    before = path.read_bytes()

    def torn(file, **arrays):
        Path(file).write_bytes(b"PK torn")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", torn)
    with pytest.raises(OSError):
        pack.pack(manifest, specs, path, progress=_quiet)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp*"))


def test_pack_returns_the_path_it_wrote_when_the_suffix_is_missing(tmp_path):
    manifest, specs = _dataset(tmp_path, 3)
    assert pack.pack(manifest, specs, tmp_path / "packed", progress=_quiet).is_file()


@pytest.mark.parametrize("system,expected", [("nt", 61), ("posix", 62)])
def test_worker_count_stays_within_what_windows_can_wait_on(tmp_path, monkeypatch, system, expected):
    asked = []

    def pool(max_workers):
        asked.append(max_workers)
        return nullcontext()

    monkeypatch.setattr(precompute, "os", SimpleNamespace(name=system, cpu_count=lambda: 64))
    monkeypatch.setattr(precompute, "ProcessPoolExecutor", pool)
    assert precompute.precompute_parallel([], tmp_path, progress=_quiet) == (0, 0)
    assert asked == [expected]


def test_masks_reach_the_last_mel_bin_and_the_last_frame():
    spec = np.ones((16, 16), dtype=np.float32)
    spec[0, 0] = 0.0  # the fill value; masks are one bin and one frame wide at this size
    rng = np.random.default_rng(0)
    views = [augment(spec, rng) for _ in range(300)]
    assert any(not view[-1].any() for view in views)
    assert any(not view[:, -1].any() for view in views)


def test_batch_masks_reach_the_last_mel_bin_and_the_last_frame():
    torch = pytest.importorskip("torch")
    from soundalike.ml.train_fast import _gpu_augment

    batch = torch.ones(1, 1, 16, 16)
    batch[0, 0, 0, 0] = 0.0
    rng = np.random.default_rng(0)
    views = [_gpu_augment(batch, 16, rng)[0, 0] for _ in range(300)]
    assert any(not view[-1].any() for view in views)
    assert any(not view[:, -1].any() for view in views)
