"""Regression tests for the training, harvesting, DSP and recommender audit."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


# --------------------------------------------------------- dataset recommender
@pytest.mark.parametrize("title, artist", [("About Damn Time", "Lizzo"), ("SNAP", "Rosa Linn")])
def test_second_dataset_row_of_the_seed_is_not_recommended(title, artist):
    from soundalike import ContentBasedRecommender, load_bundled_dataset

    rec = ContentBasedRecommender().fit(load_bundled_dataset())
    assert len(rec.dataset.find_all(title, artist)) > 1  # the row is really doubled
    got = [(r.title, r.artist) for r in rec.similar_to(title, artist)]
    assert got
    assert (title, artist) not in got


# ----------------------------------------------------------------- .env lookup
def test_env_file_in_working_directory_is_loaded(tmp_path):
    pytest.importorskip("dotenv")
    import soundalike.config as config

    # An install outside the project, run from the folder that holds .env.
    package = tmp_path / "site" / "installed"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy(config.__file__, package / "config.py")
    script = tmp_path / "site" / "run.py"  # dotenv treats `python -c` differently
    script.write_text(
        "from installed.config import Config\nprint(Config.from_env().lastfm_api_key)\n",
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("LASTFM_API_KEY=from-cwd\n", encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k != "LASTFM_API_KEY"}
    out = subprocess.run([sys.executable, str(script)], cwd=str(project), env=env,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "from-cwd"


# ------------------------------------------------------------------ harvesting
def _track(track_id):
    return SimpleNamespace(id=track_id, title=f"Song {track_id}", artist="Thin Artist",
                           artist_id=7, has_preview=True,
                           preview_url="https://example.test/x.mp3")


def _processed(track, *args):
    return track, np.zeros((2, 2), dtype=np.float32), np.zeros(3, dtype=np.float32)


def _fake_targeted(monkeypatch, observed, process):
    """One planned artist (minimum 5) whose top tracks are ids 1..10, no network."""
    from soundalike.ml import grow_broad

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def artist_top_tracks(self, artist_id, limit=10):
            return [_track(i) for i in range(1, 11)][:limit]

    plan = [{"artist": "Thin Artist", "category": "c", "observed": observed, "minimum": 5,
             "reason": "thin"}]
    monkeypatch.setattr(grow_broad, "load_targeted_crawl_plan", lambda path: plan)
    monkeypatch.setattr(grow_broad, "DeezerClient", Client)
    monkeypatch.setattr(grow_broad, "_target_artist_id", lambda session, name: 7)
    monkeypatch.setattr(grow_broad, "_process_candidate", process)
    return grow_broad


def test_targeted_harvest_fills_an_artist_whose_top_tracks_are_cached(monkeypatch, tmp_path):
    grow_broad = _fake_targeted(monkeypatch, 2, _processed)
    from soundalike.ml.spec_cache import SpecCache

    path = tmp_path / "cache.npz"
    cache = SpecCache()
    for i in (1, 2):
        _, spec, vibe = _processed(None)
        cache.add(i, f"Song {i}", "Thin Artist", spec, vibe)
    cache.save(path)

    grow_broad.harvest_targeted_to_cache(path, tmp_path / "audit.json", max_artists=1,
                                         max_tracks=10, max_api_calls=20,
                                         progress=lambda _: None)
    assert sorted(SpecCache.load(path).track_ids) == [1, 2, 3, 4, 5]


def test_targeted_harvest_keeps_finished_tracks_when_the_budget_runs_out(monkeypatch, tmp_path):
    def process(track, *args):
        if track.id == 2:
            raise grow_broad.ApiCallBudgetExceeded("exhausted")
        return _processed(track)

    grow_broad = _fake_targeted(monkeypatch, 0, process)
    from soundalike.ml.spec_cache import SpecCache

    path = tmp_path / "cache.npz"
    with pytest.raises(grow_broad.ApiCallBudgetExceeded):
        grow_broad.harvest_targeted_to_cache(path, tmp_path / "audit.json", max_artists=1,
                                             max_tracks=10, max_api_calls=20,
                                             progress=lambda _: None)
    assert path.exists()
    assert sorted(SpecCache.load(path).track_ids) == [1, 3, 4, 5]


def test_broad_harvest_gathers_again_after_an_offline_run(monkeypatch, tmp_path):
    from soundalike.ml import grow_broad

    online = []

    class Client:
        def artist_top_tracks(self, artist_id, limit=10):
            if not online:
                raise ConnectionError("offline")
            return [_track(1), _track(2)]

    monkeypatch.setattr(grow_broad, "DeezerClient", Client)
    monkeypatch.setattr(grow_broad, "_gather_artist_ids", lambda *a, **k: [7])
    monkeypatch.setattr(grow_broad, "_process_candidate", _processed)
    path = tmp_path / "cache.npz"
    assert len(grow_broad.harvest_broad_to_cache(path, progress=lambda _: None)) == 0
    online.append(True)
    assert len(grow_broad.harvest_broad_to_cache(path, progress=lambda _: None)) == 2


def test_harvest_decodes_each_preview_once(monkeypatch, tmp_path):
    librosa = pytest.importorskip("librosa")
    from soundalike.ml import grow_broad
    from soundalike.ml.spectrogram import SpectrogramConfig

    loads = []
    signal = np.random.default_rng(0).normal(0, 0.1, 22050 * 2).astype(np.float32)

    def load(path, sr=None, **kwargs):
        loads.append(path)
        return signal, sr

    monkeypatch.setattr(librosa, "load", load)
    monkeypatch.setattr(grow_broad, "_fresh_preview", lambda *a, **k: "https://example.test/x.mp3")
    monkeypatch.setattr(grow_broad.requests, "get", lambda *a, **k: SimpleNamespace(
        content=b"mp3", status_code=200, ok=True, raise_for_status=lambda: None))
    assert grow_broad._process_candidate(_track(1), SpectrogramConfig(), tmp_path) is not None
    assert len(loads) == 1


# ---------------------------------------------------------------- DSP features
def _count_stfts(monkeypatch, librosa):
    from librosa.core import spectrum

    calls = []
    real = spectrum.stft

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(spectrum, "stft", counted)
    monkeypatch.setattr(librosa, "stft", counted)
    return calls


def _signal(kind):
    sr = 22050
    t = np.arange(sr * 6) / sr
    if kind == "silence":
        return np.zeros(len(t), dtype=np.float32), sr
    rng = np.random.default_rng(0)
    clicks = (np.sin(2 * np.pi * 2 * t) > 0.98) * rng.normal(0, 0.5, len(t))
    tone = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t)
    return (tone + clicks).astype(np.float32), sr


@pytest.mark.parametrize("kind", ["music", "silence"])
def test_dsp_features_share_one_stft_with_unchanged_values(monkeypatch, kind):
    librosa = pytest.importorskip("librosa")
    from soundalike.audio.features import features_from_signal
    from soundalike.audio.vibe import vibe_from_signal

    y, sr = _signal(kind)
    # The shipped index holds values computed by librosa's own per-call path.
    f = librosa.feature
    expected = {
        "tempo": np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0],
        "centroid": np.mean(f.spectral_centroid(y=y, sr=sr)),
        "rolloff": np.mean(f.spectral_rolloff(y=y, sr=sr)),
        "bandwidth": np.mean(f.spectral_bandwidth(y=y, sr=sr)),
        "contrast": np.mean(f.spectral_contrast(y=y, sr=sr)),
        "onset_rate": len(librosa.onset.onset_detect(y=y, sr=sr, units="time")) / (len(y) / sr),
    }
    mfcc = np.mean(f.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)

    calls = _count_stfts(monkeypatch, librosa)
    vibe = vibe_from_signal(y, sr)
    vibe_stfts = len(calls)
    acoustic = features_from_signal(y, sr)

    assert vibe.tempo == pytest.approx(expected["tempo"], rel=1e-6)
    assert vibe.brightness == pytest.approx(expected["centroid"], rel=1e-6)
    assert vibe.rolloff == pytest.approx(expected["rolloff"], rel=1e-6)
    assert vibe.onset_rate == pytest.approx(expected["onset_rate"], rel=1e-6)
    np.testing.assert_allclose(vibe.mfcc, mfcc, rtol=1e-5)
    assert acoustic.tempo == vibe.tempo
    assert acoustic.spectral_centroid == vibe.brightness
    assert acoustic.spectral_rolloff == vibe.rolloff
    assert acoustic.spectral_bandwidth == pytest.approx(expected["bandwidth"], rel=1e-6)
    assert acoustic.spectral_contrast == pytest.approx(expected["contrast"], rel=1e-6)
    np.testing.assert_allclose(acoustic.mfcc, mfcc, rtol=1e-5)
    assert (vibe_stfts, len(calls) - vibe_stfts) == (1, 1)


# --------------------------------------------------------- supervised training
@pytest.fixture
def labelled(monkeypatch, tmp_path):
    """40 tracks by 10 artists with spectrograms on disk, and a train() helper."""
    pytest.importorskip("torch")
    from soundalike.ml import supervised
    from soundalike.ml.collect import TrackEntry

    rng = np.random.default_rng(0)
    entries = [TrackEntry(i, f"t{i}", f"artist{i // 4}", f"genre{i // 4 % 2}", "")
               for i in range(40)]
    for e in entries:
        np.save(tmp_path / f"{e.track_id}.npy", rng.normal(size=(128, 300)).astype(np.float32))
    monkeypatch.setattr(supervised, "_device", lambda: "cpu")
    monkeypatch.setattr(supervised, "precompute_spectrograms", lambda *a, **k: None)
    monkeypatch.setattr(supervised.DatasetCollector, "load", staticmethod(lambda path: entries))

    def train():
        return supervised.train_supervised(tmp_path / "m.csv", tmp_path, tmp_path / "out",
                                           epochs=0, batch_size=8, progress=lambda _: None)

    return SimpleNamespace(module=supervised, entries=entries, train=train, out=tmp_path / "out")


@pytest.fixture
def split(monkeypatch, labelled):
    """The (train, validation) subsets train_supervised builds."""
    import torch.utils.data as data

    subsets = []

    class Recorded(data.Subset):
        def __init__(self, dataset, indices):
            super().__init__(dataset, indices)
            subsets.append(self)

    monkeypatch.setattr(data, "Subset", Recorded)
    labelled.train()
    return subsets


def test_supervised_validation_shares_no_artist_with_training(split, labelled):
    train, val = split
    assert sorted([*train.indices, *val.indices]) == list(range(40))
    assert len(val) == 8  # still val_frac of the tracks
    artist = [e.artist for e in labelled.entries]
    assert not {artist[i] for i in train.indices} & {artist[i] for i in val.indices}


def test_supervised_validation_clips_are_not_augmented(split):
    val = split[1]
    for i in range(len(val)):
        assert np.array_equal(val[i][0].numpy(), val[i][0].numpy())


def test_supervised_embeds_the_library_in_batches(monkeypatch, labelled):
    sizes = []
    forward = labelled.module.AudioEncoder.forward

    def recorded(self, x, *args, **kwargs):
        sizes.append(len(x))
        return forward(self, x, *args, **kwargs)

    monkeypatch.setattr(labelled.module.AudioEncoder, "forward", recorded)
    labelled.train()
    assert np.load(labelled.out / "embeddings.npz")["embeddings"].shape == (40, 128)
    assert max(sizes) <= 8


def test_supervised_keeps_the_encoder_when_the_embedding_step_fails(monkeypatch, labelled):
    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(labelled.module.np, "savez", fail)
    with pytest.raises(MemoryError):
        labelled.train()
    assert (labelled.out / "encoder.pt").exists()
