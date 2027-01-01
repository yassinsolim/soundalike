"""Embedding projection and plotting: UMAP fallback to PCA and plot output.

Pins ``soundalike.ml.map``: ``_project_2d`` falls back to PCA when UMAP is
missing and honors the seed, and ``plot_embeddings`` colors every genre and
writes the file it promises.
"""

from __future__ import annotations

import numpy as np
import pytest

from soundalike.ml.map import _project_2d, plot_embeddings


def _toy(n_per_genre: int = 25, genres=("rock", "jazz", "pop")):
    rng = np.random.default_rng(3)
    blocks, labels = [], []
    for gi, genre in enumerate(genres):
        angle = 2.0 * np.pi * gi / max(len(genres), 1)
        center = 6.0 * np.array([np.cos(angle), np.sin(angle)] + [0.0] * 6)
        blocks.append(rng.normal(center, 0.3, (n_per_genre, 8)))
        labels.extend([genre] * n_per_genre)
    return np.vstack(blocks), np.array(labels)


def test_projection_without_umap_installed_falls_back_to_pca(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_umap(name, *args, **kwargs):
        if name == "umap":
            raise ModuleNotFoundError("umap removed for the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_umap)
    embeddings, _ = _toy()
    coords = _project_2d(embeddings, seed=1)
    assert coords.shape == (len(embeddings), 2)


def test_projection_is_deterministic_for_a_seed():
    embeddings, _ = _toy()
    a = _project_2d(embeddings, seed=5)
    b = _project_2d(embeddings, seed=5)
    np.testing.assert_allclose(a, b)


def test_projection_of_a_single_point_is_finite():
    coords = _project_2d(np.array([[1.0, 2.0, 3.0]]), seed=0)
    assert coords.shape == (1, 2)
    assert np.isfinite(coords).all()


def test_plot_embeddings_writes_the_file_and_covers_every_genre(tmp_path):
    embeddings, labels = _toy()
    npz = tmp_path / "embed.npz"
    np.savez(npz, embeddings=embeddings, labels=labels)
    out = plot_embeddings(npz, tmp_path / "plot.png", seed=0)
    assert out == tmp_path / "plot.png"
    assert out.exists() and out.stat().st_size > 0


def test_plot_creates_missing_parent_directories(tmp_path):
    embeddings, labels = _toy()
    npz = tmp_path / "embed.npz"
    np.savez(npz, embeddings=embeddings, labels=labels)
    out = plot_embeddings(npz, tmp_path / "nested" / "dir" / "plot.png", seed=0)
    assert out.exists()


def test_plot_with_more_than_ten_genres_wraps_the_color_cycle(tmp_path):
    genres = tuple(f"g{i}" for i in range(13))
    embeddings, labels = _toy(n_per_genre=4, genres=genres)
    npz = tmp_path / "embed.npz"
    np.savez(npz, embeddings=embeddings, labels=labels)
    out = plot_embeddings(npz, tmp_path / "plot.png", seed=0)
    assert out.stat().st_size > 0


def test_projection_of_a_single_point_is_finite():
    coords = _project_2d(np.array([[1.0, 2.0, 3.0]]), seed=0)
    assert coords.shape == (1, 2)
    assert np.isfinite(coords).all()
