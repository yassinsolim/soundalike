"""Regression tests for the offline benchmark, evaluation and report modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from soundalike.ml import external_validation
from soundalike.ml.benchmark import (
    fixed_pair_precision,
    same_artist_map,
    same_artist_recall,
)
from soundalike.ml.coverage_audit import build_audit_report
from soundalike.ml.real_benchmark import ProductionRanker
from soundalike.ml.recommend import TrainedRecommender


def _artist_blocks(n_artists: int, per_artist: int):
    """Unit vectors where every artist's songs are closest to each other."""
    rng = np.random.default_rng(0)
    vectors = np.repeat(np.eye(n_artists), per_artist, axis=0)
    vectors += 0.01 * rng.standard_normal(vectors.shape)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, np.repeat([f"artist{i}" for i in range(n_artists)], per_artist)


def test_same_artist_metrics_accept_a_library_smaller_than_the_cutoff():
    vectors, artists = _artist_blocks(20, 4)  # 80 songs, below max_rank=100

    assert same_artist_map(vectors, artists) == pytest.approx(1.0)
    assert same_artist_recall(vectors, artists, k=80) == {
        "recall_at_k": 1.0, "mrr": 1.0, "n": 80,
    }
    assert fixed_pair_precision(
        vectors, np.ones(80, dtype=bool), [(0, 1), (4, 79)], k=80
    ) == 1.0


def test_hubness_reference_drops_collaborations_of_held_out_artists():
    artists = np.array(["Elvis Costello & The Attractions", "Blur", "Pulp", "Suede"])
    vectors = np.eye(4, dtype=np.float32)
    ranker = ProductionRanker(
        SimpleNamespace(
            titles=np.array(["Pump It Up", "Song 2", "Disco 2000", "Trash"]),
            artists=artists,
            track_ids=np.arange(4),
            _neural=vectors,
        ),
        heldout={"elvis costello", "the attractions"},
    )

    report = ranker.fit_hubness()

    assert report["n_reference"] == 3
    # A row outside the reference set is orthogonal to all of it.
    assert ranker._hubness[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(ranker._hubness[1:] > 0.5)


def test_external_overlap_does_not_equate_symbol_only_artists(tmp_path, monkeypatch):
    catalogue = SimpleNamespace(
        titles=np.array(["Change (In the House of Flies)", "Heart of Hearts", "Bitches", "Digital Bath"]),
        artists=np.array(["Deftones", "!!!", "††† (Crosses)", "Someone Else"]),
    )
    # run() imports the web recommender lazily.
    for name in ("webapp", "webapp.api", "webapp.api._reco"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["webapp.api._reco"].WebRecommender = (
        lambda path, enhance: type("Catalogue", (), {
            "titles": catalogue.titles,
            "artists": catalogue.artists,
            "__len__": lambda self: len(catalogue.titles),
        })()
    )
    monkeypatch.setattr(external_validation, "load_benchmark", lambda path: {"pairs": []})
    monkeypatch.setattr(external_validation, "held_out_artists", lambda benchmark: set())
    monkeypatch.setattr(
        external_validation, "PairResolver",
        lambda titles, artists: SimpleNamespace(query_row=lambda query: 0),
    )
    monkeypatch.setattr(
        external_validation, "ProductionRanker",
        lambda recommender, heldout: SimpleNamespace(rank=lambda row, method, n: [1, 2, 3]),
    )
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "sources": {},
        "rows": [{
            "title": "Change (In the House of Flies)", "artist": "Deftones",
            "listenbrainz": [], "deezer": ["††† (Crosses)", "Korn"],
        }],
    }), encoding="utf-8")

    result = external_validation.run(Path("index.npz"), Path("benchmark.json"), truth)

    # Only Crosses is related to Deftones; "!!!" is a different band.
    method = result["records"][0]["methods"]["production_baseline"]
    assert method["deezer_overlap_at_15"] == pytest.approx(1 / 3)


def test_learned_neighbours_leave_out_the_seed_song(monkeypatch):
    from soundalike.audio import previews
    from soundalike.ml import spectrogram

    track = SimpleNamespace(title="Bags", artist="Clairo", has_preview=True)
    monkeypatch.setattr(previews, "DeezerClient", lambda: SimpleNamespace(
        search_track=lambda title, artist: track,
        download_preview=lambda found, dest: None,
    ))
    monkeypatch.setattr(spectrogram, "load_audio", lambda path, sr: np.zeros(1))
    monkeypatch.setattr(spectrogram, "log_mel_full", lambda y, cfg: np.zeros((128, 256)))
    rec = TrainedRecommender.__new__(TrainedRecommender)
    rec.embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    rec.titles = np.array(["Bags", "Bags", "Sofia"])
    rec.artists = np.array(["Clairo", "Another Band", "Clairo"])
    rec.labels = np.array(["indie"] * 3)
    monkeypatch.setattr(rec, "_embed_spec", lambda spec: np.array([1.0, 0.0], dtype=np.float32))

    neighbours = rec.neighbors_for_song("bags", "clairo", n=2)

    assert [row[:2] for row in neighbours] == [("Bags", "Another Band"), ("Sofia", "Clairo")]


def test_results_figure_accepts_vibe_training_history(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    from soundalike.ml.visualize import results_figure

    np.savez(
        tmp_path / "embeddings.npz",
        embeddings=np.random.default_rng(0).standard_normal((40, 8)),
        labels=np.array(["jazz", "rock"] * 20),
    )
    # The keys train_vibe writes.
    (tmp_path / "history.json").write_text(json.dumps([
        {"epoch": 1, "contrast": 3.0, "vibe": 1.0, "knn_accuracy": 0.4, "silhouette": 0.0},
        {"epoch": 5, "contrast": 2.0, "vibe": 0.5, "knn_accuracy": 0.6, "silhouette": 0.1},
    ]))

    assert results_figure(tmp_path).stat().st_size > 0


def test_coverage_audit_counts_symbol_only_artists_in_a_json_index(tmp_path):
    index = tmp_path / "vibe_index.json"
    index.write_text(json.dumps({
        "entries": [{"artist": "¥$"}, {"artist": "Drake"}],
    }), encoding="utf-8")
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps({
        "schema_version": 1,
        "category_model": "curated_artist_anchor_proxy",
        "categories": [{
            "name": "rap", "description": "Rap anchors",
            "anchors": [{"artist": "Drake", "minimum_tracks": 1}],
        }],
    }), encoding="utf-8")

    report = build_audit_report(index, targets)

    assert report["index"]["entries"] == 2
    assert report["index"]["unknown_artist_entries"] == 1
    assert report["artist_presence_and_thinness"][0]["observed"] == 1
