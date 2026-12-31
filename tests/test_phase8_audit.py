"""Failures that used to be silent, misreported or impossible to retry in the CLI, ML and index tools."""

from __future__ import annotations

import json

import numpy as np
import pytest

from soundalike.features import FeatureConfig
from soundalike.ml import semantic_predictor
from soundalike.ml.related_artists_rerank import RelatedArtistGraph
from test_ratings_aggregate import _module, _sign, _v16_export


@pytest.mark.parametrize("weight", [float("nan"), float("inf")])
def test_feature_weights_that_are_not_finite_are_refused(weight):
    with pytest.raises(ValueError, match="bpm"):
        FeatureConfig(weights={"bpm": weight}).validate()


def _graph(tmp_path, related):
    for stem, names in related.items():
        (tmp_path / f"dz_{stem}.json").write_text(json.dumps({"names": names}), encoding="utf-8")
    return RelatedArtistGraph(acc_cache_dir=tmp_path, use_manual=False, boost=0.5)


def test_artists_without_latin_letters_are_not_related_to_each_other(tmp_path):
    graph = _graph(tmp_path, {"宇多田ヒカル": ["Adele"]})
    scores = graph.score_boost(np.ones(2), np.array(["Адель", "Adele"]), "椎名林檎")
    np.testing.assert_array_equal(scores, [1.0, 1.0])


def test_an_artist_whose_own_name_has_a_comma_is_found_in_the_graph(tmp_path):
    graph = _graph(tmp_path, {"frank_ocean": ["Tyler, The Creator"]})
    assert graph.related_set("Tyler, The Creator") == {"frank ocean"}
    artists = np.array(["Tyler, The Creator", "Frank Ocean, Jay-Z", "Adele"])
    np.testing.assert_array_equal(graph.build_boost_vector(artists, "Frank Ocean"), [1.5, 1.0, 1.0])
    # A credit list still counts as its first artist.
    np.testing.assert_array_equal(graph.build_boost_vector(artists, "Tyler, The Creator"), [1.0, 1.5, 1.0])


def test_a_failed_predictor_write_leaves_nothing_that_blocks_the_retry(tmp_path, monkeypatch):
    model, report = tmp_path / "model.npz", tmp_path / "report.json"

    def disk_full(handle, **_arrays):
        handle.write(b"PK")
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", disk_full)
        with pytest.raises(OSError, match="No space"):
            semantic_predictor._write_npz_exclusive(model, {"a": np.arange(3)})
    with pytest.raises(TypeError):
        semantic_predictor._write_json_exclusive(report, {"a": 1, "b": object()})
    assert not model.exists() and not report.exists()

    semantic_predictor._write_npz_exclusive(model, {"a": np.arange(3)})
    semantic_predictor._write_json_exclusive(report, {"a": 1})
    # A finished file is still never overwritten or removed.
    with pytest.raises(FileExistsError):
        semantic_predictor._write_npz_exclusive(model, {"a": np.arange(4)})
    with pytest.raises(FileExistsError):
        semantic_predictor._write_json_exclusive(report, {"a": 2})
    assert json.loads(report.read_text(encoding="utf-8")) == {"a": 1}
    with np.load(model) as saved:
        assert saved["a"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("value", [["very_similar"], {"very_similar": 1}])
def test_a_rating_of_the_wrong_type_is_reported_as_malformed(value):
    document = _v16_export()
    next(iter(document["result_ratings"].values()))["similarity"] = value
    _sign(document, document["local_session_key"])
    with pytest.raises(ValueError, match="malformed result rating"):
        _module().validate_snapshot(document)
