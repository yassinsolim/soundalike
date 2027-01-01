"""Content-based recommender: fit/score boundaries and exclusion rules.

Pins ``soundalike.recommender`` (ContentBasedRecommender) edge cases: empty
datasets, unfit access, metric choice, weighted features, dedup of repeated
seed rows and artist exclusion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from soundalike.dataset import Dataset
from soundalike.features import FeatureConfig
from soundalike.recommender import ContentBasedRecommender, Recommendation


def _frame(rows: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "title": [f"Song {i}" for i in range(rows)],
            "artist": [f"Artist {i}" for i in range(rows)],
            "bpm": rng.integers(70, 180, rows).astype(float),
            "danceability": rng.integers(0, 100, rows).astype(float),
            "valence": rng.integers(0, 100, rows).astype(float),
            "energy": rng.integers(0, 100, rows).astype(float),
            "acousticness": rng.integers(0, 100, rows).astype(float),
            "instrumentalness": rng.integers(0, 100, rows).astype(float),
            "liveness": rng.integers(0, 100, rows).astype(float),
            "speechiness": rng.integers(0, 100, rows).astype(float),
        }
    )


def _dataset(rows: int = 8) -> Dataset:
    return Dataset._from_raw(_frame(rows))


def test_fit_on_empty_dataset_is_refused():
    from soundalike.features import AUDIO_FEATURES

    empty = Dataset._from_raw(pd.DataFrame(columns=["title", "artist", *AUDIO_FEATURES]))
    with pytest.raises(ValueError, match="empty"):
        ContentBasedRecommender().fit(empty)


def test_methods_before_fit_raise_the_guiding_error():
    rec = ContentBasedRecommender()
    with pytest.raises(RuntimeError, match="not fitted"):
        rec.similar_to("Song 0")
    with pytest.raises(RuntimeError, match="not fitted"):
        rec.recommend_for_profile([("Song 0", None)])


def test_unknown_metric_is_rejected_at_construction():
    with pytest.raises(ValueError, match="metric"):
        ContentBasedRecommender(config=FeatureConfig(metric="manhattan"))


def test_weighted_feature_changes_the_ranking():
    frame = _frame()
    # Make "Song 1" closest to "Song 0" on bpm but far on valence.
    frame.loc[0, "bpm"], frame.loc[1, "bpm"] = 120.0, 121.0
    frame.loc[0, "valence"], frame.loc[1, "valence"] = 50.0, 5.0
    plain = ContentBasedRecommender().fit(Dataset._from_raw(frame))
    boosted = ContentBasedRecommender(
        config=FeatureConfig(weights={"bpm": 10.0})
    ).fit(Dataset._from_raw(frame))
    assert plain.similar_to("Song 0", n=5)[0].title != "Song 1"
    assert boosted.similar_to("Song 0", n=5)[0].title == "Song 1"


def test_cosine_and_euclidean_both_score_the_seed_lowest():
    frame = _frame()
    for metric in ("euclidean", "cosine"):
        rec = ContentBasedRecommender(config=FeatureConfig(metric=metric)).fit(Dataset._from_raw(frame))
        ranked = rec.similar_to("Song 3", n=10)
        # The seed itself is excluded; cosine may be negative (anti-correlated),
        # euclidean-derived scores are positive — order follows the metric.
        assert all(r.title != "Song 3" for r in ranked)
        assert [r.score for r in ranked] == sorted(
            (r.score for r in ranked), reverse=True
        ), f"{metric}: results are not sorted best-first"


def test_dedup_of_repeated_seed_rows_across_profile_seeds():
    # Two dataset rows that dedup to the same song; seeding the song once must
    # exclude both copies from the results.
    frame = _frame()
    frame.loc[5, "title"] = "Song 0"
    frame.loc[5, "artist"] = "Artist 0"
    rec = ContentBasedRecommender().fit(Dataset._from_raw(frame))
    recs, unmatched = rec.recommend_for_profile([("Song 0", "Artist 0")], n=10)
    assert unmatched == []
    assert all(r.title != "Song 0" for r in recs)


def test_exclude_seed_artists_and_unknown_seed_reporting():
    frame = _frame()
    rec = ContentBasedRecommender().fit(Dataset._from_raw(frame))
    recs, unmatched = rec.recommend_for_profile(
        [("Song 0", "Artist 0"), ("Missing Song", None)],
        n=10,
        exclude_seed_artists=True,
    )
    assert unmatched == [("Missing Song", None)]
    assert all(r.artist != "Artist 0" for r in recs)


def test_no_seed_matched_at_all_raises():
    rec = ContentBasedRecommender().fit(Dataset._from_raw(_frame()))
    with pytest.raises(LookupError):
        rec.recommend_for_profile([("Nowhere", "Nobody")])


def test_n_caps_results_and_scores_are_finite():
    rec = ContentBasedRecommender().fit(Dataset._from_raw(_frame(20)))
    recs = rec.similar_to("Song 0", n=4)
    assert len(recs) == 4
    assert all(np.isfinite(r.score) for r in recs)


def test_recommendation_str_includes_title_artist_score():
    r = Recommendation(title="T", artist="A", score=0.5, index=3)
    assert "T" in str(r) and "A" in str(r) and "0.5" in str(r)
