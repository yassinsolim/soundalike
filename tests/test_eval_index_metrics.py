"""Unit checks of the eval-index metric helpers (soundalike.anysong.eval_index).

The board tests build real indexes; these pin the pure scoring helpers:
rank semantics under ties, the metric definitions, and the mean aggregation.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from soundalike.anysong import eval_index as ei  # noqa: E402


def test_song_ranks_orders_ties_by_the_lower_song_key():
    # Three songs at exactly the same score: among the positives, the lower key ranks ahead.
    best = torch.tensor([0.5, 0.5, 0.5])
    assert ei.song_ranks(best, {2, 1}).tolist() == [2, 3]


def test_song_ranks_skip_songs_that_no_row_reached():
    best = torch.tensor([1.0, -torch.inf, 0.5])
    assert ei.song_ranks(best, {0, 1, 2}).tolist() == [1, 2]
    assert ei.song_ranks(torch.tensor([-torch.inf]), {0}).tolist() == []


def test_song_ranks_never_lets_a_positive_tie_beak_change_relative_order():
    best = torch.tensor([2.0, 2.0, 1.0, 1.0])
    assert ei.song_ranks(best, {3, 1}).tolist() == [2, 4]


def test_song_best_replaces_the_query_song_and_scatters_the_maximum():
    # Two releases of one song: the stronger one must win the song's slot.
    row = torch.tensor([0.2, 0.9, 0.1])
    rowkey = torch.tensor([3, 3, 4])
    best = ei.song_best(row, rowkey, qkey=None)
    assert best[3].item() == pytest.approx(0.9) and best[4].item() == pytest.approx(0.1)
    # A song with no ranked row is -inf, so song_top never shows it.
    assert best[0].item() == -torch.inf


def test_song_best_hides_the_query_song_completely():
    row = torch.tensor([0.2, 0.9])
    rowkey = torch.tensor([1, 1])
    best = ei.song_best(row, rowkey, qkey=1)
    assert best[1].item() == -torch.inf


def test_song_top_stops_at_k_and_never_returns_a_hidden_song():
    best = torch.tensor([0.4, 0.9, -torch.inf, 0.1])
    assert ei.song_top(best, 2) == [1, 0]
    assert ei.song_top(best, 10) == [1, 0, 3]


def test_metrics_pin_the_official_definitions():
    ranks = np.array([1.0, 3.0, 5.0])
    m = ei.metrics(ranks)
    assert m["ap"] == pytest.approx((1 / 1 + 2 / 3 + 3 / 5) / 3)
    assert m["rr"] == pytest.approx(1.0)
    assert m["hr@1"] == 1.0 and m["hr@10"] == 1.0 and m["hr@20"] == 1.0
    assert m["p@10"] == pytest.approx(3 / 10)
    assert m["r@100"] == pytest.approx(1.0)
    assert m["first"] == pytest.approx(1.0)


def test_metrics_past_the_tab_boundary_score_zero():
    m = ei.metrics(np.array([25.0, 30.0]))
    assert m["hr@1"] == 0.0 and m["hr@10"] == 0.0 and m["hr@20"] == 0.0
    assert m["rr"] == pytest.approx(1 / 25)
    assert m["p@10"] == 0.0 and m["r@100"] == 1.0


def test_aggregate_means_the_metrics_and_counts_the_rows():
    rows = [
        {"ap": 1.0, "rr": 1.0, "hr@1": 1.0, "hr@10": 1.0, "hr@20": 1.0, "p@10": 1.0, "r@100": 1.0, "first": 2.0},
        {"ap": 0.0, "rr": 0.5, "hr@1": 0.0, "hr@10": 1.0, "hr@20": 1.0, "p@10": 0.1, "r@100": 1.0, "first": 4.0},
    ]
    out = ei.aggregate(rows)
    assert out["n"] == 2
    assert out["ap"] == pytest.approx(0.5) and out["rr"] == pytest.approx(0.75)
    assert out["median_first"] == pytest.approx(3.0)


def test_aggregate_of_nothing_is_an_explicit_zero():
    assert ei.aggregate([]) == {"n": 0}
