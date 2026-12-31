"""The serving-path report's own math: rank metrics, percentile summaries and re-embed parity."""

import numpy as np
import pytest
import torch

from soundalike.anysong.serve_check import parity_summary, rank_metrics, summarize, window_agreement


def test_rank_metrics_reward_early_hits():
    ranks = np.asarray([1.0, 2.0, 3.0])
    m = rank_metrics(ranks)
    assert m["rr"] == pytest.approx(1.0) and m["ap"] == pytest.approx(1.0)
    assert m["hr@1"] == 1.0 and m["hr@10"] == 1.0 and m["p@10"] == pytest.approx(0.3)


def test_rank_metrics_penalise_late_hits():
    # both at rank 2: the reciprocal rank halves, average precision falls below it
    m = rank_metrics(np.asarray([2.0, 2.0]))
    assert m["rr"] == 0.5 and m["hr@1"] == 0.0 and m["p@10"] == pytest.approx(0.2)


def test_summarize_reports_all_fractions_and_skips_empty_series():
    s = summarize({"lat": [1.0, 2.0, 3.0], "empty": []})
    assert s == {"lat": {"n": 3, "p50": 2.0, "p95": 2.9, "mean": 2.0, "max": 3.0}}


def test_window_agreement_is_a_cosine_per_window():
    live = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    stored = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    assert window_agreement(live, stored).tolist() == pytest.approx([1.0, 0.0])


def test_parity_summary_separates_live_reranks_from_the_stored_ranks():
    v = {"id": [1, 2], "self_rank": [1, 3], "self_rank_stored": [1, 1],
         "win_cos_mean": [0.99, 0.98], "win_cos_min": [0.9, 0.8], "self_score_delta": [0.01, 0.02]}
    summary = parity_summary(v)
    assert summary["n"] == 2 and summary["rank_agree"] == 0.5
    assert summary["self_at_1"] == 0.5 and summary["self_at_1_stored"] == 1.0
    assert summary["self_rank_max"] == 3
    assert summary["not_first"] == [{"id": 2, "rank": 3, "rank_stored": 1}]
    assert summary["win_cos_mean"] == pytest.approx(0.985)
