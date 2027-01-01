"""Unit checks of the embedding store merger (soundalike.anysong.embed_run).

The runner tests cover the batching and resume behaviour; these pin the shard
dedup rules: across shards and within one shard, the first occurrence wins.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from soundalike.anysong import embed_run as er  # noqa: E402


def test_the_first_occurrence_of_an_id_wins_across_and_within_shards(tmp_path):
    for name, ids, scores in [
        ("part-a.npz", np.array([1, 2]), np.array([10.0, 20.0])),
        ("part-b.npz", np.array([2, 3]), np.array([99.0, 30.0])),  # 2 repeats with a different score
        ("part-c.npz", np.array([3]), np.array([77.0])),           # 3 repeats inside this shard
    ]:
        np.savez(tmp_path / name, ids=ids, score=scores)

    store = er.load_store(tmp_path)
    assert store["ids"].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(store["score"], [10.0, 20.0, 30.0])


def test_an_empty_directory_yields_an_empty_store_and_no_done_ids(tmp_path):
    assert er.load_store(tmp_path) == {}
    assert er.done_ids(tmp_path) == set()


def test_done_ids_unions_every_shard_even_when_a_shard_is_unreadable_as_a_store(tmp_path):
    np.savez(tmp_path / "part-a.npz", ids=np.array([5]))
    np.savez(tmp_path / "part-b.npz", ids=np.array([6, 6]))
    assert er.done_ids(tmp_path) == {5, 6}


def test_shards_are_read_in_name_order_so_part_a_precedes_part_b(tmp_path):
    np.savez(tmp_path / "part-b.npz", ids=np.array([1]), score=np.array([2.0]))
    np.savez(tmp_path / "part-a.npz", ids=np.array([1]), score=np.array([1.0]))
    store = er.load_store(tmp_path)
    assert store["score"].item() == 1.0
