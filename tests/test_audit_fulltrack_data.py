"""Regression tests from the audit of the full-track store and trainer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from soundalike.ml.fulltrack_store import (
    FullTrackStore,
    FullTrackStoreReader,
    TrackArtifacts,
)

HASH = "a" * 64


def _write_store(root, track_id=11):
    windows = np.eye(4, dtype=np.float32)
    with FullTrackStore(
        root,
        track_ids=[track_id],
        source_hashes=[HASH],
        source_fingerprint=HASH,
        config_sha256=HASH,
        model_sha256=HASH,
        model_id="fixture-model",
        embedding_dim=4,
    ) as store:
        store.write_track(
            track_id,
            HASH,
            TrackArtifacts(
                global_embedding=windows[0],
                window_embeddings=windows,
                window_starts=np.arange(4, dtype=np.int64) * 10,
                repeated_sections=windows,
                salient_sections=windows,
                repeated_indices=np.arange(4, dtype=np.int64),
                salient_indices=np.arange(4, dtype=np.int64),
                decoded_samples=40,
            ),
        )
        store.seal()


@pytest.mark.parametrize("folder", ["run #2", "100%41"])
def test_sealed_store_opens_below_a_folder_with_uri_characters(tmp_path, folder):
    parent = tmp_path / folder
    parent.mkdir()
    _write_store(parent / "store")

    with FullTrackStoreReader(parent / "store") as reader:
        assert reader.read_track(11).window_embeddings.shape == (4, 4)

    # An unescaped "#" made SQLite create an empty "run" database next to it.
    assert [path.name for path in tmp_path.iterdir()] == [folder]


def _mining_dataset(fulltrack_train, count, dim=32):
    rng = np.random.default_rng(4)
    track_ids = rng.permutation(np.arange(1, count + 1) * 3)
    artist_ids = rng.integers(1, count // 4, size=count)
    base = rng.standard_normal((count, 2, dim)).astype(np.float32)
    # Exact and one-ulp-apart duplicates exercise the tie-breaking order.
    base[1::3] = base[0]
    base[2::6] = np.nextafter(base[0], np.float32(9))
    empty = np.zeros((0, dim), dtype=np.float32)
    no_indices = np.zeros(0, dtype=np.int64)
    pairs = []
    for index in range(count):
        track_id, artist_id = int(track_ids[index]), int(artist_ids[index])
        views = [
            fulltrack_train.TemporalView(
                track_id=track_id,
                artist_id=artist_id,
                view_index=side,
                source_indices=(side,),
                time_starts=(side * 10,),
                global_embedding=base[index, side],
                window_embeddings=base[index, side][None, :],
                window_starts=np.asarray([side * 10], dtype=np.int64),
                repeated_sections=empty,
                salient_sections=empty,
                repeated_indices=no_indices,
                salient_indices=no_indices,
                view_hash=HASH,
            )
            for side in (0, 1)
        ]
        pairs.append(
            fulltrack_train.ViewPair(
                track_id=track_id,
                artist_id=artist_id,
                view_a=views[0],
                view_b=views[1],
                track_window_count=2,
                source_overlap_count=0,
                time_overlap_count=0,
                source_coverage=1.0,
                positive_cosine=1.0,
                pair_hash=HASH,
            )
        )
    return fulltrack_train.ViewDataset(
        fold_index=0,
        part="train",
        seed=1,
        pairs=tuple(pairs),
        rejected_track_count=0,
        rejected_reasons={},
        dataset_hash=HASH,
        stats={},
        embedding_dim=dim,
    )


def test_negative_mining_scores_only_a_shortlist_and_keeps_the_exact_ranking(monkeypatch):
    pytest.importorskip("torch")
    from soundalike.ml import fulltrack_train

    count, hard_n, random_n, seed = 300, 3, 2, 5
    dataset = _mining_dataset(fulltrack_train, count)
    views = [view for pair in dataset.pairs for view in (pair.view_a, pair.view_b)]
    unit = np.stack([fulltrack_train._normalise_vector(v.global_embedding) for v in views])

    # Brute force over every candidate: the definition the ranking must match.
    expected = []
    for query, view in enumerate(views):
        eligible = [
            index
            for index in range(1 - query % 2, len(views), 2)
            if views[index].artist_id != view.artist_id
        ]
        eligible.sort(key=lambda index: views[index].track_id)
        hard = sorted(
            eligible,
            key=lambda index: (-float(np.dot(unit[query], unit[index])), views[index].track_id),
        )[:hard_n]
        rng = fulltrack_train._rng_for(
            "random-negatives", dataset.dataset_hash, seed, query // 2, query % 2
        )
        remaining = [index for index in eligible if index not in hard]
        expected.append(hard + rng.permutation(np.asarray(remaining))[:random_n].tolist())

    calls = []
    real_dot = np.dot

    def counting_dot(*args, **kwargs):
        calls.append(1)
        return real_dot(*args, **kwargs)

    monkeypatch.setattr(np, "dot", counting_dot)
    monkeypatch.setattr(
        fulltrack_train,
        "extract_pair_features",
        lambda *args, **kwargs: SimpleNamespace(to_vector=lambda: np.zeros(2)),
    )
    ranking = fulltrack_train.mine_negatives(
        dataset,
        config=fulltrack_train.TrainingConfig(hard_negatives=hard_n, random_negatives=random_n),
        seed=seed,
    )

    assert ranking.negative_indices.tolist() == expected
    # One Python-level dot product per candidate (176,900 here) took over an hour
    # per real fold. Only near-top scores may be rescored, plus exact ties.
    assert len(calls) < 20 * len(views)
