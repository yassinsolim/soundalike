"""Full-track evaluation must not repeat per-track work for every pair.

A test partition has about 11,000 tracks, so work repeated per (query,
candidate) pair decides how long a benchmark runs. These tests count that work
and compare the results with a plain per-pair calculation.
"""
import hashlib
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from soundalike.ml import fulltrack_fusion
from soundalike.ml.fulltrack_eval import (
    EvaluationConfig,
    _evaluation_store_binding,
    _expected_query_descriptor_sha256,
    _score_trained_candidate_pool,
    _TrainedModelBinding,
    evaluate_jamendo,
)
from soundalike.ml.fulltrack_fusion import (
    FEATURE_DIM,
    FusionConfig,
    build_channel_gated,
    build_nonneg_linear,
)
from soundalike.ml.fulltrack_store import (
    FullTrackStore,
    FullTrackStoreReader,
    TrackArtifacts,
    stable_json_sha256,
)
from soundalike.ml.jamendo_fulltrack import (
    ArtistFold,
    JamendoContext,
    JamendoTrack,
    TrackLicense,
)

HASH = hashlib.sha256(b"fixture").hexdigest()
TRACKS = 24
DIM = 8
TAGS = tuple(f"genre---g{index}" for index in range(6))


class _CountingTags(Mapping):
    def __init__(self, values):
        self.values_by_id = values
        self.lookups = 0

    def __getitem__(self, key):
        self.lookups += 1
        return self.values_by_id[key]

    def __iter__(self):
        return iter(self.values_by_id)

    def __len__(self):
        return len(self.values_by_id)


def _jamendo_track(index, tags):
    relative = f"{index:02d}/{index}.mp3"
    return JamendoTrack(
        row_index=index,
        track_id=100 + index,
        artist_id=200 + index // 2,
        album_id=300,
        relative_path=relative,
        audio_path=Path(relative),
        duration_seconds=60.0,
        tags=tags,
        title="t",
        artist_name="a",
        album_name="b",
        release_date="2026",
        jamendo_url="http://www.jamendo.com/track/1",
        license=TrackLicense(
            path=relative,
            attribution="fixture",
            name="CC",
            url="http://creativecommons.org/licenses/by-nc-sa/3.0/",
            permits_commercial_use=False,
            permits_derivatives=True,
        ),
        expected_audio_sha256=HASH,
        expected_audio_bytes=1,
        fold_parts=("test",),
    )


def _artifacts(rng):
    count = int(rng.integers(3, 12))
    windows = rng.normal(size=(count, DIM))
    windows /= np.linalg.norm(windows, axis=1, keepdims=True)
    windows = windows.astype(np.float16).astype(np.float32)
    center = windows.mean(axis=0)
    repeated = rng.permutation(count).astype(np.int64)
    salient = rng.permutation(count).astype(np.int64)
    return TrackArtifacts(
        global_embedding=center / np.linalg.norm(center),
        window_embeddings=windows,
        window_starts=np.arange(count, dtype=np.int64) * 5,
        repeated_sections=windows[repeated],
        salient_sections=windows[salient],
        repeated_indices=repeated,
        salient_indices=salient,
        decoded_samples=count * 5 + 10,
    )


@pytest.fixture
def corpus(tmp_path):
    rng = np.random.default_rng(7)
    tracks = tuple(
        _jamendo_track(
            index,
            tuple(
                TAGS[tag]
                for tag in rng.choice(
                    len(TAGS), int(rng.integers(1, 5)), replace=False
                )
            ),
        )
        for index in range(TRACKS)
    )
    fold = ArtistFold(
        index=0,
        track_parts=MappingProxyType({t.track_id: "test" for t in tracks}),
        artist_parts=MappingProxyType({t.artist_id: "test" for t in tracks}),
        track_tags=_CountingTags({t.track_id: t.tags for t in tracks}),
        tags=TAGS,
    )
    context = JamendoContext(
        tracks=tracks,
        folds=(fold,),
        metadata_root=tmp_path,
        audio_root=tmp_path,
        state_root=tmp_path,
        metadata_commit="fixture",
        archive_manifest_sha256=HASH,
        track_manifest_sha256=HASH,
        metadata_hashes=MappingProxyType({}),
        source_fingerprint=HASH,
    )
    root = tmp_path / "store"
    with FullTrackStore(
        root,
        track_ids=[t.track_id for t in tracks],
        source_hashes=[HASH] * TRACKS,
        source_fingerprint=HASH,
        config_sha256=HASH,
        model_sha256=HASH,
        model_id="fake",
        embedding_dim=DIM,
        shard_tracks=TRACKS,
        repetition_sections=32,
        salient_sections=32,
    ) as store:
        for track in tracks:
            store.write_track(track.track_id, HASH, _artifacts(rng))
        store.seal()
    with FullTrackStoreReader(root) as reader:
        yield context, fold, reader


def _naive_relevant_counts(context, fold, config):
    counts = []
    for query in context.tracks:
        query_tags = set(fold.track_tags.values_by_id[query.track_id])
        count = 0
        for candidate in context.tracks:
            if candidate.artist_id == query.artist_id:
                continue
            tags = set(fold.track_tags.values_by_id[candidate.track_id])
            shared = len(query_tags & tags)
            if (
                shared >= config.min_shared_tags
                and shared / len(query_tags | tags) >= config.min_tag_jaccard
            ):
                count += 1
        counts.append(count)
    return counts


@pytest.mark.parametrize(
    "min_shared_tags,min_tag_jaccard", [(1, 0.25), (2, 0.5), (1, 1.0)]
)
def test_relevance_reads_tags_per_track_not_per_pair(
    corpus, min_shared_tags, min_tag_jaccard
):
    context, fold, reader = corpus
    config = EvaluationConfig(
        maxsim_budget=8,
        min_shared_tags=min_shared_tags,
        min_tag_jaccard=min_tag_jaccard,
    )
    expected = [c for c in _naive_relevant_counts(context, fold, config) if c]

    fold.track_tags.lookups = 0
    _expected_query_descriptor_sha256(fold, list(context.tracks), config)
    assert fold.track_tags.lookups <= 12 * TRACKS

    fold.track_tags.lookups = 0
    report = evaluate_jamendo(context, reader, config=config)
    assert fold.track_tags.lookups <= 12 * TRACKS
    assert [
        record["relevant_candidates"] for record in report["query_records"]
    ] == expected


def test_evaluation_embeds_each_track_once_per_channel_method(corpus, monkeypatch):
    context, _, reader = corpus
    store_sha256 = stable_json_sha256(_evaluation_store_binding(reader))
    model = build_channel_gated(
        np.asarray([0.4, 0.3, 0.2, 0.1]),
        FusionConfig(
            kind="channel_gated_embedding",
            embedding_dim=DIM,
            maxsim_budget=8,
            seed=17,
            model_id="fake",
            store_id=store_sha256,
            config_sha256=HASH,
            fold_index=0,
        ),
    )
    binding = _TrainedModelBinding(
        "channel_gated_embedding", 17, 0, model,
        HASH, HASH, HASH, HASH, HASH, store_sha256, HASH, HASH, {}, 8, DIM,
    )
    calls = Counter()
    original = fulltrack_fusion._embed_track_channel_gated

    def counted(gates, track, budget, ablation, embedding_dim):
        calls[(int(track.track_id), ablation)] += 1
        return original(gates, track, budget, ablation, embedding_dim)

    monkeypatch.setattr(fulltrack_fusion, "_embed_track_channel_gated", counted)
    evaluate_jamendo(
        context,
        reader,
        config=EvaluationConfig(maxsim_budget=8),
        trained_bindings=[binding],
    )
    assert {track_id for track_id, _ in calls} == {
        track.track_id for track in context.tracks
    }
    assert set(calls.values()) == {1}


def test_trained_pool_prepares_the_query_once(monkeypatch):
    rng = np.random.default_rng(3)
    query, *candidates = [_artifacts(rng) for _ in range(6)]
    model = build_nonneg_linear(
        np.arange(1, FEATURE_DIM + 1, dtype=np.float64),
        FusionConfig(
            kind="nonnegative_linear",
            embedding_dim=DIM,
            maxsim_budget=8,
            model_id="fake",
            store_id="store",
            config_sha256=HASH,
        ),
    )
    expected = [model.score_candidate(query, candidate) for candidate in candidates]

    calls = 0
    original = fulltrack_fusion._fixed_budget_indices

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(fulltrack_fusion, "_fixed_budget_indices", counted)
    scores, _ = _score_trained_candidate_pool(
        query, candidates, {"m": (SimpleNamespace(model=model), "none")}
    )
    np.testing.assert_array_equal(scores["m"], expected)
    assert calls == 1 + len(candidates)
