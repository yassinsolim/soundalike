"""The candidate-ceiling diagnostic must agree with a pair-by-pair calculation."""
from types import SimpleNamespace

import numpy as np
import pytest

from soundalike.ml.fulltrack_v2_diagnostics import (
    CandidateCeilingConfig,
    candidate_ceiling_report,
)
from soundalike.ml.jamendo_fulltrack import EVIDENCE_SCOPE

TAGS = tuple(f"genre---g{number}" for number in range(7))


def _partition(seed, size=40):
    rng = np.random.default_rng(seed)
    ids = [int(value) for value in rng.permutation(np.arange(100, 100 + size))]
    tags = {
        track_id: tuple(rng.choice(TAGS, int(rng.integers(1, 6)), replace=False).tolist())
        for track_id in ids
    }
    tracks = tuple(
        SimpleNamespace(track_id=track_id, artist_id=int(rng.integers(0, 12)))
        for track_id in ids
    )
    # Coarse values give tied scores, so the tie order is checked too.
    embeddings = rng.integers(-2, 3, size=(size, 3)).astype(np.float32)
    embeddings[~embeddings.any(axis=1)] = 1.0
    fold = SimpleNamespace(
        index=0, track_parts=dict.fromkeys(ids, "validation"), track_tags=tags
    )
    context = SimpleNamespace(
        evidence_scope=EVIDENCE_SCOPE,
        folds=(fold,),
        tracks=tracks,
        source_fingerprint="fixture",
        metadata_commit="fixture",
        archive_manifest_sha256="fixture",
        track_manifest_sha256="fixture",
    )
    reader = SimpleNamespace(
        track_ids=tuple(ids),
        global_embeddings=embeddings,
        binding=SimpleNamespace(as_dict=dict),
    )
    return context, reader


def _expected(context, reader, config):
    """Map each query to its relevant count, first relevant rank and pool hits."""
    vectors = reader.global_embeddings
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    tags = context.folds[0].track_tags
    expected = {}
    for row, query in enumerate(context.tracks):
        candidates = [
            other
            for other, track in enumerate(context.tracks)
            if track.artist_id != query.artist_id
        ]
        scores = vectors[candidates] @ vectors[row]
        ranked = [
            candidates[place]
            for place in sorted(range(len(candidates)), key=lambda p: (-scores[p], p))
        ]
        hits = []
        for other in ranked:
            left = set(tags[query.track_id])
            right = set(tags[context.tracks[other].track_id])
            shared = len(left & right)
            hits.append(
                shared >= config.min_shared_tags
                and shared / len(left | right) >= config.min_tag_jaccard
            )
        if any(hits):
            expected[query.track_id] = (
                sum(hits),
                hits.index(True) + 1,
                [sum(hits[:size]) for size in config.pool_sizes],
            )
    return expected


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shared, jaccard", [(1, 0.2), (2, 0.25), (2, 0.5), (3, 1.0)])
def test_candidate_ceiling_matches_a_pairwise_calculation(seed, shared, jaccard):
    context, reader = _partition(seed)
    config = CandidateCeilingConfig(
        pool_sizes=(1, 5, 20, 500),
        recall_cutoff=5,
        min_shared_tags=shared,
        min_tag_jaccard=jaccard,
    )
    report = candidate_ceiling_report(context, reader, config=config)
    actual = {
        record["track_id"]: (
            record["relevant_candidates"],
            record["first_relevant_global_rank"],
            [record["pools"][str(size)]["relevant_in_pool"] for size in config.pool_sizes],
        )
        for record in report["queries"]
    }
    assert actual == _expected(context, reader, config)
