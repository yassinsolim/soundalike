"""Regression tests from the audit of the V4-V6 listening-study modules."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sklearn")

from soundalike.ml import v5_study  # noqa: E402
from soundalike.ml.v4_gates import INSTRUMENTAL, UNKNOWN, VOCAL  # noqa: E402


def _install_reserve(monkeypatch, tmp_path, *, instrumental: int, french: int):
    """Fake every private V5 input: one track per artist, two gate groups."""
    rng = np.random.default_rng(3)
    count = 1 + instrumental + french
    tracks = tuple(
        SimpleNamespace(
            track_id=index + 1,
            artist_id=index + 1,
            artist_name=f"Artist {index + 1}",
            duration_seconds=200.0,
            tags=(),
        )
        for index in range(count)
    )
    # Track 1 is the prior exposure. French artists form two tight texture groups,
    # so k-means shortlists one seed from each.
    embeddings = np.zeros((count, 34), dtype=np.float32)
    embeddings[:, :32] = rng.normal(size=(count, 32))
    first_french = 1 + instrumental
    embeddings[first_french:, :32] *= 0.001
    embeddings[first_french : first_french + french // 2, 32] = 1.0
    embeddings[first_french + french // 2 :, 33] = 1.0
    gates = {
        str(track.track_id): (
            {"vocal_state": VOCAL, "language": "fr"}
            if track.track_id > first_french
            else {"vocal_state": INSTRUMENTAL, "language": UNKNOWN}
        )
        for track in tracks
    }
    gate_cache = {"content_sha256": "gate", "tracks": gates}
    track_ids = [track.track_id for track in tracks]

    class Reader:
        global_embeddings = embeddings

        def __init__(self, *_args, **_kwargs):
            self.track_ids = track_ids

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def random_scores(size):
        return rng.random(size)

    replacements = {
        "load_jamendo_context": lambda *_args, **_kwargs: SimpleNamespace(
            tracks=tracks, source_fingerprint="source"
        ),
        "validate_population_manifest": lambda *_args: None,
        "_load_exposure_packs": lambda *_args: ({1}, {"prior": "0" * 64}),
        "load_predictor": lambda *_args: None,
        "_load_gate_cache": lambda *_args, **_kwargs: gate_cache,
        "validate_multisegment_gate_rows": lambda _rows: None,
        "_load_preference_artifact": lambda *_args, **_kwargs: {
            "content_sha256": "preference"
        },
        "FullTrackStoreReader": Reader,
        "load_semantic_cache": lambda *_args, **_kwargs: (
            np.zeros((count, 1), dtype=np.float32),
            np.zeros(count, dtype=np.float32),
            None,
        ),
        "_excerpt": lambda *_args: {},
        "_load_or_extract_vibe": lambda _path, ids, *_args: rng.random(
            (len(ids), 29)
        ),
        "acoustic_scores": lambda _reader, _seed, pool, _scores: random_scores(
            len(pool)
        ),
        "compatibility_components": lambda pool_vibe, *_args: {
            name: random_scores(len(pool_vibe))
            for name in (
                "pacing",
                "tone",
                "dynamics",
                "instrument",
                "mood_theme",
                "genre",
            )
        },
        "score_features": lambda matrix, _artifact: random_scores(len(matrix)),
        "_track_record": lambda track, _excerpt: {
            "source_identity": {"artist_id": track.artist_id}
        },
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(v5_study, name, replacement)

    population = tmp_path / "population.json"
    population.write_text(
        json.dumps(
            {
                "content_sha256": "population",
                "human_reserve": {"track_ids": track_ids},
            }
        ),
        encoding="utf-8",
    )
    vibe_cache = tmp_path / "vibe.npz"
    vibe_cache.write_bytes(b"vibe")
    key = tmp_path / "key.private"
    key.write_bytes(bytes(range(32)))
    unused = tmp_path / "unused"
    arguments = {
        name: unused
        for name in (
            "metadata_root",
            "audio_root",
            "state_root",
            "store_root",
            "predictor_model",
            "predictor_metadata",
            "semantic_cache_path",
            "semantic_metadata_path",
            "preference_model_path",
            "gate_cache_path",
        )
    }
    arguments.update(
        population_path=population,
        vibe_cache_path=vibe_cache,
        blinding_key_path=key,
        exposure_pack_paths=[],
        workers=1,
    )
    return arguments, {track.track_id for track in tracks[first_french:]}


def test_v5_build_skips_a_shortlisted_seed_whose_language_pool_runs_dry(
    monkeypatch, tmp_path
):
    # 16 French artists: each has 15 others, so all pass the seed shortlist. Two of
    # them become seeds, and no seed artist may be a candidate, which leaves 14.
    arguments, french = _install_reserve(
        monkeypatch, tmp_path, instrumental=240, french=16
    )
    public, _private, plan = v5_study.build_study(**arguments)

    assert len(french & set(plan["shortlisted_seed_ids"])) == 2
    ranked = {row["seed_track_id"] for row in plan["rankings"]}
    assert ranked == set(plan["shortlisted_seed_ids"]) - french
    assert len(public["tasks"]) == v5_study.UNIQUE_TASKS + v5_study.ANCHOR_TASKS
    assert not french & {task["seed_track_id"] for task in public["tasks"]}
