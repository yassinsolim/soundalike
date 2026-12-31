"""Regressions in the full-track research tools: valid inputs that were refused or misread, and stale caches."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from soundalike.ml import fulltrack_selection, semantic_eval, v4_track_gates, v6_study
from soundalike.ml.fulltrack_extract import ExtractionConfig, extract_context
from soundalike.ml.jamendo_fulltrack import load_jamendo_context

# Both ends are rounded to the millisecond, and their difference is 20.00000000000003.
START, END = 255.636, 275.636


def test_a_twenty_second_excerpt_is_accepted_despite_float_rounding():
    assert END - START > 20
    excerpt = {"kind": "strongest_nonlocal_recurrence", "start_seconds": START, "end_seconds": END,
               "source_window_start_seconds": START, "source_window_seconds": semantic_eval.SOURCE_WINDOW_SECONDS}
    assert semantic_eval._valid_playback_excerpt(excerpt)
    assert not semantic_eval._valid_playback_excerpt({**excerpt, "end_seconds": END + 0.001})

    def track(end):
        return {
            "track_id": 7, "title": "Song", "artist": "Artist",
            "source_identity": {"source_audio_sha256": "a" * 64, "source_audio_bytes": 200_000},
            "audio": {"url": "https://prod-1.storage.jamendo.com/?trackid=7&format=mp31",
                      "excerpt": {"start_seconds": START, "end_seconds": end}},
            "attribution": {"credit": "c", "license_name": "n", "license_url": "u", "track_url": "t"},
        }

    v6_study._validate_track(7, track(END))
    with pytest.raises(v6_study.V6StudyError, match="playback"):
        v6_study._validate_track(7, track(END + 0.001))


@pytest.mark.parametrize("stale", [False, True])
def test_reused_gates_must_come_from_the_current_semantic_voice_states(tmp_path, monkeypatch, stale):
    from test_v4_features import write_cache

    gates = v4_track_gates
    features, metadata, _ = write_cache(tmp_path)  # voice states 2 and 1 for tracks 1 and 2
    states = {1: gates.CODE_STATES[1 if stale else 2], 2: gates.CODE_STATES[1]}
    fingerprint = "f" * 64

    def write(name, document):
        document["content_sha256"] = gates._content_sha256(document)
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
        return tmp_path / name

    plan = write("plan.json", {"plan_kind": gates.PLAN_KIND, "source_fingerprint": fingerprint,
                               "gate_track_ids": [1, 2]})
    existing = write("existing.json", {
        "gate_kind": gates.GATE_KIND, "source_fingerprint": fingerprint,
        "panns_calibration_sha256": "p", "whisper_calibration_sha256": "w",
        "tracks": {str(t): {"semantic_vocal_state": state, "vocal_state": state, "language": gates.UNKNOWN}
                   for t, state in states.items()}})
    reports = {
        "panns.json": {"source_fingerprint": fingerprint, "detector": {"checkpoint_sha256": "h"},
                       "content_sha256": "p", "thresholds": {"instrumental_max": 0.1, "vocal_min": 0.9}},
        "whisper.json": {"model": {"model_id": gates.MODEL_ID, "model_revision": gates.MODEL_REVISION,
                                   "model_file_sha256": "h"}, "content_sha256": "w"},
    }

    class Reader:
        track_ids = [1, 2]

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    context = SimpleNamespace(source_fingerprint=fingerprint, tracks=[SimpleNamespace(track_id=t) for t in (1, 2)])
    monkeypatch.setattr(gates, "load_jamendo_context", lambda *a, **k: context)
    monkeypatch.setattr(gates, "FullTrackStoreReader", Reader)
    monkeypatch.setattr(gates, "_excerpt", lambda reader, track_id: {})
    monkeypatch.setattr(gates, "_sha256", lambda path: "h")
    monkeypatch.setattr(gates, "_load_bound_report", lambda path, kind: reports[path.name])

    def build():
        return gates.build_track_gate_cache(
            metadata_root=tmp_path, audio_root=tmp_path, state_root=tmp_path, store_root=tmp_path,
            semantic_cache_path=features, semantic_metadata_path=metadata, plan_path=plan,
            panns_report_path=tmp_path / "panns.json", panns_checkpoint_path=tmp_path / "panns.pth",
            whisper_report_path=tmp_path / "whisper.json", whisper_model_root=tmp_path,
            existing_cache_path=existing, panns_batch_size=1, whisper_batch_size=1)

    if stale:
        with pytest.raises(gates.V4TrackGateError, match="other semantic voice states"):
            build()
    else:
        assert build()["observed"]["reused_track_count"] == 2


def _load_edited(tmp_path, name, old, new):
    from test_jamendo_fulltrack import make_fixture

    metadata, audio, state = make_fixture(tmp_path)
    path = metadata / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return load_jamendo_context(metadata, audio, state, production=False, expected_tracks=3, expected_archives=1,
                                fold_indices=(0,))


@pytest.mark.parametrize("name,old,new", [
    ("data/raw.meta.tsv", "\tTrack 1\t", "\tTrack\u20281\t"),
    ("audio_licenses.txt", "Track 1 by Artist", "Track\u20281 by Artist"),
])
def test_unicode_line_separators_inside_a_title_do_not_split_the_row(tmp_path, name, old, new):
    track = _load_edited(tmp_path, name, old, new).tracks[0]
    assert "Track\u20281" in (track.title, track.license.attribution[:7])


def test_license_flags_do_not_depend_on_the_order_of_the_elements(tmp_path):
    context = _load_edited(tmp_path, "audio_licenses.txt", "licenses/by-nc-sa/3.0/", "licenses/by-nd-nc/1.0/")
    changed, usual = context.tracks[0].license, context.tracks[1].license
    assert (changed.permits_commercial_use, changed.permits_derivatives) == (False, False)
    assert (usual.permits_commercial_use, usual.permits_derivatives) == (False, True)


@pytest.mark.parametrize("limit,expected", [(0, []), (1, [1]), (None, [1, 2])])
def test_extraction_limit_is_the_number_of_tracks_processed(tmp_path, limit, expected):
    from test_fulltrack_extract import FakeDecoder, FakeEncoder, fake_track

    first = fake_track(tmp_path / "1.mp3", b"synthetic")
    tracks = [first, replace(first, track_id=2)]
    written = []
    store = SimpleNamespace(
        pending_track_ids=lambda: [1, 2], write_track=lambda track_id, *rest: written.append(track_id),
        flush=lambda: None, seal=lambda: None, pending_count=2, completed_count=0)
    summary = extract_context(
        SimpleNamespace(tracks=tracks), store, decoder=FakeDecoder(np.arange(21) / 21, 7), encoder=FakeEncoder(),
        config=ExtractionConfig(sample_rate=10, window_seconds=1.0, hop_seconds=0.5, model_batch_size=2),
        max_tracks=limit)
    assert written == expected and summary.processed_tracks == len(expected)


def test_a_track_without_an_album_name_can_be_in_a_blinded_pack(monkeypatch):
    import test_fulltrack_pilot as pilot

    build = pilot._track
    monkeypatch.setattr(
        pilot, "_track", lambda t, a: replace(build(t, a), album_name="") if t == 10007 else build(t, a))
    public, private = pilot._documents()
    pilot.validate_blinded_documents(public, private)
    assert json.dumps(public).count('"Unknown album"') == 1


def test_human_gate_passes_at_exactly_the_threshold_without_compensated_sum(tmp_path, monkeypatch):
    """Python before 3.12 adds floats left to right: the mean of equal ratings of 0.2 came out below 0.2."""
    import test_fulltrack_selection as selection

    def plain_sum(values, start=0):
        for value in values:
            start = start + value
        return start

    monkeypatch.setattr(fulltrack_selection, "sum", plain_sum, raising=False)
    trains, evals, clist_path, clist, training, evaluation = selection._standard_fixtures(tmp_path)
    evidence = selection._make_human_evidence(
        selection.CANDIDATE_KIND, clist, training, evaluation, primary_gain=0.2, coherent_top5=0.8)
    path = selection._write_json(tmp_path / "human.json", evidence)
    report = fulltrack_selection.build_selection_report(trains, evals, clist_path, trusted_ratings_path=path)
    assert report["promotion_allowed"] is True, report["human_decision"]
