"""Unit checks of the Deezer match heuristics (soundalike.anysong.deezer).

The lookup tests replay recorded API answers; none pin the matching rules
themselves: which candidate wins, how decorations are stripped and scored,
and how the shared rate limiter behaves under contention.
"""

from __future__ import annotations

import pytest

from soundalike.anysong import deezer as dz


def test_normalize_folds_accents_punctuation_and_the_ampersand():
    assert dz.normalize("Beyoncé & JAY-Z  LIVE!") == "beyonce and jay z live"
    assert dz.normalize("  ") == ""


def test_base_title_strips_featured_remaster_and_version_decorations():
    assert dz.base_title("Hold Me Down (feat. Someone)") == "hold me down"
    assert dz.base_title("Yesterday [feat. Other]") == "yesterday"
    assert dz.base_title("Song - 2011 Remastered") == "song"
    assert dz.base_title("Song (2011 Remaster)") == "song"
    assert dz.base_title("Song") == "song"


def test_version_words_recognise_cover_upload_decorations():
    assert dz.version_words("Song (Instrumental)") == {"instrumental"}
    assert dz.version_words("Song (Sped Up + Reverb)") == {"sped up", "reverb"}
    assert dz.version_words("Song") == set()


def test_the_original_recording_beats_a_better_ranked_karaoke_upload():
    class FakeDeezer(dz.Deezer):
        def __init__(self) -> None:
            pass  # skip the cache dir and limiters; search() is stubbed

        def search(self, query: str) -> list[dict]:
            return [
                {"id": 1, "title": "Song (Karaoke Version)", "artist": {"name": "Karaoke Kings"},
                 "duration": 200},
                {"id": 2, "title": "Song", "artist": {"name": "Real Artist"}, "duration": 200},
            ]

    match = FakeDeezer().match("Song", ["Real Artist"])
    assert match is not None and match.deezer_id == 2


def test_a_requested_version_title_is_allowed_to_match_that_version():
    class FakeDeezer(dz.Deezer):
        def __init__(self) -> None:
            pass

        def search(self, query: str) -> list[dict]:
            return [{"id": 7, "title": "Song (8D Audio)", "artist": {"name": "Real Artist"}}]

    # allow_versions=False must refuse the 8D upload for the plain title...
    assert FakeDeezer().match("Song", ["Real Artist"]) is None
    # ...but the requester explicitly wants that version.
    wanted = FakeDeezer().match("Song (8D Audio)", ["Real Artist"], allow_versions=True)
    assert wanted is not None and wanted.deezer_id == 7


def test_an_artist_with_no_overlap_is_refused_even_with_the_exact_title():
    class FakeDeezer(dz.Deezer):
        def __init__(self) -> None:
            pass

        def search(self, query: str) -> list[dict]:
            return [{"id": 3, "title": "Song", "artist": {"name": "Someone Else"}}]

    assert FakeDeezer().match("Song", ["Real Artist"]) is None


def test_a_same_or_longer_artist_name_still_matches_when_it_contains_the_wanted_one():
    class FakeDeezer(dz.Deezer):
        def __init__(self) -> None:
            pass

        def search(self, query: str) -> list[dict]:
            return [{"id": 4, "title": "Song", "artist": {"name": "Real Artist Jr."}}]

    assert FakeDeezer().match("Song", ["Real Artist"]) is not None


def test_duration_penalty_prefers_the_right_length():
    class FakeDeezer(dz.Deezer):
        def __init__(self, durations: list[int]) -> None:
            self.durations = durations

        def search(self, query: str) -> list[dict]:
            return [{"id": i, "title": "Song", "artist": {"name": "Real Artist"}, "duration": d}
                    for i, d in enumerate(self.durations, 1)]

    # The exact-length candidate wins over the half-hour edition.
    picked = FakeDeezer([200, 1800]).match("Song", ["Real Artist"], duration_s=200.0)
    assert picked is not None and picked.deezer_id == 1
