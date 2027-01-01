"""Last.fm aggregation edges: score summation, seed-key exclusion and ranking.

Pins ``soundalike.lastfm.recommender`` (LastFmRecommender): one candidate
similar to many seeds must outrank single-seed hits, seeds are excluded from
their own suggestions, exact artist strings dedup case/whitespace-insensitively,
and other-client errors propagate while TRACK_NOT_FOUND is skipped.
"""

from __future__ import annotations

import pytest
import requests

from soundalike.lastfm.client import LastFmClient, LastFmError
from soundalike.lastfm.recommender import LastFmRecommender, _key

KEY = "k"


class _Scripted:
    """Returns a canned list per (artist, title) seed, raising for marked ones."""

    def __init__(self, similar_by_seed):
        self.similar_by_seed = similar_by_seed

    def get(self, url, params=None, timeout=None):
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        return response

    # LastFmClient._get calls session.get; we bypass it entirely by stubbing
    # similar_tracks on the client under test.


def _recommender(similar_by_seed):
    client = LastFmClient(KEY, session=_Scripted(similar_by_seed))

    def similar_tracks(artist, title, limit=50, autocorrect=True):
        entry = similar_by_seed.get((title, artist))
        if isinstance(entry, LastFmError):
            raise entry
        if entry is None:
            raise LastFmError(f"Last.fm error 6: unknown {title}", 6)
        return entry

    client.similar_tracks = similar_tracks
    return LastFmRecommender(client)


from soundalike.lastfm.client import SimilarTrack


def test_candidate_matching_many_seeds_outsingles():
    shared = SimilarTrack(title="Shared", artist="Same", match=0.9)
    solo = SimilarTrack(title="Solo", artist="One", match=0.99)
    rec = _recommender(
        {
            ("A", "X"): [shared, solo],
            ("B", "Y"): [shared],
            ("C", "Z"): [shared],
        }
    )
    suggestions, skipped = rec.recommend([("A", "X"), ("B", "Y"), ("C", "Z")], n=10)
    assert skipped == []
    assert suggestions[0].title == "Shared"
    assert suggestions[0].seed_hits == 3
    # solo matched one seed despite a higher per-seed match score
    assert suggestions[1].title == "Solo"


def test_seed_songs_are_excluded_from_suggestions():
    rec = _recommender(
        {
            ("Seed A", "Artist"): [SimilarTrack(title="Seed A", artist="Artist", match=1.0)],
            ("Seed B", "Artist2"): [SimilarTrack(title="Seed B", artist="Artist2", match=1.0)],
        }
    )
    suggestions, _ = rec.recommend(
        [("Seed A", "Artist"), ("Seed B", "Artist2")], n=10, exclude_seeds=True
    )
    assert suggestions == []


def test_seeds_without_artist_are_skipped():
    rec = _recommender({})
    suggestions, skipped = rec.recommend([("No Artist", None)], n=10)
    assert suggestions == []
    assert skipped == [("No Artist", None)]


def test_unknown_seed_is_skipped_not_fatal():
    rec = _recommender(
        {
            ("Known", "Artist"): [SimilarTrack(title="Hit", artist="H", match=0.5)],
            ("Ghost", "Artist"): None,
        }
    )
    suggestions, skipped = rec.recommend([("Known", "Artist"), ("Ghost", "Artist")], n=10)
    assert [s.title for s in suggestions] == ["Hit"]
    assert skipped == [("Ghost", "Artist")]


def test_other_client_errors_propagate():
    rec = _recommender(
        {("Broken", "Artist"): LastFmError("Last.fm error 29: rate limit", 29)}
    )
    with pytest.raises(LastFmError):
        rec.recommend([("Broken", "Artist")])


def test_seed_keys_dedup_case_and_whitespace_insensitively():
    assert _key("  Purple   Rain ", " PRINCE ") == _key("purple rain", "prince")


def test_ties_break_by_seed_hits():
    a = SimilarTrack(title="Tied", artist="Duo", match=0.5)
    b = SimilarTrack(title="Tied", artist="Duo", match=0.5)
    rec = _recommender(
        {
            ("S1", "A"): [a],
            ("S2", "B"): [a, b],
        }
    )
    suggestions, _ = rec.recommend([("S1", "A"), ("S2", "B")], n=5)
    # The same candidate repeated across seeds aggregates (0.5 x3 = 1.5, 3 hits).
    assert suggestions[0].seed_hits == 3
    assert suggestions[0].score == pytest.approx(1.5)
