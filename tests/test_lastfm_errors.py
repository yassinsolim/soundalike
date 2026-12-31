"""Last.fm failures: unknown tracks are skipped, everything else is reported."""

from __future__ import annotations

import json

import pytest
import requests

from soundalike.lastfm.client import LastFmClient, LastFmError
from soundalike.lastfm.recommender import LastFmRecommender

KEY = "super-secret-key"


class _Session:
    """Answers by track title: a (status, body) pair or an exception."""

    def __init__(self, answers):
        self.answers = answers

    def get(self, url, params=None, timeout=None):
        answer = self.answers[params["track"]]
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.status_code, body = answer
        response.url = f"{url}?api_key={params['api_key']}"
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return response


def _client(answers):
    return LastFmClient(KEY, session=_Session(answers))


SIMILAR = {"similartracks": {"track": [
    {"name": "Match", "artist": {"name": "Someone"}, "match": 0.9},
]}}


@pytest.mark.parametrize("status", [200, 404])
def test_unknown_track_is_skipped_and_the_rest_still_count(status):
    client = _client({
        "Unknown": (status, {"error": 6, "message": "Track not found"}),
        "Known": (200, SIMILAR),
    })
    recs, skipped = LastFmRecommender(client).recommend(
        [("Unknown", "Nobody"), ("Known", "Artist")], n=5
    )
    assert [r.title for r in recs] == ["Match"]
    assert skipped == [("Unknown", "Nobody")]


def test_a_bad_key_is_reported_with_lastfms_own_message():
    client = _client({"Song": (403, {"error": 10, "message": "Invalid API key"})})
    with pytest.raises(LastFmError, match="Invalid API key"):
        LastFmRecommender(client).recommend([("Song", "Artist")], n=5)


@pytest.mark.parametrize("answer", [
    requests.ConnectionError(f"Max retries exceeded with url: /2.0/?api_key={KEY}"),
    (502, b"<html>Bad gateway</html>"),
])
def test_failures_never_print_the_api_key(answer):
    client = _client({"Song": answer})
    with pytest.raises(LastFmError) as caught:
        client.similar_tracks("Artist", "Song")
    assert KEY not in str(caught.value)
