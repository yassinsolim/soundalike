"""Spotify client and token handling when Spotify or the network misbehaves."""

from __future__ import annotations

import json

import pytest
import requests

from soundalike.config import Config
from soundalike.spotify import auth as auth_module
from soundalike.spotify import client as client_module
from soundalike.spotify.auth import SpotifyAuth, Token
from soundalike.spotify.client import SpotifyAPIError, SpotifyClient


def _response(status, body=None, headers=None):
    response = requests.Response()
    response.status_code = status
    response._content = b"" if body is None else json.dumps(body).encode("utf-8")
    response.headers.update(headers or {})
    return response


class _Auth:
    def __init__(self):
        self.refreshes = 0

    def get_valid_token(self):
        return Token(f"token-{self.refreshes}", "refresh", expires_at=9_999_999_999.0)

    def refresh(self, token):
        self.refreshes += 1


class _Session:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.calls.append((method, url, headers["Authorization"], kwargs))
        return self.responses.pop(0)


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(client_module.time, "sleep", waits.append)
    return waits


def _client(*responses):
    client = SpotifyClient(_Auth())
    client.session = _Session(*responses)
    return client, client.session


ME = {"id": "me"}


# ------------------------------------------------------------------ rate limits
@pytest.mark.parametrize("header", ["1.5", "soon", "nan"])
def test_unusual_retry_after_is_waited_out(sleeps, header):
    client, _ = _client(_response(429, headers={"Retry-After": header}), _response(200, ME))
    assert client.current_user() == ME
    assert len(sleeps) == 1 and 0 < sleeps[0] < 5


def test_long_rate_limit_is_reported_instead_of_slept_through(sleeps):
    client, session = _client(*[_response(429, headers={"Retry-After": "3600"})] * 4)
    with pytest.raises(SpotifyAPIError, match="3600 seconds"):
        client.current_user()
    assert sleeps == []
    assert len(session.calls) == 1


def test_persistent_rate_limit_does_not_sleep_after_the_last_try(sleeps):
    client, session = _client(*[_response(429, headers={"Retry-After": "1"})] * 10)
    with pytest.raises(SpotifyAPIError):
        client.current_user()
    assert len(sleeps) == len(session.calls) - 1


# --------------------------------------------------------------- expired tokens
def test_token_expiring_during_a_rate_limit_wait_is_refreshed(sleeps):
    client, session = _client(
        _response(429, headers={"Retry-After": "1"}), _response(401), _response(200, ME)
    )
    assert client.current_user() == ME
    assert session.calls[-1][2] == "Bearer token-1"


def test_rejected_token_is_refreshed_only_once(sleeps):
    client, _ = _client(*[_response(401)] * 5)
    with pytest.raises(SpotifyAPIError, match="soundalike login"):
        client.current_user()
    assert client.auth.refreshes == 1


@pytest.mark.parametrize("body", [{"error": "invalid_client"}, ["nope"], None])
def test_unusual_error_bodies_still_give_a_spotify_error(sleeps, body):
    client, _ = _client(_response(400, body))
    with pytest.raises(SpotifyAPIError, match="Spotify API 400"):
        client.current_user()


# -------------------------------------------------------------------- playlists
def test_create_playlist_uses_the_current_endpoints_in_batches(sleeps):
    client, session = _client(_response(201, {"id": "P"}), _response(201, {}), _response(201, {}))
    uris = [f"spotify:track:{i}" for i in range(150)]
    assert client.create_playlist("Mix", uris) == {"id": "P"}
    # /users/{id}/playlists and /playlists/{id}/tracks were removed in February 2026.
    paths = [url.removeprefix(client_module.API_BASE) for _, url, _, _ in session.calls]
    assert paths == ["/me/playlists", "/playlists/P/items", "/playlists/P/items"]
    assert [len(call[3]["json"]["uris"]) for call in session.calls[1:]] == [100, 50]


# ----------------------------------------------------------------- token cache
@pytest.fixture
def auth(tmp_path):
    config = Config("cid", "http://127.0.0.1:8888/callback", None)
    return SpotifyAuth(config, token_path=tmp_path / "token.json")


@pytest.mark.parametrize("text", ["", "{", "{}", "null", "[]", '{"unknown": 1}'])
def test_unusable_cached_token_counts_as_logged_out(auth, text):
    auth.token_path.write_text(text, encoding="utf-8")
    assert auth.load_cached_token() is None


def test_interrupted_token_save_keeps_the_previous_token(auth):
    old = Token("old", "refresh", expires_at=1.0)
    auth.save_token(old)

    class Unencodable(Token):
        def to_json(self):
            return "half a token \ud800"

    with pytest.raises(UnicodeEncodeError):
        auth.save_token(Unencodable("new", "refresh", expires_at=1.0))
    assert auth.load_cached_token() == old
    assert [p.name for p in auth.token_path.parent.iterdir()] == ["token.json"]


def test_revoked_refresh_token_tells_the_user_to_log_in(auth, monkeypatch):
    body = {"error": "invalid_grant", "error_description": "Refresh token revoked"}
    monkeypatch.setattr(auth_module.requests, "post", lambda *a, **k: _response(400, body))
    with pytest.raises(RuntimeError, match="Refresh token revoked.*soundalike login"):
        auth.refresh(Token("a", "r", expires_at=0.0))
