"""Spotify OAuth 2.0 with PKCE (no client secret, no password).

Flow:
  1. Generate a code verifier/challenge pair (PKCE).
  2. Open the Spotify consent page in the user's browser.
  3. Catch the redirect on a tiny local HTTP server to read the auth `code`.
  4. Exchange the code for access + refresh tokens.
  5. Cache tokens locally and transparently refresh them when they expire.

This is the correct, ToS-compliant way to access a user's own Spotify data —
we never see or store the user's password.
"""

from __future__ import annotations

import base64
import hashlib
import json
import queue
import secrets
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

import requests

from .._files import atomic_write
from ..config import Config, cache_dir

AUTHORIZE_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"

DEFAULT_SCOPES: List[str] = [
    "user-library-read",
    "user-top-read",
    "user-read-recently-played",
    "playlist-modify-public",
    "playlist-modify-private",
]


def generate_code_verifier() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(64)).decode("ascii").rstrip("=")


def code_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def build_authorize_url(
    client_id: str,
    redirect_uri: str,
    scopes: List[str],
    state: str,
    challenge: str,
) -> str:
    query = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": " ".join(scopes),
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }
    return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(query)}"


@dataclass
class Token:
    access_token: str
    refresh_token: Optional[str]
    expires_at: float
    scope: str = ""
    token_type: str = "Bearer"

    def expired(self, skew_seconds: int = 60) -> bool:
        return time.time() >= (self.expires_at - skew_seconds)

    @classmethod
    def from_response(cls, data: dict, previous: Optional["Token"] = None) -> "Token":
        return cls(
            access_token=data["access_token"],
            # Spotify omits refresh_token on some refreshes; keep the previous one.
            refresh_token=data.get("refresh_token")
            or (previous.refresh_token if previous else None),
            expires_at=time.time() + float(data.get("expires_in", 3600)),
            scope=data.get("scope", previous.scope if previous else ""),
            token_type=data.get("token_type", "Bearer"),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Token":
        return cls(**json.loads(text))


def _callback_handler(callback_path: str, results: "queue.Queue[dict]"):
    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            parsed = urllib.parse.urlparse(self.path)
            params = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
            # Browsers also ask this port for things like /favicon.ico; only the
            # redirect itself may end the wait.
            if (parsed.path or "/") != callback_path or not params.keys() & {"code", "error"}:
                self.send_error(404)
                return
            heading = "complete" if "code" in params else "failed"
            body = (
                "<html><body style='font-family:sans-serif'>"
                f"<h2>Authorization {heading}.</h2>"
                "<p>You can close this tab and return to the terminal.</p>"
                "</body></html>"
            )
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))
            finally:
                results.put(params)

        def log_message(self, *args):  # silence the default stderr logging
            return

    return CallbackHandler


def _wait_for_callback(redirect_uri: str, expected_state: str, timeout: float = 300) -> str:
    parsed = urllib.parse.urlparse(redirect_uri)
    host, port = parsed.hostname or "127.0.0.1", parsed.port or 80
    results: "queue.Queue[dict]" = queue.Queue()
    # Threaded, because browsers open idle speculative connections that would
    # block a single-threaded server ahead of the real redirect.
    server = ThreadingHTTPServer((host, port), _callback_handler(parsed.path or "/", results))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = results.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(
            "Timed out waiting for the Spotify authorization redirect."
        ) from None
    finally:
        server.shutdown()
        server.server_close()

    if "error" in result:
        raise RuntimeError(f"Spotify authorization error: {result['error']}")
    if result.get("state") != expected_state:
        raise RuntimeError("State mismatch in OAuth callback (possible CSRF).")
    return result["code"]


def _request_token(data: dict, previous: Optional[Token] = None) -> Token:
    response = requests.post(TOKEN_URL, data=data, timeout=30)
    if response.ok:
        return Token.from_response(response.json(), previous=previous)
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    detail = body.get("error_description") or body.get("error") or f"HTTP {response.status_code}"
    hint = " Run `soundalike login` again." if body.get("error") == "invalid_grant" else ""
    raise RuntimeError(f"Spotify refused the token request: {detail}.{hint}")


class SpotifyAuth:
    """Manages the PKCE flow and a cached token."""

    def __init__(
        self,
        config: Config,
        scopes: Optional[List[str]] = None,
        token_path: Optional[Path] = None,
    ):
        config.require_spotify()
        self.config = config
        self.scopes = scopes or DEFAULT_SCOPES
        self.token_path = token_path or (cache_dir() / "spotify_token.json")

    # ------------------------------------------------------------- token cache
    def load_cached_token(self) -> Optional[Token]:
        if self.token_path.exists():
            try:
                return Token.from_json(self.token_path.read_text(encoding="utf-8"))
            except (TypeError, ValueError):
                return None
        return None

    def save_token(self, token: Token) -> None:
        with atomic_write(self.token_path, mode=0o600) as handle:
            handle.write(token.to_json().encode("utf-8"))

    # ------------------------------------------------------------------- flow
    def authorize_interactive(self, open_browser: bool = True) -> Token:
        verifier = generate_code_verifier()
        challenge = code_challenge(verifier)
        state = secrets.token_urlsafe(16)
        url = build_authorize_url(
            self.config.spotify_client_id,
            self.config.spotify_redirect_uri,
            self.scopes,
            state,
            challenge,
        )
        print("Opening Spotify authorization in your browser...")
        print(f"If it doesn't open, visit:\n{url}\n")
        if open_browser:
            webbrowser.open(url)

        code = _wait_for_callback(self.config.spotify_redirect_uri, state)
        token = self._exchange_code(code, verifier)
        self.save_token(token)
        return token

    def _exchange_code(self, code: str, verifier: str) -> Token:
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.config.spotify_redirect_uri,
            "client_id": self.config.spotify_client_id,
            "code_verifier": verifier,
        }
        return _request_token(data)

    def refresh(self, token: Token) -> Token:
        if not token.refresh_token:
            raise RuntimeError("No refresh token available; re-run `soundalike login`.")
        data = {
            "grant_type": "refresh_token",
            "refresh_token": token.refresh_token,
            "client_id": self.config.spotify_client_id,
        }
        refreshed = _request_token(data, previous=token)
        self.save_token(refreshed)
        return refreshed

    def get_valid_token(self, interactive: bool = True) -> Token:
        token = self.load_cached_token()
        if token is None:
            if not interactive:
                raise RuntimeError("Not logged in. Run `soundalike login` first.")
            return self.authorize_interactive()
        if token.expired():
            return self.refresh(token)
        return token
