"""CLI mistakes and outages end in a message and an exit code, not a traceback."""

from __future__ import annotations

import pytest
import requests

from soundalike import cli
from soundalike.audio.previews import DeezerClient
from soundalike.ml import index_store


@pytest.mark.parametrize("count", ["0", "-3"])
def test_result_count_must_be_positive(capsys, count):
    with pytest.raises(SystemExit) as caught:
        cli.main(["similar", "--title", "One Dance", "-n", count])
    assert caught.value.code == 2
    assert "must be at least 1" in capsys.readouterr().err


def test_offline_lookup_prints_an_error(monkeypatch, capsys):
    def offline(*_args, **_kwargs):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(DeezerClient, "search_track", offline)
    assert cli.main(["audio-features", "--title", "One Dance"]) == 2
    assert "Error: no network" in capsys.readouterr().out


def test_missing_seed_file_prints_an_error(tmp_path, capsys):
    assert cli.main(["profile", "--file", str(tmp_path / "missing.txt")]) == 2
    assert "Seed file not found" in capsys.readouterr().out


@pytest.mark.parametrize("weight", ["band_sub=loud", "band_sub", "nope=1"])
def test_bad_vibe_weight_is_rejected_before_downloading_the_index(monkeypatch, weight):
    def download(*_args, **_kwargs):
        pytest.fail("downloaded the index before checking --weight")

    monkeypatch.setattr(index_store, "ensure_pack", download)
    with pytest.raises(SystemExit) as caught:
        cli.main(["deep-vibe-similar", "--title", "One Dance", "--weight", weight])
    assert "weight" in str(caught.value) or "Unknown vibe feature" in str(caught.value)


# -------------------------------------------------------------- recommend
class _Spotify:
    def __init__(self, tracks):
        self.tracks = tracks
        self.playlists = []

    def top_tracks(self, time_range, limit):
        return [{"title": t, "artist": a, "primary_artist": a} for t, a in self.tracks]

    def search_track(self, title, artist=None):
        return {"uri": f"spotify:track:{title}"}

    def create_playlist(self, name, uris, description="", public=False):
        self.playlists.append(name)
        return {}


def _recommend(monkeypatch, tracks, *extra):
    spotify = _Spotify(tracks)
    monkeypatch.setattr(cli, "_spotify_client", lambda _config: spotify)
    return cli.main(["recommend", "--source", "top", *extra]), spotify


def test_recommend_without_any_known_track_suggests_lastfm(monkeypatch, capsys):
    code, spotify = _recommend(
        monkeypatch, [("zzz not a song", "zzz nobody")], "--playlist", "Mix"
    )
    assert code == 1
    assert "--engine lastfm" in capsys.readouterr().out
    assert spotify.playlists == []


@pytest.mark.parametrize(("extra", "playlists"), [([], []), (["--playlist", "Mix"], ["Mix"])])
def test_recommend_saves_a_playlist_only_when_asked(monkeypatch, extra, playlists):
    dataset = cli.load_bundled_dataset()
    row = dataset.frame.iloc[0]
    code, spotify = _recommend(monkeypatch, [(row["title"], row["artist"])], *extra)
    assert code == 0
    assert spotify.playlists == playlists
