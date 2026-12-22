"""Regression tests from the audit of the any-song index, lookup and warm-up modules."""

import json
import socket
import threading

import numpy as np
import pytest

from soundalike.anysong import warm


def _candidate(lookup, artist, title):
    candidate = lookup.Candidate(1, 1, 100)
    candidate.named(artist, title)
    return candidate


@pytest.mark.parametrize("tag", ["(Live)", "(Remix)", "(2004 Mix)", "[Remastered 2011]", "(TV Size)", "(Japanese Ver.)",
                                 "(Deluxe Edition)", "(feat. Lara)", "(prod. Lara)", '(From "Secret")'])
def test_a_version_or_credit_tag_is_no_name_of_a_title_in_another_script(tag):
    pytest.importorskip("torch")
    from soundalike.anysong import api, lookup

    key = api._lookup_key
    assert lookup.title_forms(f"晴天 {tag}", key) == {"晴天"}
    # Two songs of one artist share the tag, not the title.
    other = _candidate(lookup, "周杰倫", f"七里香 {tag}")
    assert lookup.title_evidence(f"晴天 {tag}", other, key) is None
    assert lookup.best("周杰倫", f"晴天 {tag}", [other], (), key) == []


def test_a_title_in_another_script_in_brackets_still_names_the_song():
    pytest.importorskip("torch")
    from soundalike.anysong import api, lookup

    key = api._lookup_key
    assert lookup.title_forms("残響散歌 (Zankyosanka)", key) == {"残響散歌", "zankyosanka"}
    assert lookup.title_forms("너와 함께 (With You) [Live]", key) == {"너와 함께", "with you"}
    assert lookup.title_forms("Gangnam Style (강남스타일)", key) == {"gangnam style", "강남스타일"}


def test_a_live_title_deezer_does_not_have_is_not_answered_with_another_live_song():
    pytest.importorskip("torch")
    from soundalike.anysong import api

    track = {"id": 7, "title": "七里香 (Live)", "artist": {"id": 3, "name": "周杰倫"}, "album": {"id": 1, "title": "A"},
             "duration": 200, "rank": 500, "preview": "https://example.com/7.mp3", "contributors": []}

    class Deezer:
        def search(self, q, limit, language=None):
            return []

        def search_artists(self, name, limit=5):
            return [{"id": 3, "name": "周杰倫", "nb_fan": 9}]

        def artist_top_tracks(self, artist_id, limit=100, language=None):
            return [track]

        def track(self, tid):
            return track

    class NoEngine:
        device = "cpu"
        indexes = {"melody": ()}

        def indexed(self, tid):
            return False

    service = api.AnySong(NoEngine(), Deezer(), {})
    assert service.resolve("周杰倫", "七里香 (Live)") == 7
    with pytest.raises(api.ApiError) as err:
        service.resolve("周杰倫", "晴天 (Live)")
    assert err.value.status == 404


def test_a_close_artist_spelling_is_found_in_a_credit_of_any_letter_case():
    pytest.importorskip("torch")
    from soundalike.anysong import api, lookup

    key = api._lookup_key
    for wanted, credit in (("Pink Feat. Nate Ruess", "P!nk"), ("Pink", "P!nk FEAT. Nate Ruess"),
                           ("Pitbull X Kesha", "Ke$ha")):
        assert lookup.artist_evidence(wanted, _candidate(lookup, credit, "Song"), (), key) == "close"


def _shards(model_dir, ids, seed):
    model_dir.mkdir(parents=True)
    win = np.random.default_rng(seed).standard_normal((len(ids), 3, 16)).astype(np.float16)
    np.savez(model_dir / "part-0000.npz", ids=np.asarray(ids, np.int64), win=win)


def test_an_fp16_append_over_a_quantized_one_drops_its_scale(tmp_path):
    pytest.importorskip("torch")
    from soundalike.anysong import index_append, index_build, serve

    channel = serve.Channel("test", "fake", "raw", "maxsim")
    _shards(tmp_path / "old" / "fake", range(20), 0)
    _shards(tmp_path / "new" / "fake", range(100, 106), 1)
    for bits in (8, 16):
        base = tmp_path / f"base{bits}"
        index_build.build_channel(channel, tmp_path / "old", base, 8, None, "cpu", bits=bits)
        index_append.append_channel(channel, base, tmp_path / "new", tmp_path / "out", None)
        assert (tmp_path / "out" / "proj_scale.npy").exists() == (bits == 8)
    index = serve.TwoStageIndex.load(tmp_path / "out", channel)
    assert index.proj_bits == 16 and len(index.ids) == 26


def test_a_rebuild_drops_the_hub_scores_of_the_index_it_replaces(tmp_path):
    pytest.importorskip("torch")
    from soundalike.anysong import index_build, serve

    channel = serve.Channel("test", "fake", "raw", "maxsim")
    for seed in (0, 1):  # the same tracks, embedded again
        _shards(tmp_path / f"emb{seed}" / "fake", range(20), seed)
    index_build.build_channel(channel, tmp_path / "emb0", tmp_path / "ix", 8, None, "cpu")
    np.save(tmp_path / "ix" / "hub.npy", np.linspace(0, 1, 20, dtype=np.float32))
    index_build.build_channel(channel, tmp_path / "emb1", tmp_path / "ix", 8, None, "cpu")
    with pytest.raises(FileNotFoundError, match="run hub_build"):
        serve.TwoStageIndex.load(tmp_path / "ix", channel, hub_alpha=0.5)


def test_an_answer_cut_off_halfway_is_a_failure_of_that_song_only():
    body = json.dumps({"took_ms": 3000, "cached": False}).encode()
    replies = [body[:9], body]

    with socket.create_server(("127.0.0.1", 0)) as server:
        def run():
            for reply in replies:
                conn, _ = server.accept()
                with conn:
                    conn.recv(65536)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + reply)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.getsockname()[1]}"
        assert warm.fetch(base, 1, timeout=10) == (0, None, None)
        assert warm.fetch(base, 2, timeout=10) == (200, json.loads(body), None)
        thread.join(10)
