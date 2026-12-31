import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from soundalike.anysong import api
from soundalike.anysong import stems as stemlib
from soundalike.anysong.languages import LanguageTable, decide, top_languages
from soundalike.anysong.scene import SceneParams
from soundalike.anysong.scene import build as build_scene
from soundalike.anysong.tempo import TempoTable

META = {
    1: ("Daft Punk", "One More Time"),
    2: ("Daft Punk", "One More Time (Radio Edit)"),
    3: ("Some Choir", "One More Time"),
    4: ("Daft Punk feat. Romanthony", "One More Time - 2021 Remaster"),
    5: ("Other Artist", "Different Song"),
    6: ("Other Artist", "Different Song [Live]"),
    7: ("Third", "Third Song"),
}


class FakeIndex:
    def __init__(self, ids):
        self.pos = {int(t): i for i, t in enumerate(ids)}

    def __len__(self):
        return len(self.pos)


class FakeEngine:
    device = "cpu"

    def __init__(self, ids=(1, 2, 3, 4, 5, 6, 7), rows=None, gate=None):
        self.indexes = {"melody": FakeIndex(ids), "samples": FakeIndex(ids)}
        self.rows = rows or [(2, 0.99), (3, 0.9), (4, 0.8), (5, 0.7), (6, 0.6), (7, 0.5)]
        self.gate = gate
        self.calls = []
        self.decoded = []

    def indexed(self, tid):
        return all(tid in ix.pos for ix in self.indexes.values())

    def _ranked(self, exclude):
        if self.gate is not None:
            self.gate.wait(5)
        return {ch: [r for r in self.rows if r[0] not in exclude] for ch in self.indexes}, {"search_melody": 1.0}

    def search_stored(self, tid, k):
        self.calls.append(("stored", tid, k))
        return self._ranked({tid})

    def decode(self, path):
        self.decoded.append(path)
        if path.read_bytes() == b"bad":
            raise RuntimeError("corrupt mp3")
        return {16000: np.zeros(4, np.float32)}, {"decode": 2.0}

    def embed_clips(self, clips):
        self.calls.append(("embed",))
        return {"melody": np.zeros((3, 4))}, {"embed_clews_dvi": 3.0}

    def search_windows(self, wins, k, exclude=()):
        self.calls.append(("windows", tuple(exclude), k))
        return self._ranked(set(exclude))


class FakeDeezer:
    def __init__(self, tmp_path, tracks=None, preview=b"mp3"):
        self.tmp_path, self.preview = tmp_path, preview
        self.tracks = tracks if tracks is not None else {
            99: {"id": 99, "title": "One More Time (Live)", "artist": {"name": "Daft Punk"},
                 "album": {"title": "Alive", "cover_medium": "http://c/99.jpg"}, "duration": 30, "preview": "u"},
        }
        self.fail = False
        self.searches = 0
        self.lookups = 0
        self.artist_searches = 0
        self.languages = []
        self.artists = {}
        self.top = {}
        self.related = {}
        self.related_calls = []

    def track(self, tid):
        self.lookups += 1
        if self.fail:
            raise RuntimeError("down")
        return self.tracks.get(tid, {})

    def related_artists(self, artist_id):
        self.related_calls.append(artist_id)
        if self.fail:
            raise RuntimeError("down")
        return self.related.get(artist_id, [])

    def fetch_preview(self, tid, meta=None):
        if not (meta or {}).get("preview"):
            return None
        path = self.tmp_path / f"{tid}.mp3"
        path.write_bytes(self.preview)
        return path

    def preview_path(self, tid):
        return self.tmp_path / f"{tid}.mp3"

    def search(self, q, limit, language=None):
        self.searches += 1
        self.languages.append(language)
        if self.fail:
            raise RuntimeError("down")
        return [self.tracks[99], {"id": 5, "title": "Different Song", "artist": {"name": "Other Artist"},
                                  "album": {}, "preview": ""}, {"no": "id"}][:limit]

    def search_artists(self, name, limit=5):
        self.artist_searches += 1
        if self.fail:
            raise RuntimeError("down")
        return self.artists.get(name, [])[:limit]

    def artist_top_tracks(self, artist_id, limit=100, language=None):
        return self.top.get((artist_id, language), [])[:limit]


@pytest.fixture
def svc(tmp_path):
    return api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META)


class FakeLanguages:
    def __init__(self, track_languages, artist_languages=None, guesses=None):
        self.track_languages = track_languages
        self.artist_languages = artist_languages or {}
        self.guesses = guesses or {}

    def language(self, track_id):
        return self.track_languages.get(track_id, "unknown")

    def artist_language(self, artist):
        return self.artist_languages.get(artist.casefold(), "unknown") if artist else "unknown"

    def guess(self, track_id, artist):
        return self.guesses.get(track_id, "unknown")


def test_language_decision_and_table_lookup(tmp_path):
    probs = np.asarray([[0.90, 0.06, 0.04], [0.74, 0.20, 0.06]], dtype=np.float32)
    indices, values = top_languages(probs)
    assert indices.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert decide(indices, values).tolist() == [0, -1]

    path = tmp_path / "languages.npz"
    np.savez(path, ids=np.asarray([7, 1, 9]), vocab=np.asarray(["en", "fr"]),
             top_idx=np.asarray([[0, 1], [0, 1], [1, 0]], dtype=np.uint8),
             top_prob=np.asarray([[0.95, 0.04], [0.96, 0.03], [0.94, 0.05]], dtype=np.float32),
             meta=np.asarray("{}"))
    table = LanguageTable.load(path, artist_names={1: "Artist A", 7: "Artist A", 9: "Artist B"})
    assert table.languages([1, 7, 9, 100]) == ["en", "en", "fr", "unknown"]
    assert [table.language(tid) for tid in (0, 1, 5, 7, 9, 100)] == ["unknown", "en", "unknown", "en", "fr", "unknown"]
    assert table.artist_language("artist a") == "en"
    assert table.artist_language("Artist B") == "unknown"
    assert table.labelled(9) and not table.labelled(100)


def test_language_table_best_guess_for_unlabelled_tracks(tmp_path):
    # 11, 12 and 20 are unsure (top probability under 0.8); Artist B has one labelled song (French), Artist D one
    # English and one French, Artist F one English and two French, so none has a majority; Artist E has none labelled.
    rows = {7: (0, 0.95), 1: (0, 0.96), 9: (1, 0.94), 11: (0, 0.65), 12: (1, 0.55), 13: (0, 0.70), 14: (0, 0.70),
            15: (0, 0.95), 16: (1, 0.95), 17: (0, 0.95), 18: (1, 0.95), 19: (1, 0.95), 20: (0, 0.70)}
    path = tmp_path / "languages.npz"
    np.savez(path, ids=np.asarray(list(rows)), vocab=np.asarray(["en", "fr"]),
             top_idx=np.asarray([[c, 1 - c] for c, _ in rows.values()], dtype=np.uint8),
             top_prob=np.asarray([[p, 1 - p] for _, p in rows.values()], dtype=np.float32), meta=np.asarray("{}"))
    names = {1: "Artist A", 7: "Artist A", 9: "Artist B", 13: "Artist B", 11: "Artist E", 12: "Artist E",
             14: "Artist D", 15: "Artist D", 16: "Artist D", 17: "Artist F", 18: "Artist F", 19: "Artist F",
             20: "Artist F"}
    table = LanguageTable.load(path, artist_names=names)
    assert table.languages([11, 12, 13, 14, 20]) == ["unknown"] * 5
    assert table.spread == {"artist b": ("fr",), "artist d": ("en", "fr"), "artist f": ("fr",)}
    assert table.guess(11, "Artist E") == "en" and table.guess(11, None) == "en"
    assert table.guess(12, "Artist E") == "unknown"  # 0.55 is under GUESS_MIN
    assert table.guess(13, "Artist B") == "unknown"  # the artist's labelled songs are all French
    assert table.guess(14, "Artist D") == "en" and table.guess(100, "Artist D") == "unknown"
    assert table.guess(20, "Artist F") == "unknown"  # a third of the artist's songs are English, under GUESS_VETO
    assert table.guess(12, "Artist E", min_prob=0.5) == "fr"
    loose = LanguageTable.load(path, artist_names=names, guess_veto=0.3)
    assert loose.spread["artist f"] == ("en", "fr") and loose.guess(20, "Artist F") == "en"


@pytest.mark.parametrize("artist,title,expected", [
    ("Daft Punk", "One More Time (Radio Edit)", ("daft punk", "one more time")),
    ("Daft Punk feat. Romanthony", "One More Time - 2021 Remaster", ("daft punk", "one more time")),
    ("Lil Freaky", "Dripset (feat. Future)", ("lil freaky", "dripset")),
    ("Crosby, Stills, Nash & Young", "Looking Forward", ("crosby", "looking forward")),
    ("A", "(Intro)", ("a", "intro")),
])
def test_song_key_drops_version_tags(artist, title, expected):
    assert api.song_key(artist, title) == expected


def test_catalog_track_uses_stored_windows_and_hides_same_song_versions(svc):
    r = svc.similar(1, k=10)
    assert svc.engine.calls == [("stored", 1, api.FETCH)]
    assert r["query"] == {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog",
                          "language": "unknown", "language_mode": "same", "hidden": 0, "scene": "off"}
    # 2 and 4 are other releases of the query; 6 is a live version of 5. The cover by another artist stays.
    assert [x["id"] for x in r["results"]["melody"]] == [3, 5, 7]
    assert r["results"]["melody"][0] == {"id": 3, "score": 0.9, "artist": "Some Choir", "title": "One More Time"}
    assert r["cached"] is False and "total" in r["timings_ms"] and "queue" in r["timings_ms"]


def test_dedupe_can_be_disabled_and_k_truncates(svc):
    assert [x["id"] for x in svc.similar(1, k=3, dedupe=False)["results"]["samples"]] == [2, 3, 4]


def test_results_are_cached_across_k_and_dedupe(svc):
    svc.similar(1, k=2)
    r = svc.similar(1, k=5, dedupe=False)
    assert len(svc.engine.calls) == 1
    assert r["cached"] is True and len(r["results"]["melody"]) == 5
    assert svc.health()["served"] == {"catalog": 1, "live": 0, "cached": 1}


def test_fuse_sums_weighted_reciprocal_ranks():
    fused = api.fuse({"melody": ["a", "b", "c"], "samples": ["c", "d"], "sonic": ["e"]},
                     {"melody": 1.0, "samples": 1.0}, k=1)
    # c: 1/4 + 1/2; a: 1/2; b and d tie at 1/3 with the same best rank, so first appearance wins
    assert [key for key, _, _ in fused] == ["c", "a", "b", "d"]
    assert fused[0][1] == pytest.approx(0.75) and fused[0][2] == {"melody": 3, "samples": 1}
    assert api.fuse({"melody": ["a"], "samples": ["b"]}, {"melody": 1.0, "samples": 2.0}, k=1)[0][0] == "b"
    assert api.fuse({"sonic": ["e"]}) == []


def test_sound_match_places_a_sonic_score_among_the_songs_shown_for_typical_seeds():
    q = api.MATCH_QUANTILES
    assert len(q) == 21 and list(q) == sorted(q)
    assert api.sound_match(q[10]) == 50 and api.sound_match(q[19]) == 95
    assert api.sound_match(q[-1] + 1.0) == 100 and api.sound_match(-1.0) == 0
    assert api.sound_match((q[2] + q[3]) / 2) in (12, 13)
    values = [api.sound_match(s) for s in np.linspace(-0.6, 0.7, 200)]
    assert values == sorted(values) and all(isinstance(v, int) for v in values)


def test_overall_match_never_rises_down_a_list():
    assert api.overall_match([]) == []
    assert api.overall_match([90.4, 70.0, 70.0, 12.6]) == [90, 70, 70, 13]
    # A song placed below a better-scoring one shares the mean with it (isotonic regression).
    assert api.overall_match([50.0, 60.0, 40.0]) == [55, 55, 40]
    assert api.overall_match([30.0, 50.0, 70.0]) == [50, 50, 50]
    # Head songs (cover or sample evidence) show at least the song after them, or their own value when higher.
    assert api.overall_match([30.0, 80.0, 70.0], head=1) == [80, 80, 70]
    assert api.overall_match([95.0, 20.0, 80.0], head=1) == [95, 50, 50]
    assert api.overall_match([10.0, 20.0], head=2) == [20, 20]
    assert api.overall_match([120.0, -5.0]) == [100, 0]
    for scale in (api.MAIN_OVERALL, api.LISTENERS_OVERALL):
        assert scale.sound_sd > 0 and scale.logit_sd > 0
        assert len(scale.quantiles) == 41 and list(scale.quantiles) == sorted(scale.quantiles)


def test_best_list_fuses_the_song_views(svc):
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog"},
           "raw": {"melody": [(2, 0.99), (3, 0.9), (5, 0.8), (7, 0.7)],
                   "samples": [(7, 0.5), (6, 0.4), (3, 0.3)]},
           "timings_ms": {}}
    r = svc._view(res, k=10, dedupe=True, cached=False)
    assert list(r["results"]) == ["best", "melody", "samples"]
    best = r["results"]["best"]
    # 3 and 7 tie (1st and 3rd in each list) and beat 2nd + 2nd for any k; 6 is a live version of 5, so song 5
    # is 2nd in both lists
    assert [x["id"] for x in best] == [3, 7, 5]
    k = api.FUSE_K
    assert best[1] == {"id": 7, "score": round(1 / (k + 1) + 1 / (k + 3), 5), "artist": "Third",
                       "title": "Third Song", "ranks": {"melody": 3, "samples": 1}}
    assert best[2]["ranks"] == {"melody": 2, "samples": 2} and best[2]["title"] == "Different Song"
    assert [x["id"] for x in svc._view(res, k=2, dedupe=True, cached=False)["results"]["best"]] == [3, 7]
    assert [x["id"] for x in r["results"]["samples"]] == [7, 6, 3]


def test_language_gate_filters_only_best_and_keeps_unknown(svc):
    svc.languages = FakeLanguages({1: "en", 2: "fr", 3: "en", 5: "unknown", 6: "unknown", 7: "de"})
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog"},
           "raw": {"melody": [(2, 0.99), (3, 0.9), (5, 0.8), (7, 0.7)],
                   "samples": [(7, 0.5), (6, 0.4), (3, 0.3)]},
           "timings_ms": {}}

    filtered = svc._view(res, k=3, dedupe=True, cached=False)
    assert filtered["query"]["language"] == "en"
    assert filtered["query"]["language_mode"] == "same"
    assert filtered["query"]["hidden"] == 1
    assert [item["id"] for item in filtered["results"]["best"]] == [3, 6]
    assert [item["id"] for item in filtered["results"]["melody"]] == [3, 5, 7]
    assert [item["id"] for item in filtered["results"]["samples"]] == [7, 6, 3]

    all_languages = svc._view(res, k=3, dedupe=True, cached=False, lang_mode="all")
    assert [item["id"] for item in all_languages["results"]["best"]] == [3, 7, 5]
    assert all_languages["query"]["hidden"] == 1


def test_unknown_seed_language_fails_open(svc):
    svc.languages = FakeLanguages({1: "unknown", 3: "en", 7: "fr"})
    res = {"query": {"id": 1, "artist": "Unknown Artist", "title": "Seed", "source": "catalog"},
           "raw": {"melody": [(3, 0.9), (7, 0.8)]}, "timings_ms": {}}
    result = svc._view(res, k=10, dedupe=True, cached=False)
    assert result["query"]["language"] == "unknown" and "language_guessed" not in result["query"]
    assert result["query"]["hidden"] == 0
    assert [item["id"] for item in result["results"]["best"]] == [3, 7]


def test_seed_language_best_guess_filters_and_says_so(svc):
    svc.languages = FakeLanguages({1: "unknown", 3: "en", 7: "fr"}, guesses={1: "fr"})
    res = {"query": {"id": 1, "artist": "Unknown Artist", "title": "Seed", "source": "catalog"},
           "raw": {"melody": [(3, 0.9), (7, 0.8)]}, "timings_ms": {}}
    # Served for main alone; the query's language stays unknown, and gating every list is opt-in.
    assert svc._view(res, k=10, dedupe=True, cached=False)["query"]["language"] == "unknown"
    svc.language_guess = True
    result = svc._view(res, k=10, dedupe=True, cached=False)
    assert result["query"]["language"] == "fr" and result["query"]["language_guessed"] is True
    assert [item["id"] for item in result["results"]["best"]] == [7]
    assert [item["id"] for item in svc._view(res, k=10, dedupe=True, cached=False, lang_mode="all")
            ["results"]["best"]] == [3, 7]
    # A label of its own or an artist majority wins over the guess, and the guess can be turned off.
    svc.languages = FakeLanguages({1: "en", 3: "en", 7: "fr"}, guesses={1: "fr"})
    result = svc._view(res, k=10, dedupe=True, cached=False)
    assert result["query"]["language"] == "en" and "language_guessed" not in result["query"]
    svc.languages = FakeLanguages({1: "unknown", 3: "en", 7: "fr"}, guesses={1: "fr"})
    svc.language_guess = False
    assert svc._view(res, k=10, dedupe=True, cached=False)["query"]["language"] == "unknown"


def test_artist_language_fallback_filters_unseen_seed(svc):
    svc.languages = FakeLanguages({1: "unknown", 3: "en", 7: "fr"}, {"daft punk": "en"})
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "Seed", "source": "live"},
           "raw": {"melody": [(3, 0.9), (7, 0.8)]}, "timings_ms": {}}
    result = svc._view(res, k=10, dedupe=True, cached=False)
    assert result["query"]["language"] == "en"
    assert [item["id"] for item in result["results"]["best"]] == [3]


def test_artist_languages_hide_unlabelled_songs_by_artists_of_another_language(svc):
    svc.languages = FakeLanguages({1: "en", 3: "en"}, {"other artist": "fr", "third": "en"})
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog"},
           "raw": {"melody": [(3, 0.9), (5, 0.8), (7, 0.7)]}, "timings_ms": {}}
    svc.artist_languages = False
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["best"]] == [3, 5, 7]
    svc.artist_languages = True  # the default: 5 is by Other Artist, who sings French; Third (7) sings English
    view = svc._view(res, k=10, dedupe=True, cached=False)
    assert [x["id"] for x in view["results"]["best"]] == [3, 7] and view["query"]["hidden"] == 1


def test_other_versions_of_the_seed_song_are_limited(tmp_path):
    meta = {1: ("Brent Faiyaz", "Paper Soldier"), 2: ("d3puu", "Paper Soldier"), 3: ("Choir A", "Paper Soldier"),
            4: ("Choir B", "Paper Soldier (Live)"), 5: ("Choir C", "Paper Soldier"), 6: ("Cassie", "Addiction")}
    svc = api.AnySong(FakeEngine(ids=tuple(meta)), FakeDeezer(tmp_path), meta)
    res = {"query": {"id": 1, "artist": "Brent Faiyaz", "title": "Paper Soldier", "source": "catalog"},
           "raw": {"melody": [(2, 0.99), (3, 0.9), (6, 0.85), (4, 0.8), (5, 0.7)],
                   "samples": [(2, 0.9), (6, 0.5), (5, 0.4)]}, "timings_ms": {}}

    def best():
        return [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["best"]]

    svc.copy_score = svc.max_versions = None
    assert best() == [2, 6, 5, 3, 4]
    svc.copy_score = api.COPY_SAMPLES_SCORE  # 2 shares the seed's audio (samples 0.9): a copy of its recording
    assert best() == [6, 5, 3, 4]
    svc.max_versions = 2  # of the other versions, the two best placed in any channel stay
    assert best() == [6, 5, 3]
    view = svc._view(res, k=10, dedupe=True, cached=False)
    assert [x["id"] for x in view["results"]["melody"]] == [2, 3, 6, 4, 5]  # the channel lists stay whole
    svc.copy_score, svc.max_versions = None, 0
    assert best() == [6]


def test_sounds_boost_lifts_the_seed_artist_scene(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, scene=_scene_table())
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"sonic": [(5, 0.9), (3, 0.85), (7, 0.8)]}, "related": [], "timings_ms": {}}

    def sounds(**kw):
        return [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False, **kw)["results"]["sounds"]]

    svc.sounds_boost = 0.0
    assert sounds() == [5, 3, 7]
    svc.sounds_boost = 4.0  # Third (7) shares Daft Punk's related artists; Other Artist (5) is a US act
    assert sounds() == [7, 5, 3]
    assert sounds(scene=False) == [5, 3, 7]
    svc.sounds_boost = api.SOUNDS_BOOST  # the default
    assert sounds() == [7, 5, 3]


def test_no_best_list_without_fused_channels(svc):
    res = {"query": {"id": 1, "artist": "A", "title": "B", "source": "catalog"}, "raw": {"sonic": [(3, 0.9)]},
           "timings_ms": {}}
    results = svc._view(res, k=5, dedupe=True, cached=False)["results"]
    # Without melody or samples lists there is no audio head, so the main list is Sounds like's songs.
    assert list(results) == ["sounds", "main", "sonic"]
    assert [x["id"] for x in results["main"]] == [x["id"] for x in results["sounds"]] == [3]


def test_sounds_list_filters_language_keeps_one_song_per_artist_and_adds_tempo(tmp_path):
    meta = META | {8: ("Other Artist & Friend", "Another Song")}
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), meta,
                      languages=FakeLanguages({1: "en", 3: "fr", 5: "en", 8: "en", 7: "unknown"}),
                      tempo=TempoTable(np.array([5, 7]), np.array([128.04, np.nan], np.float32)))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog"},
           "raw": {"sonic": [(2, 0.99), (3, 0.9), (5, 0.8), (6, 0.75), (8, 0.7), (7, 0.6)]}, "timings_ms": {}}

    def sounds(**kw):
        lists = svc._view(res, dedupe=True, cached=False, scene=False, **kw)["results"]
        return [(x["id"], x["bpm"]) for x in lists["sounds"]]

    # 2 is the seed's radio edit and 6 a live take of 5, so both are the same songs; Some Choir (3) sings French.
    assert sounds(k=10) == [(5, 128.0), (8, None), (7, None)]
    assert sounds(k=10, lang_mode="all") == [(3, None), (5, 128.0), (8, None), (7, None)]
    assert sounds(k=2) == [(5, 128.0), (8, None)]
    # With the scene table, one Deezer artist id covers differently credited tracks.
    svc.scene = build_scene({3: 400, 5: 200, 7: 300, 8: 200}, {}, {}, {})
    assert sounds(k=10) == [(5, 128.0), (7, None)]


def _scene_table():
    # Daft Punk (100) and Third (300) list each other; Other Artist (200) is a US act; Some Choir (400) has no data.
    tracks = {1: 100, 2: 100, 3: 400, 4: 100, 5: 200, 6: 200, 7: 300}
    related = {100: [300, 500], 300: [100, 500], 200: [600, 601]}
    return build_scene(tracks, related, {100: ["FR"], 300: ["FR"], 500: ["FR"], 200: ["US"]}, {})


LISTENER_META = META | {8: ("Third", "Third Song Two"), 9: ("Fifth", "Fünfter Song"), 10: ("Daft Punk", "Around")}


def _listener_scene_table():
    # As _scene_table, plus a second Third song (8), a song by Fifth (500, related to both) and another Daft Punk song.
    tracks = {1: 100, 2: 100, 3: 400, 4: 100, 5: 200, 6: 200, 7: 300, 8: 300, 9: 500, 10: 100}
    related = {100: [300, 500], 300: [100, 500], 200: [600, 601]}
    return build_scene(tracks, related, {100: ["FR"], 300: ["FR"], 500: ["FR"], 200: ["US"]}, {})


def _stump(feature, left, right):
    from soundalike.anysong.listener import FEATURES, Ranker

    return Ranker(FEATURES, 0.0, np.array([0]), np.array([FEATURES.index(feature), 0, 0]), np.array([0.5, 0, 0]),
                  np.array([True, True, True]), np.array([1, 1, 2]), np.array([2, 1, 2]),
                  np.array([0.0, left, right]), depth=1, meta="stump")


def test_listener_lists_keep_the_audio_head_and_rank_the_rest_for_listeners(tmp_path):
    # best_head_standout=0: any melody score over the calibrated threshold extends the head (the standout rule is
    # checked at the end); one song is kept without evidence.
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0, best_head_bare=1,
                      best_head_evidence_only=False,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    p = {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99}
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": p, "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}}

    def lists(**kw):
        return svc._view(res, k=10, dedupe=True, cached=False, **kw)["results"]

    r = lists()
    # Head: the audio fusion down to the cover evidence (5's melody score), then the listener order; Fifth's German
    # song (9) is left out, and the seed artist's own song (10) is placed by sound alone.
    assert [x["id"] for x in r["best"]] == [3, 5, 7, 10, 8]
    assert [x["ranks"] for x in r["best"]] == [{"melody": 2, "samples": 1}, {"melody": 1, "sonic": 2}, {"sonic": 3},
                                               {"sonic": 1}, {}]
    assert [x["id"] for x in r["sounds"]] == [7, 10, 5]
    assert {x["id"] for x in r["vibe"]} <= {3, 5, 7, 8, 10}
    # The shipped head holds only the songs with evidence: 3 is above 5 in the fusion but is no likely cover or sample,
    # so it is placed for listeners.
    svc.best_head_evidence_only = api.BEST_HEAD_EVIDENCE_ONLY
    assert [x["id"] for x in lists()["best"]] == [5, 7, 10, 3, 8]
    svc.best_head_evidence_only = False
    p[10] = 0.01  # the seed artist's songs ignore their listener probability
    assert [x["id"] for x in lists()["best"]] == [3, 5, 7, 10, 8] and [x["id"] for x in lists()["sounds"]] == [7, 10, 5]
    assert 9 in [x["id"] for x in lists(lang_mode="all")["best"]]
    assert [x["id"] for x in lists(scene=False)["best"]] == [3, 5]  # no scene: the plain fusion, no ranker
    # The shipped standout rule: 5's melody score does not stand out in a two-song list, so it no longer extends the
    # head and is placed like the other candidates.
    svc.best_head_standout = api.BEST_HEAD_STANDOUT
    assert [x["id"] for x in lists()["best"]] == [3, 10, 7, 5, 8]
    # Every shown song carries its sound match: its sonic score against the seed on the calibrated 0..100 scale.
    son = res["listener"]["son"]
    for name in ("best", "vibe", "sounds"):
        assert [x["match"] for x in r[name]] == [api.sound_match(son[x["id"]]) for x in r[name]]
    assert r["sounds"][1]["match"] > r["sounds"][0]["match"]  # 10 (0.5) sounds more alike than 7 (0.44)
    svc.best_head_bare = 0  # no evidence, no head: Best is the listener order from its first place
    assert [x["id"] for x in lists()["best"]][0] != 3
    svc.best_head_bare = 1
    del res["listener"]
    assert [x["id"] for x in lists()["best"]][:2] == [3, 5] and 8 not in [x["id"] for x in lists()["best"]]


def test_listener_best_items_say_whether_audio_or_listeners_placed_them(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0, best_head_bare=1,
                      best_head_evidence_only=False,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                        "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}}

    def lists(**kw):
        return svc._view(res, k=10, dedupe=True, cached=False, **kw)["results"]

    r = lists()
    # The audio head (3, 5) is audio; the rest, the scene-only song 8 without channel ranks included, is placed by
    # the listener blend.
    assert [(x["id"], x["basis"]) for x in r["best"]] == [
        (3, "audio"), (5, "audio"), (7, "listeners"), (10, "listeners"), (8, "listeners")]
    assert r["best"][-1]["ranks"] == {}
    assert all("basis" not in x for name in ("vibe", "sounds") for x in r[name])
    svc.best_head_evidence_only = api.BEST_HEAD_EVIDENCE_ONLY  # 3 has no evidence: it leaves the head
    assert [(x["id"], x["basis"]) for x in lists()["best"]] == [
        (5, "audio"), (7, "listeners"), (10, "listeners"), (3, "listeners"), (8, "listeners")]
    # Without the listener ranker, scene=0 or not, Best is audio only and says nothing.
    assert all("basis" not in x for x in lists(scene=False)["best"])
    del res["listener"]
    assert lists()["best"] and all("basis" not in x for x in lists()["best"])


def test_main_list_is_the_audio_head_then_sound_and_listener_picks_get_their_own_list(tmp_path):
    # As above, with the shipped evidence-only head: 5's melody score is cover evidence (best_head_standout=0). Daft
    # Punk (10) is the seed's artist, Third has a sonic song (7) and a scene song (8), and Fifth's song (9) is German.
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    son = {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99}, "son": son, "scene": [8, 9]}}

    def lists(**kw):
        return svc._view(res, k=10, dedupe=True, cached=False, **kw)["results"]

    def ids(r, name):
        return [x["id"] for x in r[name]]

    r = lists()
    before = {name: r[name] for name in ("best", "vibe", "sounds")}
    # Main: the cover (5), then Sounds like's order without it, one song per artist.
    assert ids(r, "sounds") == [7, 10, 5]
    assert [(x["id"], x["basis"]) for x in r["main"]] == [(5, "audio"), (7, "sound"), (10, "sound")]
    assert r["main"][0]["ranks"] == {"melody": 1, "sonic": 2} and r["main"][1]["bpm"] == 120.0
    assert [x["score"] for x in r["main"]] == [round(1.0 / (api.FUSE_K + i), 5) for i in (1, 2, 3)]
    assert [x["match"] for x in r["main"]] == [api.sound_match(son[i]) for i in (5, 7, 10)]
    # Listeners also play: other artists' songs by the listener blend, one per artist (Third's 7, not 8), never the
    # seed artist's own (10); the German song only with every language.
    assert [(x["id"], x["basis"]) for x in r["listeners"]] == [(7, "listeners"), (5, "listeners"), (3, "listeners")]
    assert r["listeners"][-1]["ranks"] == {"melody": 2, "samples": 1}
    assert 9 in ids(lists(lang_mode="all"), "listeners")
    # Sound alone after the head; the main and listener options leave the other lists alone.
    svc.main_listener_weight, svc.listeners_sound_weight = 0.0, 5.0
    r = lists()
    assert ids(r, "main") == [5, 10, 7] and {name: r[name] for name in before} == before
    # The "all" pool adds Best's other candidates that sound alike enough: Third's scene song 8 at match 83, not
    # Some Choir's 3 (match 6).
    son[8] = 0.46
    assert api.sound_match(son[8]) == 83 and api.sound_match(son[3]) == 6
    svc.main_pool = "all"
    assert ids(lists(), "main") == [5, 10, 8]
    svc.main_match_floor = 90
    assert ids(lists(), "main") == [5, 10, 7]
    svc.main_pool, svc.main_match_floor = api.MAIN_POOL, api.MAIN_MATCH_FLOOR
    svc.main_listener_weight = api.MAIN_LISTENER_WEIGHT
    # Fixed scales instead of per-seed z-scores: with a small sound scale the 0.06 sound gap outweighs the ranker's
    # preference for 7; with equal scales the ranker decides, as the z-scores did.
    svc.main_scale = (0.01, 10.0)
    assert ids(lists(), "main") == [5, 10, 7]
    svc.main_scale = (1.0, 1.0)
    assert ids(lists(), "main") == [5, 7, 10]
    svc.main_scale = None
    # With the shipped standout rule 5 is no likely cover: no evidence, so no head, unlike Best's bare head (3).
    svc.best_head_standout = api.BEST_HEAD_STANDOUT
    r = lists()
    assert ids(r, "best")[0] == 3 and ids(r, "main") == ids(r, "sounds") == [7, 10, 5]
    svc.main_head_bare, svc.main_head_standout = 1, 0.0  # Best's rule alone: main gets the bare head (3) too
    assert [(x["id"], x["basis"]) for x in lists()["main"]][:2] == [(3, "audio"), (7, "sound")]
    # The shipped stricter head drops it: 3 is a weak match (6) without a standout z-score.
    svc.main_head_standout = api.MAIN_HEAD_STANDOUT
    r = lists()
    assert api.sound_match(son[3]) < api.MAIN_HEAD_MATCH and ids(r, "main") == ids(r, "sounds") == [7, 10, 5]
    svc.main_head_bare = api.MAIN_HEAD_BARE
    # Without listener data: the head, then Sounds like's order, and no Listeners also play list.
    r = lists(scene=False)
    assert "listeners" not in r and ids(r, "main") == ids(r, "sounds") == [10, 5, 7]
    del res["listener"]
    r = lists()
    assert "listeners" not in r and ids(r, "main") == ids(r, "sounds")
    with pytest.raises(ValueError):
        api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, main_pool="every")
    with pytest.raises(ValueError):
        api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, main_scale=(0.0, 1.0))


@pytest.mark.parametrize("listener_data", [True, False])
def test_blend_main_pool_changes_main_alone(tmp_path, listener_data):
    # The setup of the main-list test, plus the blended catalog ranking (each row with its exact sonic score): Fifth's
    # German 9, the seed's own releases 2 and 4, Some Choir's version 3 of the seed's song, Third's 8 and 7, Daft
    # Punk's 10, and two songs no other list holds: Other Artist's 6 (as 5: "Different Song") and Sixth's 11.
    meta = LISTENER_META | {11: ("Sixth", "Sechs")}
    engine = FakeEngine()
    engine.blend = None

    def service(**kw):
        return api.AnySong(engine, FakeDeezer(tmp_path), meta, scene=_listener_scene_table(), copy_score=None,
                           ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                           languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0,
                           tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)), **kw)

    with pytest.raises(ValueError, match="needs an engine with a blend"):
        service(main_pool="blend")
    son = {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "blend": [(9, 0.43), (2, 0.6), (11, 0.3), (3, 0.2), (8, 0.40), (6, 0.41), (7, 0.44), (4, 0.6), (10, 0.5)],
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0}}
    if listener_data:
        res["listener"] = {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99}, "son": son, "scene": [8, 9]}
    plain = service()._view(res, k=10, dedupe=True, cached=False)
    assert plain["results"]["main"][0]["id"] == 5 and "overall" in plain["results"]["main"][0]
    engine.blend = object()  # only its presence matters to the views
    svc = service(main_pool="blend")
    # The blended body keeps only songs whose sound match reaches main_match_floor (the head's 5 is not asked): at
    # the default 50, Third's 7 (0.44) and Daft Punk's 10 (0.5) stay; 11 (0.3), 3 (0.2) and Third's 8 (0.40) go.
    floored = svc._view(res, k=10, dedupe=True, cached=False)
    assert svc.main_match_floor == api.MAIN_MATCH_FLOOR == 50
    assert api.sound_match(0.40) < 50 <= api.sound_match(0.44) and api.sound_match(0.3) < api.sound_match(0.40)
    assert [x["id"] for x in floored["results"]["main"]] == [5, 7, 10]
    assert {name: items for name, items in floored["results"].items() if name != "main"} == \
        {name: items for name, items in plain["results"].items() if name != "main"}
    svc.main_match_floor = api.sound_match(0.40)
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["main"]] == [5, 8, 10]
    svc.main_match_floor = 0
    got = svc._view(res, k=10, dedupe=True, cached=False)
    # Every other list and the query are as without the blended main.
    assert {name: items for name, items in got["results"].items() if name != "main"} == \
        {name: items for name, items in plain["results"].items() if name != "main"}
    assert got["query"] == plain["query"] and ("listeners" in got["results"]) == listener_data
    # Main: the same head (5, the cover), then the blended order after the lists' filters: no German 9, no release of
    # the seed's own song (2, 4), one song per artist (8 before 7 for Third; 6 is the head's song again).
    main = got["results"]["main"]
    assert [(x["id"], x["basis"]) for x in main] == [(5, "audio"), (11, "sound"), (3, "sound"), (8, "sound"),
                                                     (10, "sound")]
    assert [x["score"] for x in main] == [round(1.0 / (api.FUSE_K + i), 5) for i in range(1, 6)]
    assert main[0]["ranks"] == {"melody": 1, "sonic": 2} and main[1]["ranks"] == {} and main[3]["bpm"] == 121.0
    # ``match`` is the sound match on every song (from the blended row's exact score where no list scored the song),
    # and there is no ``overall``.
    assert all("overall" not in x for x in main)
    assert [x["match"] for x in main] == [api.sound_match(s) for s in (0.45, 0.3, 0.2, 0.40, 0.5)]
    # Every language: the German song leads the body. Without dedupe the seed's other releases stay, as elsewhere.
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False, lang_mode="all")["results"]["main"]] == \
        [5, 9, 11, 3, 8, 10]
    assert [x["id"] for x in svc._view(res, k=3, dedupe=False, cached=False)["results"]["main"]] == [5, 2, 11]
    # Versions of the seed's song: one the channel lists dropped is dropped here too, and versions only the blended
    # ranking holds fill what is left of max_versions.
    svc.max_versions = 0
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["main"]] == [5, 11, 8, 10]
    svc.max_versions = 1
    res["blend"] = [(12, 0.3), (3, 0.2), (11, 0.3)]
    svc.meta = meta | {12: ("Choir Two", "One More Time")}
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["main"]] == [5, 3, 11]
    # Without listener data or scene (``scene=0``): the same head and body. Without a blended ranking for the seed:
    # the head alone.
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False, scene=False)["results"]["main"]] == \
        [5, 3, 11]
    del res["blend"]
    for scene in (True, False):
        r = svc._view(res, k=10, dedupe=True, cached=False, scene=scene)["results"]["main"]
        assert [x["id"] for x in r] == [5] and "overall" not in r[0]


def test_blended_ranking_is_kept_out_of_the_channel_lists(tmp_path):
    class BlendEngine(FakeEngine):
        class blend:
            @staticmethod
            def info():
                return {"songs": 7, "graph": 3, "weights": [2.0, 1.0]}

        def _ranked(self, exclude):
            raw, t = super()._ranked(exclude)
            return raw | {"blend": [(7, 0.5), (5, 0.7)]}, t | {"search_blend": 2.0}

    svc = api.AnySong(BlendEngine(), FakeDeezer(tmp_path), META, main_pool="blend")
    plain = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META)
    r, want = svc.similar(1, k=10), plain.similar(1, k=10)
    assert set(r["results"]) == set(want["results"]) | {"main"}  # no sonic channel here: main is the blend alone
    assert {name: r["results"][name] for name in want["results"]} == want["results"]
    assert r["timings_ms"]["search_blend"] == 2.0
    main = r["results"]["main"]
    assert [(x["id"], x["basis"], x["match"]) for x in main] == [(7, "sound", api.sound_match(0.5)),
                                                                 (5, "sound", api.sound_match(0.7))]
    assert svc.health()["blend"] == {"songs": 7, "graph": 3, "weights": [2.0, 1.0], "main": True}
    assert plain.health()["blend"] is None
    live = svc.similar(99, k=10)  # a live seed takes the same path
    assert "blend" not in live["results"] and "main" in live["results"]


@pytest.mark.parametrize("listener_data", [True, False])
def test_main_only_language_guess_gates_main_alone(tmp_path, listener_data):
    # The seed (1) has no language of its own or by its artist; the table guesses English. Third's sonic song 7 and
    # Fifth's scene song 9 are German.
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({7: "de", 9: "de"}, guesses={1: "en"}), best_head_standout=0.0,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                        "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}}
    if not listener_data:
        del res["listener"]

    def view(mode, **kw):
        svc.language_guess = mode
        return svc._view(res, k=10, dedupe=True, cached=False, **kw)

    def without_main(r):
        return {name: items for name, items in r["results"].items() if name != "main"}

    on, off, main_only = view(True), view(False), view("main")
    assert 7 in [x["id"] for x in off["results"]["main"]] and 7 not in [x["id"] for x in on["results"]["main"]]
    # Main exactly as with the guess on; every other list and the query as with it off, plus the guess's name.
    assert main_only["results"]["main"] == on["results"]["main"]
    assert without_main(main_only) == without_main(off) != without_main(on)
    assert main_only["query"] == off["query"] | {"main_language_guess": "en"}
    assert on["query"]["language_guessed"] is True and off["query"]["language"] == "unknown"
    # Every language: nothing gated, as with the guess off; the query still names the guess.
    every, every_off = view("main", lang_mode="all"), view(False, lang_mode="all")
    assert every["results"] == every_off["results"]
    assert every["query"] == every_off["query"] | {"main_language_guess": "en"}
    # A seed with a language of its own takes no guess: the mode changes nothing.
    svc.languages = FakeLanguages({1: "en", 7: "de", 9: "de"}, guesses={1: "fr"})
    assert view("main") == view(True) == view(False) and "main_language_guess" not in view("main")["query"]
    with pytest.raises(ValueError):
        api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, language_guess="listeners")


def test_main_head_can_ask_low_match_songs_to_stand_out_more(tmp_path):
    # The setup above: 5 is cover evidence (melody score -1.0) with standout z 1.0 in the two-song melody list.
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                        "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}}

    def lists():
        return svc._view(res, k=10, dedupe=True, cached=False)["results"]

    def main(r):
        return [(x["id"], x["basis"]) for x in r["main"]]

    assert api.sound_match(0.45) >= 50
    svc.main_head_standout, svc.main_head_match = 0.0, 101  # off: Best's rule alone
    r = lists()
    others = {name: r[name] for name in ("best", "vibe", "sounds", "listeners")}
    assert main(r) == [(5, "audio"), (7, "sound"), (10, "sound")]
    # A head song whose match is below main_head_match (101: every song) needs z >= main_head_standout: 5 is then
    # placed like the other sound picks, and the other lists stay as they were.
    svc.main_head_standout = 1.5
    r = lists()
    assert main(r) == [(7, "sound"), (10, "sound"), (5, "sound")]
    assert {name: r[name] for name in others} == others
    svc.main_head_match = 50  # 5 sounds alike: Best's rule is enough
    assert main(lists()) == [(5, "audio"), (7, "sound"), (10, "sound")]
    svc.main_head_match = 101
    del res["listener"]  # the same without listener data: no head, so main is Sounds like
    r = lists()
    assert [x["id"] for x in r["main"]] == [x["id"] for x in r["sounds"]] and r["main"][0]["basis"] == "sound"
    # The shipped rule (z 3 unless the match is at least 20) keeps 5, which sounds alike although its z is only 1.0.
    svc.main_head_standout, svc.main_head_match = api.MAIN_HEAD_STANDOUT, api.MAIN_HEAD_MATCH
    assert api.sound_match(0.45) >= api.MAIN_HEAD_MATCH and api.MAIN_HEAD_STANDOUT > 1.0
    assert lists()["main"][0]["id"] == 5 and lists()["main"][0]["basis"] == "audio"


def test_overall_match_follows_each_list_and_is_left_out_without_a_scale(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                      copy_score=None, ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                      languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0,
                      tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "listener": {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                        "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}}

    def lists():
        return svc._view(res, k=10, dedupe=True, cached=False)["results"]

    r = lists()
    assert svc.main_overall == api.MAIN_OVERALL and svc.listeners_overall == api.LISTENERS_OVERALL
    for name in ("main", "listeners"):
        values = [x["overall"] for x in r[name]]
        assert len(values) == len(r[name]) >= 3 and values == sorted(values, reverse=True)
        assert all(isinstance(v, int) and 0 <= v <= 100 for v in values)
    assert not any("overall" in x for name in ("best", "vibe", "sounds") for x in r[name])
    # Listeners also play's first song, 7, is the most likely listener link (p 0.9) and sounds alike: its blend lands
    # in the upper half of the songs that list shows for typical seeds.
    assert r["listeners"][0]["id"] == 7 and r["listeners"][0]["overall"] >= 50
    # Without the scales: the same lists, without the field.
    svc.main_overall = svc.listeners_overall = None
    assert {name: [{key: v for key, v in x.items() if key != "overall"} for x in items]
            for name, items in r.items()} == lists()
    # Without listener data main follows sound alone, so its overall match is its sound match, never rising.
    svc.main_overall = api.MAIN_OVERALL
    del res["listener"]
    main = lists()["main"]
    head = sum(x["basis"] == "audio" for x in main)
    assert [x["overall"] for x in main] == api.overall_match([x["match"] for x in main], head)


class SonicEngine(FakeEngine):
    def __init__(self):
        super().__init__(ids=tuple(range(1, 11)))
        self.indexes["sonic"] = FakeIndex(range(1, 11))
        self.scored = []

    def score_tracks(self, channel, track_ids, windows=None, query_track=None):
        tids = sorted(int(t) for t in track_ids)
        self.scored.append((channel, tids, query_track))
        return {t: 0.3 + t / 100 for t in tids if t in self.indexes[channel].pos}


def test_listener_inputs_add_scene_songs_once_per_seed(tmp_path):
    engine = SonicEngine()
    svc = api.AnySong(engine, FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(), copy_score=None,
                      ranker=_stump("fwd", -1.0, 1.0))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "artist_id": 100},
           "raw": {"melody": [(5, -1.0)], "sonic": [(7, 0.44)]}, "related": [], "vibe": None}
    timings = {}
    out = svc._listener(res, None, timings)
    # Pool songs without a sound score, then the neighbours' songs (Third: 7, 8; Fifth: 9), from the stored windows.
    assert engine.scored == [("sonic", [5, 7], 1), ("sonic", [7, 8, 9], 1)]
    assert out["scene"] == [7, 8, 9] and set(out["p"]) == {5, 7, 8, 9} and out["son"][9] == pytest.approx(0.39)
    assert out["p"][7] > out["p"][5]  # Daft Punk's related list names Third, not Other Artist
    assert "listener" in timings
    assert svc._listener({**res, "query": {"id": 1, "artist": "Daft Punk"}}, None, {}) is None  # no artist id

    r = svc.similar(1, k=10)
    assert {8, 9} <= {x["id"] for x in r["results"]["best"]}
    assert next(x for x in r["results"]["best"] if x["id"] == 9)["ranks"] == {}
    assert svc.health()["ranker"] == "stump"
    assert api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, ranker=_stump("fwd", 0, 1)).ranker is None


def test_sonic_plus_blend_main_pool_adds_blended_songs_to_the_listener_order(tmp_path):
    # Sonic list: Daft Punk's 10, Other Artist's 5, Third's 7. Blended ranking: Sixth's 11 and Some Choir's 3 (in no
    # sonic list), Third's 7, and Seventh's 12, whose sound match is under the floor.
    meta = LISTENER_META | {11: ("Sixth", "Sechs"), 12: ("Seventh", "Sieben")}
    engine = SonicEngine()
    engine.blend = object()

    def service(**kw):
        return api.AnySong(engine, FakeDeezer(tmp_path), meta, scene=_listener_scene_table(), copy_score=None,
                           ranker=_stump("fwd", -1.0, 1.0), scene_params=SceneParams(head_min=1),
                           tempo=TempoTable(np.array([5]), np.array([120], np.float32)),
                           best_head_standout=0.0, main_scale=(0.1, 1.0), **kw)

    raw = {"melody": [(5, -1.0)], "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]}
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": raw, "blend": [(11, 0.47), (7, 0.44), (12, 0.2), (3, 0.46)],
           "blendz": {11: 4.0, 7: 3.0, 12: 2.5, 3: 2.0, 10: 1.0, 5: 0.5}, "related": [], "timings_ms": {},
           "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44}, "bpm": None}}
    plain, svc = service(), service(main_pool="sonic+blend")
    assert svc.main_blend_weight == 0.0
    # The ranker scores the blended ranking's songs too, with the sound scores that came with them (no new search).
    base = plain._listener(res, None, {})
    scored = list(engine.scored)
    engine.scored.clear()
    data = svc._listener(res, None, {})
    assert engine.scored == scored and data["scene"] == base["scene"]
    assert set(data["p"]) == set(base["p"]) | {3, 11, 12} and {tid: data["p"][tid] for tid in base["p"]} == base["p"]
    assert data["son"][11] == 0.47 and data["son"][3] == 0.46

    def lists(service_, listener_data):
        return service_._view(res | {"listener": listener_data}, k=10, dedupe=True, cached=False)["results"]

    def body(r):
        return [x["id"] for x in r["main"] if x["basis"] == "sound"]

    want, got = lists(plain, base), lists(svc, data)
    # Weight 0: the blended songs join the pool with their own logits, the sonic songs keep their order, and the
    # song under the match floor stays out; every other list is unchanged and ``overall`` is there.
    assert set(body(got)) == set(body(want)) | {11, 3} and 12 not in body(got)
    assert [tid for tid in body(got) if tid in body(want)] == body(want)
    assert {name: items for name, items in got.items() if name != "main"} == \
        {name: items for name, items in want.items() if name != "main"}
    assert all("overall" in x and "match" in x for x in got["main"])
    assert next(x for x in got["main"] if x["id"] == 11)["ranks"] == {}
    # A song without a listener probability gets the pool's median logit.
    without = lists(svc, data | {"p": {tid: p for tid, p in data["p"].items() if tid != 11}})
    assert 11 in body(without)
    # The blended score moves its best songs up: 11 (4.0) first, then 7 (3.0) before 3 (2.0) and 10 (1.0).
    svc.main_blend_weight = 100.0
    moved = lists(svc, data)
    assert body(moved)[:4] == [11, 7, 3, 10] and body(moved) != body(got)
    assert {name: items for name, items in moved.items() if name != "main"} == \
        {name: items for name, items in want.items() if name != "main"}
    # Without listener data it is the sonic main.
    no_data = {k: v for k, v in res.items()}
    assert svc._view(no_data, k=10, dedupe=True, cached=False)["results"]["main"] == \
        plain._view(no_data, k=10, dedupe=True, cached=False)["results"]["main"]
    with pytest.raises(ValueError, match="needs an engine with a blend"):
        api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, main_pool="sonic+blend")


class LangEngine(SonicEngine):
    """A catalog ranked by one fixed score per song in every channel, ``fetch`` songs a list; the blended ranking
    (``blend=True``) is the same songs worst first. ``within`` (channel -> track ids, from ``FakeRows``) adds the same
    lists among those songs alone, as ``serve.Engine`` does for row masks."""

    def __init__(self, scores, fetch=5, blend=False):
        FakeEngine.__init__(self, ids=tuple(scores))
        self.indexes["sonic"] = FakeIndex(scores)
        self.catalog, self.fetch, self.scored, self.within = dict(scores), fetch, [], []
        self.blend = object() if blend else None

    def _lists(self, exclude, inside=None):
        rows = sorted(((t, s) for t, s in self.catalog.items() if t not in exclude and (inside is None or t in inside)),
                      key=lambda row: -row[1])
        lists = {channel: rows[:self.fetch] for channel in self.indexes}
        return lists | ({"blend": rows[::-1][:self.fetch]} if self.blend is not None else {})

    def _search(self, exclude, within):
        self.within.append(within)
        raw = self._lists(exclude)
        if self.blend is not None:
            raw["blendz"] = [(t, -s) for t, s in self.catalog.items()]
        if within is not None:
            raw["within"] = self._lists(exclude, within["sonic"])
        return raw, {"search_sonic": 1.0} | ({"search_lang": 0.5} if within is not None else {})

    def search_stored(self, tid, k, allow=None, within=None):
        return self._search({tid}, within)

    def search_windows(self, wins, k, exclude=(), allow=None, within=None):
        return self._search(set(exclude), within)

    def score_tracks(self, channel, track_ids, windows=None, query_track=None):
        self.scored.append(sorted(int(t) for t in track_ids))
        return {int(t): self.catalog[int(t)] for t in track_ids if int(t) in self.catalog}


class FakeRows:
    """``languages.LanguageRows`` over track ids instead of row masks: each catalog song's gate language."""

    def __init__(self, languages, meta, ids):
        self.language = {}
        for tid in ids:
            own = languages.language(tid)
            self.language[tid] = own if own != "unknown" else languages.artist_language(meta.get(tid, ("",))[0])

    def masks(self, language):
        if language == "unknown" or language not in self.language.values():
            return None
        inside = {tid for tid, lang in self.language.items() if lang in (language, "unknown")}
        return {"melody": inside, "samples": inside, "sonic": inside}

    def pool(self, language):
        return len(self.masks(language)["sonic"])


# A Russian seed (1) in a mostly English catalog: five English songs sound closest, then a French one (14), a song of
# unknown language (7), five Russian ones (8-12) and an unlabelled song by the seed's artist (13).
RU_META = {1: ("Kino", "Zvezda"), 2: ("En A", "Two"), 3: ("En B", "Three"), 4: ("En C", "Four"), 5: ("En D", "Five"),
           6: ("En E", "Six"), 7: ("Mystery", "Hum"), 8: ("Ru A", "Vosem"), 9: ("Ru B", "Devyat"),
           10: ("Ru C", "Desyat"), 11: ("Ru D", "Odinnadtsat"), 12: ("Ru E", "Dvenadtsat"), 13: ("Kino", "Gruppa"),
           14: ("Fr A", "Chanson")}
RU_SCORES = {1: 0.9, 2: 0.50, 3: 0.49, 4: 0.48, 5: 0.47, 6: 0.46, 14: 0.45, 7: 0.40, 8: 0.39, 9: 0.38, 10: 0.37,
             11: 0.36, 12: 0.35, 13: 0.30}
RU_LABELS = {1: "ru", 2: "en", 3: "en", 4: "en", 5: "en", 6: "en", 8: "ru", 9: "ru", 10: "ru", 11: "ru", 12: "ru",
             14: "fr"}
RU_POOL = {1, 7, 8, 9, 10, 11, 12, 13}


def _ru_services(tmp_path, languages=None, scores=RU_SCORES, fetch=5, blend=False, **kw):
    """The same service with the in-language lists and without them (the gate filters the catalog's lists)."""
    languages = languages or FakeLanguages(RU_LABELS, {"kino": "ru"})
    out = []
    for rows in (FakeRows(languages, RU_META, scores), None):
        out.append(api.AnySong(LangEngine(scores, fetch, blend), FakeDeezer(tmp_path), RU_META, languages=languages,
                               language_rows=rows, **kw))
    return out


def _ids(response, name):
    return [x["id"] for x in response["results"].get(name, ())]


def test_rare_language_seed_gets_full_same_language_lists(tmp_path):
    svc, plain = _ru_services(tmp_path)
    r, before = svc.similar(1, k=5), plain.similar(1, k=5)
    # The catalog's lists hold English songs alone, so the gate used to leave nothing to show.
    assert _ids(before, "sonic") == [2, 3, 4, 5, 6] and not {"best", "sounds", "main"} & set(before["results"])
    assert "language_pool" not in before["query"] and plain.engine.within == [None]
    # Now each list has k songs of the seed's language (or of unknown language), best sounding first.
    for name in ("best", "sounds", "main"):
        assert _ids(r, name) == [7, 8, 9, 10, 11], name
    assert r["query"] == before["query"] | {"language_pool": len(RU_POOL)} and r["query"]["hidden"] == 5
    assert r["timings_ms"]["search_lang"] == 0.5 and svc.engine.within == [svc.language_rows.masks("ru")]
    assert all(x["match"] == api.sound_match(RU_SCORES[x["id"]]) for x in r["results"]["main"])
    # The channel lists stay the catalog's, and every language shows what it did.
    for name in ("melody", "samples", "sonic"):
        assert r["results"][name] == before["results"][name]
    every, every_before = svc.similar(1, k=5, lang_mode="all"), plain.similar(1, k=5, lang_mode="all")
    assert every["results"] == every_before["results"] and every["query"] == every_before["query"]
    assert _ids(every, "sounds") == [2, 3, 4, 5, 6] and len(svc.engine.within) == 1  # one search serves both modes
    # A seed of unknown language is searched and answered as before.
    unknown, unknown_before = svc.similar(7, k=5), plain.similar(7, k=5)
    assert svc.engine.within[-1] is None and "raw_lang" not in svc.results.get(7)
    assert unknown["results"] == unknown_before["results"] and unknown["query"] == unknown_before["query"]
    assert unknown["query"]["language"] == "unknown" and "search_lang" not in unknown["timings_ms"]
    # A live seed by an artist of that language takes the same path.
    svc.deezer.tracks[98] = {"id": 98, "title": "Novaya", "artist": {"name": "Kino"}, "album": {}, "preview": "u"}
    live = svc.similar(98, k=5)
    assert live["query"]["language"] == "ru" and live["query"]["language_pool"] == len(RU_POOL)
    assert _ids(live, "sounds") == [1, 7, 8, 9, 10]  # song 1 is the artist's catalog song here, not the seed
    assert svc.health()["language_search"] and not plain.health()["language_search"]


def test_in_language_lists_keep_every_song_the_gate_left(tmp_path):
    # Eight songs a list: the catalog's lists hold two songs the gate keeps (7 and 8).
    svc, plain = _ru_services(tmp_path, fetch=8)
    r, before = svc.similar(1, k=10), plain.similar(1, k=10)
    for name in ("best", "sounds", "main"):
        assert _ids(before, name) == [7, 8], name
        assert _ids(r, name)[:2] == [7, 8] and set(_ids(r, name)) == RU_POOL - {1}, name
    # A table that changed since the search (another gate language) falls back to filtering the catalog's lists.
    svc.languages = FakeLanguages(RU_LABELS | {1: "fr"})
    assert _ids(svc.similar(1, k=10), "sounds") == [14, 7] and "language_pool" not in svc.similar(1, k=10)["query"]


def test_guessed_language_main_comes_from_the_in_language_lists(tmp_path):
    # No label for the seed or its artist; the table guesses Russian, which gates main alone.
    languages = FakeLanguages({tid: lang for tid, lang in RU_LABELS.items() if tid != 1}, guesses={1: "ru"})
    svc, plain = _ru_services(tmp_path, languages)
    r, before = svc.similar(1, k=5), plain.similar(1, k=5)
    assert "main" not in before["results"] and _ids(r, "main") == [7, 8, 9, 10, 11]
    assert r["query"] == before["query"] | {"language_pool": len(RU_POOL)}
    assert r["query"]["language"] == "unknown" and r["query"]["main_language_guess"] == "ru"
    # Every other list is as before: not gated.
    assert {name: items for name, items in r["results"].items() if name != "main"} == before["results"]
    assert _ids(r, "sounds") == [2, 3, 4, 5, 6]
    every = svc.similar(1, k=5, lang_mode="all")
    assert every["results"] == plain.similar(1, k=5, lang_mode="all")["results"]
    assert "language_pool" not in every["query"]
    # The guess gating every list (``language_guess`` True) reads them all from the in-language lists.
    svc.language_guess = True
    assert _ids(svc.similar(1, k=5), "sounds") == [7, 8, 9, 10, 11]
    # Without the guess the seed has no gate language, and nothing is searched in a language.
    off, off_plain = _ru_services(tmp_path, languages, language_guess=False)
    assert off.similar(1, k=5)["results"] == off_plain.similar(1, k=5)["results"] and off.engine.within == [None]


def test_listener_ranker_scores_the_in_language_candidates(tmp_path):
    # Kino (100) names Ru A (300) as related; the other artists have no scene data.
    artists = {1: 100, 13: 100, 8: 300} | {tid: 400 + tid for tid in RU_META if tid not in (1, 13, 8)}
    scene = build_scene(artists, {100: [300], 300: [100]}, {100: ["RU"], 300: ["RU"]}, {})
    svc, plain = _ru_services(tmp_path, scene=scene, ranker=_stump("fwd", -1.0, 1.0))
    r, before = svc.similar(1, k=5), plain.similar(1, k=5)
    data = svc.results.get(1)["listener"]
    # Every song of the catalog's lists and of the in-language ones has a listener probability and a sound score.
    assert {2, 3, 4, 5, 6} | {7, 8, 9, 10, 11} <= set(data["p"]) and data["son"][11] == RU_SCORES[11]
    assert data["p"][8] > data["p"][9] == data["p"][2]  # the related artist's song; the feature rows are per song
    assert {tid: p for tid, p in data["p"].items() if tid in plain.results.get(1)["listener"]["p"]} == \
        plain.results.get(1)["listener"]["p"]
    # Before, only the scene candidates in the seed's language were left (8, and the seed artist's 13 for main).
    assert set(_ids(before, "best")) <= {8, 13} and "sounds" not in before["results"]
    for name in ("best", "sounds", "main"):
        assert len(_ids(r, name)) == 5 and set(_ids(r, name)) <= RU_POOL - {1}, name
    assert _ids(r, "main")[0] == 8 and _ids(r, "listeners")[0] == 8  # listeners place the related artist's song first
    assert set(_ids(r, "listeners")) <= RU_POOL - {1, 13} and len(_ids(r, "listeners")) == 5
    assert all("overall" in x and "match" in x for x in r["results"]["main"])
    every = svc.similar(1, k=5, lang_mode="all")
    assert every["results"] == plain.similar(1, k=5, lang_mode="all")["results"]


def test_blended_main_is_filled_from_the_in_language_sonic_list(tmp_path):
    # Three Russian songs sound alike enough for the match floor (8, 9, 10); the blended ranking (worst sound first)
    # of the seed's language holds one of them.
    scores = RU_SCORES | {2: 0.60, 3: 0.59, 4: 0.58, 5: 0.57, 6: 0.56, 14: 0.50, 8: 0.46, 9: 0.45, 10: 0.44}
    assert api.sound_match(0.44) >= api.MAIN_MATCH_FLOOR > api.sound_match(0.40)
    svc, plain = _ru_services(tmp_path, scores=scores, blend=True, main_pool="blend")
    r, before = svc.similar(1, k=5), plain.similar(1, k=5)
    assert svc.results.get(1)["blend_lang"] == [(13, 0.30), (12, 0.35), (11, 0.36), (7, 0.40), (10, 0.44)]
    assert _ids(before, "main") == [10]  # the catalog's blended ranking holds it; the floor leaves nothing else
    # The blended song over the floor, then the in-language sonic list's other songs in its order.
    assert _ids(r, "main") == [10, 8, 9, 7, 11] and all("overall" not in x for x in r["results"]["main"])
    assert [x["match"] for x in r["results"]["main"]] == [api.sound_match(scores[t]) for t in (10, 8, 9, 7, 11)]
    # A floor that every blended song passes: the blended order, and the sonic list's songs only after it.
    svc.main_match_floor = 0
    assert _ids(svc.similar(1, k=10), "main") == [13, 12, 11, 7, 10, 8, 9]
    # Every language: the catalog's blended ranking alone, as before.
    svc.main_match_floor = api.MAIN_MATCH_FLOOR
    every = svc.similar(1, k=5, lang_mode="all")
    assert every["results"] == plain.similar(1, k=5, lang_mode="all")["results"]
    # The listener order of "sonic+blend" takes the in-language blended songs as candidates too.
    artists = {1: 100, 13: 100, 8: 300} | {tid: 400 + tid for tid in RU_META if tid not in (1, 13, 8)}
    scene = build_scene(artists, {100: [300], 300: [100]}, {100: ["RU"], 300: ["RU"]}, {})
    both, _ = _ru_services(tmp_path, scores=scores, blend=True, main_pool="sonic+blend", scene=scene,
                           ranker=_stump("fwd", -1.0, 1.0), main_match_floor=0)
    main = both.similar(1, k=10)["results"]["main"]
    assert {12, 13} <= set(both.results.get(1)["listener"]["p"])  # in the blended ranking alone
    assert {x["id"] for x in main} == RU_POOL - {1} and all("overall" in x for x in main)


def test_effective_language_rows_follow_the_gate_rule(tmp_path):
    torch = pytest.importorskip("torch")
    from soundalike.anysong.languages import LanguageRows

    # 1, 7 (Artist A) and 15 are English, 9 and 16 French; 11 is unsure by Artist A (English by majority), 12 unsure
    # by Artist B (one labelled song: no majority), 13 unsure without an artist name, 99 not in the table.
    rows = {7: (0, 0.95), 1: (0, 0.96), 9: (1, 0.94), 11: (1, 0.55), 12: (0, 0.6), 13: (0, 0.6), 15: (0, 0.9),
            16: (1, 0.9)}
    path = tmp_path / "languages.npz"
    np.savez(path, ids=np.asarray(list(rows)), vocab=np.asarray(["en", "fr", "de"]),
             top_idx=np.asarray([[c, 1 - c] for c, _ in rows.values()], dtype=np.uint8),
             top_prob=np.asarray([[p, 1 - p] for _, p in rows.values()], dtype=np.float32), meta=np.asarray("{}"))
    names = {1: "Artist A", 7: "Artist A", 11: "ARTIST  a", 9: "Artist B", 12: "Artist B", 15: "C", 16: "D", 99: "E"}
    table = LanguageTable.load(path, artist_names=names)
    ids = np.array([16, 99, 11, 1, 13, 12, 9, 7, 15], dtype=np.int64)
    codes = table.effective_codes(ids, names.get)
    assert codes.dtype == np.int16 and codes.tolist() == [1, -1, 0, 0, -1, -1, 1, 0, 0]
    assert table.effective_codes(ids).tolist() == [1, -1, -1, 0, -1, -1, 1, 0, 0]  # own labels alone
    # The rule the gate applies to each listed song (``AnySong._item_language``).
    svc = api.AnySong(FakeEngine(ids=ids.tolist()), FakeDeezer(tmp_path), {t: (a, "x") for t, a in names.items()},
                      languages=table)
    want = [svc._item_language({"id": int(t), "artist": svc.meta.get(int(t), (None, None))[0]}) for t in ids]
    assert [table.vocab[c] if c >= 0 else "unknown" for c in codes.tolist()] == want

    class Index:
        def __init__(self, ids):
            self.ids, self.id_tensor = ids, torch.as_tensor(ids)

    gate = LanguageRows(table, {"melody": Index(ids), "sonic": Index(ids[::-1].copy())}, names.get)
    masks = gate.masks("en")
    assert masks["melody"].tolist() == [False, True, True, True, True, True, False, True, True]
    assert masks["sonic"].tolist() == masks["melody"].tolist()[::-1] and masks["sonic"].dtype == torch.bool
    assert gate.pool("en") == 7 and gate.pool("fr") == 5 and gate.pool("de") == 3
    assert gate.masks("unknown") is None and gate.masks("xx") is None
    assert int(gate.masks("de")["sonic"].sum()) == 3  # a language without songs: the unknown ones alone


def test_scene_layer_lifts_related_artists_and_can_be_turned_off(tmp_path):
    # copy_score=None: the fake engine scores every row 0.9 on samples, which would read as copies of the seed
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, scene=_scene_table(), copy_score=None,
                      scene_params=SceneParams(pattern=""))  # the audio continuation alone, without slots
    r = svc.similar(1, k=10)
    assert r["query"]["scene"] == "on" and r["query"]["artist_id"] == 100
    assert [x["id"] for x in r["results"]["best"]] == [7, 3, 5]  # audio order is 3, 5, 7
    assert [x["id"] for x in svc.similar(1, k=10, scene=False)["results"]["best"]] == [3, 5, 7]
    assert svc.similar(1, k=10, scene=False)["query"]["scene"] == "off"
    assert svc.deezer.related_calls == []  # the table has Daft Punk's own related list
    assert svc.health()["scene"] == {"tracks": 7, "artists": 7}
    svc.scene_params = SceneParams()  # shipped slots: a three-song audio head stays on top
    assert [x["id"] for x in svc.similar(1, k=10)["results"]["best"]] == [3, 5, 7]


def test_scene_layer_adds_sonic_matches_only_for_the_artist_scene(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, scene=_scene_table(),
                      scene_params=SceneParams(sonic=1.0, pattern=""))
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(3, 0.9), (5, 0.8)], "samples": [(3, 0.5)], "sonic": [(5, 0.7), (7, 0.6)]},
           "related": [], "timings_ms": {}}
    best = svc._view(res, k=10, dedupe=True, cached=False)["results"]["best"]
    assert [x["id"] for x in best] == [3, 5, 7]
    assert best[2]["ranks"] == {"sonic": 2}  # Third's song is only in the sonic list; Other Artist adds nothing
    svc.scene_params = SceneParams(pattern="")  # no sonic term and no scene lane: audio songs only
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["best"]] == [3, 5]
    svc.scene_params = SceneParams()  # shipped: the scene lane admits the sonic-only scene neighbour
    best = svc._view(res, k=10, dedupe=True, cached=False)["results"]["best"]
    assert [x["id"] for x in best] == [3, 5, 7] and best[2]["ranks"] == {"sonic": 2}


def test_unseen_artist_uses_live_related_artists_once_and_fails_open(tmp_path):
    deezer = FakeDeezer(tmp_path)
    deezer.tracks[98] = {"id": 98, "title": "New Song", "artist": {"id": 999, "name": "New Artist"},
                         "album": {}, "duration": 30, "preview": "u"}
    deezer.related[999] = [300, 500]
    svc = api.AnySong(FakeEngine(), deezer, META, scene=_scene_table(), scene_params=SceneParams(pattern=""))
    r = svc.similar(98, k=10)
    assert r["query"]["artist_id"] == 999 and r["query"]["scene"] == "on" and "related" in r["timings_ms"]
    # New Artist's live related list (Third, 500) makes Daft Punk and Third scene neighbours; audio: 2, 3, 5, 7
    assert [x["id"] for x in r["results"]["best"]] == [2, 7, 3, 5]
    assert svc._related_jobs == {}  # the background lookup was consumed
    svc.results = api.LRU(8)
    svc.similar(98, k=10)
    assert deezer.related_calls == [999]  # cached per artist

    down = FakeDeezer(tmp_path)
    down.tracks[98] = deezer.tracks[98]
    svc = api.AnySong(FakeEngine(), down, META, scene=_scene_table())
    svc.known.put(98, down.tracks[98])  # the track lookup succeeds; only the related-artist call fails
    down.fail = True
    r = svc.similar(98, k=10)
    assert r["query"]["scene"] == "unknown_artist" and r["query"]["artist_id"] == 999
    assert [x["id"] for x in r["results"]["best"]] == [2, 3, 5, 7]


def test_unseen_track_is_fetched_embedded_and_excluded(svc, tmp_path):
    r = svc.similar(99, k=10)
    assert r["query"]["source"] == "live" and r["query"]["cover"] == "http://c/99.jpg"
    assert svc.engine.calls == [("embed",), ("windows", (99,), api.FETCH)]
    assert not (tmp_path / "99.mp3").exists()  # scratch preview removed after decoding
    assert [x["id"] for x in r["results"]["melody"]] == [3, 5, 7]  # query is a Daft Punk version too
    assert {"lookup", "fetch", "decode", "embed_clews_dvi", "search_melody", "total"} <= set(r["timings_ms"])
    assert svc.deezer.lookups == 1


def test_search_results_skip_the_track_lookup(svc):
    svc.search("one more time")
    r = svc.similar(99)
    assert r["query"]["source"] == "live" and svc.deezer.lookups == 0 and "lookup" not in r["timings_ms"]


def test_known_tracks_expire(tmp_path):
    now = [0.0]
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, known_ttl=60)
    svc.known.clock = lambda: now[0]
    svc.search("one more time")
    now[0] = 61
    svc.similar(99)
    assert svc.deezer.lookups == 1


def test_keep_previews_option(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, keep_previews=True)
    svc.similar(99)
    assert (tmp_path / "99.mp3").exists()


def test_learn_queue_records_live_songs_once_without_request_details(tmp_path):
    deezer = FakeDeezer(tmp_path)
    deezer.tracks[98] = {"id": 98, "title": "New Song", "artist": {"id": 555, "name": "New Artist"},
                         "album": {}, "preview": "u"}
    queue = api.LearnQueue(tmp_path / "learn" / "queue.jsonl", clock=lambda: 1_794_000_000)
    (tmp_path / "learn").mkdir()
    svc = api.AnySong(FakeEngine(), deezer, META, learn=queue)
    svc.similar(1)  # catalog song: nothing to learn
    svc.similar(98)
    svc.results = api.LRU(16)  # a later request computes the same song again
    svc.similar(98)
    svc.similar(99)
    with pytest.raises(api.ApiError):
        svc.similar(42)  # unknown track: not answered, not queued
    lines = [json.loads(line) for line in (tmp_path / "learn" / "queue.jsonl").read_text().splitlines()]
    assert lines == [{"id": 98, "artist_id": 555, "day": "2026-11-06"}, {"id": 99, "artist_id": None, "day": "2026-11-06"}]


def test_learn_queue_caps_each_day_and_never_fails_a_request(tmp_path):
    now = [1_794_000_000.0]
    queue = api.LearnQueue(tmp_path / "queue.jsonl", per_day=2, clock=lambda: now[0])
    assert [queue.add(t, 1) for t in (1, 2, 3)] == [True, True, False]
    now[0] += 86_400
    assert queue.add(3, 1) and not queue.add(3, 1)
    assert [json.loads(x)["id"] for x in (tmp_path / "queue.jsonl").read_text().splitlines()] == [1, 2, 3]
    broken = api.LearnQueue(tmp_path / "missing-dir" / "queue.jsonl")
    assert broken.add(7, 1) is False
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, learn=broken)
    assert svc.similar(99)["query"]["source"] == "live"


@pytest.mark.parametrize("setup,status", [
    (lambda s: None, 404),  # unknown track id
    (lambda s: s.deezer.tracks.__setitem__(42, {"id": 42, "title": "x", "preview": ""}), 404),
    (lambda s: setattr(s.deezer, "fail", True), 502),
    (lambda s: (s.deezer.tracks.__setitem__(42, {"id": 42, "title": "x", "preview": "u"}),
                setattr(s.deezer, "preview", b"bad")), 422),
])
def test_live_errors(svc, setup, status):
    setup(svc)
    with pytest.raises(api.ApiError) as err:
        svc.similar(42)
    assert err.value.status == status
    assert svc.results.get(42) is None and not svc._flight


def test_busy_when_pending_slots_are_full(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, max_pending=1)
    svc.pending.acquire()
    with pytest.raises(api.ApiError) as err:
        svc.similar(1)
    assert err.value.status == 503
    svc.pending.release()
    assert svc.similar(1)["ok"]


def test_concurrent_requests_for_one_track_compute_once(tmp_path):
    gate = threading.Event()
    svc = api.AnySong(FakeEngine(gate=gate), FakeDeezer(tmp_path), META)
    out = []
    threads = [threading.Thread(target=lambda: out.append(svc.similar(1, k=3))) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(100):
        if svc._flight:
            break
        threading.Event().wait(0.01)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(out) == 4 and len(svc.engine.calls) == 1
    assert sorted(r["cached"] for r in out) == [False, True, True, True]


def test_a_request_that_arrives_as_the_first_one_finishes_does_not_compute_again(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META)
    get, missed = svc.results.get, []

    def miss_then_finish(key):
        if missed:
            return get(key)
        missed.append(key)
        svc.similar(1)  # the other request starts and finishes between this one's cache miss and its turn
        return None

    svc.results.get = miss_then_finish
    assert svc.similar(1)["cached"] and len(svc.engine.calls) == 1
    assert svc.served["cached"] == 1 and not svc._flight


def test_search_cards_flag_catalog_tracks_and_cache(svc):
    r = svc.search("  one   more time ", limit=5)
    assert r["query"] == "one more time"
    assert r["tracks"] == [
        {"id": 99, "title": "One More Time (Live)", "artist": "Daft Punk", "album": "Alive",
         "cover": "http://c/99.jpg", "duration": 30, "has_preview": True, "in_catalog": False},
        {"id": 5, "title": "Different Song", "artist": "Other Artist", "album": "", "cover": "",
         "duration": None, "has_preview": False, "in_catalog": True},
    ]
    svc.search("ONE MORE TIME", limit=5)
    assert svc.deezer.searches == 1


@pytest.mark.parametrize("q", ["", "   ", "x" * 201])
def test_search_rejects_bad_queries(svc, q):
    with pytest.raises(api.ApiError) as err:
        svc.search(q)
    assert err.value.status == 400


def test_search_upstream_failure(svc):
    svc.deezer.fail = True
    with pytest.raises(api.ApiError) as err:
        svc.search("abc")
    assert err.value.status == 502


def _settled(svc):
    for _ in range(200):
        if not svc._prefetching:
            return
        threading.Event().wait(0.01)
    raise AssertionError("prefetch did not finish")


def test_search_fetches_the_previews_a_click_would_need_and_the_click_uses_them(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3)
    svc.search("one more time")
    _settled(svc)
    # 99 is not in the catalog and has a preview; 5 is in the catalog (and has none): nothing to fetch.
    assert (tmp_path / "99.mp3").exists() and not (tmp_path / "5.mp3").exists()
    r = svc.similar(99)
    assert r["query"]["source"] == "live" and svc.deezer.lookups == 0
    assert not (tmp_path / "99.mp3").exists()  # used, so deleted like any scratch preview


def test_prefetch_is_off_by_default_and_skips_songs_already_answered(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META)
    svc.search("one more time")
    assert not (tmp_path / "99.mp3").exists()
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3)
    svc.known.put(99, svc.deezer.tracks[99])
    svc.results.put(99, {})  # the song's lists are in the cache: its preview is not needed
    svc._prefetch([{"id": 99, "has_preview": True}])
    assert not svc._prefetching and not (tmp_path / "99.mp3").exists()


def test_a_preview_nobody_asked_for_is_deleted_but_a_kept_one_is_not(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3)
    svc.search("one more time")
    _settled(svc)
    assert (tmp_path / "99.mp3").exists()
    now[0] += api.AnySong.PREFETCH_KEEP_SECONDS - 1
    svc._reap_prefetched()
    assert (tmp_path / "99.mp3").exists()
    now[0] += 2
    svc._reap_prefetched()
    assert not (tmp_path / "99.mp3").exists() and not svc._prefetched
    kept = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3, keep_previews=True)
    kept.search("one more time")
    _settled(kept)
    now[0] += 10_000
    kept._reap_prefetched()
    assert (tmp_path / "99.mp3").exists()


def test_a_failed_prefetch_leaves_the_click_to_report_the_error(tmp_path):
    deezer = FakeDeezer(tmp_path)
    svc = api.AnySong(FakeEngine(), deezer, META, prefetch_previews=3)
    deezer.fetch_preview = lambda tid, meta=None: (_ for _ in ()).throw(RuntimeError("cdn down"))
    svc.search("one more time")
    _settled(svc)
    assert not svc._prefetched
    with pytest.raises(api.ApiError) as err:
        svc.similar(99)
    assert err.value.status == 502


def test_a_preview_in_use_is_not_reaped(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3)
    svc.search("one more time")
    _settled(svc)
    decode = svc.engine.decode

    def decode_during_a_reap(path):
        now[0] += api.AnySong.PREFETCH_KEEP_SECONDS + 1
        svc._reap_prefetched()
        return decode(path)

    svc.engine.decode = decode_during_a_reap
    assert svc.similar(99)["query"]["source"] == "live"
    assert not (tmp_path / "99.mp3").exists() and not svc._prefetched


def test_a_click_that_overtakes_the_prefetch_leaves_the_song_free_to_be_fetched_ahead_again(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, prefetch_previews=3)
    fetch = svc.deezer.fetch_preview

    def fetch_then_lose_to_a_click(tid, meta=None):
        path = fetch(tid, meta)
        svc.deezer.fetch_preview = fetch
        svc.similar(tid)  # uses the file and deletes it before the prefetch notes that it arrived
        return path

    svc.deezer.fetch_preview = fetch_then_lose_to_a_click
    svc.search("one more time")
    _settled(svc)
    assert not (tmp_path / "99.mp3").exists() and not svc._prefetched
    svc.results = api.LRU(1)  # the answer has left the cache
    svc.search("one more time")
    _settled(svc)
    assert (tmp_path / "99.mp3").exists()


NEW_SONG = {99: {"id": 99, "title": "Brand New Song (Live)", "artist": {"name": "New Artist"},
                 "album": {"title": "Fresh", "cover_medium": "http://c/99.jpg"}, "duration": 30, "preview": "u"}}
ORIGINAL = {99: {"id": 99, "title": "Mutations", "artist": {"name": "Nil\u00fcfer Yanya"}, "album": {}, "duration": 30,
                 "preview": "u"}}


def test_resolve_finds_the_requested_version_in_the_catalog_without_deezer(svc):
    calls = []
    assert svc.resolve("Daft Punk", "One More Time - Radio Edit", lambda: calls.append(1)) == 2
    assert svc.resolve("  daft  PUNK feat. Someone ", "One More Time - Remastered") == 1  # same recording
    assert svc.resolve("Daft Punk", "One More Time (feat. Romanthony)") == 1
    assert svc.resolve("Some Choir", "One More Time") == 3
    assert svc.resolve("Other Artist", "Different Song - Live") == 6
    assert calls == [] and svc.deezer.searches == 0


def test_resolve_prefers_indexed_releases_then_untagged_titles(tmp_path):
    svc = api.AnySong(FakeEngine(ids=(2, 3, 4, 5, 6, 7)), FakeDeezer(tmp_path), META)
    assert svc.resolve("Daft Punk", "One More Time") == 4  # 1 has metadata but no windows; 2 is a radio edit
    meta = {1: ("A", "Song (Unplugged)"), 2: ("A", "Song - Remastered"), 3: ("A", "Song"), 4: ("A feat. B", "Song")}
    assert api.AnySong(FakeEngine(), FakeDeezer(tmp_path), meta).resolve("A", "Song - Remastered 2009") == 3
    # "Song" is the remastered recording, not the unplugged performance (``_content_tags``)
    assert api.AnySong(FakeEngine(ids=(1, 2)), FakeDeezer(tmp_path), meta).resolve("A", "Song") == 2


def test_resolve_leaves_releases_without_windows_to_the_deezer_search(tmp_path):
    meta = {1: ("A", "Song"), 2: ("A", "Song (Club Remix)")}
    tracks = {99: {"id": 99, "title": "Song", "artist": {"name": "A"}, "album": {}, "duration": 30, "preview": "u"}}
    assert api.AnySong(FakeEngine(ids=(2,)), FakeDeezer(tmp_path, tracks=tracks), meta).resolve("A", "Song") == 99
    assert api.AnySong(FakeEngine(ids=(2,)), FakeDeezer(tmp_path), meta).resolve("A", "Song") == 2
    with pytest.raises(api.ApiError) as err:
        api.AnySong(FakeEngine(ids=()), FakeDeezer(tmp_path), meta).resolve("A", "Song")
    assert err.value.status == 404


def test_resolve_searches_deezer_for_a_version_the_catalog_lacks(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path, tracks=ORIGINAL),
                      {7: ("Nil\u00fcfer Yanya", "Mutations (Empress Of Remix)")})
    calls = []
    assert svc.resolve("Nil\u00fcfer Yanya", "Mutations", lambda: calls.append(1)) == 99  # the original, not the remix
    assert svc.resolve("Nil\u00fcfer Yanya", "Mutations - Empress Of Remix", lambda: calls.append(1)) == 7
    assert calls == [1] and svc.deezer.searches == 1


def test_resolve_settles_for_another_version_of_the_song(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META)  # Deezer's only hit is a live "One More Time"
    assert svc.resolve("Daft Punk", "One More Time - Live") == 99
    assert svc.resolve("Daft Punk", "One More Time - Acoustic") == 1  # neither has it: the catalog's best release

    def limited():
        raise api.ApiError(429, "too many requests")

    assert svc.resolve("Daft Punk", "One More Time (Live at Wembley)", limited) == 1
    svc.deezer.fail = True
    assert svc.resolve("Daft Punk", "One More Time (Live in Paris)") == 1
    assert svc.deezer.searches == 3


def test_resolve_matches_accents_in_either_unicode_form(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), {7: ("Rose\u0301", "APT.")})
    assert svc.resolve("ROS\u00c9", "APT.") == 7 and svc.deezer.searches == 0


def test_resolve_falls_back_to_a_deezer_search_hit_of_the_same_song(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path, tracks=NEW_SONG), META)
    calls = []
    assert svc.resolve("New Artist feat. Guest", "Brand New Song", lambda: calls.append(1)) == 99
    assert calls == [1] and svc.deezer.searches == 1
    assert svc.similar(99)["query"]["source"] == "live" and svc.deezer.lookups == 0


@pytest.mark.parametrize("artist,title", [
    ("Daft Punk", "Unknown Song"),  # the hit is another song
    ("Other Artist", "Different Song"),  # the hit has no preview
])
def test_resolve_rejects_search_hits_of_other_songs_or_without_previews(tmp_path, artist, title):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), {})
    with pytest.raises(api.ApiError) as err:
        svc.resolve(artist, title)
    assert err.value.status == 404 and svc.deezer.searches == 1


@pytest.mark.parametrize("artist,title", [("", "x"), ("x", "   "), ("x" * 201, "y"), ("x", "y" * 201)])
def test_resolve_validates_names_before_any_lookup(svc, artist, title):
    with pytest.raises(api.ApiError) as err:
        svc.resolve(artist, title, lambda: pytest.fail("rate limit consulted"))
    assert err.value.status == 400 and svc.deezer.searches == 0


def test_resolve_search_limit_and_upstream_failure(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path, tracks=NEW_SONG), META)

    def limited():
        raise api.ApiError(429, "too many requests")

    with pytest.raises(api.ApiError) as err:
        svc.resolve("New Artist", "Brand New Song", limited)
    assert err.value.status == 429 and svc.deezer.searches == 0
    svc.deezer.fail = True
    with pytest.raises(api.ApiError) as err:
        svc.resolve("New Artist", "Brand New Song")
    assert err.value.status == 502


@pytest.mark.parametrize("a,b", [
    (("The Black Eyed Peas", "The Time (Dirty Bit)"), ("Black Eyed Peas", "The Time (Dirty Bit)")),
    (("Beyonc\u00e9", "D\u00e9j\u00e0 Vu"), ("Beyonce", "Deja Vu")),
    (("\u271d\u271d\u271d (Crosses)", "Bitches Brew"), ("\u2020\u2020\u2020 (Crosses)", "Bitches Brew")),
    (("The Jackson 5", "ABC"), ("Jackson 5", "ABC")),
])
def test_lookup_key_ignores_credit_spellings(a, b):
    assert api._lookup_key(*a) == api._lookup_key(*b)


def test_lookup_key_keeps_marks_outside_latin_and_lone_words():
    assert api._lookup_key("A", "\u304b\u304d") != api._lookup_key("A", "\u304c\u304d")  # kaki and gaki differ
    assert api._lookup_key("The The", "Uncertain Smile")[0] == "the"
    assert api._lookup_key("The", "x")[0] == "the"


@pytest.mark.parametrize("title,tags", [
    ("Canon in D (Santa Clause is Coming to Town)", {"santa clause is coming to town"}),
    ("Song (feat. X) [Live] - 2011 Remaster", set()),
    ("The Shadow Of Your Smile (Love Theme From \"The Sandpiper\")", set()),
    ("Song (Original Motion Picture Soundtrack)", set()),
    ("Song (Prod. by X)", set()),
    ("YUKON (INTERLUDE)", {"interlude"}),
    ("Song", set()),
])
def test_content_tags_name_other_content_not_versions_or_credits(title, tags):
    assert api._content_tags(title) == tags


def test_content_tags_read_full_width_brackets():
    assert len(api._content_tags("\u60f3\u3044\uff08TV\u30a2\u30cb\u30e1\u633f\u5165\u6b4c\uff09")) == 1


def test_resolve_prefers_the_plain_song_over_a_catalog_medley(tmp_path):
    meta = {7: ("Johann Pachelbel", "Canon in D (Santa Clause is Coming to Town)")}
    plain = {99: {"id": 99, "title": "Canon in D", "artist": {"name": "Johann Pachelbel"}, "album": {},
                  "duration": 30, "preview": "u"}}
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path, tracks=plain), meta)
    assert svc.resolve("Johann Pachelbel", "Canon in D") == 99
    assert svc.resolve("Johann Pachelbel", "Canon in D (Santa Clause is Coming to Town)") == 7  # asked for it
    assert svc.deezer.searches == 1
    other = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), meta)  # Deezer only finds other songs
    assert other.resolve("Johann Pachelbel", "Canon in D") == 7  # the catalog's medley stands in


def test_resolve_finds_catalog_songs_under_another_credit_spelling(tmp_path):
    meta = {1: ("The Black Eyed Peas", "The Time (Dirty Bit)"), 2: ("Beyonce", "Deja Vu")}
    svc = api.AnySong(FakeEngine(ids=(1, 2)), FakeDeezer(tmp_path), meta)
    assert svc.resolve("Black Eyed Peas", "The Time (Dirty Bit)") == 1
    assert svc.resolve("Beyonc\u00e9", "D\u00e9j\u00e0 Vu (feat. Jay-Z)") == 2
    assert svc.deezer.searches == 0


class QueryDeezer(FakeDeezer):
    """Search results that depend on the query text, plus Deezer's ISRC lookup."""

    def __init__(self, tmp_path, by_query=None, by_isrc=None, tracks=None):
        super().__init__(tmp_path, tracks=tracks)
        self.by_query, self.by_isrc = by_query, by_isrc or {}
        self.queries, self.isrc_lookups = [], 0

    def search(self, q, limit, language=None):
        if self.by_query is None:
            return super().search(q, limit, language)
        self.searches += 1
        self.queries.append(q if language is None else (q, language))
        if self.fail:
            raise RuntimeError("down")
        return self.by_query.get(q if language is None else (q, language), [])[:limit]

    def track_by_isrc(self, isrc):
        self.isrc_lookups += 1
        if self.fail:
            raise RuntimeError("down")
        return self.by_isrc.get(isrc, {})


CROSSES = {"id": 42, "title": "Bitches Brew", "artist": {"name": "\u2020\u2020\u2020 (Crosses)"}, "album": {},
           "duration": 30, "preview": "u"}
UNLICENSED = {"id": 77, "title": "But Beautiful", "artist": {"name": "Earl Klugh"}, "album": {}, "duration": 30,
              "preview": "u"}


def test_resolve_searches_again_with_the_plain_key_when_the_names_find_nothing(tmp_path):
    dz = QueryDeezer(tmp_path, by_query={"crosses bitches brew": [CROSSES]})
    calls = []
    assert api.AnySong(FakeEngine(), dz, META).resolve("\u271d\u271d\u271d (Crosses)", "Bitches Brew",
                                                       lambda: calls.append(1)) == 42
    assert dz.queries == ["\u271d\u271d\u271d (Crosses) Bitches Brew", "crosses bitches brew"] and calls == [1]


def test_resolve_isrc_asks_the_catalog_then_deezer_once(tmp_path):
    dz = QueryDeezer(tmp_path, by_isrc={"USHU21300155": UNLICENSED})
    svc = api.AnySong(FakeEngine(), dz, META)
    calls = []
    assert svc.resolve_isrc("ushu2130 0155", "Daft Punk", "One More Time", lambda: calls.append(1)) == 1
    assert calls == [] and dz.isrc_lookups == 0  # an indexed release of the named song needs no Deezer request
    for _ in range(2):
        assert svc.resolve_isrc("USHU21300155", "Earl Klugh", "But Beautiful", lambda: calls.append(1)) == 77
    assert calls == [1] and dz.isrc_lookups == 1 and dz.searches == 0
    assert svc.similar(77)["query"]["source"] == "live" and dz.lookups == 0  # the lookup's track is reused


def test_resolve_isrc_falls_back_to_names_and_rejects_bad_codes(tmp_path):
    no_preview = UNLICENSED | {"id": 78, "preview": ""}
    dz = QueryDeezer(tmp_path, by_isrc={"GBAYE0000009": no_preview}, tracks=NEW_SONG)
    svc = api.AnySong(FakeEngine(), dz, META)
    assert svc.resolve_isrc("GBAYE0000001", "New Artist", "Brand New Song") == 99  # no ISRC hit: name search
    assert svc.resolve_isrc("GBAYE0000009", "New Artist", "Brand New Song") == 99  # hit without preview
    for code, status in (("GBAYE0000002", 404), ("not-an-isrc", 400)):
        with pytest.raises(api.ApiError) as err:
            svc.resolve_isrc(code)
        assert err.value.status == status
    dz.fail = True
    assert svc.resolve_isrc("GBAYE0000003", "Third", "Third Song") == 7  # Deezer down: the catalog still answers
    assert svc.resolve_isrc("GBAYE0000005", "New Artist", "Brand New Song") == 99  # searched before: cached
    with pytest.raises(api.ApiError) as err:
        svc.resolve_isrc("GBAYE0000004", "Someone Else", "Uncached Song")
    assert err.value.status == 502


def test_lru_evicts_and_expires():
    now = [0.0]
    c = api.LRU(2, ttl=10, clock=lambda: now[0])
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1
    now[0] = 11
    assert c.get("a") is None and len(c) == 1


def test_token_bucket_bursts_refills_and_prunes():
    now = [0.0]
    b = api.TokenBucket(per_min=60, burst=2, clock=lambda: now[0], max_clients=3)
    assert [b.allow("x") for _ in range(3)] == [True, True, False]
    now[0] = 1.0
    assert b.allow("x") and not b.allow("x")
    assert b.allow("y") and b.allow("z")
    now[0] = 100.0
    assert b.allow("w")  # table was full: idle clients are forgotten
    assert set(b._buckets) == {"w"}


@pytest.mark.parametrize("raw,key", [
    ("203.0.113.5", "203.0.113.5"),
    (" 203.0.113.5 ", "203.0.113.5"),
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
    ("2001:db8:1:2:ffff:ffff:ffff:ffff", "2001:db8:1:2::/64"),
    ("::ffff:198.51.100.7", "198.51.100.7"),
    ("", None),
    ("not-an-ip", None),
    ("203.0.113.5, 10.0.0.1", None),
])
def test_client_key_normalises_addresses(raw, key):
    assert api.client_key(raw) == key


@pytest.fixture
def server(tmp_path):
    # copy_score=None: the fake engine scores every row 0.9 on samples, which would read as copies of the seed
    srv = api.Server(("127.0.0.1", 0), api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, copy_score=None),
                     search_per_min=600, similar_per_min=8, cors_origin="https://yassin.app",
                     client_header="CF-Connecting-IP")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def get(srv, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), json.loads(err.read())


def test_http_routes(server):
    code, headers, body = get(server, "/healthz")
    assert code == 200 and body["channels"] == {"melody": 7, "samples": 7}
    assert headers["Cache-Control"] == "no-store" and headers["Access-Control-Allow-Origin"] == "https://yassin.app"

    code, headers, body = get(server, "/api/anysong/similar?id=1&k=2")
    assert code == 200 and [x["id"] for x in body["results"]["melody"]] == [3, 5]
    assert headers["Cache-Control"] == "public, max-age=3600"
    assert headers["Content-Type"] == "application/json; charset=utf-8"

    code, _, body = get(server, "/api/anysong/search?q=one%20more%20time&limit=1")
    assert code == 200 and [t["id"] for t in body["tracks"]] == [99]

    code, headers, body = get(server, "/api/anysong/similar?title=One%20More%20Time%20-%20Remastered"
                                      "&artist=Daft%20Punk&k=2")
    assert code == 200 and body["query"]["id"] == 1 and [x["id"] for x in body["results"]["best"]] == [3, 5]
    assert headers["Cache-Control"] == "public, max-age=3600"

    code, _, body = get(server, "/api/anysong/similar?id=7&title=One%20More%20Time&artist=Daft%20Punk")
    assert code == 200 and body["query"]["id"] == 7  # an explicit id wins over names

    code, _, body = get(server, "/api/anysong/similar?id=1&lang=all")
    assert code == 200 and body["query"]["language_mode"] == "all"
    code, _, body = get(server, "/api/anysong/similar?id=1&lang=invalid")
    assert code == 400 and body["error"] == "lang must be 'same' or 'all'"


@pytest.mark.parametrize("path,status", [
    ("/nope", 404),
    ("/api/anysong/similar", 400),
    ("/api/anysong/similar?id=abc", 400),
    ("/api/anysong/similar?id=0", 400),
    ("/api/anysong/similar?id=1&k=51", 400),
    ("/api/anysong/similar?id=1&dedupe=2", 400),
    ("/api/anysong/similar?id=12345", 404),
    ("/api/anysong/similar?title=One%20More%20Time", 400),
    ("/api/anysong/similar?artist=Daft%20Punk&title=", 400),
    ("/api/anysong/similar?title=One%20More%20Time&artist=Daft%20Punk&k=0", 400),
    ("/api/anysong/similar?title=Unknown%20Song&artist=Nobody", 404),
    ("/api/anysong/search?q=", 400),
    ("/api/anysong/search?q=a&limit=26", 400),
    ("/api/anysong/similar?" + "&".join(f"a{i}=1" for i in range(9)), 400),
])
def test_http_errors(server, path, status):
    code, headers, body = get(server, path)
    assert code == status and body["ok"] is False and body["error"]
    assert headers["Cache-Control"] == "no-store"


def test_http_rate_limit_is_per_client_and_skips_cached_results(server):
    ip = {"CF-Connecting-IP": "203.0.113.5"}
    codes = [get(server, f"/api/anysong/similar?id={i}", ip)[0] for i in (1, 3, 5)]
    assert codes == [200, 200, 429]  # similar_per_min=8 -> burst of 2
    assert [get(server, "/api/anysong/similar?id=1&k=3", ip)[0] for _ in range(4)] == [200] * 4
    assert get(server, "/api/anysong/similar?id=5", {"CF-Connecting-IP": "203.0.113.6"})[0] == 200


def test_http_rate_limit_groups_ipv6_by_64_and_falls_back_to_peer(server):
    codes = [get(server, f"/api/anysong/similar?id={i}", {"CF-Connecting-IP": f"2001:db8:7:7::{i}"})[0]
             for i in (1, 3, 5)]
    assert codes == [200, 200, 429]  # rotating addresses inside one /64 shares a bucket
    assert get(server, "/api/anysong/similar?id=5", {"CF-Connecting-IP": "2001:db8:7:8::1"})[0] == 200
    codes = [get(server, f"/api/anysong/similar?id={i}", {"CF-Connecting-IP": "garbage"})[0] for i in (2, 4, 6)]
    assert codes[-1] == 429  # unparseable header -> keyed by the peer address, not a fresh bucket per value


def test_http_name_lookups_spend_the_search_budget_only_on_catalog_misses(tmp_path):
    srv = api.Server(("127.0.0.1", 0), api.AnySong(FakeEngine(), FakeDeezer(tmp_path, tracks=NEW_SONG), META),
                     search_per_min=8, similar_per_min=600)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dz = srv.service.deezer
        miss = "/api/anysong/similar?title=Another%20Song&artist=Nobody"
        # search_per_min=8 -> burst of 2: the search, and the artist search of the wider lookup that follows it.
        assert get(srv, miss)[0] == 404 and (dz.searches, dz.artist_searches) == (1, 1)
        # The same unknown name again costs nothing: no Deezer request and nothing of the budget, however often.
        assert [get(srv, miss.replace("Nobody", "NOBODY"))[0] for _ in range(5)] == [404] * 5
        # Another unknown name finds the budget spent and is refused before any Deezer request.
        assert get(srv, "/api/anysong/similar?title=Yet%20Another&artist=Nobody")[0] == 429
        assert (dz.searches, dz.artist_searches) == (1, 1)
        assert get(srv, "/api/anysong/similar?title=Third%20Song&artist=Third")[0] == 200
        assert (dz.searches, dz.artist_searches) == (1, 1)
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_without_excerpts_is_refused_without_reading_the_body(server):
    import socket

    def refused(length, sent=b""):
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as sock:
            sock.sendall(b"POST /api/anysong/excerpt HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\n"
                         + f"Content-Length: {length}\r\n\r\n".encode() + sent)
            answer = b""
            while chunk := sock.recv(65536):  # ends when the server closes the connection
                answer += chunk
        return answer.decode()

    # A body of 40 MB is announced and never sent: a server that read past it would wait; this one answers at once.
    answer = refused(40 * 2**20)
    assert answer.startswith("HTTP/1.0 404") or answer.startswith("HTTP/1.1 404")
    assert "Connection: close" in answer and answer.endswith('{"ok":false,"error":"not found"}')
    # A body of a clip's size is read past, so that an ordinary client reads the answer rather than a reset.
    assert post(server, "/api/anysong/excerpt", b"x" * 1_500_000)[0] == 404
    assert post(server, "/api/anysong/elsewhere", b"x" * 100)[0] == 404


def test_http_isrc_lookups_answer_songs_deezer_search_cannot_see(tmp_path):
    dz = QueryDeezer(tmp_path, by_query={}, by_isrc={"USHU21300155": UNLICENSED})
    srv = api.Server(("127.0.0.1", 0), api.AnySong(FakeEngine(), dz, META), search_per_min=600,
                     similar_per_min=600)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        names = "title=But%20Beautiful&artist=Earl%20Klugh"
        assert get(srv, f"/api/anysong/similar?{names}")[0] == 404  # Deezer's search does not list it
        code, _, body = get(srv, f"/api/anysong/similar?isrc=USHU21300155&{names}&k=2")
        assert code == 200 and body["query"]["id"] == 77 and body["query"]["source"] == "live"
        code, _, body = get(srv, f"/api/anysong/similar?isrc=bad&{names}")
        assert code == 400 and body["error"] == "isrc must be a 12-character ISRC"
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_internal_errors_are_generic(server, capsys):
    server.service.engine.search_stored = lambda tid, k: 1 / 0
    code, _, body = get(server, "/api/anysong/similar?id=7")
    assert code == 500 and body == {"ok": False, "error": "internal error"}
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_engine_search_stored_matches_live_search_on_same_windows():
    torch = pytest.importorskip("torch")
    from soundalike.anysong import serve

    rng = np.random.default_rng(3)
    ids = np.arange(500, 560, dtype=np.int64)
    eng = serve.Engine.__new__(serve.Engine)
    eng.device, eng.indexes, eng.channels = "cpu", {}, []
    raw = {}
    for name in ("melody", "samples", "sonic"):
        ch = serve.CHANNELS[name]
        raw[name] = rng.standard_normal((len(ids), 3, 16)).astype(np.float16)
        eng.channels.append(ch)
        eng.indexes[name] = serve.ChannelIndex.from_windows(ch, ids, raw[name])
    tid = int(ids[11])
    assert eng.indexed(tid) and not eng.indexed(1)
    stored, timings = eng.search_stored(tid, 10)
    live, _ = eng.search_windows({n: w[11] for n, w in raw.items()}, 10, [tid])
    assert set(timings) == {"search_melody", "search_samples", "search_sonic"}
    for name in raw:
        assert tid not in [t for t, _ in stored[name]]
        assert [t for t, _ in stored[name]] == [t for t, _ in live[name]]
        np.testing.assert_allclose([s for _, s in stored[name]], [s for _, s in live[name]], atol=2e-3)
    assert torch.is_tensor(eng.indexes["melody"].stored_query(tid))


# ---------------------------------------------------------------- stem dissection
def _stem_record(seed, present=None):
    rng = np.random.default_rng(seed)
    rec = {name: np.zeros(shape, dtype) for name, (shape, dtype) in stemlib.COLUMNS.items()}
    rec["vec"] = rng.standard_normal((6, 512)).astype(np.float16)
    rec["present"] = np.ones(6, bool) if present is None else np.asarray(present, bool)
    rec["balance"] = rng.uniform(-30, 0, 6).astype(np.float32)
    desc = rng.uniform(1, 60, len(stemlib.DESC)).astype(np.float32)
    desc[stemlib.D["key_tonic"]], desc[stemlib.D["key_minor"]], desc[stemlib.D["drum_bars"]] = seed % 12, 1, 4
    rec["desc"] = desc
    rec["chroma"] = rng.dirichlet(np.ones(12)).astype(np.float16)
    rec["intervals"] = rng.dirichlet(np.ones(12), 2).astype(np.float16)
    rec["beats"][:] = stemlib.NO_BEAT
    rec["beats"][:4], rec["downbeat"][0] = [50, 100, 150, 200], True
    return rec


def _stem_table(ids=(1, 3), calib=True):
    recs = [_stem_record(t) for t in ids]
    meta = {"mu": np.zeros((6, 512)).tolist(),
            "calib": np.tile(np.linspace(-1, 1, 101), (len(stemlib.FACETS), 1)).tolist() if calib else None}
    return stemlib.StemTable(np.array(ids), stemlib.stack(recs), meta)


class FakeDissector:
    def __init__(self, gate=None, fail=None):
        self.gate, self.fail = gate, fail
        self.gpu_calls, self.cpu_calls = [], 0

    def gpu(self, mixes):
        self.gpu_calls.append(mixes.shape)
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail is not None:
            raise self.fail
        return np.zeros((len(mixes), 6, 2, 4), np.float32), [(np.zeros(0), np.zeros(0))] * len(mixes), \
            np.zeros((len(mixes), 6, 512), np.float16)

    def cpu(self, stems, mixes, beats, vec):
        self.cpu_calls += 1
        return [_stem_record(1000 + len(self.gpu_calls)) for _ in mixes]


@pytest.fixture
def stereo(monkeypatch):
    decoded = []

    def decode(path):
        decoded.append(path)
        if path.read_bytes() == b"bad":
            raise RuntimeError("corrupt mp3")
        return np.zeros((2, stemlib.SAMPLES), np.float32)

    monkeypatch.setattr(stemlib, "decode_stereo", decode)
    return decoded


def test_dissect_serves_stored_rows_and_grades_the_pair(tmp_path):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, stems=stemlib.StemStore(_stem_table()))
    out = json.loads(json.dumps(svc.dissect(1, 3)))
    assert [s["id"] for s in out["songs"]] == [1, 3] and {s["source"] for s in out["songs"]} == {"catalog"}
    assert all("ms" not in s for s in out["songs"]) and out["songs"][0]["beats"] == [0.5, 1.0, 1.5, 2.0]
    assert out["compare"]["graded"] and out["compare"]["facets"]
    assert all(x["grade"] is not None for x in out["compare"]["facets"])
    assert set(out["compare"]["matched_on"]) <= {x["name"] for x in out["compare"]["facets"]}
    assert "compare" not in svc.dissect(1) and "compare" not in svc.dissect(1, 1)
    with pytest.raises(api.ApiError) as err:
        svc.dissect(1, 5)
    assert err.value.status == 404 and err.value.message == "this song has not been dissected yet"
    assert not svc.stems_missing(5)  # without a dissector nothing is computed, so nothing is charged
    assert svc.health()["stems"] == {"songs": 2, "live": False, "graded": True,
                                     "dissected": {"stored": 5, "live": 0}}
    assert svc.health()["gpu_mib"] is None


def test_dissect_is_off_without_a_store(svc):
    assert svc.health()["stems"] is None and not svc.stems_missing(1)
    with pytest.raises(api.ApiError) as err:
        svc.dissect(1, 3)
    assert err.value.status == 404 and err.value.message == "song dissection is not enabled"


def test_dissect_live_once_then_from_the_cache_and_never_keeps_the_download(tmp_path, stereo):
    dz, dis = FakeDeezer(tmp_path), FakeDissector()
    store = stemlib.StemStore(_stem_table(calib=False), tmp_path / "cache")
    svc = api.AnySong(FakeEngine(), dz, META, stems=store, dissector=dis)
    assert svc.stems_missing(99) and not svc.stems_missing(1)
    out = svc.dissect(1, 99)
    assert [s["source"] for s in out["songs"]] == ["catalog", "live"] and "ms" in out["songs"][1]
    assert not out["compare"]["graded"] and out["compare"]["matched_on"] == []
    assert dis.gpu_calls == [(1, 2, stemlib.SAMPLES)] and dis.cpu_calls == 1
    assert dz.lookups == 1 and not (tmp_path / "99.mp3").exists()
    assert (tmp_path / "cache" / "099" / "99.npz").exists() and not svc.stems_missing(99)
    assert svc.dissect(99)["songs"][0]["source"] == "cache" and len(dis.gpu_calls) == 1
    restarted = api.AnySong(FakeEngine(), dz, META, stems=stemlib.StemStore(None, tmp_path / "cache"),
                            dissector=FakeDissector())
    assert restarted.dissect(99)["songs"][0]["source"] == "cache"
    assert svc.health()["stems"]["dissected"] == {"stored": 2, "live": 1}


def test_dissect_reads_catalog_previews_without_deezer(tmp_path, stereo):
    (tmp_path / "previews" / "005").mkdir(parents=True)
    (tmp_path / "previews" / "005" / "5.mp3").write_bytes(b"mp3")
    dz = FakeDeezer(tmp_path)
    svc = api.AnySong(FakeEngine(), dz, META, dissector=FakeDissector(), catalog_previews=tmp_path / "previews")
    assert svc.dissect(5)["songs"][0]["source"] == "live"
    assert dz.lookups == 0 and stereo == [tmp_path / "previews" / "005" / "5.mp3"]
    assert (tmp_path / "previews" / "005" / "5.mp3").exists()  # the catalog copy stays
    assert svc.health()["stems"] == {"songs": 0, "live": True, "graded": False, "dissected": {"stored": 0, "live": 1}}


@pytest.mark.parametrize("setup,status,message", [
    (lambda dz, dis: setattr(dz, "fail", True), 502, "track lookup failed"),
    (lambda dz, dis: dz.tracks[99].update(preview=""), 404, "no preview available for this track"),
    (lambda dz, dis: dz.tracks.clear(), 404, "unknown track"),
    (lambda dz, dis: setattr(dz, "preview", b"bad"), 422, "could not decode the preview"),
    (lambda dz, dis: setattr(dis, "fail", RuntimeError("CUDA out of memory. Tried to allocate")), 503,
     "the GPU is busy, retry shortly"),
])
def test_dissect_live_errors_free_their_slot_and_leave_nothing_cached(tmp_path, stereo, setup, status, message):
    dz, dis = FakeDeezer(tmp_path), FakeDissector()
    setup(dz, dis)
    svc = api.AnySong(FakeEngine(), dz, META, max_pending=1, dissector=dis)
    for _ in range(2):  # a leaked pending slot would turn the second try into 503 busy
        with pytest.raises(api.ApiError) as err:
            svc.dissect(99)
        assert (err.value.status, err.value.message) == (status, message)
    assert svc.stems_missing(99) and not svc._stem_flight and not (tmp_path / "99.mp3").exists()


def test_dissect_other_gpu_errors_propagate(tmp_path, stereo):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, dissector=FakeDissector(fail=ValueError("shape")))
    with pytest.raises(ValueError):
        svc.dissect(99)


def test_dissect_busy_and_concurrent_requests_for_one_song_dissect_once(tmp_path, stereo):
    gate = threading.Event()
    dis = FakeDissector(gate=gate)
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, max_pending=1, dissector=dis)
    results = []
    threads = [threading.Thread(target=lambda: results.append(svc.dissect(99))) for _ in range(3)]
    for th in threads:
        th.start()
    for _ in range(100):
        if dis.gpu_calls:
            break
        threading.Event().wait(0.01)
    with pytest.raises(api.ApiError) as err:  # the one pending slot is taken by the running dissection
        svc.dissect(77)
    assert err.value.status == 503
    gate.set()
    for th in threads:
        th.join(5)
    assert len(results) == 3 and len(dis.gpu_calls) == 1
    assert sorted(r["songs"][0]["source"] for r in results) == ["live", "live", "live"]


def test_a_preview_two_requests_use_is_deleted_by_the_last_one(tmp_path, monkeypatch, stereo):
    svc = api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, dissector=FakeDissector())
    decode = stemlib.decode_stereo

    def decode_while_the_song_is_also_searched(path):
        assert svc.similar(99)["query"]["source"] == "live"
        return decode(path)  # the search is done with the file; this request is not

    monkeypatch.setattr(stemlib, "decode_stereo", decode_while_the_song_is_also_searched)
    assert svc.dissect(99)["songs"][0]["source"] == "live"
    assert not (tmp_path / "99.mp3").exists()


def test_http_dissect_route_charges_only_live_dissections(tmp_path, stereo):
    store = stemlib.StemStore(_stem_table())
    srv = api.Server(("127.0.0.1", 0), api.AnySong(FakeEngine(), FakeDeezer(tmp_path), META, stems=store,
                                                   dissector=FakeDissector()),
                     search_per_min=600, similar_per_min=600, dissect_per_min=4)  # burst of 1
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for _ in range(3):
            code, headers, body = get(srv, "/api/anysong/dissect?id=1&with=3")
            assert code == 200 and body["ok"] and len(body["songs"]) == 2 and "compare" in body
            assert headers["Cache-Control"] == "public, max-age=3600"
        code, _, body = get(srv, "/api/anysong/dissect?id=1&with=99")
        assert code == 200 and body["songs"][1]["source"] == "live"
        assert get(srv, "/api/anysong/dissect?id=99&with=1")[0] == 200  # now cached: free
        code, _, body = get(srv, "/api/anysong/dissect?id=1&with=77")
        assert code == 429 and body["error"] == "too many requests"
        for path in ("/api/anysong/dissect", "/api/anysong/dissect?id=x", "/api/anysong/dissect?id=1&with=0"):
            code, _, body = get(srv, path)
            assert code == 400 and not body["ok"]
        assert get(srv, "/healthz")[2]["stems"]["live"] is True
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- live seed language
class FakeDetector:
    """``languages.LanguageDetector`` answering one fixed (language, probability), or raising it."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def excerpt(self, path):
        self.calls.append(("excerpt", path.name))
        if path.read_bytes() == b"bad":
            raise RuntimeError("corrupt mp3")
        return np.zeros(4, np.float32)

    def detect(self, wave):
        self.calls.append(("detect", len(wave)))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _live_track(svc, tid, artist):
    svc.deezer.tracks[tid] = {"id": tid, "title": f"Live {tid}", "artist": {"name": artist}, "album": {},
                              "preview": "u"}


def test_live_seed_language_is_detected_before_the_search(tmp_path):
    detector = FakeDetector(("ru", 0.95))
    svc, plain = _ru_services(tmp_path, language_detector=detector)
    for service in (svc, plain):
        _live_track(service, 98, "New Band")
    r, before = svc.similar(98, k=5), plain.similar(98, k=5)
    # The rows-less service still gates with the detected language; the other also searches in that language.
    assert detector.calls == [("excerpt", "98.mp3"), ("detect", 4)] * 2 and not (tmp_path / "98.mp3").exists()
    for response in (r, before):
        assert response["query"]["language"] == "ru" and response["query"]["language_source"] == "detected"
        assert {"language", "decode_language"} <= set(response["timings_ms"])
    assert svc.engine.within[-1] == svc.language_rows.masks("ru") and svc.results.get(98)["lang"] == "ru"
    assert r["query"]["language_pool"] == len(RU_POOL) and r["timings_ms"]["search_lang"] == 0.5
    for name in ("best", "sounds", "main"):
        assert _ids(r, name) == [1, 7, 8, 9, 10] and _ids(before, name) == [1], name  # the gate alone left one song
    assert _ids(svc.similar(98, k=5, lang_mode="all"), "sounds") == [1, 2, 3, 4, 5]
    assert svc.health()["language_detector"] == {"detected": 1, "unsure": 0, "failed": 0}
    # Without a detector the same seed has no language: nothing gated, no in-language search, as before.
    off, _ = _ru_services(tmp_path)
    _live_track(off, 98, "New Band")
    unknown = off.similar(98, k=5)
    assert unknown["query"]["language"] == "unknown" and "language_source" not in unknown["query"]
    assert off.engine.within == [None] and _ids(unknown, "sounds") == [1, 2, 3, 4, 5]
    assert "language" not in unknown["timings_ms"] and off.health()["language_detector"] is None
    assert "detected" not in off.results.get(98)


def test_detected_language_stands_between_the_own_label_and_the_artist(tmp_path):
    languages = FakeLanguages(RU_LABELS | {97: "fr"}, {"kino": "ru"}, guesses={7: "en"})
    # A confident detection wins over the artist's majority language.
    sure = FakeDetector(("en", 0.9))
    svc, _ = _ru_services(tmp_path, languages, language_detector=sure)
    _live_track(svc, 98, "Kino")
    r = svc.similar(98, k=5)
    assert (r["query"]["language"], r["query"]["language_source"]) == ("en", "detected")
    assert _ids(r, "sounds") == [2, 3, 4, 5, 6]
    # An unsure one ("unknown": under the label rule's thresholds) leaves it to the artist, then to no language.
    unsure = FakeDetector(("unknown", 0.7))
    svc, _ = _ru_services(tmp_path, languages, language_detector=unsure)
    _live_track(svc, 98, "Kino")
    _live_track(svc, 96, "New Band")
    r = svc.similar(98, k=5)
    assert (r["query"]["language"], r["query"]["language_source"]) == ("ru", "artist")
    assert _ids(r, "sounds") == [1, 7, 8, 9, 10] and svc.results.get(98)["detected"] == "unknown"
    r = svc.similar(96, k=5)
    assert r["query"]["language"] == "unknown" and "language_source" not in r["query"]
    assert svc.engine.within[-1] is None and svc.health()["language_detector"]["unsure"] == 2
    # A live song with a label of its own in the table is not detected; stored seeds never are.
    _live_track(svc, 97, "New Band")
    calls = list(unsure.calls)
    r = svc.similar(97, k=5)
    assert (r["query"]["language"], r["query"]["language_source"]) == ("fr", "label")
    assert svc.similar(1, k=5)["query"]["language_source"] == "label"
    assert svc.similar(13, k=5)["query"]["language_source"] == "artist"
    guessed = svc.similar(7, k=5)["query"]  # the main-only guess: the query's language stays unknown
    assert guessed["main_language_guess"] == "en" and "language_source" not in guessed
    svc.language_guess = True
    assert svc.similar(7, k=5)["query"]["language_source"] == "guess"
    assert unsure.calls == calls and "detected" not in svc.results.get(1)
    # A detector that fails (the model, or decoding the excerpt) leaves the seed as without one.
    broken = FakeDetector(RuntimeError("CUDA out of memory"))
    svc, _ = _ru_services(tmp_path, languages, language_detector=broken)
    _live_track(svc, 98, "Kino")
    assert svc.similar(98, k=5)["query"]["language_source"] == "artist"
    svc.deezer.preview = b"bad"
    svc.engine.decode = lambda path: ({}, {"decode": 1.0})
    _live_track(svc, 96, "Kino")
    assert svc.similar(96, k=5)["query"]["language_source"] == "artist"
    assert svc.health()["language_detector"] == {"detected": 0, "unsure": 0, "failed": 2}
    assert broken.calls == [("excerpt", "98.mp3"), ("detect", 4), ("excerpt", "96.mp3")]


def test_language_detector_applies_the_catalog_label_rule():
    from soundalike.anysong.languages import MIN_CONFIDENCE, MIN_MARGIN, LanguageDetector

    seen = []

    def identify(probabilities):
        def run(waves):
            seen.append(len(waves))
            return np.asarray([probabilities], dtype=np.float32), np.asarray([0.9], dtype=np.float32)
        return run

    def detect(probabilities, **kw):
        return LanguageDetector(identify(probabilities), ("en", "fr", "ru"), **kw).detect(np.zeros(8, np.float32))

    assert (MIN_CONFIDENCE, MIN_MARGIN) == (0.8, 0.5)
    assert detect([0.04, 0.06, 0.90]) == ("ru", pytest.approx(0.90))  # the no-speech probability plays no part
    assert detect([0.74, 0.20, 0.06]) == ("unknown", pytest.approx(0.74))  # under the confidence
    assert detect([0.74, 0.20, 0.06], min_confidence=0.7) == ("en", pytest.approx(0.74))
    assert detect([0.40, 0.60, 0.0], min_confidence=0.6)[0] == "unknown"  # under the margin
    assert seen == [1, 1, 1, 1]
    # The decisions are the table's own-label rule on the same probabilities.
    probs = np.asarray([[0.04, 0.06, 0.90], [0.74, 0.20, 0.06]], dtype=np.float32)
    assert decide(*top_languages(probs)).tolist() == [2, -1]


# ---------------------------------------------------------------- other-language songs in the audio head
def _head_service(tmp_path, languages, **kw):
    kw.setdefault("scene_params", SceneParams(head_min=1))
    return api.AnySong(FakeEngine(), FakeDeezer(tmp_path), LISTENER_META, scene=_listener_scene_table(),
                       copy_score=None, ranker=_stump("fwd", 0.0, 0.0),
                       languages=languages, best_head_standout=0.0,
                       tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)), **kw)


def _head_res(listener_data):
    # Other Artist's 5 has cover evidence (melody score -1.0); Third's 7 only sounds alike; 3 is a weak melody match.
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44), (8, 0.40)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 8: 0.40, 3: 0.2}, "bpm": 120.0}}
    if listener_data:
        res["listener"] = {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                           "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}
    return res


def _rows(response, name):
    return [(x["id"], x.get("basis")) for x in response["results"].get(name, ())]


@pytest.mark.parametrize("listener_data", [True, False])
def test_head_all_languages_puts_other_language_covers_on_top(tmp_path, listener_data):
    # The seed is English; the cover 5 is French, the sound-alike 7 and the scene song 9 German.
    languages = FakeLanguages({1: "en", 5: "fr", 7: "de", 9: "de"})
    res = _head_res(listener_data)
    off = _head_service(tmp_path, languages)._view(res, k=10, dedupe=True, cached=False)
    svc = _head_service(tmp_path, languages, head_all_languages=True)
    on = svc._view(res, k=10, dedupe=True, cached=False)
    every = svc._view(res, k=10, dedupe=True, cached=False, lang_mode="all")
    # Off: the gate removes the cover from every list. On: it leads main as an audio row, marked; the rest of main
    # is as before, and the German song without evidence stays out.
    assert all(5 not in [tid for tid, _ in _rows(off, name)] for name in ("best", "main", "sounds", "listeners"))
    assert _rows(on, "main") == [(5, "audio"), *_rows(off, "main")] and 7 not in [x["id"] for x in on["results"]["main"]]
    top = on["results"]["main"][0]
    assert top["other_language"] is True and top["ranks"] == {"melody": 1, "sonic": 2}
    assert top["match"] == api.sound_match(0.45) and "overall" in top
    assert [x for name in ("best", "main") for x in on["results"][name] if "other_language" in x and x["id"] != 5] == []
    # The head is the one every language shows (same evidence rules), without its flag there.
    assert _rows(every, "main")[0] == (5, "audio") and "other_language" not in every["results"]["main"][0]
    # Sounds like, Same vibe and Listeners also play stay gated; the query, ``hidden`` included, does not change.
    for name in ("sounds", "vibe", "listeners", "melody", "samples", "sonic"):
        assert on["results"].get(name) == off["results"].get(name), name
    assert on["query"] == off["query"] and on["query"]["hidden"] > 0
    if listener_data:  # Best has the same head; without the ranker Best is the fusion order, which has no head
        assert _rows(on, "best") == [(5, "audio"), *_rows(off, "best")]
        assert on["results"]["best"][0]["other_language"] is True
    else:
        assert on["results"]["best"] == off["results"]["best"]
    for name in ("best", "main", "sounds", "listeners"):
        ids = [tid for tid, _ in _rows(on, name)]
        assert len(ids) == len(set(ids)), name
    # Main's stricter head rule applies to the added song too: a low sound match needs more standout.
    svc.main_head_match = 101
    assert 5 not in [tid for tid, _ in _rows(svc._view(res, k=10, dedupe=True, cached=False), "main")]
    svc.main_head_match = api.MAIN_HEAD_MATCH
    # Without that evidence the song is no head song: nothing is added.
    svc.scene_params = SceneParams(head_min=1, melody_evidence=-0.5)
    assert svc._view(res, k=10, dedupe=True, cached=False)["results"] == \
        _head_service(tmp_path, languages, scene_params=SceneParams(head_min=1, melody_evidence=-0.5))._view(
            res, k=10, dedupe=True, cached=False)["results"]
    svc.scene_params = SceneParams(head_min=1)
    # Every language and a seed without a language: the option changes nothing.
    assert every == _head_service(tmp_path, languages)._view(res, k=10, dedupe=True, cached=False, lang_mode="all")
    unknown = FakeLanguages({5: "fr", 7: "de", 9: "de"})
    assert _head_service(tmp_path, unknown, head_all_languages=True)._view(res, k=10, dedupe=True, cached=False) == \
        _head_service(tmp_path, unknown)._view(res, k=10, dedupe=True, cached=False)


@pytest.mark.parametrize("listener_data", [True, False])
def test_head_all_languages_applies_to_the_guessed_language_main(tmp_path, listener_data):
    languages = FakeLanguages({5: "fr", 7: "de", 9: "de"}, guesses={1: "en"})
    res = _head_res(listener_data)
    off = _head_service(tmp_path, languages)._view(res, k=10, dedupe=True, cached=False)
    on = _head_service(tmp_path, languages, head_all_languages=True)._view(res, k=10, dedupe=True, cached=False)
    assert on["query"] == off["query"] and on["query"]["main_language_guess"] == "en"
    assert _rows(on, "main") == [(5, "audio"), *_rows(off, "main")] and on["results"]["main"][0]["other_language"]
    assert {name: rows for name, rows in on["results"].items() if name != "main"} == \
        {name: rows for name, rows in off["results"].items() if name != "main"}


def test_cross_head_keeps_the_order_of_the_ungated_head(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "CROSS_HEAD_CHANNELS", 1)  # this test is about placement; one list is enough here
    meta = {1: ("Seed", "Song"), 2: ("A", "Deux"), 3: ("B", "Three"), 4: ("C", "Quatre"), 5: ("D", "Five")}
    svc = api.AnySong(FakeEngine(ids=tuple(meta)), FakeDeezer(tmp_path), meta, best_head_standout=0.0,
                      languages=FakeLanguages({1: "en", 2: "fr", 3: "en", 4: "fr", 5: "en"}))
    items = {tid: {"id": tid, "score": score, "artist": meta[tid][0], "title": meta[tid][1]}
             for tid, score in ((2, -0.5), (3, -0.6), (4, -0.7), (5, -3.0))}
    ungated = {"melody": {api.song_key(*meta[tid]): item for tid, item in items.items()}}
    key = {tid: api.song_key(*meta[tid]) for tid in meta}

    def keep(item):
        return svc._item_language(item) in {"unknown", "en"}

    head, cross = svc._cross_head(ungated, [key[3]], keep, {key[3], key[5]})
    # French 2 and 4 have evidence like English 3 and stand around it as in the catalog's list; 5 has none.
    assert head == [key[2], key[3], key[4]] and set(cross) == {key[2], key[4]}
    assert cross[key[4]] == (items[4] | {"other_language": True}, {"melody": 3})
    # A gated head song the ungated head does not hold (no evidence there) follows the added ones; a song already
    # listed is not added again.
    assert svc._cross_head(ungated, [key[5]], keep, {key[5]})[0] == [key[2], key[4], key[5]]
    assert svc._cross_head(ungated, [key[3]], keep, {key[2], key[3], key[4]}) == ([key[3]], {})


def test_cross_head_needs_evidence_in_two_channel_lists(tmp_path):
    meta = {1: ("Seed", "Song"), 2: ("A", "Deux"), 4: ("C", "Quatre")}
    svc = api.AnySong(FakeEngine(ids=tuple(meta)), FakeDeezer(tmp_path), meta, best_head_standout=0.0,
                      languages=FakeLanguages({1: "en", 2: "fr", 4: "fr"}))
    key = {tid: api.song_key(*meta[tid]) for tid in meta}
    item = {tid: {"id": tid, "score": -0.5, "artist": meta[tid][0], "title": meta[tid][1]} for tid in (2, 4)}
    # French 2 has melody evidence and is in the sonic list too; French 4 stands in the melody list alone.
    ungated = {"melody": {key[2]: item[2], key[4]: item[4] | {"score": -0.6}},
               "sonic": {key[2]: item[2] | {"score": 0.4}}}
    head, cross = svc._cross_head(ungated, [], lambda it: svc._item_language(it) in {"unknown", "en"}, set())
    assert head == [key[2]] and cross[key[2]][1] == {"melody": 1, "sonic": 1}


# ---------------------------------------------------------------- popularity and custom match quantiles
class _FakeHead:
    """A scene head that knows no song: every head cosine is missing."""

    def seed(self, windows, track_id):
        return np.zeros((1, 2), np.float32)

    def cosines(self, seed, track_ids):
        return {}


def _pop_stump(left, right):
    """A ranker of the ``FEATURES_POP`` columns: songs with pop over 1 score ``right``, the others ``left``."""
    from soundalike.anysong.listener import FEATURES_POP, Ranker

    return Ranker(FEATURES_POP, 0.0, np.array([0]), np.array([FEATURES_POP.index("pop"), 0, 0]),
                  np.array([1.0, 0, 0]), np.array([True, True, True]), np.array([1, 1, 2]), np.array([2, 1, 2]),
                  np.array([0.0, left, right]), depth=1, meta="pop stump")


def _pop_setup(tmp_path):
    from types import SimpleNamespace

    from soundalike.anysong.listener import Popularity

    meta = LISTENER_META | {11: ("Sixth", "Sechs"), 12: ("Seventh", "Sieben")}
    engine = SonicEngine()
    engine.blend = SimpleNamespace(wp=0.7, info=dict)  # a blend with a popularity weight
    # 7 and 11 are popular, 9 has rank 0 and 3, 5, 8, 10 are not in the table.
    popularity = Popularity(np.array([7, 9, 11]), np.array([5000.0, 0.0, 800.0], np.float32))

    def service(**kw):
        kw.setdefault("ranker", _stump("fwd", -1.0, 1.0))
        return api.AnySong(engine, FakeDeezer(tmp_path), meta, scene=_listener_scene_table(), copy_score=None,
                           scene_params=SceneParams(head_min=1),
                           tempo=TempoTable(np.array([5]), np.array([120], np.float32)),
                           best_head_standout=0.0, main_scale=(0.1, 1.0), **kw)

    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0)], "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "blend": [(11, 0.47), (7, 0.44), (12, 0.2), (3, 0.46)],
           "blendz": {11: 4.0, 7: 3.0, 12: 2.5, 3: 2.0, 10: 1.0, 5: 0.5}, "related": [], "timings_ms": {},
           "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44}, "bpm": None}}
    return engine, popularity, service, res


def test_pop_ranker_reads_each_candidates_popularity(tmp_path):
    engine, popularity, service, res = _pop_setup(tmp_path)
    svc = service(ranker=_pop_stump(-1.0, 1.0), head=_FakeHead(), popularity=popularity, main_pool="sonic+blend")
    data = svc._listener(res, None, {})
    import math

    high, low = 1 / (1 + math.exp(-1)), 1 / (1 + math.exp(1))
    # Pool songs (5, 7, 10), scene songs (8, 9) and the blended ranking's own (3, 11, 12): popular ones score high;
    # rank 0 (9) and songs outside the table count as unpopular.
    assert set(data["p"]) == {3, 5, 7, 8, 9, 10, 11, 12}
    assert {t for t, p in data["p"].items() if p == pytest.approx(high)} == {7, 11}
    assert all(p == pytest.approx(low) for t, p in data["p"].items() if t not in (7, 11))
    assert svc.health()["popularity"] == {"songs": 2} and service().health()["popularity"] is None
    # A ranker that names pop cannot start without the table; one that does not ignores a table.
    with pytest.raises(ValueError, match="needs a popularity table"):
        service(ranker=_pop_stump(-1.0, 1.0), head=_FakeHead())
    plain = service()
    assert service(popularity=popularity)._listener(res, None, {})["p"] == plain._listener(res, None, {})["p"]
    # main_pool "blend" shows the blended ranking without listener data too, so it refuses a popularity weight.
    with pytest.raises(ValueError, match="popularity weight"):
        service(main_pool="blend")
    engine.blend.wp = 0.0
    assert service(main_pool="blend").main_pool == "blend"


def test_lists_without_the_listener_ranker_stay_free_of_popularity(tmp_path):
    engine, popularity, service, res = _pop_setup(tmp_path)
    svc = service(ranker=_pop_stump(-1.0, 1.0), head=_FakeHead(), popularity=popularity, main_pool="sonic+blend",
                  main_blend_weight=100.0)
    plain = service()  # no popularity table, no pop ranker, main from the sonic list
    data = svc._listener(res, None, {})
    with_listeners = svc._view(res | {"listener": data}, k=10, dedupe=True, cached=False)["results"]
    assert [x["id"] for x in with_listeners["main"]][:2] == [5, 11]  # the head, then the popular blended song

    def sound_only(view):
        return [(x["id"], x.get("basis"), x["match"]) for x in view["main"]]

    # scene=0 ("Audio only"), with or without listener data at hand: every list is the plain service's, and main is
    # the audio head (5: cover evidence) followed by the sonic list in its own order. No blended song (3, 11), no
    # popularity.
    off = svc._view(res, k=10, dedupe=True, cached=False, scene=False)["results"]
    assert off == plain._view(res, k=10, dedupe=True, cached=False, scene=False)["results"]
    assert svc._view(res | {"listener": data}, k=10, dedupe=True, cached=False, scene=False)["results"] == \
        plain._view(res | {"listener": plain._listener(res, None, {})}, k=10, dedupe=True, cached=False,
                    scene=False)["results"]
    assert [x["id"] for x in off["main"]] == [5, 10, 7] and "listeners" not in off
    assert [x["id"] for x in off["sonic"]] == [10, 5, 7]
    # An unknown artist (no listener data): the same.
    unknown = res | {"query": {k: v for k, v in res["query"].items() if k != "artist_id"}}
    assert sound_only(svc._view(unknown, k=10, dedupe=True, cached=False)["results"]) == \
        sound_only(plain._view(unknown, k=10, dedupe=True, cached=False)["results"]) == sound_only(off)


def test_custom_match_quantiles_replace_the_default_for_one_service(tmp_path):
    engine, _, service, res = _pop_setup(tmp_path)
    engine.blend.wp = 0.0
    custom = [round(0.05 * i, 2) for i in range(21)]  # a score of 0.44 is a match of 44
    plain, svc = service(), service(match_quantiles=custom)
    assert svc.sound_match(0.44) == 44 == api.sound_match(0.44, custom) and plain.sound_match(0.44) == api.sound_match(0.44)
    assert api.sound_match(0.44) == 67 and plain.match_quantiles is api.MATCH_QUANTILES  # the default is untouched
    assert svc.health()["match_quantiles"] == "custom" and plain.health()["match_quantiles"] == "default"
    view = svc._view(res, k=10, dedupe=True, cached=False)["results"]
    assert {x["id"]: x["match"] for x in view["sonic"]} == {10: 50, 5: 45, 7: 44}
    assert {x["id"]: x["match"] for x in view["main"]} == {5: 45, 10: 50, 7: 44}
    assert {x["id"]: x["match"] for x in plain._view(res, k=10, dedupe=True, cached=False)["results"]["sonic"]} == \
        {t: api.sound_match(s) for t, s in ((10, 0.5), (5, 0.45), (7, 0.44))}
    # The match floor of the blended songs reads the same quantiles: with these, the blended 11 (0.47) is a match of
    # 47 and 3 (0.46) of 46, so a floor of 47 drops 3; the default quantiles place both far above it.
    data = plain._listener(res, None, {})
    both = service(match_quantiles=custom, main_pool="sonic+blend", main_match_floor=46)
    usual = service(main_pool="sonic+blend", main_match_floor=46)
    blended = lambda s: {x["id"] for x in s._view(res | {"listener": data}, k=10, dedupe=True,  # noqa: E731
                                                  cached=False)["results"]["main"]} & {3, 11, 12}
    assert blended(both) == {3, 11} == blended(usual)
    both.main_match_floor = 47
    usual.main_match_floor = 47
    assert blended(both) == {11} and blended(usual) == {3, 11}
    for bad in (custom[:20], custom[::-1], [*custom[:20], float("nan")], "abc"):
        with pytest.raises(ValueError, match="match quantiles"):
            service(match_quantiles=bad)
    assert api.checked_match_quantiles(tuple(custom)) == tuple(custom)


# ---------------------------------------------------------------- consensus body of main
CONSENSUS_Q = [round(0.1 * i, 2) for i in range(21)]  # body score 0.1 * i shows 5 * i %


def _consensus_res(listener_data=True):
    # The setup of the main-list test (the cover 5 is the audio head; Daft Punk is the seed's artist) plus the
    # consensus bodies: (track id, body score, the five signals' ranks), best first.
    res = {"query": {"id": 1, "artist": "Daft Punk", "title": "One More Time", "source": "catalog", "artist_id": 100},
           "raw": {"melody": [(5, -1.0), (3, -2.0)], "samples": [(3, 0.1)],
                   "sonic": [(10, 0.5), (5, 0.45), (7, 0.44)]},
           "related": [], "timings_ms": {}, "vibe": {"muq": {10: 0.5, 5: 0.45, 7: 0.44, 3: 0.2}, "bpm": 120.0},
           "consensus": {
               "same": [(5, 1.6, (1, 2, 0, 1, 9)), (11, 1.5, (3, 1, 0, 40, 50)), (7, 1.4, (2, 5, 7, 300, 20)),
                        (8, 1.3, (9, 4, 0, 8, 8)), (10, 1.2, (1, 1, 1, 1, 1)), (3, 1.1, (70, 60, 0, 2, 1)),
                        (2, 1.0, (4, 4, 4, 4, 4)), (12, 0.45, (5, 5, 5, 5, 5))],
               "all": [(9, 1.7, (6, 6, 6, 6, 6)), (11, 1.5, (4, 1, 0, 41, 52))]}}
    if listener_data:
        res["listener"] = {"p": {3: 0.2, 5: 0.1, 7: 0.9, 8: 0.8, 9: 0.95, 10: 0.99},
                           "son": {3: 0.2, 5: 0.45, 7: 0.44, 8: 0.40, 9: 0.43, 10: 0.5}, "scene": [8, 9]}
    return res


def _consensus_service(tmp_path, **kw):
    meta = LISTENER_META | {11: ("Sixth", "Sechs"), 12: ("Seventh, Guest", "Sieben")}
    return api.AnySong(FakeEngine(), FakeDeezer(tmp_path), meta, scene=_listener_scene_table(), copy_score=None,
                       ranker=_stump("fwd", 0.0, 0.0), scene_params=SceneParams(head_min=1),
                       languages=FakeLanguages({1: "en", 9: "de"}), best_head_standout=0.0,
                       tempo=TempoTable(np.array([5, 7, 8, 10]), np.array([120, 120, 121, 120], np.float32)), **kw)


@pytest.mark.parametrize("listener_data", [True, False])
def test_consensus_body_follows_mains_audio_head(tmp_path, listener_data):
    res = _consensus_res(listener_data)
    svc, plain = _consensus_service(tmp_path, consensus_quantiles=CONSENSUS_Q), _consensus_service(tmp_path)
    got = svc._view(res, k=10, dedupe=True, cached=False)
    want = plain._view(res, k=10, dedupe=True, cached=False)  # no quantiles, no consensus: today's lists
    assert want == plain._view({k: v for k, v in res.items() if k != "consensus"}, k=10, dedupe=True, cached=False)
    # Every other list and the query are untouched.
    assert got["query"] == want["query"]
    assert {name: rows for name, rows in got["results"].items() if name != "main"} == \
        {name: rows for name, rows in want["results"].items() if name != "main"}
    main, old = got["results"]["main"], want["results"]["main"]
    # The head is today's (the cover 5); then the body in its order: no song of the head again (5), one song per
    # artist (Third's 7, not 8), never the seed's artist (10) or the seed's own song (2); another artist's version of
    # it (3) counts against max_versions.
    assert [(x["id"], x["basis"]) for x in main] == [(5, "audio"), (11, "consensus"), (7, "consensus"),
                                                     (3, "consensus"), (12, "consensus")]
    assert old[0]["basis"] == "audio" and {k: v for k, v in main[0].items() if k != "overall"} == \
        {k: v for k, v in old[0].items() if k != "overall"}
    assert "consensus" not in main[0] and "ranks_all" not in main[0]
    # Body rows: the raw score, its percentile as match (not the sound match), every signal's rank, list ranks.
    assert [x["consensus"] for x in main[1:]] == [1.5, 1.4, 1.1, 0.45]
    assert [x["match"] for x in main[1:]] == [75, 70, 55, 22] == \
        [api.sound_match(s, CONSENSUS_Q) for s in (1.5, 1.4, 1.1, 0.45)]
    assert main[2]["match"] != api.sound_match(0.44)
    assert main[1]["ranks_all"] == {"sound": 3, "head": 1, "playlists": 0, "melody": 40, "samples": 50}
    assert main[1]["ranks"] == {} and main[2]["ranks"] == {"sonic": 3}
    assert [x["score"] for x in main] == [round(1.0 / (api.FUSE_K + i), 5) for i in range(1, 6)]
    overall = [x["overall"] for x in main]
    assert overall == sorted(overall, reverse=True) and overall[1:] == [75, 70, 55, 22]
    # k, the language mode (each has its own body) and the version limit.
    assert [x["id"] for x in svc._view(res, k=2, dedupe=True, cached=False)["results"]["main"]] == [5, 11]
    every = svc._view(res, k=10, dedupe=True, cached=False, lang_mode="all")["results"]["main"]
    assert [x["id"] for x in every] == [5, 9, 11] and every[2]["ranks_all"]["sound"] == 4
    # Audio only (scene=0) keeps today's main.
    assert svc._view(res, k=10, dedupe=True, cached=False, scene=False) == \
        plain._view(res, k=10, dedupe=True, cached=False, scene=False)
    svc.max_versions = 0
    assert [x["id"] for x in svc._view(res, k=10, dedupe=True, cached=False)["results"]["main"]] == [5, 11, 7, 12]


def test_consensus_body_is_computed_once_per_seed_from_the_searches_base_scores(tmp_path, monkeypatch):
    class Rows(FakeRows):
        vocab = {"en": 0, "ru": 1}

    class BaseEngine(LangEngine):
        keep_base = False

        def _search(self, exclude, within):
            raw, t = super()._search(exclude, within)
            return raw | ({"base": {"melody": "m", "samples": "s"}} if self.keep_base else {}), t

        def embed_clips(self, clips):
            return {"sonic": "live windows"}, {}

        def excerpt_clips(self, mono, sr):
            return {"sonic": mono}, {}

        def embed_channel_clips(self, clips):
            return {"sonic": "clip windows"}, {}

    class FakeConsensus:
        calls = []

        def bodies(self, bases, code, **kw):
            self.calls.append((bases, code, kw))
            return {"same": [(8, 1.2, (1, 1, 0, 1, 1)), (13, 1.1, (2, 2, 2, 2, 2))], "all": [(2, 1.3, (1, 1, 1, 1, 1))]}

        def info(self):
            return {"model": "fake", "sound_weight": 0.1, "sound_cap": 5000}

    languages = FakeLanguages(RU_LABELS, {"kino": "ru"})
    with pytest.raises(ValueError, match="quantiles"):
        api.AnySong(BaseEngine(RU_SCORES), FakeDeezer(tmp_path), RU_META, consensus=FakeConsensus())
    engine = BaseEngine(RU_SCORES)
    svc = api.AnySong(engine, FakeDeezer(tmp_path), RU_META, languages=languages,
                      language_rows=Rows(languages, RU_META, RU_SCORES), consensus=FakeConsensus(),
                      consensus_quantiles=CONSENSUS_Q, excerpts=True)
    plain = api.AnySong(LangEngine(RU_SCORES), FakeDeezer(tmp_path), RU_META, languages=languages,
                        language_rows=Rows(languages, RU_META, RU_SCORES))
    assert engine.keep_base and svc.health()["consensus"]["model"] == "fake" and plain.health()["consensus"] is None
    r, before = svc.similar(1, k=5), plain.similar(1, k=5)
    # The stored seed goes in as its sonic row with its gate language's code and the searches' base scores.
    assert FakeConsensus.calls == [({"melody": "m", "samples": "s"}, 1, {"row": 0})]
    assert "base" not in r["results"] and "consensus" in r["timings_ms"]
    assert {name: rows for name, rows in r["results"].items() if name != "main"} == \
        {name: rows for name, rows in before["results"].items() if name != "main"}
    assert [(x["id"], x["basis"]) for x in r["results"]["main"]] == [(8, "consensus"), (13, "consensus")]
    # Cached: the other language mode and list length come from the same computation.
    assert _ids(svc.similar(1, k=5, lang_mode="all"), "main") == [2] and len(FakeConsensus.calls) == 1
    # A live seed: its raw sonic windows, credited artist and tempo; an unknown language is code -1.
    svc.similar(99, k=5)
    bases, code, kw = FakeConsensus.calls[-1]
    assert code == -1 and kw == {"windows": "live windows", "artist": "Daft Punk", "artist_id": None, "bpm": None}
    # A clip that comes with its indexed song: the song's row (its playlist vector, artist and tempo) with the
    # clip's windows as the audio, under the song's language. A clip alone is a live seed.
    svc.excerpt(_wav(12), hint=1)
    assert FakeConsensus.calls[-1] == ({"melody": "m", "samples": "s"}, 1, {"row": 0, "audio": "clip windows"})
    svc.excerpt(_wav(12))
    bases, code, kw = FakeConsensus.calls[-1]
    assert code == -1 and kw == {"windows": "clip windows", "artist": "", "artist_id": None, "bpm": None}
    monkeypatch.setattr(api, "EXCERPT_SEED_PLAYLISTS", False)  # the audio-only body, as measured against
    svc.excerpt(_wav(12), hint=1)
    assert set(FakeConsensus.calls[-1][2]) == {"windows", "artist", "artist_id", "bpm"}


@pytest.mark.parametrize("flags,message", [
    (["--host-tables", "head"], "needs --blend-head"),
    (["--host-tables", "sonic"], "needs a built sonic index"),
    (["--consensus-windows", "stream"], "need --consensus-model"),
    (["--resident-host-tables", "9"], "--resident-host-tables needs --host-tables or --consensus-windows stream"),
    (["--resident-host-tables", "-1"], "cannot be negative"),
])
def test_homelab_profile_flags_are_checked_before_anything_loads(tmp_path, capsys, flags, message):
    pytest.importorskip("torch")  # main imports it before it reads the flags
    with pytest.raises(SystemExit):
        api.main(["--index", str(tmp_path), *flags])
    assert message in capsys.readouterr().err


def test_health_names_the_tables_kept_in_host_memory(tmp_path):
    engine = FakeEngine()
    assert api.AnySong(engine, FakeDeezer(tmp_path), META).health()["host_tables"] == []
    engine.host_tables = ["samples", "sonic", "head"]
    assert api.AnySong(engine, FakeDeezer(tmp_path), META).health()["host_tables"] == ["samples", "sonic", "head"]


def test_health_reports_the_resident_host_tables_when_the_mode_is_on(tmp_path):
    engine = FakeEngine()
    assert api.AnySong(engine, FakeDeezer(tmp_path), META).health()["resident_host_tables"] is None

    class Record:  # what serve.resident_host_tables returns
        def info(self):
            return {"budget_gb": 9.0, "gb": 8.52, "tables": [{"table": "sonic/full.npy"}], "streamed": []}

    engine.resident = Record()
    assert api.AnySong(engine, FakeDeezer(tmp_path), META).health()["resident_host_tables"]["gb"] == 8.52


# ---------------------------------------------------------------- a part of the preview, and excerpts of own audio
def test_part_windows_follow_each_models_windowing():
    pytest.importorskip("torch")  # the embedders module imports it
    from soundalike.anysong import audio
    from soundalike.anysong.embedders import SampleIDEmb

    hop, length, count = audio.WINDOW_LAYOUT["samples"]
    assert (hop, length) == (SampleIDEmb.hop / SampleIDEmb.sr, SampleIDEmb.chunk / SampleIDEmb.sr)
    assert count == len(range(0, 30 * SampleIDEmb.sr - SampleIDEmb.chunk + 1, SampleIDEmb.hop))
    assert audio.part_windows(0, 10) == {"melody": [0], "samples": [0, 1], "sonic": [0]}
    assert audio.part_windows(10, 20) == {"melody": [1], "samples": [3, 4, 5], "sonic": [1]}
    assert audio.part_windows(20, 30) == {"melody": [2], "samples": [6, 7], "sonic": [2]}
    assert audio.part_windows(0, 20) == {"melody": [0, 1], "samples": [0, 1, 2, 3, 4, 5], "sonic": [0, 1]}
    assert audio.part_windows(12, 18)["sonic"] == [1]  # a short span is the window it lies in
    assert audio.part_windows(0, 30) == {"melody": [0, 1, 2], "samples": list(range(8)), "sonic": [0, 1, 2]}
    assert audio.window_spans(audio.part_windows(10, 20)) == {"melody": [5.0, 25.0], "samples": [9.19, 21.44],
                                                              "sonic": [10.0, 20.0]}


@pytest.mark.parametrize("text", ["", "10", "10-", "a-b", "20-10", "0-31", "10-14", "10-19.9", "-5-10", "1e1-20",
                                  "0-10-20"])
def test_parse_part_rejects_spans_outside_the_preview(text):
    with pytest.raises(api.ApiError) as err:
        api.parse_part(text)
    assert err.value.status == 400


def test_parse_part_and_preview_span():
    assert api.parse_part("10-20") == (10.0, 20.0) and api.parse_part(" 2.5-17.25 ") == (2.5, 17.25)
    assert api.preview_span(200) == (48.0, 78.0)
    assert api.preview_span(None) is None and api.preview_span(0) is None and api.preview_span(75) is None


class PartEngine(FakeEngine):
    """An engine whose stored search takes ``part`` and whose embeddings number their windows."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.indexes["sonic"] = FakeIndex(self.indexes["melody"].pos)
        self.parts, self.windows = [], None

    def search_stored(self, tid, k, part=None):
        self.parts.append(part)
        return super().search_stored(tid, k)

    def embed_clips(self, clips):
        self.calls.append(("embed",))
        return {"melody": np.arange(3)[:, None] * np.ones((3, 4)), "samples": np.arange(8)[:, None] * np.ones((8, 4)),
                "sonic": np.arange(3)[:, None] * np.ones((3, 4))}, {"embed_clews_dvi": 3.0}

    def excerpt_clips(self, mono, sr):
        self.peak = float(np.abs(mono).max())
        self.calls.append(("clips", len(mono), sr))
        return {"melody": mono, "samples": mono, "sonic": mono}, {"resample": 1.0}

    def embed_channel_clips(self, clips):
        self.calls.append(("embed_excerpt", sorted(clips)))
        return {name: np.zeros((1, 4)) for name in clips}, {"embed_clews_dvi": 3.0}

    def search_windows(self, wins, k, exclude=()):
        self.windows = {name: w[:, 0].tolist() for name, w in wins.items()}
        return super().search_windows(wins, k, exclude)

    def top_match(self, channel, windows):
        self.calls.append(("top", channel))
        return self.rows[0]


def test_part_is_off_unless_enabled(svc):
    with pytest.raises(api.ApiError) as err:
        svc.similar(1, part=(10.0, 20.0))
    assert err.value.status == 404 and svc.engine.calls == []
    assert "part" not in svc.similar(1)["query"] and "parts" not in svc.similar(1)["query"]
    assert svc.health()["parts"] is False and svc.health()["excerpts"] is False


def test_part_of_a_catalog_seed_searches_its_stored_windows_and_is_cached_apart(tmp_path):
    engine = PartEngine()
    svc = api.AnySong(engine, FakeDeezer(tmp_path), META, parts=True)
    whole = svc.similar(1)
    r = svc.similar(1, part=(10.0, 20.0))
    assert engine.parts == [None, {"melody": [1], "samples": [3, 4, 5], "sonic": [1]}]
    assert r["cached"] is False and "part" not in whole["query"]
    heard = {"melody": [5.0, 25.0], "samples": [9.19, 21.44], "sonic": [10.0, 20.0]}
    assert r["query"]["part"] == {"start": 10.0, "end": 20.0, "heard": heard}
    # Every answer says what a span may be; where the preview sits in the song needs the song's length.
    limits = {"min_s": 10.0, "max_s": 30.0, "preview_s": 30.0, "song_offset_s": None}
    assert whole["query"]["parts"] == limits and r["query"]["parts"] == limits and svc.health()["parts"] is True
    # Spans that choose the same windows share a result, and each answer echoes its own span.
    again = svc.similar(1, part=(10.0, 20.5))
    assert again["cached"] is True and svc.cached(1, (10.0, 20.5))
    assert again["query"]["part"] == {"start": 10.0, "end": 20.5, "heard": heard}
    # The whole preview is the plain seed: its cached result, never one of a part.
    whole_again = svc.similar(1, part=(0.0, 30.0))
    assert whole_again["cached"] is True and whole_again["results"] == whole["results"]
    assert whole_again["query"]["part"] == {"start": 0.0, "end": 30.0, "heard": {
        "melody": [0.0, 30.0], "samples": [0.0, 27.56], "sonic": [0.0, 30.0]}}
    assert "part" not in svc.similar(1)["query"] and "part" not in svc.results.get(1)["query"]
    assert len(engine.parts) == 2 and not svc.cached(1, (0.0, 10.0))
    # The song's length, known from a search, places the preview in the song.
    svc._know({"id": 5, "duration": 200})
    assert svc.similar(5, part=(0.0, 10.0))["query"]["parts"]["song_offset_s"] == 48.0
    svc._know({"id": 1, "duration": 80})  # too short a song for the measured place
    assert svc.similar(1)["query"]["parts"]["song_offset_s"] is None


def test_song_offset_is_known_from_the_catalogs_lengths_without_asking_deezer(tmp_path):
    from soundalike.anysong.durations import DurationTable

    table = DurationTable(np.array([1, 3, 5]), np.array([200, 80, 240]))
    svc = api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, parts=True, durations=table)

    def offset(tid, **kw):
        return svc.similar(tid, **kw)["query"]["parts"]["song_offset_s"]

    assert offset(1) == 48.0 and offset(1, part=(0.0, 10.0)) == 48.0 and offset(5) == 48.0
    assert offset(3) is None  # 80 s: shorter than anything the preview's place was measured for
    assert offset(2) is None  # the table does not have it
    assert svc.deezer.lookups == 0 and svc.deezer.searches == 0
    assert svc.health()["durations"] == {"songs": 3}
    # A length Deezer gave in any search or lookup since the start is kept, also for answers already cached and
    # after the track object itself is forgotten; it wins over the table's.
    svc._know({"id": 2, "duration": 300})
    svc._know({"id": 3, "duration": 200.0})
    svc._know({"id": 4, "duration": None})
    svc._know({"id": 6, "duration": True})
    svc.known = api.LRU(4)
    assert offset(2) == 48.0 and offset(3) == 48.0 and offset(4) is None and offset(6) is None
    svc.search("one more time")
    assert svc.lengths.get(99) == 30  # the search's hits are remembered
    # Without the table nothing is known of a catalog song that no search returned; without --parts nothing is said.
    plain = api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, parts=True)
    assert plain.similar(1)["query"]["parts"]["song_offset_s"] is None and plain.health()["durations"] is None
    assert "parts" not in api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, durations=table).similar(1)["query"]


def test_part_answers_take_the_list_parameters_and_leave_the_other_lists_alone(tmp_path):
    languages = FakeLanguages({1: "en", 2: "en", 3: "fr", 4: "en", 5: "en", 6: "en", 7: "unknown"})
    svc = api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, parts=True, languages=languages, copy_score=None)
    whole, part = svc.similar(1, k=3), svc.similar(1, k=3, part=(0.0, 10.0))
    # The fake engine ranks alike for every window choice: the lists must then be the whole preview's.
    assert part["results"] == whole["results"] and set(part["results"]) == set(whole["results"])
    assert all(len(rows) <= 3 for rows in part["results"].values())
    same = svc.similar(1, part=(0.0, 10.0))
    every = svc.similar(1, part=(0.0, 10.0), lang_mode="all", dedupe=False, scene=False)
    assert 3 not in _ids(same, "best") and 3 in _ids(every, "best")  # the language gate holds for a part
    assert 2 not in _ids(same, "melody") and 2 in _ids(every, "melody")  # and so does hiding the seed's own song
    assert every["query"]["language_mode"] == "all" and every["query"]["scene"] == "off" and every["cached"] is True


def test_part_of_a_live_seed_cuts_its_embedded_windows(tmp_path):
    engine = PartEngine()
    deezer = FakeDeezer(tmp_path)
    deezer.tracks[99]["duration"] = 240
    svc = api.AnySong(engine, deezer, META, parts=True)
    r = svc.similar(99, part=(20.0, 30.0))
    assert engine.windows == {"melody": [2.0], "samples": [6.0, 7.0], "sonic": [2.0]}
    assert r["query"]["source"] == "live" and r["query"]["part"]["heard"]["sonic"] == [20.0, 30.0]
    assert (r["query"]["part"]["start"], r["query"]["part"]["end"]) == (20.0, 30.0)
    assert r["query"]["parts"]["song_offset_s"] == 48.0
    svc.known = api.LRU(4)  # the Deezer object is forgotten: the result remembers the song's length
    assert svc.similar(99)["query"]["parts"]["song_offset_s"] == 48.0
    assert engine.windows["sonic"] == [0.0, 1.0, 2.0]


def _wav(seconds, sr=8000, channels=1, value=0.1):
    import io

    import soundfile as sf

    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    sf.write(buf, (rng.standard_normal((int(seconds * sr), channels)) * value).astype(np.float32), sr, format="WAV",
             subtype="PCM_16")
    return buf.getvalue()


def test_decode_bytes_reads_clips_in_memory_and_refuses_the_rest():
    from soundalike.anysong.audio import UnsupportedAudio, decode_bytes, decode_wav, sniff

    mono, sr = decode_bytes(_wav(6, 8000, channels=2), 30, 5)
    assert sr == 8000 and mono.shape == (48000,) and mono.dtype == np.float32
    for data, message in ((_wav(40), "longer than 30 s"), (_wav(2), "shorter than 5 s"),
                          (_wav(6, sr=4000), "sample rate"), (_wav(6, channels=3), "channel count"),
                          (_wav(6)[:40], "fmt and a data chunk"), (b"RIFF\0\0\0\0WAVEfmt ", "fmt and a data chunk")):
        with pytest.raises(ValueError, match=message):
            decode_bytes(data, 30, 5)
    # What is not audio, or not a container that is asked for, is told apart from a clip that cannot be used.
    for data in (b"not audio at all", b"", b"RIFF1234AVI LIST", b"\x7fELF" + b"\0" * 64, b"<html>", b"FORM\0\0\0\0AIFF"):
        with pytest.raises(UnsupportedAudio):
            decode_bytes(data, 30, 5)
    # A header that understates its length cannot smuggle in more audio than the limit, and one that overstates it
    # gets what is there.
    assert len(decode_bytes(_wav(30.4), 30)[0]) == 30 * 8000
    lying = bytearray(_wav(6))
    at = bytes(lying).index(b"data") + 4
    lying[at:at + 4] = (2**32 - 1).to_bytes(4, "little")
    assert len(decode_wav(bytes(lying), 30, 5)[0]) == 6 * 8000
    assert sniff(b"fLaC...") == "flac" and sniff(b"OggS....") == "ogg" and sniff(b"ID3\x04") == "mp3"
    assert sniff(b"\xff\xfb\x90\x00") == "mp3" and sniff(b"\xff\xf1\x50\x80") is None  # MPEG layer III, not AAC


@pytest.mark.parametrize("subtype,tolerance", [("PCM_U8", 2e-2), ("PCM_16", 1e-4), ("PCM_24", 1e-6), ("PCM_32", 1e-6),
                                               ("FLOAT", 1e-7), ("DOUBLE", 1e-7)])
def test_decode_wav_reads_what_libsndfile_wrote(subtype, tolerance):
    import io

    import soundfile as sf

    from soundalike.anysong.audio import decode_wav

    x = (np.random.default_rng(1).uniform(-0.9, 0.9, (8000 * 6, 2))).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, 8000, format="WAV", subtype=subtype)
    mono, sr = decode_wav(buf.getvalue(), 30, 5)
    reference = sf.read(io.BytesIO(buf.getvalue()), dtype="float32", always_2d=True)[0].mean(axis=1)
    assert sr == 8000 and mono.dtype == np.float32 and np.abs(mono - reference).max() <= tolerance
    # WAVE_FORMAT_EXTENSIBLE, which browsers and editors write for 24-bit and multichannel audio.
    buf = io.BytesIO()
    sf.write(buf, x, 8000, format="WAVEX", subtype=subtype)
    assert np.abs(decode_wav(buf.getvalue(), 30, 5)[0] - reference).max() <= tolerance


def test_decode_bytes_takes_only_the_formats_asked_for():
    import io

    import soundfile as sf

    from soundalike.anysong.audio import UnsupportedAudio, decode_bytes

    x = (np.random.default_rng(1).uniform(-0.5, 0.5, 8000 * 6)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, 8000, format="FLAC", subtype="PCM_16")
    with pytest.raises(UnsupportedAudio, match="send WAV"):
        decode_bytes(buf.getvalue(), 30, 5, formats=("wav",))
    mono, sr = decode_bytes(buf.getvalue(), 30, 5, formats=("wav", "flac"))
    assert sr == 8000 and np.abs(mono - x).max() < 1e-3
    with pytest.raises(ValueError, match="could not decode"):
        decode_bytes(b"fLaC" + b"\0" * 400, 30, 5)


def test_excerpt_clips_hold_only_the_windows_an_excerpt_fills():
    from soundalike.anysong.audio import excerpt_clips

    rates = {"melody": 16000, "samples": 16000, "sonic": 24000}

    def seconds(length):
        clips = excerpt_clips(np.arange(int(length * 8000), dtype=np.float32), 8000, rates)
        return {name: round(len(c) / rates[name], 3) for name, c in clips.items()}

    assert seconds(5) == {"melody": 20.0, "samples": 6.125, "sonic": 10.0}  # repeated to one window each
    assert seconds(10) == {"melody": 20.0, "samples": 9.188, "sonic": 10.0}
    assert seconds(15) == {"melody": 20.0, "samples": 12.25, "sonic": 20.0}  # two sound windows, 0-10 and 5-15
    assert seconds(20) == {"melody": 20.0, "samples": 18.375, "sonic": 20.0}
    assert seconds(30) == {"melody": 30.0, "samples": 27.562, "sonic": 30.0}  # the windows of a preview
    ramp = excerpt_clips(np.arange(15 * 8000, dtype=np.float32), 8000, {"sonic": 8000})["sonic"]
    assert ramp[0] == 0 and ramp[80000] == 5 * 8000 and ramp[-1] == 15 * 8000 - 1
    with pytest.raises(ValueError):
        excerpt_clips(np.zeros(0, np.float32), 8000, rates)


@pytest.fixture
def excerpt_server(tmp_path):
    queue = api.LearnQueue(tmp_path / "queue.jsonl")
    svc = api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, copy_score=None, excerpts=True, learn=queue,
                      identify_score=0.95, parts=True)
    srv = api.Server(("127.0.0.1", 0), svc, search_per_min=600, similar_per_min=600, excerpt_per_min=12,
                     cors_origin="https://yassin.app", client_header="CF-Connecting-IP", excerpt_max_bytes=600_000)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def post(srv, path, data, headers=None, method="POST"):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", data=data, method=method,
                                 headers={"Content-Type": "audio/wav"} | (headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read()
            return resp.status, dict(resp.headers), json.loads(body) if body else None
    except urllib.error.HTTPError as err:
        body = err.read()
        return err.code, dict(err.headers), json.loads(body) if body else None


def test_excerpt_ranks_a_clip_and_keeps_nothing(excerpt_server, tmp_path):
    svc = excerpt_server.service
    code, headers, body = post(excerpt_server, "/api/anysong/excerpt?k=3", _wav(12))
    assert code == 200 and headers["Cache-Control"] == "no-store"
    # The clip is recognised as a recording of song 2 (samples score 0.99 >= 0.95), which then stands for the seed:
    # it and its other releases (1 and 4) are left out.
    advert = {"min_s": 10.0, "max_s": 30.0, "preview_s": 30.0, "song_offset_s": None,
              "excerpt": {"min_s": 10.0, "max_s": 30.0, "max_bytes": 600_000}}
    assert body["query"] == {"id": 2, "artist": "Daft Punk", "title": "One More Time (Radio Edit)",
                             "source": "excerpt", "seconds": 12.0, "language": "unknown",
                             "language_mode": "same", "hidden": 0, "scene": "off", "parts": advert,
                             "identified": {"id": 2, "artist": "Daft Punk", "title": "One More Time (Radio Edit)",
                                            "score": 0.99}}
    assert [x["id"] for x in body["results"]["melody"]] == [3, 5, 7] and body["cached"] is False
    assert svc.engine.calls == [("clips", 96000, 8000), ("embed_excerpt", ["melody", "samples", "sonic"]),
                                ("top", "samples"), ("windows", (2,), api.FETCH)]
    # Clients learn of the upload from any answer, and from /healthz.
    assert get(excerpt_server, "/api/anysong/similar?id=1")[2]["query"]["parts"]["excerpt"] == advert["excerpt"]
    health = get(excerpt_server, "/healthz")[2]
    assert health["excerpts"] is True and health["excerpt"]["formats"] == ["wav"]
    # A clip the samples model does not place that surely is ranked as it is, against the whole catalog.
    svc.identify_score = 0.995
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?k=3", _wav(12))
    assert "identified" not in body["query"] and "id" not in body["query"]
    assert [x["id"] for x in body["results"]["melody"]] == [2, 3, 5]
    assert svc.engine.calls[-1] == ("windows", (), api.FETCH)
    svc.identify_score = 0.95
    assert svc.engine.peak == pytest.approx(1.0)  # the quiet clip (peak under 0.5) reaches the models at full scale
    # No file, no cached result (the one there is the GET's above), no learn-queue line: a second upload is
    # computed again.
    assert len(svc.results) == 1 and svc.results.get(1) is not None and not (tmp_path / "queue.jsonl").exists()
    assert [p.name for p in tmp_path.iterdir()] == []
    assert post(excerpt_server, "/api/anysong/excerpt", _wav(12))[2]["cached"] is False
    assert svc.health()["served"]["excerpt"] == 3


def test_excerpt_with_its_song_keeps_the_songs_identity(excerpt_server):
    svc = excerpt_server.service
    svc.languages = FakeLanguages({1: "en", 2: "en", 3: "fr", 4: "en", 5: "en", 6: "en", 7: "unknown"})
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?id=1&k=5", _wav(12))
    assert code == 200 and body["query"]["id"] == 1 and body["query"]["title"] == "One More Time"
    assert body["query"]["source"] == "excerpt" and body["query"]["language"] == "en"
    # The seed is not looked for in the samples index, it and its other releases are left out, and its language
    # gates the lists: the audio is the clip's, the identity the song's.
    assert ("top", "samples") not in svc.engine.calls and svc.engine.calls[-1] == ("windows", (1,), api.FETCH)
    assert _ids(body, "melody") == [3, 5, 7] and 3 not in _ids(body, "best")
    assert svc.deezer.lookups == 0 and svc.deezer.searches == 0
    # A song outside the catalog is asked of Deezer once (the search budget pays); one nobody knows is a 404.
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?id=99", _wav(12))
    assert code == 200 and body["query"]["id"] == 99 and body["query"]["artist"] == "Daft Punk"
    assert svc.deezer.lookups == 1 and svc.engine.calls[-1] == ("windows", (99,), api.FETCH)
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?id=12345", _wav(12))
    assert code == 404 and body["error"] == "unknown track"
    assert post(excerpt_server, "/api/anysong/excerpt?id=0", _wav(12))[0] == 400
    assert post(excerpt_server, "/api/anysong/excerpt?id=x", _wav(12))[0] == 400


def test_excerpt_lookup_errors_reach_the_caller_and_only_not_found_ranks_the_clip_alone(tmp_path):
    dz = QueryDeezer(tmp_path, tracks=NEW_SONG)
    svc = api.AnySong(PartEngine(), dz, META, copy_score=None, excerpts=True, parts=True)
    srv = api.Server(("127.0.0.1", 0), svc, search_per_min=4, similar_per_min=600, excerpt_per_min=600)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = "/api/anysong/excerpt?"
        code, _, body = post(srv, base + "artist=New%20Artist&title=Brand%20New%20Song", _wav(12))
        assert code == 200 and body["query"]["id"] == 99  # search_per_min=4 -> burst of 1: this lookup spends it
        ranked = len(svc.engine.calls)
        # The search budget is spent: the caller is told so, by title and artist and by ISRC alike. Ranking the clip
        # alone instead would drop the song's identity without a word.
        for names in ("artist=Nobody&title=Another%20Song", "isrc=GBAYE0000001&artist=Nobody&title=Another%20Song",
                      "isrc=GBAYE0000002"):
            code, headers, body = post(srv, base + names, _wav(12))
            assert code == 429 and body["error"] == "too many requests" and headers["Retry-After"]
        assert len(svc.engine.calls) == ranked and dz.searches == 1
        # A song the catalog names needs no budget.
        code, _, body = post(srv, base + "artist=Third&title=Third%20Song", _wav(12))
        assert code == 200 and body["query"]["id"] == 7
        ranked = len(svc.engine.calls)
        # Deezer down: 502, not a clip ranked alone.
        srv.limiters["/api/anysong/search"] = api.TokenBucket(600, 100)
        dz.fail = True
        code, _, body = post(srv, base + "artist=Nobody&title=Uncached%20Song", _wav(12))
        assert code == 502 and len(svc.engine.calls) == ranked
        # A name that nothing knows is the one case that ranks the clip alone, under the names given.
        dz.fail = False
        code, _, body = post(srv, base + "artist=Nobody&title=Nothing%20At%20All", _wav(12))
        assert code == 200 and "id" not in body["query"] and body["query"]["title"] == "Nothing At All"
        code, _, body = post(srv, base + "isrc=GBAYE0000003", _wav(12))
        assert code == 200 and "id" not in body["query"]
        assert svc.health()["excerpt"]["refused"] == {429: 3, 502: 1}
    finally:
        srv.shutdown()
        srv.server_close()


def test_excerpt_hints_name_the_song_to_leave_out(excerpt_server):
    svc = excerpt_server.service
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?artist=Other%20Artist&title=Different%20Song", _wav(12))
    assert code == 200 and body["query"]["id"] == 5 and body["query"]["title"] == "Different Song"
    assert svc.engine.calls[-1] == ("windows", (5,), api.FETCH) and "identified" not in body["query"]
    assert ("top", "samples") not in svc.engine.calls  # a named song is not looked for
    assert not {5, 6} & {x["id"] for x in body["results"]["melody"]}
    # A name nothing knows is no error: the clip is ranked as it is, under the names given.
    svc.deezer.tracks.clear()
    svc.deezer.search = lambda q, limit, language=None: []
    svc.identify_score = None
    code, _, body = post(excerpt_server, "/api/anysong/excerpt?artist=Nobody&title=Nothing", _wav(12))
    assert code == 200 and "id" not in body["query"] and body["query"]["artist"] == "Nobody"
    assert post(excerpt_server, "/api/anysong/excerpt?isrc=nope", _wav(12))[0] == 400


@pytest.mark.parametrize("path,data,status", [
    pytest.param("/api/anysong/excerpt", b"", 411, id="empty-body-411"),
    # Explicit ids: the default id of a raw bytes body is its repr, and Windows
    # cannot put an environment variable (pytest's PYTEST_CURRENT_TEST) past
    # 32767 characters.
    pytest.param("/api/anysong/excerpt", b"x" * 600_001, 413, id="body-over-max-bytes-413"),
    pytest.param("/api/anysong/excerpt", b"garbage" * 100, 415, id="unknown-bytes-415"),
    pytest.param("/api/anysong/excerpt", b"\x7fELF" + b"\0" * 5000, 415, id="elf-magic-415"),
    ("/api/anysong/excerpt", "flac", 415),
    ("/api/anysong/excerpt", "truncated", 422),
    ("/api/anysong/excerpt", "long", 422),
    ("/api/anysong/excerpt", "short", 422),
    ("/api/anysong/excerpt", "silent", 422),
    ("/api/anysong/excerpt?lang=xx", "ok", 400),
    ("/api/anysong/excerpt?k=0", "ok", 400),
    ("/api/anysong/excerpt?a=1&b=2&c=3&d=4&e=5&f=6&g=7&h=8&i=9&j=10", "ok", 400),
    ("/api/anysong/similar?id=1", "ok", 404),
])
def test_excerpt_errors(excerpt_server, path, data, status):
    import io

    import soundfile as sf

    def flac():
        buf = io.BytesIO()
        sf.write(buf, np.zeros(8000 * 12, np.float32) + 0.1, 8000, format="FLAC", subtype="PCM_16")
        return buf.getvalue()

    clips = {"long": lambda: _wav(31, sr=8000), "short": lambda: _wav(9), "silent": lambda: _wav(12, value=0.0),
             "ok": lambda: _wav(12), "flac": flac, "truncated": lambda: _wav(12)[:30]}
    svc = excerpt_server.service
    before = list(svc.engine.calls)
    code, headers, body = post(excerpt_server, path, clips[data]() if isinstance(data, str) else data)
    assert code == status and body["ok"] is False and body["error"] and headers["Cache-Control"] == "no-store"
    assert svc.engine.calls == before  # nothing reached the models
    assert svc.pending.acquire(blocking=False)  # no slot is left taken
    svc.pending.release()
    with svc.excerpt_turn():  # nor the excerpt turn
        pass
    if path.startswith("/api/anysong/excerpt"):
        assert svc.health()["excerpt"]["refused"] == {status: 1}


def test_excerpt_has_its_own_rate_limit_and_cors_preflight(excerpt_server):
    ip = {"CF-Connecting-IP": "203.0.113.9"}
    codes = [post(excerpt_server, "/api/anysong/excerpt", _wav(12), ip) for _ in range(4)]
    assert [code for code, _, _ in codes] == [200, 200, 200, 429]  # excerpt_per_min=12 -> burst of 3
    assert codes[-1][1]["Retry-After"] == "5"  # one more in 60 / 12 seconds
    assert get(excerpt_server, "/api/anysong/similar?id=1", ip)[0] == 200  # the other budgets are untouched
    code, headers, _ = post(excerpt_server, "/api/anysong/excerpt", None, method="OPTIONS")
    assert code == 204 and headers["Access-Control-Allow-Origin"] == "https://yassin.app"
    assert "POST" in headers["Access-Control-Allow-Methods"]
    assert post(excerpt_server, "/api/anysong/similar", None, method="OPTIONS")[0] == 404


def test_excerpt_takes_one_clip_at_a_time_and_does_not_wait_long_for_the_engine(excerpt_server, monkeypatch):
    svc = excerpt_server.service

    def send(client):  # each from another address: the per-client budget is not what is tested here
        return post(excerpt_server, "/api/anysong/excerpt", _wav(12), {"CF-Connecting-IP": f"203.0.113.{client}"})

    with svc.excerpt_turn():  # another clip is being read or ranked
        code, headers, body = send(1)
    assert code == 503 and headers["Retry-After"] == "2" and "another clip" in body["error"]
    assert svc.engine.calls == []  # refused before the upload was decoded
    assert send(2)[0] == 200
    # The engine is busy with other requests for longer than an excerpt waits: 503, and the turn is given back.
    monkeypatch.setattr(api, "EXCERPT_WAIT_SECONDS", 0.2)
    svc.gpu.acquire()
    try:
        code, headers, body = send(3)
    finally:
        svc.gpu.release()
    assert code == 503 and headers["Retry-After"] == "2" and "busy" in body["error"]
    assert send(4)[0] == 200
    assert svc.health()["excerpt"]["refused"] == {503: 2}


def test_excerpt_upload_that_stalls_or_has_no_length_is_dropped(excerpt_server, monkeypatch):
    import socket

    monkeypatch.setattr(api, "EXCERPT_READ_SECONDS", 0.5)

    def raw(headers, sent=b""):
        with socket.create_connection(("127.0.0.1", excerpt_server.server_address[1]), timeout=10) as sock:
            sock.sendall(b"POST /api/anysong/excerpt HTTP/1.1\r\nHost: x\r\n" + headers + b"\r\n" + sent)
            answer = b""
            while chunk := sock.recv(65536):
                answer += chunk
        return answer.decode()

    import time

    started = time.monotonic()
    answer = raw(b"Content-Length: 200000\r\n", _wav(12)[:1000])  # 1 KB of 200 KB, then silence
    assert " 408 " in answer.splitlines()[0] and "Connection: close" in answer
    assert time.monotonic() - started < 5
    answer = raw(b"Transfer-Encoding: chunked\r\n", b"5\r\nhello\r\n0\r\n\r\n")
    assert " 411 " in answer.splitlines()[0]
    svc = excerpt_server.service
    assert svc.engine.calls == [] and svc.health()["excerpt"]["refused"] == {408: 1, 411: 1}
    assert post(excerpt_server, "/api/anysong/excerpt", _wav(12))[0] == 200  # the turn was given back


@pytest.mark.parametrize("path,size,status", [
    ("/api/anysong/excerpt", 8 * 2**20, 413),      # over the limit: refused before a byte of the body is read
    ("/api/anysong/excerpt?k=0", 8 * 2**20, 400),  # within the limit, refused on its parameters
    ("/api/anysong/similar", 8 * 2**20, 404),      # nothing else takes a body
    ("/api/anysong/excerpt", None, 411),           # chunked: a body of unknown length
])
def test_a_refused_body_that_is_not_read_ends_with_the_answer_not_a_reset(excerpt_server, path, size, status):
    """A refused body over ``POST_SKIM_BYTES`` (or a chunked one) is not read. Closed at once, the system answers the
    unread data with a reset, and a proxy that is still sending the body can lose the answer (Caddy gave 502 or an
    empty reply about half the time). The answer must come with a clean end, and the upload must not be cut off."""
    import socket

    excerpt_server.service.excerpt_max_bytes = 12 * 2**20 if status == 400 else 600_000
    head = f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\n"
    if size is None:
        head += "Transfer-Encoding: chunked\r\n"
        body = b"10000\r\n" + b"\0" * 65536 + b"\r\n"
        body = body * 128 + b"0\r\n\r\n"  # 8 MiB in chunks of 64 KiB
    else:
        head += f"Content-Length: {size}\r\n"
        body = b"\0" * size
    sent = []
    with socket.create_connection(("127.0.0.1", excerpt_server.server_address[1]), timeout=5) as sock:
        sock.sendall((head + "\r\n").encode())

        def upload():  # as a proxy does: the body goes on while the answer comes back
            try:
                sock.sendall(body)
                sent.append(True)
            except OSError:
                sent.append(False)

        writer = threading.Thread(target=upload)
        writer.start()
        answer = b""
        while chunk := sock.recv(65536):  # a reset ends this with ConnectionResetError
            answer += chunk
        writer.join(5)
    head, _, payload = answer.decode().partition("\r\n\r\n")
    assert f" {status} " in head.splitlines()[0] and "Connection: close" in head
    assert json.loads(payload)["ok"] is False
    assert sent == [True]  # the rest of the body was read, not reset


def test_excerpt_requests_leave_no_names_in_the_log(excerpt_server, capsys):
    path = "/api/anysong/excerpt?artist=Secret%20Artist&title=Secret%20Title&id=5"
    assert post(excerpt_server, path, _wav(12))[0] == 200
    assert post(excerpt_server, path, b"junk")[0] == 415
    assert post(excerpt_server, path, None, method="OPTIONS")[0] == 204
    log = capsys.readouterr().out
    assert log.count('"POST /api/anysong/excerpt HTTP/1.1"') == 2 and '"OPTIONS /api/anysong/excerpt HTTP/1.1"' in log
    assert "Secret" not in log and "id=5" not in log and "?" not in log


def test_excerpts_need_parts_and_known_formats(tmp_path, capsys):
    with pytest.raises(ValueError, match="excerpt formats"):
        api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, excerpts=True, excerpt_formats=("wav", "aiff"))
    with pytest.raises(ValueError, match="excerpt formats"):
        api.AnySong(PartEngine(), FakeDeezer(tmp_path), META, excerpts=True, excerpt_formats=())
    # Without --parts there is no query.parts for the advert to sit in: the engine refuses to start that way.
    pytest.importorskip("torch")
    with pytest.raises(SystemExit):
        api.main(["--index", "nowhere", "--excerpts"])
    assert "--excerpts needs --parts" in capsys.readouterr().err


def test_excerpt_route_is_off_unless_enabled(server):
    assert post(server, "/api/anysong/excerpt", _wav(6))[0] == 404
    assert post(server, "/api/anysong/excerpt", None, method="OPTIONS")[0] == 404
    assert "excerpt" not in server.service.health()["served"]
    code, _, body = get(server, "/api/anysong/similar?id=1&part=0-10")
    assert code == 404 and "not enabled" in body["error"]
    assert get(server, "/api/anysong/similar?id=1&part=nope")[0] == 400


def test_part_off_answers_before_any_lookup_is_spent(server):
    code, _, body = get(server, "/api/anysong/similar?title=Third%20Song&artist=Nobody&part=0-10")
    assert code == 404 and "not enabled" in body["error"] and server.service.deezer.searches == 0
    assert get(server, "/healthz")[2]["parts"] is False


@pytest.fixture
def part_server(tmp_path):
    svc = api.AnySong(PartEngine(), FakeDeezer(tmp_path, tracks=NEW_SONG), META, copy_score=None, parts=True)
    srv = api.Server(("127.0.0.1", 0), svc, search_per_min=600, similar_per_min=8, cors_origin="https://yassin.app",
                     client_header="CF-Connecting-IP")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_http_part_is_advertised_validated_and_limited_like_a_new_ranking(part_server):
    health = get(part_server, "/healthz")[2]
    assert health["parts"] is True and health["excerpts"] is False
    ip = {"CF-Connecting-IP": "203.0.113.7"}
    code, _, body = get(part_server, "/api/anysong/similar?id=1&part=10-20&k=3&lang=all&scene=0&dedupe=0", ip)
    assert code == 200 and body["cached"] is False and len(body["results"]["melody"]) == 3
    assert body["query"]["part"] == {"start": 10.0, "end": 20.0, "heard": {
        "melody": [5.0, 25.0], "samples": [9.19, 21.44], "sonic": [10.0, 20.0]}}
    assert body["query"]["parts"] == {"min_s": 10.0, "max_s": 30.0, "preview_s": 30.0, "song_offset_s": None}
    assert body["query"]["language_mode"] == "all" and body["query"]["scene"] == "off"
    # The whole preview and each new span are rankings of their own for the limiter (similar_per_min=8: burst of 2);
    # a span that picks windows already ranked is free, as any cached answer.
    whole = get(part_server, "/api/anysong/similar?id=1", ip)
    assert whole[0] == 200 and whole[2]["cached"] is False and "part" not in whole[2]["query"]
    assert get(part_server, "/api/anysong/similar?id=1&part=20-30", ip)[0] == 429
    assert [get(part_server, "/api/anysong/similar?id=1&part=10-20.4&k=5", ip)[0] for _ in range(3)] == [200] * 3
    assert get(part_server, "/api/anysong/similar?id=1&part=0-30", ip)[2]["cached"] is True
    # A span that cannot be is refused before the song is looked up.
    named = "/api/anysong/similar?title=Brand%20New%20Song&artist=New%20Artist"
    for span in ("5-9", "0-9.99", "25-35", "20-10", "x"):
        code, _, body = get(part_server, f"{named}&part={span}")
        assert code == 400 and "at least 10 apart" in body["error"]
    assert part_server.service.deezer.searches == 0
    # A song named by title and artist takes a span too.
    code, _, body = get(part_server, f"{named}&part=0-10")
    assert code == 200 and body["query"]["source"] == "live" and body["query"]["part"]["heard"]["sonic"] == [0.0, 10.0]


def test_parts_alone_do_not_open_the_excerpt_route(part_server):
    assert post(part_server, "/api/anysong/excerpt", _wav(6))[0] == 404
    assert post(part_server, "/api/anysong/excerpt", None, method="OPTIONS")[0] == 404
    assert post(part_server, "/api/anysong/excerpt?title=x&artist=y", _wav(12))[0] == 404
    assert "excerpt" not in part_server.service.health()["served"]


def test_production_unit_serves_parts_and_wav_excerpts_but_no_identification():
    from pathlib import Path

    unit = (Path(__file__).parents[1] / "deploy" / "homelab" / "soundalike-anysong.service").read_text(encoding="utf-8")
    start = unit[unit.index("ExecStart="):unit.index("\nRestart=")]
    words = start.replace("\\\n", " ").split()
    flags = [word for word in words if word.startswith("--")]
    assert "--parts" in flags and len(flags) == len(set(flags))
    # Clips of the listener's audio: on, six a minute for a client, 6 MB at most, WAV alone (the default: no
    # decoder library on bytes anyone can send), and never named from the samples index.
    assert "--excerpts" in flags and words[words.index("--excerpt-per-min") + 1] == "6"
    assert words[words.index("--excerpt-max-mb") + 1] == "6"
    assert not [flag for flag in flags if flag.startswith(("--excerpt-formats", "--identify", "--part-sound"))]


def test_identify_score_cannot_be_set_without_excerpts(capsys):
    pytest.importorskip("torch")
    with pytest.raises(SystemExit):
        api.main(["--index", "nowhere", "--identify-score", "0.55"])
    assert "--identify-score" in capsys.readouterr().err


def test_the_seeds_own_song_is_hidden_under_another_spelling_of_its_names(tmp_path):
    # Deezer names the live seed with the accent; the catalog's releases of the song are spelled without it.
    meta = {1: ("Khruangbin", "Maria Tambien (Live at Sydney Opera House)"), 2: ("Khruangbin", "Mary Always"),
            3: ("Other Band", "Maria Tambi\u00e9n"), 4: ("The Khruangbin", "MARIA TAMBIE\u0301N - Remastered"),
            5: ("Other Artist", "Different Song")}
    seed = {99: {"id": 99, "title": "Maria Tambi\u00e9n", "artist": {"name": "Khruangbin"}, "album": {},
                 "duration": 200, "preview": "u"}}
    engine = FakeEngine(ids=tuple(meta), rows=[(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6), (5, 0.5)])
    svc = api.AnySong(engine, FakeDeezer(tmp_path, tracks=seed), meta, copy_score=None)
    r = svc.similar(99)
    # Its own song goes, whatever the spelling; the artist's other song and another artist's version stay.
    assert _ids(r, "melody") == [2, 3, 5] and _ids(r, "best") == [2, 3, 5]
    assert _ids(svc.similar(99, dedupe=False), "melody") == [1, 2, 3, 4, 5]
    # A catalog seed spelled without the accent hides the accented releases the same way.
    assert _ids(svc.similar(1), "melody") == [2, 3, 5]
    # Names that differ in more than spelling are other songs, and other songs keep their own releases apart.
    assert _ids(svc.similar(2), "melody") == [1, 3, 4, 5]


def test_engine_part_of_a_stored_seed_matches_a_live_search_on_those_windows():
    pytest.importorskip("torch")
    from soundalike.anysong import serve
    from soundalike.anysong.audio import part_windows

    rng = np.random.default_rng(4)
    ids = np.arange(500, 560, dtype=np.int64)
    eng = serve.Engine.__new__(serve.Engine)
    eng.device, eng.indexes, eng.channels = "cpu", {}, []
    raw = {}
    for name, count in (("melody", 3), ("samples", 8), ("sonic", 3)):
        ch = serve.CHANNELS[name]
        raw[name] = rng.standard_normal((len(ids), count, 16)).astype(np.float16)
        eng.channels.append(ch)
        eng.indexes[name] = serve.ChannelIndex.from_windows(ch, ids, raw[name])
    tid, part = int(ids[11]), part_windows(10, 20)
    stored, _ = eng.search_stored(tid, 10, part=part)
    live, _ = eng.search_windows({n: w[11][part[n]] for n, w in raw.items()}, 10, [tid])
    whole, _ = eng.search_stored(tid, 10)
    for name in raw:
        assert [t for t, _ in stored[name]] == [t for t, _ in live[name]]
        np.testing.assert_allclose([s for _, s in stored[name]], [s for _, s in live[name]], atol=2e-3)
    assert [t for t, _ in stored["sonic"]] != [t for t, _ in whole["sonic"]]
    scores = eng.score_tracks("sonic", ids[:5], query_track=tid, part=part["sonic"])
    assert scores == pytest.approx(eng.score_tracks("sonic", ids[:5], windows=raw["sonic"][11][part["sonic"]]),
                                   abs=2e-3)
    # The best song of the whole index for a clip of a stored song is that song.
    best = eng.top_match("sonic", raw["sonic"][11][:1])
    assert best[0] == tid and best[1] == pytest.approx(1.0, abs=2e-3)
