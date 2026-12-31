"""The evaluation suite's numbers must describe the songs that were really recommended."""

from __future__ import annotations

import pytest

from soundalike.ml.eval_suite import infer_scene, run_eval


class Recommender:
    def __init__(self, songs, results):
        self.titles = [title for title, _ in songs]
        self.artists = [artist for _, artist in songs]
        self.results = [{"title": title, "artist": artist} for title, artist in results]
        self.asked = []

    def recommend(self, row, n, **_):
        self.asked.append(row)
        return {"results": self.results[:n]}


def test_top5_rates_ignore_results_below_the_fifth():
    seed = ("Midnight City", "M83", "electronic")
    top5 = [(f"Song {i}", f"Artist {i}") for i in range(5)]
    below = [("Midnight City (Karaoke Version)", "M83")] * 5
    report = run_eval(Recommender([seed[:2]], top5 + below), n=10, seeds=[seed])
    assert (report.junk_rate, report.mashup_rate, report.same_artist_rate) == (0, 0, 0)


@pytest.mark.parametrize("title, artist", [
    ("Therapy", "Someone New"),
    ("Wrapped Up", "Someone New"),
    ("Trapped", "Someone New"),
    ("Platinum", "Someone New"),
])
def test_a_genre_inside_another_word_is_not_a_scene(title, artist):
    assert infer_scene(title, artist) is None


@pytest.mark.parametrize("title, scene", [
    ("Trap Nation Mix", "rap"),
    ("Best of R&B", "rnb"),
    ("Metalcore Anthems", "metal"),
    ("Afrobeat Party", "afrobeats"),
    ("Lo-fi (Jazz)", "jazz"),
])
def test_a_genre_as_a_word_is_a_scene(title, scene):
    assert infer_scene(title, "Someone New") == scene


def test_a_japanese_seed_is_looked_up_by_its_own_name():
    songs = [("真夜中のドア", "松原みき"), ("プラスティック・ラブ", "竹内まりや")]
    seed = (*songs[1], "city_pop")
    recommender = Recommender(songs, [("Stay With Me", "Miki Matsubara"), ("駅", "竹内まりや")])

    report = run_eval(recommender, seeds=[seed])

    assert recommender.asked == [1]
    assert report.results[0].same_artist_flags == [False, True]


def test_a_japanese_seed_that_is_not_in_the_index_is_reported_missing():
    songs = [("Blinding Lights", "The Weeknd")]
    report = run_eval(Recommender(songs, songs), seeds=[("夜に駆ける", "YOASOBI", "jpop"), ("駅", "竹内まりや", "city_pop")])
    assert report.n_found == 0
