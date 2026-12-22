"""Regression tests for the crawler's performer-independent key of classical works."""

import pytest

from soundalike.anysong.crawl import pick_tracks, work_key


def song(tid, artist_id, name, title):
    return {"id": tid, "title": title, "rank": 500_000, "duration": 200, "readable": True,
            "preview": f"https://cdn.test/{tid}.mp3", "artist": {"id": artist_id, "name": name},
            "album": {"id": tid * 10}}


@pytest.mark.parametrize("title", ["Opium", "Opinion", "Opiate", "Woo Ice", "KV Vibes"])
def test_two_artists_keep_their_own_song_of_the_same_title(title):
    taken = set()
    first = pick_tracks(1, [song(10, 1, "One", title)], taken, set(), 5, 0)
    second = pick_tracks(2, [song(20, 2, "Two", title)], taken, set(), 5, 0)
    assert [row["id"] for row in first + second] == [10, 20]


@pytest.mark.parametrize("title", [
    "Nocturne, Op. 9 No. 2", "Nocturne, Op.9", "Nocturne, Op 9", "Quartet, Op. XV", "Cello Suite, BWV 1007",
    "Sonata, Hob. XVI:52", "Sonata, Hob XVI/52", "Trumpet Concerto, Hob. VIIe:1", "Sonata, K. 545", "Sonata, KV 545",
    "Für Elise, WoO 59", "Concerto, RV 315", "Suite, HWV 348", "Concerto, Sz. 116", "Sonata, D. 960",
])
def test_a_catalogue_numbered_work_is_taken_once_across_performers(title):
    assert work_key(title)
    taken = set()
    assert pick_tracks(1, [song(10, 1, "One", title)], taken, set(), 5, 0)
    assert pick_tracks(2, [song(20, 2, "Two", title)], taken, set(), 5, 0) == []
