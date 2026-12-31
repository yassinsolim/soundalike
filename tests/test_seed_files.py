"""Seed files as Windows editors, Excel and PowerShell write them."""

from __future__ import annotations

import pytest

from soundalike.dataset import load_bundled_dataset
from soundalike.profile import read_seed_file

ENCODINGS = ["utf-8", "utf-8-sig", "utf-16"]


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_text_seed_file(tmp_path, encoding):
    path = tmp_path / "seeds.txt"
    path.write_text("One Dance - Drake\nDéjà Vu - Beyoncé\n", encoding=encoding)
    assert read_seed_file(path) == [("One Dance", "Drake"), ("Déjà Vu", "Beyoncé")]


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_csv_seed_file(tmp_path, encoding):
    path = tmp_path / "seeds.csv"
    path.write_text("title,artist\nOne Dance,Drake\n", encoding=encoding)
    assert read_seed_file(path) == [("One Dance", "Drake")]


def test_csv_blank_artist_is_unknown_and_na_titles_are_songs(tmp_path):
    path = tmp_path / "seeds.csv"
    path.write_text("title,artist\nOne Dance,\nNA,Someone\nNone,Someone\n", encoding="utf-8")
    assert read_seed_file(path) == [
        ("One Dance", None), ("NA", "Someone"), ("None", "Someone"),
    ]


def test_blank_title_matches_nothing():
    dataset = load_bundled_dataset()
    assert dataset.find_all("") == []
    assert dataset.find_all("   ") == []
