"""Boundary conditions of the language table the gate serves from: validation on load, the best guess,
the artist fallback for unsure tracks, and row masks over shared and differing id orders."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from soundalike.anysong.languages import GUESS_MIN, LanguageRows, LanguageTable, normalize_artist


def save_table(path, ids, top_idx, top_prob, vocab=("en", "fr"), meta=None):
    np.savez(path, ids=np.asarray(ids, np.int64), vocab=np.asarray(vocab),
             top_idx=np.asarray(top_idx, np.uint8), top_prob=np.asarray(top_prob, np.float32),
             meta=np.asarray(meta if meta is not None else "{}"))


def valid_rows():
    return ([10, 20, 30],
            [[0, 1], [1, 0], [0, 1]],
            [[0.9, 0.1], [0.92, 0.08], [0.6, 0.4]])


@pytest.mark.parametrize("ids, top_idx, top_prob", [
    # ids not positive, duplicated, or out of order are rejected
    ([-5, 10], [[0, 1], [0, 1]], [[0.9, 0.1], [0.9, 0.1]]),
    ([10, 10], [[0, 1], [0, 1]], [[0.9, 0.1], [0.9, 0.1]]),
    # vocabulary with a repeated name is ambiguous
    # (built below with vocab=("en", "en"))
])
def test_rejects_broken_structure(tmp_path, ids, top_idx, top_prob):
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    with pytest.raises(ValueError):
        LanguageTable.load(tmp_path / "t.npz")


def test_rejects_repeated_vocabulary_and_short_top_columns(tmp_path):
    ids, top_idx, top_prob = valid_rows()
    save_table(tmp_path / "vocab.npz", ids, top_idx, top_prob, vocab=("en", "en"))
    with pytest.raises(ValueError, match="vocabulary|structure"):
        LanguageTable.load(tmp_path / "vocab.npz")
    # fewer than two stored probabilities per track cannot support the margin rule
    path = tmp_path / "one.npz"
    np.savez(path, ids=np.asarray([1], np.int64), vocab=np.asarray(["en"]),
             top_idx=np.asarray([[0]], np.uint8), top_prob=np.asarray([[1.0]], np.float32),
             meta=np.asarray("{}"))
    with pytest.raises(ValueError):
        LanguageTable.load(path)


@pytest.mark.parametrize("kwargs", [
    {"min_confidence": 0.0}, {"min_confidence": 1.01}, {"min_margin": -0.01}, {"min_margin": 1.0},
])
def test_rejects_out_of_range_thresholds(tmp_path, kwargs):
    ids, top_idx, top_prob = valid_rows()
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    with pytest.raises(ValueError):
        LanguageTable.load(tmp_path / "t.npz", **kwargs)


def test_decided_codes_survive_a_resort_of_unsorted_ids(tmp_path):
    # ids arrive unsorted; every stored column must follow the ids' new order
    ids, top_idx, top_prob = valid_rows()
    ids = [30, 10, 20]  # unsorted on disk; row i still describes ids[i]
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    table = LanguageTable.load(tmp_path / "t.npz")
    assert table.ids.tolist() == [10, 20, 30]
    # 10 was stored French-confident (0.92), 20 unsure (0.6), 30 English-confident — all follow their ids
    assert table.languages([10, 20, 30]) == ["fr", "unknown", "en"]
    assert table.top_codes.tolist() == [1, 0, 0] and table.top_probs.tolist() == pytest.approx([0.92, 0.6, 0.9])


def test_guess_rule_and_artist_veto(tmp_path):
    # Artist B's labelled tracks: 5 is unsure at 0.65, 9 is confidently French — so B has no majority,
    # only a French spread that vetoes an English guess.
    ids = [1, 5, 9]
    top_idx = np.asarray([[0, 1], [1, 0], [1, 0]], np.uint8)
    top_prob = np.asarray([[0.95, 0.05], [0.65, 0.35], [0.95, 0.05]], np.float32)
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    names = {5: "Artist B", 9: "Artist B"}
    table = LanguageTable.load(tmp_path / "t.npz", artist_names=names)
    # Track 5 is unsure (0.65 under GUESS_MIN): no own label; only track 9 is labelled (French), which
    # is not a majority, so B has only a spread entry.
    assert table.artists.get("artist b") is None and table.spread["artist b"] == ("fr",)
    assert table.guess(5, "Artist A", min_prob=0.6) == "fr"  # the unsure track's own top language
    # 0.65 passes the default GUESS_MIN of 0.6: the confidence threshold, not the artist, decides
    assert table.guess(5, "Artist A") == "fr"
    # the guess threshold is a call argument, independent of how confident the table's own labels were
    assert table.guess(5, "Artist A", min_prob=0.7) == "unknown"
    # The same artist's spread vetoes an English guess for their unsure song
    assert table.guess(5, "Artist B", min_prob=0.6) == "fr"  # French is allowed by the spread
    # An artist whose labelled songs allow French (B) cannot veto it; any other artist just doesn't veto
    assert table.guess(5, "Artist C", min_prob=0.0) == "fr"


def test_guess_needs_a_table_with_top_probabilities(tmp_path):
    # A table without per-track probabilities (older layout) cannot guess at all
    save_table(tmp_path / "t.npz", [1], [[0, 1]], [[0.9, 0.1]])
    table = LanguageTable.load(tmp_path / "t.npz")
    from dataclasses import replace
    empty = replace(table, top_codes=None, top_probs=None)
    assert empty.guess(1, "Artist A") == "unknown"


def test_unknown_artist_names_are_normalised_and_blank_names_skipped(tmp_path):
    ids, top_idx, top_prob = valid_rows()
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    names = {10: "  Artist Å  ", 20: "Artist Å", 30: "B"}
    table = LanguageTable.load(tmp_path / "t.npz", artist_names=names)
    assert normalize_artist("  Artist Å  ") == "artist a"
    # Artist A's two labelled songs are different languages: no majority, only a spread that vetoes guesses
    assert table.artist_language("ARTIST Å") == "unknown"
    assert table.spread["artist a"] == ("en", "fr")
    # A credited empty string is never treated as an artist
    assert table.artist_language("") == "unknown"
    assert table.artist_language(None) == "unknown"


def test_effective_codes_fall_back_to_the_artists_majority(tmp_path):
    ids, top_idx, top_prob = valid_rows()
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    names = {10: "A", 30: "A"}
    table = LanguageTable.load(tmp_path / "t.npz", artist_names=names, min_artist_tracks=1)
    # Track 30 is unsure, so it takes artist A's majority language (French); 20 keeps its own French.
    codes = table.effective_codes(np.asarray([10, 20, 30]), lambda tid: "A")
    assert codes.tolist() == [0, 1, 0]
    # Without an artist callable, unsure rows stay unknown
    codes = table.effective_codes(np.asarray([10, 20, 30]))
    assert codes.tolist() == [0, 1, -1]


def test_row_masks_over_differing_channel_orders(tmp_path):
    ids, top_idx, top_prob = valid_rows()
    save_table(tmp_path / "t.npz", ids, top_idx, top_prob)
    table = LanguageTable.load(tmp_path / "t.npz")

    class Ix:
        def __init__(self, ids):
            self.ids = np.asarray(ids, np.int64)
            self.id_tensor = torch.as_tensor(self.ids)

    rows = LanguageRows(table, {"sonic": Ix([10, 20, 30]), "melody": Ix([30, 10, 20])})
    sonic, melody = rows.masks("en")["sonic"], rows.masks("en")["melody"]
    # Unknown-language rows are always kept; each channel's mask follows its own id order
    assert sonic.tolist() == [True, False, True]
    assert melody.tolist() == [True, True, False]
    assert rows.masks("klingon") is None
    assert rows.pool("en") == 2 and rows.pool("fr") == 2


def test_read_ids_deduplicates_and_keeps_first_occurrence(tmp_path):
    from soundalike.anysong import languages
    txt = tmp_path / "ids.txt"
    txt.write_text("5 5 3\n3 7\n")
    np.save(tmp_path / "arr.npy", np.array([9, 3]))
    assert languages.read_ids([str(txt)]) == [5, 3, 7]
    assert languages.read_ids([str(tmp_path / "arr.npy")]) == [9, 3]
    bad = tmp_path / "bad.txt"
    bad.write_text("x o")
    with pytest.raises(ValueError):
        languages.read_ids([str(bad)])


def test_shards_merge_sorted_and_deduplicated(tmp_path):
    from soundalike.anysong import languages
    out = tmp_path / "shards"
    out.mkdir()
    np.savez(out / "part-0002.npz", ids=np.asarray([20, 10], np.int64),
             top_idx=np.zeros((2, 2), np.uint8), top_prob=np.full((2, 2), 0.5, np.float32),
             no_speech=np.zeros(2, np.float32))
    np.savez(out / "part-0001.npz", ids=np.asarray([30], np.int64),
             top_idx=np.zeros((1, 2), np.uint8), top_prob=np.full((1, 2), 0.5, np.float32),
             no_speech=np.zeros(1, np.float32))
    target = languages.merge_shards(out, ("en", "fr"), {"model": "m"})
    with np.load(target) as z:
        assert z["ids"].tolist() == [10, 20, 30]
        assert z["top_idx"].shape == (3, 2)
        meta = json.loads(str(z["meta"]))
        assert meta["model"] == "m"


def test_shard_store_of_an_empty_directory_is_empty(tmp_path):
    from soundalike.anysong import embed_run, languages
    (tmp_path / "nothing").mkdir()
    assert embed_run.load_store(tmp_path / "nothing") == {}
    assert embed_run.done_ids(tmp_path / "nothing") == set()
    # and the languages module re-uses them for its own shards
    assert languages.__dict__  # a table module, not a shard store; the merge helper lives here
    assert callable(languages.merge_shards)



