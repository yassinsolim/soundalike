"""Regressions in the any-song research tools: dump extraction, index rebuilds, duration tables and evaluators."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soundalike.anysong import durations, mb_extract


def _table(folder: Path, name: str, *rows) -> None:
    (folder / name).write_text("".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8", newline="\n")


def _recording(rid: int, title: str, video: str = "f"):
    return rid, f"mbid{rid}", title, 7, 180000, "", 0, "now", video


@pytest.fixture
def dump(tmp_path):
    """Work 1: recordings 1 (original) and 2 (linked both plainly and as a cover). Work 2: its only original is a video."""
    folder = tmp_path / "mbdump"
    folder.mkdir()
    _table(folder, "link_type",
           (10, "", "", "perf", "recording", "work", "performance", "", "a", "b"),
           (11, "", "", mb_extract.SAMPLES_MATERIAL, "recording", "recording", "samples material", "", "a", "b"))
    _table(folder, "link_attribute_type", (5, "", "", "", "", "cover"))
    _table(folder, "link", (100, 10), (101, 10), (102, 11))
    _table(folder, "link_attribute", (101, 5))
    _table(folder, "l_recording_work", (1, 100, 1, 1), (2, 100, 2, 1), (3, 101, 2, 1), (4, 100, 3, 2), (5, 101, 4, 2))
    _table(folder, "l_recording_recording", (1, 102, 1, 2))
    _table(folder, "recording", _recording(1, r"AC\\DC\tLive"), _recording(2, "Line\u2028Break"),
           _recording(3, "Clip", "t"), _recording(4, "Cover"))
    _table(folder, "isrc", *((n, n, f"ISRC{n}") for n in (1, 2, 3, 4)))
    _table(folder, "artist_credit", (7, "Artist"))
    _table(folder, "work", (1, "w1", "Work"), (2, "w2", "Video work"))
    return folder


def _lines(dump, *extra):
    out = dump.parent / "out.jsonl"
    mb_extract.main(["--dump-dir", str(dump), "--out", str(out), *extra])
    # As bench_build.py reads it.
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_cover_works_have_one_entry_per_recording_and_need_a_non_video_original(dump):
    works = _lines(dump, "--covers", "10")
    assert [w["work"]["mbid"] for w in works] == ["w1"]
    assert {(r["mbid"], r["cover"]) for r in works[0]["recordings"]} == {("mbid1", False), ("mbid2", True)}
    assert len(works[0]["recordings"]) == 2


def test_dump_escapes_are_undone_and_odd_line_separators_survive(dump):
    (row,) = _lines(dump)
    assert row["entity0"]["title"] == "AC\\DC\tLive"
    assert row["entity1"]["title"] == "Line\u2028Break"


def _torn_savez(file, **arrays):
    Path(file).write_bytes(b"PK torn")
    raise OSError(28, "No space left on device")


def test_a_failed_duration_save_keeps_the_previous_table(tmp_path, monkeypatch):
    path = tmp_path / "durations.npz"
    durations.save(path, {5: 200})
    before = path.read_bytes()
    monkeypatch.setattr(np, "savez", _torn_savez)
    with pytest.raises(OSError):
        durations.save(path, {5: 200, 6: 100})
    assert path.read_bytes() == before


def test_an_interrupted_whitening_rebuild_does_not_load_as_a_finished_index(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from soundalike.anysong import index_build, index_whiten
    from test_anysong_index_whiten import N, SONIC, _raw_index, _windows

    for name, seed in (("one", 0), ("two", 1)):
        raw = _raw_index(tmp_path, _windows(N, seed), name=name)
        index_build.build_channel(SONIC, raw, tmp_path / name / "sonic", 6, None, "cpu", bits=8)
    out = tmp_path / "white" / "sonic"
    index_whiten.build(tmp_path / "one" / "sonic", out, seed=3)
    save = np.save

    def full_disk(file, *args, **kwargs):
        if Path(file).name == "mu.npy":
            raise OSError(28, "No space left on device")
        return save(file, *args, **kwargs)

    monkeypatch.setattr(np, "save", full_disk)
    with pytest.raises(OSError):
        index_whiten.build(tmp_path / "two" / "sonic", out, seed=3)
    assert not (out / "meta.json").exists()  # new vectors beside the old transform must not load
    monkeypatch.setattr(np, "save", save)
    index_whiten.build(tmp_path / "two" / "sonic", out, seed=3)
    assert json.loads((out / "meta.json").read_text())["prep"] == "whiten"


def test_any_tab_counts_every_query_of_a_track_in_two_groups():
    pytest.importorskip("torch")
    from soundalike.anysong import eval_index, evaluate
    from test_anysong_eval_index import random_index

    ids, ix = random_index()
    q = int(ids[0])
    queries = [evaluate.Query("t", "one", "test", q, frozenset({int(ids[3])})),
               evaluate.Query("t", "two", "test", q, frozenset({int(ids[9])}))]
    rep = eval_index.evaluate_indexes({"test": ix}, queries, eval_index.SongKeys({}), log=lambda m: None)
    songs = rep["channels"]["test"]["t/test"]["songs"]
    assert rep["any_tab"]["t/test"]["n"] == songs["n"] == 2
    assert rep["any_tab"]["t/test"]["rr"] == pytest.approx(songs["rr"])


def test_robustness_scores_a_track_named_twice_only_once(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from soundalike.anysong import robustness

    ids = np.arange(1, 11)

    class Index(SimpleNamespace):
        def __len__(self):
            return len(self.ids)

    index = Index(ids=ids, id_tensor=SimpleNamespace(device="cpu"), pos={int(t): n for n, t in enumerate(ids)})
    engine = SimpleNamespace(indexes={"sonic": index}, channels=[], warm=lambda: None)
    monkeypatch.setattr(robustness, "Engine", lambda *a, **k: engine)
    monkeypatch.setattr(robustness, "load_meta", lambda path: {})
    monkeypatch.setattr(robustness, "SongKeys", lambda meta: SimpleNamespace(rows=lambda *a: None))
    monkeypatch.setattr(robustness, "preview_path", lambda folder, tid: tmp_path)

    def unreadable(path):
        raise OSError("no audio in this test")

    monkeypatch.setattr(robustness, "decode_mono", unreadable)
    out = tmp_path / "report.json"
    robustness.main(["--index", "x", "--meta", "x", "--previews", "x", "--out", str(out), "--channels", "sonic",
                     "--device", "cpu", "--n", "10", "--ids", "3", "3", "4"])
    tried = [f["id"] for f in json.loads(out.read_text(encoding="utf-8"))["failures"]]
    assert tried[:2] == [3, 4]
    assert sorted(tried) == ids.tolist()
