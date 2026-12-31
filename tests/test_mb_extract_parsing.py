"""MusicBrainz dump parsing: COPY field escapes, relation extraction with video filtering,
and cover-work selection that requires a work to have both a cover and a non-cover recording."""

import json
from pathlib import Path

import pytest

from soundalike.anysong.mb_extract import _field, extract, extract_covers

SAMPLES = "9efd9ce9-e702-448b-8e76-641515e8fe62"


def write_table(path: Path, rows: list[list[str]]) -> None:
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize("raw, want", [
    (r"\N", r"\N"),                       # null stays its marker
    (r"back\\slash", r"back\slash"),
    (r"tab\there", "tab\there"),
    (r"line\nbreak", "line\nbreak"),
    (r"ret\rurn", "ret\rurn"),
    ("no\\", "no\\"),                     # a lone trailing backslash is kept
    ("plain", "plain"),                   # fast path without backslashes
])
def test_copy_field_escapes(raw, want):
    assert _field(raw) == want


def _dump(dir: Path, *, video: bool = False) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    write_table(dir / "link_type",
                [["1", "x", "x", SAMPLES, "recording", "recording", "samples material", "q", "p1", "p2"]])
    write_table(dir / "link", [["10", "1", "x"]])
    write_table(dir / "l_recording_recording", [["5", "10", "100", "200", "1"]])
    video_flag = "t" if video else "f"
    write_table(dir / "recording", [
        ["100", "gid-a", "Title A", "700", "180000", "x", "x", "x", "f"],
        ["200", "gid-b", "Title B", "701", "200000", "x", "x", "x", video_flag]])
    write_table(dir / "artist_credit", [["700", "Artist A", "x", "x"], ["701", "Artist B", "x", "x"]])
    write_table(dir / "isrc", [["x", "100", "US001"], ["x", "200", "UK002"]])
    return dir


def test_extract_pairs_recordings_and_sorts_isrcs(tmp_path):
    out = extract(_dump(tmp_path), [SAMPLES])
    assert len(out) == 1
    row = out[0]
    assert row["relation"] == "samples material" and row["relation_gid"] == SAMPLES
    assert row["entity0"] == {"mbid": "gid-a", "title": "Title A", "artist": "Artist A",
                              "length_ms": 180000, "isrcs": ["US001"]}
    assert row["entity1"]["isrcs"] == ["UK002"]


def test_extract_skips_a_video_side_and_isrc_duplicates(tmp_path):
    out = extract(_dump(tmp_path, video=True), [SAMPLES])
    assert out == []  # the second recording is a video: no relation survives
    d = _dump(tmp_path / "dup", video=False)
    (d / "isrc").write_text(
        "x\t100\tUS001\nx\t100\tUS001\nx\t100\tUS002\nx\t200\tUK002\n", encoding="utf-8")
    out = extract(d, [SAMPLES])
    assert out[0]["entity0"]["isrcs"] == ["US001", "US002"]  # deduplicated, still sorted


def test_extract_needs_both_sides_present_with_an_isrc(tmp_path):
    d = _dump(tmp_path / "half")
    (d / "recording").unlink()  # the recording row of one side is missing entirely
    write_table(d / "recording",
                [["100", "gid-a", "Title A", "700", "180000", "x", "x", "x", "f"]])
    assert extract(d, [SAMPLES]) == []


def _cover_dump(dir: Path) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    write_table(dir / "link_type",
                [["1", "x", "x", "attr-x", "recording", "work", "performance", "q", "p1", "p2"]])
    write_table(dir / "link_attribute_type", [["9", "x", "x", "x", "x", "cover", "x", "x"]])
    write_table(dir / "link", [["40", "1", "x"], ["41", "1", "x"]])  # 40 plain, 41 cover
    write_table(dir / "link_attribute", [["41", "9", "x"]])
    # work 60 linked plainly and as a cover, work 61 only as a cover
    write_table(dir / "l_recording_work", [
        ["1", "40", "501", "60"], ["1", "41", "502", "60"], ["1", "41", "503", "61"]])
    write_table(dir / "recording", [
        ["501", "r-501", "Orig", "800", "1000", "x", "x", "x", "f"],
        ["502", "r-502", "Cover", "801", "900", "x", "x", "x", "f"],
        ["503", "r-503", "Solo Cover", "802", "700", "x", "x", "x", "f"]])
    write_table(dir / "artist_credit", [["800", "A", "x", "x"], ["801", "B", "x", "x"], ["802", "C", "x", "x"]])
    write_table(dir / "isrc", [["x", "501", "I1"], ["x", "502", "I2"]])  # 503 has no ISRC
    write_table(dir / "work", [["60", "w-60", "Song", "x"]])
    return dir


def test_covers_need_a_cover_and_a_non_cover_recording_both_with_isrcs(tmp_path):
    out = extract_covers(_cover_dump(tmp_path), max_works=10)
    assert [w["work"]["mbid"] for w in out] == ["w-60"]  # 61 is dropped: its only recording lacks an ISRC
    members = out[0]["recordings"]
    assert [(m["mbid"], m["cover"]) for m in members] == [("r-501", False), ("r-502", True)]
    assert all(m["isrcs"] for m in members)


def test_covers_sampling_is_seeded_and_bounded(tmp_path):
    _cover_dump(tmp_path / "a")
    _cover_dump(tmp_path / "b")
    first = [w["work"]["mbid"] for w in extract_covers(tmp_path / "a", max_works=1, seed=7)]
    again = [w["work"]["mbid"] for w in extract_covers(tmp_path / "b", max_works=1, seed=7)]
    assert first == again  # deterministic under a seed
