"""Tempo estimation boundaries: the BPM rule from inter-beat intervals and the catalog table lookups."""

import numpy as np
import pytest

from soundalike.anysong.tempo import TempoTable, tempo_of


def test_no_or_few_beats_leave_the_tempo_unknown():
    import math
    assert math.isnan(tempo_of([])[0])
    assert math.isnan(tempo_of([0.5])[0])
    nan, stability = tempo_of([0.0, 0.5, 1.0])  # fewer than four beats
    assert math.isnan(nan) and stability == 0.0
    nan, stability = tempo_of([0.0, 0.5, 1.0, 1.5])
    assert math.isnan(nan) is False and stability == 1.0  # exactly four: known and steady


def test_sixty_over_the_median_interval_with_a_ten_percent_stability_window():
    metronome, _ = tempo_of([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert metronome == pytest.approx(120.0)
    # one interval is exact, the others drift by 30 %: only a tenth of the intervals is within 10 %
    wobbly, stability = tempo_of([0.0, 0.5, 1.15, 1.5, 2.15, 2.5])
    assert wobbly == pytest.approx(120.0) and stability == pytest.approx(0.2)


def test_duplicate_beats_cannot_mean_a_tempo():
    bpm, _ = tempo_of([1.0, 1.0, 1.0, 1.0, 1.0])
    assert bpm != bpm  # a zero median interval is no tempo


def test_table_lookups_ignore_unknown_and_non_positive_rows():
    table = TempoTable(np.asarray([1, 2, 3], np.int64), np.asarray([120.0, np.nan, -5.0], np.float32))
    assert table.size == 3
    assert table.bpm(1) == 120.0 and table.bpm(2) is None and table.bpm(3) is None
    assert table.bpm(999) is None
    assert 1 in table and 999 not in table


def test_table_rejects_mismatched_columns_and_rounds_to_float(tmp_path):
    with pytest.raises(ValueError, match="differ"):
        TempoTable(np.asarray([1, 2]), np.asarray([120.0]))
    path = tmp_path / "tempo.npz"
    np.savez(path, ids=np.asarray([7, 8], np.int64), bpm=np.asarray([142.3, 98.7], np.float32),
             confidence=np.ones(2, np.float32), meta="{}")
    assert TempoTable.load(path).bpm(7) == pytest.approx(142.3)
