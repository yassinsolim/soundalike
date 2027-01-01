"""Strict JSON and canonical-timestamp parsing: the ingestion boundary.

Every receipt file the aggregator reads comes through ``strict_json_loads`` and
its ``rated_at`` fields through ``_timestamp``. The parsing rules are security
rules, not conveniences: duplicate keys would let a receipt disagree with its
signed bytes, forbidden prototype keys would let a crafted document reach the
merge logic, and non-canonical timestamps could sort ratings differently than
the summary report that reads them back.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "aggregate_ratings.py"


def _module():
    spec = importlib.util.spec_from_file_location("ratings_aggregate_strict", TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def aggregate():
    return _module()


def test_strict_json_loads_rejects_a_duplicate_key_at_any_depth(aggregate):
    loads = aggregate.strict_json_loads
    with pytest.raises(ValueError, match="duplicate JSON key"):
        loads('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        loads('{"a": {"b": 1, "b": 2}}')  # nested objects get the same rule
    assert loads('{"a": [1, 1]}') == {"a": [1, 1]}  # values may repeat, keys may not


def test_strict_json_loads_rejects_the_forbidden_prototype_keys(aggregate):
    for key in ("__proto__", "constructor", "prototype"):
        with pytest.raises(ValueError, match="forbidden JSON key"):
            aggregate.strict_json_loads(f'{{"schema_version": 16, "{key}": 1}}')


def test_strict_json_loads_rejects_non_finite_numbers_wherever_they_appear(aggregate):
    loads = aggregate.strict_json_loads
    for text in ("NaN", "Infinity", "-Infinity", '{"score_0_10": NaN}'):
        with pytest.raises(ValueError, match="non-finite JSON number"):
            loads(text)
    assert loads("-0") == 0  # a signed zero is a number, not a constant


def test_timestamp_takes_only_the_canonical_utc_millisecond_form(aggregate):
    timestamp = aggregate._timestamp
    accepted = timestamp("2026-07-14T00:00:06.000Z")
    assert (accepted.year, accepted.month, accepted.second, accepted.microsecond) == (2026, 7, 6, 0)
    assert timestamp("2026-07-14T00:00:06.500Z") == accepted.replace(microsecond=500000)


@pytest.mark.parametrize(
    "value",
    [
        "2026-06-30T23:59:60.000Z",  # a leap second is not representable
        "2026-01-01T00:00:00.000+00:00",  # an explicit offset, not the Z form
        "2026-01-01T00:00Z",  # missing the milliseconds
        "2026-01-01 00:00:00.000Z",  # a space instead of the T
        "2026-01-01T00:00:00.000",  # missing the Z
        "not a timestamp",
        12345,
        None,
    ],
)
def test_timestamp_rejects_every_non_canonical_form(aggregate, value):
    with pytest.raises(ValueError):
        aggregate._timestamp(value)


def test_tampered_receipts_cannot_rename_their_own_timestamp(aggregate):
    # The canonical check is what makes re-timing a rating detectable:
    # renaming the key's value into another form fails, even if honest.
    assert aggregate._timestamp("2026-12-31T23:59:59.999Z") is not None
    with pytest.raises(ValueError, match="canonical"):
        aggregate._timestamp("2026-12-31T23:59:59.9990Z")  # four digits of millis
