"""GPU observability helpers: env plumbing and event-time fallbacks (CPU-safe).

Pins ``soundalike.ml.gpu``: ``enable_cudnn_logging`` must set (and clear) the
cuDNN diagnostic variables BEFORE torch initializes CUDA, and
``_event_device_us`` must read the device time across PyTorch renames and
default to zero.
"""

from __future__ import annotations

import os

import pytest

from soundalike.ml.gpu import _event_device_us, enable_cudnn_logging


def test_cudnn_logging_sets_level_and_destination(monkeypatch):
    for name in ("CUDNN_LOGLEVEL_DBG", "CUDNN_LOGDEST_DBG", "CUDNN_LOGINFO_DBG"):
        monkeypatch.delenv(name, raising=False)
    enable_cudnn_logging(level=2, dest="stderr")
    assert os.environ["CUDNN_LOGLEVEL_DBG"] == "2"
    assert os.environ["CUDNN_LOGDEST_DBG"] == "stderr"
    assert os.environ["CUDNN_LOGINFO_DBG"] == "1"


def test_cudnn_logging_level_below_two_disables_the_info_toggle(monkeypatch):
    monkeypatch.setenv("CUDNN_LOGINFO_DBG", "1")
    enable_cudnn_logging(level=1)
    assert os.environ["CUDNN_LOGINFO_DBG"] == "0"
    assert os.environ["CUDNN_LOGLEVEL_DBG"] == "1"
    assert os.environ["CUDNN_LOGDEST_DBG"] == "stdout"


def test_cudnn_logging_dest_defaults_to_stdout(monkeypatch):
    monkeypatch.delenv("CUDNN_LOGDEST_DBG", raising=False)
    enable_cudnn_logging()
    assert os.environ["CUDNN_LOGDEST_DBG"] == "stdout"
    assert os.environ["CUDNN_LOGLEVEL_DBG"] == "2"


class _Event:
    def __init__(self, **attrs):
        for name, value in attrs.items():
            setattr(self, name, value)


def test_event_time_reads_the_modern_name():
    assert _event_device_us(_Event(device_time_total=42.0)) == 42.0


def test_event_time_falls_back_to_legacy_cuda_name():
    assert _event_device_us(_Event(cuda_time_total=7.0)) == 7.0


def test_event_time_falls_back_to_self_device_name():
    assert _event_device_us(_Event(self_device_time_total=3.5)) == 3.5


def test_event_time_defaults_to_zero_without_any_known_attribute():
    assert _event_device_us(_Event()) == 0.0


def test_event_time_ignores_zero_and_falsy_values():
    assert (
        _event_device_us(_Event(device_time_total=0.0, cuda_time_total=5.0)) == 5.0
    )
