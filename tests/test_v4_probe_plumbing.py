"""V4 gate probe boundaries: language codes, excerpt loading, hash pinning.

Pins the offline-testable plumbing of ``soundalike.ml.v4_gate_probe`` and
``soundalike.ml.v4_language_probe``: the Jam-ALT language mapping, audio
excerpt padding/truncation at exactly EXCERPT_SECONDS, sha256 hashing and
the empty-decode error.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from soundalike.ml.v4_gate_probe import (
    EXCERPT_SECONDS,
    SAMPLE_RATE,
    V4GateProbeError,
    _language_code,
    _load_excerpt,
    _sha256,
)
from soundalike.ml.v4_language_probe import (
    V4LanguageProbeError,
    _load_audio,
    _sha256 as _sha256_lang,
)


def test_language_code_maps_all_supported_languages():
    assert _language_code("English") == "en"
    assert _language_code("French") == "fr"
    assert _language_code("German") == "de"
    assert _language_code("Spanish") == "es"


def test_unsupported_language_is_a_probe_error():
    with pytest.raises(V4GateProbeError, match="unsupported"):
        _language_code("Latin")
    with pytest.raises(V4GateProbeError):
        _language_code("")


def test_load_excerpt_pads_short_audio_to_the_full_window(tmp_path):
    path = tmp_path / "short.wav"
    seconds = int(SAMPLE_RATE * EXCERPT_SECONDS)
    np.save(str(path) + ".npy", np.zeros(100, np.float32))  # keeps tmp tidy
    path.write_bytes(b"not really audio")  # content irrelevant; librosa is stubbed

    import soundalike.ml.v4_gate_probe as probe_mod

    real = np.full(100, 0.5, np.float32)

    def fake_librosa_load(path, sr, mono, offset, duration):
        return real.copy(), sr

    import librosa
    monkey_load = pytest.MonkeyPatch()
    monkey_load.setattr(librosa, "load", fake_librosa_load)
    try:
        values = _load_excerpt(path, start=1.5)
    finally:
        monkey_load.undo()
    assert values.shape == (seconds,)
    assert values[:100].sum() == pytest.approx(50.0)
    assert values[100:].sum() == 0.0
    assert values.dtype == np.float32


def test_load_audio_rejects_an_empty_decode(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")

    import librosa
    patch = pytest.MonkeyPatch()
    patch.setattr(librosa, "load", lambda *a, **k: (np.array([]), 16_000))
    try:
        with pytest.raises(V4LanguageProbeError, match="empty audio"):
            _load_audio(path, start=0.0)
    finally:
        patch.undo()


def test_load_audio_truncates_long_audio_to_the_excerpt_window(tmp_path):
    path = tmp_path / "long.wav"
    path.write_bytes(b"x")
    seconds = int(16_000 * 30.0)

    import librosa

    def fake_load(path_, sr, mono, offset, duration):
        return np.ones(10 * sr, np.float32), sr

    patch = pytest.MonkeyPatch()
    patch.setattr(librosa, "load", fake_load)
    try:
        values = _load_audio(path, start=0.0)
    finally:
        patch.undo()
    assert values.shape == (seconds,)


def test_sha256_matches_the_reference_implementation(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"soundalike")
    assert _sha256(path) == hashlib.sha256(b"soundalike").hexdigest()
    assert _sha256(path) == _sha256_lang(path)
