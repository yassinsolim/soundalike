"""Regression tests for the frozen v4-v6 study scoring."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import soundalike

_SCORE_SCRIPT = """
import hashlib
import numpy as np
from soundalike.ml import pacing_eval as pacing

rng = np.random.default_rng(7)
digest = hashlib.sha256()
for _ in range(20):
    components = {
        name: rng.random(200)
        for name in ("pacing", "tone", "dynamics", "instrument", "mood_theme", "genre")
    }
    digest.update(pacing.pacing_rerank_scores(rng.random(200), components).tobytes())
print(digest.hexdigest())
"""


def test_pacing_scores_do_not_depend_on_the_hash_seed():
    source_root = str(Path(soundalike.__file__).resolve().parents[1])
    digests = set()
    for seed in ("0", "1", "2", "3", "4", "5"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "PYTHONPATH": source_root,
            "CUDA_VISIBLE_DEVICES": "",
        }
        result = subprocess.run(
            [sys.executable, "-c", _SCORE_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        digests.add(result.stdout.strip())
    assert len(digests) == 1
