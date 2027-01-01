"""Encoder checkpoint loading and embedding shapes (CPU, synthetic ckpt).

Pins ``soundalike.ml.encoder_infer``: checkpoint-path resolution (directory,
direct file, missing bundled), arch selection from the checkpoint, float16
upcasting, and the batch-embedding output shapes including the empty batch.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from soundalike.ml.encoder_infer import EncoderExtractor
from soundalike.ml.model import AudioEncoder, ResNetAudioEncoder


def _save_ckpt(path, arch="cnn", dim=32, width=None, pool_type=None):
    ckpt = {"embedding_dim": dim, "arch": arch, "state_dict": {}}
    if arch == "resnet":
        model = ResNetAudioEncoder(embedding_dim=dim, width=width or 8)
        if pool_type:
            ckpt["pool_type"] = pool_type
        ckpt["width"] = width or 8
    else:
        model = AudioEncoder(embedding_dim=dim)
    ckpt["state_dict"] = {k: v for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path


def test_resolve_ckpt_from_directory_and_direct_file(tmp_path):
    saved = _save_ckpt(tmp_path / "model_dir" / "encoder.pt")
    assert EncoderExtractor._resolve_ckpt(saved.parent) == saved
    file_ckpt = _save_ckpt(tmp_path / "direct.pt")
    assert EncoderExtractor._resolve_ckpt(file_ckpt) == file_ckpt


def test_resolve_ckpt_without_a_model_falls_back_to_bundled_or_error():
    from pathlib import Path

    bundled = EncoderExtractor.bundled_path()
    if bundled is None:
        with pytest.raises(FileNotFoundError, match="bundled"):
            EncoderExtractor._resolve_ckpt(None)
    else:
        assert EncoderExtractor._resolve_ckpt(None) == bundled


def test_extract_with_a_synthetic_resnet_checkpoint(tmp_path):
    ckpt = _save_ckpt(tmp_path / "encoder.pt", arch="resnet", dim=16, width=8)
    ex = EncoderExtractor(ckpt, device="cpu")
    assert isinstance(ex.encoder, ResNetAudioEncoder)
    assert ex.embedding_dim == 16
    spec = np.zeros((128, 256), dtype=np.float32)
    vec = ex.embed_spec(spec)
    assert vec.shape == (16,)
    assert np.isfinite(vec).all()


def test_extract_with_a_synthetic_cnn_checkpoint(tmp_path):
    ckpt = _save_ckpt(tmp_path / "encoder.pt", arch="cnn", dim=24)
    ex = EncoderExtractor(ckpt, device="cpu")
    assert isinstance(ex.encoder, AudioEncoder)
    specs = np.random.default_rng(0).random((3, 128, 32)).astype(np.float32)
    vecs = ex.embed_specs(specs, batch=2)
    assert vecs.shape == (3, 24)


def test_float16_state_dict_is_upcast_on_load(tmp_path):
    ckpt = _save_ckpt(tmp_path / "encoder.pt", arch="cnn", dim=8)
    ckpt2 = dict(torch.load(ckpt))
    ckpt2["state_dict"] = {k: v.half() for k, v in ckpt2["state_dict"].items()}
    torch.save(ckpt2, ckpt)
    ex = EncoderExtractor(ckpt, device="cpu")  # must not raise a dtype mismatch
    assert ex.embed_spec(np.zeros((128, 32), np.float32)).shape == (8,)


def test_embed_specs_of_an_empty_batch_gives_an_empty_matrix(tmp_path):
    ckpt = _save_ckpt(tmp_path / "encoder.pt", arch="resnet", dim=12, width=4)
    ex = EncoderExtractor(ckpt, device="cpu")
    out = ex.embed_specs(np.zeros((0, 128, 32), np.float32))
    assert out.shape == (0, 12)
