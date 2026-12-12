"""Behavioral tests for the inference pipeline (untrained model, CPU)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from app.inference import InferenceError, Predictor
from app.model import build_model


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    model = build_model(base=4, depth=2)          # tiny untrained net
    model.eval()
    return Predictor(model=model, device=torch.device("cpu"), weight_path="<untrained>")


def _png(arr01: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr01, 0, 1) * 255).astype(np.uint8), "L").save(buf, "PNG")
    return buf.getvalue()


def test_preprocess_normalizes_and_keeps_shape(predictor):
    arr = np.random.default_rng(0).random((120, 90)).astype(np.float32)
    t = predictor.preprocess(_png(arr))
    assert t.shape == (1, 1, 120, 90)
    assert 0.0 <= float(t.min()) and float(t.max()) <= 1.0
    np.testing.assert_allclose(t[0, 0].numpy(), arr, atol=1.5 / 255)


def test_preprocess_downscales_big_images(predictor):
    from app.inference import MAX_SIDE
    big = np.zeros((MAX_SIDE * 2, MAX_SIDE), np.float32)
    t = predictor.preprocess(_png(big))
    assert max(t.shape[2], t.shape[3]) <= MAX_SIDE


def test_rejects_garbage_bytes(predictor):
    with pytest.raises(InferenceError):
        predictor.preprocess(b"not an image at all")


def test_rejects_tiny_image(predictor):
    with pytest.raises(InferenceError, match="too small"):
        predictor.preprocess(_png(np.random.rand(8, 8).astype(np.float32)))


def test_denoise_end_to_end_shapes(predictor):
    png = _png(np.random.default_rng(1).random((133, 77)).astype(np.float32))
    out, meta = predictor.denoise(png)
    img = Image.open(io.BytesIO(out))
    assert img.format == "PNG" and img.size == (77, 133)
    assert meta["input_size"] == [77, 133]


def test_postprocess_clamps_to_uint8(predictor):
    weird = torch.full((1, 1, 32, 32), -3.0)
    png = predictor.postprocess(weird)             # must not crash
    assert Image.open(io.BytesIO(png)).getextrema() == (0, 0)
    png = predictor.postprocess(torch.full((1, 1, 32, 32), 9.0))
    assert Image.open(io.BytesIO(png)).getextrema() == (255, 255)


def test_inference_is_deterministic(predictor):
    """eval-mode + no_grad => identical outputs across repeated calls."""
    png = _png(np.random.default_rng(2).random((64, 48)).astype(np.float32))
    a, _ = predictor.denoise(png)
    b, _ = predictor.denoise(png)
    assert a == b


def test_untrained_model_still_outputs_valid_range(predictor):
    png = _png(np.random.default_rng(3).random((100, 100)).astype(np.float32))
    out, _ = predictor.denoise(png)
    arr = np.asarray(Image.open(io.BytesIO(out)), np.float32) / 255
    assert arr.shape == (100, 100)
    assert arr.min() >= 0 and arr.max() <= 1
