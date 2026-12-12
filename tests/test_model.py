"""Unit tests for the BaselineUNet architecture (must match Part 1 exactly)."""

from __future__ import annotations

import pytest
import torch

from app.model import BaselineUNet, build_model, load_model


@pytest.fixture(scope="module")
def model() -> BaselineUNet:
    m = build_model(base=8, depth=3, double_conv=True)   # tiny variant for speed
    m.eval()
    return m


def test_output_shape_matches_input(model):
    for h, w in [(64, 64), (100, 250), (37, 51), (9, 7)]:
        x = torch.rand(1, 1, h, w)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 1, h, w), (h, w, tuple(y.shape))


def test_output_range_is_sigmoid(model):
    x = torch.rand(2, 1, 96, 128) * 2 - 0.5              # even out-of-range input
    with torch.no_grad():
        y = model(x)
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_batch_invariance(model):
    x = torch.rand(1, 1, 80, 60)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(torch.cat([x, x.flip(-1)], dim=0))
    assert torch.allclose(y1, y2[:1], atol=1e-5)


def test_odd_sizes_padding_logic():
    m = build_model(base=4, depth=4)                     # divisor = 2**(4-1) = 8
    x = torch.rand(1, 1, 13, 21)
    with torch.no_grad():
        y = m(x)
    assert y.shape == x.shape


def test_checkpoint_roundtrip(tmp_path):
    src = build_model(base=4, depth=2)
    p = tmp_path / "w.pt"
    torch.save(src.state_dict(), p)
    dst = load_model(str(p), device=torch.device("cpu"), base=4, depth=2)
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        a, b = src.eval()(x), dst(x)
    assert torch.allclose(a, b, atol=1e-6)


def test_wrapped_state_dict_supported(tmp_path):
    """Checkpoints saved as {"state_dict": ..., "epoch": ...} must also load."""
    src = build_model(base=4, depth=2)
    p = tmp_path / "wrapped.pt"
    torch.save({"state_dict": src.state_dict(), "epoch": 12}, p)
    m = load_model(str(p), device=torch.device("cpu"), base=4, depth=2)
    assert isinstance(m, BaselineUNet)
