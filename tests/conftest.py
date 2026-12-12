"""Shared pytest fixtures.

IMPORTANT: tests run against an UNTRAINED model (random weights) produced in
`weights_file` — this is enough to validate the service contract end-to-end.
Replace models/best_model.pt with real trained weights before final delivery.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- #
# Weights + app bootstrap (env vars must be set BEFORE importing app.main)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def weights_file(tmp_path_factory) -> str:
    """Randomly initialised BaselineUNet state_dict — untrained on purpose."""
    from app.model import build_model

    d = tmp_path_factory.mktemp("weights")
    p = d / "untrained_best_model.pt"
    torch.save(build_model(base=32, depth=4, double_conv=True).state_dict(), p)
    return str(p)


@pytest.fixture(scope="session")
def client(weights_file, tmp_path_factory):
    from fastapi.testclient import TestClient

    log_dir = tmp_path_factory.mktemp("logs")
    os.environ["MODEL_WEIGHTS_PATH"] = weights_file
    os.environ["DEVICE"] = "cpu"
    os.environ["MAX_UPLOAD_MB"] = "1"          # small limit so we can test 413
    os.environ["LOG_DIR"] = str(log_dir)

    from app import main as main_module        # noqa: E402  (after env setup)

    with TestClient(main_module.app) as c:     # lifespan loads the model
        c.log_dir = log_dir                    # expose for log assertions
        yield c


# --------------------------------------------------------------------------- #
# Synthetic dirty-document images
# --------------------------------------------------------------------------- #
def make_document_png(w: int = 200, h: int = 280, seed: int = 0,
                      noise_std: float = 0.15) -> bytes:
    rng = np.random.default_rng(seed)
    pil = Image.new("L", (w, h), 230)
    d = ImageDraw.Draw(pil)
    for y in range(20, h - 20, 16):
        x = 15
        while x < w - 40:
            seg = int(rng.integers(10, 50))
            d.line([(x, y), (x + seg, y)], fill=int(rng.integers(10, 80)), width=2)
            x += seg + 8
    arr = np.asarray(pil, dtype=np.float32) / 255 + rng.normal(0, noise_std, (h, w))
    arr = np.clip(arr, 0, 1)
    buf = io.BytesIO()
    Image.fromarray((arr * 255).astype(np.uint8), "L").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def dirty_png() -> bytes:
    return make_document_png()


def upload(client, data: bytes, filename: str = "dirty.png", **params):
    return client.post("/denoise", files={"file": (filename, data, "image/png")},
                       params=params or None)
