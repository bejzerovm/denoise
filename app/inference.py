"""Inference pipeline: bytes -> dirty grayscale tensor -> denoised PNG bytes.

Preprocessing matches Part 1 training:
  * decode image, convert to grayscale;
  * scale so that the longest side <= MAX_SIDE (keep aspect ratio, no crop);
  * normalize to [0, 1] float;
  * model outputs (1, H, W) in [0, 1] -> back to uint8 PNG.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .model import BaselineUNet, load_model

# --------------------------------------------------------------------------- #
# Configuration (overridable via environment variables in app.main)
# --------------------------------------------------------------------------- #
MAX_SIDE = 2048          # longest side after downscale (matches training resize)
MIN_SIDE = 16            # reject absurdly small inputs
SUPPORTED_FORMATS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}


class InferenceError(RuntimeError):
    """Raised for bad input images / decode failures."""


@dataclass
class Predictor:
    model: BaselineUNet
    device: torch.device
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    weight_path: str = ""
    ready: bool = True

    # ------------------------- pre/post-processing ------------------------- #
    @staticmethod
    def _decode_gray(data: bytes) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise InferenceError(f"Cannot decode image: {e}") from e
        fmt = (img.format or "").lower()
        if fmt and fmt not in SUPPORTED_FORMATS:
            raise InferenceError(f"Unsupported image format: {img.format}")
        if img.mode != "L":
            img = img.convert("L")
        return np.asarray(img, dtype=np.float32) / 255.0

    @staticmethod
    def _resize_max_side(arr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
        h, w = arr.shape
        m = max(h, w)
        if m <= max_side:
            return arr
        scale = max_side / m
        nh, nw = max(MIN_SIDE, round(h * scale)), max(MIN_SIDE, round(w * scale))
        img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
        img = img.resize((nw, nh), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0

    def preprocess(self, data: bytes) -> torch.Tensor:
        arr = self._decode_gray(data)
        if min(arr.shape) < MIN_SIDE:
            raise InferenceError(
                f"Image is too small: {arr.shape[1]}x{arr.shape[0]}, "
                f"minimum side is {MIN_SIDE}px")
        arr = self._resize_max_side(arr)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        return t

    @staticmethod
    def postprocess(out: torch.Tensor) -> bytes:
        arr = out.squeeze().clamp_(0, 1).mul_(255).byte().cpu().numpy()
        img = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ------------------------------- inference ----------------------------- #
    @torch.no_grad()
    def denoise(self, data: bytes) -> tuple[bytes, dict]:
        t = self.preprocess(data)
        t = t.to(self.device)
        with self.lock:                       # serialize GPU/CPU heavy passes
            out = self.model(t).float().cpu()
        png = self.postprocess(out)
        meta = {
            "input_size": [int(t.shape[3]), int(t.shape[2])],   # w, h fed to model
            "output_size": [int(out.shape[3]), int(out.shape[2])],
            "device": str(self.device),
        }
        return png, meta


# --------------------------------------------------------------------------- #
# Module-level singleton used by the FastAPI app
# --------------------------------------------------------------------------- #
_predictor: Predictor | None = None
_init_error: str | None = None


def init_predictor(weights_path: str, device_str: str = "auto",
                   base: int = 32, depth: int = 4, double_conv: bool = True) -> Predictor:
    global _predictor, _init_error
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    model = load_model(weights_path, device=device, base=base, depth=depth,
                       double_conv=double_conv)
    _predictor = Predictor(model=model, device=device, weight_path=str(weights_path))
    _init_error = None
    return _predictor


def set_unloaded(reason: str) -> None:
    global _predictor, _init_error
    _predictor = None
    _init_error = reason


def get_predictor() -> Predictor | None:
    return _predictor


def get_init_error() -> str | None:
    return _init_error
