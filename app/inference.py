"""Inference pipeline: bytes -> dirty grayscale tensor -> denoised PNG bytes.

Two inference modes are supported:

* ``patch`` (default) — the image is NEVER downscaled to fit a fixed side.
  Instead it is split into overlapping crops of ``PATCH_SIZE`` px, each crop
  is fed through the network at full resolution and the crops are blended
  back into an output of the *original* size (sliding-window / Hann-windowed
  stitching).  Crops from one image are batched together on the GPU.
* ``resize`` — legacy Part-1 behaviour: longest side capped at ``MAX_SIDE``,
  no cropping.

Device selection ("auto") prefers CUDA (NVIDIA hosts / GPU docker image),
then Apple Silicon MPS (macOS), then CPU.  Heavy forward passes are
serialised with a per-predictor lock while decoding / resizing / PNG
encoding run in a thread pool, so the API stays fully async and concurrent.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .model import BaselineUNet, load_model

logger = logging.getLogger("document-denoiser")

# --------------------------------------------------------------------------- #
# Configuration (overridable via environment variables in app.main)
# --------------------------------------------------------------------------- #
MAX_SIDE = int(os.getenv("MAX_SIDE", "2048"))    # only used by "resize" mode
MIN_SIDE = 16                                     # reject absurdly small inputs
PATCH_SIZE = int(os.getenv("PATCH_SIZE", "512"))   # crop side for patch mode
PATCH_OVERLAP = int(os.getenv("PATCH_OVERLAP", "64"))  # overlap between crops
PATCH_BATCH = int(os.getenv("PATCH_BATCH", "4"))       # crops per forward pass
SUPPORTED_FORMATS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}


class InferenceError(RuntimeError):
    """Raised for bad input images / decode failures."""


def resolve_device(device_str: str = "auto") -> torch.device:
    """cuda > mps (Apple Silicon / macOS) > cpu, unless pinned explicitly.

    Explicit pins are validated: asking for "cuda" on a machine without an
    NVIDIA GPU (e.g. Docker Desktop on a Mac) or "mps" on a non-Apple host
    would otherwise crash later with a confusing torch error, so we fall back
    to a working device instead.
    """
    if device_str and device_str != "auto":
        dev = torch.device(device_str)
        if dev.type == "cuda" and not torch.cuda.is_available():
            logger.warning("Requested device 'cuda' is not available; falling back.")
            return resolve_device("auto")
        if dev.type == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            logger.warning("Requested device 'mps' is not available; falling back.")
            return resolve_device("auto")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Sliding-window (patch/crop) machinery
# --------------------------------------------------------------------------- #
def _window_1d(n: int, win: int, overlap: int) -> list[tuple[int, int]]:
    """Start/end indices of `win`-sized windows covering [0, n) with overlap."""
    if n <= win:
        return [(0, n)]
    stride = max(1, win - max(0, overlap))
    starts = list(range(0, n - win + 1, stride))
    if starts[-1] != n - win:                 # guarantee full coverage
        starts.append(n - win)
    return [(s, min(s + win, n)) for s in starts]


def plan_patches(h: int, w: int, size: int = PATCH_SIZE,
                 overlap: int = PATCH_OVERLAP) -> list[tuple[int, int, int, int]]:
    """Overlapping (top, left, bottom, right) crops tiling an HxW image."""
    ys = _window_1d(h, size, overlap)
    xs = _window_1d(w, size, overlap)
    return [(y0, x0, y1, x1) for y0, y1 in ys for x0, x1 in xs]


def hann_window2d(h: int, w: int, eps: float = 1e-3) -> np.ndarray:
    """2-D Hann taper used to blend overlapping crop predictions."""
    wy = np.hanning(max(h, 3)) if h > 1 else np.ones(1)
    wx = np.hanning(max(w, 3)) if w > 1 else np.ones(1)
    win = np.outer(wy, wx).astype(np.float32)
    return np.maximum(win, eps)


@dataclass
class Predictor:
    model: BaselineUNet
    device: torch.device
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    weight_path: str = ""
    ready: bool = True
    patch_size: int = PATCH_SIZE
    patch_overlap: int = PATCH_OVERLAP
    patch_batch: int = PATCH_BATCH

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
    def _resize_max_side(arr: np.ndarray, max_side: int) -> np.ndarray:
        h, w = arr.shape
        m = max(h, w)
        if m <= max_side:
            return arr
        scale = max_side / m
        nh, nw = max(MIN_SIDE, round(h * scale)), max(MIN_SIDE, round(w * scale))
        img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
        img = img.resize((nw, nh), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0

    def preprocess(self, data: bytes, mode: str = "patch") -> torch.Tensor:
        """Return a (1,1,H,W) float tensor in [0,1].

        * mode="patch":  original resolution is preserved (no downscaling);
          the network will see PATCH_SIZE crops of this tensor.
        * mode="resize": legacy behaviour — longest side capped at MAX_SIDE.
        """
        arr = self._decode_gray(data)
        if min(arr.shape) < MIN_SIDE:
            raise InferenceError(
                f"Image is too small: {arr.shape[1]}x{arr.shape[0]}, "
                f"minimum side is {MIN_SIDE}px")
        if mode == "resize":
            arr = self._resize_max_side(arr, MAX_SIDE)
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
    def _forward_batch(self, patches: torch.Tensor) -> torch.Tensor:
        """Run a batch of (N,1,pH,pW) patches through the net -> same shape."""
        patches = patches.to(self.device, non_blocking=True)
        return self.model(patches).float().cpu()

    @torch.no_grad()
    def _denoise_patched(self, t: torch.Tensor) -> tuple[np.ndarray, int]:
        """Sliding-window denoising of a full-resolution (1,1,H,W) tensor.

        The image is cut into overlapping PATCH_SIZE crops; every crop is
        processed at its native resolution (never resized) and the results
        are blended with a Hann window.  Returns the denoised array plus the
        number of patches that were fed through the network.
        """
        h, w = int(t.shape[2]), int(t.shape[3])
        boxes = plan_patches(h, w, self.patch_size, self.patch_overlap)

        acc = np.zeros((h, w), dtype=np.float32)     # weighted sum of outputs
        wsum = np.zeros((h, w), dtype=np.float32)    # sum of blend weights

        arr = t[0, 0].numpy()
        for i in range(0, len(boxes), max(1, self.patch_batch)):
            chunk = boxes[i:i + max(1, self.patch_batch)]
            batch = np.stack([arr[y0:y1, x0:x1] for (y0, x0, y1, x1) in chunk])
            bt = torch.from_numpy(batch).unsqueeze(1)             # (N,1,pH,pW)
            outs = self._forward_batch(bt).numpy()[:, 0]
            for (y0, x0, y1, x1), o in zip(chunk, outs):
                win = hann_window2d(y1 - y0, x1 - x0)
                acc[y0:y1, x0:x1] += o * win
                wsum[y0:y1, x0:x1] += win

        return acc / np.maximum(wsum, 1e-6), len(boxes)

    def denoise(self, data: bytes, mode: str = "patch") -> tuple[bytes, dict]:
        """Full pipeline for one image; safe to call from many threads."""
        t = self.preprocess(data, mode=mode)
        h, w = int(t.shape[2]), int(t.shape[3])

        if mode == "patch":
            with self.lock:                   # serialize GPU/CPU heavy passes
                out_arr, n_patches = self._denoise_patched(t)
            img = Image.fromarray(
                (np.clip(out_arr, 0, 1) * 255).astype(np.uint8), mode="L")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png = buf.getvalue()
            meta = {
                "input_size": [w, h],       # what the network effectively saw
                "output_size": [w, h],      # == original size, never downscaled
                "device": str(self.device),
                "mode": "patch",
                "patches": n_patches,
                "patch_size": self.patch_size,
                "patch_overlap": self.patch_overlap,
            }
        else:
            t = t.to(self.device)
            with self.lock:
                out = self.model(t).float().cpu()
            png = self.postprocess(out)
            meta = {
                "input_size": [w, h],
                "output_size": [w, h],
                "device": str(self.device),
                "mode": "resize",
                "patches": 1,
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
    device = resolve_device(device_str)
    model = load_model(weights_path, device=device, base=base, depth=depth,
                       double_conv=double_conv)
    _predictor = Predictor(model=model, device=device, weight_path=str(weights_path))
    _init_error = None
    logger.info("Predictor initialised on device %s", device)
    return _predictor


def set_unloaded(reason: str) -> None:
    global _predictor, _init_error
    _predictor = None
    _init_error = reason


def get_predictor() -> Predictor | None:
    return _predictor


def get_init_error() -> str | None:
    return _init_error
