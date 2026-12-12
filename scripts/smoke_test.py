#!/usr/bin/env python3
"""End-to-end smoke test: run the FastAPI app with uvicorn, POST a synthetic
dirty document image to /denoise, save the result, print metrics.

Usage:  python scripts/smoke_test.py [--url http://127.0.0.1:8000] [--save out.png]
Works against both the local app and `docker compose up` (default URL).
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageDraw


def make_dirty_document(w: int = 640, h: int = 860) -> bytes:
    """Synthetic 'dirty document': text-like strokes + speckle noise."""
    rng = np.random.default_rng(42)
    img = np.full((h, w), 235, dtype=np.float32)          # paper
    pil = Image.fromarray(img.astype(np.uint8), "L")
    d = ImageDraw.Draw(pil)
    for y in range(80, h - 60, 34):                        # fake text lines
        x = 60
        while x < w - 90:
            seg = int(rng.integers(20, 90))
            d.line([(x, y), (x + seg, y)], fill=int(rng.integers(20, 70)), width=3)
            x += seg + 12
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr += rng.normal(0, 0.12, arr.shape)                  # gaussian speckle
    arr = np.clip(arr, 0, 1)
    out = io.BytesIO()
    Image.fromarray((arr * 255).astype(np.uint8), "L").save(out, format="PNG")
    return out.getvalue()


def multipart_body(filename: str, data: bytes, content_type: str = "image/png"):
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-10 else float(-10 * np.log10(mse))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--save", default=None, help="save denoised PNG to this path")
    args = ap.parse_args()

    print(f"[1/4] GET {args.url}/health")
    try:
        with urllib.request.urlopen(args.url + "/health", timeout=15) as r:
            health = r.read().decode()
        print("      ", health.strip()[:300])
    except urllib.error.HTTPError as e:
        print("       health returned", e.code, "(model may be missing)")
    except Exception as e:  # noqa: BLE001
        print(f"       FAILED to reach server: {e}")
        return 1

    png = make_dirty_document()
    body, ctype = multipart_body("dirty.png", png)
    req = urllib.request.Request(args.url + "/denoise?format=json", data=body,
                                 headers={"Content-Type": ctype}, method="POST")
    print(f"[2/4] POST /denoise ({len(png)} bytes uploaded)")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        print("       ERROR", e.code, e.read().decode()[:400])
        return 1
    dt = time.perf_counter() - t0

    import json
    js = json.loads(payload)
    out_bytes = io.BytesIO(js["image_base64"] and __import__("base64").b64decode(js["image_base64"]))
    print(f"[3/4] OK in {dt:.2f}s | meta: input={js['input_size']} output={js['output_size']} device={js['device']}")

    dirty = np.asarray(Image.open(io.BytesIO(png)).convert("L"), np.float32) / 255
    clean = np.asarray(Image.open(out_bytes).convert("L"), np.float32) / 255
    if dirty.shape != clean.shape:
        clean = np.asarray(Image.open(out_bytes).convert("L").resize(
            (dirty.shape[1], dirty.shape[0])), np.float32) / 255
    print(f"[4/4] PSNR(input vs output) = {psnr(dirty, clean):.2f} dB  "
          f"(untrained model => expect low change; trained model on real docs should improve)")

    if args.save:
        Image.fromarray((clean * 255).astype(np.uint8), "L").save(args.save)
        print("Saved result ->", args.save)
    print("\nSMOKE TEST PASSED ✔")
    return 0


if __name__ == "__main__":
    sys.exit(main())
