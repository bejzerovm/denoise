#!/usr/bin/env python3
"""Create an UNTRAINED checkpoint with the exact BaselineUNet architecture,
so the service (and its tests) can run before real weights are dropped into
models/best_model.pt.

Usage:  python scripts/make_dummy_weights.py [out_path]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.model import build_model  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent.parent / "models" / "best_model.pt"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(base=32, depth=4, double_conv=True)  # random init on purpose
    n_params = sum(p.numel() for p in model.parameters())

    # sanity: forward works for arbitrary sizes (padding logic inside the net)
    with torch.no_grad():
        y = model(torch.rand(1, 1, 300, 217))
    assert y.shape == (1, 1, 300, 217), y.shape

    torch.save(model.state_dict(), out)
    print(f"Saved UNTRAINED dummy weights ({n_params:,} params) -> {out}")
    print("NOTE: outputs are meaningless until you replace this file with a trained checkpoint.")


if __name__ == "__main__":
    main()
