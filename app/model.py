"""Baseline U-Net-like denoising autoencoder (Part 1 architecture, inference-ready).

Input/output: (B, 1, H, W) float tensors in [0, 1].
The architecture is copied verbatim from the training notebook so that weights
trained there load here without any renaming.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)


class ConvBlock(nn.Module):
    def __init__(self, i: int, o: int, double: bool = True):
        super().__init__()
        layers = [nn.Conv2d(i, o, 3, padding=1), gn(o), nn.SiLU(inplace=True)]
        if double:
            layers += [nn.Conv2d(o, o, 3, padding=1), gn(o), nn.SiLU(inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineUNet(nn.Module):
    """Свёрточный автоэнкодер со skip-connections. Вход/выход: (B,1,H,W) в [0,1]."""

    def __init__(self, base: int = 32, depth: int = 4, in_ch: int = 1, double_conv: bool = True):
        super().__init__()
        self.depth = depth
        chs = [base * 2 ** i for i in range(depth)]
        self.pool = nn.MaxPool2d(2)
        self.encs = nn.ModuleList([
            ConvBlock(in_ch if i == 0 else chs[i - 1], chs[i], double_conv)
            for i in range(depth)
        ])
        self.decs = nn.ModuleList([
            ConvBlock(chs[i] + chs[i - 1], chs[i - 1], double_conv)
            for i in range(depth - 1, 0, -1)
        ])
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        m = 2 ** (self.depth - 1)
        ph, pw = (m - h % m) % m, (m - w % m) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")

        skips = []
        for i, enc in enumerate(self.encs):
            if i:
                x = self.pool(x)
            x = enc(x)
            skips.append(x)

        d = skips[-1]
        for k, dec in enumerate(self.decs):
            s = skips[-2 - k]
            d = F.interpolate(d, size=s.shape[-2:], mode="bilinear", align_corners=False)
            d = dec(torch.cat([d, s], dim=1))

        return torch.sigmoid(self.head(d))[..., :h, :w]


DEFAULT_ARCH = {"base": 32, "depth": 4, "double_conv": True}


def build_model(base: int = 32, depth: int = 4, double_conv: bool = True) -> BaselineUNet:
    return BaselineUNet(base=base, depth=depth, double_conv=double_conv)


def load_model(weights_path: str, device: torch.device | None = None,
               base: int = 32, depth: int = 4, double_conv: bool = True) -> BaselineUNet:
    """Load trained checkpoint (.pt with a state_dict) and put the model in eval mode."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(base=base, depth=depth, double_conv=double_conv)
    state = torch.load(weights_path, map_location="cpu")
    # Support both raw state_dict and wrapped checkpoints like {"state_dict": ...}
    if isinstance(state, dict) and "state_dict" in state and not any(
            k.startswith(("encs.", "decs.", "head.")) for k in state.keys()):
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model
