"""Fixed 1D ResNet for 12-lead ECG (held constant across all experiments).

Stem conv (k=15, stride 2) -> 4 stages x 2 residual blocks (k=9), channel widths
w, 2w, 3w, 4w, each later stage downsampling by 2 -> global average pool -> linear.
With w = 64 this has ~2.6M parameters and sees a 7 s, 500 Hz window (3,500 samples).
"""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, k: int = 9, p_drop: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride, k // 2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Conv1d(c_out, c_out, k, 1, k // 2, bias=False), nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Identity() if (stride == 1 and c_in == c_out) else nn.Sequential(
            nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ResNet1d(nn.Module):
    def __init__(self, n_classes: int, width: int = 64, n_leads: int = 12):
        super().__init__()
        w = [width, 2 * width, 3 * width, 4 * width]
        self.stem = nn.Sequential(nn.Conv1d(n_leads, w[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(w[0]), nn.ReLU(inplace=True))
        layers, c = [], w[0]
        for i, c_out in enumerate(w):
            layers += [Block(c, c_out, 1 if i == 0 else 2), Block(c_out, c_out, 1)]
            c = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(self.stem(x)).mean(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
