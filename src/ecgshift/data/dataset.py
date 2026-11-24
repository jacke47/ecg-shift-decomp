"""Torch dataset over the cached signal memmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def open_cache(processed: str | Path, acquisition: bool):
    processed = Path(processed)
    name = "signals_bandpass.npy" if acquisition else "signals_raw.npy"
    return np.load(processed / name, mmap_mode="r"), np.load(processed / "lengths.npy")


class ECGWindows(Dataset):
    """Returns (x (12, window) float32, y, mask, weight) for cache rows `rows`.

    train=True takes a random window inside the valid part of the record; otherwise
    the centered window. Records shorter than the window are zero-padded. With
    zscore=True each lead of the window is standardized (acquisition factor).
    """

    def __init__(self, signals, lengths, rows, y, mask, weight=None, window=3500,
                 train=False, zscore=False):
        self.signals, self.lengths = signals, lengths
        self.rows = np.asarray(rows)
        self.y, self.mask = y.astype(np.float32), mask.astype(np.float32)
        self.weight = np.ones(len(rows), np.float32) if weight is None else weight.astype(np.float32)
        self.window, self.train, self.zscore = window, train, zscore

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        n = int(self.lengths[r])
        if n > self.window:
            start = np.random.randint(0, n - self.window + 1) if self.train else (n - self.window) // 2
        else:
            start = 0
        x = np.zeros((12, self.window), np.float32)
        seg = np.asarray(self.signals[r, :, start : start + min(n, self.window)], np.float32)
        x[:, : seg.shape[1]] = seg
        if self.zscore:
            v = x[:, : max(seg.shape[1], 1)]
            x = (x - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-3)
            x[:, seg.shape[1]:] = 0.0
        return (torch.from_numpy(x), torch.from_numpy(self.y[i]),
                torch.from_numpy(self.mask[i]), torch.tensor(self.weight[i]))
