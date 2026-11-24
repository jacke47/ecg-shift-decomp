"""Signal cache: every record resampled to a common rate and stored in two memmaps.

    signals_raw.npy       float16 (N, 12, L)  mV, resampled only
    signals_bandpass.npy  float16 (N, 12, L)  mV, band-pass filtered (acquisition factor)
    lengths.npy           int32   (N,)        valid samples per record (rest is zero)

L = max_seconds * fs (10 s at 500 Hz = 5000). Longer records (CPSC, up to 60 s) keep their
first L samples. Filtering is applied to the full record before cropping so the stored
window has no filter edge effects. Row i of the memmaps is row i of index.parquet.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def resample(sig: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling along time; sig is (n_samples, 12)."""
    if fs_in == fs_out:
        return sig
    r = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(sig, r.numerator, r.denominator, axis=0).astype(np.float32)


def bandpass(sig: np.ndarray, fs: float, lo: float, hi: float, order: int) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    if sig.shape[0] <= 3 * (2 * order + 1) * 2:   # too short for filtfilt padding
        return sig
    return sosfiltfilt(sos, sig, axis=0).astype(np.float32)


def prepare(sig: np.ndarray, fs_in: float, fs: float, length: int,
            band: tuple[float, float], order: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (raw, filtered) as (12, length) float16 plus the valid length."""
    sig = np.nan_to_num(sig, nan=0.0)
    sig = resample(sig, fs_in, fs)
    filt = bandpass(sig, fs, band[0], band[1], order)
    n = min(len(sig), length)
    out_raw = np.zeros((12, length), np.float16)
    out_flt = np.zeros((12, length), np.float16)
    # float16 range is +-65504; clip to a generous physiological range first.
    out_raw[:, :n] = np.clip(sig[:n].T, -100, 100)
    out_flt[:, :n] = np.clip(filt[:n].T, -100, 100)
    return out_raw, out_flt, n
