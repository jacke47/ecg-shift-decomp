"""Reading PhysioNet Challenge 2021 records (WFDB header + MATLAB v4 signal file).

We parse the headers ourselves rather than going through ``wfdb.rdrecord`` because
(a) it is much faster over ~88k small files on NFS, and (b) wfdb maps the int16 value
-32768 to NaN, while in these files it marks a saturated sample, not a missing one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
INT16_MIN, INT16_MAX = -32768, 32767


@dataclass
class Header:
    record: str              # taken from the signal file name (see parse_header)
    signal_file: str
    fs: float
    n_samples: int
    leads: tuple[str, ...]
    gains: np.ndarray        # ADC units per mV, one per lead
    baselines: np.ndarray    # ADC baseline, one per lead
    age: float               # NaN if unknown
    sex: str                 # "M", "F" or "U"
    dx: tuple[str, ...]      # SNOMED-CT codes as strings


def _parse_gain(field: str) -> tuple[float, int]:
    # e.g. "1000.0(0)/mV" -> gain 1000.0, baseline 0
    value = field.split("/")[0]
    if "(" in value:
        g, b = value.split("(")
        return float(g), int(b.rstrip(")"))
    return float(value), 0


def parse_header(path: str | Path) -> Header:
    lines = Path(path).read_text().splitlines()
    rec, n_sig, fs, n_samp = lines[0].split()[:4]
    n_sig = int(n_sig)
    gains, bases, leads = [], [], []
    signal_file = lines[1].split()[0]
    for line in lines[1 : 1 + n_sig]:
        f = line.split()
        g, b = _parse_gain(f[2])
        gains.append(g)
        bases.append(b)
        leads.append(f[-1])
    meta = {}
    for line in lines[1 + n_sig :]:
        if line.startswith("#") and ":" in line:
            k, v = line[1:].split(":", 1)
            meta[k.strip().lower()] = v.strip()
    try:
        age = float(meta.get("age", "nan"))
    except ValueError:
        age = math.nan
    sex = {"male": "M", "female": "F"}.get(meta.get("sex", "").lower(), "U")
    dx = tuple(c.strip() for c in meta.get("dx", "").split(",") if c.strip())
    # One Ningbo header is misnamed (S23074.hea describes JS23074.mat), so the signal
    # file named inside the header is authoritative for both the file and the record ID.
    rec = Path(signal_file).stem
    return Header(rec, signal_file, float(fs), int(n_samp), tuple(leads),
                  np.asarray(gains), np.asarray(bases), age, sex, dx)


def read_signal(hea_path: str | Path, header: Header | None = None) -> tuple[np.ndarray, int]:
    """Return (signal in mV as float32 array of shape (n_samples, 12), n_saturated).

    Leads are reordered to ``LEADS``. Saturated samples (int16 limits) are kept at
    the rail value and counted, not turned into NaN.
    """
    hea_path = Path(hea_path)
    header = header or parse_header(hea_path)
    raw = sio.loadmat(str(hea_path.parent / header.signal_file))["val"]          # (n_leads, n_samples)
    n_sat = int(((raw == INT16_MIN) | (raw == INT16_MAX)).sum())
    sig = ((raw.astype(np.float32) - header.baselines[:, None]) / header.gains[:, None]).astype(np.float32)
    order = [header.leads.index(l) for l in LEADS]
    return np.ascontiguousarray(sig[order].T), n_sat
