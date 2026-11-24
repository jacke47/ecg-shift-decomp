"""CODE-15% (Ribeiro et al., Zenodo 4916206): external test set.

Each HDF5 part holds ``exam_id`` (N,) and ``tracings`` (N, 4096, 12) at 400 Hz. Shorter
recordings (~7.3 s) are zero-padded symmetrically to 4096 samples, and each part ends
with an all-zero dummy row whose exam_id is 0. Lead order is the standard 12-lead order.

The six CODE labels are mapped to the SNOMED codes of the corresponding Challenge
scored groups, so ``ScoredClasses.encode`` works unchanged. CODE-15% annotates only
these six groups; all other groups are masked when it is the target.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

FS = 400.0

# CODE-15% column -> SNOMED-CT code of the matching Challenge scored group.
LABEL_TO_SNOMED: dict[str, str] = {
    "1dAVb": "270492004",   # IAVB
    "RBBB": "59118001",     # RBBB (group CRBBB|RBBB)
    "LBBB": "164909002",    # LBBB (group CLBBB|LBBB)
    "SB": "426177001",      # sinus bradycardia
    "ST": "427084000",      # sinus tachycardia
    "AF": "164889003",      # atrial fibrillation
}


def trim_padding(tracing: np.ndarray) -> np.ndarray:
    """Drop the leading/trailing all-zero rows added to pad a record to 4096 samples."""
    nz = np.flatnonzero(np.abs(tracing).sum(axis=1) > 0)
    if nz.size == 0:
        return tracing[:0]
    return tracing[nz[0] : nz[-1] + 1]


def build_index(code15_dir: str | Path) -> pd.DataFrame:
    """One row per exam present in the downloaded HDF5 parts."""
    code15_dir = Path(code15_dir)
    exams = pd.read_csv(code15_dir / "exams.csv")
    rows = []
    for part in sorted(code15_dir.glob("exams_part*.hdf5")):
        with h5py.File(part, "r") as f:
            ids = f["exam_id"][:]
        for i, eid in enumerate(ids):
            if eid != 0:                       # skip the dummy padding row
                rows.append((int(eid), part.name, i))
    loc = pd.DataFrame(rows, columns=["exam_id", "h5_file", "h5_row"])
    df = loc.merge(exams, on="exam_id", how="left", validate="one_to_one")

    dx = df[list(LABEL_TO_SNOMED)].astype(bool)
    codes = dx.apply(lambda r: ",".join(LABEL_TO_SNOMED[c] for c in dx.columns if r[c]), axis=1)
    return pd.DataFrame({
        "record_id": "code15_" + df["exam_id"].astype(str),
        "subsource": "code15",
        "source": "code15",
        "path": (code15_dir / df["h5_file"]).astype(str),
        "h5_row": df["h5_row"],
        "fs": FS,
        "n_samples": np.nan,                   # filled in when signals are cached (after trimming)
        "age": df["age"].astype(float),
        "sex": np.where(df["is_male"], "M", "F"),
        "dx": codes,
        "patient_id": "code15_" + df["patient_id"].astype(str),
    })


def read_signals(h5_path: str | Path, rows: np.ndarray) -> list[np.ndarray]:
    """Read several exams from one part; returns trimmed (n, 12) float32 arrays."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    with h5py.File(h5_path, "r") as f:
        block = f["tracings"][rows[order]]     # h5py needs increasing indices
    out = [None] * len(rows)
    for j, k in enumerate(order):
        out[k] = trim_padding(block[j]).astype(np.float32)
    return out
