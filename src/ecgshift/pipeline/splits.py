"""Patient-wise train / val / test split within every source.

The split is a fixed hash of patient_id, so it is identical across training seeds and
configurations: every model that is scored on source T is scored on the same test
records. CODE-15% is external and used only as a test set.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _unit_hash(s: str, salt: str) -> float:
    h = hashlib.sha1(f"{salt}:{s}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign_splits(df: pd.DataFrame, test: float = 0.2, val: float = 0.1,
                  salt: str = "ecgshift-v1") -> pd.Series:
    u = df["patient_id"].astype(str).map(lambda p: _unit_hash(p, salt))
    split = np.where(u < test, "test", np.where(u < test + val, "val", "train"))
    split = pd.Series(split, index=df.index, name="split")
    split[df["source"] == "code15"] = "test"
    return split
