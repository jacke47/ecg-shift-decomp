"""Common record index across all sources.

Columns: record_id, subsource, source, path, h5_row, fs, n_samples, age, sex, dx,
patient_id, plus PTB-XL metadata columns (ptbxl_ecg_id, ptbxl_validated_by_human,
ptbxl_scp_codes) used by the label-fix factor.

Patient IDs: the Challenge headers carry none. For PTB-XL we recover them from the
original metadata (Challenge record HRnnnnn == PTB-XL ecg_id nnnnn; checked via age/sex
agreement). For the other Challenge subsources each record is treated as its own
patient; patient-wise splitting therefore only matters inside PTB-XL and CODE-15%.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..labels.scored import SOURCE_OF_SUBSOURCE
from . import code15
from .challenge import parse_header


def _header_row(hea: str) -> dict:
    h = parse_header(hea)
    sub = Path(hea).parts[-3]
    return {
        "record_id": h.record,
        "subsource": sub,
        "source": SOURCE_OF_SUBSOURCE[sub],
        "path": hea,
        "h5_row": -1,
        "fs": h.fs,
        "n_samples": h.n_samples,
        "age": h.age,
        "sex": h.sex,
        "dx": ",".join(h.dx),
    }


def challenge_index(challenge_dir: str | Path, workers: int = 32) -> pd.DataFrame:
    challenge_dir = Path(challenge_dir)
    heas = sorted(
        str(p)
        for sub in SOURCE_OF_SUBSOURCE
        for p in (challenge_dir / sub).glob("g*/*.hea")
    )
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_header_row, heas, chunksize=512))
    return pd.DataFrame(rows)


def attach_ptbxl_meta(df: pd.DataFrame, ptbxl_meta_dir: str | Path) -> pd.DataFrame:
    """Add PTB-XL patient IDs and validation metadata; checks the ID mapping."""
    db = pd.read_csv(Path(ptbxl_meta_dir) / "ptbxl_database.csv", index_col="ecg_id")
    df = df.copy()
    is_ptb = df["subsource"] == "ptb-xl"
    ecg_id = df.loc[is_ptb, "record_id"].str.removeprefix("HR").astype(int)
    df["ptbxl_ecg_id"] = pd.Series(ecg_id, index=ecg_id.index).reindex(df.index).astype("Int64")

    meta = db.reindex(ecg_id.values)
    meta.index = ecg_id.index
    found = meta["age"].notna() | meta["sex"].notna()
    # Mapping check: where both are known, age and sex must agree.
    sex_ptb = meta["sex"].map({0: "M", 1: "F"})
    both = found & df.loc[is_ptb, "age"].notna()
    age_ok = (meta.loc[both, "age"] == df.loc[is_ptb][both]["age"]).mean()
    sex_ok = (sex_ptb[found] == df.loc[is_ptb][found]["sex"]).mean()
    if age_ok < 0.99 or sex_ok < 0.99:
        raise ValueError(f"PTB-XL ID mapping looks wrong: age agree {age_ok:.3f}, sex agree {sex_ok:.3f}")

    df["ptbxl_validated_by_human"] = pd.Series(meta["validated_by_human"], dtype="boolean").reindex(df.index)
    df["ptbxl_scp_codes"] = meta["scp_codes"].reindex(df.index)
    pid = meta["patient_id"].dropna().astype(int).astype(str)
    df["patient_id"] = df["record_id"]
    df.loc[pid.index, "patient_id"] = "ptbxl_" + pid
    df["ptbxl_in_meta"] = pd.Series(found, dtype="boolean").reindex(df.index)
    return df


def clean_age(age: pd.Series) -> pd.Series:
    """PTB-XL codes ages >= 90 as 300 (anonymization) -> 90; CPSC codes unknown as -1 -> NaN."""
    age = age.astype(float).copy()
    age[age == 300] = 90.0
    age[age < 0] = np.nan
    return age


def build_index(raw_dir: str | Path, workers: int = 32) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    ch = challenge_index(raw_dir / "challenge2021", workers)
    ch = attach_ptbxl_meta(ch, raw_dir / "ptbxl_meta")
    cd = code15.build_index(raw_dir / "code15")
    df = pd.concat([ch, cd], ignore_index=True)
    df["age"] = clean_age(df["age"])
    if df["record_id"].duplicated().any():
        raise ValueError("duplicate record IDs across sources")
    return df
