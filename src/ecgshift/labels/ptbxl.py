"""PTB-XL label fixes (part of the label factor; hypothesis H1).

The Challenge converted PTB-XL SCP statements to SNOMED codes but did not publish the
mapping. We recovered it from co-occurrence on the Challenge headers (every SCP
statement below implies its SNOMED code with P = 1.000). Four fixes, each switchable
so the H1 case study can apply them one at a time:

  validated   drop records whose report was never validated by a human
              (validated_by_human == False; 5,743 of the 21,799 records in the metadata)
  likelihood  drop a diagnostic label whose only supporting statements have
              likelihood < 100. Rhythm and form statements carry likelihood 0
              ("not applicable") and are never dropped.
  pvc         map SCP "PVC" to the scored PVC code. The Challenge mapped it to the
              unscored "ventricular ectopics" code, so PTB-XL never shows PVC.
              CPSC 2018 has the same problem: its PVC class (700 records) was also
              converted to "ventricular ectopics", so with this fix those records get
              the scored PVC code too (see `apply_fixes`; not a PTB-XL fix strictly).
  nsr         assign NSR only from the rhythm statement "SR". The Challenge also
              assigned it from the diagnostic statement "NORM" (normal ECG), which
              labels e.g. sinus bradycardia, sinus tachycardia and even AF records
              as NSR (1,310 records have NORM without SR).

Records absent from the PTB-XL v1.0.3 metadata (38) cannot be checked and are dropped
whenever any fix is on.
"""

from __future__ import annotations

import ast

import pandas as pd

FIXES = ("validated", "likelihood", "pvc", "nsr")

NSR = "426783006"
PVC_SCORED = "427172004"
VENTRICULAR_ECTOPICS = "164884008"     # unscored; CPSC 2018's and PTB-XL's PVC landed here
PVC_REMAP_SUBSOURCES = ("ptb-xl", "cpsc_2018")   # subsources the pvc fix gives scored PVC

# Recovered SCP -> SNOMED mapping, scored groups only.
SCP_TO_SNOMED: dict[str, str] = {
    "AFIB": "164889003", "AFLT": "164890007", "CRBBB": "713427006", "1AVB": "270492004",
    "IRBBB": "713426002", "LAFB": "445118002", "CLBBB": "164909002", "LPR": "164947007",
    "LVOLT": "251146004", "LNGQT": "111975006", "IVCD": "698252002", "NORM": NSR,
    "SR": NSR, "PAC": "284470004", "PACE": "10370003", "QWAVE": "164917005",
    "SARRH": "427393009", "SBRAD": "426177001", "STACH": "427084000", "SVARR": "63593006",
    "NDT": "164934002", "LOWT": "164934002", "NT_": "164934002", "INVT": "59931005",
}


def fix_codes(codes: set[str], scp: dict[str, float], fixes: set[str]) -> set[str]:
    """Apply label-level fixes to one record's SNOMED codes."""
    codes = set(codes)
    if "nsr" in fixes and "SR" not in scp:
        codes.discard(NSR)
    if "pvc" in fixes and "PVC" in scp:
        codes.add(PVC_SCORED)
    if "likelihood" in fixes:
        support: dict[str, list[float]] = {}
        for s, lik in scp.items():
            if s in SCP_TO_SNOMED and not ("nsr" in fixes and s == "NORM"):
                support.setdefault(SCP_TO_SNOMED[s], []).append(lik)
        for code, liks in support.items():
            # keep if any supporting statement is certain (100) or not graded (0)
            if all(0 < l < 100 for l in liks):
                codes.discard(code)
    return codes


def apply_fixes(df: pd.DataFrame, fixes: set[str] | tuple[str, ...]) -> pd.DataFrame:
    """Return a copy of the index with PTB-XL dx codes fixed and records filtered.

    Rows from other subsources are returned unchanged, except that the "pvc" fix also
    adds the scored PVC code to CPSC 2018 records coded "ventricular ectopics".
    """
    fixes = set(fixes)
    unknown = fixes - set(FIXES)
    if unknown:
        raise ValueError(f"unknown PTB-XL fixes: {unknown}")
    if not fixes:
        return df
    df = df.copy()
    ptb = df["subsource"] == "ptb-xl"
    drop = ptb & ~df["ptbxl_in_meta"].fillna(False).astype(bool)
    if "validated" in fixes:
        drop |= ptb & ~df["ptbxl_validated_by_human"].fillna(False).astype(bool)

    keep_ptb = ptb & ~drop
    new_dx = [
        ",".join(sorted(fix_codes(set(filter(None, dx.split(","))), ast.literal_eval(scp), fixes)))
        for dx, scp in zip(df.loc[keep_ptb, "dx"], df.loc[keep_ptb, "ptbxl_scp_codes"])
    ]
    df.loc[keep_ptb, "dx"] = new_dx
    if "pvc" in fixes:
        cpsc = (df["subsource"] == "cpsc_2018") & df["dx"].map(
            lambda s: VENTRICULAR_ECTOPICS in s.split(","))
        df.loc[cpsc, "dx"] = df.loc[cpsc, "dx"].map(lambda s: ",".join(sorted(set(s.split(",")) | {PVC_SCORED})))
    return df[~drop]
