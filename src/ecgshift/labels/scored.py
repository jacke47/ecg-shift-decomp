"""The 26 scored label groups of the 2021 Challenge and per-dataset annotation masks.

The Challenge scores 30 SNOMED-CT codes but treats four pairs as identical
(CLBBB|LBBB, CRBBB|RBBB, PAC|SVPB, PVC|VPB), giving 26 label groups. The group order
is taken from the official reward matrix (weights.csv) so that the Challenge metric
can be computed directly on our label matrices.

Annotation masks are defined per *subsource* (the original dataset folder), because
the held-out source "cpsc" merges CPSC 2018 (9 original classes) with CPSC-Extra
(a much broader label set). A subsource is treated as having annotated a label group
if it contains at least one positive for any code in the group, using the official
per-dataset counts in dx_mapping_scored.csv.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Subsource = Challenge training folder name; value = column name in dx_mapping_scored.csv.
SUBSOURCES: dict[str, str] = {
    "chapman_shaoxing": "Chapman_Shaoxing",
    "cpsc_2018": "CPSC",
    "cpsc_2018_extra": "CPSC_Extra",
    "georgia": "Georgia",
    "ningbo": "Ningbo",
    "ptb-xl": "PTB_XL",
}

# Held-out source each subsource belongs to.
SOURCE_OF_SUBSOURCE: dict[str, str] = {
    "chapman_shaoxing": "chapman",
    "cpsc_2018": "cpsc",
    "cpsc_2018_extra": "cpsc",
    "georgia": "georgia",
    "ningbo": "ningbo",
    "ptb-xl": "ptbxl",
}


@dataclass(frozen=True)
class ScoredClasses:
    """Label groups, their SNOMED codes, abbreviations and per-subsource annotation."""

    groups: tuple[frozenset[str], ...]   # SNOMED codes in each group, in weights.csv order
    abbrevs: tuple[str, ...]             # e.g. "CRBBB|RBBB"
    weights: np.ndarray                  # 26 x 26 Challenge reward matrix
    counts: pd.DataFrame                 # rows = groups (abbrev), cols = subsources, positives
    sinus_rhythm: int                    # index of the NSR group (needed by the Challenge metric)

    @classmethod
    def from_eval_dir(cls, eval_dir: str | Path) -> "ScoredClasses":
        eval_dir = Path(eval_dir)
        dx = pd.read_csv(eval_dir / "dx_mapping_scored.csv", dtype={"SNOMEDCTCode": str})
        w = pd.read_csv(eval_dir / "weights.csv", index_col=0)
        header = [str(c) for c in w.columns]
        groups = tuple(frozenset(h.split("|")) for h in header)

        code_to_abbrev = dict(zip(dx["SNOMEDCTCode"], dx["Abbreviation"]))
        abbrevs = tuple("|".join(code_to_abbrev[c] for c in h.split("|")) for h in header)

        cols = list(SUBSOURCES.values())
        counts = pd.DataFrame(
            [dx.loc[dx["SNOMEDCTCode"].isin(g), cols].sum(axis=0).values for g in groups],
            index=list(abbrevs),
            columns=list(SUBSOURCES.keys()),
        )
        nsr = next(i for i, g in enumerate(groups) if "426783006" in g)
        return cls(groups, abbrevs, w.to_numpy(dtype=float), counts, nsr)

    @property
    def n(self) -> int:
        return len(self.groups)

    def encode(self, codes: list[str] | set[str]) -> np.ndarray:
        """Multi-hot vector over label groups for a record's SNOMED codes."""
        codes = set(codes)
        return np.array([bool(g & codes) for g in self.groups], dtype=np.float32)

    def annotated(self, subsource: str) -> np.ndarray:
        """Boolean mask: which label groups this subsource annotated at all."""
        return self.counts[subsource].to_numpy() > 0

    def shared(self, subsources_a: list[str], subsources_b: list[str]) -> np.ndarray:
        """Label groups annotated by at least one subsource on each side.

        Used to restrict a source -> target evaluation to labels both sides annotated.
        """
        a = np.any([self.annotated(s) for s in subsources_a], axis=0)
        b = np.any([self.annotated(s) for s in subsources_b], axis=0)
        return a & b
