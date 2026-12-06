"""The three switchable factors and the experiment design built from them.

Acquisition (A)  off: resampled raw signal in mV.
                 on : 1-45 Hz band-pass (cached) + per-lead z-score of each window.
Labels (L)       off: Challenge labels as distributed; every group counts as annotated
                      everywhere (absent = negative), the usual Challenge practice.
                 on : PTB-XL fixes + per-subsource annotation masks (unannotated groups
                      are excluded from the loss instead of counted as negatives) +
                      mask fixes (MASK_FIXES), currently "nsr_rhythm": in sources that
                      use NSR to mean "normal ECG" (Georgia, CPSC), a record with any
                      finding (scored or unscored) but no rhythm label (scored, or an
                      unscored rhythm statement) has unknown NSR status, so NSR is
                      masked for it instead of counted as negative.
Population (P)   off: uniform sample weights.
                 on : training records reweighted so the age x sex distribution matches
                      the held-out target (uses target demographics only, no labels).

Evaluation always uses the same label set for a given target, whatever the
configuration: groups annotated by the target and by at least one training source,
with at least `min_pos` positives in the target's test split. This keeps the gap
comparable across the 8 configurations so Shapley shares are well defined.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..labels.ptbxl import FIXES, PVC_REMAP_SUBSOURCES, PVC_SCORED, apply_fixes
from ..labels.scored import ScoredClasses

CODE15_GROUPS = {"IAVB", "CRBBB|RBBB", "CLBBB|LBBB", "SB", "STach", "AF"}
RHYTHM_GROUPS = {"NSR", "SB", "STach", "SA", "AF", "AFL", "PR", "Brady"}
# Subsources whose NSR label is exclusive ("normal ECG"): NSR never co-occurs with another
# scored finding, and most abnormal records carry no rhythm label at all.
NSR_AS_NORMAL_SUBSOURCES = ("georgia", "cpsc_2018", "cpsc_2018_extra")
MASK_FIXES = ("nsr_rhythm",)
# Unscored SNOMED codes that are rhythm statements (dx_mapping_unscored.csv): a record carrying
# one has a known, non-NSR rhythm, so the nsr_rhythm mask leaves its NSR negative. Single-beat
# codes (escape beats, premature complexes) are not rhythm statements and are left out.
UNSCORED_RHYTHM_CODES = frozenset({
    "233892002",   # accelerated atrial escape rhythm
    "61277005",    # accelerated idioventricular rhythm
    "426664006",   # accelerated junctional rhythm
    "195080001",   # atrial fibrillation and flutter
    "251268003",   # atrial pacing pattern
    "106068003",   # atrial rhythm
    "713422000",   # atrial tachycardia
    "233917008",   # av block
    "50799005",    # atrioventricular dissociation
    "29320008",    # atrioventricular junctional rhythm
    "251166008",   # atrioventricular node reentrant tachycardia
    "233897008",   # atrioventricular reentrant tachycardia
    "74615001",    # brady tachy syndrome
    "426749004",   # chronic atrial fibrillation
    "698247007",   # cardiac dysrhythmia
    "27885002",    # complete heart block
    "204384007",   # congenital incomplete atrioventricular heart block
    "195042002",   # 2nd degree av block
    "426183003",   # mobitz type II atrioventricular block
    "49260003",    # idioventricular rhythm
    "426995002",   # junctional escape
    "426648003",   # junctional tachycardia
    "54016002",    # mobitz type i wenckebach atrioventricular block
    "282825002",   # paroxysmal atrial fibrillation
    "67198005",    # paroxysmal supraventricular tachycardia
    "425856008",   # paroxysmal ventricular tachycardia
    "314208002",   # rapid atrial fibrillation
    "17366009",    # sinus atrium to atrial wandering rhythm
    "65778007",    # sinoatrial block
    "5609005",     # sinus arrest
    "60423000",    # sinus node dysfunction
    "426761007",   # supraventricular tachycardia
    "81898007",    # ventricular escape rhythm
    "164896001",   # ventricular fibrillation
    "111288001",   # ventricular flutter
    "251266004",   # ventricular pacing pattern
    "164895002",   # ventricular tachycardia
    "195101003",   # wandering atrial pacemaker
})
# The label factor's parts, each switchable for the one-at-a-time analysis (H1):
# the four PTB-XL fixes, the NSR mask fix, and the per-subsource annotation masks.
LABEL_PARTS = FIXES + MASK_FIXES + ("annotation",)


@dataclass(frozen=True)
class Config:
    acquisition: bool
    labels: bool
    population: bool

    @property
    def name(self) -> str:
        return "".join(c if on else "-" for c, on in zip("ALP", (self.acquisition, self.labels, self.population)))


ALL_CONFIGS = tuple(Config(*bits) for bits in itertools.product([False, True], repeat=3))


def annotation_mask(sc: ScoredClasses, subsources: pd.Series, fixes=()) -> np.ndarray:
    """(N, n_groups) bool: which groups each record's subsource annotated.

    The table comes from the labels as distributed, so it must also count groups that a
    label fix creates: with the "pvc" fix PTB-XL annotates premature ventricular
    contractions (its SCP PVC statement was mapped to an unscored code), and so does CPSC 2018
    (its PVC class landed on the same unscored code). Without this the
    remapped PVC labels would be masked straight back out of the loss.
    """
    table = {s: sc.annotated(s) for s in sc.counts.columns}
    if "pvc" in fixes:
        for sub in PVC_REMAP_SUBSOURCES:
            table[sub] = table[sub] | sc.encode([PVC_SCORED]).astype(bool)
    code15 = np.array([a in CODE15_GROUPS for a in sc.abbrevs])
    table["code15"] = code15
    return np.stack([table[s] for s in subsources])


def label_matrix(sc: ScoredClasses, dx: pd.Series) -> np.ndarray:
    return np.stack([sc.encode(filter(None, s.split(","))) for s in dx]).astype(np.float32)


def nsr_rhythm_unknown(sc: ScoredClasses, Y: np.ndarray, subsources: pd.Series,
                       dx: pd.Series | None = None) -> np.ndarray:
    """(N,) bool: records whose NSR status is unknown (a finding present, no rhythm label).

    With `dx` (the records' SNOMED codes), findings include unscored diagnoses (ST changes,
    old MI, LVH, ...) and unscored rhythm statements (SVT, pacing, junctional, ...) count as
    rhythm labels; without it only scored groups are considered.
    """
    rhythm = np.array([a in RHYTHM_GROUPS for a in sc.abbrevs])
    has_rhythm = Y[:, rhythm].any(1)
    if dx is None:
        has_finding = Y[:, ~rhythm].any(1)
    else:
        codes = [set(filter(None, s.split(","))) for s in dx]
        has_rhythm = has_rhythm | np.array([bool(c & UNSCORED_RHYTHM_CODES) for c in codes])
        has_finding = np.array([bool(c) for c in codes])     # rhythm records are excluded below
    return subsources.isin(NSR_AS_NORMAL_SUBSOURCES).to_numpy() & has_finding & ~has_rhythm


def labels_for(df: pd.DataFrame, sc: ScoredClasses, labels_on: bool,
               fixes=FIXES, mask_fixes=MASK_FIXES, annotation: bool = True
               ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (filtered index, Y, train mask) under the label factor.

    `fixes` / `mask_fixes` select which label fixes the "on" level applies (all by default;
    subsets are for the one-fix-at-a-time analysis).
    """
    unknown = set(mask_fixes) - set(MASK_FIXES)
    if unknown:
        raise ValueError(f"unknown mask fixes: {unknown}")
    if labels_on:
        df = apply_fixes(df, fixes)
        Y = label_matrix(sc, df["dx"])
        if annotation:
            mask = annotation_mask(sc, df["subsource"], fixes)
        else:
            mask = np.ones((len(df), sc.n), bool)
            mask[(df["source"] == "code15").to_numpy()] = annotation_mask(sc, pd.Series(["code15"]))[0]
        if "nsr_rhythm" in mask_fixes:
            mask[nsr_rhythm_unknown(sc, Y, df["subsource"], df["dx"]), sc.sinus_rhythm] = False
        return df, Y, mask
    else:
        mask = np.ones((len(df), sc.n), bool)
        # CODE-15% only has six labels; never treat its other groups as negatives.
        mask[(df["source"] == "code15").to_numpy()] = annotation_mask(sc, pd.Series(["code15"]))[0]
    return df, label_matrix(sc, df["dx"]), mask


def labels_for_parts(df: pd.DataFrame, sc: ScoredClasses, parts) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Label factor with only `parts` (subset of LABEL_PARTS) on; () == off, LABEL_PARTS == on."""
    parts = set(parts)
    if parts - set(LABEL_PARTS):
        raise ValueError(f"unknown label parts: {parts - set(LABEL_PARTS)}")
    if not parts:
        return labels_for(df, sc, False)
    return labels_for(df, sc, True, fixes=tuple(p for p in FIXES if p in parts),
                      mask_fixes=tuple(p for p in MASK_FIXES if p in parts), annotation="annotation" in parts)


def eval_groups(sc: ScoredClasses, target: str, train_sources: list[str],
                y_test: np.ndarray, min_pos: int = 10) -> np.ndarray:
    """Fixed label set used to score target `target` (same for all configurations)."""
    from ..labels.scored import SOURCE_OF_SUBSOURCE
    subs = lambda srcs: [s for s, src in SOURCE_OF_SUBSOURCE.items() if src in srcs]
    tgt = np.array([a in CODE15_GROUPS for a in sc.abbrevs]) if target == "code15" \
        else np.any([sc.annotated(s) for s in subs([target])], axis=0)
    trn = np.any([sc.annotated(s) for s in subs(train_sources)], axis=0)
    return tgt & trn & (y_test.sum(0) >= min_pos)


def age_sex_bins(df: pd.DataFrame, age_bins: list[float]) -> pd.Series:
    age = pd.cut(df["age"], age_bins, right=False, labels=False)
    age = age.fillna(-1).astype(int).astype(str)       # unknown age is its own bin
    return age + "_" + df["sex"].astype(str)


def population_weights(train: pd.DataFrame, target: pd.DataFrame, age_bins: list[float],
                       clip: float = 10.0) -> np.ndarray:
    """Importance weights w = p_target(bin) / p_train(bin), clipped and mean-normalized."""
    bt, bg = age_sex_bins(train, age_bins), age_sex_bins(target, age_bins)
    p_tr = bt.value_counts(normalize=True)
    p_tg = bg.value_counts(normalize=True)
    w = (bt.map(p_tg).fillna(0.0) / bt.map(p_tr)).to_numpy(float)
    w = np.clip(w, 0.0, clip)
    return (w / w.mean()).astype(np.float32)
