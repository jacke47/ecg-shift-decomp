"""Metrics, bootstrap confidence intervals and the LODO gap.

Every per-class metric is computed only over records where that class is annotated
(mask = 1) and only for the evaluation label set of the target (see
pipeline.factors.eval_groups). Macro averages are over that label set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _per_class(fn, y, p, mask, groups):
    out = np.full(y.shape[1], np.nan)
    for j in np.flatnonzero(groups):
        m = mask[:, j] > 0
        yj = y[m, j]
        if 0 < yj.sum() < len(yj):
            out[j] = fn(yj, p[m, j])
    return out


def auroc(y, p, mask, groups):
    return _per_class(roc_auc_score, y, p, mask, groups)


def auprc(y, p, mask, groups):
    return _per_class(average_precision_score, y, p, mask, groups)


def f1(y, p, mask, groups, thresholds):
    def fn(yj, pj, t):
        pred = pj >= t
        tp = (pred & (yj > 0)).sum()
        d = pred.sum() + (yj > 0).sum()
        return 2 * tp / d if d else np.nan
    out = np.full(y.shape[1], np.nan)
    for j in np.flatnonzero(groups):
        m = mask[:, j] > 0
        if y[m, j].sum() > 0:
            out[j] = fn(y[m, j], p[m, j], thresholds[j])
    return out


def best_thresholds(y, p, mask, grid=np.linspace(0.02, 0.98, 49)):
    """Per-class threshold maximizing F1 on validation data."""
    t = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        m = mask[:, j] > 0
        yj, pj = y[m, j] > 0, p[m, j]
        if yj.sum() == 0:
            continue
        f = [2 * (yj & (pj >= g)).sum() / max((pj >= g).sum() + yj.sum(), 1) for g in grid]
        t[j] = grid[int(np.argmax(f))]
    return t


def challenge_metric(y, p, groups, thresholds, sc, eval_dir):
    """Official 2021 Challenge metric restricted to `groups` (NSR always kept as needed)."""
    sys.path.insert(0, str(Path(eval_dir)))
    from evaluate_model import compute_challenge_metric  # noqa: E402
    keep = groups.copy()
    keep[sc.sinus_rhythm] = True
    idx = np.flatnonzero(keep)
    classes = [set(sc.groups[i]) for i in idx]
    labels = y[:, idx] > 0
    outputs = p[:, idx] >= thresholds[idx]
    w = sc.weights[np.ix_(idx, idx)]
    nsr = set(sc.groups[sc.sinus_rhythm])
    return float(compute_challenge_metric(w, labels, outputs, classes, nsr))


def _modified_confusion(labels: np.ndarray, outputs: np.ndarray) -> np.ndarray:
    """Vectorized compute_modified_confusion_matrix: A = (L / n)^T O, n = max(|L ∪ O| per record, 1)."""
    L, O = labels.astype(np.float64), outputs.astype(np.float64)
    n = np.maximum((labels | outputs).sum(1), 1)[:, None]
    return (L / n).T @ O


def challenge_metric_fast(y, p, groups, thresholds, sc):
    """Same value as `challenge_metric`, without the official per-record Python loop (for bootstrap)."""
    keep = groups.copy()
    keep[sc.sinus_rhythm] = True
    idx = np.flatnonzero(keep)
    labels = y[:, idx] > 0
    outputs = p[:, idx] >= thresholds[idx]
    w = sc.weights[np.ix_(idx, idx)]
    inactive = np.zeros_like(labels)
    inactive[:, list(idx).index(sc.sinus_rhythm)] = True
    obs, cor, ina = (np.nansum(w * _modified_confusion(labels, o)) for o in (outputs, labels, inactive))
    return float((obs - ina) / (cor - ina)) if cor != ina else 0.0


def macro(v: np.ndarray) -> float:
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def bootstrap(stat, n_records: int, patients: np.ndarray | None = None, n: int = 1000, seed: int = 0):
    """Patient-level bootstrap of `stat(idx) -> float`; returns (2.5%, 97.5%) and the draws."""
    rng = np.random.default_rng(seed)
    if patients is None:
        patients = np.arange(n_records)
    uniq, inv = np.unique(patients, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        draws.append(stat(idx))
    draws = np.asarray(draws)
    return np.nanpercentile(draws, [2.5, 97.5]), draws
