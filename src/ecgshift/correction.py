"""Test-time diagnosis-rate (label-shift) correction, applied per class (H3).

Each label is treated as a binary problem with its own prior shift. Two estimators of
the target prior pi_t, both using source validation predictions and *unlabeled* target
predictions only:

  BBSE (Lipton et al. 2018): solve C pi = q, with C the source confusion matrix of the
        thresholded classifier and q the target's predicted-positive rate.
  EM   (Saerens et al. 2002, with calibration as in Alexandari et al. 2020): Platt-
        calibrate on source validation, then iterate prior <- mean adjusted posterior.

Posteriors are then re-weighted by pi_t / pi_s. This is monotone per class, so AUROC
is unchanged; it moves F1 and the Challenge metric at fixed thresholds.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def adjust(p: np.ndarray, pi_s: float, pi_t: float) -> np.ndarray:
    a = p * (pi_t / pi_s)
    b = (1 - p) * ((1 - pi_t) / (1 - pi_s))
    return a / (a + b)


def bbse_prior(y_val, p_val, p_tgt, thr: float) -> float:
    yv, hv = y_val > 0, p_val >= thr
    tpr = (hv & yv).sum() / max(yv.sum(), 1)
    fpr = (hv & ~yv).sum() / max((~yv).sum(), 1)
    q = (p_tgt >= thr).mean()
    if tpr - fpr < 0.05:                         # confusion matrix close to singular
        return float(yv.mean())
    return float(np.clip((q - fpr) / (tpr - fpr), EPS, 1 - EPS))


class Platt:
    def fit(self, p, y):
        z = logit(np.clip(p, EPS, 1 - EPS))[:, None]
        self.m = LogisticRegression(C=1e4).fit(z, y > 0) if 0 < (y > 0).sum() < len(y) else None
        return self

    def __call__(self, p):
        if self.m is None:
            return p
        return self.m.predict_proba(logit(np.clip(p, EPS, 1 - EPS))[:, None])[:, 1]


def em_prior(p_tgt_cal: np.ndarray, pi_s: float, iters: int = 100, tol: float = 1e-6) -> float:
    pi = pi_s
    for _ in range(iters):
        new = float(adjust(p_tgt_cal, pi_s, pi).mean())
        if abs(new - pi) < tol:
            break
        pi = new
    return float(np.clip(pi, EPS, 1 - EPS))


def correct(y_val, p_val, m_val, p_tgt, thresholds, method: str = "em"):
    """Return (corrected target probabilities, estimated target priors, thresholds).

    BBSE keeps the classifier's scale, so the given thresholds are returned. EM works on
    the Platt-calibrated scale, so per-class F1 thresholds are re-tuned on calibrated
    source-validation probabilities (no target labels are used).
    """
    from .evaluate import best_thresholds
    out = p_tgt.copy()
    thr = np.asarray(thresholds, float).copy()
    priors = np.full(p_tgt.shape[1], np.nan)
    for j in range(p_tgt.shape[1]):
        m = m_val[:, j] > 0
        if not m.any() or (y_val[m, j] > 0).sum() < 5:
            continue
        yv, pv = y_val[m, j], p_val[m, j]
        if method == "bbse":
            pi_s = float(np.clip((yv > 0).mean(), EPS, 1 - EPS))
            pi_t = bbse_prior(yv, pv, p_tgt[:, j], thr[j])
            out[:, j] = adjust(p_tgt[:, j], pi_s, pi_t)
        elif method == "em":
            cal = Platt().fit(pv, yv)
            pv_c, pt_c = cal(pv), cal(p_tgt[:, j])
            pi_s = float(np.clip(pv_c.mean(), EPS, 1 - EPS))
            pi_t = em_prior(pt_c, pi_s)
            out[:, j] = adjust(pt_c, pi_s, pi_t)
            thr[j] = best_thresholds(yv[:, None], pv_c[:, None], np.ones((len(yv), 1)))[0]
        else:
            raise ValueError(method)
        priors[j] = pi_t
    return out, priors, thr
