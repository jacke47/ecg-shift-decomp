import numpy as np
import pandas as pd
import pytest
import torch

from ecgshift.attribution import shapley
from ecgshift.correction import adjust, correct
from ecgshift.evaluate import auroc, bootstrap, macro
from ecgshift.models import ResNet1d
from ecgshift.pipeline import ALL_CONFIGS, assign_splits, population_weights


def test_resnet_shapes():
    m = ResNet1d(26, width=16)
    x = torch.randn(3, 12, 3500)
    assert m(x).shape == (3, 26) and m.embed(x).shape == (3, 64)


def test_eight_configs_unique_names():
    names = {c.name for c in ALL_CONFIGS}
    assert len(names) == 8 and "---" in names and "ALP" in names


def test_shapley_additive_case():
    # each factor closes a fixed amount, no interactions
    eff = {"A": 0.03, "L": 0.05, "P": 0.01}
    gap = {}
    for c in ALL_CONFIGS:
        on = [f for f, b in zip("ALP", (c.acquisition, c.labels, c.population)) if b]
        gap[c.name] = 0.20 - sum(eff[f] for f in on)
    phi = shapley(gap)
    for f, e in eff.items():
        assert phi[f] == pytest.approx(e)
    assert phi["A"] + phi["L"] + phi["P"] == pytest.approx(gap["---"] - gap["ALP"])


def test_shapley_splits_interaction_evenly():
    gap = {c.name: 0.2 for c in ALL_CONFIGS}
    gap["AL-"] = gap["ALP"] = 0.1           # only A and L together help
    phi = shapley(gap)
    assert phi["A"] == pytest.approx(0.05) and phi["L"] == pytest.approx(0.05) and phi["P"] == pytest.approx(0)


def test_splits_are_patient_wise_and_stable():
    df = pd.DataFrame({"patient_id": [f"p{i // 3}" for i in range(3000)], "source": "ptbxl"})
    s1, s2 = assign_splits(df), assign_splits(df)
    assert (s1 == s2).all()
    assert df.assign(s=s1).groupby("patient_id")["s"].nunique().max() == 1
    assert 0.15 < (s1 == "test").mean() < 0.25


def test_population_weights_match_target():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame({"age": rng.uniform(20, 90, 5000), "sex": rng.choice(["M", "F"], 5000)})
    tg = pd.DataFrame({"age": rng.uniform(60, 90, 2000), "sex": "M"})
    w = population_weights(tr, tg, [0, 40, 60, 80, 120])
    old = ((tr.age >= 60) & (tr.sex == "M"))
    assert np.average(old, weights=w) > 0.95 and w.mean() == pytest.approx(1.0)


def _shifted(n, prior, rng):
    y = (rng.random(n) < prior).astype(float)
    score = rng.normal(np.where(y > 0, 1.5, -1.5), 1.0)
    return y, 1 / (1 + np.exp(-score))


@pytest.mark.parametrize("method", ["bbse", "em"])
def test_correction_recovers_target_prior(method):
    rng = np.random.default_rng(1)
    yv, pv = _shifted(20000, 0.10, rng)
    yt, pt = _shifted(20000, 0.40, rng)
    _, priors, _ = correct(yv[:, None], pv[:, None], np.ones((len(yv), 1)), pt[:, None], np.array([0.5]), method)
    assert priors[0] == pytest.approx(0.40, abs=0.03)


def test_adjust_is_monotone_so_auroc_unchanged():
    rng = np.random.default_rng(2)
    y, p = _shifted(2000, 0.2, rng)
    q = adjust(p, 0.2, 0.5)
    g = np.ones(1, bool); m = np.ones((len(y), 1))
    assert auroc(y[:, None], p[:, None], m, g)[0] == pytest.approx(auroc(y[:, None], q[:, None], m, g)[0])


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 500)
    (lo, hi), _ = bootstrap(lambda idx: x[idx].mean(), len(x), n=200)
    assert lo < x.mean() < hi
    assert macro(np.array([np.nan, 0.5, 0.7])) == pytest.approx(0.6)


def test_fast_challenge_metric_matches_official():
    from pathlib import Path
    from ecgshift.evaluate import challenge_metric, challenge_metric_fast
    from ecgshift.labels import ScoredClasses
    ev = Path(__file__).resolve().parents[1] / "third_party" / "evaluation-2021"
    sc = ScoredClasses.from_eval_dir(ev)
    rng = np.random.default_rng(0)
    k = len(sc.groups)
    y = (rng.random((400, k)) < 0.1).astype(float)
    p = np.clip(y * 0.5 + rng.random((400, k)) * 0.6, 0, 1)
    thr = np.full(k, 0.5)
    groups = rng.random(k) < 0.7
    assert challenge_metric_fast(y, p, groups, thr, sc) == pytest.approx(challenge_metric(y, p, groups, thr, sc, ev), abs=1e-10)
