"""Score every finished run, compute LODO gaps, Shapley shares, rate correction and the
source-identification probe. Writes CSV tables to results/tables/.

    python scripts/evaluate_grid.py                 # primary analysis (fixed truth, 1,000 draws)
    python scripts/evaluate_grid.py --truth own     # sensitivity check -> results/tables_own/
    python scripts/evaluate_grid.py --bootstrap 50  # quick look

Scoring rules (see README, "Experimental design"):
  * all configurations of a target are scored on the same test records: the target's
    test split minus records the PTB-XL fixes drop;
  * every configuration is scored against the fully fixed labels (--truth fixed, the default),
    so the label factor measures a change in the *model*, not in the answer key; --truth own
    lets the ground truth follow the configuration's label factor (original vs fixed labels).
    Thresholds always come from each run's own training labels;
  * the evaluation label set of a target is fixed across configurations;
  * bootstrap draws (patient level) are shared by all models of a target, so CIs apply
    to gaps and to Shapley shares, not only to single scores.

Tables:
  scores.csv        config x target x seed x model(pooled|lodo|lodo_em|lodo_bbse) x metric
  per_class.csv     per-class AUROC/F1 of pooled and LODO models (H2)
  gaps.csv          gap per config/target/metric with bootstrap CI, mean over seeds
  shapley.csv       Shapley share per factor/target/metric with CI (H1, H4)
  correction.csv    fraction of the F1 / Challenge gap closed by EM and BBSE (H3)
  probe.csv         source-identification AUROC of frozen LODO embeddings vs gap (H5)
  code15.csv        external CODE-15% scores of each pooled configuration
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from ecgshift.attribution import shapley
from ecgshift.correction import correct
from ecgshift.evaluate import auprc, auroc, best_thresholds, bootstrap, challenge_metric, challenge_metric_fast, f1, macro
from ecgshift.labels.ptbxl import FIXES, apply_fixes
from ecgshift.labels.scored import ScoredClasses
from ecgshift.pipeline import ALL_CONFIGS, eval_groups, labels_for
from ecgshift.train import load_frame

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("auroc", "auprc", "f1", "challenge")


class Truth:
    """Labels and masks indexed by cache row, for original (L off) and fixed (L on) labels."""

    def __init__(self, df, sc):
        self.n = int(df["cache_row"].max()) + 1
        self.Y, self.M = {}, {}
        for on in (False, True):
            d, y, m = labels_for(df, sc, on)
            Y = np.zeros((self.n, sc.n), np.float32); M = np.zeros((self.n, sc.n), np.float32)
            Y[d["cache_row"].values], M[d["cache_row"].values] = y, m
            self.Y[on], self.M[on] = Y, M


def load_run(res, cfg_name, target, seed):
    p = res / cfg_name / target / f"seed{seed}" / "preds.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def probs_for(run, rows):
    pos = {r: i for i, r in enumerate(run["test_rows"])}
    return run["test_prob"][[pos[r] for r in rows]]


def score_all(y, m, p, groups, thr, sc, eval_dir):
    return {
        "auroc": macro(auroc(y, p, m, groups)),
        "auprc": macro(auprc(y, p, m, groups)),
        "f1": macro(f1(y, p, m, groups, thr)),
        "challenge": challenge_metric(y * m, p, groups, thr, sc, eval_dir),
    }


_W = {}


GAP_METRICS = ("auroc", "f1", "challenge")


def _init(models, groups, sc):
    _W["models"], _W["groups"], _W["sc"] = models, groups, sc


def _draw_scores(idx):
    """Macro AUROC, macro F1 and Challenge score of every model on one bootstrap resample (worker)."""
    models, groups, sc = _W["models"], _W["groups"], _W["sc"]
    out = {}
    for key, (y, m, p, thr) in models.items():
        out[key] = (macro(auroc(y[idx], p[idx], m[idx], groups)), macro(f1(y[idx], p[idx], m[idx], groups, thr)),
                    challenge_metric_fast(y[idx] * m[idx], p[idx], groups, thr, sc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.yaml"))
    ap.add_argument("--bootstrap", type=int)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--results", type=Path, help="runs directory (default: paths.results)")
    ap.add_argument("--tables", type=Path, help="output directory (default: results/tables, or results/tables_own with --truth own)")
    ap.add_argument("--targets", help="comma-separated subset of sources")
    ap.add_argument("--seeds", help="comma-separated seeds (default: train.seeds from the config)")
    ap.add_argument("--truth", choices=("own", "fixed"), default="fixed",
                    help="own: ground truth follows each configuration's label factor; "
                         "fixed: every configuration is scored against the fully fixed labels")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    res, eval_dir = a.results or ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["eval_code"]
    n_boot = a.bootstrap or cfg["eval"]["bootstrap"]
    out = a.tables or ROOT / "results" / ("tables" if a.truth == "fixed" else "tables_own"); out.mkdir(parents=True, exist_ok=True)
    targets = a.targets.split(",") if a.targets else cfg["sources"]
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else cfg["train"]["seeds"]

    sc = ScoredClasses.from_eval_dir(eval_dir)
    df = load_frame(cfg)
    truth = Truth(df, sc)
    kept = set(apply_fixes(df, FIXES)["cache_row"])
    test = df[(df["split"] == "test") & df["cache_row"].isin(kept)]

    scores, per_class, gap_rows, shap_rows, corr_rows, probe_rows, code_rows = [], [], [], [], [], [], []
    for target in targets:
        tt = test[test["source"] == target]
        rows = tt["cache_row"].values
        trn = [s for s in cfg["sources"] if s != target]
        # label set: annotated by target and a training source, enough positives under both truths
        n_pos = np.minimum((truth.Y[False][rows] * truth.M[False][rows]).sum(0),
                           (truth.Y[True][rows] * truth.M[True][rows]).sum(0))
        groups = eval_groups(sc, target, trn, n_pos[None], min_pos=10)

        for seed in seeds:
            models = {}
            for c in ALL_CONFIGS:
                pooled = load_run(res, c.name[:2] + "-", "pooled", seed)
                lodo = load_run(res, c.name, target, seed)
                if pooled is None or lodo is None:
                    continue
                # thresholds always come from the run's own (training) labels; only scoring changes
                tl = True if a.truth == "fixed" else c.labels
                y, m = truth.Y[tl][rows], truth.M[tl][rows]
                for kind, run in (("pooled", pooled), ("lodo", lodo)):
                    vr = run["val_rows"]
                    thr = best_thresholds(truth.Y[c.labels][vr], run["val_prob"], truth.M[c.labels][vr])
                    p = probs_for(run, rows)
                    s = score_all(y, m, p, groups, thr, sc, eval_dir)
                    scores += [dict(config=c.name, target=target, seed=seed, model=kind, metric=k, value=v) for k, v in s.items()]
                    pc_auc, pc_f1 = auroc(y, p, m, groups), f1(y, p, m, groups, thr)
                    per_class += [dict(config=c.name, target=target, seed=seed, model=kind, label=sc.abbrevs[j],
                                       auroc=pc_auc[j], f1=pc_f1[j], n_pos=int(y[:, j].sum())) for j in np.flatnonzero(groups)]
                    models[(c.name, kind)] = (y, m, p, thr)
                    if kind == "lodo":
                        for meth in ("em", "bbse"):
                            pc, _, thr_c = correct(truth.Y[c.labels][vr], run["val_prob"], truth.M[c.labels][vr], p, thr, meth)
                            sc_c = score_all(y, m, pc, groups, thr_c, sc, eval_dir)
                            scores += [dict(config=c.name, target=target, seed=seed, model=f"lodo_{meth}", metric=k, value=v)
                                       for k, v in sc_c.items() if k in ("f1", "challenge")]
                # H5 probe: can frozen LODO embeddings tell the target from the training sources?
                te_all = test["cache_row"].values
                pos = {r: i for i, r in enumerate(lodo["test_rows"])}
                sel = [pos[r] for r in te_all if r in pos]
                X = lodo["test_emb"][sel].astype(np.float32)
                is_t = (test.set_index("cache_row").loc[lodo["test_rows"][sel], "source"] == target).to_numpy()
                pr = cross_val_predict(LogisticRegression(max_iter=2000, C=0.1), X, is_t, cv=5, method="predict_proba")[:, 1]
                probe_rows.append(dict(config=c.name, target=target, seed=seed, probe_auroc=roc_auc_score(is_t, pr)))

            # paired bootstrap over target patients, shared by all models
            if not models:
                continue
            pats = tt["patient_id"].values
            uniq, inv = np.unique(pats, return_inverse=True)
            members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
            rng = np.random.default_rng(seed)
            draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]
            with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(models, groups, sc)) as ex:
                boot = list(ex.map(_draw_scores, draws, chunksize=8))
            _init(models, groups, sc)
            full = _draw_scores(np.arange(len(rows)))
            # models are keyed by the LODO config name; its pooled reference is stored under the same name
            names = sorted({n for n, kind in models if kind == "lodo" and (n, "pooled") in models})
            for mi, metric in enumerate(GAP_METRICS):
                g_full = {n: full[(n, "pooled")][mi] - full[(n, "lodo")][mi] for n in names}
                g_boot = [{n: b[(n, "pooled")][mi] - b[(n, "lodo")][mi] for n in names} for b in boot]
                for n in names:
                    lo, hi = np.nanpercentile([g[n] for g in g_boot], [2.5, 97.5])
                    gap_rows.append(dict(config=n, target=target, seed=seed, metric=metric, gap=g_full[n], lo=lo, hi=hi))
                if len(names) == 8:
                    phi = shapley(g_full)
                    pb = [shapley(g) for g in g_boot]
                    for f, v in phi.items():
                        lo, hi = np.nanpercentile([p[f] for p in pb], [2.5, 97.5])
                        shap_rows.append(dict(target=target, seed=seed, metric=metric, factor=f, value=v, lo=lo, hi=hi,
                                              share=v / phi["total_gap"] if phi["total_gap"] else np.nan))
        print(f"{target}: done", flush=True)

    # external CODE-15%
    cd = test[test["source"] == "code15"]
    crow = cd["cache_row"].values
    groups15 = eval_groups(sc, "code15", cfg["sources"], truth.Y[True][crow])
    for seed in seeds:
        for c in [c for c in ALL_CONFIGS if not c.population]:
            run = load_run(res, c.name, "pooled", seed)
            if run is None:
                continue
            vr = run["val_rows"]
            thr = best_thresholds(truth.Y[c.labels][vr], run["val_prob"], truth.M[c.labels][vr])
            s = score_all(truth.Y[True][crow], truth.M[True][crow], probs_for(run, crow), groups15, thr, sc, eval_dir)
            code_rows += [dict(config=c.name, seed=seed, metric=k, value=v) for k, v in s.items()]

    tables = dict(scores=scores, per_class=per_class, gaps=gap_rows, shapley=shap_rows, probe=probe_rows, code15=code_rows)
    for name, rows_ in tables.items():
        pd.DataFrame(rows_).to_csv(out / f"{name}.csv", index=False)

    # H3: fraction of the gap closed by correction, per config/target/seed
    s = pd.DataFrame(scores)
    if len(s):
        w = s.pivot_table(index=["config", "target", "seed", "metric"], columns="model", values="value").reset_index()
        w = w[w["metric"].isin(["f1", "challenge"])]
        for meth in ("em", "bbse"):
            if f"lodo_{meth}" in w:
                w[f"closed_{meth}"] = (w[f"lodo_{meth}"] - w["lodo"]) / (w["pooled"] - w["lodo"])
        w.to_csv(out / "correction.csv", index=False)
    print("tables written to", out)


if __name__ == "__main__":
    main()
