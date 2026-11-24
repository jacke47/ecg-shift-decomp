"""H1 case study: which part of the label factor closes the held-out-PTB-XL gap?

Each label part is switched on alone (A and P off): the four PTB-XL fixes (validated,
likelihood, pvc, nsr), the NSR mask fix (nsr_rhythm) and the per-subsource annotation
masks (annotation). Endpoints come from the main grid: "none" = ---, "all" = -L-.

    python scripts/run_grid.py --h1 --gpus 0,1,2,3     # train (24 runs)
    python scripts/evaluate_h1.py                      # score

Every variant is scored on the same PTB-XL test records and label set as the main grid,
under two ground truths:
  fixed : fully fixed labels (all parts on), the same for every variant -- isolates the effect
          of the part on the *models*;
  own   : the variant's own labels -- what the main grid does (truth follows the factor).
Patient-level bootstrap draws are shared by all variants, so the change in gap relative to
"none" (dgap > 0 = the part closes the gap) gets a paired CI.

Writes results/tables/h1_fixes.csv and h1_per_class.csv.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_grid import GAP_METRICS, _draw_scores, _init, load_run, probs_for  # noqa: E402

from ecgshift.evaluate import auroc, best_thresholds, f1  # noqa: E402
from ecgshift.labels.ptbxl import FIXES, apply_fixes  # noqa: E402
from ecgshift.labels.scored import ScoredClasses  # noqa: E402
from ecgshift.pipeline import LABEL_PARTS, eval_groups, labels_for_parts  # noqa: E402
from ecgshift.train import load_frame  # noqa: E402

TARGET = "ptbxl"
FOCUS = ("NSR", "PVC|VPB", "SB", "LAD", "TAb")        # classes the parts act on, for the per-class table


def truth_arrays(df, sc, parts, n):
    d, y, m = labels_for_parts(df, sc, parts)
    Y = np.zeros((n, sc.n), np.float32); M = np.zeros((n, sc.n), np.float32)
    Y[d["cache_row"].values], M[d["cache_row"].values] = y, m
    return Y, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.yaml"))
    ap.add_argument("--bootstrap", type=int)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    n_boot = a.bootstrap or cfg["eval"]["bootstrap"]
    grid_res, h1_res = ROOT / cfg["paths"]["results"], ROOT / "results" / "runs_h1"
    out = ROOT / "results" / "tables"

    sc = ScoredClasses.from_eval_dir(ROOT / cfg["paths"]["eval_code"])
    df = load_frame(cfg)
    n = int(df["cache_row"].max()) + 1
    variants = {"none": (), **{p: (p,) for p in LABEL_PARTS}, "all": LABEL_PARTS}
    run_dir = {"none": (grid_res, "---"), "all": (grid_res, "-L-"),
               **{p: (h1_res, f"-L[{p}]-") for p in LABEL_PARTS}}
    truths = {v: truth_arrays(df, sc, parts, n) for v, parts in variants.items()}
    fixed_Y, fixed_M = truths["all"]

    kept = set(apply_fixes(df, FIXES)["cache_row"])
    tt = df[(df["split"] == "test") & df["cache_row"].isin(kept) & (df["source"] == TARGET)]
    rows = tt["cache_row"].values
    trn = [s for s in cfg["sources"] if s != TARGET]
    Y0, M0 = truths["none"]
    n_pos = np.minimum((Y0[rows] * M0[rows]).sum(0), (fixed_Y[rows] * fixed_M[rows]).sum(0))
    groups = eval_groups(sc, TARGET, trn, n_pos[None], min_pos=10)
    all_groups = np.ones(sc.n, bool)
    focus = [sc.abbrevs.index(c) for c in FOCUS]

    pats = tt["patient_id"].values
    uniq, inv = np.unique(pats, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])

    res_rows, pc_rows = [], []
    for seed in cfg["train"]["seeds"]:
        models = {}
        for v, parts in variants.items():
            base, name = run_dir[v]
            runs = {k: load_run(base, name, t, seed) for k, t in (("pooled", "pooled"), ("lodo", TARGET))}
            if any(r is None for r in runs.values()):
                print(f"missing runs for {v} seed {seed}; skipped", flush=True)
                continue
            Yv, Mv = truths[v]
            for kind, run in runs.items():
                vr = run["val_rows"]
                thr = best_thresholds(Yv[vr], run["val_prob"], Mv[vr])     # thresholds from the run's own labels
                p = probs_for(run, rows)
                for tname, (Yt, Mt) in (("fixed", (fixed_Y, fixed_M)), ("own", (Yv, Mv))):
                    y, m = Yt[rows], Mt[rows]
                    models[(v, kind, tname)] = (y, m, p, thr)
                    if tname == "fixed":
                        pa, pf = auroc(y, p, m, all_groups), f1(y, p, m, all_groups, thr)
                        pc_rows += [dict(variant=v, seed=seed, model=kind, label=sc.abbrevs[j], auroc=pa[j], f1=pf[j],
                                         n_pos=int((y[:, j] * m[:, j]).sum())) for j in focus]
        rng = np.random.default_rng(seed)
        draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(models, groups, sc)) as ex:
            boot = list(ex.map(_draw_scores, draws, chunksize=8))
        _init(models, groups, sc)
        full = _draw_scores(np.arange(len(rows)))
        have = sorted({v for v, _, _ in models}, key=list(variants).index)
        for tname in ("fixed", "own"):
            for mi, metric in enumerate(GAP_METRICS):
                gap = lambda s, v: s[(v, "pooled", tname)][mi] - s[(v, "lodo", tname)][mi]
                for v in have:
                    g_b = np.array([gap(b, v) for b in boot])
                    d_b = np.array([gap(b, "none") - gap(b, v) for b in boot]) if "none" in have else np.full(len(boot), np.nan)
                    res_rows.append(dict(
                        variant=v, seed=seed, truth=tname, metric=metric,
                        pooled=full[(v, "pooled", tname)][mi], lodo=full[(v, "lodo", tname)][mi],
                        gap=gap(full, v), gap_lo=np.nanpercentile(g_b, 2.5), gap_hi=np.nanpercentile(g_b, 97.5),
                        dgap=gap(full, "none") - gap(full, v) if "none" in have else np.nan,
                        dgap_lo=np.nanpercentile(d_b, 2.5), dgap_hi=np.nanpercentile(d_b, 97.5)))
        print(f"seed {seed}: done ({len(have)} variants)", flush=True)

    pd.DataFrame(res_rows).to_csv(out / "h1_fixes.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(out / "h1_per_class.csv", index=False)
    print("tables written to", out)


if __name__ == "__main__":
    main()
