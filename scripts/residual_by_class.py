"""Per-class breakdown of the LODO gap: which diagnoses carry the part no factor explains?

The unexplained part of the gap is the gap of the all-factors-on configuration (ALP). For AUROC
and F1 the macro gap is the mean of the per-class gaps over the target's evaluation label set,
so class j contributes gap_j / K exactly (K = number of scored classes). The same split is done
for the no-factor gap (---); explained = total - unexplained, per class.

    python scripts/residual_by_class.py                 # results/tables -> residual_per_class.csv

Columns: target, metric, label, n_pos (mean test positives), gap_total / gap_unexpl (per-class gap,
mean over seeds) with _sd, contrib_total / contrib_unexpl / contrib_explained (contribution to the
macro gap), share_unexpl (share of the target's unexplained gap) and rank_unexpl.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def per_class_gaps(pc: pd.DataFrame, config: str, metric: str) -> pd.DataFrame:
    x = pc[pc.config == config].pivot_table(index=["target", "seed", "label"], columns="model", values=metric)
    g = (x["pooled"] - x["lodo"]).rename("gap").dropna().reset_index()
    g["contrib"] = g.gap / g.groupby(["target", "seed"]).gap.transform("count")
    return g.groupby(["target", "label"]).agg(gap=("gap", "mean"), gap_sd=("gap", "std"), contrib=("contrib", "mean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=ROOT / "results" / "tables")
    a = ap.parse_args()
    pc = pd.read_csv(a.tables / "per_class.csv")
    n_pos = pc[(pc.config == "ALP") & (pc.model == "lodo")].groupby(["target", "label"]).n_pos.mean()
    out = []
    for metric in ("auroc", "f1"):
        tot, un = per_class_gaps(pc, "---", metric), per_class_gaps(pc, "ALP", metric)
        d = tot.add_suffix("_total").join(un.add_suffix("_unexpl"), how="outer").join(n_pos)
        d = d.rename(columns={"gap_total": "gap_total", "contrib_total": "contrib_total"})
        d["contrib_explained"] = d.contrib_total - d.contrib_unexpl
        d["share_unexpl"] = d.contrib_unexpl / d.groupby("target").contrib_unexpl.transform("sum")
        d["rank_unexpl"] = d.groupby("target").contrib_unexpl.rank(ascending=False).astype(int)
        d.insert(0, "metric", metric)
        out.append(d.reset_index().sort_values(["target", "rank_unexpl"]))
    res = pd.concat(out)
    res.to_csv(a.tables / "residual_per_class.csv", index=False)

    for metric in ("auroc", "f1"):
        print(f"== {metric}: classes needed to reach 50% of the unexplained gap; top 3")
        for t, x in res[res.metric == metric].groupby("target"):
            k50 = int((x.share_unexpl.cumsum() < 0.5).sum()) + 1
            top = ", ".join(f"{r.label} {r.share_unexpl:.0%}" for r in x.head(3).itertuples())
            print(f"  {t:8s} {k50:2d}/{len(x):2d}   {top}")
    print("wrote", a.tables / "residual_per_class.csv")


if __name__ == "__main__":
    main()
