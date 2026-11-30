"""Paper figures from the evaluation tables (fixed-truth primary analysis).

    python scripts/make_figures.py                       # results/tables -> results/figures
    python scripts/make_figures.py --tables results/tables_own --out results/figures_own

Writes one PDF (vector, for the report) and one PNG (for a quick look) per figure:
  fig1_shapley   Shapley decomposition of the LODO gap, per target and metric
  fig2_h1        H1: gap closed by each label part alone (held-out PTB-XL)
  fig3_h2        H2: acquisition vs low-QRS-voltage AUROC, and CODE-15% AUROC
  fig4_h3        H3: fraction of the gap closed by test-time rate correction
  fig5_h5        H5: source-probe AUROC vs AUROC gap, within and across targets
  fig6_residual  per-class split of the unexplained gap (needs residual_by_class.py)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Palette: categorical slots 1-3 of the reference palette (validated all-pairs, light surface).
# Slots 2-3 sit below 3:1 on white, so every figure carries a legend or direct labels.
C = dict(A="#257de0", L="#f47230", P="#00b894", unexplained="#c4c4c4")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TARGETS = ["chapman", "cpsc", "georgia", "ningbo", "ptbxl"]
TNAME = dict(chapman="Chapman", cpsc="CPSC", georgia="Georgia", ningbo="Ningbo", ptbxl="PTB-XL", code15="CODE-15%")
MNAME = dict(auroc="AUROC", f1="F1", challenge="Challenge metric")
FNAME = dict(A="Acquisition", L="Labels", P="Population", unexplained="Unexplained")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 200,
})


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def _zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK2, lw=0.8, zorder=1)


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def fig_shapley(T, out):
    """Diverging stacked bars: positive Shapley values stack right of 0, negative ones left;
    with the unexplained part the segments sum to the gap (black tick)."""
    s = pd.read_csv(T / "shapley.csv").groupby(["metric", "target", "factor"]).value.mean()
    parts = ["A", "L", "P", "unexplained"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    y = np.arange(len(TARGETS))[::-1]
    for ax, m in zip(axes, MNAME):
        for yi, t in zip(y, TARGETS):
            pos = neg = 0.0
            for f in parts:
                v = s[(m, t, f)]
                left = pos if v >= 0 else neg + v
                ax.barh(yi, abs(v), left=left, height=0.62, color=C[f], edgecolor="white", lw=0.8, zorder=2,
                        label=FNAME[f] if (yi == y[0]) else None)
                pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
            gap = s[(m, t, "total_gap")]
            ax.plot([gap, gap], [yi - 0.4, yi + 0.4], color=INK, lw=1.4, zorder=3)
            ax.text(max(pos, gap), yi, f"  {gap:.3f}", va="center", ha="left", fontsize=7, color=INK2)
        _zero(ax); _grid(ax)
        ax.set_title(MNAME[m], loc="left")
        ax.set_xlabel("Gap (pooled − LODO)")
        ax.margins(x=0.18)
    axes[0].set_yticks(y, [TNAME[t] for t in TARGETS])
    axes[0].tick_params(axis="y", length=0)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, lw=1.4)); lab.append("Total gap")
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, out, "fig1_shapley")


def fig_h1(T, out):
    h = pd.read_csv(T / "h1_fixes.csv")
    order = ["validated", "likelihood", "pvc", "nsr", "nsr_rhythm", "annotation", "all"]
    lab = dict(validated="validated", likelihood="likelihood", pvc="pvc", nsr="nsr", nsr_rhythm="nsr_rhythm",
               annotation="annotation", all="all parts")
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, m in zip(axes, MNAME):
        for yi, v in zip(y, order):
            fx = h[(h.metric == m) & (h.variant == v) & (h.truth == "fixed")]
            ow = h[(h.metric == m) & (h.variant == v) & (h.truth == "own")]
            ax.hlines(yi, fx.dgap_lo.mean(), fx.dgap_hi.mean(), color=C["L"], lw=2, alpha=0.35, zorder=2)
            ax.scatter(fx.dgap, np.full(len(fx), yi), s=10, color=C["L"], alpha=0.55, lw=0, zorder=3)
            ax.scatter(fx.dgap.mean(), yi, s=34, color=C["L"], edgecolor="white", lw=1, zorder=4)
            ax.scatter(ow.dgap.mean(), yi, s=30, marker="D", facecolor="none", edgecolor=INK2, lw=0.9, zorder=4)
        ax.axhline(y[-1] + 0.5, color=GRID, lw=0.8)
        _zero(ax); _grid(ax)
        ax.set_title(MNAME[m], loc="left"); ax.set_xlabel("Gap closed vs. no fixes")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axes[0].set_yticks(y, [lab[v] for v in order]); axes[0].tick_params(axis="y", length=0)
    hd = [plt.Line2D([], [], marker="o", ls="", color=C["L"], ms=6, mec="white"),
          plt.Line2D([], [], marker="o", ls="", color=C["L"], ms=3.5, alpha=0.55),
          plt.Line2D([], [], color=C["L"], lw=2, alpha=0.35),
          plt.Line2D([], [], marker="D", ls="", mfc="none", mec=INK2, ms=5)]
    fig.legend(hd, ["Mean, fixed truth", "Single seed", "Mean bootstrap 95% CI", "Mean, own-label truth"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, out, "fig2_h1")


def fig_h2(T, out):
    pc = pd.read_csv(T / "per_class.csv")
    x = pc[(pc.model == "lodo") & (pc.label == "LQRSV") & pc.config.isin(["---", "A--"])]
    d = x.pivot_table(index=["target", "seed"], columns="config", values="auroc")
    d = (d["A--"] - d["---"]).rename("d").reset_index()
    tg = [t for t in TARGETS if t in set(d.target)]
    c15 = pd.read_csv(T / "code15.csv").query("metric == 'auroc'")
    cfgs = ["---", "-L-", "A--", "AL-"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    yy = np.arange(len(tg))[::-1]
    for yi, t in zip(yy, tg):
        v = d[d.target == t].d
        a1.barh(yi, v.mean(), height=0.55, color=C["A"], zorder=2)
        a1.scatter(v, np.full(len(v), yi), s=9, color=INK, lw=0, zorder=3)
        a1.text(v.min(), yi, f"{v.mean():+.3f}  ", va="center", ha="right", fontsize=7, color=INK2)
    a1.set_yticks(yy, [TNAME[t] for t in tg]); a1.tick_params(axis="y", length=0)
    _zero(a1); _grid(a1); a1.margins(x=0.25)
    a1.set_title("a  Low QRS voltage, held-out source", loc="left")
    a1.set_xlabel("Δ AUROC, acquisition on − off (LODO)")

    xs = np.arange(len(cfgs))
    for xi, c in zip(xs, cfgs):
        v = c15[c15.config == c].value
        col = C["A"] if c.startswith("A") else C["unexplained"]
        a2.bar(xi, v.mean(), width=0.6, color=col, zorder=2)
        a2.scatter(np.full(len(v), xi), v, s=9, color=INK, lw=0, zorder=3)
        a2.text(xi, v.max() + 0.004, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=7, color=INK2)
    a2.set_xticks(xs, ["none", "L", "A", "A+L"]); a2.set_ylim(0.85, 1.0); _grid(a2, "y")
    a2.set_title("b  External test set (CODE-15%)", loc="left")
    a2.set_ylabel("Macro AUROC (pooled model)"); a2.set_xlabel("Factors on")
    hd = [plt.Rectangle((0, 0), 1, 1, color=C["A"]), plt.Rectangle((0, 0), 1, 1, color=C["unexplained"]),
          plt.Line2D([], [], marker="o", ls="", color=INK, ms=3)]
    fig.legend(hd, ["Acquisition on", "Acquisition off", "Single seed"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, out, "fig3_h2")


def fig_h3(T, out):
    cr = pd.read_csv(T / "correction.csv")
    meths = [("closed_bbse", "BBSE", C["A"]), ("closed_em", "EM", C["L"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    y = np.arange(len(TARGETS))[::-1]
    rng = np.random.default_rng(0)
    lo, hi = -1.0, 1.0
    for ax, m in zip(axes, ["f1", "challenge"]):
        for k, (col, name, color) in enumerate(meths):
            off = 0.17 if k == 0 else -0.17
            for yi, t in zip(y, TARGETS):
                v = cr[(cr.metric == m) & (cr.target == t)][col].values
                vc = np.clip(v, lo, hi)
                ax.scatter(vc, yi + off + rng.uniform(-0.06, 0.06, len(v)), s=6, color=color, alpha=0.4, lw=0, zorder=2)
                med = np.median(v)
                ax.scatter(np.clip(med, lo, hi), yi + off, s=34, color=color,
                           edgecolor="white", lw=1, zorder=4, label=f"{name} (median)" if yi == y[0] else None)
                if med < lo:
                    ax.annotate(f"median {med:.0%}", (lo, yi + off), xytext=(6, 0), textcoords="offset points",
                                va="center", ha="left", fontsize=6.5, color=INK2)
        ax.axvline(0.25, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.text(0.27, y[0] + 0.55, "H3 threshold (25%)", fontsize=6.5, color=INK2, va="bottom")
        _zero(ax); _grid(ax); ax.set_xlim(lo - 0.05, hi + 0.05)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(f"{MNAME[m]} gap", loc="left"); ax.set_xlabel("Fraction of gap closed (clipped to ±100%)")
    axes[0].set_yticks(y, [TNAME[t] for t in TARGETS]); axes[0].tick_params(axis="y", length=0)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", color=INK2, alpha=0.4, ms=3)); lab.append("Config × seed")
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, out, "fig4_h3")


def fig_h5(T, out, metric="auroc"):
    d = pd.read_csv(T / "probe.csv").merge(pd.read_csv(T / "gaps.csv").query("metric == @metric"),
                                           on=["config", "target", "seed"])
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 2.0))
    for ax, t in zip(axes, TARGETS):
        x = d[d.target == t]
        a_on = x.config.str[0] == "A"
        ax.scatter(x.probe_auroc[~a_on], x.gap[~a_on], s=9, color=C["unexplained"], edgecolor=INK2, lw=0.4, zorder=2)
        ax.scatter(x.probe_auroc[a_on], x.gap[a_on], s=9, color=C["A"], lw=0, zorder=3)
        r = spearmanr(x.probe_auroc, x.gap)[0]
        ax.set_title(f"{TNAME[t]}\nρ = {r:.2f}", loc="left")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        _grid(ax, "both")
    m = d.groupby("target")[["probe_auroc", "gap"]].mean()
    ax = axes[-1]
    ax.scatter(m.probe_auroc, m.gap, s=16, color=INK, zorder=3)
    for t, row in m.iterrows():
        dy = -8 if t == "ningbo" else 3
        ax.annotate(TNAME[t], (row.probe_auroc, row.gap), xytext=(3, dy), textcoords="offset points", fontsize=6.5, color=INK2)
    r = spearmanr(m.probe_auroc, m.gap)[0]
    ax.set_title(f"Across targets (n=5)\nρ = {r:.2f}", loc="left"); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2)); _grid(ax, "both")
    ax.margins(x=0.35, y=0.25)
    axes[0].set_ylabel(f"{MNAME[metric]} gap")
    fig.supxlabel("Source-probe AUROC", fontsize=8, y=0.02)
    hd = [plt.Line2D([], [], marker="o", ls="", color=C["A"], ms=3.5),
          plt.Line2D([], [], marker="o", ls="", mfc=C["unexplained"], mec=INK2, mew=0.4, ms=3.5),
          plt.Line2D([], [], marker="o", ls="", color=INK, ms=4)]
    fig.legend(hd, ["Config × seed, acquisition on", "Config × seed, acquisition off", "Target mean"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(w_pad=0.6)
    _save(fig, out, "fig5_h5")


# Classes whose labeling convention differs across sources in ways the label factor does not fix
# (README, "Data notes"): CPSC's Brady vs others' SB, Ningbo's AFL covering AF, Georgia's QT threshold.
CONVENTION = {("cpsc", "Brady"), ("ningbo", "AFL"), ("georgia", "LQT")}


def fig_residual(T, out, top=5):
    """Per-class split of the unexplained gap (ALP gap = mean of per-class gaps over the label set)."""
    r = pd.read_csv(T / "residual_per_class.csv")
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.6))
    for row, m in enumerate(("auroc", "f1")):
        for ax, t in zip(axes[row], TARGETS):
            x = r[(r.metric == m) & (r.target == t)].sort_values("contrib_unexpl", ascending=False)
            head, rest = x.head(top), x.iloc[top:]
            names = list(head.label.str.split("|").str[0]) + [f"{len(rest)} others"]
            vals = list(head.contrib_unexpl) + [rest.contrib_unexpl.sum()]
            cols = [C["L"] if (t, l) in CONVENTION else C["unexplained"] for l in head.label] + ["#e6e6e6"]
            y = np.arange(len(vals))[::-1]
            ax.barh(y, vals, height=0.7, color=cols, edgecolor="white", lw=0.8, zorder=2)
            tot = x.contrib_unexpl.sum()
            for yi, v in zip(y, vals):
                ax.text(max(v, 0), yi, f" {v / tot:.0%}", va="center", ha="left", fontsize=6.5, color=INK2)
            ax.set_yticks(y, names, fontsize=6.8); ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2)); _grid(ax); _zero(ax)
            ax.margins(x=0.32)
            if row == 0:
                ax.set_title(TNAME[t], loc="left")
        axes[row][0].annotate(MNAME[m], (-0.85, 0.5), xycoords="axes fraction", rotation=90,
                              va="center", ha="center", fontsize=8.5)
    fig.supxlabel("Contribution to the unexplained gap (label = share of it)", fontsize=8, y=0.01)
    hd = [plt.Rectangle((0, 0), 1, 1, color=C["L"]), plt.Rectangle((0, 0), 1, 1, color=C["unexplained"])]
    fig.legend(hd, ["Known cross-source labeling difference", "Other diagnosis"], loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.4, h_pad=0.8)
    _save(fig, out, "fig6_residual")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=ROOT / "results" / "tables")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_shapley, fig_h1, fig_h2, fig_h3, fig_h5, fig_residual):
        f(a.tables, a.out)


if __name__ == "__main__":
    main()
