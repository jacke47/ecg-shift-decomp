"""Train one model: a configuration (A/L/P on or off) x a held-out target x a seed.

target=None trains the pooled in-source reference on all five sources (the population
factor does not apply to it). Outputs go to results/runs/<config>/<target|pooled>/seed<k>/:

    model.pt         best checkpoint by validation macro AUROC
    history.csv      per-epoch loss and validation AUROC
    preds.npz        probabilities and embeddings for val rows and every test row
                     (all sources + CODE-15%), with their cache row indices
    run.yaml         full configuration of the run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .data.dataset import ECGWindows, open_cache
from .evaluate import auroc, macro
from .labels.scored import ScoredClasses
from .models import ResNet1d
from .pipeline import Config, assign_splits, labels_for, labels_for_parts, population_weights

ROOT = Path(__file__).resolve().parents[2]


def masked_bce(logits, y, mask, w):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = loss * mask * w[:, None]
    return loss.sum() / (mask * w[:, None]).sum().clamp_min(1.0)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, embs = [], []
    for x, *_ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.embed(x)
            p = torch.sigmoid(model.head(e).float())
        probs.append(p.cpu().numpy())
        embs.append(e.float().cpu().numpy().astype(np.float16))
    return np.concatenate(probs), np.concatenate(embs)


def load_frame(cfg: dict) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "index.parquet")
    df["cache_row"] = np.arange(len(df))
    df = df[~df["empty"]].copy()
    df["split"] = assign_splits(df)
    return df


def run(cfg: dict, config: Config, target: str | None, seed: int, device: str = "cuda",
        out_root: Path | None = None, workers: int = 12, max_epochs: int | None = None,
        limit: int | None = None, label_parts: tuple[str, ...] | None = None) -> Path:
    """`label_parts` (H1 analysis) overrides config.labels with only those parts of the label factor."""
    tag = target or "pooled"
    name = config.name if label_parts is None else variant_name(config, label_parts)
    out = (out_root or ROOT / cfg["paths"]["results"]) / name / tag / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)

    sc = ScoredClasses.from_eval_dir(ROOT / cfg["paths"]["eval_code"])
    if label_parts is None:
        df, Y, M = labels_for(load_frame(cfg), sc, config.labels)
    else:
        df, Y, M = labels_for_parts(load_frame(cfg), sc, label_parts)
    pos = {k: i for i, k in enumerate(df.index)}
    train_sources = [s for s in cfg["sources"] if s != target]
    in_train = df["source"].isin(train_sources)
    tr = df[in_train & (df["split"] == "train")]
    va = df[in_train & (df["split"] == "val")]
    if limit:
        tr, va = tr.sample(min(limit, len(tr)), random_state=seed), va.sample(min(limit // 5, len(va)), random_state=seed)
    te = df[df["split"] == "test"]
    ix = lambda d: np.array([pos[k] for k in d.index])

    w = None
    if config.population and target is not None:
        tgt_pool = df[(df["source"] == target) & (df["split"] != "test")]   # demographics only
        w = population_weights(tr, tgt_pool, cfg["population"]["age_bins"])

    signals, lengths = open_cache(ROOT / cfg["paths"]["processed"], config.acquisition)
    win = int(cfg["signal"]["fs"] * cfg["signal"]["window_s"])
    mk = lambda d, train, weight=None: ECGWindows(signals, lengths, d["cache_row"].values, Y[ix(d)], M[ix(d)],
                                                 weight, win, train, zscore=config.acquisition)
    tc = cfg["train"]
    dl_tr = DataLoader(mk(tr, True, w), tc["batch_size"], shuffle=True, num_workers=workers,
                       pin_memory=True, drop_last=True, persistent_workers=True)
    dl_va = DataLoader(mk(va, False), 512, num_workers=workers, pin_memory=True)

    model = ResNet1d(sc.n, cfg["model"]["width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    epochs = max_epochs or tc["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=epochs * len(dl_tr), pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    groups = np.ones(sc.n, bool)

    hist, best = [], -1.0
    for ep in range(epochs):
        model.train(); t0, tot, nb = time.time(), 0.0, 0
        for x, y, m, wt in dl_tr:
            x, y, m, wt = (t.to(device, non_blocking=True) for t in (x, y, m, wt))
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = masked_bce(logits.float(), y, m, wt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nb += 1
        pv, _ = predict(model, dl_va, device)
        val_auc = macro(auroc(Y[ix(va)], pv, M[ix(va)], groups))
        hist.append({"epoch": ep, "loss": tot / nb, "val_auroc": val_auc, "seconds": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if val_auc > best:
            best = val_auc
            torch.save(model.state_dict(), out / "model.pt")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    pv, ev = predict(model, dl_va, device)
    pt, et = predict(model, DataLoader(mk(te, False), 512, num_workers=workers, pin_memory=True), device)
    np.savez_compressed(out / "preds.npz", val_rows=va["cache_row"].values, val_prob=pv, val_emb=ev,
                        test_rows=te["cache_row"].values, test_prob=pt, test_emb=et)
    (out / "run.yaml").write_text(yaml.safe_dump({
        "config": name, "label_parts": None if label_parts is None else list(label_parts), "target": tag, "seed": seed, "train_sources": train_sources,
        "n_train": len(tr), "n_val": len(va), "best_val_auroc": float(best), "settings": cfg}))
    return out


def variant_name(config: Config, label_parts) -> str:
    """e.g. "-L[pvc]-": the factor string with L replaced by the label parts in use."""
    parts = "+".join(label_parts) if label_parts else "none"
    return f"{config.name[0]}L[{parts}]{config.name[2]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.yaml"))
    ap.add_argument("--factors", default="---", help="e.g. --factors=AL- (acquisition+labels on, population off); use '=' since values start with '-'")
    ap.add_argument("--target", default="pooled")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="subsample training records (smoke tests)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--label-parts", help="comma-separated subset of LABEL_PARTS (overrides L); 'none' for no parts")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    f = a.factors
    config = Config(f[0] == "A", f[1] == "L", f[2] == "P")
    target = None if a.target == "pooled" else a.target
    parts = None if a.label_parts is None else tuple(p for p in a.label_parts.split(",") if p and p != "none")
    print(run(cfg, config, target, a.seed, out_root=a.out, workers=a.workers, max_epochs=a.epochs, limit=a.limit,
              label_parts=parts))


if __name__ == "__main__":
    main()
