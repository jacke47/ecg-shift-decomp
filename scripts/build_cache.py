"""Build the record index and the signal cache in data/processed/.

    python scripts/build_cache.py                  # index + signals
    python scripts/build_cache.py --index-only

Outputs (see ecgshift.data.cache for the array layout):
    index.parquet, signals_raw.npy, signals_bandpass.npy, lengths.npy, summary.csv
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ecgshift.data import build_index, read_signal
from ecgshift.data import code15
from ecgshift.data.cache import prepare

ROOT = Path(__file__).resolve().parents[1]


def _challenge_job(args):
    i, path, fs_in, fs, length, band, order = args
    sig, n_sat = read_signal(path)
    raw, flt, n = prepare(sig, fs_in, fs, length, band, order)
    return i, raw, flt, n, n_sat


def _code15_job(args):
    idx, path, rows, fs, length, band, order = args
    out = []
    for i, sig in zip(idx, code15.read_signals(path, rows)):
        if len(sig) == 0:
            out.append((i, None, None, 0, 0))
            continue
        raw, flt, n = prepare(sig, code15.FS, fs, length, band, order)
        out.append((i, raw, flt, n, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "configs/base.yaml")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    raw_dir, out = ROOT / cfg["paths"]["raw"], ROOT / cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    fs = float(cfg["signal"]["fs"])
    length = int(a.max_seconds * fs)
    band = tuple(cfg["acquisition"]["bandpass_hz"])
    order = int(cfg["acquisition"]["filter_order"])

    t = time.time()
    df = build_index(raw_dir, workers=a.workers)
    print(f"index: {len(df)} records in {time.time() - t:.0f}s")
    print(df.groupby("subsource").size().to_string())
    if a.index_only:
        df.to_parquet(out / "index.parquet")
        return

    N = len(df)
    mm_raw = np.lib.format.open_memmap(out / "signals_raw.npy", "w+", np.float16, (N, 12, length))
    mm_flt = np.lib.format.open_memmap(out / "signals_bandpass.npy", "w+", np.float16, (N, 12, length))
    lengths = np.zeros(N, np.int32)
    n_sat = np.zeros(N, np.int32)

    ch = df.index[df["source"] != "code15"]
    jobs = [(i, df.at[i, "path"], df.at[i, "fs"], fs, length, band, order) for i in ch]
    cd = df[df["source"] == "code15"]
    cjobs = []
    for path, g in cd.groupby("path"):
        for s in range(0, len(g), 1000):
            gg = g.iloc[s : s + 1000]
            cjobs.append((gg.index.values, path, gg["h5_row"].values, fs, length, band, order))

    t, done = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r, f, n, s in ex.map(_challenge_job, jobs, chunksize=64):
            mm_raw[i], mm_flt[i], lengths[i], n_sat[i] = r, f, n, s
            done += 1
            if done % 10000 == 0:
                print(f"  challenge {done}/{len(jobs)} ({time.time() - t:.0f}s)", flush=True)
        for batch in ex.map(_code15_job, cjobs):
            for i, r, f, n, s in batch:
                if r is not None:
                    mm_raw[i], mm_flt[i] = r, f
                lengths[i], n_sat[i] = n, s
        print(f"  code15 {len(cd)} done ({time.time() - t:.0f}s)", flush=True)

    mm_raw.flush(); mm_flt.flush()
    np.save(out / "lengths.npy", lengths)
    df["n_samples_cached"] = lengths
    df["n_saturated"] = n_sat
    df["empty"] = lengths == 0
    df.to_parquet(out / "index.parquet")

    summary = df.groupby("subsource").agg(
        records=("record_id", "size"),
        patients=("patient_id", "nunique"),
        empty=("empty", "sum"),
        with_saturation=("n_saturated", lambda x: int((x > 0).sum())),
        median_seconds=("n_samples_cached", lambda x: float(np.median(x)) / fs),
        age_mean=("age", "mean"),
        male_frac=("sex", lambda x: float((x == "M").mean())),
    )
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
