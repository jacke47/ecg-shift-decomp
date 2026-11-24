"""Run the full training grid on the free GPUs of this machine.

    python scripts/run_grid.py --dry-run             # list jobs
    python scripts/run_grid.py --gpus 3,4,5          # run on these GPUs
    python scripts/run_grid.py                       # auto-pick idle GPUs (< 2 GB, < 10% util)

Jobs: for each seed, 4 pooled reference models (A and L on/off; P does not apply) and
40 leave-one-source-out models (8 configurations x 5 targets) = 88 for two seeds.
Finished runs (preds.npz present) are skipped, so the script can be re-launched.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def jobs(cfg):
    out = []
    for seed in cfg["train"]["seeds"]:
        for a, l in itertools.product("-A", "-L"):
            out.append((f"{a}{l}-", "pooled", seed))
        for a, l, p in itertools.product("-A", "-L", "-P"):
            for t in cfg["sources"]:
                out.append((f"{a}{l}{p}", t, seed))
    return out


def free_gpus(max_used_mb=2000, max_util=10):
    """GPUs that other users are not using (shared machine): little memory and compute."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = [tuple(int(v) for v in l.split(",")) for l in q.strip().splitlines()]
    return [i for i, mem, util in rows if mem < max_used_mb and util < max_util]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.yaml"))
    ap.add_argument("--gpus", help="comma-separated GPU ids; default: currently idle GPUs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=12, help="data-loader workers per job")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    res = ROOT / cfg["paths"]["results"]

    todo = [j for j in jobs(cfg) if not (res / j[0] / j[1] / f"seed{j[2]}" / "preds.npz").exists()]
    print(f"{len(jobs(cfg))} jobs, {len(todo)} to run")
    if a.dry_run:
        for j in todo:
            print(*j)
        return
    gpus = [int(g) for g in a.gpus.split(",")] if a.gpus else free_gpus()
    if not gpus:
        sys.exit("no idle GPU found; pass --gpus explicitly")
    print("using GPUs", gpus)

    logs = ROOT / "logs" / "train"
    logs.mkdir(parents=True, exist_ok=True)
    running: dict[int, tuple[subprocess.Popen, tuple]] = {}
    failed = []
    while todo or running:
        for g in gpus:
            if g in running:
                proc, job = running[g]
                if proc.poll() is None:
                    continue
                if proc.returncode != 0:
                    failed.append(job)
                    print("FAILED", *job, flush=True)
                del running[g]
            if todo:
                job = todo.pop(0)
                f, t, s = job
                log = open(logs / f"{f}_{t}_seed{s}.log".replace("-", "x"), "w")
                cmd = [sys.executable, "-m", "ecgshift.train", "--config", a.config, f"--factors={f}",
                       "--target", t, "--seed", str(s), "--workers", str(a.workers)]
                env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(g)}
                running[g] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), job)
                print(f"GPU {g}: start", *job, flush=True)
        time.sleep(20)
    print(f"done; {len(failed)} failed:", failed)


if __name__ == "__main__":
    main()
