"""Experiment agent: runs a queue of training jobs, logs every parameter, version and result.

Each job is one training run (one config, one seed). The agent runs them one after the other
on the GPU, writes one JSON line per event to data/derived/experiments/log.jsonl, and after each
run reads the run's results.csv to record the final validation metrics. Other scripts
(src/experiments/evaluate.py) build the ablation table, seed statistics and Pareto curve from it.

Usage:
    python -m src.experiments.agent --config baseline_bal --seeds 0 1 2 --hours 0.75
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from src.data.dataset import ROOT

LOG = ROOT / "data" / "derived" / "experiments" / "log.jsonl"
RUNS = ROOT / "data" / "derived" / "yolo" / "runs"
CONFIGS = {
    # name: training arguments (the dataset is the balanced base2_clean, mandatory in the challenge)
    "baseline_bal": {"model": "yolo26n-seg.pt", "data": str(ROOT / "data/derived/yolo/base2_bal/data.yaml"),
                     "imgsz": 640, "batch": 16, "workers": 2, "optimizer": "SGD", "lr0": 0.01},
}


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "ultralytics", "numpy", "cv2"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["gpu"] = None
    return out


def log(event: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    event = {"time": datetime.now().isoformat(timespec="seconds"), **event}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    print(json.dumps(event), flush=True)


def last_metrics(run: Path) -> dict:
    f = run / "results.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    if not rows:
        return {}
    r = {k.strip(): v for k, v in rows[-1].items()}
    pick = {"epochs": "epoch", "mask_mAP50": "metrics/mAP50(M)", "mask_mAP50_95": "metrics/mAP50-95(M)",
            "box_mAP50": "metrics/mAP50(B)", "box_mAP50_95": "metrics/mAP50-95(B)"}
    return {k: float(r[v]) for k, v in pick.items() if v in r}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--hours", type=float, required=True, help="time limit per run")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    log({"event": "queue", "config": args.config, "seeds": args.seeds, "hours_per_run": args.hours,
         "params": cfg, "versions": versions()})
    for seed in args.seeds:
        name = f"{args.config}_s{seed}"
        cmd = [sys.executable, "-m", "src.detect.train", "--model", cfg["model"], "--data", cfg["data"],
               "--imgsz", str(cfg["imgsz"]), "--batch", str(cfg["batch"]), "--workers", str(cfg["workers"]), "--optimizer", cfg["optimizer"], "--lr0", str(cfg["lr0"]),
               "--epochs", "100", "--patience", "100", "--hours", str(args.hours), "--seed", str(seed),
               "--name", name]
        log({"event": "start", "run": name, "seed": seed, "cmd": cmd})
        t0 = time.time()
        with (LOG.parent / f"{name}.out").open("w", encoding="utf-8") as out:
            code = subprocess.call(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        log({"event": "end", "run": name, "seed": seed, "exit_code": code,
             "seconds": round(time.time() - t0), "weights": str(RUNS / name / "weights" / "best.pt"),
             "final_val": last_metrics(RUNS / name)})
    log({"event": "queue_done", "config": args.config})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
