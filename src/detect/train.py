"""Train the YOLO segmentation detector on base2_clean.

Usage:
    python -m src.detect.train --model yolo26n-seg.pt --epochs 1 --name timing
    python -m src.detect.train --model yolo26n-seg.pt --hours 2 --name main

Outputs go to data/derived/yolo/runs/<name>/ (weights/best.pt, results.csv, plots).
"""

from __future__ import annotations

import argparse

from src.data.dataset import ROOT

DATA_YAML = ROOT / "data" / "derived" / "yolo" / "base2_clean" / "data.yaml"
RUNS = ROOT / "data" / "derived" / "yolo" / "runs"
WEIGHTS = ROOT / "data" / "derived" / "yolo" / "weights"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo26n-seg.pt", help="pretrained checkpoint name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hours", type=float, default=None, help="training time limit; overrides epochs")
    parser.add_argument("--batch", type=float, default=16, help="batch size, or a GPU memory fraction < 1")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", default=str(DATA_YAML), help="dataset yaml (default: base2_clean)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--optimizer", default="SGD", help="SGD by default: MuSGD (auto) fails on the RTX 3050")
    parser.add_argument("--lr0", type=float, default=0.01)
    args = parser.parse_args()

    from ultralytics import YOLO

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS / args.model) if (WEIGHTS / args.model).exists() else args.model)
    batch = int(args.batch) if args.batch >= 1 else args.batch
    model.train(data=args.data, epochs=args.epochs, time=args.hours, batch=batch, imgsz=args.imgsz,
                workers=args.workers, patience=args.patience, device=0, project=str(RUNS), name=args.name,
                exist_ok=True, seed=args.seed, deterministic=False, plots=True,
                optimizer=args.optimizer, lr0=args.lr0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
