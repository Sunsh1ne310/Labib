"""Accuracy of exported models (ONNX FP32 / INT8) with Ultralytics' validator on the CPU.

Writes data/derived/export/acc_<model stem>.json with mask and box mAP, so the quantization loss
is measured, not assumed.

Usage: python -m src.embedded.accuracy --models best.onnx best_int8.onnx --split val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dataset import ROOT

DATA = ROOT / "data" / "derived" / "yolo" / "base2_clean" / "data.yaml"
EXPORT = ROOT / "data" / "derived" / "export"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()
    from ultralytics import YOLO
    EXPORT.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        r = YOLO(m, task="segment").val(data=str(DATA), split=args.split, imgsz=640, batch=1, device="cpu",
                                        verbose=False, plots=False)
        out = {"model": Path(m).name, "split": args.split, "mask_mAP50_95": round(float(r.seg.map), 4),
               "mask_mAP50": round(float(r.seg.map50), 4), "box_mAP50": round(float(r.box.map50), 4)}
        (EXPORT / f"acc_{Path(m).stem}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
