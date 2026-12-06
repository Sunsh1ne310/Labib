"""INT8 static quantization of the ONNX model (ONNX Runtime, QDQ format, per-channel weights).

Calibration uses training images only (never validation or test). The detection/segmentation head
(last block, model.23) stays in float: quantizing it gave mAP 0.0 on validation (box coordinates and
class scores share one output tensor, one 8-bit scale cannot hold both).

Usage: python -m src.embedded.quantize --model best.onnx [--calib 200]
Writes best_int8.onnx next to the input.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from src.data.dataset import ROOT

TRAIN = ROOT / "data" / "derived" / "yolo" / "base2_clean" / "train" / "images"


class Reader(CalibrationDataReader):
    def __init__(self, files, name):
        self.files, self.name, self.i = files, name, 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        im = Image.open(self.files[self.i]).convert("RGB").resize((640, 640))
        self.i += 1
        x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return {self.name: np.ascontiguousarray(x)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src = Path(args.model)
    pre = src.with_name(src.stem + "_pre.onnx")
    out = src.with_name(src.stem + "_int8.onnx")
    quant_pre_process(str(src), str(pre))
    import onnx
    head = [n.name for n in onnx.load(str(pre)).graph.node if n.name.startswith("/model.23/")]
    files = sorted(p for p in TRAIN.iterdir() if p.stem.endswith("_original"))
    random.Random(args.seed).shuffle(files)
    quantize_static(str(pre), str(out), Reader(files[: args.calib], "images"), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=head)
    pre.unlink(missing_ok=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) from {args.calib} training images; {len(head)} head nodes kept in float")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
