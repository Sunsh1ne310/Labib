"""Embedded benchmark of the YOLO segmentation model with ONNX Runtime (runs on the Raspberry Pi).

Standalone: needs only numpy, onnxruntime, pillow and psutil (no torch, no ultralytics).
Measures, at 640 x 640 input (challenge rule):
  - latency per image, model only and end to end (preprocess + model + NMS + masks): p50, p95, mean
  - FPS (end to end)
  - RAM: resident memory of this process (peak), model file size
  - board temperature and throttling flags (vcgencmd, Raspberry Pi) before and after
  - energy: if --watts is given (reading of the jury's USB wattmeter during the run),
    J/image = W x seconds/image and FPS/W
Writes a JSON report.

Usage on the Pi:
    python bench_onnx.py --model best.onnx --images imgs/ --n 200 --out bench.json [--watts 6.1] [--threads 4]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image

IMGSZ = 640


def vcgencmd(*args) -> str | None:
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def preprocess(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (IMGSZ, IMGSZ):
        im = im.resize((IMGSZ, IMGSZ), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(x)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) <= iou]
    return keep


def postprocess(out0: np.ndarray, protos: np.ndarray, conf: float = 0.25, iou: float = 0.7):
    """out0: (1, 4+nc+32, 8400), protos: (1, 32, 160, 160) -> boxes, scores, classes, masks (n, 640, 640)."""
    p = out0[0].T                                   # (8400, 4+nc+32)
    nc = p.shape[1] - 4 - protos.shape[1]
    cls_scores = p[:, 4:4 + nc]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(p)), cls]
    m = score >= conf
    p, cls, score = p[m], cls[m], score[m]
    if not len(p):
        return np.zeros((0, 4)), score, cls, np.zeros((0, IMGSZ, IMGSZ), bool)
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    keep = []
    for c in np.unique(cls):                        # class-wise NMS
        idx = np.where(cls == c)[0]
        keep += [idx[k] for k in nms(boxes[idx], score[idx], iou)]
    keep = np.array(sorted(keep, key=lambda k: -score[k])[:300])
    boxes, score, cls, coef = boxes[keep], score[keep], cls[keep], p[keep, 4 + nc:]
    pr = protos[0]
    masks = 1 / (1 + np.exp(-(coef @ pr.reshape(pr.shape[0], -1)))).reshape(-1, *pr.shape[1:]) > 0.5
    masks = masks.repeat(4, 1).repeat(4, 2)        # 160 -> 640
    ys, xs = np.arange(IMGSZ)[None, :, None], np.arange(IMGSZ)[None, None, :]
    b = boxes[:, :, None, None]
    masks &= (xs >= b[:, 0]) & (xs < b[:, 2]) & (ys >= b[:, 1]) & (ys < b[:, 3])
    return boxes, score, cls, masks


def pct(a, q):
    return round(float(np.percentile(a, q)) * 1000, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=200, help="timed images (cycled if fewer files)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = onnxruntime default)")
    ap.add_argument("--watts", type=float, default=None, help="average power read on the USB wattmeter")
    ap.add_argument("--out", default="bench.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise SystemExit("no images found")
    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    temp_before, throttled_before = vcgencmd("measure_temp"), vcgencmd("get_throttled")

    peak = proc.memory_info().rss
    for i in range(args.warmup):
        sess.run(None, {name: preprocess(files[i % len(files)])})
    model_t, total_t, dets = [], [], []
    t_start = time.perf_counter()
    for i in range(args.n):
        t0 = time.perf_counter()
        x = preprocess(files[i % len(files)])
        t1 = time.perf_counter()
        out0, protos = sess.run(None, {name: x})
        t2 = time.perf_counter()
        boxes, _, _, _ = postprocess(out0, protos)
        t3 = time.perf_counter()
        model_t.append(t2 - t1)
        total_t.append(t3 - t0)
        dets.append(len(boxes))
        peak = max(peak, proc.memory_info().rss)
    wall = time.perf_counter() - t_start
    temp_after, throttled_after = vcgencmd("measure_temp"), vcgencmd("get_throttled")

    fps = args.n / wall
    rep = {
        "model": os.path.basename(args.model), "model_size_mb": round(os.path.getsize(args.model) / 1e6, 2),
        "input": f"{IMGSZ}x{IMGSZ}", "images_timed": args.n, "warmup": args.warmup,
        "threads": args.threads or "default", "onnxruntime": ort.__version__, "numpy": np.__version__,
        "machine": platform.machine(), "board": Path("/proc/device-tree/model").read_text().strip("\x00\n")
        if Path("/proc/device-tree/model").exists() else platform.node(),
        "fps_end_to_end": round(fps, 2),
        "latency_end_to_end_ms": {"p50": pct(total_t, 50), "p95": pct(total_t, 95),
                                  "mean": round(float(np.mean(total_t)) * 1000, 1)},
        "latency_model_only_ms": {"p50": pct(model_t, 50), "p95": pct(model_t, 95),
                                  "mean": round(float(np.mean(model_t)) * 1000, 1)},
        "ram_process_peak_mb": round(peak / 1e6, 1), "ram_model_loaded_mb": round((peak - rss0) / 1e6, 1),
        "detections_per_image_mean": round(float(np.mean(dets)), 2),
        "temperature_before": temp_before, "temperature_after": temp_after,
        "throttled_before": throttled_before, "throttled_after": throttled_after,
    }
    if args.watts:
        rep["energy"] = {"watts": args.watts, "joules_per_image": round(args.watts / fps, 3),
                         "fps_per_watt": round(fps / args.watts, 3)}
    Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
