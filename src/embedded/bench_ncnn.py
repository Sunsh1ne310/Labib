"""Embedded benchmark with NCNN (ARM-optimised runtime), same measurements as bench_onnx.py.

The model is the pnnx conversion of the same ONNX file (model.ncnn.param / model.ncnn.bin).
Pre- and post-processing are imported from bench_onnx.py, so results are comparable.

Usage on the Pi:
    python bench_ncnn.py --param best.ncnn.param --bin best.ncnn.bin --images imgs/ --n 200 --out bench.json [--watts 6.1]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import ncnn
import numpy as np
import psutil

from bench_onnx import IMGSZ, pct, postprocess, preprocess, vcgencmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--param", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fp16", action="store_true", help="NCNN fp16 storage/arithmetic (if the CPU supports it)")
    ap.add_argument("--watts", type=float, default=None)
    ap.add_argument("--out", default="bench_ncnn.json")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = args.threads
    net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = net.opt.use_fp16_packed = args.fp16
    net.load_param(args.param)
    net.load_model(args.bin)

    def run(x: np.ndarray):
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x[0]).clone())
        _, o0 = ex.extract("out0")
        _, o1 = ex.extract("out1")
        return np.array(o0)[None], np.array(o1)[None]

    temp_before, throttled_before = vcgencmd("measure_temp"), vcgencmd("get_throttled")
    peak = proc.memory_info().rss
    for i in range(args.warmup):
        run(preprocess(files[i % len(files)]))
    model_t, total_t, dets = [], [], []
    t_start = time.perf_counter()
    for i in range(args.n):
        t0 = time.perf_counter()
        x = preprocess(files[i % len(files)])
        t1 = time.perf_counter()
        out0, protos = run(x)
        t2 = time.perf_counter()
        boxes, _, _, _ = postprocess(out0, protos)
        t3 = time.perf_counter()
        model_t.append(t2 - t1)
        total_t.append(t3 - t0)
        dets.append(len(boxes))
        peak = max(peak, proc.memory_info().rss)
    wall = time.perf_counter() - t_start
    fps = args.n / wall
    size = os.path.getsize(args.param) + os.path.getsize(args.bin)
    rep = {
        "model": Path(args.bin).name.replace(".bin", "") + ("_fp16" if args.fp16 else ""), "runtime": f"ncnn {ncnn.__version__}",
        "model_size_mb": round(size / 1e6, 2), "input": f"{IMGSZ}x{IMGSZ}", "images_timed": args.n, "threads": args.threads,
        "machine": platform.machine(),
        "board": Path("/proc/device-tree/model").read_text().strip("\x00\n") if Path("/proc/device-tree/model").exists() else platform.node(),
        "fps_end_to_end": round(fps, 2),
        "latency_end_to_end_ms": {"p50": pct(total_t, 50), "p95": pct(total_t, 95), "mean": round(float(np.mean(total_t)) * 1000, 1)},
        "latency_model_only_ms": {"p50": pct(model_t, 50), "p95": pct(model_t, 95), "mean": round(float(np.mean(model_t)) * 1000, 1)},
        "ram_process_peak_mb": round(peak / 1e6, 1), "ram_model_loaded_mb": round((peak - rss0) / 1e6, 1),
        "detections_per_image_mean": round(float(np.mean(dets)), 2),
        "temperature_before": temp_before, "temperature_after": vcgencmd("measure_temp"),
        "throttled_before": throttled_before, "throttled_after": vcgencmd("get_throttled"),
    }
    if args.watts:
        rep["energy"] = {"watts": args.watts, "joules_per_image": round(args.watts / fps, 3), "fps_per_watt": round(fps / args.watts, 3)}
    Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
