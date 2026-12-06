"""Synthetic scan: slide the camera footprint over one large image along the zigzag path.

Used by the tests and as an offline demo (replay without the Pi). Frames are written
in raw camera orientation, as the Pi would produce them: on return lanes the walker
has turned around, so those frames are upside down.

SIMULATED: the walking error is a random walk added to the rule position; it restarts
at each lane start (the walker lines up on the lane mark before walking).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.labib.path import ZigzagPath

MARGIN_M = 0.3


def path_from_cfg(length_m: float, width_m: float, cfg: dict) -> ZigzagPath:
    p = cfg["path"]
    return ZigzagPath(length_m, width_m, p["lane_spacing_m"], p["speed_m_s"], p["turn_seconds"])


def make_scan(source: np.ndarray, out_dir: Path, length_m: float, width_m: float, cfg: dict,
              drift_m: float = 0.0, seed: int = 0) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    path = path_from_cfg(length_m, width_m, cfg)
    fw, fh = cfg["footprint"]["footprint_w_m"], cfg["footprint"]["footprint_h_m"]
    W, H = cfg["pi"]["width"], cfg["pi"]["height"]
    interval = cfg["path"]["capture_interval_s"]

    across = (path.n_lanes - 1) * path.lane_spacing_m + fw + 2 * MARGIN_M
    along = length_m + fh + 2 * MARGIN_M
    rows, cols = source.shape[:2]
    ppm = min(cols / across, rows / along)

    rng = np.random.default_rng(seed)
    err = np.zeros(2)
    last_lane = None
    times, true_xy = [], []
    n = int(path.total_seconds // interval) + 1
    for k in range(n):
        t = k * interval
        pose = path.pose(t)
        if pose.lane is not None and pose.lane != last_lane:
            err[:] = 0.0
            last_lane = pose.lane
        elif drift_m > 0:
            err += rng.normal(0.0, drift_m, 2)
        x, y = pose.x + err[0], pose.y + err[1]
        col = (y + fw / 2 + MARGIN_M) * ppm
        row = (length_m + fh / 2 + MARGIN_M - x) * ppm
        size = (max(2, int(round(fw * ppm))), max(2, int(round(fh * ppm))))
        crop = cv2.getRectSubPix(source, size, (float(col), float(row)))
        frame = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
        if pose.direction == -1:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        cv2.imwrite(str(out_dir / "frames" / f"f{k:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        times.append(round(t, 3))
        true_xy.append([round(float(x), 4), round(float(y), 4)])

    scan = {"length_m": length_m, "width_m": width_m, "times": times, "true_xy": true_xy,
            "synthetic": True, "note": "SIMULATED scan made from one image; walking error is simulated."}
    (out_dir / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    return scan
