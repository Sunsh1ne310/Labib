"""Place each frame on the map: walking rules, corrected by image matching where it is reliable.

Frames here are "normalized": return-lane frames are rotated 180 degrees, so the image
top always points to +x (along the length) and image right to +y (across).
"""

from __future__ import annotations

import cv2
import numpy as np

from src.labib.path import ZigzagPath


def normalize(frame: np.ndarray, direction: int) -> np.ndarray:
    return cv2.rotate(frame, cv2.ROTATE_180) if direction == -1 else frame


def _gray_small(frame: np.ndarray, width: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h = max(2, int(round(g.shape[0] * width / g.shape[1])))
    return cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA).astype(np.float32)


def measure_step(prev: np.ndarray, cur: np.ndarray, cfg: dict) -> tuple[float, float, float]:
    """How far the camera moved from `prev` to `cur`: (along m, across m, match response 0..1)."""
    width = cfg["registration"]["downscale_width"]
    a, b = _gray_small(prev, width), _gray_small(cur, width)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(a, b, window)
    fw, fh = cfg["footprint"]["footprint_w_m"], cfg["footprint"]["footprint_h_m"]
    # camera moving +x (towards image top) makes the ground content move down the image (+sy);
    # camera moving +y (towards image right) makes it move left (-sx)
    d_along = sy * fh / a.shape[0]
    d_across = -sx * fw / a.shape[1]
    return float(d_along), float(d_across), float(response)


def place_frames(frames: list[np.ndarray], times: list[float], path: ZigzagPath, cfg: dict) -> list[dict]:
    reg = cfg["registration"]
    placed: list[dict] = []
    prev_lane = None
    for k, (frame, t) in enumerate(zip(frames, times)):
        pose = path.pose(t)
        if pose.lane is None:
            placed.append({"x": pose.x, "y": pose.y, "lane": None, "source": "turn"})
            prev_lane = None
            continue
        if pose.lane != prev_lane:
            placed.append({"x": pose.x, "y": pose.y, "lane": pose.lane, "source": "start"})
            prev_lane = pose.lane
            continue
        before = path.pose(times[k - 1])
        exp_along, exp_across = pose.x - before.x, pose.y - before.y
        d_along, d_across, response = measure_step(frames[k - 1], frame, cfg)
        ok = (response >= reg["min_response"]
              and abs(d_along - exp_along) <= reg["tolerance_m"]
              and abs(d_across - exp_across) <= reg["tolerance_m"])
        step = (d_along, d_across) if ok else (exp_along, exp_across)
        last = placed[-1]
        placed.append({"x": last["x"] + step[0], "y": last["y"] + step[1], "lane": pose.lane,
                       "source": "match" if ok else "rules"})
    return placed
