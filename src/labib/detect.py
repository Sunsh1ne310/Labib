"""Detect litter on placed frames, convert to metres, merge items seen in several frames."""

from __future__ import annotations

import math

import numpy as np

from src.data.dataset import CLASS_NAMES


def pixel_to_scene(u: float, v: float, w: int, h: int, place: dict, cfg: dict) -> tuple[float, float]:
    """Pixel (u, v) of a normalized w x h frame centred at place -> (x along, y across) in metres."""
    fw, fh = cfg["footprint"]["footprint_w_m"], cfg["footprint"]["footprint_h_m"]
    return place["x"] + (h / 2 - v) * fh / h, place["y"] + (u - w / 2) * fw / w


def _area_px(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def detect_frames(model, frames: list[np.ndarray], placements: list[dict], cfg: dict, mission_cfg: dict,
                  progress=None) -> list[dict]:
    """Run YOLO on every non-turn frame (BGR arrays, normalized). Returns detections in scene metres."""
    tri, prio = mission_cfg["triage"], mission_cfg["priority"]
    fw, fh = cfg["footprint"]["footprint_w_m"], cfg["footprint"]["footprint_h_m"]
    dets: list[dict] = []
    for k, (frame, place) in enumerate(zip(frames, placements)):
        if progress:
            progress(k, len(frames))
        if place["source"] == "turn":
            continue
        h, w = frame.shape[:2]
        res = model.predict(frame, conf=tri["review_conf"], verbose=False, retina_masks=True)[0]
        if res.masks is None or res.boxes is None:
            continue
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for poly, conf, cls in zip(res.masks.xy, confs, clss):
            poly = np.asarray(poly, dtype=np.float64)
            if len(poly) < 3:
                continue
            cx, cy = poly.mean(axis=0)
            x, y = pixel_to_scene(cx, cy, w, h, place, cfg)
            area_m2 = _area_px(poly) * (fw / w) * (fh / h)
            name = CLASS_NAMES[int(cls)]
            dets.append({
                "id": len(dets), "frame": k, "class": name, "conf": round(float(conf), 3),
                "status": "confirmed" if conf >= tri["accept_conf"] else "needs_review",
                "x": round(x, 3), "y": round(y, 3), "area_m2": round(area_m2, 5),
                "polygon_norm": [[round(px / w, 4), round(py / h, 4)] for px, py in poly[:: max(1, len(poly) // 40)]],
                "reward": round(float(conf) * prio[name] * math.sqrt(area_m2), 5),
            })
    if progress:
        progress(len(frames), len(frames))
    return dets


def merge_duplicates(dets: list[dict], radius_m: float) -> list[dict]:
    """Same class within radius_m of an already kept, more confident detection -> duplicate."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if d["status"] == "duplicate":
            continue
        twin = next((k for k in kept if k["class"] == d["class"]
                     and math.hypot(k["x"] - d["x"], k["y"] - d["y"]) <= radius_m), None)
        if twin is None:
            kept.append(d)
        else:
            d["status"], d["same_as"] = "duplicate", twin["id"]
    return dets
