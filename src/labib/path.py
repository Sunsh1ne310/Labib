"""Zigzag (lawnmower) path walked by the person carrying the camera.

Coordinates: x = metres along the length (0..L), y = metres across the width.
Lane i lies at y = i * lane_spacing. Even lanes walk +x, odd lanes walk -x.
Between lanes the walker turns: x stays at the lane end, y moves to the next lane.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "labib.json"


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    lane: int | None  # None while turning
    direction: int    # +1 walking +x, -1 walking -x


class ZigzagPath:
    def __init__(self, length_m: float, width_m: float, lane_spacing_m: float,
                 speed_m_s: float, turn_seconds: float):
        if not (length_m > 0 and width_m > 0 and lane_spacing_m > 0 and speed_m_s > 0) or turn_seconds < 0:
            raise ValueError("Length, width, lane spacing and speed must be positive.")
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.lane_spacing_m = float(lane_spacing_m)
        self.speed_m_s = float(speed_m_s)
        self.turn_seconds = float(turn_seconds)
        self.n_lanes = max(1, math.ceil(self.width_m / self.lane_spacing_m - 1e-9))
        self.lane_seconds = self.length_m / self.speed_m_s
        self.total_seconds = self.n_lanes * self.lane_seconds + (self.n_lanes - 1) * self.turn_seconds

    def pose(self, t: float) -> Pose:
        t = min(max(float(t), 0.0), self.total_seconds)
        period = self.lane_seconds + self.turn_seconds
        i = min(int(t // period) if period > 0 else 0, self.n_lanes - 1)
        s = t - i * period
        direction = 1 if i % 2 == 0 else -1
        y = i * self.lane_spacing_m
        if s <= self.lane_seconds:
            d = s * self.speed_m_s
            x = d if direction == 1 else self.length_m - d
            return Pose(x, y, i, direction)
        # turning towards lane i + 1
        frac = (s - self.lane_seconds) / self.turn_seconds
        x = self.length_m if direction == 1 else 0.0
        return Pose(x, y + frac * self.lane_spacing_m, None, direction)

    def summary(self, interval_s: float) -> dict:
        return {"length_m": self.length_m, "width_m": self.width_m, "n_lanes": self.n_lanes,
                "lane_spacing_m": self.lane_spacing_m, "lane_seconds": self.lane_seconds,
                "turn_seconds": self.turn_seconds, "total_seconds": self.total_seconds,
                "speed_m_s": self.speed_m_s,
                "expected_frames": int(self.total_seconds // interval_s) + 1}
