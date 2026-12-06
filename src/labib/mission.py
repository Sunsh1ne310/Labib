"""Labib mission: one state machine from scan to simulated robot. No HTTP here.

Phases: idle -> starting -> scanning -> stopping -> confirm -> detecting -> mapped -> planned
        -> approved -> done.  ("starting"/"stopping" are short, while the Pi is being told.)

Each step is allowed only from the previous one; anything else raises StepError with a plain
message for the phone. The robot is SIMULATED: launching it computes the result at once, the
phone animates it.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from pathlib import Path

import cv2

from src.data.dataset import CLASS_NAMES
from src.labib.detect import detect_frames, merge_duplicates
from src.labib.pi import PiError
from src.labib.register import normalize, place_frames
from src.labib.synth import path_from_cfg
from src.route.planner import Item, nearest_neighbour, plan_routes, plan_sorties, summarize

SIZE_MSG = "Enter a length (up to 100 m) and a width (up to 50 m) in metres."
SCAN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
THUMB_W = 400
COUNTDOWN_S = 3.0
SIMULATED = ("Robot and route execution are simulated. Positions come from walking rules + image "
             "matching, not GPS.")


class StepError(Exception):
    pass


class LazyFrames:
    """Frames loaded from disk on demand and normalized (return lanes rotated 180 degrees)."""

    def __init__(self, paths: list[Path], directions: list[int]):
        self.paths, self.directions = paths, directions
        self._cache: dict[int, object] = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i not in self._cache:
            if len(self._cache) > 3:
                self._cache.pop(min(self._cache))
            img = cv2.imread(str(self.paths[i]))
            if img is None:
                raise RuntimeError(f"Could not read photo {self.paths[i].name}.")
            self._cache[i] = normalize(img, self.directions[i])
        return self._cache[i]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def _route_summary(sorties, left, items, base):
    whole = summarize([t for s in sorties for t in s], items, base)
    first = summarize(sorties[0], items, base) if sorties else summarize([], items, base)
    return {"sorties": len(sorties), "trips": whole["trips"], "items_collected": whole["items_collected"],
            "distance_m": whole["distance_m"], "not_collected": len(left),
            "first_sortie": {"items_collected": first["items_collected"],
                             "reward_collected": first["reward_collected"], "distance_m": first["distance_m"]}}


class Mission:
    def __init__(self, cfg: dict, mission_cfg: dict, camera, model_loader, scans_dir: Path):
        self.cfg, self.mission_cfg, self.camera = cfg, mission_cfg, camera
        self.model_loader, self._model = model_loader, None
        self.scans_dir = Path(scans_dir)
        self.scans_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pull_lock = threading.Lock()
        self._clear()

    # ------------------------------------------------------------------ state
    def _clear(self):
        self.phase, self.error = "idle", None
        self.scan_id = self.scan_dir = self.path = None
        self.scan_meta: dict = {}
        self.frames: list[dict] = []          # {"name": "f0000.jpg", "t": seconds on the path}
        self.segments: list[dict] = []
        self.paused_elapsed = 0.0
        self.ended_reason = None
        self.session = 0
        self.detect_progress = [0, 0]
        self.placements: list[dict] = []
        self.dets: list[dict] = []
        self.route = None
        self.report = None

    def _require(self, *phases, msg="That step is not available now."):
        if self.phase not in phases:
            raise StepError(msg)

    def _elapsed(self) -> float:
        if self.path is None:
            return 0.0
        if self.phase == "scanning" and self.segments:
            seg = self.segments[-1]
            e = seg["offset"] + time.monotonic() - seg["mono"]
        else:
            e = self.paused_elapsed
        return min(e, self.path.total_seconds)

    # ------------------------------------------------------------------ scan
    def start_scan(self, length_m, width_m) -> None:
        with self.lock:
            self._require("idle", "done", msg="A mission is already running. Finish or reset it first.")
            try:
                L, W = float(length_m), float(width_m)
            except (TypeError, ValueError):
                raise ValueError(SIZE_MSG) from None
            if not (0 < L <= 100 and 0 < W <= 50):
                raise ValueError(SIZE_MSG)
            self.phase = "starting"
        try:
            problem = self.camera.check()
            if problem:
                raise PiError(problem)
            with self.lock:
                self._clear()
                self.phase = "starting"
                self.path = path_from_cfg(L, W, self.cfg)
                self.scan_id = time.strftime("%Y%m%d-%H%M%S")
                self.scan_dir = self.scans_dir / self.scan_id
                (self.scan_dir / "frames").mkdir(parents=True, exist_ok=True)
                (self.scan_dir / "thumbs").mkdir(exist_ok=True)
                self.scan_meta = {"length_m": L, "width_m": W, "synthetic": False}
            self._begin_segment()
        except Exception:
            with self.lock:
                self.phase = "idle"
            raise

    def _begin_segment(self) -> None:
        seg_no = len(self.segments)
        remote = f"{self.scan_id}-{seg_no}"
        offset = self.paused_elapsed
        remaining = self.path.total_seconds - offset + 2.0
        first, pi_now = self.camera.start(remote, remaining + COUNTDOWN_S + 5.0)  # slack for camera warm-up
        seen_at = time.monotonic()
        # The walker starts after a 3-2-1 countdown that begins at the first photo; photos taken during
        # the countdown are dropped. Both clocks are anchored on the same moment: the Pi reported its
        # own time (pi_now) in the call that found the first photo, so the laptop's countdown ends exactly
        # COUNTDOWN_S after that photo, whatever the SSH delay was.
        lag = max(0.0, pi_now - first) if pi_now is not None else 0.0
        with self.lock:
            self.segments.append({"remote": remote, "pi_t0": first + COUNTDOWN_S, "offset": offset,
                                  "mono": seen_at - lag + COUNTDOWN_S, "seen": set()})
            self.phase, self.ended_reason = "scanning", None
            self.session += 1
            session = self.session
        threading.Thread(target=self._capture_loop, args=(session,), daemon=True).start()

    def _capture_loop(self, session: int) -> None:
        while True:
            time.sleep(1.0)
            with self.lock:
                if self.session != session or self.phase != "scanning":
                    return
            try:
                self._pull(final=False)
            except Exception as e:  # keep scanning; show the problem
                with self.lock:
                    self.error = str(e) if isinstance(e, PiError) else "Problem while copying photos."
            with self.lock:
                seg = self.segments[-1]
                done = self.session == session and self.phase == "scanning" and \
                    seg["offset"] + time.monotonic() - seg["mono"] >= self.path.total_seconds + 2
                if done:
                    self.phase = "stopping"
            if done:
                self._finish_capture("complete", self.path.total_seconds)
                return

    def _pull(self, final: bool, t_max: float | None = None) -> None:
        """Copy new photos from the Pi. Photos timed before 0 (countdown) or after t_max (after Stop) are dropped."""
        with self.pull_lock:
            seg = self.segments[-1]
            listed = self.camera.list_frames(seg["remote"])
            names = [n for n, _ in listed]
            times = dict(listed)
            new = [n for n in names if n not in seg["seen"]]
            if not final and names and names[-1] in new:
                new.remove(names[-1])  # may still be being written
            if not new:
                return
            incoming = self.scan_dir / "incoming" / seg["remote"]
            self.camera.fetch(seg["remote"], new, incoming)
            for n in new:
                src = incoming / n
                if not src.exists():
                    continue
                t = seg["offset"] + times[n] - seg["pi_t0"]
                if t < 0 or (t_max is not None and t > t_max):  # during the countdown, or after Stop
                    src.unlink(missing_ok=True)
                    seg["seen"].add(n)
                    continue
                with self.lock:
                    k = len(self.frames)
                    name = f"f{k:04d}.jpg"
                shutil.move(str(src), str(self.scan_dir / "frames" / name))
                self._write_thumb(k, name, t)
                with self.lock:
                    self.frames.append({"name": name, "t": round(t, 3)})
                    seg["seen"].add(n)
            self._save_scan_json()

    def _write_thumb(self, k: int, name: str, t: float) -> None:
        img = cv2.imread(str(self.scan_dir / "frames" / name))
        if img is None:
            return
        img = normalize(img, self.path.pose(t).direction)
        h = max(1, int(round(img.shape[0] * THUMB_W / img.shape[1])))
        cv2.imwrite(str(self.scan_dir / "thumbs" / name), cv2.resize(img, (THUMB_W, h), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])

    def _save_scan_json(self) -> None:
        with self.lock:
            data = dict(self.scan_meta, times=[f["t"] for f in self.frames], frames=[f["name"] for f in self.frames])
        (self.scan_dir / "scan.json").write_text(json.dumps(data), encoding="utf-8")

    def _finish_capture(self, reason: str, stop_at: float) -> None:
        """stop_at: path time when the walker stopped, recorded BEFORE the slow SSH stop and copy."""
        seg = self.segments[-1]
        with self.lock:
            self.paused_elapsed = stop_at
        try:
            self.camera.stop(seg["remote"])
            self._pull(final=True, t_max=stop_at)
        except Exception as e:
            with self.lock:
                self.error = str(e) if isinstance(e, PiError) else "Problem while copying the last photos."
        with self.lock:
            self.phase, self.ended_reason = "confirm", reason
            self.session += 1

    def stop_scan(self) -> None:
        with self.lock:
            self._require("scanning", msg="No scan is running.")
            seg = self.segments[-1]
            stop_at = min(max(seg["offset"], seg["offset"] + time.monotonic() - seg["mono"]), self.path.total_seconds)
            self.phase = "stopping"
        self._finish_capture("stopped", stop_at)

    def confirm(self, ended: bool) -> None:
        with self.lock:
            self._require("confirm", msg="Finish the scan first.")
            self.error = None
            if ended:
                if not self.frames:
                    raise StepError("No photos were taken. Keep scanning or start over.")
                self.phase = "detecting"
                self.detect_progress = [0, len(self.frames)]
                threading.Thread(target=self._run_detection, daemon=True).start()
                return
            if self.ended_reason != "stopped":
                self._clear()
                return
            self.phase = "starting"
        try:
            self._begin_segment()
        except Exception:
            with self.lock:
                self.phase = "confirm"
            raise

    # ------------------------------------------------------------------ replay
    def list_scans(self) -> list[dict]:
        out = []
        for d in sorted(self.scans_dir.iterdir(), reverse=True):
            f = d / "scan.json"
            if d.is_dir() and f.exists() and SCAN_ID.match(d.name):
                try:
                    meta = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                out.append({"id": d.name, "length_m": meta.get("length_m"), "width_m": meta.get("width_m"),
                            "frames": len(meta.get("times", [])), "synthetic": bool(meta.get("synthetic"))})
        return out

    def replay(self, scan_id: str) -> None:
        with self.lock:
            self._require("idle", "done", msg="Finish or reset the current mission first.")
            if not isinstance(scan_id, str) or not SCAN_ID.match(scan_id) or \
                    not (self.scans_dir / scan_id / "scan.json").exists():
                raise ValueError("That saved scan was not found.")
            d = self.scans_dir / scan_id
            meta = json.loads((d / "scan.json").read_text(encoding="utf-8"))
            names = meta.get("frames") or [p.name for p in sorted((d / "frames").glob("f*.jpg"))]
            n = min(len(names), len(meta["times"]))
            if n == 0:
                raise ValueError("That saved scan has no photos.")
            self._clear()
            self.path = path_from_cfg(meta["length_m"], meta["width_m"], self.cfg)
            self.scan_id, self.scan_dir = scan_id, d
            self.scan_meta = {"length_m": meta["length_m"], "width_m": meta["width_m"],
                              "synthetic": bool(meta.get("synthetic"))}
            self.frames = [{"name": names[i], "t": float(meta["times"][i])} for i in range(n)]
            (d / "thumbs").mkdir(exist_ok=True)
            for k, f in enumerate(self.frames):
                if not (d / "thumbs" / f["name"]).exists():
                    self._write_thumb(k, f["name"], f["t"])
            self.paused_elapsed = self.path.total_seconds
            self.phase, self.ended_reason = "confirm", "replay"

    # ------------------------------------------------------------------ detect
    def _get_model(self):
        if self._model is None:
            self._model = self.model_loader()
        return self._model

    def _run_detection(self) -> None:
        try:
            with self.lock:
                frames, path = list(self.frames), self.path
                paths = [self.scan_dir / "frames" / f["name"] for f in frames]
            times = [f["t"] for f in frames]
            lazy = LazyFrames(paths, [path.pose(t).direction for t in times])
            placements = place_frames(lazy, times, path, self.cfg)
            model = self._get_model()

            def progress(k, n):
                with self.lock:
                    self.detect_progress = [k, n]

            dets = detect_frames(model, lazy, placements, self.cfg, self.mission_cfg, progress)
            merge_duplicates(dets, self.cfg["merge_radius_m"])
            with self.lock:
                self.placements, self.dets = placements, dets
                self.phase = "mapped"
        except Exception as e:  # noqa: BLE001 - shown to the user, mission stays usable
            with self.lock:
                self.error = f"Detection failed: {e}"
                self.phase = "confirm"

    # ------------------------------------------------------------------ route and robot
    def plan(self) -> None:
        with self.lock:
            self._require("mapped", msg="Detect waste first.")
            targets = [d for d in self.dets if d["status"] == "confirmed"]
            items = [Item(d["x"], d["y"], d["reward"]) for d in targets]
            rob, base = self.cfg["robot"], (0.0, 0.0)
            t0 = time.perf_counter()
            ours, ours_left = plan_sorties(plan_routes, items, base, rob["bin_capacity"], rob["battery_range_m"])
            seconds = time.perf_counter() - t0
            nn, nn_left = plan_sorties(nearest_neighbour, items, base, rob["bin_capacity"], rob["battery_range_m"])
            ids = lambda sorties: [[[targets[i]["id"] for i in t] for t in s] for s in sorties]  # noqa: E731
            self.route = {"base": {"x": 0.0, "y": 0.0}, "robot": rob,
                          "planner": _route_summary(ours, ours_left, items, base),
                          "nearest_neighbour": _route_summary(nn, nn_left, items, base),
                          "sorties": ids(ours), "baseline": ids(nn),
                          "planning_seconds": round(seconds, 2)}
            self.phase = "planned"

    def approve(self) -> None:
        with self.lock:
            self._require("planned", msg="Plan the route first.")
            self.phase = "approved"

    def launch(self) -> None:
        with self.lock:
            self._require("approved", msg="Approve the route first.")
            confirmed = [d for d in self.dets if d["status"] == "confirmed"]
            placed = {s: 0 for s in ("match", "rules", "start", "turn")}
            for p in self.placements:
                placed[p["source"]] += 1
            self.report = {
                "scan": {"id": self.scan_id, "length_m": self.path.length_m, "width_m": self.path.width_m,
                         "lanes": self.path.n_lanes, "synthetic": self.scan_meta.get("synthetic", False)},
                "items_per_class": {c: sum(d["class"] == c for d in confirmed) for c in CLASS_NAMES},
                "needs_review": sum(d["status"] == "needs_review" for d in self.dets),
                "duplicates_merged": sum(d["status"] == "duplicate" for d in self.dets),
                "frames_total": len(self.frames),
                "frames_placed": placed,
                "route": {"planner": self.route["planner"], "nearest_neighbour": self.route["nearest_neighbour"]},
                "simulated": SIMULATED,
            }
            (self.scan_dir / "mission.json").write_text(json.dumps(
                {"report": self.report, "detections": self.dets, "placements": self.placements,
                 "route": self.route}), encoding="utf-8")
            self.phase = "done"

    def reset(self) -> None:
        with self.lock:
            if self.phase in ("starting", "scanning", "stopping", "detecting"):
                raise StepError("Stop the scan or wait for detection to finish first.")
            self._clear()

    # ------------------------------------------------------------------ view
    def state(self) -> dict:
        with self.lock:
            s: dict = {"phase": self.phase, "error": self.error,
                       "settings": {**self.cfg["footprint"], **self.cfg["path"]},
                       "scan": None, "detect": {"done": self.detect_progress[0], "total": self.detect_progress[1]},
                       "map": None, "route": self.route, "report": self.report}
            if self.path is not None:
                url = f"/scans/{self.scan_id}/thumbs/"
                s["scan"] = {"id": self.scan_id, **self.scan_meta, "n_lanes": self.path.n_lanes,
                             "lane_spacing_m": self.path.lane_spacing_m, "lane_seconds": self.path.lane_seconds,
                             "turn_seconds": self.path.turn_seconds, "total_seconds": self.path.total_seconds,
                             "elapsed_s": round(self._elapsed(), 2), "frames": len(self.frames),
                             "latest_thumb": url + self.frames[-1]["name"] if self.frames else None,
                             "ended_reason": self.ended_reason}
            if self.placements and self.phase in ("mapped", "planned", "approved", "done"):
                url = f"/scans/{self.scan_id}/thumbs/"
                frames = [{"i": k, "thumb": url + f["name"], "x": round(p["x"], 3), "y": round(p["y"], 3),
                           "lane": p["lane"], "source": p["source"]}
                          for k, (f, p) in enumerate(zip(self.frames, self.placements))]
                lane = [p for p in self.placements if p["source"] != "turn"]
                s["map"] = {"frames": frames,
                            "items": [d for d in self.dets if d["status"] != "duplicate"],
                            "counts": {c: sum(d["class"] == c and d["status"] == "confirmed" for d in self.dets)
                                       for c in CLASS_NAMES},
                            "matched_share": round(sum(p["source"] == "match" for p in lane) / len(lane), 3)
                            if lane else 0.0}
            return s
