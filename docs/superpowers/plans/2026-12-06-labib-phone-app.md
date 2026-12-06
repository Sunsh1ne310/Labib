# Labib Phone Web App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A phone web app, "Labib", that runs a live scan with the Raspberry Pi camera along a zigzag path and builds a map from the frames, placed by the path rules corrected by image registration. It detects and merges litter, plans the simulated robot's route, and plays it.

**Architecture:** A standard-library HTTP server on the laptop (`src/labib/server.py`) holds one mission state machine and serves a vanilla-JS single-page app (`app/`). The server drives the Pi over SSH (`rpicam-still --timelapse`), pulls the frames, places them (`path.py` + `register.py`), runs YOLO (`detect.py`), and plans routes with the existing `src/route/planner.py`. The phone polls `/api/state` about once per second.

**Tech Stack:** Python 3.12 (`.venv`), `http.server`, OpenCV 5.1 (already installed), Ultralytics, numpy, PIL. Vanilla HTML/CSS/JS with canvas. OpenSSH (`ssh`/`scp`, key login to `pi@100.85.31.6`).

**Spec:** `docs/superpowers/specs/2026-12-06-labib-phone-app-design.md`

## Global Constraints

- **No git commits** (project rule in CLAUDE.md). Skip every commit step; the user handles version control.
- No new Python packages. Use only the standard library, OpenCV, Ultralytics, numpy and PIL.
- The user enters only `length_m` and `width_m`. Every other value lives in `configs/labib.json`.
- Pi commands may use only these `rpicam-still` options: `-n`, `-t/--timeout`, `-o` with `%04d`, `--timelapse`, `--width`, `--height`, `-q`, `--immediate`. These are verified in `rpicam-still --help` on the Pi (v1.15.0).
- Labels:
  - Positions are labelled "from walking rules + image matching, not GPS".
  - The robot is labelled "simulated".
- Palette:
  - deep green `#0F7B5F` (primary);
  - turquoise `#14B8A6` (accent and progress);
  - white `#FFFFFF` surfaces;
  - text `#0B2B26`;
  - grey `#6B7C79`;
  - page background `#F3FAF8`.
- One primary action per screen. App name "Labib".
- `data/raw/` stays read-only. Scans go in `data/derived/labib/scans/<scan_id>/`.

## Review Focus

1. **Pi unreachable or camera busy** (another service holds it, as happened today). Start must fail with a plain message on the phone ("Camera not reachable — is the Pi on?" / "Camera busy"), not hang. Test: `test_start_reports_pi_error`.
2. **Plain or blurry ground where matching fails.** Every frame must still get a position from the rules. Test: `test_fuse_falls_back_on_noise`.
3. **Stop pressed very early (0–1 frames), then "yes".** Detection must run on what exists, and the map shows "No litter found" or a single frame. No crash. Test: `test_pipeline_with_one_frame`.
4. **Width smaller than one lane spacing, or odd inputs** (0, negative, text). The server must reject them with a message. A 1-lane path must work. Tests: `test_path_single_lane`, `test_start_rejects_bad_size`.
5. **Steps out of order** (double-tapped buttons, two phones, a reload mid-mission). The server must refuse illegal transitions, and the reloaded phone must resume from `/api/state`. Test: `test_state_machine_order`.

---

## File map

| File | Responsibility |
|---|---|
| `configs/labib.json` | Internal settings (Pi, path, footprint, registration, merge, robot) |
| `src/labib/__init__.py` | Package marker |
| `src/labib/path.py` | Zigzag geometry and timeline: `ZigzagPath` |
| `src/labib/register.py` | Frame-to-frame shift and fusion of rules with registration |
| `src/labib/detect.py` | YOLO on frames, pixel→metres, duplicate merge |
| `src/labib/pi.py` | SSH control of the Pi camera, frame pulling, thumbnails |
| `src/labib/synth.py` | Synthetic scan from one large image (tests, offline demo) |
| `src/labib/mission.py` | State machine and pipeline orchestration (no HTTP) |
| `src/labib/server.py` | HTTP server: static app + JSON API |
| `app/index.html`, `app/app.css`, `app/app.js`, `app/manifest.webmanifest`, `app/icon.svg` | Phone UI |
| `tests/test_labib.py` | All Labib tests |
| `README.md` | "Labib phone app" section |

**Coordinates (used everywhere):**
- `x` = metres **along** the length (0…L).
- `y` = metres **across** the width (0…(n−1)·spacing).
- Lane `i` is at `y = i·lane_spacing_m`. Even lanes walk +x, odd lanes walk −x.
- Frames are stored "normalized": odd-lane frames are rotated 180°, so the image top always points to +x and image right to +y.
- A pixel `(u, v)` in a normalized W×H frame centred at `(x, y)` maps to:
  - `x + (H/2 − v)·fh/H` (along);
  - `y + (u − W/2)·fw/W` (across);
  - where `fw = footprint_w_m` and `fh = footprint_h_m`.
- The map on the phone is drawn with across → right and along → up.

---

### Task 1: Config and zigzag path

**Files:**
- Create: `configs/labib.json`, `src/labib/__init__.py`, `src/labib/path.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Produces:
  - `load_config() -> dict`, which reads `configs/labib.json`.
  - `ZigzagPath(length_m: float, width_m: float, lane_spacing_m: float, speed_m_s: float, turn_seconds: float)`, with:
    - attributes `n_lanes: int`, `lane_seconds: float`, `total_seconds: float`;
    - `pose(t: float) -> Pose`.
  - `Pose` is a dataclass `(x: float, y: float, lane: int | None, direction: int)`:
    - `lane` is None during a turn;
    - `direction` is +1 or −1 (−1 on odd lanes);
    - `t` is clamped to [0, total_seconds].

- [ ] **Step 1:** Write `configs/labib.json` exactly:

```json
{
  "_comment": "Internal Labib settings. Not editable from the phone. footprint_* are PLACEHOLDERS until measured with a tape measure at walking height.",
  "pi": {"host": "pi@100.85.31.6", "remote_dir": "labib", "width": 1640, "height": 1232, "quality": 85},
  "path": {"lane_spacing_m": 0.7, "speed_m_s": 0.25, "turn_seconds": 3.0, "capture_interval_s": 1.0},
  "footprint": {"footprint_w_m": 1.0, "footprint_h_m": 0.75},
  "registration": {"downscale_width": 320, "min_response": 0.15, "tolerance_m": 0.15},
  "merge_radius_m": 0.2,
  "robot": {"battery_range_m": 60.0, "bin_capacity": 5, "speed_m_s": 0.5}
}
```

- [ ] **Step 2:** Write the failing tests:

```python
from src.labib.path import ZigzagPath

def test_path_lanes_and_timeline():
    p = ZigzagPath(10.0, 2.0, 0.7, 0.25, 3.0)
    assert p.n_lanes == 3                      # ceil(2.0/0.7)
    assert p.lane_seconds == 40.0
    assert p.total_seconds == 3 * 40 + 2 * 3
    assert p.pose(0) == Pose(0.0, 0.0, 0, 1)
    assert p.pose(20).x == 5.0 and p.pose(20).lane == 0
    q = p.pose(41.5)                           # mid-turn
    assert q.lane is None and abs(q.x - 10.0) < 1e-9 and abs(q.y - 0.35) < 1e-9
    r = p.pose(43 + 10)                        # lane 1, 10 s in, walking back
    assert r.lane == 1 and r.direction == -1 and abs(r.x - 7.5) < 1e-9 and abs(r.y - 0.7) < 1e-9
    assert p.pose(10_000) == p.pose(p.total_seconds)

def test_path_single_lane():
    p = ZigzagPath(5.0, 0.3, 0.7, 0.25, 3.0)
    assert p.n_lanes == 1 and p.total_seconds == 20.0
```

- [ ] **Step 3:** Run `.venv\Scripts\python -m pytest tests/test_labib.py -q`. Expected: FAIL (module not found).
- [ ] **Step 4:** Implement `path.py`.
  - The number of lanes is `max(1, ceil(width_m / lane_spacing_m))`.
  - During a turn, `x` stays at the lane end and `y` moves linearly to the next lane.
  - Raise `ValueError` when `length_m`, `width_m`, `lane_spacing_m` or `speed_m_s` is ≤ 0.
- [ ] **Step 5:** Run pytest. Expected: PASS.

### Task 2: Synthetic scan

**Files:**
- Create: `src/labib/synth.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Consumes: `ZigzagPath`, `load_config`.
- Produces: `make_scan(source: np.ndarray, out_dir: Path, length_m: float, width_m: float, cfg: dict, drift_m: float = 0.0, seed: int = 0) -> dict`.
  - It writes `out_dir/frames/f0000.jpg…` in **raw camera orientation**, so odd-lane frames are upside down, exactly as the Pi would produce.
  - It writes `out_dir/scan.json` = `{"length_m", "width_m", "times": [t…], "true_xy": [[x, y]…]}`.
  - It returns that dict.
  - The source image is treated as the ground. Scale: `px_per_m = source.shape[1] / (width_m + footprint_w_m)`.
  - Each frame crops the window of the footprint centred at the true position. The true position is the rule pose plus a Gaussian random walk with step σ `drift_m`. The crop is resized to `cfg["pi"]["width"]` × `cfg["pi"]["height"]`.
  - Frames are taken every `capture_interval_s` over `total_seconds`.

- [ ] **Step 1:** Write the failing test `test_synth_scan_shapes`:
  - Build a 2000×3000 random-texture image (`cv2.GaussianBlur` of uniform noise, σ=3).
  - Call `make_scan(..., 3.0, 1.0, cfg)`.
  - Assert that the number of frames equals `len(times)` equals `floor(total_seconds / interval) + 1`.
  - Assert that the first frame has shape `(1232, 1640, 3)`.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement `make_scan`.
  - Image row 0 is the far end, `x = L`, so that "image up = +x" holds.
  - Apply the 180° rotation to frames whose pose has `direction == -1`.
- [ ] **Step 4:** Run the test. Expected: PASS.

### Task 3: Registration and fusion

**Files:**
- Create: `src/labib/register.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Consumes: `ZigzagPath`, `Pose`; `make_scan` (in tests).
- Produces:
  - `measure_step(prev: np.ndarray, cur: np.ndarray, cfg: dict) -> tuple[float, float, float]`. It returns `(d_along_m, d_across_m, response)` for normalized BGR frames: how far the camera moved from `prev` to `cur`.
  - `normalize(frame: np.ndarray, direction: int) -> np.ndarray`, which rotates 180° when `direction == -1`.
  - `place_frames(frames: list[np.ndarray], times: list[float], path: ZigzagPath, cfg: dict) -> list[dict]`. Each placement is `{"x", "y", "lane", "source": "start"|"rules"|"match"|"turn"}`.

Fusion rules:
- Frames whose rule pose has `lane is None` get `source "turn"` and keep the rule position. They are excluded from detection and from the mosaic.
- The first frame of each lane takes the rule position (`"start"`).
- For the next frame in the same lane, the expected step is `pose(t_k) − pose(t_{k−1})`. The measured step is used (`"match"`) only if both hold:
  - `response ≥ min_response`;
  - both components are within `tolerance_m` of the expected step.
- Otherwise the expected step is used (`"rules"`).
- Then `pos_k = pos_{k−1} + step`.

- [ ] **Step 1:** Write the failing tests:

```python
def test_measure_step_recovers_shift(): ...
    # synth scan with drift 0 on textured ground; for two consecutive same-lane normalized frames,
    # measure_step equals the true step within 0.03 m on both axes, response >= min_response

def test_fuse_corrects_drift():
    # make_scan(drift_m=0.02); place_frames error vs true_xy (lane frames only):
    # mean error with fusion < 0.5 * mean error of pure rule poses, and >= 50% sources are "match"

def test_fuse_falls_back_on_noise():
    # frames = independent uniform-noise images; every non-turn source is "start" or "rules",
    # and positions equal the rule poses exactly
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement with `cv2.phaseCorrelate` on grayscale `float32` frames.
  - Downscale both frames to `downscale_width`.
  - Apply a `cv2.createHanningWindow`.
  - Convert the pixel shift to metres with the footprint and the downscale factor.
  - **Pin the sign with `test_measure_step_recovers_shift`.** Camera moving +x means the content moves down the image.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 4: Detection on frames and merge

**Files:**
- Create: `src/labib/detect.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Consumes:
  - placements from Task 3;
  - `CLASS_NAMES` from `src/data/dataset.py`;
  - triage thresholds and `priority` from `configs/mission.json` (`triage.accept_conf` 0.5, `triage.review_conf` 0.25).
- Produces:
  - `pixel_to_scene(u, v, w, h, place: dict, cfg) -> tuple[float, float]`, using the formula in "Coordinates".
  - `detect_frames(model, frames: list[np.ndarray], placements: list[dict], cfg: dict, mission_cfg: dict, progress=None) -> list[dict]`.
    - Skips frames with source `"turn"`.
    - Calls `model.predict(frame_rgb, conf=review_conf, verbose=False, retina_masks=True)`.
    - Each detection is a dict with these keys:
      - `{id, frame, class, conf, status, x, y, area_m2, polygon_norm, reward}`;
      - `status` is `"confirmed"` (conf ≥ accept) or `"needs_review"`;
      - `reward = conf × priority[class] × √area_m2`, matching `src/mission/run.py`.
  - `merge_duplicates(dets: list[dict], radius_m: float) -> list[dict]`.
    - Go by descending confidence.
    - A detection of the same class within `radius_m` of an already kept detection of the same status group gets `status "duplicate"` and `"same_as": kept_id`.

- [ ] **Step 1:** Write the failing tests:
  - `test_pixel_to_scene`:
    - centre pixel → `(place.x, place.y)`;
    - pixel `(W, 0)` → `(x + fh/2, y + fw/2)`.
  - `test_merge_duplicates`:
    - two Plastic detections 0.1 m apart → one is a duplicate of the higher-confidence one;
    - Plastic and Metal 0.1 m apart → both kept;
    - two Plastic detections 0.5 m apart → both kept.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Reuse `polygon_area_px` logic (shoelace) locally; do not import `src/mission/run.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 5: Pi camera control

**Files:**
- Create: `src/labib/pi.py`
- Test: `tests/test_labib.py` (with a fake runner)

**Interfaces:**
- Produces `PiCamera(cfg: dict, run=subprocess.run)` with:
  - `check() -> str | None`. Returns None if OK, otherwise a plain error message. It runs `ssh -o BatchMode=yes -o ConnectTimeout=5 <host> "rpicam-hello --list-cameras"` and returns:
    - `"Camera not reachable — is the Pi on and connected?"` on an SSH failure;
    - `"No camera detected on the Pi."` if the output lacks `"Available cameras"`.
  - `start(scan_id: str, seconds: float) -> float`.
    - Runs `mkdir -p ~/<remote_dir>/<scan_id>`.
    - Then runs `date +%s.%N` and launches, detached with `nohup … > /dev/null 2>&1 &`: `rpicam-still -n --immediate --width W --height H -q Q -t <ms> --timelapse <interval_ms> -o ~/<remote_dir>/<scan_id>/f%04d.jpg`.
    - Returns the Pi epoch time printed by `date`, which is t0.
    - If nothing appears within 6 s, `start` raises `PiError("Camera busy or not starting.")`.
  - `stop(scan_id)`: `pkill -f "<remote_dir>/<scan_id>/f"`.
  - `list_frames(scan_id) -> list[tuple[str, float]]`: `find ~/<remote_dir>/<scan_id> -name 'f*.jpg' -printf '%f %T@\n'`, sorted by name.
  - `fetch(scan_id, names: list[str], local_dir: Path)`: one `scp` for the batch.
- The newest frame may still be being written, so `list_frames` callers ignore the last listed name until the next poll, unless the capture has ended.

- [ ] **Step 1:** Write the failing tests with a fake `run` that records commands and returns canned outputs:
  - `test_start_reports_pi_error`: SSH returns code 255, and `check()` returns the "not reachable" message.
  - `test_start_command_uses_verified_options`: the launched command contains `--timelapse 1000`, `-t`, `--immediate`, `-n`, `f%04d.jpg`, and nothing else from `rpicam`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 6: Mission state machine and pipeline

**Files:**
- Create: `src/labib/mission.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Consumes: Tasks 1–5, plus `plan_sorties`, `plan_routes`, `nearest_neighbour`, `summarize`, `Item` from `src/route/planner.py`.
- Produces `Mission(cfg, mission_cfg, camera, model_loader, scans_dir: Path)`. It is thread-safe (one `threading.Lock`).

Phases: `idle → scanning → confirm → detecting → mapped → planned → approved → robot → done`.

| Method | Allowed from | Effect |
|---|---|---|
| `start_scan(length_m, width_m)` | `idle`, `done` | Validates `0 < length ≤ 100` and `0 < width ≤ 50`; otherwise `ValueError("Enter a length and width in metres.")`. Builds `ZigzagPath`. Calls `camera.check()` then `camera.start`. A background thread pulls frames every 1 s and saves normalized copies plus 400-px-wide thumbnails in `scans/<id>/thumbs/`. It auto-stops at `total_seconds + 2` and goes to `confirm` with `ended_reason "complete"`. |
| `stop_scan()` | `scanning` | `camera.stop`, final pull, then `confirm` with `ended_reason "stopped"`. |
| `confirm(ended: bool)` | `confirm` | Yes: `detecting`, running `place_frames`, `detect_frames` and `merge_duplicates` in a thread, then `mapped`. No + "stopped": restart the capture with a new remote part; the timeline continues after the pause, since frame times are mapped through the active segments. No + "complete": back to `idle`, keeping the scan on disk. |
| `plan()` | `mapped` | Targets = `status == "confirmed"`. Base = `(0, 0)`. Runs `plan_sorties` with `plan_routes` and with `nearest_neighbour`, using the `robot` config. Goes to `planned`. |
| `approve()` | `planned` | Goes to `approved`. |
| `launch()` | `approved` | Goes to `robot`, writes the report, then `done`. The phone animates. |
| `replay(scan_id)` | `idle`, `done` | Loads a saved or synthetic scan folder into `confirm` with `ended_reason "replay"`. |
| `reset()` | any except `scanning`, `detecting` | Goes to `idle`. |
| `state() -> dict` | any | `{phase, error, scan{…, elapsed_s, frames, latest_thumb}, detect{done, total}, map{frames:[{thumb, x, y, source}], items:[…], counts}, route{…}, report}` |

Illegal calls raise `StepError("…")`. The message is plain, e.g. "Finish the scan first."

Report fields:
- items per class (confirmed after merge);
- needs review;
- duplicates merged;
- frames total;
- frames placed by `match` / `rules` / `start` / `turn`;
- route: items, distance and sorties for both planners;
- `"simulated": "Robot and route execution are simulated. Positions come from walking rules + image matching, not GPS."`

- [ ] **Step 1:** Write the failing tests with a fake camera that serves a `make_scan` folder and a fake model that returns no detections:
  - `test_state_machine_order`: `plan()` before the scan raises `StepError`; a double `stop_scan()` raises.
  - `test_start_rejects_bad_size`: `(0, 2)`, `(-1, 2)` and `(5, 999)` raise `ValueError`.
  - `test_pipeline_with_one_frame`: replay of a 1-frame scan → confirm yes → `mapped`, with `items == []`, then `plan()` succeeds with 0 items.
  - `test_replay_full_flow`: synthetic scan → replay → confirm yes → plan → approve → launch → `done`; the report has every field listed above.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Load the YOLO model lazily once through `model_loader`.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run the whole suite (`.venv\Scripts\python -m pytest -q`). Expected: all PASS.

### Task 7: HTTP server

**Files:**
- Create: `src/labib/server.py`
- Test: `tests/test_labib.py`

**Interfaces:**
- Consumes: `Mission`.
- Produces: `python -m src.labib.server [--port 8000] [--no-pi]`.
  - `--no-pi` uses a camera stub whose `check()` returns "Pi disabled (replay only)."
  - Serves `app/` at `/` and scan files at `/scans/<id>/…`. Paths must stay inside those folders; otherwise 404.
  - API:
    - `GET /api/state`, `GET /api/scans` (saved scan ids);
    - `POST /api/scan/start`, `/api/scan/stop`, `/api/scan/confirm`, `/api/detect` (alias of confirm yes), `/api/plan`, `/api/route/approve`, `/api/robot/launch`, `/api/replay`, `/api/reset`.
    - `StepError` / `ValueError` / `PiError` → HTTP 400 with `{"error": message}`.
  - Binds `0.0.0.0`. Prints the local URL and the Tailscale URL (`tailscale ip -4` if installed, else the LAN IP).
  - Also adds `--make-demo` to generate `scans/demo` from a validation-image collage with `make_scan`, so replay works offline.

- [ ] **Step 1:** Write a failing test `test_server_roundtrip`:
  - Start the server on a free port in a thread with `--no-pi`.
  - `GET /api/state` → `phase == "idle"`.
  - `POST /api/plan` → 400 with an `error` key.
  - `GET /../configs/labib.json` → 404.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expected: PASS.

### Task 8: Phone UI

**Files:**
- Create: `app/index.html`, `app/app.css`, `app/app.js`, `app/manifest.webmanifest`, `app/icon.svg`

**Interfaces:**
- Consumes: the Task 7 API and the `state()` shape from Task 6.

Screens. One is visible at a time, chosen from `state.phase`; a reload resumes.

1. **Home** (`idle`):
   - the Labib mark and name;
   - length and width inputs with − / + steppers in 0.5 m steps;
   - a live SVG zigzag preview with "N lanes · ≈ M min · ≈ K photos";
   - primary button **Start scan**;
   - a text link "Replay a saved scan" that opens a sheet listing `/api/scans`.
2. **Countdown:** full-screen 3-2-1 in turquoise, then the call to `/api/scan/start`.
3. **Scanning:**
   - "Lane i of N" with a large arrow (↑ / ↓);
   - a progress ring showing the seconds left in the lane;
   - a mini zigzag with a moving dot;
   - the photo count and the latest thumbnail.
   - At each turn: a full-screen turquoise "TURN →" for `turn_seconds`, plus `navigator.vibrate(300)` when available.
   - The client extrapolates `elapsed_s` with its own clock between polls.
   - Secondary-style button **Stop**.
4. **Confirm:** "Scan ended?" with **Yes, detect waste** (primary) and **No, keep scanning** (secondary). If `ended_reason == "complete"`, the "No" label is "No, start over".
5. **Detecting:** a progress bar "Checking photo k of n".
6. **Map** (`mapped`):
   - a canvas mosaic of the thumbs at their positions (across → right, along → up), fit to width, with pinch / double-tap zoom;
   - item dots in material colours; dashed rings for review items;
   - material count chips;
   - the note "Positions: walking rules + image matching (x% matched)";
   - tapping a dot opens a bottom sheet with the frame and the outline;
   - primary button **Plan route**.
7. **Route** (`planned` / `approved`):
   - the route over the map;
   - a stats card: items, distance, charges, and "vs nearest neighbour";
   - a "Simulated robot" badge;
   - primary button **Approve route**, then **Launch robot**.
8. **Robot** (`robot` / `done`): an animated robot along the route; dots turn grey when collected; a counter.
9. **Report** (`done`): result cards and primary button **New scan**.
10. **Errors:** a toast with `state.error` or the 400 message, with no technical text.

Style:
- palette as in Global Constraints;
- system font;
- base size 17 px;
- 56 px tall, full-width, 16 px rounded primary buttons pinned at the bottom with safe-area padding;
- cards with 20 px radius and a soft shadow;
- top stepper Scan · Detect · Route · Robot (turquoise when done, green when current);
- `prefers-reduced-motion` respected.
- Manifest: name "Labib", `theme_color #0F7B5F`, `display standalone`, `icon.svg`.

- [ ] **Step 1:** Implement the five files.
- [ ] **Step 2:** Run `python -m src.labib.server --no-pi --make-demo`.
- [ ] **Step 3:** In headless Edge at 390×844, take screenshots of:
  - Home;
  - Replay → Confirm;
  - Map after detection;
  - Route;
  - Report.

  Command per screen: `msedge --headless=new --window-size=390,844 --screenshot=... --virtual-time-budget=...`. Add a `?demo` URL flag that drives the replay flow automatically for screenshots. Check each image for:
  - no overlap;
  - readable text;
  - one primary button;
  - correct colours.
- [ ] **Step 4:** Fix whatever the screenshots show, and repeat until clean.

### Task 9: Live check with the Pi and docs

**Files:**
- Modify: `README.md` (add a "Labib phone app" section: start the server, open `http://<laptop-tailscale-ip>:8000` on the phone, install Tailscale on the phone, add to the home screen, replay fallback)

- [ ] **Step 1:** Ask the user first. Then run `python -m src.labib.server`, start a 2 m × 1 m scan via the API, and stop after about 10 s. Expected: frames appear in `data/derived/labib/scans/<id>/frames`, and the state goes to `confirm`.
- [ ] **Step 2:** Confirm yes. Report the measured detections, and the share of frames placed by `match`, exactly as observed. If they are poor, say so.
- [ ] **Step 3:** Write the README section, then run the full test suite. Expected: all PASS.
