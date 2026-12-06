# Labib — phone web app for a live scan (design)

Date: 2026-12-06. Status: waiting for the user's approval.

## Intent

Replace the simulated beach (grid of dataset images) with a scene captured live. A person carries the Raspberry Pi 4 + Camera v2 pointing down and walks like a drone. The phone controls the whole mission, and the map is built from the real frames. The person is outdoors, so the control surface is a phone.

App name: **Labib**. Look: minimal, clear, green / turquoise / white.

## Goals

- One phone web app drives the mission, one step per screen:
  1. New scan.
  2. Scanning.
  3. "Scan ended?" yes / no.
  4. Detect waste.
  5. Map.
  6. Plan route.
  7. Approve.
  8. Launch robot (simulated).
  9. Report.
- The user enters only the area's **length and width** (metres). Everything else is an internal setting in a config file.
- The scanning screen paces the walker: the current lane, the time left in the lane, and a vibration plus a large cue at each turn.
- The map is built from the captured frames. Each frame's position combines:
  - the path rules (the zigzag, at fixed speed and interval);
  - image registration between consecutive frames (stitching), used when it is reliable.
- Detections are pinned on the map. The same item seen in overlapping frames counts once.
- A replay mode runs a saved scan without the Pi, as a fallback for the demo.

## Non-goals

- A native or installable store app.
- Login or accounts.
- A real robot.
- Real GPS.
- Choosing the internal settings from the phone.

## Anti-goals (a failure even if it works)

- Positions presented as measured GPS. They come from the walking rules plus image registration, and the app says so.
- A cluttered interface: several competing buttons, small text, jargon.
- The robot presented as real. It is labelled simulated.

## Constraints

- Deadline: today, 2026-12-06.
- The laptop (RTX 3050) runs detection. The Pi only captures. The phone reaches the laptop through Tailscale; the laptop reaches the Pi over SSH (`pi@100.85.31.6`, key login works).
- No new Python packages: standard-library HTTP server, plus OpenCV and Ultralytics, which are already installed.
- Detector: `data/derived/yolo/runs/main/weights/best.pt`. It was trained on beach drone patches and has not been tested on the user's ground. Domain shift is a known risk, and real floor photos are the first check.
- Pi camera commands: only the options confirmed by `rpicam-still --help` on the Pi (rpicam-apps v1.15.0) and the official docs. These are `--timelapse`, `-t/--timeout`, `-o` with a `%04d` counter, `-n`, `--width/--height`, `-q`, `--immediate`.
- Never commit (project rule).

## Approaches

1. **Phone web app served by the laptop** (chosen by the user). This reuses the Python pipeline and the drawing code. The phone opens a page and can add it to the home screen.
2. Native mobile app. Rejected: it takes days, and the map and route display would have to be rebuilt.
3. Positioning:
   - Rules only: drifts, because footsteps are not a drone.
   - Stitching only: fails on plain ground.
   - **Both combined** (user's choice): stitching corrects the rules where it is reliable, and the rules take over where it is not.

## Design

### Path (zigzag)

- The walker goes along the length, steps one fixed lane spacing in the width direction, and comes back.
- Number of lanes = `ceil(width / lane_spacing)`, at least 1.
- Timeline: each lane takes `length / walk_speed` seconds; each turn takes `turn_seconds`.
- `pose(t)` gives the expected position (x, y) and heading for any time since the start.
- Frames on return lanes are rotated 180° so that all frames share one orientation.

### Internal settings (`configs/labib.json`)

- Pi: host, photo width and height, JPEG quality.
- `capture_interval_s`, `walk_speed_m_s`, `turn_seconds`, `lane_spacing_m`.
- Footprint of one frame in metres (`footprint_w_m`, `footprint_h_m`). A placeholder until measured with a tape measure.
- Registration thresholds.
- Duplicate-merge radius.
- Robot settings (simulated): base position, battery range, bin capacity, speed.
- The phone never edits these.

### Capture

- **Start** on the phone shows a 3-2-1 countdown.
- The laptop then starts one long `rpicam-still --timelapse` on the Pi, writing `~/labib/<scan_id>/f%04d.jpg`.
- The laptop pulls new frames every ~1 s and reads their capture times on the Pi from the file times.
- t = 0 is the first frame.
- The scan ends when the path time is up, or when the user taps **Stop**. Either way the phone then asks "Scan ended?":
  - **yes**: go to detection;
  - **no**: resume capturing.

### Positioning (rules + stitching)

- Expected step between consecutive frames: `pose(t_k) − pose(t_{k−1})`, converted to pixels with the footprint.
- Measured step: OpenCV registration between the two frames, downscaled. It is accepted only if all three hold:
  - the match is confident;
  - the result lies within a tolerance of the expected step;
  - both frames are in the same lane.
- Otherwise the expected step is used.
- Each lane starts again from the rule position, so errors do not accumulate across lanes.
- Each frame records which source placed it (rules or registration). The map legend and the report show the share placed by each.

### Detection and map

- YOLO runs on every frame, using the existing triage thresholds from `configs/mission.json`.
- Each detection's centre is converted to metres through the frame's position.
- Detections of the same class within the merge radius become one item, keeping the highest confidence.
- The map draws the frames as a mosaic at their positions, the walked zigzag, and the item dots coloured by material.
- Tapping a dot shows the frame with its outline.

### Route and robot (simulated)

- The existing `plan_sorties(plan_routes, …)` and the nearest-neighbour baseline.
- The robot base is at the scan's start corner.
- The phone shows the route, its length, the number of items, and the comparison with nearest neighbour.
- **Approve** then **Launch robot** animates the simulated robot. Items turn grey as they are collected.
- The report shows: items per material, items collected, route length, frames placed by registration vs rules, and what is simulated.

### Server (`src/labib/`)

- A `ThreadingHTTPServer` bound to `0.0.0.0:8000`. It serves `app/` and a JSON API:
  - `GET /api/state`, polled about once per second;
  - `POST /api/scan/start {length_m, width_m}`;
  - `POST /api/scan/stop`;
  - `POST /api/scan/confirm {ended: bool}`;
  - `POST /api/detect`;
  - `POST /api/plan`;
  - `POST /api/robot/launch`;
  - `POST /api/replay {scan_id}`.
- One mission state machine. Each step is allowed only from the previous one.
- Errors are shown on the phone in plain words, for example "Camera not reachable: is the Pi on?".
- Scans are saved in `data/derived/labib/scans/<scan_id>/`: frames, `scan.json` (settings, times, positions), `mission.json`.

### Phone UI (`app/`)

- A single page with a one-column layout, sized for a phone.
- Exactly one primary action per screen, in a large rounded button at the bottom within thumb reach.
- Brand: the name "Labib" with a simple SVG mark (drop / leaf). Palette:
  - deep green for primary actions;
  - turquoise for accents and progress;
  - white surfaces;
  - one soft grey for secondary text.
- System font stack, large type, no jargon.
- A top progress stepper: Scan → Detect → Route → Robot.
- Web app manifest and icon, so it can be added to the home screen.
- Checked at phone size in headless Edge.

## Testing

- Unit tests:
  - the zigzag timeline and `pose(t)`;
  - registration fallback: a synthetic shift is recovered, and noise falls back to the rules;
  - duplicate merge;
  - the state machine rejecting out-of-order steps.
- End-to-end without the Pi: a synthetic scan made by sliding a window over one large image, run through replay.
- With the Pi: one real scan. The results are reported as measured, including if detection on the user's ground is weak.

## Left to the builder

- The exact registration method (phase correlation or ORB + RANSAC) and its thresholds.
- Default values of the internal settings, until the footprint is measured.
