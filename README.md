# Labib — litter scan and cleanup mission

A person walks a zigzag over a beach (or any ground) carrying a Raspberry Pi camera pointing down,
like a drone. A phone web app runs the whole mission: the photos are turned into a map, a
segmentation model outlines and classifies the litter, and a robot's collection route is planned
and played after one human approval.

**What is real and what is simulated.** The photos, the litter detection and the map built from the
photos are real. Positions come from the walking rules plus image matching between photos, not GPS.
The robot is simulated. The detector was trained on the TUN-MarineLitter drone dataset.

## Pipeline

| Step | Component | Code |
|------|-----------|------|
| Scan | Pi camera timelapse along a zigzag; the phone paces the walker | `src/labib/pi.py`, `src/labib/path.py`, `app/` |
| Map | Each photo placed by the walking rules, corrected by image matching | `src/labib/register.py` |
| Detect | YOLO segmentation model trained on the leakage-corrected split; repeats merged | `src/detect/train.py`, `src/labib/detect.py` |
| Plan | Multi-trip route under battery and bin-capacity limits, compared with nearest neighbour | `src/route/planner.py` |
| Act + report | Approval, simulated robot, mission report on the phone | `src/labib/mission.py`, `app/` |

## Setup

Python 3.12 with a CUDA GPU. Install PyTorch for your CUDA version, then:

```
pip install pillow numpy pytest ultralytics
```

Place the dataset unchanged at `data/raw/TUN-MED-MAR-UAV-LITTER/`. It is never modified.

## Labib phone app (live scan with the Raspberry Pi)

A person carries the Raspberry Pi 4 + Camera v2, pointing down, and walks a zigzag over the area.
The phone runs the mission: **Start scan → Scan ended? → Detect waste → Plan route → Approve → Launch robot**.

```
python -m src.labib.server                 # with the Pi (host in configs/labib.json)
python -m src.labib.server --no-pi         # replay saved scans only
python -m src.labib.server --make-demo     # also build the offline demo scan (simulated)
```

The server prints the addresses to open on the phone:

- **Same Wi-Fi:** the `http://192.168.x.x:8000` address. Windows may ask whether to allow Python through the firewall; allow it on private networks.
- **Anywhere:** the `http://100.x.x.x:8000` Tailscale address. The phone needs the Tailscale app, signed in to the same account.

To make it look like an app, use the browser's **Add to Home Screen**.

Requirements and behaviour:

- The laptop reaches the Pi over SSH with key login. See `configs/labib.json` → `pi.host`.
- No other program may hold the camera.
- The user enters only the length and width. Lane spacing, walking pace, photo interval and photo footprint are internal settings in `configs/labib.json`.
- The footprint values are **placeholders** until they are measured with a tape measure at walking height.
- Each photo's position comes from the walking rules (the zigzag at a fixed pace), corrected by image matching between consecutive photos when the match agrees with the rules. Positions are not GPS.
- Turn cues vibrate on Android. iPhones ignore vibration from web pages, so they show the big on-screen cue only.
- The robot is **simulated**.
- Scans are saved in `data/derived/labib/scans/<id>/` and can be replayed from the home screen. **Replay a saved scan** is the fallback if the Pi or Wi-Fi fails during a demo.

## Build the detector step by step

```
python -m src.data.audit --root "data/raw/TUN-MED-MAR-UAV-LITTER/base augmentée/base2" --out data/derived/audit/base2
python -m src.data.make_clean_split        # leakage-corrected split
python -m src.data.make_yolo_layout        # training layout (hard links, no copies)
python -m src.detect.train --model yolo26n-seg.pt --hours 1 --workers 2 --name main
```

The weights end up in `data/derived/yolo/runs/main/weights/best.pt`, which the Labib server loads.

Tests: `python -m pytest`.

## Dataset finding

The augmented copy of the dataset (`base2`) contains every validation and test
image in its training folder, plus augmented versions of them. Any model trained
on it and scored on validation or test is scored partly on its own training
data. This project trains on a corrected split (`base2_clean`) that removes
them. Details: `reports/01_dataset_audit.md`.

## Results

See `reports/`.
