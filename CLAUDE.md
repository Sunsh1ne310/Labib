# Labib — beach litter scan and cleanup mission

A drone carrying a camera scans a beach along a fixed zigzag path. The photos are turned into a map, an AI detects and outlines the litter on them, and a robot's collection route is planned and executed. A phone web app ("Labib") controls the whole mission, with one human approval before the robot moves.

Built for an AI hackathon (deadline **6 December 2026**). Deliverables: a demo, source code, a report and a pitch.

This file describes the solution, the workflow and the work plan. Anything marked **TO VERIFY** or **OPEN** is not known yet. Do not fill those gaps with guesses: check the source (dataset files, official docs) or ask the user.

---

## 1. Ground rules for Claude Code

- **Never run `git commit`, `git push`, or open pull requests.** The user handles version control manually. Do not ask to do it either.
- **Do not invent facts.** No made-up dataset statistics, class ids, download URLs, model names, checkpoints, metrics or results. If a number is not produced by code in this repo or read from the dataset, it does not go in code, docs or reports.
- **Do not train or fine-tune the foundation models** (SAM 3, DINOv3). They are used frozen. Training is allowed only for the YOLO detector.
- **Never modify the dataset in place.** Treat `data/raw/` as read-only. Derived files go in `data/derived/`.
- **Report results as measured**, with the split used. A failed or weak result is reported as such.
- **Label everything simulated as simulated.** The robot is simulated. Positions come from the flight rules and image matching, not GPS, and the photo footprint is a placeholder until measured. The offline demo scan is simulated (a collage of dataset photos). The demo, report and pitch must say so.
- **Ask before** downloading large model weights, running anything that takes more than a few minutes on GPU, or calling a paid API.

---

## 2. What the system does

The phone app drives each step; one primary action per screen:

| # | Step (phone) | What happens | Real or simulated |
|---|------|--------------|-------------------|
| 1 | New scan | The user enters only the area's length and width. Labib works out the zigzag: lanes along the length, a fixed step across the width. | — |
| 2 | Start scan | The drone flies the zigzag at a fixed speed; the camera (Raspberry Pi 4 + Camera v2, pointing down) takes a photo at a fixed interval. The phone shows the lane, the time left and the turns. | Real photos |
| 3 | Scan ended? | Automatic when the path time is up, or after Stop. "No" resumes after a Stop. | — |
| 4 | Detect waste | Each photo is placed on the map by the flight rules, corrected by image matching with the previous photo when the two agree. A YOLO segmentation model trained on `base2_clean` outlines each litter item, with class and confidence. The same item seen in overlapping photos counts once. | Real detection; positions from rules + matching, not GPS |
| 5 | Map | The photos form a mosaic with the items pinned on it; counts per material; uncertain items are left for a human check. | Real |
| 6 | Plan route | The robot's collection route under battery and bin-capacity limits, compared with a nearest-neighbour route. | Simulated robot |
| 7 | Approve, launch | A human approves the route; the robot follows it and collects the items; a report is generated from the mission's own numbers. | Simulated robot |

A saved scan can be replayed without the camera (demo fallback).

---

## 3. Dataset

Sources of the facts in this section: the dataset's own README (first list below) and the Phase 1 audit of the copy on disk (`reports/01_dataset_audit.md`, 2026-11-13).

What the README says:

- **Full title:** Tunisian Mediterranean Coastal Marine Litter Dataset: Drone-Based Real-World Images for Detection, Classification and Segmentation (TUN-MED-MAR-UAV-LITTER)
- **Short name:** TUN-MarineLitter
- **Content:** real drone images of beaches and coastal areas, Mahdia Governorate, Tunisia.
- **Annotations:** polygons in normalized YOLO segmentation format. One `.txt` per image, one object per line: `class_id x1 y1 x2 y2 ... xn yn`, coordinates in [0, 1] relative to image width and height.
- **Classes (7):** Cardboard, Fabric, Glass, Metal, Other, Plastic, Wood.
- **Splits:** train 80%, validation 15%, test 5%.
- **Augmentation:** applied to the training set only. Original images are preserved for evaluation. (The audit found this is not true of the augmented copy: see below.)
- **Geographic coordinates and acquisition metadata:** not included; the README says they can be provided separately on request.
- **Licence:** the one given in the dataset's Zenodo record. **TO VERIFY** before any redistribution or publication.
- **Citation:** cite the Zenodo record and the associated publication.

Layout actually on disk (it differs from the one in the README):

```
data/raw/TUN-MED-MAR-UAV-LITTER/
├── README.pdf
├── base non augmentée/base1/{train,valid,test}/{images,labels}/   # "base1": non-augmented
└── base augmentée/base2/{train,valid,test}/{images,labels}/       # "base2": augmented train. Never use directly.
```

### The split to use: `base2_clean` (user decision, 2026-11-13)

All work uses the leakage-corrected version of base2, defined by image lists in `data/derived/splits/base2_clean/` (`train.txt`, `val.txt`, `test.txt`, `data.yaml`, `removed.csv`). Built by `python -m src.data.make_clean_split`; the raw data is not modified.

- Train: 7710 images = 2938 originals (named `..._original`) + 4772 augmented versions of those originals. Validation: 551. Test: 179.
- Removed from base2/train (1957 files): every copy of a validation or test image, every augmented version of one, and 12 originals sharing a name with one.
- Validation and test are the official ones. Train patches that come from the same drone frame as a validation or test patch were kept (user decision). How reports mention this is deferred by the user: do not add a caveat line to reports for now, and do not remove the finding from `reports/01_dataset_audit.md`.

### Verified facts (Phase 1 audit)

- **Raw base2/train leaks.** It contains every validation image (551 of 551) and every test image (179 of 179) byte-for-byte, plus augmented versions of them. This is what `base2_clean` removes.
- **Shared source frames.** 483 of 503 validation images and 161 of 171 test images with a frame id in their name come from a drone frame that also has patches in train. This is already the case in base1 (the patches were split at random) and remains in `base2_clean`.
- **Images:** base1 has 2946 train / 551 val / 179 test images (3676 total). All are 640×640 RGB JPEG **patches** of drone frames, exported from Roboflow with "Resize to 640x640 (Stretch)". They are not full frames. The original patch size and aspect ratio are not recorded.
- **Class ids** (from both `data.yaml` files): 0 Cardboard, 1 Fabric, 2 Glass, 3 Metal, 4 Other, 5 Plastic, 6 Wood. The yaml spells them "Cardboar" and "Fabrics".
- **Instances in base1** (train / val / test): Cardboard 443 / 88 / 28, Fabric 826 / 130 / 35, Glass 639 / 91 / 27, Metal 397 / 103 / 28, Other 648 / 102 / 37, Plastic 3153 / 559 / 186, Wood 318 / 65 / 19. Total 6424 / 1138 / 360.
- **Object size** in the 640×640 patches (train): √area p5 35 px, median 83 px, p95 174 px. Objects are not small relative to the image.
- **Labels:** no malformed lines, all coordinates in [0, 1], every image has a label file. 32 images in base1 have an empty label file.
- **Metadata:** none. No EXIF, GPS or XMP in any image (stripped by the Roboflow export).
- **File names** carry the source: `frame_<N>_patch_<x>_<y>` (video frame N, patch offset), `renamed_DJI_<N>_tile_<i>_<j>` (DJI photo N, tile index), or a bare number (267 images, source unknown). All end in `_jpg.rf.<hash>`.
- **Augmented images** exist only in base2/train: originals there are named `..._original`, augmented files are not.
- **"Other"** (30 crops looked at, not counted): mostly rope, cord and net pieces, plus some textile-like, foam-like and plastic-looking items. Its boundary with Fabric and Plastic may be inconsistent.
- **Annotations may be incomplete:** at least one validation image shows an unlabelled object that looks like litter. Not quantified.
- **Licence:** base1's `data.yaml` states CC BY 4.0 (Roboflow project `rabie1996/base-kqfkj`, version 4). The Zenodo record's licence is still **TO VERIFY**.

Still not known:

- Whether patches of the same frame overlap, and whether neighbouring video frames overlap (likely, not measured).
- Whether the same physical object appears in more than one split.
- How complete the annotations are.

### Installing the dataset

1. The user downloads the dataset manually. The copy on disk came from Kaggle. **OPEN:** the exact Kaggle URL and the Zenodo record id are not recorded here. Ask the user and write them into this section once known. Do not guess a URL.
2. It is placed unchanged at `data/raw/TUN-MED-MAR-UAV-LITTER/`.
3. Treat `data/raw/` as read-only and keep it out of git (`data/` in `.gitignore`).
4. The Phase 1 audit is done: `python -m src.data.audit --root <copy> --out data/derived/audit/<name>`, then `python scripts/audit_cross.py`.

---

## 4. Architecture

```
 PHONE (Labib web app) ──HTTP──► LAPTOP SERVER (ground station) ──SSH over Tailscale──► RASPBERRY PI 4 + CAMERA v2 (on the drone)
                                     │                                                      │ timelapse photos
                                     ◄──────────────────────── photos pulled every ~1 s ◄────┘
                                     ▼
 FLIGHT RULES (zigzag, speed, interval) + IMAGE MATCHING ─► PLACED PHOTOS ─► DETECT (YOLO-seg) ─► MERGE REPEATS ─► LITTER MAP
 LITTER MAP ─► ROUTE PLANNER ─► HUMAN APPROVAL (phone) ─► ROBOT (simulated) ─► MISSION REPORT (phone)
```

### Components

**Flight path** (`src/labib/path.py`). From the length and width only: lanes along the length, `ceil(width / lane_spacing)` lanes, fixed speed, fixed turn time. `pose(t)` gives the expected position at any time since the start. Coordinates: x along the length, y across; return lanes fly the other way, so their photos are rotated 180° to a common orientation.

**Camera control** (`src/labib/pi.py`). Starts one `rpicam-still --timelapse` on the Pi over SSH (camera detached with `setsid -f`), lists and copies new photos, stops it. Only options checked on the Pi are used; `--immediate` is not (measured: it takes one photo and exits). The Pi clock is read in the same call that finds the first photo, so the 3-2-1 countdown and the photo times share one clock.

**Placement** (`src/labib/register.py`). Each photo starts from its rule position; the step from the previous photo is measured by phase correlation and used only when it is confident and agrees with the rules; each lane restarts from the rules. The share of photos placed by matching is shown on the map and in the report.

**Detector** (`src/detect/train.py`, `src/labib/detect.py`). A YOLO segmentation model trained on `base2_clean/train`, evaluated on `base2_clean/val` and, once at the end, on `base2_clean/test`. Triage thresholds in `configs/mission.json` (accept 0.5, review 0.25): confident items go to the map and the robot; uncertain items are shown for a human check and not routed. Detections of the same class within the merge radius count once.

**Route planner** (`src/route/planner.py`). Chooses which items to collect and in what order under battery (distance) and bin-capacity limits, with recharges between charges; compared with a nearest-neighbour route. Reward = confidence × class priority × √area.

**Robot.** Simulated: the phone animates it along the route after approval.

**Mission** (`src/labib/mission.py`) and **server** (`src/labib/server.py`). One state machine; each step is allowed only after the previous one; plain error messages for the phone. Scans are saved in `data/derived/labib/scans/<id>/` and can be replayed.

**Phone app** (`app/`). Minimal green / turquoise / white design, one primary action per screen, top progress stepper (Scan · Detect · Route · Robot), add-to-home-screen manifest.

### Settings

`configs/labib.json`: Pi host, photo size, lane spacing, speed, turn time, photo interval, footprint (**placeholder** until measured), registration thresholds, merge radius, robot limits. Not editable from the phone.

### Models

- Detector: yolo26n-seg (Ultralytics), trained in Phase 2.
- SAM 3 and DINOv3 were tried as a verifier and dropped (see Phase 5). Their weights are still in the Hugging Face cache (about 3.5 GB) but no code uses them.

---

## 5. Repository layout

```
CLAUDE.md
app/          # Labib phone web app (HTML, CSS, JS, manifest, icon)
configs/      # labib.json (scan, Pi, robot settings), mission.json (triage thresholds, class priorities)
data/
  raw/TUN-MED-MAR-UAV-LITTER/   # read-only, not in git
  derived/                      # audit outputs, splits, YOLO runs, Labib scans
docs/superpowers/               # Labib design and implementation plan
src/
  data/     # label parsing, masks, audit, base2_clean split, YOLO layout
  detect/   # YOLO training
  eval/     # mask metrics
  labib/    # flight path, camera control, placement, detection, mission, server
  route/    # route planner
scripts/
reports/    # measured results only
tests/
```

Run: `.venv\Scripts\python -m src.labib.server` (add `--no-pi` for replay only).

---

## 6. Work plan

Each phase ends with a short written report in `reports/` containing only measured facts.

Done:
- **Phase 0 — Environment.** `reports/00_environment.md`.
- **Phase 1 — Dataset audit.** `reports/01_dataset_audit.md`; `base2_clean` split built.
- **Phase 2 — Detector.** `reports/02_detector.md`: yolo26n-seg, 15 epochs in 1 h, val mask mAP50 0.830 / mAP50-95 0.625. Weights: `data/derived/yolo/runs/main/weights/best.pt`. Train with `--workers 2` (4 workers crashed: paging file, nearly full disk).
- **Challenge submission (2026-12-06).** Balanced set `base2_bal` (repeat-factor sampling), 3 seeds `baseline_bal_s{0,1,2}` (seed 2 partial, 8 epochs); submitted model and the Labib app's detector: `data/derived/yolo/runs/baseline_bal_s0/weights/best.pt`. Results in `data/derived/experiments/{val,test}_seeds.json` (test used once), Pi benchmarks in `data/derived/export/`, report `reports/Saadoun_report.pdf`, zip `deliverables/Saadoun_deliverables.zip`.
- **Phase 5 — Verifier.** Built and measured: it does not help (kept-item precision equals the base rate on the held-out half). Result in `reports/02_detector.md`; code removed on 2026-12-06.
- **Labib phone app** (2026-12-06). Design `docs/superpowers/specs/2026-12-06-labib-phone-app-design.md`, plan `docs/superpowers/plans/2026-12-06-labib-phone-app.md`. Checked: tests, every screen at phone size in headless Edge, a demo scan, and short captures with the real camera.

Next:
1. Measure the photo footprint (tape measure at flight height) and set it in `configs/labib.json`.
2. One real scan over ground with litter: measure detection and the share of photos placed by matching. Report as measured.
3. **Phase 6 — Final numbers and deliverables:** detector numbers on `base2_clean/test`, used once; report and pitch from the measured results and the dataset audit.

---

## 7. Open decisions (ask the user)

1. Dataset download URL and Zenodo record id.
2. Whether a language model may be used (for example to write the mission report), which means a paid API. Off until the user says yes.
3. Robot limits for the simulation (battery range, bin capacity); currently demo values in `configs/labib.json`.
4. Whether and how reports mention that validation and test patches share source frames with train (deferred by the user).

Known context:
- Hackathon organizers are members of the engineering school lab that made the dataset. The drone is theirs; its model, camera, GPS and data link are not known. The prototype camera is a Raspberry Pi 4 + Camera v2 (IMX219) at `pi@100.85.31.6` (Tailscale, SSH key login).
- The Pi also hosts an unrelated project service, `ghalo-canne.service`, disabled by the user so the camera is free. Do not re-enable it.
- The collection robot is the user's own idea, not an organizer requirement.
- Hardware: RTX 3050 Laptop GPU with 6 GB, 31.7 GB RAM; the disk is nearly full (about 3 GB free on 2026-12-06).
- Dropped designs: the few-shot design (2026-12-05); the simulated "virtual beach" of dataset photos with its dashboard, and the SAM 3 + DINOv3 verifier (removed 2026-12-06).
