# Phase 1 — Dataset audit

Audited 2026-11-13. Dataset copy obtained by the user from Kaggle, placed at `data/raw/TUN-MED-MAR-UAV-LITTER/` (1.15 GB). The dataset was only read, never written to.

Produced by `src/data/audit.py` (run once per copy) and `scripts/audit_cross.py`. Full numbers: `data/derived/audit/{base1,base2}/summary.json`, `data/derived/audit/cross.json`. Renders: `data/derived/audit/*/renders/`.

## Main findings

1. **The official splits are not independent.** In the non-augmented copy, 483 of 503 validation images (96%) and 161 of 171 test images (94%) that carry a frame id in their name come from a drone frame that also has patches in train.
2. **The augmented copy's train set contains the validation and test sets.** All 551 validation images and all 179 test images are present byte-for-byte in `base2/train`, and augmented versions of them are there too. Any model trained on `base2/train` and scored on val or test is scored on its own training data.
3. **The images are not full drone frames.** Every image is a 640×640 JPEG patch, exported from Roboflow with "Resize to 640x640 (Stretch)". Objects are large relative to the image (median √area 83 px).
4. **No metadata.** No image has EXIF, GPS or XMP data; the Roboflow export states EXIF was stripped.
5. Labels are clean: no malformed lines, no out-of-range coordinates, every image has a label file.

## Layout as delivered

It differs from the layout in the dataset README (`images/{train,val,test}`):

```
TUN-MED-MAR-UAV-LITTER/
├── README.pdf
├── base non augmentée/base1/     "base1": non-augmented
│   ├── data.yaml, README.txt, README.dataset.txt, README.roboflow.txt
│   └── {train,valid,test}/{images,labels}/
└── base augmentée/base2/         "base2": augmented train set
    ├── data.yaml, README.txt
    └── {train,valid,test}/{images,labels}/
```

Stray files from a previous user's YOLO training are included (`labels.cache` in three folders).

## Counts

| | base1 train | base1 val | base1 test | base2 train | base2 val | base2 test |
|---|---|---|---|---|---|---|
| Images | 2946 | 551 | 179 | 9667 | 551 | 179 |
| Share of images | 80.1% | 15.0% | 4.9% | 93.0% | 5.3% | 1.7% |
| Label files | 2946 | 551 | 179 | 12613 | 551 | 179 |
| Images without label file | 0 | 0 | 0 | 0 | 0 | 0 |
| Images with empty label file | 25 | 6 | 1 | 44 | 6 | 1 |
| Annotated objects | 6424 | 1138 | 360 | 20986 | 1138 | 360 |
| Size on disk (MB) | 223.4 | 42.1 | 13.6 | 798.5 | 42.1 | 13.6 |

- All 14,073 images: JPEG, RGB, 640×640. None unreadable.
- base1 matches the README's 80/15/5 split. `README.roboflow.txt` states 3676 images, which matches base1's total.
- The val and test sets are byte-identical in the two copies.
- Objects per image (base1): median 1, 95th percentile 6 to 7, maximum 24.

## Label validation

Checks: class id is a non-negative integer, coordinates numeric, even coordinate count, at least 3 points, coordinates in [0, 1], non-zero area, no repeated line, no box-format lines.

- Issues found: **0** in all six split folders.
- Class ids found: 0 to 6, matching `nc: 7`.
- base2/train has **2946 label files with no image**. Their names are exactly the names of base1's train labels (the image files in base2 carry an `_original` suffix instead). They are harmless leftovers.
- The two copies' own README files say annotations are "normalised" in base2 and "not normalised" in base1. Measured: all 3676 base1 label files are token-for-token identical to their `_original` counterpart in base2, and all coordinates are in [0, 1] in both. No difference was found.

## Class ids

Both `data.yaml` files give the same mapping:

| id | Name in `data.yaml` | Name in README.pdf |
|----|--------------------|--------------------|
| 0 | Cardboar | Cardboard |
| 1 | Fabrics | Fabric |
| 2 | Glass | Glass |
| 3 | Metal | Metal |
| 4 | Other | Other |
| 5 | Plastic | Plastic |
| 6 | Wood | Wood |

The id order equals the README's order. Spelling in `data.yaml` differs ("Cardboar", "Fabrics"). Visual spot-check: one sheet of 30 random crops for class 5 shows bottles, caps and bags, consistent with "Plastic". The other ids were not checked visually.

## Instances and object sizes (base1)

| id | Class | Instances train / val / test | Images train / val / test | √area px: p5 / p50 / p95 |
|----|-------|------------------------------|---------------------------|--------------------------|
| 0 | Cardboard | 443 / 88 / 28 | 403 / 81 / 26 | 42 / 89 / 161 |
| 1 | Fabric | 826 / 130 / 35 | 382 / 63 / 19 | 45 / 93 / 204 |
| 2 | Glass | 639 / 91 / 27 | 528 / 86 / 23 | 34 / 103 / 168 |
| 3 | Metal | 397 / 103 / 28 | 381 / 95 / 27 | 43 / 102 / 149 |
| 4 | Other | 648 / 102 / 37 | 345 / 56 / 21 | 27 / 61 / 146 |
| 5 | Plastic | 3153 / 559 / 186 | 1868 / 335 / 117 | 35 / 80 / 174 |
| 6 | Wood | 318 / 65 / 19 | 279 / 56 / 15 | 35 / 73 / 228 |

- Plastic is 49% of train instances (3153 of 6424). The smallest class in test is Wood, with 19 instances in 15 images.
- All classes together, train: √area p5 35 px, median 83 px, p95 174 px; longest box side median 135 px, p95 326 px, maximum 638 px (the whole image).
- Sizes are in pixels of the 640×640 stretched patches, not of the original drone frames. The original patch size and aspect ratio are not recorded in the dataset.

## Metadata

| Check | Result (all 14,073 images) |
|-------|----------------------------|
| EXIF tags | none |
| GPS tags | none |
| XMP packet, DJI XMP tags | none |

`README.roboflow.txt` states: "Auto-orientation of pixel data (with EXIF-orientation stripping)". File names do keep part of the provenance (next section).

## File names, sources and augmentation

Three naming families in base1:

| Name pattern | Meaning read from the name | train | val | test |
|--------------|---------------------------|-------|-----|------|
| `frame_<N>_patch_<x>_<y>` | patch at offset (x, y) of video frame N | 2032 | 379 | 126 |
| `renamed_DJI_<N>_tile_<i>_<j>` | tile (i, j) of DJI photo N | 703 | 124 | 45 |
| `<N>` | a numbered image, no patch information | 211 | 48 | 8 |

Every name ends with a Roboflow suffix `_jpg.rf.<32 hex>`.

- Video patch offsets seen: x from 0 to 3200, y from 0 to 1280, on two grids (steps of 320 and steps of 590). A step of 320 between patches suggests neighbouring patches overlap, but the patch size is not recorded, so this is **not confirmed**.
- 553 distinct video frame numbers, from 0 to 8751. The most common gaps between consecutive numbers are 6, 3, 9 and 12, so frames were sampled every few video frames. Frames that close in time very likely show overlapping ground; this was **not measured**.
- Caveat: if the videos were several separate recordings, the same frame number could refer to different videos. The names do not say.

**How augmented images are identified (base2/train):**

| File kind in base2/train | Count |
|--------------------------|-------|
| Named `..._original`, byte-identical to a base1 train image | 2950 |
| Named `..._original`, byte-identical to a base1 **val** image | 551 |
| Named `..._original`, byte-identical to a base1 **test** image | 180 |
| Not named `_original` (augmented), bytes not found in base1 | 5986 |

So originals can be told apart by the `_original` suffix, and augmented files by its absence. The base2 README lists the augmentations: rotation between −15° and +15°, exposure −13% to +13%, 10% salt-and-pepper noise.

## Leakage between splits

### In base2 (augmented copy)

| Check | Result |
|-------|--------|
| Val images with a byte-identical copy in base2/train | 551 of 551 |
| Test images with a byte-identical copy in base2/train | 179 of 179 |
| Augmented train files derived from an image whose name is in val | 892 (plus 12 with the name in both train and val) |
| Augmented train files derived from an image whose name is in test | 284 (plus 26 with the name in both train and test) |

This contradicts the README's "Training-only data augmentation" and "Preservation of original images for evaluation" in practice: the evaluation images were augmented and added to train.

### In base1 (non-augmented copy)

| Check | Result |
|-------|--------|
| Byte-identical images across splits | 0 |
| Near-identical whole images across splits (dHash, distance ≤ 4) | 1 pair (val/test) |
| Same file name (before the Roboflow hash) in more than one split | 11 names |
| Video frames with patches in more than one split | 264 of 553 |
| DJI photos with tiles in more than one split | 50 of 64 |

Share of evaluation images whose source frame also has patches in train:

| Source type | Val | Test |
|-------------|-----|------|
| Video frame patches | 359 of 379 | 116 of 126 |
| DJI photo tiles | 124 of 124 | 45 of 45 |
| Numbered images (source unknown) | cannot be determined: 48 images | cannot be determined: 8 images |

Roboflow split the patches at random, so patches of one frame were dealt out to train, val and test. Whether two patches of the same frame show the *same object* depends on patch overlap, which is not confirmed. Even without overlap, they share the same beach, light and camera, so validation and test scores on the official split will be optimistic. The true leakage is probably larger than the table shows, because neighbouring video frames (not counted here) also overlap.

The near-duplicate check hashes whole images and cannot detect partial overlap, flips or rotations. Its low count in base1 does not show independence.

## What the "Other" class contains

From one sheet of 30 random class-4 crops (`base1/renders/class_4_crops.jpg`), by eye: mostly rope, cord and fishing-net pieces; also some textile-like items, foam-like lumps, and a few hard fragments that look like plastic. This is a qualitative look at 30 of 787 instances, not a count. Some of these crops look like they could have been labelled Fabric or Plastic, so the Other/Fabric/Plastic boundary may be inconsistent; this has not been quantified.

## Other observations from the renders

- In at least one validation image (`sample_val_00.jpg`), an object that looks like litter is visible but not annotated, next to three annotated bottle caps. If unlabelled litter is common, measured false positives will be overstated. Not quantified.
- Backgrounds seen in the 4 renders inspected: dry sand with footprints, pebbles, seaweed and debris piles.

## Licence and source

- Both `data.yaml`/`README.dataset.txt` in base1 state: Roboflow project `rabie1996/base-kqfkj`, version 4, exported 2024-05-20, **licence CC BY 4.0**.
- `README.pdf` says the licence is the one in the Zenodo record. The Zenodo record has not been checked, and the Kaggle page's licence statement is not recorded. Still to verify before redistribution or publication.

## Consequences for the project plan

1. **Use base1 only.** base2 must not be used for anything that is later scored on val or test. Augmented images are not needed anyway: the core system is training-free, and the YOLO baselines can apply their own augmentation to the support images.
2. **A new split is needed before any evaluation** (decision for the user, see below).
3. **Tiling (Phase 3) is largely unnecessary on this dataset**: the images are already patches and objects are not small in them. Tiling would matter only if full frames were obtained.
4. **Mapper and `cross_view` tool**: no coordinates and no full frames. Patch offsets in the file names could allow partial reassembly of frames, which would need to be tested. Otherwise Phase 8 runs on simulated coordinates, labelled as simulated.
5. **Class imbalance**: per-class metrics need care; a test split with 19 Wood instances gives noisy per-class numbers.

## Decision needed: the new split

Proposed: regroup all 3676 base1 images and split by source, so that no source appears in two splits.

- Video patches: group by frame number, then put **runs of neighbouring frame numbers** in the same group (neighbouring frames probably overlap).
- DJI tiles: group by photo number. With only 64 photos, neighbouring photo numbers may overlap too; grouping consecutive photos is the cautious choice.
- Numbered images (267): no source information. Options: treat each as its own group, or keep them out of evaluation.

Open points for the user: the gap size that separates two video "runs", the split proportions, and what to do with the 267 numbered images.
