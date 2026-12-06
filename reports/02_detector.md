# Phase 2 — Detector (and verifier)

Measured 2026-12-05. All numbers are on `base2_clean/val` (551 images, 1138 annotated objects). The test split has not been used.

## Training

| Setting | Value |
|---------|-------|
| Model | `yolo26n-seg.pt` (Ultralytics 8.4.227, COCO-pretrained) |
| Data | `base2_clean/train`: 7710 images (2938 originals + 4772 augmented), via `data/derived/yolo/base2_clean/` |
| Image size | 640 |
| Batch | 16 |
| Time limit | 1.0 h → 15 epochs completed (3613 s) |
| Workers | 2 (4 crashed: see below) |
| Seed | 0 |
| Other settings | Ultralytics defaults (optimizer auto, lr0 0.01, AMP on) |
| GPU | RTX 3050 Laptop, 6 GB; 3.8 GB used during training |

Command: `python -m src.detect.train --model yolo26n-seg.pt --hours 1.0 --epochs 100 --workers 2 --patience 20 --name main`.

A first attempt with 4 data workers crashed during validation with Windows error 1455 (paging file too small): the disk had about 2 GB free, so the paging file could not grow. With 2 workers the run completed.

## Validation scores per epoch (masks)

| Epoch | mAP50 | mAP50-95 |
|------:|------:|---------:|
| 1 | 0.529 | 0.351 |
| 5 | 0.588 | 0.396 |
| 10 | 0.798 | 0.572 |
| 14 | 0.831 | 0.623 |
| 15 | 0.830 | 0.625 |

Scores were still rising when the time limit stopped training. A longer run was not tried.

## Final validation results (best checkpoint)

| Class | Images | Instances | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
|-------|-------:|----------:|-------:|-------:|-----------:|--------------:|
| **all** | 551 | 1138 | 0.840 | 0.801 | **0.830** | **0.625** |
| Cardboard | 81 | 88 | 0.845 | 0.841 | 0.895 | 0.757 |
| Fabric | 63 | 130 | 0.670 | 0.631 | 0.671 | 0.430 |
| Glass | 86 | 91 | 0.951 | 0.978 | 0.997 | 0.825 |
| Metal | 95 | 103 | 0.957 | 0.903 | 0.943 | 0.745 |
| Other | 56 | 102 | 0.695 | 0.569 | 0.559 | 0.339 |
| Plastic | 335 | 559 | 0.872 | 0.914 | 0.926 | 0.712 |
| Wood | 56 | 65 | 0.889 | 0.769 | 0.818 | 0.568 |

Box results (all classes): P 0.837, R 0.793, mAP50 0.827, mAP50-95 0.680.

Speed reported by Ultralytics during validation: 0.4 ms preprocess, 4.0 ms inference, 5.4 ms postprocess per image.

The weakest classes are Other and Fabric. The audit found that the boundary between Other, Fabric and Plastic may be inconsistent in the annotations (`reports/01_dataset_audit.md`).

## Verifier: does re-checking uncertain detections help?

Method (the code, `src/verify/`, was removed on 2026-12-06 after this result): for each detection with confidence between 0.25 and 0.5, DINOv3 ViT-B/16 features are averaged inside its mask and compared with a bank of 150 annotated objects per class from original training images. The detection is kept if its best cosine similarity reaches a threshold, and takes the class of a similarity-weighted vote of its 10 nearest examples. Uncertain detections that duplicate a confident one were left out, and an uncertain detection counts as "real" only if it matches an annotation (mask IoU ≥ 0.5) that no confident detection had already found.

The validation images were split into two halves at random (seed 0). The threshold was chosen on half A (best F1 for "real"), then measured on half B.

| | Half A (tuning) | Half B (measure) |
|--|--:|--:|
| Uncertain detections | 106 | 84 |
| Of which real | 48 (45%) | 28 (33%) |
| Threshold | 0.773 | 0.773 |
| Kept by verifier | 100 | 69 |
| Of which real | 48 | 23 |
| Precision of kept | 0.48 | 0.33 |
| Real items recovered | 48 of 48 | 23 of 28 |
| Class correct among kept real items: detector / verifier | 38 / 33 | 16 / 18 |

**Result: the verifier does not help.** On half B the share of real items among those it keeps (0.33) equals the share among all uncertain detections (0.33): the similarity score does not separate real items from false ones at this setting. Class correction is not consistent either (worse on half A, slightly better on half B). The verifier is switched off in the mission; uncertain detections are left for human review.

Raw rows were in `data/derived/verifier/evaluation.json`, removed on 2026-12-06 with the verifier code.
