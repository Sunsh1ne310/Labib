"""COCO-style evaluation of mask predictions (mask mAP50-95, mAP50, per class) and mIoU.

Ground truth comes from the dataset's YOLO polygons (base2_clean split lists). Category ids are
YOLO class id + 1 (1 Cardboard ... 7 Wood), image ids follow the sorted file list (1..N); every
image also carries its file name so a jury can match it to its own ground truth.

mIoU: per image, each pixel gets the class of the highest-scoring predicted mask covering it
(score >= miou_conf), else background; same for ground truth. IoU is accumulated over all images
per class; mIoU = mean over the 7 litter classes (background IoU reported separately).
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.data.dataset import CLASS_NAMES, load_objects, load_split, polygon_mask

CATEGORIES = [{"id": i + 1, "name": n, "supercategory": "litter"} for i, n in enumerate(CLASS_NAMES)]


def build_gt(split: str) -> dict:
    images, anns = [], []
    for img_id, path in enumerate(load_split(split), start=1):
        with Image.open(path) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": path.name, "width": w, "height": h})
        for obj in load_objects(path):
            pts = np.asarray(obj.points, dtype=np.float64) * [w, h]
            m = polygon_mask(np.asarray(obj.points), h, w)
            if not m.any():
                continue
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": obj.class_id + 1,
                         "segmentation": [pts.flatten().round(2).tolist()], "area": float(mask_utils.area(rle)),
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": CATEGORIES}


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def coco_scores(gt: dict, preds: list[dict]) -> dict:
    """preds: COCO results [{image_id, category_id, segmentation (RLE), score, bbox}]."""
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = json.loads(json.dumps(gt))
        cg.createIndex()
        if not preds:
            return {"mask_mAP50_95": 0.0, "mask_mAP50": 0.0, "per_class_mAP50_95": {}}
        cd = cg.loadRes(json.loads(json.dumps(preds)))
        ev = COCOeval(cg, cd, iouType="segm")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    per_class = {}
    for k, cat in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        per_class[CLASS_NAMES[cat - 1]] = round(float(p[p > -1].mean()), 4) if (p > -1).any() else None
    return {"mask_mAP50_95": round(float(ev.stats[0]), 4), "mask_mAP50": round(float(ev.stats[1]), 4),
            "per_class_mAP50_95": per_class}


def miou(gt: dict, preds: list[dict], conf: float = 0.5) -> dict:
    nc = len(CLASS_NAMES)
    inter, union = np.zeros(nc + 1), np.zeros(nc + 1)
    by_img = {}
    for p in preds:
        if p["score"] >= conf:
            by_img.setdefault(p["image_id"], []).append(p)
    gt_by_img = {}
    for a in gt["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a)
    for im in gt["images"]:
        h, w = im["height"], im["width"]
        g = np.zeros((h, w), np.int16)
        for a in gt_by_img.get(im["id"], []):
            rles = mask_utils.frPyObjects(a["segmentation"], h, w)
            g[mask_utils.decode(mask_utils.merge(rles)).astype(bool)] = a["category_id"]
        pr = np.zeros((h, w), np.int16)
        for p in sorted(by_img.get(im["id"], []), key=lambda p: p["score"]):  # highest score painted last
            pr[mask_utils.decode(p["segmentation"]).astype(bool)] = p["category_id"]
        for c in range(nc + 1):
            gc, pc = g == c, pr == c
            inter[c] += np.logical_and(gc, pc).sum()
            union[c] += np.logical_or(gc, pc).sum()
    iou = inter / np.maximum(union, 1)
    return {"mIoU_litter_classes": round(float(iou[1:].mean()), 4), "IoU_background": round(float(iou[0]), 4),
            "IoU_per_class": {CLASS_NAMES[c - 1]: round(float(iou[c]), 4) for c in range(1, nc + 1)},
            "conf": conf}


def write_submission(gt: dict, preds: list[dict], path: Path, team: str) -> None:
    """Standard COCO results file (what pycocotools COCO.loadRes reads): a list of detections, each with
    image_id, category_id, RLE mask, bbox and score. file_name is added to each detection so the jury can
    re-map our image ids onto theirs. A dataset-style copy (images, categories, annotations) is written next to
    it as <stem>_coco_dataset.json for reference."""
    fn = {im["id"]: im["file_name"] for im in gt["images"]}
    res = [{"image_id": p["image_id"], "file_name": fn[p["image_id"]], "category_id": p["category_id"],
            "segmentation": p["segmentation"], "bbox": p["bbox"], "score": p["score"]} for p in preds]
    path.write_text(json.dumps(res), encoding="utf-8")
    anns = [{"id": i + 1, **p, "area": float(mask_utils.area(p["segmentation"])), "iscrowd": 0}
            for i, p in enumerate(preds)]
    path.with_name(path.stem + "_coco_dataset.json").write_text(
        json.dumps({"info": {"description": f"{team} predictions, TUN-MED-MAR-UAV-LITTER test"},
                    "images": gt["images"], "categories": gt["categories"], "annotations": anns}), encoding="utf-8")
