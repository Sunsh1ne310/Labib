"""Evaluate trained models: YOLO alone vs YOLO + DINOv2 routing, on validation or test.

For each weights file: predict once (conf >= 0.01, up to 100 masks per image), cache the
detections and DINOv2's description of the routed ones (score in [0.25, 0.5)), then score:
  - "yolo": all detections as predicted
  - "yolo+dinov2:<policy>": reject (drop routed detections with best similarity < t, relabel the rest),
    relabel (change the class when the neighbours' vote share >= s), rescore (score x similarity),
    or relabel+rescore. The policy is chosen on VALIDATION (best mean mask mAP50-95 over the seeds)
    and then applied once to TEST.
Metrics: COCO mask mAP50-95, mAP50, per class, mIoU (src/eval/coco_eval.py).

Usage:
    python -m src.experiments.evaluate --split val  --weights runs/a/best.pt runs/b/best.pt --out val.json
    python -m src.experiments.evaluate --split test --weights ... --variant relabel@0.6 --out test.json \
        --submission Saadoun_predictions.json --submission-weights runs/a/best.pt
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.dataset import CLASS_NAMES, ROOT, load_split
from src.eval.coco_eval import build_gt, coco_scores, encode, miou, write_submission

CACHE = ROOT / "data" / "derived" / "experiments" / "pred_cache"
VARIANTS = ["reject@0.5", "reject@0.6", "reject@0.7", "reject@0.8", "relabel@0.6", "relabel@0.7",
            "rescore@1.0", "relabel+rescore@0.6/0.5", "relabel+rescore@0.6/1.0"]


def predict(weights: str, split: str, router) -> dict:
    """Detections of one model on one split, with DINOv2 descriptions of the routed ones (cached)."""
    from ultralytics import YOLO
    key = CACHE / f"{Path(weights).parent.parent.name}_{split}.pkl"
    if key.exists():
        return pickle.loads(key.read_bytes())
    model = YOLO(weights)
    dets, t_yolo, t_dino, n_routed = [], 0.0, 0.0, 0
    for img_id, path in enumerate(load_split(split), start=1):
        with Image.open(path) as im:
            im = im.convert("RGB")
        t0 = time.perf_counter()
        r = model.predict(im, conf=0.01, max_det=100, retina_masks=True, verbose=False, device=0)[0]
        t_yolo += time.perf_counter() - t0
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy() > 0.5
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        band = [k for k in range(len(conf)) if router.in_band(float(conf[k])) and masks[k].any()]
        t0 = time.perf_counter()
        desc = dict(zip(band, router.describe(im, masks[band]))) if band else {}
        t_dino += time.perf_counter() - t0
        n_routed += len(band)
        for k in range(len(conf)):
            if not masks[k].any():
                continue
            x0, y0, x1, y1 = xyxy[k]
            dets.append({"image_id": img_id, "category_id": int(cls[k]) + 1, "score": float(conf[k]),
                         "segmentation": encode(masks[k]), "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                         "router": desc.get(k)})
    n = len(load_split(split))
    out = {"weights": weights, "split": split, "dets": dets, "routed": n_routed,
           "ms_per_image_yolo": round(1000 * t_yolo / n, 2), "ms_per_image_dinov2": round(1000 * t_dino / n, 2)}
    CACHE.mkdir(parents=True, exist_ok=True)
    key.write_bytes(pickle.dumps(out))
    return out


def apply_router(dets: list[dict], variant: str | None) -> list[dict]:
    """variant: None (YOLO alone), 'reject@t', 'relabel@s', 'rescore@a', 'relabel+rescore@s/a'."""
    mode, _, arg = (variant or "").partition("@")
    vals = [float(v) for v in arg.split("/")] if arg else []
    out = []
    for d in dets:
        r = d.get("router")
        d = {k: v for k, v in d.items() if k != "router"}
        if r is not None and mode:
            if mode == "reject":
                if r["best_sim"] < vals[0]:
                    continue
                d["category_id"] = r["class"] + 1
            if mode in ("relabel", "relabel+rescore") and r["vote_share"] >= vals[0]:
                d["category_id"] = r["class"] + 1
            if mode in ("rescore", "relabel+rescore"):
                a = vals[-1]
                d["score"] = d["score"] * (1 - a + a * max(0.0, r["best_sim"]))
        out.append(d)
    return out


def score(gt, dets) -> dict:
    return coco_scores(gt, dets) | {"miou": miou(gt, dets, conf=0.5)}


def mean_std(values):
    a = np.array(values, float)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0, "n": len(a)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--variant", default=None, help="routing variant chosen on val (required for test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--submission", default=None)
    ap.add_argument("--submission-weights", default=None)
    ap.add_argument("--team", default="Saadoun")
    args = ap.parse_args()
    if args.split == "test" and args.variant is None:
        raise SystemExit("choose the routing variant on val first, then pass --variant for test")

    from src.agentic.router import Dino, Router, build_bank
    dino = Dino()
    router = Router(dino, build_bank(dino))
    gt = build_gt(args.split)
    grid = VARIANTS if args.variant is None else [args.variant]
    runs, preds = {}, {}
    for w in args.weights:
        p = predict(w, args.split, router)
        preds[w] = p
        res = {"yolo": score(gt, apply_router(p["dets"], None)), "routed_detections": p["routed"],
               "ms_per_image_yolo": p["ms_per_image_yolo"], "ms_per_image_dinov2": p["ms_per_image_dinov2"]}
        for t in grid:
            res[f"yolo+dinov2:{t}"] = score(gt, apply_router(p["dets"], t))
        runs[w] = res
        print(w, {k: v["mask_mAP50_95"] for k, v in res.items() if isinstance(v, dict)}, flush=True)

    variants = [k for k in next(iter(runs.values())) if k == "yolo" or k.startswith("yolo+dinov2:")]
    summary = {v: {"mask_mAP50_95": mean_std([runs[w][v]["mask_mAP50_95"] for w in runs]),
                   "mask_mAP50": mean_std([runs[w][v]["mask_mAP50"] for w in runs]),
                   "mIoU": mean_std([runs[w][v]["miou"]["mIoU_litter_classes"] for w in runs])} for v in variants}
    best = max(variants[1:], key=lambda v: summary[v]["mask_mAP50_95"]["mean"]) if len(variants) > 1 else None
    report = {"split": args.split, "summary": summary, "best_routing_variant": best, "runs": runs,
              "classes": CLASS_NAMES}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "best_routing_variant": best}, indent=1))

    if args.submission:
        w = args.submission_weights or args.weights[0]
        v = args.variant if args.variant and args.variant != "none" else None
        write_submission(gt, apply_router(preds[w]["dets"], v), Path(args.submission), args.team)
        print("wrote", args.submission)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
