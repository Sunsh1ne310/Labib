"""Instance-segmentation metrics used for every method in this project.

- Mask AP, COCO style: per class, greedy matching in descending score order,
  101-point interpolated precision, averaged over IoU 0.50:0.05:0.95 (``mAP``)
  and at IoU 0.50 (``mAP50``). Classes with no ground truth are left out of means.
- Class-agnostic recall: share of ground-truth objects covered by any prediction
  (class ignored) with mask IoU >= 0.5.
- At a score threshold: precision, recall and false positives per image, with a
  prediction counted correct only if class matches and mask IoU >= 0.5.
"""

from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU matrix (P, G) between boolean mask stacks (P, H, W) and (G, H, W)."""
    out = np.zeros((len(pred), len(gt)), dtype=np.float64)
    if len(pred) == 0 or len(gt) == 0:
        return out
    pred_area = pred.reshape(len(pred), -1).sum(axis=1)
    for g in range(len(gt)):
        inter = (pred & gt[g]).reshape(len(pred), -1).sum(axis=1)
        union = pred_area + gt[g].sum() - inter
        out[:, g] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return out


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """COCO 101-point AP for one class at one IoU threshold."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # envelope
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


class Evaluator:
    def __init__(self, num_classes: int, max_dets: int = 100):
        self.num_classes = num_classes
        self.max_dets = max_dets
        self.n_images = 0
        self.n_predictions = 0
        self.n_gt = np.zeros(num_classes, dtype=np.int64)
        self.scores: list[list[float]] = [[] for _ in range(num_classes)]
        self.tp: list[list[np.ndarray]] = [[] for _ in range(num_classes)]  # each (n_iou,) bool
        self.agnostic_hits = 0

    def add_image(self, pred_masks, pred_classes, pred_scores, gt_masks, gt_classes) -> None:
        pred_masks = np.asarray(pred_masks, dtype=bool)
        pred_classes = np.asarray(pred_classes, dtype=np.int64)
        pred_scores = np.asarray(pred_scores, dtype=np.float64)
        gt_masks = np.asarray(gt_masks, dtype=bool)
        gt_classes = np.asarray(gt_classes, dtype=np.int64)

        if len(pred_scores) > self.max_dets:
            keep = np.argsort(-pred_scores, kind="stable")[: self.max_dets]
            pred_masks, pred_classes, pred_scores = pred_masks[keep], pred_classes[keep], pred_scores[keep]

        self.n_images += 1
        self.n_predictions += len(pred_scores)
        for c in gt_classes:
            self.n_gt[c] += 1

        iou = mask_iou(pred_masks, gt_masks)
        if len(gt_classes) and len(pred_scores):
            self.agnostic_hits += int((iou.max(axis=0) >= 0.5).sum())

        for c in range(self.num_classes):
            p_idx = np.nonzero(pred_classes == c)[0]
            if len(p_idx) == 0:
                continue
            g_idx = np.nonzero(gt_classes == c)[0]
            p_idx = p_idx[np.argsort(-pred_scores[p_idx], kind="stable")]
            sub = iou[np.ix_(p_idx, g_idx)]
            flags = np.zeros((len(p_idx), len(IOU_THRESHOLDS)), dtype=bool)
            for t, thr in enumerate(IOU_THRESHOLDS):
                taken = np.zeros(len(g_idx), dtype=bool)
                for row in range(len(p_idx)):
                    if len(g_idx) == 0:
                        break
                    cand = np.where(taken, -1.0, sub[row])
                    best = int(np.argmax(cand))
                    if cand[best] >= thr:
                        taken[best] = True
                        flags[row, t] = True
            self.scores[c].extend(pred_scores[p_idx].tolist())
            self.tp[c].extend(flags)

    def summarize(self, score_thresholds=(0.3, 0.5, 0.7), class_names=None) -> dict:
        names = class_names or [str(c) for c in range(self.num_classes)]
        ap = np.full((self.num_classes, len(IOU_THRESHOLDS)), np.nan)
        for c in range(self.num_classes):
            scores = np.asarray(self.scores[c], dtype=np.float64)
            tp = np.asarray(self.tp[c], dtype=bool).reshape(len(scores), len(IOU_THRESHOLDS))
            for t in range(len(IOU_THRESHOLDS)):
                ap[c, t] = average_precision(scores, tp[:, t], int(self.n_gt[c]))

        has_gt = self.n_gt > 0
        total_gt = int(self.n_gt.sum())
        out = {
            "images": self.n_images,
            "gt_objects": total_gt,
            "predictions_per_image": round(self.n_predictions / max(1, self.n_images), 2),
            "mAP": _mean(ap[has_gt].mean(axis=1)) if has_gt.any() else float("nan"),
            "mAP50": _mean(ap[has_gt, 0]) if has_gt.any() else float("nan"),
            "class_agnostic_recall": round(self.agnostic_hits / total_gt, 4) if total_gt else float("nan"),
            "per_class": {
                names[c]: {"gt": int(self.n_gt[c]),
                           "AP": _round(np.nanmean(ap[c]) if has_gt[c] else np.nan),
                           "AP50": _round(ap[c, 0])}
                for c in range(self.num_classes)
            },
            "at_score_threshold": {},
        }
        all_scores = np.concatenate([np.asarray(s, dtype=np.float64) for s in self.scores]) \
            if self.n_predictions else np.zeros(0)
        all_tp50 = np.concatenate([np.asarray(t, dtype=bool).reshape(-1, len(IOU_THRESHOLDS))[:, 0]
                                   for t in self.tp]) if self.n_predictions else np.zeros(0, dtype=bool)
        for thr in score_thresholds:
            keep = all_scores >= thr
            n_tp = int(all_tp50[keep].sum())
            n_fp = int(keep.sum()) - n_tp
            out["at_score_threshold"][str(thr)] = {
                "precision": round(n_tp / keep.sum(), 4) if keep.sum() else float("nan"),
                "recall": round(n_tp / total_gt, 4) if total_gt else float("nan"),
                "false_positives_per_image": round(n_fp / max(1, self.n_images), 3),
            }
        return out


def _round(x: float) -> float:
    return float("nan") if np.isnan(x) else round(float(x), 4)


def _mean(values: np.ndarray) -> float:
    return _round(float(np.mean(values)))
