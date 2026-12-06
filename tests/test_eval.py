import numpy as np

from src.data.dataset import is_original, label_path, polygon_mask
from src.eval.metrics import Evaluator, average_precision, mask_iou


def box(x0, y0, x1, y1, size=20):
    m = np.zeros((size, size), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


# ------------------------------------------------------------------ dataset helpers

def test_dataset_helpers():
    from pathlib import Path
    p = Path("x/train/images/a_jpg.rf.abc_original.jpg")
    assert is_original(p) and not is_original(Path("x/train/images/a_jpg.rf.abc.jpg"))
    assert label_path(p) == Path("x/train/labels/a_jpg.rf.abc_original.txt")
    mask = polygon_mask(np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]), 40, 40)
    assert mask.shape == (40, 40) and mask[20, 20] and not mask[2, 2]
    assert 400 <= mask.sum() <= 484  # 20x20 square, edges included


# ------------------------------------------------------------------ metrics

def test_mask_iou():
    iou = mask_iou(np.stack([box(0, 0, 10, 10), box(0, 0, 10, 5)]), np.stack([box(0, 0, 10, 10)]))
    assert iou.shape == (2, 1) and iou[0, 0] == 1.0 and iou[1, 0] == 0.5
    assert mask_iou(np.zeros((0, 20, 20), bool), np.stack([box(0, 0, 5, 5)])).shape == (0, 1)


def test_average_precision_basics():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == 1.0
    assert average_precision(np.array([]), np.array([], dtype=bool), 3) == 0.0
    assert np.isnan(average_precision(np.array([0.5]), np.array([False]), 0))
    # one hit out of two ground truths: precision 1 up to recall 0.5 -> 51 of 101 points
    assert abs(average_precision(np.array([0.9]), np.array([True]), 2) - 51 / 101) < 1e-9
    # a false positive ranked first halves the precision
    assert abs(average_precision(np.array([0.9, 0.8]), np.array([False, True]), 1) - 0.5) < 1e-9


def test_evaluator_perfect_predictions():
    ev = Evaluator(num_classes=2)
    gt = np.stack([box(0, 0, 8, 8), box(10, 10, 18, 18)])
    ev.add_image(gt, [0, 1], [0.9, 0.8], gt, [0, 1])
    s = ev.summarize()
    assert s["mAP"] == 1.0 and s["mAP50"] == 1.0 and s["class_agnostic_recall"] == 1.0
    assert s["at_score_threshold"]["0.5"] == {"precision": 1.0, "recall": 1.0, "false_positives_per_image": 0.0}


def test_evaluator_wrong_class_and_duplicates():
    ev = Evaluator(num_classes=2)
    gt = np.stack([box(0, 0, 8, 8)])
    # right mask but wrong class, plus a duplicate of the right class
    preds = np.stack([box(0, 0, 8, 8), box(0, 0, 8, 8), box(0, 0, 8, 8)])
    ev.add_image(preds, [1, 0, 0], [0.95, 0.9, 0.6], gt, [0])
    s = ev.summarize()
    assert s["class_agnostic_recall"] == 1.0          # found, class ignored
    assert s["per_class"]["0"]["AP50"] == 1.0         # first class-0 prediction is the hit
    assert np.isnan(s["per_class"]["1"]["AP"])        # no ground truth for class 1: left out
    assert s["mAP50"] == 1.0
    at = s["at_score_threshold"]["0.5"]
    assert at["recall"] == 1.0 and at["false_positives_per_image"] == 2.0 and at["precision"] == round(1 / 3, 4)


def test_evaluator_iou_thresholds_and_misses():
    ev = Evaluator(num_classes=1)
    gt = np.stack([box(0, 0, 10, 10), box(10, 10, 20, 20)])
    # IoU 0.6 with the first object, second object missed
    ev.add_image(np.stack([box(0, 0, 10, 6)]), [0], [0.9], gt, [0, 0])
    ev.add_image(np.zeros((0, 20, 20), bool), [], [], np.zeros((0, 20, 20), bool), [])  # empty image
    s = ev.summarize()
    assert s["images"] == 2 and s["gt_objects"] == 2
    assert s["class_agnostic_recall"] == 0.5
    assert abs(s["mAP50"] - round(51 / 101, 4)) < 1e-9
    # hit at IoU 0.50, 0.55, 0.60 only -> 3 of 10 thresholds
    assert abs(s["mAP"] - round(0.3 * 51 / 101, 4)) < 1e-4


def test_evaluator_caps_detections():
    ev = Evaluator(num_classes=1, max_dets=2)
    gt = np.stack([box(0, 0, 8, 8)])
    preds = np.stack([box(12, 12, 16, 16), box(12, 0, 16, 4), box(0, 0, 8, 8)])
    ev.add_image(preds, [0, 0, 0], [0.9, 0.8, 0.1], gt, [0])  # the correct one is ranked third
    assert ev.summarize()["mAP50"] == 0.0
