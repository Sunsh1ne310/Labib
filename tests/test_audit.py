import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.audit import base_name, label_path_for, name_pattern, near_duplicates, run_audit, split_of
from src.data.yolo import parse_label_text, polygon_area


# ------------------------------------------------------------------ yolo

def test_parse_valid_polygon():
    objs, issues = parse_label_text("2 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
    assert issues == []
    assert len(objs) == 1 and objs[0].class_id == 2 and objs[0].points.shape == (4, 2)
    assert abs(polygon_area(objs[0].points) - 0.16) < 1e-12


def test_parse_reports_each_issue_kind():
    text = "\n".join([
        "x 0.1 0.1 0.2 0.2 0.3 0.3",          # bad class id
        "1.5 0.1 0.1 0.2 0.2 0.3 0.1",        # non-integer class id
        "0 0.1 abc 0.2 0.2 0.3 0.1",          # non numeric
        "0 0.5 0.5 0.2 0.2",                  # bbox format
        "0 0.1 0.1 0.2 0.2 0.3 0.1 0.4",      # odd count
        "0 0.1 0.1",                          # too few points
        "0 0.1 0.1 1.2 0.1 0.5 0.5",          # out of range (kept)
        "0 0.1 0.1 0.2 0.2 0.3 0.3",          # zero area (kept)
        "3 0.1 0.1 0.5 0.1 0.5 0.5",
        "3 0.1 0.1 0.5 0.1 0.5 0.5",          # duplicate (kept)
        "",
    ])
    objs, issues = parse_label_text(text)
    kinds = sorted(i.kind for i in issues)
    assert kinds == sorted([
        "bad_class_id", "bad_class_id", "non_numeric", "bbox_format_line", "odd_coordinate_count",
        "too_few_points", "out_of_range", "zero_area", "duplicate_line",
    ])
    assert len(objs) == 4


def test_empty_label_text():
    assert parse_label_text("") == ([], [])


# ------------------------------------------------------------------ helpers

def test_path_helpers():
    assert split_of(Path("images/train/a.jpg")) == "train"
    assert split_of(Path("valid/images/a.jpg")) == "val"
    assert split_of(Path("a.jpg")) == "unknown"
    assert label_path_for(Path("images/val/a.jpg")) == Path("labels/val/a.txt")
    assert label_path_for(Path("test/images/a.b.png")) == Path("test/labels/a.b.txt")
    assert base_name("DJI_0012_jpg.rf.0a1b2c") == "DJI_0012_jpg"
    assert base_name("plain") == "plain"
    assert name_pattern("DJI_0012_jpg.rf.0123456789abcdef0123") == "DJI_#_jpg.rf.<hex>"


def test_near_duplicates_pairs():
    hashes = np.array([0b0000, 0b0001, 0b1111_1111, 0b0000], dtype=np.uint64)
    assert sorted(near_duplicates(hashes, 1, chunk=2)) == [(0, 1, 1), (0, 3, 0), (1, 3, 1)]


# ------------------------------------------------------------------ end to end

def _image(path: Path, seed: int, size=(320, 240)) -> None:
    rng = np.random.default_rng(seed)
    # low-resolution noise upscaled: gives each image a distinct, stable dHash
    small = rng.integers(0, 255, size=(12, 16, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(small).resize(size, Image.Resampling.BICUBIC).save(path, quality=95)


def _label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


SQUARE = "0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75"


def test_run_audit_on_synthetic_dataset(tmp_path):
    root, out = tmp_path / "ds", tmp_path / "out"
    _image(root / "images/train/a.jpg", 1)
    _image(root / "images/train/b.jpg", 2)
    _image(root / "images/train/c.jpg", 3)            # no label file
    _image(root / "images/val/d.jpg", 4)
    _image(root / "images/test/e.jpg", 5)
    (root / "images/val/a_copy.jpg").write_bytes((root / "images/train/a.jpg").read_bytes())  # leak

    _label(root / "labels/train/a.txt", f"0 {SQUARE}\n1 {SQUARE}\n")
    _label(root / "labels/train/b.txt", f"1 {SQUARE}\n0 0.5 0.5 0.1 0.1\n")   # second line is bbox format
    _label(root / "labels/val/d.txt", "")                                      # empty
    _label(root / "labels/val/a_copy.txt", f"0 {SQUARE}\n")
    _label(root / "labels/test/e.txt", f"6 {SQUARE}\n")
    _label(root / "labels/test/orphan.txt", f"0 {SQUARE}\n")
    (root / "data.yaml").write_text("names: [a, b]\n", encoding="utf-8")

    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    summary = run_audit(root, out, renders_per_split=1, crops_per_class=4)
    after = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert before == after, "the audit must not touch the dataset"

    assert summary["n_images"] == 6 and summary["n_label_files"] == 6
    tr, va, te = (summary["splits"][s] for s in ("train", "val", "test"))
    assert (tr["images"], va["images"], te["images"]) == (3, 2, 1)
    assert tr["missing_label_file"] == 1 and va["empty_label_file"] == 1
    assert tr["objects"] == 3 and tr["label_issues"] == {"bbox_format_line": 1}
    assert tr["resolutions"] == {"320x240": 3}
    assert summary["orphan_label_files"]["count"] == 1
    assert summary["class_ids_found"] == [0, 1, 6]
    assert summary["classes"]["0"]["instances"] == {"train": 1, "val": 1, "test": 0}
    # square of half the image: 160 x 120 px
    assert summary["classes"]["6"]["sqrt_area_px"]["p50"] == round((160 * 120) ** 0.5, 1)
    assert summary["exact_duplicates"]["groups_across_splits"] == 1
    assert summary["near_duplicates"]["pairs_by_split_pair"] == {"train-val": 1}
    assert any(f["path"] == "data.yaml" and "names" in f["text"] for f in summary["other_files"])

    for name in ("summary.json", "summary.md", "images.csv", "objects.csv",
                 "renders/sample_train_00.jpg", "renders/class_0_crops.jpg",
                 "renders/cross_split_near_duplicates.jpg"):
        assert (out / name).exists(), name
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["n_images"] == 6
