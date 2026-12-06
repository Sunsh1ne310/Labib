"""Phase 1 follow-up: compare the two dataset copies and group images by source frame.

Reads the CSVs written by src.data.audit for base1 (non-augmented) and base2
(augmented), plus label files. Writes data/derived/audit/cross.json.

Usage: python scripts/audit_cross.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "TUN-MED-MAR-UAV-LITTER"
BASE1 = RAW / "base non augmentée" / "base1"
BASE2 = RAW / "base augmentée" / "base2"
AUDIT = ROOT / "data" / "derived" / "audit"

SOURCE_PATTERNS = [
    ("video_frame", re.compile(r"^frame_(\d+)_patch_(\d+)_(\d+)")),
    ("dji_photo", re.compile(r"^renamed_DJI_(\d+)_tile_(\d+)_(\d+)")),
    ("numbered", re.compile(r"^(\d+)(?:_jpg)?(?:$|\.|_original)")),
]


def load(name: str) -> list[dict]:
    with open(AUDIT / name / "images.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def source_of(stem: str):
    """Return (kind, source id, x, y) parsed from the file name, or (other, stem, None, None)."""
    for kind, pattern in SOURCE_PATTERNS:
        m = pattern.match(stem)
        if m:
            g = m.groups()
            if len(g) == 3:
                return kind, f"{kind}:{g[0]}", int(g[1]), int(g[2])
            return kind, f"{kind}:{g[0]}", None, None
    return "other", f"other:{stem}", None, None


def main() -> int:
    b1, b2 = load("base1"), load("base2")
    out: dict = {}

    # ---------------------------------------------------- A. base2 against base1 (md5)
    md5_b1: dict[str, set[str]] = defaultdict(set)
    for r in b1:
        md5_b1[r["md5"]].add(r["split"])

    def sets(rows, split):
        return {r["md5"] for r in rows if r["split"] == split}

    out["val_identical_in_both_copies"] = sets(b1, "val") == sets(b2, "val")
    out["test_identical_in_both_copies"] = sets(b1, "test") == sets(b2, "test")

    b2_train = [r for r in b2 if r["split"] == "train"]
    origin = Counter()
    for r in b2_train:
        is_orig = Path(r["path"]).stem.endswith("_original")
        where = "+".join(sorted(md5_b1.get(r["md5"], {"not in base1"})))
        origin[f"{'named _original' if is_orig else 'not named _original'} | bytes match base1 {where}"] += 1
    out["base2_train_files_by_origin"] = dict(origin)

    b2_train_md5 = {r["md5"] for r in b2_train}
    for split in ("val", "test"):
        own = sets(b2, split)
        out[f"base2_{split}_images_with_identical_copy_in_base2_train"] = f"{len(own & b2_train_md5)} of {len(own)}"
    out["base1_train_images_with_identical_copy_in_base2_train"] = (
        f"{len(sets(b1, 'train') & b2_train_md5)} of {len(sets(b1, 'train'))}")

    # augmented (non _original) base2 train files whose base name belongs to a val/test image
    base_split_b1: dict[str, set[str]] = defaultdict(set)
    for r in b1:
        base_split_b1[Path(r["path"]).stem].add(r["split"])  # full Roboflow stem incl. hash
    name_split_b1: dict[str, set[str]] = defaultdict(set)
    for r in b1:
        name_split_b1[re.split(r"\.rf\.", Path(r["path"]).stem)[0]].add(r["split"])
    aug = Counter()
    for r in b2_train:
        stem = Path(r["path"]).stem
        if stem.endswith("_original"):
            continue
        base = re.split(r"\.rf\.", stem)[0]
        aug["+".join(sorted(name_split_b1.get(base, {"no base1 image with this name"})))] += 1
    out["base2_train_augmented_files_by_split_of_same_named_base1_image"] = dict(aug)

    # orphan labels in base2/train: do they match base1 train labels?
    b2_lab = {p.name for p in (BASE2 / "train" / "labels").glob("*.txt")}
    b2_img = {Path(r["path"]).stem + ".txt" for r in b2_train}
    orphans = b2_lab - b2_img
    b1_lab = {s: {p.name for p in (BASE1 / s / "labels").glob("*.txt")} for s in ("train", "valid", "test")}
    out["base2_train_orphan_labels"] = {
        "count": len(orphans),
        "same_name_as_base1_train_label": len(orphans & b1_lab["train"]),
        "same_name_as_base1_valid_label": len(orphans & b1_lab["valid"]),
        "same_name_as_base1_test_label": len(orphans & b1_lab["test"]),
    }

    # label content: base1 X.txt vs base2 X_original.txt (README: "normalised" vs "not normalised")
    same = diff = missing = 0
    example = None
    for split, names in b1_lab.items():
        for name in names:
            p2 = BASE2 / "train" / "labels" / (name[:-4] + "_original.txt")
            if not p2.exists():
                missing += 1
                continue
            t1 = (BASE1 / split / "labels" / name).read_text(encoding="utf-8").split()
            t2 = p2.read_text(encoding="utf-8").split()
            if t1 == t2:
                same += 1
            else:
                diff += 1
                if example is None:
                    example = {"file": name, "base1_first_tokens": t1[:9], "base2_original_first_tokens": t2[:9],
                               "n_tokens": [len(t1), len(t2)]}
    out["labels_base1_vs_base2_original"] = {"identical": same, "different": diff,
                                             "no_original_counterpart": missing, "first_difference": example}

    # ---------------------------------------------------- B. source frames in base1
    by_source: dict[str, list[dict]] = defaultdict(list)
    kinds = Counter()
    offsets: dict[str, dict[str, set]] = defaultdict(lambda: {"x": set(), "y": set()})
    for r in b1:
        kind, src, x, y = source_of(Path(r["path"]).stem)
        r["_kind"], r["_src"] = kind, src
        kinds[f"{kind} | {r['split']}"] += 1
        by_source[src].append(r)
        if x is not None:
            offsets[kind]["x"].add(x)
            offsets[kind]["y"].add(y)
    out["base1_images_by_name_kind_and_split"] = dict(sorted(kinds.items()))
    out["patch_offsets_in_file_names"] = {k: {"x": sorted(v["x"]), "y": sorted(v["y"])} for k, v in offsets.items()}

    src_stats = {}
    for kind in ("video_frame", "dji_photo", "numbered", "other"):
        groups = {s: g for s, g in by_source.items() if s.startswith(kind + ":")}
        if not groups:
            continue
        multi = {s: g for s, g in groups.items() if len({r["split"] for r in g}) > 1}
        per_split = {}
        for split in ("train", "val", "test"):
            imgs = [r for g in groups.values() for r in g if r["split"] == split]
            shared = [r for r in imgs if len({q["split"] for q in by_source[r["_src"]]}) > 1]
            in_train = [r for r in imgs if any(q["split"] == "train" for q in by_source[r["_src"]])]
            per_split[split] = {"images": len(imgs), "images_whose_source_is_also_in_another_split": len(shared),
                                "images_whose_source_is_also_in_train": len(in_train) if split != "train" else None,
                                "distinct_sources": len({r["_src"] for r in imgs})}
        sizes = sorted(len(g) for g in groups.values())
        src_stats[kind] = {
            "distinct_sources": len(groups),
            "sources_spanning_more_than_one_split": len(multi),
            "images_per_source": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
            "per_split": per_split,
        }
    out["base1_sources"] = src_stats

    # gaps between consecutive video frame numbers
    frames = sorted({int(s.split(":")[1]) for s in by_source if s.startswith("video_frame:")})
    gaps = Counter(b - a for a, b in zip(frames, frames[1:]))
    out["video_frame_numbers"] = {"count": len(frames), "min": frames[0] if frames else None,
                                  "max": frames[-1] if frames else None,
                                  "most_common_gaps": dict(gaps.most_common(8))}

    # same name (before .rf.) in more than one base1 split
    shared_names = {b: sorted(s) for b, s in name_split_b1.items() if len(s) > 1}
    out["base1_same_file_name_in_several_splits"] = {"count": len(shared_names),
                                                     "examples": dict(list(shared_names.items())[:5])}

    (AUDIT / "cross.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
