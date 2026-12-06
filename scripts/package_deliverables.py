"""Pack the challenge deliverables into one zip (cahier des charges, section 7).

Contents: model (.pt and .onnx, INT8 .onnx), code, parameters + versions + seeds, report PDF,
agent workflow schema, per-seed test results, Pareto figure, test predictions (COCO JSON).
Missing items are listed in MANIFEST.txt instead of being silently skipped.

Usage: python scripts/package_deliverables.py --weights data/derived/yolo/runs/<run>/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.report.build_report import workflow_svg  # noqa: E402

EXP = ROOT / "data" / "derived" / "experiments"
EXPORT = ROOT / "data" / "derived" / "export"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True, help="best.pt of the submitted model")
    ap.add_argument("--out", default=str(ROOT / "deliverables" / "Saadoun_deliverables.zip"))
    args = ap.parse_args()
    w = Path(args.weights).resolve()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    items = {
        f"model/{w.parent.parent.name}.pt": w,
        f"model/{w.parent.parent.name}.onnx": w.with_suffix(".onnx"),
        f"model/{w.parent.parent.name}_int8.onnx": w.with_name(w.stem + "_int8.onnx"),
        "Saadoun_predictions.json": ROOT / "deliverables" / "Saadoun_predictions.json",
        "Saadoun_predictions_coco_dataset.json": ROOT / "deliverables" / "Saadoun_predictions_coco_dataset.json",
        "report/Saadoun_report.pdf": ROOT / "reports" / "Saadoun_report.pdf",
        "results/test_seeds.json": EXP / "test_seeds.json",
        "results/val_seeds.json": EXP / "val_seeds.json",
        "results/experiment_log.jsonl": EXP / "log.jsonl",
        "results/balancing_stats.json": ROOT / "data" / "derived" / "splits" / "base2_bal" / "stats.json",
        "results/pareto.png": ROOT / "reports" / "figures" / "pareto.png",
        "results/tables.md": ROOT / "reports" / "tables.md",
    }
    items |= {f"results/embedded/{p.name}": p for p in EXPORT.glob("*.json")}
    code = [p for d in ("src", "configs", "scripts", "tests", "app") for p in (ROOT / d).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts]
    code += [ROOT / n for n in ("README.md", "CLAUDE.md", "pyproject.toml", "start_labib.ps1") if (ROOT / n).exists()]

    log = [json.loads(l) for l in (EXP / "log.jsonl").read_text(encoding="utf-8").splitlines()] if (EXP / "log.jsonl").exists() else []
    params = {"queues": [e for e in log if e["event"] == "queue"],
              "runs": [e for e in log if e["event"] == "end"],
              "submitted_model": str(w.relative_to(ROOT))}
    missing = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, src in items.items():
            if src.exists():
                z.write(src, arc)
            else:
                missing.append(arc)
        for p in code:
            z.write(p, "code/" + str(p.relative_to(ROOT)).replace("\\", "/"))
        z.writestr("parameters_versions_seeds.json", json.dumps(params, indent=2))
        z.writestr("agent_workflow.svg", workflow_svg(standalone=True))
        z.writestr("MANIFEST.txt", "Missing at packing time:\n" + ("\n".join(missing) if missing else "nothing") + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); missing: {missing or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
