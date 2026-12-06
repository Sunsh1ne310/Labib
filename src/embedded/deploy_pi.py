"""Run the embedded benchmark on the Raspberry Pi from the laptop, in one command.

Steps: create ~/bench-venv on the Pi (onnxruntime, numpy, pillow, psutil) if missing, copy the
ONNX models, the benchmark script and N validation images, run src/embedded/bench_onnx.py for
each model, and copy the JSON reports back to data/derived/export/bench_pi_<model>.json.

Usage:
    python -m src.embedded.deploy_pi --models best.onnx best_int8.onnx [--n 200] [--threads 4] [--watts 6.2]
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

from src.data.dataset import ROOT, load_split
from src.labib.path import load_config

EXPORT = ROOT / "data" / "derived" / "export"
REMOTE = "bench"


def ssh(host: str, cmd: str, timeout: int = 1800) -> str:
    r = subprocess.run(["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                       capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"ssh failed ({r.returncode}): {cmd}\n{r.stderr[-2000:]}")
    return r.stdout


def scp(host: str, srcs: list[str], dst: str) -> None:
    r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *srcs, dst], capture_output=True, text=True,
                       timeout=1800, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"scp failed: {r.stderr[-1000:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--images", type=int, default=100, help="validation images copied to the Pi")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--watts", type=float, default=None)
    args = ap.parse_args()
    host = load_config()["pi"]["host"]

    print(ssh(host, "uname -m; cat /proc/device-tree/model; echo; vcgencmd measure_temp", 30))
    ssh(host, f"mkdir -p ~/{REMOTE}/imgs && (test -x ~/bench-venv/bin/python || "
              "(python3 -m venv ~/bench-venv && ~/bench-venv/bin/pip install -q onnxruntime numpy pillow psutil))")
    print(ssh(host, "~/bench-venv/bin/python -c 'import onnxruntime as o; print(\"onnxruntime\", o.__version__)'", 60))

    imgs = load_split("val")
    random.Random(0).shuffle(imgs)
    with tempfile.TemporaryDirectory() as tmp:          # plain ASCII copies (the dataset path has accents)
        local = []
        for i, p in enumerate(imgs[: args.images]):
            q = Path(tmp) / f"img{i:03d}.jpg"
            q.write_bytes(p.read_bytes())
            local.append(str(q))
        scp(host, local, f"{host}:{REMOTE}/imgs/")
    scp(host, [str(ROOT / "src" / "embedded" / "bench_onnx.py"), *args.models], f"{host}:{REMOTE}/")

    EXPORT.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        name = Path(m).name
        watts = f" --watts {args.watts}" if args.watts else ""
        out = ssh(host, f"cd ~/{REMOTE} && ~/bench-venv/bin/python bench_onnx.py --model {name} --images imgs "
                        f"--n {args.n} --threads {args.threads} --out {Path(name).stem}.json{watts}")
        rep = json.loads(out[out.index("{"):])
        dst = EXPORT / f"bench_pi_{Path(name).stem}.json"
        dst.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(name, "fps", rep["fps_end_to_end"], "p50", rep["latency_end_to_end_ms"]["p50"],
              "p95", rep["latency_end_to_end_ms"]["p95"], "ram", rep["ram_process_peak_mb"], "->", dst.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
