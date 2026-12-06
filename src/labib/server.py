"""Labib server: serves the phone app and the mission API.

Usage:
    python -m src.labib.server                 # with the Pi (configs/labib.json -> pi.host)
    python -m src.labib.server --no-pi         # replay only
    python -m src.labib.server --make-demo     # also (re)build the offline demo scan

Open the printed address on the phone (same Wi-Fi, or Tailscale on the phone).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import socket
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from src.labib.mission import Mission, StepError
from src.labib.path import ROOT, load_config
from src.labib.pi import NoPi, PiCamera, PiError

APP_DIR = ROOT / "app"
SCANS_DIR = ROOT / "data" / "derived" / "labib" / "scans"
WEIGHTS = ROOT / "data" / "derived" / "yolo" / "runs" / "baseline_bal_s0" / "weights" / "best.pt"
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("image/svg+xml", ".svg")


def _inside(base: Path, rel: str) -> Path | None:
    try:
        p = (base / rel).resolve()
        p.relative_to(base.resolve())
    except (ValueError, OSError):
        return None
    return p if p.is_file() else None


def build_server(mission: Mission, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    actions = {
        "/api/scan/start": lambda b: mission.start_scan(b.get("length_m"), b.get("width_m")),
        "/api/scan/stop": lambda b: mission.stop_scan(),
        "/api/scan/confirm": lambda b: mission.confirm(bool(b.get("ended"))),
        "/api/detect": lambda b: mission.confirm(True),
        "/api/plan": lambda b: mission.plan(),
        "/api/route/approve": lambda b: mission.approve(),
        "/api/robot/launch": lambda b: mission.launch(),
        "/api/replay": lambda b: mission.replay(b.get("scan_id")),
        "/api/reset": lambda b: mission.reset(),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: the phone polls every second
            pass

        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data):
            self._send(status, json.dumps(data).encode("utf-8"), "application/json")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/api/state":
                return self._json(200, mission.state())
            if path == "/api/scans":
                return self._json(200, mission.list_scans())
            if path.startswith("/scans/"):
                f = _inside(mission.scans_dir, path[len("/scans/"):])
                cache = True
            else:
                f = _inside(APP_DIR, "index.html" if path in ("/", "") else path.lstrip("/"))
                cache = False
            if f is None:
                return self._send(404, b"Not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            self._send(200, f.read_bytes(), ctype, cache)

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in actions:
                return self._json(404, {"error": "Unknown action."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                if not isinstance(body, dict):
                    body = {}
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "Bad request."})
            try:
                actions[path](body)
            except (StepError, ValueError, PiError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - never leave the phone without an answer
                return self._json(500, {"error": f"Something went wrong: {e}"})
            self._json(200, mission.state())

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def make_demo(cfg: dict, out: Path, seed: int = 0) -> dict:
    """Offline demo scan: a collage of base2_clean validation photos as the ground (SIMULATED walk)."""
    import random

    import cv2
    import numpy as np

    from src.data.dataset import load_split
    from src.labib.synth import make_scan

    images = load_split("val")
    random.Random(seed).shuffle(images)
    cols, rows, tile = 3, 6, 640
    ground = np.zeros((rows * tile, cols * tile, 3), np.uint8)
    from PIL import Image

    for i in range(rows * cols):
        # PIL, not cv2.imread: OpenCV cannot open the dataset's accented Windows path ("augmentée")
        with Image.open(images[i]) as im:
            rgb = np.asarray(im.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR))
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        r, c = divmod(i, cols)
        ground[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = img
    scan = make_scan(ground, out, 4.0, 2.0, cfg, drift_m=0.01, seed=seed)
    scan["note"] = ("SIMULATED demo scan: a collage of 18 base2_clean validation photos walked by a simulated "
                    "camera. Not a real capture.")
    (out / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    return scan


TAILSCALE = ("tailscale", r"C:\Program Files\Tailscale\tailscale.exe")


def funnel_url(run=subprocess.run) -> str | None:
    """Public https link if a Tailscale Funnel is on for port 443 of this machine, else None."""
    for exe in TAILSCALE:
        try:
            r = run([exe, "funnel", "status", "--json"], capture_output=True, text=True, timeout=5,
                    stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode != 0:
            return None
        try:
            status = json.loads(r.stdout or "{}")
        except json.JSONDecodeError:
            return None
        for hostport, on in (status.get("AllowFunnel") or {}).items():
            if on and hostport.endswith(":443"):
                return "https://" + hostport[: -len(":443")]
        return None
    return None


def _addresses(port: int) -> list[str]:
    out = [f"http://127.0.0.1:{port}"]
    public = funnel_url()
    if public:
        out.insert(0, f"{public}   (public link: anyone can open it)")
    for exe in TAILSCALE:
        try:
            r = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout.strip():
            out.append(f"http://{r.stdout.split()[0]}:{port}   (Tailscale: works from anywhere)")
            break
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        out.append(f"http://{s.getsockname()[0]}:{port}   (same Wi-Fi)")
        s.close()
    except OSError:
        pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-pi", action="store_true", help="replay only, do not contact the Pi")
    ap.add_argument("--make-demo", action="store_true", help="build the offline demo scan first")
    ap.add_argument("--weights", default=str(WEIGHTS))
    args = ap.parse_args()

    cfg = load_config()
    mission_cfg = json.loads((ROOT / "configs" / "mission.json").read_text(encoding="utf-8"))
    if args.make_demo:
        print("Building the demo scan ...", flush=True)
        make_demo(cfg, SCANS_DIR / "demo")

    def load_model():
        from ultralytics import YOLO
        return YOLO(args.weights)  # Ultralytics uses the GPU when one is available

    camera = NoPi() if args.no_pi else PiCamera(cfg)
    mission = Mission(cfg, mission_cfg, camera, load_model, SCANS_DIR)
    srv = build_server(mission, args.port)
    print("Labib is running. Open on the phone:")
    for a in _addresses(args.port):
        print("  " + a)
    print("Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
