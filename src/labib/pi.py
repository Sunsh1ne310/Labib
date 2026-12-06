"""Control the Raspberry Pi camera over SSH (key login) and pull the frames.

Only rpicam-still options confirmed by `rpicam-still --help` on the Pi (rpicam-apps v1.15.0)
are used: -n, --width, --height, -q, -t, --timelapse, -o with a %04d counter.
(--immediate is NOT used: measured on the Pi, it takes one photo and exits, ignoring --timelapse.)
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path


class PiError(RuntimeError):
    pass


SCAN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class PiCamera:
    def __init__(self, cfg: dict, run=subprocess.run):
        self.cfg = cfg["pi"]
        self.interval_ms = int(round(cfg["path"]["capture_interval_s"] * 1000))
        self.run = run

    # ---------------------------------------------------------------- helpers
    def _ssh(self, remote: str, timeout: float = 15):
        # -n / stdin=DEVNULL: never read local input; -T: never open an interactive session.
        # Without these, a launch from the VS Code terminal kept the connection open until the timeout.
        cmd = ["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.cfg["host"], remote]
        try:
            return self.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, OSError) as e:
            raise PiError("Camera not reachable — is the Pi on and connected?") from e

    def _dir(self, scan_id: str) -> str:
        if not SCAN_ID.match(scan_id):
            raise ValueError("bad scan id")
        return f"{self.cfg['remote_dir']}/{scan_id}"

    # ---------------------------------------------------------------- API
    def check(self) -> str | None:
        try:
            r = self._ssh("rpicam-hello --list-cameras")
        except PiError as e:
            return str(e)
        if r.returncode == 255:
            return "Camera not reachable — is the Pi on and connected?"
        if "Available cameras" not in (r.stdout or "") + (r.stderr or ""):
            return "No camera detected on the Pi."
        return None

    def start(self, scan_id: str, seconds: float) -> tuple[float, float]:
        """Start the timelapse. Once the first photo exists, returns (its Pi time, Pi time now)."""
        d = self._dir(scan_id)
        p = self.cfg
        launch = (f"rpicam-still -n --width {p['width']} --height {p['height']} -q {p['quality']} "
                  f"-t {int(round(seconds * 1000))} --timelapse {self.interval_ms} -o ~/{d}/f%04d.jpg")
        # stdin, stdout and stderr all detached: otherwise SSH waits for the whole capture to end
        try:
            # setsid -f: the camera runs in its own session on the Pi, independent of this SSH connection
            r = self._ssh(f"mkdir -p ~/{d} && setsid -f nohup {launch} > /dev/null 2>&1 < /dev/null")
            if r.returncode != 0:
                raise PiError("Camera not reachable — is the Pi on and connected?")
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                pi_now, frames = self._listing(scan_id)
                if frames:
                    return frames[0][1], pi_now
                time.sleep(0.5)
            raise PiError("Camera busy or not starting.")
        except PiError:
            try:  # never leave a camera running that nobody collects from
                self.stop(scan_id)
            except PiError:
                pass
            raise

    def stop(self, scan_id: str) -> None:
        # "[r]picam" matches the camera process but not this SSH shell's own command line
        self._ssh(f"pkill -f '[r]picam-still.*{self._dir(scan_id)}/f' || true")

    def _listing(self, scan_id: str) -> tuple[float | None, list[tuple[str, float]]]:
        """Pi clock now + photos (name, Pi time), read in ONE SSH call so both share a moment."""
        r = self._ssh(f"date +%s.%N; find ~/{self._dir(scan_id)} -name 'f*.jpg' -printf '%f %T@\\n'")
        pi_now, out = None, []
        for line in (r.stdout or "").splitlines():
            parts = line.split()
            try:
                if len(parts) == 1 and pi_now is None:
                    pi_now = float(parts[0])
                elif len(parts) == 2:
                    out.append((parts[0], float(parts[1])))
            except ValueError:
                pass
        return pi_now, sorted(out)

    def list_frames(self, scan_id: str) -> list[tuple[str, float]]:
        return self._listing(scan_id)[1]

    def fetch(self, scan_id: str, names: list[str], local_dir: Path) -> None:
        if not names:
            return
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        d = self._dir(scan_id)
        for i in range(0, len(names), 40):
            srcs = [f"{self.cfg['host']}:{d}/{n}" for n in names[i:i + 40]]
            r = self.run(["scp", "-q", "-o", "BatchMode=yes", *srcs, str(local_dir)],
                         capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                raise PiError("Could not copy photos from the Pi.")


class NoPi:
    """Camera stub for replay-only mode."""

    def check(self) -> str | None:
        return "Pi disabled (replay only)."

    def start(self, scan_id, seconds):
        raise PiError("Pi disabled (replay only).")

    def stop(self, scan_id):
        pass

    def list_frames(self, scan_id):
        return []

    def fetch(self, scan_id, names, local_dir):
        pass
