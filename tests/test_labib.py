import math

import pytest

from src.labib.path import Pose, ZigzagPath, load_config


# ------------------------------------------------------------------ path

def test_path_lanes_and_timeline():
    p = ZigzagPath(10.0, 2.0, 0.7, 0.25, 3.0)
    assert p.n_lanes == 3                      # ceil(2.0/0.7)
    assert p.lane_seconds == 40.0
    assert p.total_seconds == 3 * 40 + 2 * 3
    assert p.pose(0) == Pose(0.0, 0.0, 0, 1)
    assert p.pose(20).x == 5.0 and p.pose(20).lane == 0
    q = p.pose(41.5)                           # mid-turn
    assert q.lane is None and abs(q.x - 10.0) < 1e-9 and abs(q.y - 0.35) < 1e-9
    r = p.pose(43 + 10)                        # lane 1, 10 s in, walking back
    assert r.lane == 1 and r.direction == -1 and abs(r.x - 7.5) < 1e-9 and abs(r.y - 0.7) < 1e-9
    assert p.pose(10_000) == p.pose(p.total_seconds)


def test_path_single_lane():
    p = ZigzagPath(5.0, 0.3, 0.7, 0.25, 3.0)
    assert p.n_lanes == 1 and p.total_seconds == 20.0


def test_path_rejects_bad_values():
    for args in [(0, 2), (-1, 2), (5, 0)]:
        with pytest.raises(ValueError):
            ZigzagPath(*args, 0.7, 0.25, 3.0)


def test_config_loads():
    cfg = load_config()
    assert cfg["pi"]["width"] == 1640 and cfg["path"]["lane_spacing_m"] == 0.7


# ------------------------------------------------------------------ synthetic scan

def _texture(h=2000, w=3000, seed=0):
    import cv2
    import numpy as np
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0, 255, (h, w, 3)).astype(np.float32)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 3) * 4 - 384, 0, 255).astype(np.uint8)


def _small_cfg():
    cfg = load_config()
    cfg["pi"]["width"], cfg["pi"]["height"] = 328, 246   # keep tests fast
    return cfg


def test_synth_scan_shapes(tmp_path):
    from src.labib.synth import make_scan
    cfg = _small_cfg()
    scan = make_scan(_texture(), tmp_path, 3.0, 1.0, cfg)
    path = ZigzagPath(3.0, 1.0, **{k: cfg["path"][k] for k in ("lane_spacing_m", "speed_m_s", "turn_seconds")})
    n = math.floor(path.total_seconds / cfg["path"]["capture_interval_s"]) + 1
    frames = sorted((tmp_path / "frames").glob("f*.jpg"))
    assert len(frames) == len(scan["times"]) == len(scan["true_xy"]) == n
    import cv2
    assert cv2.imread(str(frames[0])).shape == (246, 328, 3)


# ------------------------------------------------------------------ registration

def _load_scan(tmp_path, drift_m=0.0, seed=0, length=3.0, width=1.0):
    import cv2
    from src.labib.register import normalize
    from src.labib.synth import make_scan, path_from_cfg
    cfg = _small_cfg()
    scan = make_scan(_texture(seed=seed), tmp_path, length, width, cfg, drift_m=drift_m, seed=seed)
    path = path_from_cfg(length, width, cfg)
    frames = [normalize(cv2.imread(str(p)), path.pose(t).direction)
              for p, t in zip(sorted((tmp_path / "frames").glob("f*.jpg")), scan["times"])]
    return cfg, scan, path, frames


def test_measure_step_recovers_shift(tmp_path):
    from src.labib.register import measure_step
    cfg, scan, path, frames = _load_scan(tmp_path)
    checked = 0
    for k in range(1, len(frames)):
        a, b = path.pose(scan["times"][k - 1]), path.pose(scan["times"][k])
        if a.lane is None or b.lane is None or a.lane != b.lane:
            continue
        d_along, d_across, resp = measure_step(frames[k - 1], frames[k], cfg)
        true_along = scan["true_xy"][k][0] - scan["true_xy"][k - 1][0]
        true_across = scan["true_xy"][k][1] - scan["true_xy"][k - 1][1]
        assert abs(d_along - true_along) < 0.03 and abs(d_across - true_across) < 0.03
        assert resp >= cfg["registration"]["min_response"]
        checked += 1
    assert checked >= 10


def _lane_errors(placed, scan, path):
    import numpy as np
    fused, rules = [], []
    for p, t, (tx, ty) in zip(placed, scan["times"], scan["true_xy"]):
        if p["source"] == "turn":
            continue
        r = path.pose(t)
        fused.append(np.hypot(p["x"] - tx, p["y"] - ty))
        rules.append(np.hypot(r.x - tx, r.y - ty))
    return float(np.mean(fused)), float(np.mean(rules))


def test_fuse_corrects_drift(tmp_path):
    from src.labib.register import place_frames
    cfg, scan, path, frames = _load_scan(tmp_path, drift_m=0.02, seed=1)
    placed = place_frames(frames, scan["times"], path, cfg)
    fused_err, rules_err = _lane_errors(placed, scan, path)
    assert fused_err < 0.5 * rules_err
    lane_frames = [p for p in placed if p["source"] != "turn"]
    assert sum(p["source"] == "match" for p in lane_frames) >= 0.5 * len(lane_frames)


def test_pixel_to_scene():
    from src.labib.detect import pixel_to_scene
    cfg = load_config()
    fw, fh = cfg["footprint"]["footprint_w_m"], cfg["footprint"]["footprint_h_m"]
    place = {"x": 2.0, "y": 0.7}
    assert pixel_to_scene(320, 240, 640, 480, place, cfg) == pytest.approx((2.0, 0.7))
    assert pixel_to_scene(640, 0, 640, 480, place, cfg) == pytest.approx((2.0 + fh / 2, 0.7 + fw / 2))


def _det(i, cls, x, y, conf, status="confirmed"):
    return {"id": i, "class": cls, "x": x, "y": y, "conf": conf, "status": status}


def test_merge_duplicates():
    from src.labib.detect import merge_duplicates
    out = merge_duplicates([_det(0, "Plastic", 1.0, 1.0, 0.6), _det(1, "Plastic", 1.1, 1.0, 0.9)], 0.2)
    assert out[0]["status"] == "duplicate" and out[0]["same_as"] == 1 and out[1]["status"] == "confirmed"
    out = merge_duplicates([_det(0, "Plastic", 1.0, 1.0, 0.6), _det(1, "Metal", 1.1, 1.0, 0.9)], 0.2)
    assert [d["status"] for d in out] == ["confirmed", "confirmed"]
    out = merge_duplicates([_det(0, "Plastic", 1.0, 1.0, 0.6), _det(1, "Plastic", 1.5, 1.0, 0.9)], 0.2)
    assert [d["status"] for d in out] == ["confirmed", "confirmed"]
    # a review-band detection next to a confirmed one of the same class is the same object
    out = merge_duplicates([_det(0, "Plastic", 1.0, 1.0, 0.3, "needs_review"), _det(1, "Plastic", 1.05, 1.0, 0.8)], 0.2)
    assert out[0]["status"] == "duplicate" and out[1]["status"] == "confirmed"


class _Done:
    def __init__(self, code=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = code, out, err


class FakeRun:
    """Stands in for subprocess.run: records commands, answers from a script."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        return self.answer(cmd)


def test_start_reports_pi_error():
    from src.labib.pi import PiCamera
    cam = PiCamera(load_config(), run=FakeRun(lambda cmd: _Done(255, "", "ssh: connect to host: timed out")))
    assert cam.check() == "Camera not reachable — is the Pi on and connected?"
    cam = PiCamera(load_config(), run=FakeRun(lambda cmd: _Done(0, "No cameras available!")))
    assert cam.check() == "No camera detected on the Pi."
    cam = PiCamera(load_config(), run=FakeRun(lambda cmd: _Done(0, "Available cameras\n0 : imx219")))
    assert cam.check() is None


def test_start_command_uses_verified_options():
    import re
    from src.labib.pi import PiCamera

    def answer(cmd):
        remote = cmd[-1]
        if "find" in remote:
            return _Done(0, "1764982802.0\nf0000.jpg 1764982801.1\n")
        return _Done(0, "")

    fake = FakeRun(answer)
    cam = PiCamera(load_config(), run=fake)
    first, pi_now = cam.start("s1", 12.5)
    assert first == pytest.approx(1764982801.1)    # time of the first photo, on the Pi clock
    assert pi_now == pytest.approx(1764982802.0)   # Pi clock when it was seen, same SSH call
    launch = next(c[-1] for c in fake.calls if "rpicam-still" in c[-1])
    for opt in ("--timelapse 1000", "-t 12500", "-n", "f%04d.jpg"):
        assert opt in launch
    # measured on the Pi (rpicam-apps v1.15.0): --immediate takes one photo and exits, ignoring --timelapse
    assert "--immediate" not in launch
    # stdin must be detached too, or SSH waits for the whole capture and the start times out
    assert "< /dev/null" in launch and "> /dev/null 2>&1" in launch
    # the camera runs in its own session on the Pi, independent of the SSH connection
    assert "setsid -f" in launch
    # SSH never reads local input and never opens an interactive session (VS Code terminal hang)
    for c in fake.calls:
        if c[0] == "ssh":
            assert "-n" in c and "-T" in c
    used = set(re.findall(r"rpicam-still(.*?)-o ", launch)[0].split())
    allowed = {"-n", "--width", "--height", "-q", "-t", "--timelapse"}
    assert {u for u in used if u.startswith("-")} <= allowed
    assert cam.list_frames("s1") == [("f0000.jpg", 1764982801.1)]


def test_ssh_gets_no_local_input():
    import subprocess
    from src.labib.pi import PiCamera
    seen = []

    def run(cmd, **kw):
        seen.append(kw.get("stdin"))
        return _Done(0, "Available cameras")

    PiCamera(load_config(), run=run).check()
    assert seen == [subprocess.DEVNULL]


def test_failed_start_stops_the_camera():
    import subprocess
    from src.labib.pi import PiCamera, PiError

    def answer(cmd):
        if "rpicam-still" in cmd[-1]:
            raise subprocess.TimeoutExpired(cmd, 15)
        return _Done(0, "")

    fake = FakeRun(answer)
    with pytest.raises(PiError):
        PiCamera(load_config(), run=fake).start("s2", 60)
    assert any("pkill" in c[-1] and "s2/f" in c[-1] for c in fake.calls)   # no camera left running


# ------------------------------------------------------------------ mission

class _Arr:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeModel:
    """One Plastic square at the image centre of every frame, or nothing."""

    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, frame, **kw):
        import numpy as np
        from types import SimpleNamespace as NS
        if self.empty:
            return [NS(masks=None, boxes=None)]
        h, w = frame.shape[:2]
        sq = np.array([[w / 2 - 20, h / 2 - 20], [w / 2 + 20, h / 2 - 20], [w / 2 + 20, h / 2 + 20], [w / 2 - 20, h / 2 + 20]])
        return [NS(masks=NS(xy=[sq]), boxes=NS(conf=_Arr(np.array([0.9])), cls=_Arr(np.array([5]))))]


class FakeCamera:
    def __init__(self):
        self.started, self.stopped = [], []

    def check(self):
        return None

    def start(self, scan_id, seconds):
        self.started.append((scan_id, seconds))
        return 1000.0, 1000.0

    def stop(self, scan_id):
        self.stopped.append(scan_id)

    def list_frames(self, scan_id):
        return []

    def fetch(self, scan_id, names, local_dir):
        pass


def _mission(tmp_path, model=None, camera=None):
    import json as _json
    from src.labib.mission import Mission
    from src.data.dataset import ROOT
    mission_cfg = _json.loads((ROOT / "configs" / "mission.json").read_text(encoding="utf-8"))
    return Mission(_small_cfg(), mission_cfg, camera or FakeCamera(), lambda: model or FakeModel(),
                   tmp_path / "scans")


def _wait(m, phases, timeout=60):
    import time
    end = time.time() + timeout
    while time.time() < end:
        s = m.state()
        if s["phase"] in phases:
            return s
        time.sleep(0.05)
    raise AssertionError(f"stuck in {m.state()['phase']}: {m.state().get('error')}")


def _synth_scan(tmp_path, name="demo", length=3.0, width=1.0):
    from src.labib.synth import make_scan
    return make_scan(_texture(), tmp_path / "scans" / name, length, width, _small_cfg(), drift_m=0.01)


def test_state_machine_order(tmp_path):
    from src.labib.mission import StepError
    m = _mission(tmp_path)
    with pytest.raises(StepError):
        m.plan()
    m.start_scan(2.0, 1.0)
    assert m.state()["phase"] == "scanning"
    assert -3.5 < m.state()["scan"]["elapsed_s"] < 0      # 3-2-1 countdown before walking
    with pytest.raises(StepError):
        m.start_scan(2.0, 1.0)
    m.stop_scan()
    assert m.state()["phase"] == "confirm" and m.state()["scan"]["ended_reason"] == "stopped"
    with pytest.raises(StepError):
        m.stop_scan()
    m.confirm(False)                       # resume after a manual stop
    assert m.state()["phase"] == "scanning"
    m.stop_scan()
    m.reset()
    assert m.state()["phase"] == "idle"


def test_start_rejects_bad_size(tmp_path):
    m = _mission(tmp_path)
    for size in [(0, 2), (-1, 2), (5, 999), ("x", 2)]:
        with pytest.raises(ValueError):
            m.start_scan(*size)
    assert m.state()["phase"] == "idle"


def test_pipeline_with_one_frame(tmp_path):
    import json as _json
    scan = _synth_scan(tmp_path, "one")
    d = tmp_path / "scans" / "one"
    for f in sorted((d / "frames").glob("f*.jpg"))[1:]:
        f.unlink()
    scan["times"], scan["true_xy"] = scan["times"][:1], scan["true_xy"][:1]
    (d / "scan.json").write_text(_json.dumps(scan), encoding="utf-8")
    m = _mission(tmp_path, model=FakeModel(empty=True))
    m.replay("one")
    m.confirm(True)
    s = _wait(m, {"mapped"})
    assert s["map"]["items"] == [] and len(s["map"]["frames"]) == 1
    m.plan()
    assert m.state()["route"]["planner"]["items_collected"] == 0


def test_replay_full_flow(tmp_path):
    _synth_scan(tmp_path)
    m = _mission(tmp_path)
    m.replay("demo")
    assert m.state()["phase"] == "confirm"
    m.confirm(True)
    s = _wait(m, {"mapped"})
    assert s["map"]["counts"]["Plastic"] > 0
    m.plan()
    m.approve()
    m.launch()
    s = m.state()
    assert s["phase"] == "done"
    rep = s["report"]
    for key in ("items_per_class", "needs_review", "duplicates_merged", "frames_total", "frames_placed",
                "route", "simulated"):
        assert key in rep
    assert set(rep["frames_placed"]) == {"match", "rules", "start", "turn"}
    assert rep["route"]["planner"]["items_collected"] == sum(rep["items_per_class"].values())


def test_server_roundtrip(tmp_path):
    import http.client
    import json as _json
    import threading
    from src.labib.pi import NoPi
    from src.labib.server import build_server
    m = _mission(tmp_path, camera=NoPi())
    srv = build_server(m, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body=_json.dumps(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    try:
        status, body = call("GET", "/api/state")
        assert status == 200 and _json.loads(body)["phase"] == "idle"
        status, body = call("POST", "/api/plan", {})
        assert status == 400 and "error" in _json.loads(body)
        status, body = call("POST", "/api/scan/start", {"length_m": 3, "width_m": 1})
        assert status == 400 and "Pi disabled" in _json.loads(body)["error"]
        assert call("GET", "/../configs/labib.json")[0] == 404
        assert call("GET", "/scans/../../configs/labib.json")[0] == 404
        status, body = call("GET", "/")
        assert status == 200 and b"Labib" in body
    finally:
        srv.shutdown()


# ------------------------------------------------------------------ review fixes

def test_confirm_with_no_photos_refused(tmp_path):
    from src.labib.mission import StepError
    m = _mission(tmp_path)
    m.start_scan(2.0, 1.0)
    m.stop_scan()                        # stopped during the countdown: no photos
    with pytest.raises(StepError, match="No photos"):
        m.confirm(True)
    assert m.state()["phase"] == "confirm"


def test_countdown_uses_pi_clock(tmp_path):
    class LaggyCamera(FakeCamera):
        def start(self, scan_id, seconds):
            self.started.append((scan_id, seconds))
            return 1000.0, 1001.5        # first photo at 1000.0; Pi clock now 1001.5 (1.5 s of lag)

    cam = LaggyCamera()
    m = _mission(tmp_path, camera=cam)
    m.start_scan(2.0, 1.0)
    assert m.state()["scan"]["elapsed_s"] == pytest.approx(-1.5, abs=0.3)
    m.stop_scan()


class SlowStopCamera:
    """Pi-like camera: one photo per second of real time since start; stopping takes 1.5 s
    and the camera keeps shooting until it is stopped."""

    def __init__(self):
        import time
        self.time, self.t_start, self.t_stop = time, None, None

    def check(self):
        return None

    def start(self, scan_id, seconds):
        self.t_start = self.time.monotonic()
        return 1000.0, 1000.0

    def stop(self, scan_id):
        self.time.sleep(1.5)
        self.t_stop = self.time.monotonic()

    def list_frames(self, scan_id):
        end = self.t_stop or self.time.monotonic()
        n = int(end - self.t_start) + 1
        return [(f"f{k:04d}.jpg", 1000.0 + k) for k in range(n)]

    def fetch(self, scan_id, names, local_dir):
        import cv2
        import numpy as np
        local_dir.mkdir(parents=True, exist_ok=True)
        for n in names:
            cv2.imwrite(str(local_dir / n), np.full((24, 32, 3), 128, np.uint8))


def test_stop_pauses_at_tap_time(tmp_path, monkeypatch):
    import time
    import src.labib.mission as mission_mod
    monkeypatch.setattr(mission_mod, "COUNTDOWN_S", 0.0)
    m = _mission(tmp_path, camera=SlowStopCamera())
    m.start_scan(5.0, 1.0)
    time.sleep(1.2)
    tapped = m.state()["scan"]["elapsed_s"]
    m.stop_scan()                                  # takes 1.5 s over "SSH"
    s = m.state()
    assert s["scan"]["elapsed_s"] == pytest.approx(tapped, abs=0.3)
    times = [f["t"] for f in m.frames]
    assert times and max(times) <= s["scan"]["elapsed_s"] + 1e-6   # photos after the tap are dropped


# ------------------------------------------------------------------ public link (Tailscale Funnel)

def test_funnel_url_reads_status():
    import json as _json
    from src.labib.server import funnel_url
    status = {"AllowFunnel": {"soula.tail5e07c2.ts.net:443": True},
              "Web": {"soula.tail5e07c2.ts.net:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8000"}}}}}
    assert funnel_url(run=lambda cmd, **kw: _Done(0, _json.dumps(status))) == "https://soula.tail5e07c2.ts.net"


def test_funnel_url_requires_allow_funnel():
    import json as _json
    from src.labib.server import funnel_url
    status = {"Web": {"soula.tail5e07c2.ts.net:443": {}}}          # served privately, not public
    assert funnel_url(run=lambda cmd, **kw: _Done(0, _json.dumps(status))) is None


def test_funnel_url_none_when_cli_fails():
    from src.labib.server import funnel_url

    def missing(cmd, **kw):
        raise OSError("not found")

    assert funnel_url(run=missing) is None
    assert funnel_url(run=lambda cmd, **kw: _Done(1, "", "not logged in")) is None
    assert funnel_url(run=lambda cmd, **kw: _Done(0, "not json")) is None


def test_fuse_falls_back_on_noise(tmp_path):
    import numpy as np
    from src.labib.register import place_frames
    from src.labib.synth import path_from_cfg
    cfg = _small_cfg()
    path = path_from_cfg(3.0, 1.0, cfg)
    rng = np.random.default_rng(0)
    times = [float(t) for t in range(int(path.total_seconds) + 1)]
    frames = [rng.integers(0, 256, (246, 328, 3), dtype=np.uint8) for _ in times]
    placed = place_frames(frames, times, path, cfg)
    for p, t in zip(placed, times):
        r = path.pose(t)
        assert p["source"] in ("start", "rules", "turn")
        assert abs(p["x"] - r.x) < 1e-9 and abs(p["y"] - r.y) < 1e-9
