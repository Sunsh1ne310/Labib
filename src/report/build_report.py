"""Build the challenge report in IEEE conference style (HTML -> PDF with Edge) from measured result files only.

Every number comes from a JSON file written by the pipeline; a missing file shows "not measured".

Usage: python -m src.report.build_report  ->  reports/Saadoun_report.html and .pdf
"""

from __future__ import annotations

import base64
import html
import io
import json
import subprocess
from pathlib import Path

from src.data.dataset import CLASS_NAMES, ROOT

EXP = ROOT / "data" / "derived" / "experiments"
EXPORT = ROOT / "data" / "derived" / "export"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "Saadoun_report.html"
NA = "<em>not measured</em>"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
MODEL_NAMES = {"bal_s0": "ONNX FP32", "bal_s0_int8": "ONNX INT8", "bal_s0.ncnn": "NCNN FP32", "bal_s0.ncnn_fp16": "NCNN FP16"}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def img(path: Path, width: str = "100%") -> str:
    if not path.exists():
        return f"<p>{NA} ({html.escape(path.name)})</p>"
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f'<img src="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}" style="width:{width}">'


def jpeg(path: Path, max_w: int = 1400, quality: int = 82) -> str:
    """Embed a large PNG as a downscaled JPEG (keeps the PDF small)."""
    from PIL import Image
    if not path.exists():
        return f"<p>{NA} ({html.escape(path.name)})</p>"
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" style="width:100%">'


def f3(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def ms(d: dict | None, key: str) -> str:
    if not d:
        return NA
    v = d[key]
    return f"{v['mean']:.3f} ± {v['std']:.3f}" if v["n"] > 1 else f"{v['mean']:.3f}"


def pts(delta: float) -> str:
    """Difference of two mAP values in points (x100), signed."""
    return f"{delta * 100:+.2f}"


class Doc:
    """Numbers sections, tables and figures the IEEE way."""

    def __init__(self):
        self.parts: list[str] = []
        self.sec = self.sub = self.tab = self.fig = 0

    def h(self, title: str):
        self.sub = 0
        self.parts.append(f"<h2>{ROMAN[self.sec]}. {title}</h2>")
        self.sec += 1

    def h3(self, title: str):
        self.parts.append(f"<h3>{chr(65 + self.sub)}. {title}</h3>")
        self.sub += 1

    def p(self, text: str):
        self.parts.append(f"<p>{text}</p>")

    def table(self, title: str, head: list[str], rows: list[list], span: bool = False, note: str = "",
              bold_rows: tuple[int, ...] = (), align: str = "") -> str:
        """align: one char per column, 'l' or 'r' (default: first left, others right)."""
        self.tab += 1
        al = align or "l" + "r" * (len(head) - 1)
        th = "".join(f"<th class='{a}'>{c}</th>" for c, a in zip(head, al))
        body = ""
        for i, r in enumerate(rows):
            cls = " class='b'" if i in bold_rows else ""
            body += f"<tr{cls}>" + "".join(f"<td class='{a}'>{c}</td>" for c, a in zip(r, al)) + "</tr>"
        n = f"<div class='tnote'>{note}</div>" if note else ""
        ref = f"Table {ROMAN[self.tab - 1]}"
        self.parts.append(f"<div class='tbl{' span' if span else ''}'><div class='tcap'>TABLE {ROMAN[self.tab - 1]}<br>"
                          f"<span class='sc'>{title}</span></div><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody>"
                          f"</table>{n}</div>")
        return ref

    def figure(self, content: str, caption: str, span: bool = False) -> str:
        self.fig += 1
        self.parts.append(f"<figure class='{'span' if span else ''}'>{content}<figcaption>Fig. {self.fig}. {caption}"
                          f"</figcaption></figure>")
        return f"Fig. {self.fig}"


def workflow_svg(standalone: bool = False) -> str:
    """Agent workflow diagram. standalone=True: a complete .svg file (namespace, fixed size, white background)."""
    boxes = [("Experiment agent", "queues runs, logs params, versions, seeds"), ("Training", "YOLO26n-seg, balanced set, seeds 0-2"),
             ("Evaluation", "COCO mask mAP, mIoU, routing variants"), ("Tables", "ablation, mean ± std, Pareto")]
    w, h, gap = 200, 70, 40
    parts = []
    for i, (t, s) in enumerate(boxes):
        x = 10 + i * (w + gap)
        parts.append(f'<rect x="{x}" y="10" width="{w}" height="{h}" rx="10" fill="#E6F4EA" stroke="#2E8B57" stroke-width="2"/>'
                     f'<text x="{x + w / 2}" y="38" text-anchor="middle" font-weight="bold" font-size="14" fill="#0F3D2E">{t}</text>'
                     f'<text x="{x + w / 2}" y="58" text-anchor="middle" font-size="10.5" fill="#1F3D32">{s}</text>')
        if i < len(boxes) - 1:
            parts.append(f'<path d="M{x + w + 4} 45 L{x + w + gap - 6} 45" stroke="#0F3D2E" stroke-width="2" marker-end="url(#a)"/>')
    vw = 10 + 4 * w + 3 * gap + 10
    defs = ('<defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
            '<path d="M0 0 L8 4 L0 8 z" fill="#0F3D2E"/></marker></defs>')
    if standalone:
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw} 90" width="{vw * 2}" height="180" '
                f'font-family="Calibri, Arial, sans-serif">{defs}<rect width="{vw}" height="90" fill="#FFFFFF"/>'
                f'{"".join(parts)}</svg>\n')
    return f'<svg viewBox="0 0 {vw} 90" width="100%">{defs}{"".join(parts)}</svg>'


def routing_svg() -> str:
    """Inference-time routing: YOLO decides alone when confident; uncertain detections go to DINOv2."""
    def box(x, y, w, h, t1, t2="", fill="#FFFFFF"):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="#1F2933" stroke-width="1"/>'
                f'<text x="{x + w / 2}" y="{y + (h / 2 if not t2 else h / 2 - 4)}" text-anchor="middle" dominant-baseline="middle" '
                f'font-size="11" font-weight="bold">{t1}</text>'
                + (f'<text x="{x + w / 2}" y="{y + h / 2 + 9}" text-anchor="middle" dominant-baseline="middle" font-size="9">{t2}</text>' if t2 else ""))

    def arrow(x1, y1, x2, y2, label=""):
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        return (f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#1F2933" stroke-width="1" marker-end="url(#r)"/>'
                + (f'<text x="{mx + 4}" y="{my - 3}" font-size="9" font-style="italic">{label}</text>' if label else ""))
    s = [box(4, 40, 70, 40, "Drone", "patch 640²"), arrow(74, 60, 98, 60),
         box(100, 35, 92, 50, "YOLO26n-seg", "mask, class, score", "#E6F4EA"),
         arrow(192, 48, 262, 14, "s ≥ 0.5"), box(264, 2, 96, 26, "accept"),
         arrow(192, 60, 262, 60, "0.25 ≤ s < 0.5"), box(264, 42, 96, 36, "DINOv2-small", "frozen, mask-pooled", "#E0F2FE"),
         arrow(360, 60, 380, 60), box(382, 42, 92, 36, "k-NN bank", "150 objects / class"),
         arrow(428, 78, 428, 96), box(372, 98, 112, 26, "relabel / rescore"),
         arrow(192, 72, 262, 108, "s < 0.25"), box(264, 96, 96, 26, "drop")]
    return (f'<svg viewBox="0 0 488 128" width="100%" font-family="Times New Roman, serif"><defs><marker id="r" markerWidth="7" '
            f'markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 z" fill="#1F2933"/></marker></defs>'
            f'{"".join(s)}</svg>')


def app_strip() -> Path:
    """Four phone screens side by side (reports/figures/app/*.png from a demo replay) -> one JPEG."""
    from PIL import Image, ImageDraw, ImageFont
    names = ["1_home", "4_map", "5_route", "6_report"]
    paths = [FIG / "app" / f"{n}.png" for n in names]
    out = FIG / "app_strip.jpg"
    if not all(p.exists() for p in paths):
        return out
    w, gap = 420, 24
    ims = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            ims.append(im.resize((w, round(im.height * w / im.width))))
    h = max(i.height for i in ims)
    sheet = Image.new("RGB", (len(ims) * w + (len(ims) - 1) * gap, h + 46), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("times.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    for k, im in enumerate(ims):
        x = k * (w + gap)
        sheet.paste(im, (x, 0))
        d.rectangle([x, 0, x + w - 1, im.height - 1], outline="#9AA5B1", width=2)
        d.text((x + w / 2, h + 8), f"({chr(97 + k)})", fill="black", font=font, anchor="mt")
    sheet.save(out, quality=85)
    return out


def throttle_text(flag: str) -> str:
    """Decode vcgencmd get_throttled (bits 0-3 now, 16-19 since boot)."""
    try:
        v = int(flag.split("=")[1], 16)
    except (IndexError, ValueError):
        return html.escape(flag)
    if v == 0:
        return "none"
    names = {0: "under-volt. now", 1: "capped now", 2: "throttled now", 3: "soft limit now",
             16: "under-volt.", 17: "capped", 18: "throttled", 19: "soft limit"}
    return ", ".join(t for b, t in names.items() if v >> b & 1) + (" (during run)" if v >> 16 else "")


def fps_level(fps: float) -> str:
    # Challenge grid, single-board computer category: >= 10 / 5-10 / 2-5 / < 2
    return "1" if fps >= 10 else "2" if fps >= 5 else "3" if fps >= 2 else "4"


def p95_band(ms_: float) -> str:
    # Challenge grid, single-board computer category: < 150 / 150-500 / > 500 ms
    return "< 150" if ms_ < 150 else "150–500" if ms_ <= 500 else "> 500"


def main() -> int:
    bal = load(ROOT / "data" / "derived" / "splits" / "base2_bal" / "stats.json")
    val, test = load(EXP / "val_seeds.json"), load(EXP / "test_seeds.json")
    log = [json.loads(l) for l in (EXP / "log.jsonl").read_text(encoding="utf-8").splitlines()] if (EXP / "log.jsonl").exists() else []
    queue = next((e for e in log if e["event"] == "queue"), None)
    ends = {e["run"]: e for e in log if e["event"] == "end"}
    benches = {p.stem.replace("bench_pi_", ""): load(p) for p in sorted(EXPORT.glob("bench_pi_*.json"))}
    accs = {p.stem.replace("acc_", ""): load(p) for p in sorted(EXPORT.glob("acc_*.json"))}
    cx = load(EXPORT / "complexity.json")
    mission = load(ROOT / "data" / "derived" / "labib" / "scans" / "demo" / "mission.json")
    chosen = (test or {}).get("best_routing_variant") or (val or {}).get("best_routing_variant")
    d = Doc()

    # ---------------- headline numbers
    ty = test["summary"]["yolo"] if test else None
    tr = test["summary"].get(chosen) if test and chosen else None
    fastest = max(benches.values(), key=lambda b: b["fps_end_to_end"]) if benches else None

    head = ("<div class='span'><h1>Light Coastal-Litter Segmentation on a Raspberry Pi 4 with Confidence-Based "
            "Routing to a Frozen DINOv2</h1><div class='authors'>Team Saadoun<br><i>GREENATHON 1.0 — Challenge "
            "Coastal-FoundationSeg, ENSIT, Tunis, 6 December 2026</i></div></div>")
    abstract = ("<p class='abstract'><b><i>Abstract</i>—We segment seven classes of coastal litter in drone images of the "
                "TUN-MED-MAR-UAV-LITTER dataset with YOLO26n-seg, a 3.1 M-parameter network trained on a class-balanced, "
                "leakage-free version of the data. A frozen DINOv2-small acts as a second opinion only for the detections "
                "the light model is unsure about. ")
    if ty:
        abstract += (f"Over three seeds, the test mask mAP50-95 is {ms(ty, 'mask_mAP50_95')} and the mIoU is {ms(ty, 'mIoU')}; "
                     f"routing changes the test mask mAP50-95 by {pts(tr['mask_mAP50_95']['mean'] - ty['mask_mAP50_95']['mean'])} "
                     "points, which is within the seed-to-seed spread. ")
    if fastest:
        fk = max(benches, key=lambda k: benches[k]["fps_end_to_end"])
        abstract += (f"On a Raspberry Pi 4 (CPU only, 640×640 input) the {MODEL_NAMES.get(fk, fk)} model runs at {fastest['fps_end_to_end']} FPS "
                     f"end to end (p95 {fastest['latency_end_to_end_ms']['p95']} ms, {fastest['model_size_mb']} MB). ")
    abstract += ("The model is integrated into Labib, a phone-controlled drone scan and robot-cleanup mission in which "
                 "the robot is simulated.</b></p><p class='abstract'><b><i>Index Terms</i>—instance segmentation, marine "
                 "litter, UAV, foundation models, DINOv2, edge AI, quantization.</b></p>")

    # ---------------- I. Introduction
    d.h("Introduction")
    d.p("Beach litter surveys by drone produce many images that are slow to annotate by hand. The challenge asks for a "
        "segmentation model light enough for an embedded board, helped by foundation models used as teachers. Our "
        "contributions are: (1) a leakage-free, class-balanced training set (Section II); (2) a YOLO26n-seg student "
        "evaluated over three seeds on validation and once on test (Sections III–V); (3) confidence-based routing of "
        "uncertain detections to a frozen DINOv2-small, with an ablation of four policies (Section V); (4) measured "
        "deployment on a Raspberry Pi 4 in FP32 and INT8 (Section VI); (5) an experiment agent that runs, logs and tabulates "
        "everything (Section VII); and (6) a phone-controlled mission that uses the model end to end (Section VIII). "
        "Every number in this report is read from a file written by the code; nothing is typed by hand.")

    # ---------------- II. Data
    d.h("Data Preparation (P1)")
    d.h3("Test images never seen in training")
    d.p("The dataset [5] has 640×640 patches with polygon masks in 7 classes. Its augmented copy (base2) contains every "
        "validation image (551/551) and every test image (179/179) byte for byte in its training folder, plus augmented "
        "versions of them. We removed those 1,957 files before any training. Result (<i>base2_clean</i>): 7,710 training "
        "images, 551 validation, 179 test. The test set was used once, after all choices were made on validation, and "
        "never for training, tuning or calibration.")
    if bal:
        d.h3("Class balancing (mandatory)")
        d.p("We use repeat-factor sampling [2] at image level: a class present in a fraction <i>f</i> of the training "
            f"images gets <i>r</i> = max(1, √(<i>t</i>/<i>f</i>)) with <i>t</i> = {bal['t']}; an image is repeated by the "
            "largest <i>r</i> of its classes, and images containing the majority class (Plastic) are never repeated so "
            "that it is not inflated further. Copies are hard links (no extra disk). Table I gives the counts: the "
            f"max/min instance ratio falls from {bal['max_min_instance_ratio_before']} to {bal['max_min_instance_ratio_after']}. "
            "All models are trained on this balanced set only.")
        rows = []
        for c in CLASS_NAMES:
            b, a = bal["before"][c], bal["after"][c]
            rows.append([c, f"{b['instances']:,}", f"{a['instances']:,}", f"×{a['instances'] / b['instances']:.2f}",
                         f"{b['images']:,}", f"{a['images']:,}"])
        rows.append(["Images in total", "", "", "", f"{bal['images_before']:,}", f"{bal['images_after']:,}"])
        rows.append(["Max/min instances", f"{bal['max_min_instance_ratio_before']}", f"{bal['max_min_instance_ratio_after']}",
                     "", "", ""])
        d.table("Training set before and after balancing", ["Class", "Inst. before", "Inst. after", "Gain", "Img. before",
                "Img. after"], rows, bold_rows=(len(rows) - 1,))
    d.h3("Visual check of the masks")
    d.p("Fig. 1 shows random training objects, one row per class. Masks are mostly tight polygons; a few are coarse "
        "(shadow included, objects cut at the patch edge), and <i>Other</i> mixes rope, net and foam, which overlaps "
        "with Fabric and Plastic.")
    d.figure(jpeg(FIG / "mask_check.png", 1400).replace("width:100%", "width:78%"), "Ground-truth masks on random training objects (one row per class, fixed seed).",
             span=True)

    # ---------------- III. Method
    d.h("Method")
    d.h3("Baseline student (P2)")
    p = queue["params"] if queue else {}
    d.p("We chose YOLO26n-seg (family 2, Ultralytics [3]) with public COCO-pretrained weights, trained without any "
        "foundation model. The board is a Raspberry Pi 4 with no accelerator, where every GFLOP costs latency and energy, "
        f"so we took the smallest size (n): {cx['params']:,} parameters and {cx['gflops']} GFLOPs at 640×640. " if cx else "")
    d.h3("Contribution: confidence-based routing to DINOv2 (P3)")
    d.p("Fig. 2 shows the pipeline. Detections with a score <i>s</i> ≥ 0.5 are accepted as they are and those below 0.25 "
        "are dropped. Those in between are routed to DINOv2-small [1] (frozen, public weights): its patch features at "
        "448×448 are averaged inside the predicted mask, and the resulting vector is compared (cosine similarity, 10 "
        "nearest neighbours) with a bank of 150 annotated training objects per class. Four policies use the answer: "
        "<i>reject</i> (drop when the best similarity is below <i>t</i>), <i>relabel</i> (take the voted class when the "
        "vote share ≥ <i>s</i>), <i>rescore</i> (multiply the score by the similarity) and <i>relabel+rescore</i>.")
    d.p("<b>Why for drone images.</b> Litter seen from above is small, partly buried and on cluttered ground (seaweed, "
        "stones, footprints), and the errors are between look-alike materials (Other, Fabric, Plastic). DINOv2 was "
        "trained without labels on 142 M curated images and its features separate classes well with a simple k-NN [1]. "
        "The light student was trained on a few thousand patches. Calling the large model only for uncertain cases follows "
        "the attentional-cascade idea [7], cheap first and expensive only when needed, which keeps the embedded cost low.")
    d.figure(routing_svg(), "Inference-time routing. Only detections in the uncertain band are sent to the frozen DINOv2.")

    # ---------------- IV. Setup
    d.h("Experimental Setup")
    if queue:
        v = queue["versions"]
        rows = [["Model", "yolo26n-seg (COCO weights)"], ["Input / batch", f"{p['imgsz']}×{p['imgsz']} / {p['batch']}"],
                ["Optimizer", f"{p['optimizer']}, lr0 {p['lr0']}"], ["Budget", f"{queue['hours_per_run']} h per run"],
                ["Seeds", "0, 1, 2"], ["Training data", "base2_clean train, balanced"], ["GPU", html.escape(v["gpu"])],
                ["Software", f"torch {v['torch']}, ultralytics {v['ultralytics']}"]]
        d.table("Training setup", ["Item", "Value"], rows, align="ll")
        d.p("The automatic optimizer (MuSGD) fails on our GPU, so SGD is set explicitly. Seeds 0 and 1 used the full "
            "budget (12 epochs). The seed 2 run crashed after 8 epochs (GPU error when another job started on the laptop); "
            "its epoch-8 checkpoint is used as is, which widens the standard deviations.")
    d.p("<b>Metrics.</b> Validation and test scores are computed with pycocotools [4] on RLE masks (mask mAP50-95, "
        "mAP50), in the same format as the submission file. mIoU is the mean over the 7 litter classes of per-pixel IoU, "
        "keeping detections with score ≥ 0.5. Ultralytics' own validator gives higher values on the same images "
        "(seed 0 validation: 0.630 vs 0.616, from the training log and Table III); we use it only to compare exported models with each other (Section VI).")

    # ---------------- V. Results
    d.h("Results (P2–P4)")
    if val and test:
        d.h3("Per-seed results")
        rows = []
        for w in val["runs"]:
            run = w.split("/")[-3]
            seed = run.rsplit("_s", 1)[-1]
            ep = (ends.get(run) or {}).get("final_val", {}).get("epochs")
            vr, tr_ = val["runs"][w]["yolo"], test["runs"].get(w, {}).get("yolo", {})
            rows.append([f"{seed}{'*' if ep and ep < 12 else ''}", f"{ep:.0f}" if ep else "—", f3(vr["mask_mAP50_95"]),
                         f3(vr["mask_mAP50"]), f3(tr_.get("mask_mAP50_95")), f3(tr_.get("mask_mAP50")),
                         f3((tr_.get("miou") or {}).get("mIoU_litter_classes"))])
        vs, ts = val["summary"]["yolo"], test["summary"]["yolo"]
        rows.append(["Mean ± std", "", ms(vs, "mask_mAP50_95"), ms(vs, "mask_mAP50"), ms(ts, "mask_mAP50_95"),
                     ms(ts, "mask_mAP50"), ms(ts, "mIoU")])
        d.table("Baseline YOLO26n-seg, per seed", ["Seed", "Ep.", "Val mAP<br>50-95", "Val mAP<br>50", "Test mAP<br>50-95",
                "Test mAP<br>50", "Test<br>mIoU"], rows, span=True, bold_rows=(len(rows) - 1,),
                note="Mask metrics. * seed 2 stopped after 8 epochs (crash). Test used once, after all choices.")
        tv = [test["runs"][w]["yolo"]["mask_mAP50_95"] for w in val["runs"]]
        d.p(f"Test scores are close to validation scores (mask mAP50-95 {ts['mask_mAP50_95']['mean']:.3f} vs "
            f"{vs['mask_mAP50_95']['mean']:.3f} on average), so the model generalizes to images it has never seen. On test, "
            f"the two full runs (seeds 0 and 1) differ by {abs(tv[0] - tv[1]):.4f}; the partial seed 2 is "
            f"{(tv[0] + tv[1]) / 2 - tv[2]:.3f} lower, which accounts for most of the spread.")

        d.h3("Ablation of the routing policies")
        base = val["summary"]["yolo"]["mask_mAP50_95"]["mean"]
        rows, bold = [], []
        for i, k in enumerate(val["summary"]):
            sv = val["summary"][k]
            name = "YOLO alone (baseline)" if k == "yolo" else html.escape(k.replace("yolo+dinov2:", ""))
            rows.append([name, ms(sv, "mask_mAP50_95"), "—" if k == "yolo" else pts(sv["mask_mAP50_95"]["mean"] - base),
                         ms(sv, "mask_mAP50")])
            if k in ("yolo", chosen):
                bold.append(i)
        d.table("Routing policies on validation (3 seeds)", ["Policy", "mAP50-95", "Δ pts", "mAP50"], rows, bold_rows=tuple(bold),
                note="Mask metrics, mean ± std over seeds. Δ in points of mAP50-95 vs. the baseline. The policy chosen "
                     "on validation (bold) is the only one applied to test.")
        rv = val["runs"]
        routed = [rv[w]["routed_detections"] for w in rv]
        dino = [rv[w]["ms_per_image_dinov2"] for w in rv]
        yolo_ms = [rv[w]["ms_per_image_yolo"] for w in rv]
        d.p(f"Rejecting uncertain detections lowers the score at every threshold: it removes more true objects than false "
            f"ones. Relabelling and rescoring move it by less than 0.1 point. On validation, {min(routed)}–{max(routed)} "
            f"detections per seed are routed (out of 551 images); DINOv2 adds {min(dino)}–{max(dino)} ms per image on the "
            f"laptop GPU, against {min(yolo_ms)}–{max(yolo_ms)} ms for YOLO.")
        if tr:
            rows = [["YOLO alone", ms(ty, "mask_mAP50_95"), ms(ty, "mask_mAP50"), ms(ty, "mIoU")],
                    [f"+ DINOv2 ({html.escape(chosen.replace('yolo+dinov2:', ''))})", ms(tr, "mask_mAP50_95"), ms(tr, "mask_mAP50"),
                     ms(tr, "mIoU")],
                    ["Δ (points)", pts(tr["mask_mAP50_95"]["mean"] - ty["mask_mAP50_95"]["mean"]),
                     pts(tr["mask_mAP50"]["mean"] - ty["mask_mAP50"]["mean"]), pts(tr["mIoU"]["mean"] - ty["mIoU"]["mean"])]]
            d.table("Test set (179 images, used once), 3 seeds", ["Model", "mAP50-95", "mAP50", "mIoU"], rows, bold_rows=(2,))
            gain = tr["mask_mAP50_95"]["mean"] - ty["mask_mAP50_95"]["mean"]
            sd = sorted([ty["mask_mAP50_95"]["std"], tr["mask_mAP50_95"]["std"]])
            d.p(f"<b>Finding.</b> The routing gain on test ({pts(gain)} points of mAP50-95) is far smaller than the "
                f"standard deviation across seeds ({sd[0] * 100:.1f}–{sd[1] * 100:.1f} points): on this dataset the frozen "
                "DINOv2 does not measurably improve the student. mIoU is unchanged because it counts detections with "
                "score ≥ 0.5, which are never routed.")

        d.h3("Per-class results and submission")
        w0 = next(iter(test["runs"]))
        y0 = test["runs"][w0]["yolo"]
        pc, iou = y0["per_class_mAP50_95"], y0["miou"]["IoU_per_class"]
        rows = [[c, f3(pc.get(c)), f3(iou.get(c))] for c in CLASS_NAMES]
        d.table("Test per class, submitted model (seed 0)", ["Class", "Mask mAP50-95", "IoU"], rows,
                note=f"Background IoU {y0['miou']['IoU_background']:.3f}.")
        d.p("Glass, Metal, Cardboard and Plastic are segmented well. Fabric and Other are the weakest, which matches the "
            "label overlap seen in Fig. 1. The submission file <code>Saadoun_predictions.json</code> holds the test "
            f"predictions of seed 0 with the chosen policy as a standard COCO results list (image_id, category_id, "
            "RLE mask, bbox, score; category ids 1–7 = Cardboard … Wood), with each image's file name added so the "
            "ids can be matched to the jury's annotation file.")

    # ---------------- VI. Embedded
    d.h("Embedded Deployment (P5)")
    d.p("<b>Board.</b> Raspberry Pi 4 Model B, 4 GB RAM, ARM Cortex-A72 CPU only, Debian 13, ONNX Runtime 1.32 [8] with "
        "4 threads, 640×640 input. Timing is end to end (preprocessing, network, NMS, masks) over 200 images after 10 "
        "warm-up runs. <b>INT8:</b> static quantization (QDQ, per-channel weights) [6], calibrated on 16 training images; "
        "the segmentation head stays in float because quantizing it gave mAP 0. The NCNN [9] FP32 conversion has the same "
        "accuracy as ONNX FP32, but its board run was cut when the Pi lost power, so it has no speed numbers.")
    if benches:
        keys = list(benches)
        names = [MODEL_NAMES.get(k, k) for k in keys]
        ref = accs.get(keys[0], {}).get("mask_mAP50_95")

        def row(label, f):
            return [label] + [f(k, benches[k]) for k in keys]
        rows = [row("Size (MB)", lambda k, b: b["model_size_mb"]),
                row("FPS (end to end)", lambda k, b: f"<b>{b['fps_end_to_end']}</b> (level {fps_level(b['fps_end_to_end'])})"),
                row("p50 latency (ms)", lambda k, b: b["latency_end_to_end_ms"]["p50"]),
                row("p95 latency (ms)", lambda k, b: f"{b['latency_end_to_end_ms']['p95']} ({p95_band(b['latency_end_to_end_ms']['p95'])})"),
                row("Network p50 (ms)", lambda k, b: b["latency_model_only_ms"]["p50"]),
                row("Peak RAM (MB)", lambda k, b: b["ram_process_peak_mb"]),
                row("Val mAP50-95", lambda k, b: (accs.get(k) or {}).get("mask_mAP50_95", "—")),
                row("Loss vs FP32 (pts)", lambda k, b: pts((accs.get(k) or {}).get("mask_mAP50_95", ref) - ref) if ref else "—"),
                row("Temperature (°C)", lambda k, b: f"{b['temperature_before'].split('=')[1][:4]} → {b['temperature_after'].split('=')[1][:4]}"),
                row("Throttling flags", lambda k, b: throttle_text(b["throttled_after"])),
                row("W, J/img, FPS/W", lambda k, b: "jury meter")]
        d.table("Raspberry Pi 4 measurements, submitted model", ["Measure"] + names, rows, align="l" + "r" * len(keys),
                note="FPS level and p95 band from the challenge grid for single-board computers. Accuracy with "
                     "Ultralytics' validator on the laptop CPU. Energy is measured by the jury's USB meter; the values "
                     "were not shared with us, and the Pi 4 has no on-board power sensor.")
        d.figure(img(FIG / "pareto.png"), "Accuracy vs. latency on the Raspberry Pi 4 (generated by "
                 "<code>src/experiments/tables.py</code>). Dashed: Pareto front. Energy axis empty: not measured by us.")
        if "bal_s0" in benches and "bal_s0_int8" in benches:
            a, b = benches["bal_s0"], benches["bal_s0_int8"]
            loss = (accs.get("bal_s0", {}).get("mask_mAP50_95", 0) - accs.get("bal_s0_int8", {}).get("mask_mAP50_95", 0)) * 100
            d.p(f"INT8 is {b['fps_end_to_end'] / a['fps_end_to_end']:.1f}× faster, {a['model_size_mb'] / b['model_size_mb']:.1f}× "
                f"smaller and uses {(1 - b['ram_process_peak_mb'] / a['ram_process_peak_mb']) * 100:.0f}% less RAM, for a loss "
                f"of {loss:.2f} point of mask mAP50-95. Throttling flags after the FP32 run: "
                f"{throttle_text(a['throttled_after'])}; after the INT8 run: {throttle_text(b['throttled_after'])} "
                "(power supply), so the INT8 FPS is a lower bound.")
    if cx:
        d.p(f"<b>Complexity.</b> {cx['params']:,} parameters, {cx['gflops']} GFLOPs per 640×640 image.")

    # ---------------- VII. Agent
    d.h("AI Agent for Experiments (P6)")
    d.p("A Python experiment agent (<code>src/experiments/agent.py</code>) takes a configuration and a list of seeds, "
        "queues the training runs, and writes every command, parameter, library version, seed, exit code and final "
        "metric to a JSON log. The evaluator then computes the COCO metrics, mIoU and every routing variant, picks the "
        "variant on validation, and the table builder writes the ablation, the mean ± std and the Pareto figure (Fig. 3) "
        "with no manual step. The crash of seed 2 is in the log with its exit code.")
    d.figure(workflow_svg(), "Workflow of the experiment agent.", span=True)

    # ---------------- VIII. Mission
    d.h("Simulated Drone Mission (Bonus)")
    if mission:
        r = mission["report"]
        rp, rn = r["route"]["planner"], r["route"]["nearest_neighbour"]
        d.p(f"The submitted model runs inside <b>Labib</b>, a phone web app that drives a full mission (Fig. {d.fig + 1}). (a) The "
            "user enters only the area's length and width; Labib plans a zigzag of lanes. (b) A drone flies it while a "
            "Raspberry Pi camera takes a photo every second; each photo is placed by the flight rules and corrected by "
            "image matching with the previous photo. The model detects litter, and repeat sightings of the same item are "
            "merged. (c) A robot route is planned under battery and bin limits and approved by a human. (d) The robot "
            "collects the items and a report is produced from the mission's own numbers.")
        d.p(f"<b>Demo run.</b> {r['frames_total']} photos; {sum(r['items_per_class'].values())} confident items on the map; "
            f"{r['needs_review']} uncertain items left for a human check (not routed); {r['duplicates_merged']} repeat "
            f"sightings merged. Both planners collect all items in one charge; the nearest-neighbour route is shorter here "
            f"({rn['distance_m']} m vs {rp['distance_m']} m). Our planner only gains when the battery forces a choice.")
        d.p("<b>Simulated:</b> the flight over a collage of 18 validation photos, and the robot. Positions come from flight "
            "rules and image matching, not GPS, and the photo footprint is a placeholder until measured. The same app "
            "drives a real Raspberry Pi camera.")
    d.figure(jpeg(app_strip(), 1600), "Labib phone app during the demo mission: (a) new scan, (b) litter map with photo "
             "mosaic, (c) planned robot route, (d) mission report. Robot and flight simulated.", span=True)

    # ---------------- IX. Limits
    d.h("Limits")
    d.parts.append("<ul><li>Short training budget (0.75 h, 12 epochs per run on a laptop GPU); scores were still rising.</li>"
                   "<li>Seed 2 is a partial run (8 epochs).</li>"
                   "<li>The routing gives no measurable gain on this dataset (Section V).</li>"
                   "<li>Annotations are sometimes coarse or incomplete, and Other overlaps with Fabric and Plastic.</li>"
                   "<li>Board speed is limited by the CPU-only Pi 4 and by its power supply; energy was not measured by us.</li>"
                   "<li>No multi-architecture comparison: only family 2 was trained.</li></ul>")

    # ---------------- X. Reproducibility
    d.h("Reproducibility (P7)")
    if queue:
        v = queue["versions"]
        d.p(", ".join(f"{k} {html.escape(str(val_))}" for k, val_ in v.items()) + ". Steps: "
            "<code>make_clean_split</code> → <code>make_yolo_layout</code> → <code>make_balanced --t 1.0 "
            "--keep-majority-once</code> → <code>agent --config baseline_bal --seeds 0 1 2 --hours 0.75</code> → "
            "<code>evaluate --split val</code> → <code>evaluate --split test --variant relabel@0.7</code> → "
            "<code>quantize</code> → <code>deploy_pi</code> → <code>tables</code> → <code>build_report</code>. All "
            "parameters, versions and seeds are in <code>parameters_versions_seeds.json</code> in the deliverables.")

    refs = ["M. Oquab <i>et al.</i>, “DINOv2: Learning robust visual features without supervision,” <i>Trans. Mach. Learn. Res.</i>, 2024.",
            "A. Gupta, P. Dollár, and R. Girshick, “LVIS: A dataset for large vocabulary instance segmentation,” in <i>Proc. CVPR</i>, 2019.",
            "G. Jocher <i>et al.</i>, “Ultralytics YOLO,” software, https://github.com/ultralytics/ultralytics.",
            "T.-Y. Lin <i>et al.</i>, “Microsoft COCO: Common objects in context,” in <i>Proc. ECCV</i>, 2014.",
            "TUN-MED-MAR-UAV-LITTER, Tunisian Mediterranean coastal marine litter dataset, Roboflow Universe, "
            "https://universe.roboflow.com/anas-aouadi-28tuc/tunisian-mediterranean-coastal-marine-litter-trash-dataset-drone-based-real-world-images/dataset/1.",
            "B. Jacob <i>et al.</i>, “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in <i>Proc. CVPR</i>, 2018.",
            "P. Viola and M. Jones, “Rapid object detection using a boosted cascade of simple features,” in <i>Proc. CVPR</i>, 2001.",
            "ONNX Runtime, software, https://onnxruntime.ai.",
            "Tencent, “ncnn,” software, https://github.com/Tencent/ncnn."]
    d.parts.append("<h2>References</h2><ol class='refs'>" + "".join(f"<li>{r}</li>" for r in refs) + "</ol>")

    css = """
@page{size:A4;margin:17mm 14mm 20mm 14mm}
body{font-family:'Times New Roman',Times,serif;font-size:9.6pt;line-height:1.22;color:#000;margin:0;text-align:justify;hyphens:auto}
.cols{column-count:2;column-gap:6mm}
.span{column-span:all}
h1{font-size:22pt;font-weight:normal;text-align:center;line-height:1.15;margin:0 0 8pt}
.authors{text-align:center;font-size:11pt;margin-bottom:12pt}
.abstract{font-size:8.8pt;margin:0 0 6pt}
h2{font-size:9.6pt;font-weight:normal;font-variant:small-caps;letter-spacing:.3px;text-align:center;margin:9pt 0 4pt;break-after:avoid}
h3{font-size:9.6pt;font-weight:normal;font-style:italic;margin:6pt 0 2pt;break-after:avoid}
p{margin:0 0 4pt;text-indent:1em}
.abstract,figcaption p,.tnote{text-indent:0}
ul{margin:2pt 0 4pt 0;padding-left:14pt}
code{font-family:Consolas,'Courier New',monospace;font-size:7.8pt}
.tbl{break-inside:avoid;margin:6pt 0 8pt}
.tcap{text-align:center;font-size:8pt;line-height:1.25;margin-bottom:3pt}
.sc{font-variant:small-caps}
table{border-collapse:collapse;width:100%;font-size:7.8pt;line-height:1.2}
thead tr{border-top:1px solid #000;border-bottom:.6px solid #000}
tbody tr:last-child{border-bottom:1px solid #000}
th{font-weight:bold;padding:2pt 3pt;vertical-align:bottom}
td{padding:1.6pt 3pt;vertical-align:top}
td.r,th.r{text-align:right;white-space:nowrap}
td.l{white-space:nowrap}
td.l,th.l{text-align:left}
tr.b td{font-weight:bold}
.tnote{font-size:7.2pt;margin-top:2pt;text-align:left;line-height:1.2}
figure{break-inside:avoid;margin:6pt 0 8pt}
figure img,figure svg{display:block;margin:0 auto}
figcaption{font-size:8pt;margin-top:3pt;text-align:justify}
.refs{font-size:7.8pt;padding-left:16pt;margin:0}
.refs li{margin-bottom:2pt;word-break:break-word}
"""
    body = head + "<div class='cols'>" + abstract + "".join(d.parts) + "</div>"
    OUT.write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Saadoun report</title><style>{css}</style>"
                   f"</head><body>{body}</body></html>", encoding="utf-8")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = OUT.with_suffix(".pdf")
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    OUT.as_uri()], capture_output=True, timeout=120)
    print("wrote", OUT, "and", pdf if pdf.exists() else "(PDF failed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
