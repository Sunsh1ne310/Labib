"use strict";
/* Labib phone app. The laptop server holds the mission; this page shows it and sends taps.
   The server is the only clock: during a scan, the page extrapolates its elapsed time between polls. */

const COLORS = { Cardboard: "#D97706", Fabric: "#A855F7", Glass: "#3B82F6", Metal: "#64748B",
                 Other: "#E11D48", Plastic: "#F97316", Wood: "#854D0E" };
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

let S = null;              // last state from the server
let fetchedAt = 0;         // performance.now() when S arrived
let busy = false;          // a request is in flight: buttons disabled
let pending = null;        // local screen while a long request runs ("starting")
let screen = null;
let routeView = "ours";
let launchedHere = params.has("robot");
let robotDone = false;
let robot = null;          // animation state
let selected = null;       // item shown in the detail sheet
let lastError = null;
let lastCue = null;
let lastCount = null;
const images = {};

/* ------------------------------------------------------------------ server */
async function api(path, body) {
  const opt = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let r;
  try { r = await fetch(path, opt); } catch { throw new Error("Can't reach Labib. Is the laptop on and connected?"); }
  let data = null;
  try { data = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) throw new Error((data && data.error) || "Something went wrong. Try again.");
  return data;
}

async function act(path, body = {}, localScreen = null) {
  if (busy) return;
  busy = true; pending = localScreen; render();
  try { setState(await api(path, body)); }
  catch (e) { toast(e.message); }
  finally { busy = false; pending = null; render(); }
}

async function poll() {
  try { setState(await api("/api/state")); }
  catch (e) { toast(e.message); }
}

function setState(st) {
  if (!st) return;
  S = st; fetchedAt = performance.now();
  if (st.error && st.error !== lastError) toast(st.error);
  lastError = st.error;
  render();
}

/* ------------------------------------------------------------------ helpers */
let toastTimer = null, toastText = "";
function toast(text) {
  const t = $("toast");
  if (!t.hidden && text === toastText) return;
  toastText = text; t.textContent = text; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; toastText = ""; }, 4500);
}
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
function duration(sec) {
  sec = Math.max(0, Math.round(sec));
  const m = Math.floor(sec / 60), s = sec % 60;
  return m ? (s ? `${m} min ${s} s` : `${m} min`) : `${s} s`;
}
const metres = (m) => (m >= 100 ? `${Math.round(m)} m` : `${m.toFixed(1)} m`);
const cm = (m) => `${Math.round(m * 100)} cm`;
function vibrate(p) { if (navigator.vibrate) { try { navigator.vibrate(p); } catch { /* ignore */ } } }
function img(url) {
  if (!images[url]) {
    const im = new Image();
    im.onload = () => { if (["map"].includes(screen)) drawMap(); };
    im.src = url; images[url] = im;
  }
  return images[url];
}
function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

/* path maths, same rules as src/labib/path.py */
function pathInfo(L, W, set) {
  const lanes = Math.max(1, Math.ceil(W / set.lane_spacing_m - 1e-9));
  const laneT = L / set.speed_m_s;
  const total = lanes * laneT + (lanes - 1) * set.turn_seconds;
  return { lanes, laneT, turnT: set.turn_seconds, total, spacing: set.lane_spacing_m, L,
           photos: Math.floor(total / set.capture_interval_s) + 1 };
}
function poseAt(p, t) {
  t = Math.min(Math.max(t, 0), p.total);
  const period = p.laneT + p.turnT;
  const i = Math.min(period > 0 ? Math.floor(t / period) : 0, p.lanes - 1);
  const s = t - i * period, dir = i % 2 === 0 ? 1 : -1;
  if (s <= p.laneT) { const d = s * (p.L / p.laneT); return { x: dir === 1 ? d : p.L - d, y: i * p.spacing, lane: i, s }; }
  const f = (s - p.laneT) / p.turnT;
  return { x: dir === 1 ? p.L : 0, y: (i + f) * p.spacing, lane: null, i, s };
}

/* zigzag drawing used by the home preview and the scanning mini-map */
function drawZigzag(svg, p, progressT = null) {
  const pad = 12, box = 100 - 2 * pad;
  const across = Math.max((p.lanes - 1) * p.spacing, p.spacing * 0.6), along = p.L;
  const s = Math.min(box / across, box / along);
  const w = across * s, h = along * s, ox = (100 - w) / 2, oy = (100 - h) / 2;
  const P = (x, y) => [ox + y * s * ((p.lanes - 1) ? 1 : 0) + (p.lanes === 1 ? w / 2 : 0), oy + h - x * s];
  const pts = [];
  for (let i = 0; i < p.lanes; i++) {
    const a = i % 2 === 0 ? [0, p.L] : [p.L, 0];
    pts.push(P(a[0], i * p.spacing), P(a[1], i * p.spacing));
  }
  const line = pts.map((q) => q.map((v) => v.toFixed(1)).join(",")).join(" ");
  let html = `<rect x="${(ox - 6).toFixed(1)}" y="${(oy - 6).toFixed(1)}" width="${(w + 12).toFixed(1)}" height="${(h + 12).toFixed(1)}" rx="8" fill="#E6F4F0"/>
    <polyline points="${line}" fill="none" stroke="#B5E8E0" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>`;
  if (progressT != null) {
    const steps = 60, done = [];
    for (let k = 0; k <= steps; k++) { const q = poseAt(p, (progressT * k) / steps); done.push(P(q.x, q.y)); }
    html += `<polyline points="${done.map((q) => q.map((v) => v.toFixed(1)).join(",")).join(" ")}" fill="none" stroke="#14B8A6" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>`;
    const now = poseAt(p, progressT), d = P(now.x, now.y);
    html += `<circle cx="${d[0].toFixed(1)}" cy="${d[1].toFixed(1)}" r="6" fill="#0F7B5F" stroke="#fff" stroke-width="2.5"/>`;
  } else {
    html += `<circle cx="${pts[0][0].toFixed(1)}" cy="${pts[0][1].toFixed(1)}" r="5.5" fill="#0F7B5F" stroke="#fff" stroke-width="2"/>`;
  }
  svg.innerHTML = html;
}

/* ------------------------------------------------------------------ screens */
function screenFor() {
  if (pending) return "busy";
  if (!S) return "busy";
  switch (S.phase) {
    case "idle": return "home";
    case "starting": case "stopping": return "busy";
    case "scanning": return "scanning";
    case "confirm": return "confirm";
    case "detecting": return "detecting";
    case "mapped": case "planned": case "approved": return "map";
    case "done": return launchedHere && !robotDone ? "map" : "report";
    default: return "home";
  }
}
function mapMode() {
  if (!S) return "map";
  if (S.phase === "done") return "robot";
  if (S.phase === "planned" || S.phase === "approved") return "route";
  return "map";
}

function render() {
  const sc = screenFor();
  if (sc !== screen) {
    document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.dataset.screen === sc));
    const prev = screen; screen = sc;
    document.body.classList.toggle("scanning", sc === "scanning");
    window.scrollTo(0, 0);
    if (sc !== "scanning") { $("countdown").hidden = true; $("turn").hidden = true; }
    if (sc === "scanning" && prev !== "scanning") requestAnimationFrame(scanLoop);
  }
  renderStepper();
  if (sc === "home") renderHome();
  if (sc === "busy") renderBusy();
  if (sc === "confirm") renderConfirm();
  if (sc === "detecting") renderDetecting();
  if (sc === "map") renderMap();
  if (sc === "report") renderReport();
  renderActions();
}

function renderStepper() {
  const order = ["scan", "detect", "route", "robot"];
  let cur = 0;
  const ph = S ? S.phase : "idle";
  if (["detecting", "mapped"].includes(ph)) cur = 1;
  if (["planned", "approved"].includes(ph)) cur = 2;
  if (ph === "done") cur = robotDone || !launchedHere ? 4 : 3;
  document.querySelectorAll("#stepper li").forEach((li) => {
    const k = order.indexOf(li.dataset.step);
    li.classList.toggle("done", k < cur);
    li.classList.toggle("now", k === cur);
  });
}

/* home */
function sizes() { return { L: parseFloat($("len").value), W: parseFloat($("wid").value) }; }
function renderHome() {
  if (!S) return;
  const { L, W } = sizes();
  if (!(L > 0 && W > 0)) { $("planLanes").textContent = "Enter the size"; $("planTime").textContent = ""; $("planPhotos").textContent = ""; $("planPreview").innerHTML = ""; return; }
  const p = pathInfo(L, W, S.settings);
  $("planLanes").textContent = plural(p.lanes, "lane", "lanes");
  $("planTime").textContent = `about ${duration(p.total)} of walking`;
  $("planPhotos").textContent = `about ${p.photos} photos`;
  drawZigzag($("planPreview"), p);
}
document.querySelectorAll("[data-adj]").forEach((b) => b.addEventListener("click", () => {
  const [id, d] = b.dataset.adj.split(":"), inp = $(id);
  const max = id === "len" ? 100 : 50;
  const v = Math.min(max, Math.max(0.5, (parseFloat(inp.value) || 0) + parseFloat(d)));
  inp.value = Math.round(v * 10) / 10; renderHome();
}));
["len", "wid"].forEach((id) => $(id).addEventListener("input", renderHome));

function startScan() {
  const { L, W } = sizes();
  if (!(L > 0 && L <= 100 && W > 0 && W <= 50)) { toast("Enter a length (up to 100 m) and a width (up to 50 m)."); return; }
  act("/api/scan/start", { length_m: L, width_m: W }, "starting");
}

/* busy */
function renderBusy() {
  const stopping = S && S.phase === "stopping";
  $("busyTitle").textContent = stopping ? "Saving the last photos…" : (S ? "Getting the camera ready…" : "Connecting to Labib…");
  $("busyText").textContent = stopping ? "Keep the camera still for a moment." : (S ? "Stand at the start corner, camera pointing down." : "");
}

/* scanning */
function scanLoop() {
  if (screen !== "scanning" || !S || !S.scan) return;
  const sc = S.scan, set = S.settings;
  const p = pathInfo(sc.length_m, sc.width_m, set);
  const e = sc.elapsed_s + (S.phase === "scanning" ? (performance.now() - fetchedAt) / 1000 : 0);

  // countdown before walking
  if (e < 0) {
    const n = Math.ceil(-e);
    $("countdown").hidden = false; $("turn").hidden = true;
    if ($("countNum").textContent !== String(n)) {
      const c = $("countNum"); c.textContent = n; c.style.animation = "none"; void c.offsetWidth; c.style.animation = "";
      vibrate(80);
    }
    requestAnimationFrame(scanLoop); return;
  }
  $("countdown").hidden = true;

  const period = p.laneT + p.turnT;
  const i = Math.min(Math.floor(e / period), p.lanes - 1);
  const s = e - i * period;
  const finished = e >= p.total;
  const inLane = finished || s <= p.laneT;
  const cueKey = finished ? "end" : `${i}:${inLane}`;
  if (cueKey !== lastCue) {
    if (lastCue !== null) vibrate(inLane ? 150 : [250, 120, 250]);
    lastCue = cueKey;
  }

  $("laneLabel").textContent = finished ? "Path complete" : `Lane ${i + 1} of ${p.lanes}`;
  $("photoCount").textContent = plural(sc.frames, "photo", "photos");
  const left = finished ? 0 : p.laneT - s;
  $("ringSeconds").textContent = Math.ceil(Math.max(0, left));
  $("ringUnit").textContent = finished ? "Saving photos…" : "seconds left in this lane";
  $("ringFg").style.strokeDashoffset = String(553 * (finished ? 0 : 1 - Math.min(1, s / p.laneT)));
  $("walkCue").textContent = finished ? "Done! Stand still." : "Walk straight, slow and steady";
  $("paceHint").textContent = `Pace: ${cm(set.speed_m_s)} per second`;
  if (sc.latest_thumb && $("latestThumb").getAttribute("src") !== sc.latest_thumb) {
    $("latestThumb").src = sc.latest_thumb; $("latestThumb").hidden = false;
  }
  drawZigzag($("miniPath"), p, Math.min(e, p.total));

  // turn overlay between lanes
  if (!inLane) {
    const right = i % 2 === 0;
    $("turn").hidden = false;
    $("turnArrow").classList.toggle("left", !right);
    $("turnTitle").textContent = right ? "Turn right" : "Turn left";
    $("turnText").innerHTML = `Step ${cm(p.spacing)} to the ${right ? "right" : "left"}, turn around, then walk back.<br><br>Next lane in ${Math.ceil(period - s)} s`;
  } else {
    $("turn").hidden = true;
  }
  requestAnimationFrame(scanLoop);
}

/* confirm */
function renderConfirm() {
  const sc = S.scan, n = sc ? sc.frames : 0;
  const reason = sc && sc.ended_reason;
  $("confirmTitle").textContent = "Scan ended?";
  if (reason === "complete") $("confirmText").textContent = `Path complete: ${plural(n, "photo", "photos")} over ${plural(sc.n_lanes, "lane", "lanes")}.`;
  else if (reason === "replay") $("confirmText").textContent = `Saved scan with ${plural(n, "photo", "photos")}${sc.synthetic ? " (simulated demo)" : ""}.`;
  else $("confirmText").textContent = `You stopped after ${plural(n, "photo", "photos")}.`;
}

/* detecting */
function renderDetecting() {
  const d = S.detect, total = Math.max(1, d.total);
  $("detectText").textContent = `Checking photo ${Math.min(d.done + 1, d.total)} of ${d.total}`;
  $("detectBar").style.width = `${Math.round((100 * d.done) / total)}%`;
}

/* map, route and robot */
function confirmedItems() { return S.map ? S.map.items.filter((d) => d.status === "confirmed") : []; }
function renderMap() {
  if (!S.map) return;
  const mode = mapMode();
  const items = confirmedItems(), review = S.map.items.filter((d) => d.status === "needs_review");
  $("mapTitle").textContent = { map: "Litter map", route: S.phase === "approved" ? "Route approved" : "Planned route", robot: "Robot at work" }[mode];
  $("mapTotal").textContent = plural(items.length, "item", "items");
  $("routeToggle").hidden = mode !== "route";
  $("robotHud").hidden = mode !== "robot";
  const pct = Math.round(100 * S.map.matched_share);
  $("mapNote").textContent = `Positions from walking rules + image matching (${pct}% of photos matched). Not GPS.` +
    (S.settings.footprint_measured ? "" : " Scale not measured yet: distances are estimates.");

  const chips = $("chips"); chips.innerHTML = "";
  Object.entries(S.map.counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]).forEach(([k, n]) => {
    chips.appendChild(el("span", "chip", `<i style="background:${COLORS[k]}"></i>${k} <b>${n}</b>`));
  });
  if (review.length) chips.appendChild(el("span", "chip dashed", `<i></i>Needs a human check <b>${review.length}</b>`));
  if (!items.length && !review.length) chips.appendChild(el("span", "chip", "No litter found on these photos"));
  chips.hidden = mode === "robot";

  const st = $("routeStats");
  st.hidden = mode !== "route" || !S.route;
  if (!st.hidden) {
    const a = S.route.planner, b = S.route.nearest_neighbour;
    const diff = b.distance_m - a.distance_m;
    const rob = S.route.robot;
    st.innerHTML = `
      <div class="stat"><div class="v">${a.items_collected}</div><div class="k">items to collect</div></div>
      <div class="stat"><div class="v">${metres(a.distance_m)}</div><div class="k">route length</div>
        <div class="d ${diff < 0 ? "worse" : ""}">${Math.abs(diff) < 0.05 ? "same as" : `${metres(Math.abs(diff))} ${diff > 0 ? "shorter than" : "longer than"}`} nearest neighbour</div></div>
      <div class="stat"><div class="v">${a.sorties}</div><div class="k">${a.sorties === 1 ? "battery charge" : "battery charges"}</div></div>
      <div class="stat"><div class="v">${a.first_sortie.reward_collected.toFixed(2)}</div><div class="k">value in the first charge</div>
        <div class="d">nearest neighbour: ${b.first_sortie.reward_collected.toFixed(2)}</div></div>
      ${a.not_collected ? `<div class="stat" style="grid-column:1/-1"><div class="v">${a.not_collected}</div><div class="k">${a.not_collected === 1 ? "item is" : "items are"} out of the robot's reach (simulated battery limit)</div></div>` : ""}
      <div class="stat" style="grid-column:1/-1"><div class="k">Simulated robot: ${metres(rob.battery_range_m)} per charge, bin of ${rob.bin_capacity} items. It starts at the scan's start corner.</div></div>`;
  }
  if (mode === "robot" && !robot) startRobot();
  drawMap();
}

function routeTrips(which) {
  const sorties = which === "nn" ? S.route.baseline : S.route.sorties;
  return sorties.map((s, si) => s.map((t) => ({ sortie: si, ids: t })));
}

function mapGeometry(canvas) {
  const set = S.settings, fw = set.footprint_w_m, fh = set.footprint_h_m;
  const fr = S.map.frames.filter((f) => f.source !== "turn");
  const xs = [0], ys = [0];
  fr.forEach((f) => { xs.push(f.x - fh / 2, f.x + fh / 2); ys.push(f.y - fw / 2, f.y + fw / 2); });
  S.map.items.forEach((d) => { xs.push(d.x); ys.push(d.y); });
  const minX = Math.min(...xs) - 0.1, maxX = Math.max(...xs) + 0.1, minY = Math.min(...ys) - 0.1, maxY = Math.max(...ys) + 0.1;
  const W = canvas.clientWidth || 340, pad = 16, maxH = Math.max(260, innerHeight * 0.58);
  let s = (W - 2 * pad) / (maxY - minY);
  let H = (maxX - minX) * s + 2 * pad;
  if (H > maxH) { s = (maxH - 2 * pad) / (maxX - minX); H = maxH; }
  const ox = (W - (maxY - minY) * s) / 2;
  return { W, H, s, fw, fh, fr, P: (x, y) => [ox + (y - minY) * s, pad + (maxX - x) * s] };
}

function drawMap() {
  if (!S || !S.map) return;
  const c = $("map"), g = mapGeometry(c), dpr = devicePixelRatio || 1;
  c.style.height = `${g.H}px`; c.width = Math.round(g.W * dpr); c.height = Math.round(g.H * dpr);
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#E6F4F0"; ctx.fillRect(0, 0, g.W, g.H);

  // photo mosaic
  g.fr.forEach((f) => {
    const im = img(f.thumb);
    const [px, py] = g.P(f.x + g.fh / 2, f.y - g.fw / 2);
    if (im.complete && im.naturalWidth) ctx.drawImage(im, px, py, g.fw * g.s, g.fh * g.s);
  });
  // walked path
  ctx.save(); ctx.setLineDash([4, 5]); ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.lineWidth = 1.5;
  ctx.beginPath(); S.map.frames.forEach((f, k) => { const [x, y] = g.P(f.x, f.y); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore();

  const mode = mapMode(), byId = Object.fromEntries(S.map.items.map((d) => [d.id, d]));
  const base = g.P(0, 0);
  // route
  if ((mode === "route" || mode === "robot") && S.route) {
    const which = mode === "robot" ? "ours" : routeView;
    const trips = routeTrips(which).flat();
    trips.forEach((t) => {
      const pts = [base, ...t.ids.map((id) => g.P(byId[id].x, byId[id].y)), base];
      const path = () => { ctx.beginPath(); pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); };
      ctx.lineJoin = "round"; ctx.lineCap = "round";
      path(); ctx.strokeStyle = "rgba(11,43,38,.45)"; ctx.lineWidth = 5; ctx.stroke();
      path(); ctx.strokeStyle = which === "nn" ? "#FBBF24" : "#14B8A6"; ctx.lineWidth = 2.5;
      ctx.globalAlpha = mode === "robot" ? 0.45 : 1; ctx.stroke(); ctx.globalAlpha = 1;
    });
  }
  // robot base (charging station)
  ctx.fillStyle = "#0F7B5F"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5;
  roundRect(ctx, base[0] - 11, base[1] - 11, 22, 22, 6); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.beginPath();
  ctx.moveTo(base[0] + 1.5, base[1] - 7); ctx.lineTo(base[0] - 4.5, base[1] + 1); ctx.lineTo(base[0] - 0.5, base[1] + 1);
  ctx.lineTo(base[0] - 1.5, base[1] + 7); ctx.lineTo(base[0] + 4.5, base[1] - 1); ctx.lineTo(base[0] + 0.5, base[1] - 1); ctx.closePath(); ctx.fill();

  // items
  S.map.items.forEach((d) => {
    const [x, y] = g.P(d.x, d.y);
    const collected = robot && robot.collected.has(d.id);
    ctx.beginPath(); ctx.arc(x, y, 7.5, 0, 2 * Math.PI);
    if (d.status === "needs_review") {
      ctx.setLineDash([3, 3]); ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke();
      ctx.setLineDash([]); ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fillStyle = COLORS[d.class]; ctx.fill();
    } else {
      ctx.fillStyle = collected ? "#9CA3AF" : COLORS[d.class]; ctx.fill();
      ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke();
      if (collected) { ctx.beginPath(); ctx.moveTo(x - 3.5, y); ctx.lineTo(x - 1, y + 2.8); ctx.lineTo(x + 3.8, y - 2.8); ctx.lineWidth = 2; ctx.stroke(); }
    }
    if (selected && selected.id === d.id) { ctx.beginPath(); ctx.arc(x, y, 13, 0, 2 * Math.PI); ctx.lineWidth = 3; ctx.strokeStyle = "#14B8A6"; ctx.stroke(); }
  });
  // robot
  if (robot && robot.pos) {
    const [x, y] = g.P(robot.pos.x, robot.pos.y);
    ctx.beginPath(); ctx.arc(x, y, 11, 0, 2 * Math.PI); ctx.fillStyle = "#fff"; ctx.fill();
    ctx.lineWidth = 3.5; ctx.strokeStyle = "#0F7B5F"; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.fillStyle = "#14B8A6"; ctx.fill();
  }
  if (!S.map.items.length) {
    ctx.fillStyle = "rgba(255,255,255,.88)"; roundRect(ctx, g.W / 2 - 95, g.H / 2 - 20, 190, 40, 20); ctx.fill();
    ctx.fillStyle = "#0B2B26"; ctx.font = "600 15px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("No litter found", g.W / 2, g.H / 2);
  }
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

$("map").addEventListener("click", (ev) => {
  if (!S || !S.map) return;
  const c = $("map"), g = mapGeometry(c), r = c.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  let best = null, bd = 24;
  S.map.items.forEach((d) => { const [x, y] = g.P(d.x, d.y); const dd = Math.hypot(x - mx, y - my); if (dd < bd) { bd = dd; best = d; } });
  if (best) openDetail(best);
});
document.querySelectorAll("#routeToggle button").forEach((b) => b.addEventListener("click", () => {
  routeView = b.dataset.route;
  document.querySelectorAll("#routeToggle button").forEach((x) => x.classList.toggle("on", x === b));
  drawMap();
}));

/* robot animation (SIMULATED) */
function startRobot() {
  const byId = Object.fromEntries(S.map.items.map((d) => [d.id, d]));
  const pts = [];
  routeTrips("ours").flat().forEach((t) => {
    pts.push({ x: 0, y: 0, sortie: t.sortie });
    t.ids.forEach((id) => pts.push({ x: byId[id].x, y: byId[id].y, id, sortie: t.sortie }));
    pts.push({ x: 0, y: 0, sortie: t.sortie });
  });
  const cum = [0];
  for (let k = 1; k < pts.length; k++) cum.push(cum[k - 1] + Math.hypot(pts[k].x - pts[k - 1].x, pts[k].y - pts[k - 1].y));
  const total = cum[cum.length - 1] || 0;
  const n = S.route.planner.items_collected;
  robot = { pts, cum, total, n, collected: new Set(), pos: { x: 0, y: 0 }, t0: performance.now(),
            dur: reduceMotion || !total ? 0 : Math.min(24, Math.max(7, n * 1.1)) * 1000, done: false, sortie: 0 };
  requestAnimationFrame(robotLoop);
}
function robotLoop() {
  if (!robot || robot.done) return;
  const p = robot.dur ? Math.min(1, (performance.now() - robot.t0) / robot.dur) : 1;
  const d = p * robot.total;
  let k = 1;
  while (k < robot.cum.length - 1 && robot.cum[k] < d) k++;
  for (let j = 0; j < robot.pts.length && robot.cum[j] <= d; j++) {
    if (robot.pts[j].id != null) robot.collected.add(robot.pts[j].id);
    robot.sortie = robot.pts[j].sortie;
  }
  if (robot.pts.length > 1) {
    const a = robot.pts[k - 1], b = robot.pts[k], seg = robot.cum[k] - robot.cum[k - 1];
    const f = seg > 0 ? Math.min(1, Math.max(0, (d - robot.cum[k - 1]) / seg)) : 1;
    robot.pos = { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
  }
  $("robotCount").textContent = `${robot.collected.size} / ${robot.n} collected`;
  $("robotCharge").textContent = `Simulated · charge ${robot.sortie + 1} of ${Math.max(1, S.route.planner.sorties)}`;
  if (p >= 1) { robot.done = true; robot.pos = { x: 0, y: 0 }; vibrate(200); renderActions(); }
  drawMap();
  if (!robot.done) requestAnimationFrame(robotLoop);
}
function finishRobot() {
  if (robot) { robot.dur = 0; robot.t0 = 0; robotLoop(); }
  else { robotDone = true; render(); }   // nothing to animate: go straight to the report
}

/* detail sheet */
function openDetail(d) {
  selected = d; drawMap();
  const f = S.map.frames[d.frame];
  const pts = d.polygon_norm.map((q) => q.join(",")).join(" ");
  const col = COLORS[d.class];
  const status = d.status === "needs_review" ? "Needs a human check (not sent to the robot)" :
    (robot && robot.collected.has(d.id) ? "Collected by the robot (simulated)" : "Confirmed");
  openSheet(`
    <div class="detail-img"><img src="${esc(f.thumb)}" alt="Photo ${d.frame + 1}">
      <svg viewBox="0 0 1 1" preserveAspectRatio="none"><polygon points="${pts}" fill="${col}33" stroke="${col}" stroke-width="3" vector-effect="non-scaling-stroke"/></svg></div>
    <div class="detail-head"><i style="background:${col}"></i><h2>${esc(d.class)}</h2></div>
    <div class="list">
      <div class="row"><span>Confidence</span><b>${Math.round(d.conf * 100)}%</b></div>
      <div class="row"><span>Status</span><small>${status}</small></div>
      <div class="row"><span>Position</span><b>${d.x.toFixed(2)} m along · ${d.y.toFixed(2)} m across</b></div>
      <div class="row"><span>Photo</span><b>${d.frame + 1} of ${S.map.frames.length}</b></div>
    </div>`);
}
function openSheet(html) { $("sheetBody").innerHTML = html; $("sheet").hidden = false; $("scrim").hidden = false; }
function closeSheet() { $("sheet").hidden = true; $("scrim").hidden = true; if (selected) { selected = null; drawMap(); } }
$("scrim").addEventListener("click", closeSheet);

/* replay list */
$("openReplay").addEventListener("click", async () => {
  let scans = [];
  try { scans = await api("/api/scans"); } catch (e) { toast(e.message); return; }
  const rows = scans.map((s) => {
    const name = s.id === "demo" ? "Demo beach (simulated)" : s.id.replace(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2}).*$/, "$3/$2/$1 at $4:$5");
    return `<button class="scan-item" data-id="${esc(s.id)}"><div class="ico"><img src="/icon.svg" alt="" width="42" height="42" style="border-radius:12px"></div>
      <span><b>${esc(name)}</b><small>${s.length_m} × ${s.width_m} m · ${plural(s.frames, "photo", "photos")}</small></span></button>`;
  }).join("");
  openSheet(`<h2 style="margin-top:0">Saved scans</h2>${rows || '<p class="muted">No saved scans yet.</p>'}`);
  document.querySelectorAll(".scan-item").forEach((b) => b.addEventListener("click", () => { closeSheet(); act("/api/replay", { scan_id: b.dataset.id }); }));
});

/* report */
function renderReport() {
  const r = S.report;
  if (!r) return;
  const a = r.route.planner, b = r.route.nearest_neighbour;
  $("repCollected").textContent = a.items_collected;
  const lane = r.frames_placed.match + r.frames_placed.rules + r.frames_placed.start;
  const matched = lane ? Math.round((100 * r.frames_placed.match) / lane) : 0;
  const card = (v, k) => `<div class="card stat"><div class="v">${v}</div><div class="k">${k}</div></div>`;
  $("repGrid").innerHTML = card(metres(a.distance_m), "route length") +
    card(a.sorties, a.sorties === 1 ? "battery charge" : "battery charges") +
    card(r.frames_total, "photos taken") + card(`${matched}%`, "photos placed by image matching") +
    card(r.needs_review, "need a human check") + card(r.duplicates_merged, "repeats merged") +
    (a.not_collected ? card(a.not_collected, "out of the robot's reach (simulated battery)") : "");
  const cls = Object.entries(r.items_per_class).filter(([, n]) => n > 0).sort((x, y) => y[1] - x[1]);
  $("repClasses").innerHTML = cls.length ? cls.map(([k, n]) => `<div class="row"><i style="background:${COLORS[k]}"></i><span>${k}</span><b>${n}</b></div>`).join("")
    : `<div class="row"><span class="muted">No litter found.</span></div>`;
  $("repRoute").innerHTML = `
    <div class="row"><span><b>Labib route</b><br><small>first charge: ${a.first_sortie.items_collected} items, value ${a.first_sortie.reward_collected.toFixed(2)}</small></span><b>${metres(a.distance_m)}</b></div>
    <div class="row"><span><b>Nearest neighbour</b><br><small>first charge: ${b.first_sortie.items_collected} items, value ${b.first_sortie.reward_collected.toFixed(2)}</small></span><b>${metres(b.distance_m)}</b></div>`;
  $("repNote").textContent = r.simulated + (r.scan.synthetic ? " This scan is a simulated demo made from dataset photos." : "");
}

/* bottom actions */
const ICON = {
  play: '<svg viewBox="0 0 24 24"><path d="M8 5.5v13l10-6.5z" fill="currentColor"/></svg>',
  stop: '<svg viewBox="0 0 24 24"><rect x="6.5" y="6.5" width="11" height="11" rx="2.5" fill="currentColor"/></svg>',
  search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5" fill="none" stroke="currentColor" stroke-width="2.4"/><path d="M16 16l4 4" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>',
  route: '<svg viewBox="0 0 24 24"><circle cx="6" cy="18" r="2.5" fill="currentColor"/><circle cx="18" cy="6" r="2.5" fill="currentColor"/><path d="M8.5 18H15a3 3 0 000-6H9a3 3 0 010-6h6.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.2 4.2L19 7" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  robot: '<svg viewBox="0 0 24 24"><rect x="5" y="8" width="14" height="10" rx="3" fill="none" stroke="currentColor" stroke-width="2.2"/><circle cx="9.5" cy="13" r="1.4" fill="currentColor"/><circle cx="14.5" cy="13" r="1.4" fill="currentColor"/><path d="M12 8V5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
  plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/></svg>',
};
let actionsKey = null;
function renderActions() {
  const box = $("actions");
  const key = [screen, S && S.phase, busy, S && S.scan && S.scan.ended_reason, robot && robot.done].join("|");
  if (key === actionsKey) return;
  actionsKey = key; box.innerHTML = "";
  const add = (label, cls, fn, icon) => {
    const b = el("button", `btn ${cls}`, `${icon ? ICON[icon] : ""}<span>${label}</span>`);
    b.type = "button"; b.disabled = busy; b.addEventListener("click", fn); box.appendChild(b);
  };
  const ph = S ? S.phase : null;
  switch (screen) {
    case "home": add("Start scan", "primary", startScan, "play"); break;
    case "scanning": add("Stop", "stop", () => act("/api/scan/stop"), "stop"); break;
    case "confirm": {
      const reason = S.scan && S.scan.ended_reason;
      add("Yes, detect waste", "primary", () => act("/api/scan/confirm", { ended: true }), "search");
      add(reason === "stopped" ? "No, keep scanning" : reason === "replay" ? "No, go back" : "No, start over",
          "secondary", () => act("/api/scan/confirm", { ended: false }));
      break;
    }
    case "map":
      if (ph === "mapped") add("Plan the route", "primary", () => act("/api/plan"), "route");
      else if (ph === "planned") add("Approve route", "primary", () => act("/api/route/approve"), "check");
      else if (ph === "approved") add("Launch robot", "primary", () => { launchedHere = true; robotDone = false; robot = null; act("/api/robot/launch"); }, "robot");
      else if (ph === "done") {
        if (robot && robot.done) add("See the report", "primary", () => { robotDone = true; render(); }, "check");
        else add("Skip animation", "secondary", finishRobot);
      }
      break;
    case "report": add("New scan", "primary", () => { launchedHere = false; robotDone = false; robot = null; lastCue = null; act("/api/reset"); }, "plus"); break;
    default: break;
  }
  box.hidden = !box.children.length;
}

/* ------------------------------------------------------------------ start */
addEventListener("resize", () => { if (screen === "map") drawMap(); });
addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });

if (params.get("preview") === "scanning") {
  // design preview without the Pi: a fake scanning state (nothing is sent to the server)
  const t = parseFloat(params.get("t") || "5");
  S = { phase: "scanning", error: null,
        settings: { footprint_w_m: 1, footprint_h_m: 0.75, lane_spacing_m: 0.7, speed_m_s: 0.25, turn_seconds: 3, capture_interval_s: 1 },
        scan: { length_m: 4, width_m: 2, n_lanes: 3, elapsed_s: t, frames: Math.max(0, Math.floor(t)), latest_thumb: null } };
  fetchedAt = performance.now(); render();
} else {
  poll();
  setInterval(poll, 1000);
}
