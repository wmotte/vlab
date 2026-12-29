"use strict";
// Drawing only: the sequence diagram, its overview, k-space, images and line plots.

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const TRACKS = [
  {key: "rf", name: "RF", unit: "µT", color: "--rf", weight: 1.1},
  {key: "phase", name: "Phase", unit: "°", color: "--phase", weight: .6},
  {key: "gx", name: "Gx", unit: "mT/m", color: "--gx", weight: 1},
  {key: "gy", name: "Gy", unit: "mT/m", color: "--gy", weight: 1},
  {key: "gz", name: "Gz", unit: "mT/m", color: "--gz", weight: 1},
  {key: "adc", name: "ADC", unit: "", color: "--adc", weight: .45},
];
const AXES = ["gx", "gy", "gz"];

/** Canvas in CSS pixels, sharp on any screen. */
function surface(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  c.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  c.lineJoin = "round";
  return {c, w, h};
}

/** A number for people: three or so digits and a real minus sign. */
function show(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  const text = a >= 1e6 || a < 1e-4 ? v.toExponential(digits - 1) : String(+v.toPrecision(Math.max(digits, Math.ceil(Math.log10(a) + 1e-9))));
  return text.replace(/^-/, "−");
}

function steps(lo, hi, about) {
  const raw = (hi - lo) / Math.max(about, 1), power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= raw);
  const out = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + 1e-9 * step; i++) out.push(i * step);
  return {ticks: out, decimals: Math.max(0, -Math.floor(Math.log10(step) + 1e-9))};
}

/** Last block that starts at or before t. */
function blockAt(view, t) {
  let lo = 0, hi = view.start.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (view.start[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}

function interpolate(ts, vs, t) {
  if (!ts.length || t < ts[0] || t > ts[ts.length - 1]) return 0;
  let lo = 0, hi = ts.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m; }
  const d = ts[hi] - ts[lo];
  return d > 0 ? vs[lo] + (vs[hi] - vs[lo]) * (t - ts[lo]) / d : vs[hi];
}

class Diagram {
  /** on: {pick(node, block), drag(phase, track, block, factor), stretch(phase, block, ms), hover(text), insert(kind, node)} */
  constructor(canvas, overview, on) {
    Object.assign(this, {canvas, overview, on, left: 62, view: null, nodes: [], names: new Map(), t0: 0, t1: 1, picked: null, pickedBlock: -1});
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("wheel", e => this.wheel(e), {passive: false});
    canvas.addEventListener("pointerdown", e => this.down(e));
    canvas.addEventListener("pointermove", e => this.move(e));
    canvas.addEventListener("pointerup", e => this.up(e));
    canvas.addEventListener("pointercancel", e => this.up(e));
    canvas.addEventListener("pointerleave", () => { this.mouse = null; on.hover(""); this.draw(); });
    canvas.addEventListener("dblclick", () => this.fit());
    const jump = e => {
      if (!this.view || !(e.buttons & 1)) return;
      const r = overview.getBoundingClientRect(), wide = this.t1 - this.t0;
      this.window((e.clientX - r.left) / r.width * this.view.duration_ms - wide / 2, wide);
    };
    overview.addEventListener("pointerdown", e => { overview.setPointerCapture(e.pointerId); jump(e); });
    overview.addEventListener("pointermove", jump);
  }

  show(view, nodes, names) {
    const first = !this.view, whole = this.view && this.t0 <= 0 && this.t1 >= this.view.duration_ms - 1e-9;
    Object.assign(this, {view, nodes, names});
    this.top = {};
    const peak = lists => lists.reduce((m, l) => l.reduce((n, v) => Math.max(n, Math.abs(v)), m), 0);
    this.top.rf = peak(view.pulses.map(p => p.b1));
    this.top.phase = 180;
    for (const a of AXES) {
      const used = new Set(view[a]); used.delete(-1);
      this.top[a] = peak([...used].map(i => view.gradients[i].g));
    }
    // Lowest and highest value of each event, for blocks narrower than a pixel.
    this.span = {
      rf: view.pulses.map(p => [0, Math.max(...p.b1)]),
      phase: view.pulses.map(p => [Math.min(...p.phase), Math.max(...p.phase)]),
      gradient: view.gradients.map(g => [Math.min(0, ...g.g), Math.max(0, ...g.g)]),
    };
    if (first || whole) { this.t0 = 0; this.t1 = view.duration_ms; }
    this.window(this.t0, this.t1 - this.t0);
  }

  window(t0, wide) {
    if (!this.view) return;
    const T = this.view.duration_ms;
    wide = Math.min(Math.max(wide, 0.005), T);
    this.t0 = Math.min(Math.max(t0, 0), T - wide);
    this.t1 = this.t0 + wide;
    this.draw();
  }
  fit() { if (this.view) this.window(0, this.view.duration_ms); }
  /** Blocks a to b with a little room around them. */
  fitBlocks(a, b) {
    const v = this.view, t = v.start[a], wide = v.start[b] + v.length[b] - t;
    this.window(t - .03 * wide, 1.06 * wide);
  }
  /** From one excitation to the next. Of all pulses that repeat, the excitation does so least. */
  fitTR() {
    const v = this.view; if (!v) return;
    const by = new Map();
    v.rf.forEach((r, i) => { if (r >= 0) { const n = this.nodes[i]; if (!by.has(n)) by.set(n, []); by.get(n).push(i); } });
    const used = [...by.values()].filter(l => l.length > 1).sort((p, q) => p.length - q.length)[0];
    if (!used) return this.fit();
    const near = this.pickedBlock >= 0 ? this.pickedBlock : blockAt(v, (this.t0 + this.t1) / 2);
    const at = Math.max(0, Math.min(used.length - 2, used.findLastIndex(i => i <= near)));
    this.fitBlocks(used[at], used[at + 1] - 1);
  }

  x(t) { return this.left + (t - this.t0) / (this.t1 - this.t0) * (this.w - this.left - 8); }
  t(x) { return this.t0 + (x - this.left) / (this.w - this.left - 8) * (this.t1 - this.t0); }

  layout() {
    const top = 18, bottom = 20, total = TRACKS.reduce((s, t) => s + t.weight, 0), room = this.h - top - bottom;
    let y = top;
    return this.lanes = TRACKS.map(t => {
      const height = room * t.weight / total, lane = {...t, y, height};
      y += height;
      const signed = t.key !== "rf" && t.key !== "adc";
      lane.zero = signed ? lane.y + height / 2 : lane.y + height - 4;
      lane.reach = signed ? height / 2 - 4 : height - 9;
      return lane;
    });
  }

  event(key, i) {
    const v = this.view;
    if (key === "rf" || key === "phase") {
      const p = v.pulses[v.rf[i]]; return p && {t: p.t, v: key === "rf" ? p.b1 : p.phase, held: true, span: this.span[key][v.rf[i]]};
    }
    const g = v[key][i]; return g >= 0 ? {t: v.gradients[g].t, v: v.gradients[g].g, span: this.span.gradient[g]} : null;
  }

  draw() {
    const s = surface(this.canvas), {c, w, h} = s; this.w = w; this.h = h;
    if (!this.view || w < 100 || h < 80) return;
    const v = this.view, lanes = this.layout(), ink = css("--ink"), quiet = css("--quiet"), line = css("--line");
    const a = blockAt(v, this.t0), b = blockAt(v, this.t1);
    const right = w - 8, end = h - 20;

    // The selected part, wherever it repeats.
    c.save(); c.beginPath(); c.rect(this.left, 0, right - this.left, end); c.clip();
    if (this.picked !== null) {
      c.fillStyle = css("--pick");
      for (let i = a; i <= b; i++) if (this.picked.has(this.nodes[i])) {
        const x0 = this.x(v.start[i]), x1 = this.x(v.start[i] + v.length[i]);
        c.globalAlpha = i === this.pickedBlock ? 1 : .55;
        c.fillRect(x0, 0, Math.max(x1 - x0, .7), end);
      }
      c.globalAlpha = 1;
    }
    // Borders and names while there is room for them.
    if ((right - this.left) / (b - a + 1) > 5) {
      for (let i = a; i <= b; i++) {
        const x0 = this.x(v.start[i]), x1 = this.x(v.start[i] + v.length[i]);
        c.strokeStyle = line; c.lineWidth = 1; c.beginPath(); c.moveTo(x1, 0); c.lineTo(x1, end); c.stroke();
        const name = this.names.get(this.nodes[i]) || "", from = Math.max(x0, this.left), to = Math.min(x1, right);
        if (name && to - from > c.measureText(name).width + 6) {
          c.fillStyle = quiet; c.textAlign = "center"; c.fillText(name, (from + to) / 2, 12);
        }
      }
    }
    c.restore();

    // Axes of the tracks.
    for (const l of lanes) {
      c.strokeStyle = line; c.lineWidth = 1; c.beginPath(); c.moveTo(this.left, l.zero); c.lineTo(right, l.zero); c.stroke();
      c.textAlign = "left"; c.fillStyle = css(l.color); c.font = c.font.replace(/^(600 )?/, "600 "); c.fillText(l.name, 0, l.y + Math.min(l.height / 2, 14) + 1);
      c.font = c.font.replace(/^600 /, "");
      const top = this.top[l.key];
      if (l.unit && l.height > 34) { c.fillStyle = quiet; c.fillText(l.unit, 0, l.y + 27); }
      if (top > 0 && l.key !== "adc") {
        c.fillStyle = quiet; c.textAlign = "right"; c.fillText(show(top), this.left - 5, l.zero - l.reach + 8);
        if (l.key !== "rf" && l.height > 40) c.fillText("−" + show(top), this.left - 5, l.zero + l.reach);
      }
    }

    // Waveforms. Events narrower than a pixel and a half merge into one band per pixel column.
    c.save(); c.beginPath(); c.rect(this.left, 0, right - this.left, end); c.clip();
    for (const l of lanes) {
      const color = css(l.color), scale = l.reach / (this.top[l.key] || 1); c.strokeStyle = c.fillStyle = color; c.lineWidth = 1.4;
      if (l.key === "adc") {
        for (let i = a; i <= b; i++) if (v.adc[i] >= 0) {
          const [d, n] = v.readouts[v.adc[i]], x0 = this.x(v.start[i] + d), x1 = this.x(v.start[i] + d + n);
          c.globalAlpha = .3; c.fillRect(x0, l.zero - l.reach, Math.max(x1 - x0, .8), l.reach);
          c.globalAlpha = 1; if (x1 - x0 > 4) c.strokeRect(x0, l.zero - l.reach, x1 - x0, l.reach);
        }
        continue;
      }
      const columns = new Map();
      c.beginPath();
      for (let i = a; i <= b; i++) {
        const e = this.event(l.key, i); if (!e) continue;
        const t = v.start[i], x0 = this.x(t + e.t[0]), x1 = this.x(t + e.t[e.t.length - 1]);
        if (x1 - x0 < 1.5) {
          const k = Math.round(x0), old = columns.get(k) || [0, 0];
          columns.set(k, [Math.min(old[0], e.span[0]), Math.max(old[1], e.span[1])]);
          continue;
        }
        const y = u => l.zero - u * scale, px = (x1 - x0) / e.t.length, skip = Math.max(1, Math.floor(.4 / px));
        if (e.held) {   // a sample holds until the next one
          c.moveTo(x0, l.key === "rf" ? l.zero : y(e.v[0]));
          for (let j = 0; j < e.v.length; j += skip) { const q = y(e.v[j]); c.lineTo(this.x(t + e.t[j]), q); c.lineTo(this.x(t + e.t[Math.min(j + skip, e.v.length)]), q); }
          if (l.key === "rf") c.lineTo(x1, l.zero);
        } else {
          c.moveTo(x0, y(e.v[0]));
          for (let j = 1; j < e.t.length; j += skip) c.lineTo(this.x(t + e.t[j]), y(e.v[j]));
          c.lineTo(x1, y(e.v[e.v.length - 1]));
        }
      }
      c.stroke();
      for (const [k, [lo, hi]] of columns) c.fillRect(k, l.zero - hi * scale, 1, Math.max((hi - lo) * scale, 1));
    }

    // Grips of the selected block.
    this.grips = [];
    if (this.pickedBlock >= a && this.pickedBlock <= b) {
      const i = this.pickedBlock, t = v.start[i];
      for (const l of lanes) {
        if (l.key === "phase" || l.key === "adc") continue;
        const e = this.event(l.key, i); if (!e) continue;
        let j = 0; e.v.forEach((u, n) => { if (Math.abs(u) > Math.abs(e.v[j]) + 1e-9) j = n; });
        const last = e.v.findLastIndex(u => Math.abs(u - e.v[j]) < 1e-6 * Math.abs(e.v[j]));
        const x = this.x(t + (e.t[j] + e.t[Math.max(last, j)]) / 2), y = l.zero - e.v[j] * l.reach / (this.top[l.key] || 1);
        if (e.v[j]) this.grips.push({x, y, key: l.key, block: i, zero: l.zero, color: css(l.color)});
      }
      this.grips.push({x: this.x(t + v.length[i]), y: 9, key: "end", block: i, color: css("--accent")});
      for (const g of this.grips) {
        c.fillStyle = css("--card"); c.strokeStyle = g.color; c.lineWidth = 1.6;
        c.beginPath(); c.rect(g.x - 3.5, g.y - 3.5, 7, 7); c.fill(); c.stroke();
      }
    }
    c.restore();

    // Time.
    const {ticks, decimals} = steps(this.t0, this.t1, (right - this.left) / 80);
    c.fillStyle = quiet; c.strokeStyle = quiet; c.lineWidth = 1; c.textAlign = "center";
    for (const t of ticks) {
      const x = this.x(t); c.beginPath(); c.moveTo(x, end); c.lineTo(x, end + 3); c.stroke();
      if (x > this.left + 8 && x < right - 34) c.fillText(t.toFixed(decimals), x, end + 14);
    }
    c.textAlign = "right"; c.fillText("ms", right, end + 14);
    if (this.mouse && this.mouse.x > this.left) {
      c.strokeStyle = ink; c.globalAlpha = .35; c.beginPath(); c.moveTo(this.mouse.x, 16); c.lineTo(this.mouse.x, end); c.stroke(); c.globalAlpha = 1;
    }
    this.drawOverview();
  }

  drawOverview() {
    const {c, w, h} = surface(this.overview), v = this.view, T = v.duration_ms;
    const marks = (list, color, y, tall) => {
      c.fillStyle = css(color); let last = -9;
      list.forEach((e, i) => { if (e < 0) return; const x = v.start[i] / T * w; if (x - last < .7) return; last = x; c.fillRect(x, y, Math.max(.8, v.length[i] / T * w), tall); });
    };
    marks(v.rf, "--rf", 3, 8); marks(v.adc, "--adc", 12, 6);
    const x0 = this.t0 / T * w, x1 = this.t1 / T * w;
    c.fillStyle = css("--accent"); c.globalAlpha = .16; c.fillRect(x0, 0, x1 - x0, h); c.globalAlpha = 1;
    c.strokeStyle = css("--accent"); c.lineWidth = 1.5; c.strokeRect(x0 + .75, .75, Math.max(x1 - x0 - 1.5, 2), h - 1.5);
  }

  at(e) { const r = this.canvas.getBoundingClientRect(); return {x: e.clientX - r.left, y: e.clientY - r.top}; }
  nodeAt(e) { return this.view ? this.nodes[blockAt(this.view, this.t(this.at(e).x))] : undefined; }

  wheel(e) {
    if (!this.view) return;
    e.preventDefault();
    const wide = this.t1 - this.t0, sideways = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
    if (sideways) return this.window(this.t0 + (e.deltaX || e.deltaY) / (this.w - this.left) * wide, wide);
    const t = this.t(Math.max(this.at(e).x, this.left)), f = Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * .006);
    const next = Math.min(Math.max(wide * f, .005), this.view.duration_ms);
    this.window(t - (t - this.t0) * next / wide, next);
  }

  down(e) {
    if (!this.view || e.button) return;
    const p = this.at(e); this.canvas.setPointerCapture(e.pointerId);
    const grip = (this.grips || []).find(g => Math.abs(g.x - p.x) < 8 && Math.abs(g.y - p.y) < 8);
    this.drag = {p, t0: this.t0, moved: false, grip, length: grip && this.view.length[grip.block], perMs: (this.w - this.left - 8) / (this.t1 - this.t0)};
  }

  move(e) {
    if (!this.view) return;
    const p = this.at(e); this.mouse = p;
    const d = this.drag;
    if (d) {
      if (!d.moved && Math.hypot(p.x - d.p.x, p.y - d.p.y) < 3) return;
      const phase = d.moved ? "move" : "start"; d.moved = true;
      if (d.grip?.key === "end") return this.on.stretch(phase, d.grip.block, Math.max(0, d.length + (p.x - d.p.x) / d.perMs));
      if (d.grip) return this.on.drag(phase, d.grip.key, d.grip.block, (d.grip.zero - p.y) / (d.grip.zero - d.p.y || -1));
      return this.window(d.t0 - (p.x - d.p.x) / d.perMs, this.t1 - this.t0);
    }
    const near = (this.grips || []).find(g => Math.abs(g.x - p.x) < 8 && Math.abs(g.y - p.y) < 8);
    this.canvas.style.cursor = near ? (near.key === "end" ? "ew-resize" : "ns-resize") : p.x > this.left ? "crosshair" : "default";
    this.on.hover(p.x > this.left ? this.describe(this.t(p.x)) : "");
    this.draw();
  }

  up(e) {
    const d = this.drag; this.drag = null;
    if (!d || !this.view) return;
    if (d.grip && d.moved) return this.on[d.grip.key === "end" ? "stretch" : "drag"]("end");
    if (!d.moved && e.type === "pointerup" && d.p.x > this.left) {
      const i = blockAt(this.view, this.t(d.p.x)); this.on.pick(this.nodes[i], i);
    }
  }

  describe(t) {
    const v = this.view, i = blockAt(v, t), local = t - v.start[i], parts = [`${show(t, 5)} ms`, this.names.get(this.nodes[i]) || `Block ${i + 1}`];
    const rf = v.pulses[v.rf[i]];
    if (rf && local >= rf.t[0] && local <= rf.t[rf.t.length - 1]) {
      const j = Math.max(0, rf.t.findLastIndex(u => u <= local)), n = Math.min(j, rf.b1.length - 1);
      parts.push(`B1 ${show(rf.b1[n])} µT`);
    }
    for (const a of AXES) if (v[a][i] >= 0) { const g = v.gradients[v[a][i]]; parts.push(`G${a[1]} ${show(interpolate(g.t, g.g, local))} mT/m`); }
    return parts.join(" · ");
  }
}

/** Path (thin) and samples (from dark to light in the order they are read). */
function drawKSpace(canvas, view, picked, plane, extent) {
  const {c, w, h} = surface(canvas); if (!view || w < 40 || h < 40) return;
  const [a, b] = plane, k = view.kspace, names = ["kx", "ky", "kz"], n = k.k[0].length;
  let top = 0;
  for (let i = 0; i < n; i++) top = Math.max(top, Math.abs(k.k[a][i]), Math.abs(k.k[b][i]));
  for (const i of plane) if (i < 2 && extent) top = Math.max(top, extent[i]);
  if (!(top > 0)) top = 1;
  // The bottom row is for the scale, so that it never lies over the samples.
  const plot = h - 16, size = Math.min(w, plot) / 2 - 12, x = u => w / 2 + u / top * size, y = u => plot / 2 - u / top * size;
  c.strokeStyle = css("--line"); c.lineWidth = 1; c.beginPath(); c.moveTo(x(-top * 1.04), y(0)); c.lineTo(x(top * 1.04), y(0)); c.moveTo(x(0), y(-top * 1.04)); c.lineTo(x(0), y(top * 1.04)); c.stroke();
  c.save(); c.beginPath(); c.rect(x(-top) - 6, y(top) - 6, 2 * size + 12, 2 * size + 12); c.clip();
  c.strokeStyle = css("--quiet"); c.globalAlpha = k.path.length > 40 ? .13 : .35; c.lineWidth = .8;
  for (const p of k.path) { c.beginPath(); p.forEach((q, i) => i ? c.lineTo(x(q[a]), y(q[b])) : c.moveTo(x(q[a]), y(q[b]))); c.stroke(); }
  c.globalAlpha = 1;
  const dot = Math.max(1, Math.min(2.4, 2 * size / Math.sqrt(n || 1) * .55));
  const light = document.documentElement.dataset.theme === "dark";
  for (let i = 0; i < n; i++) {
    const f = i / Math.max(n - 1, 1);
    c.fillStyle = k.block[i] === picked ? css("--gz") : `hsl(${205 - 10 * f} 85% ${light ? 45 + 35 * f : 22 + 45 * f}%)`;
    if (i && k.block[i] === k.block[i - 1] && n > 20000 && i % 2) continue;
    c.fillRect(x(k.k[a][i]) - dot / 2, y(k.k[b][i]) - dot / 2, dot, dot);
  }
  c.restore();
  c.fillStyle = css("--quiet"); c.textAlign = "left"; c.fillText(names[a], Math.min(x(top) + 7, w - 12), y(0) + 4); c.textAlign = "center"; c.fillText(names[b], x(0), 9);
  c.textAlign = "left"; c.fillText(`±${show(top)} /m`, 0, h - 3);
}

/** A picture with row 0 at the bottom. gray: black to white; else a map of rgb triples. NaN: no signal. */
function drawImage(canvas, values, nx, ny, {lo = 0, hi = Math.max(...values), map = null, unit = ""} = {}) {
  canvas.width = nx; canvas.height = ny; canvas.style.aspectRatio = `${nx} / ${ny}`;
  const c = canvas.getContext("2d"), out = c.createImageData(nx, ny), wide = hi - lo || 1;
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const f = Math.min(1, Math.max(0, (values[y * nx + x] - lo) / wide)), at = 4 * ((ny - 1 - y) * nx + x);
    const rgb = Number.isNaN(f) ? [240, 240, 240] : map ? map(f) : [255 * f, 255 * f, 255 * f];
    out.data.set([...rgb, 255], at);
  }
  c.putImageData(out, 0, 0);
  let scale = canvas.nextElementSibling;
  if (!scale) { scale = document.createElement("div"); scale.className = "scale"; canvas.after(scale); }
  const ends = [show(lo), show(hi) + unit].map(t => { const s = document.createElement("span"); s.textContent = t; return s; });
  scale.replaceChildren(...ends);
  canvas.onpointermove = e => {
    const r = canvas.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * nx), y = ny - 1 - Math.floor((e.clientY - r.top) / r.height * ny);
    const v = values[y * nx + x]; canvas.title = `(${x}, ${y}): ${Number.isNaN(v) ? "no signal" : show(v) + unit}`;
  };
}
const blend = stops => f => { const p = f * (stops.length - 1), i = Math.min(Math.floor(p), stops.length - 2); return stops[i].map((v, j) => v + (stops[i + 1][j] - v) * (p - i)); };
const PHASE_NEAR = blend([[20, 30, 60], [0, 114, 178], [130, 200, 225], [245, 205, 110], [213, 94, 0]]);
/** Phase in degrees on a scale that suits the object: around the mean phase and wide enough for 90% of
 *  the signal, at least ±30° so that errors of a few degrees stay small, or the full circle. Mean and spread are taken around the circle. */
function phaseScale(magnitude, phase) {
  const top = Math.max(...magnitude), seen = magnitude.map(m => m > .08 * top), rad = Math.PI / 180;
  let re = 0, im = 0;
  phase.forEach((p, i) => { if (seen[i]) { re += magnitude[i] * Math.cos(p * rad); im += magnitude[i] * Math.sin(p * rad); } });
  const mid = Math.round(Math.atan2(im, re) / rad), off = phase.map(p => ((p - mid) % 360 + 540) % 360 - 180);
  const far = off.flatMap((d, i) => seen[i] ? [[Math.abs(d), magnitude[i]]] : []).sort((a, b) => a[0] - b[0]);
  let left = .9 * far.reduce((sum, f) => sum + f[1], 0);
  const need = far.find(f => (left -= f[1]) <= 0)?.[0] ?? 180;
  const wide = [30, 45, 60, 90].find(w => w >= need);
  const [values, lo, hi, map] = wide ? [off.map(d => mid + d), mid - wide, mid + wide, PHASE_NEAR] : [phase, -180, 180, PHASE_MAP];
  return {values: values.map((v, i) => seen[i] ? v : NaN), lo, hi, map};
}
const PHASE_MAP = blend([[20, 30, 60], [0, 114, 178], [240, 240, 240], [213, 94, 0], [20, 30, 60]]);
const HEAT_MAP = blend([[8, 16, 40], [0, 114, 178], [230, 200, 90], [255, 250, 230]]);

function drawPlot(canvas, xs, ys, {x = "", y = "", reverse = false, dots = false} = {}) {
  const {c, w, h} = surface(canvas); if (!ys.length) return;
  const L = 52, B = 34, x0 = Math.min(...xs), x1 = Math.max(...xs), top = Math.max(...ys, 1e-12) * 1.05;
  const px = v => { const f = (v - x0) / (x1 - x0 || 1); return L + (reverse ? 1 - f : f) * (w - L - 10); }, py = v => h - B - v / top * (h - B - 10);
  c.strokeStyle = css("--line"); c.fillStyle = css("--quiet"); c.lineWidth = 1;
  const v = steps(0, top, 5); c.textAlign = "right";
  for (const t of v.ticks) { c.beginPath(); c.moveTo(L, py(t)); c.lineTo(w - 10, py(t)); c.stroke(); c.fillText(t.toFixed(v.decimals), L - 5, py(t) + 4); }
  const u = steps(x0, x1, 8); c.textAlign = "center";
  if (x1 > x0) for (const t of u.ticks) c.fillText(t.toFixed(u.decimals), px(t), h - B + 14);
  c.fillText(x, (L + w) / 2, h - 4); c.save(); c.translate(10, (h - B) / 2); c.rotate(-Math.PI / 2); c.fillText(y, 0, 0); c.restore();
  c.strokeStyle = c.fillStyle = css("--accent"); c.lineWidth = 1.6; c.beginPath();
  ys.forEach((q, i) => i ? c.lineTo(px(xs[i]), py(q)) : c.moveTo(px(xs[i]), py(q))); c.stroke();
  if (dots) ys.forEach((q, i) => { c.beginPath(); c.arc(px(xs[i]), py(q), 2.2, 0, 7); c.fill(); });
}
