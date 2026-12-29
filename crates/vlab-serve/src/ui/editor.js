"use strict";
// The sequence editor: a project (parameters, blocks, loops), its history and the panels around it.
// The server turns the project into a Pulseq file; everything shown comes from reading that file.

const $ = id => document.getElementById(id);
const copy = v => JSON.parse(JSON.stringify(v));

/** make("button", {title: "x", onclick: f}, "text", child). Text never becomes HTML. */
function make(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    if (k === "data") Object.assign(e.dataset, v);
    else if (k === "style" || k.includes("-") || k === "role") e.setAttribute(k, v);
    else e[k] = v;
  }
  e.append(...children.filter(c => c !== null && c !== undefined));
  return e;
}

async function post(url, body) {
  let r;
  try { r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}); }
  catch { throw new Error("vlab no longer answers. Start it again with ‘vlab ui’; your work is kept in this browser."); }
  const d = await r.json();
  if (d.error) throw new Error(d.error);
  return d;
}

function store(key, value) {
  try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); }
  catch { return null; }   // no storage or no room: only the draft after a reload is lost
}

const state = {
  project: null, compiled: null, problem: null,
  picked: null,            // id of the selected block or loop
  folded: new Set(), past: [], future: [], clip: null,
  hardware: {scanner: "7t"}, templates: [],
};

/* ---------- The tree ---------- */

function* walk(items = state.project.items, depth = 0, parent = null) {
  for (let i = 0; i < items.length; i++) {
    const node = items[i];
    yield {node, depth, items, index: i, parent};
    if (node.type === "loop") yield* walk(node.items, depth + 1, node);
  }
}
const place = id => { for (const p of walk()) if (p.node.id === id) return p; return null; };
const blocksIn = node => node.type === "block" ? [node.id] : [...walk(node.items)].filter(p => p.node.type === "block").map(p => p.node.id);
const EVENTS = {rf: "RF", gx: "Gx", gy: "Gy", gz: "Gz", adc: "ADC"};
const partsOf = b => Object.keys(EVENTS).filter(k => b[k]);
const nameOf = n => n.name || (n.type === "loop" ? "Loop" : partsOf(n).map(k => EVENTS[k]).join(" + ") || "Delay");

function freshIds(node) {
  let top = 0; for (const p of walk()) top = Math.max(top, p.node.id);
  const give = n => { n.id = ++top; if (n.type === "loop") n.items.forEach(give); return n; };
  return give(node);
}

function freeVar() {
  const used = new Set([...state.project.params.map(p => p.name), ...[...walk()].map(p => p.node.var)]);
  return ["i", "j", "k", "m", "n", "p", "q"].find(v => !used.has(v)) || [...Array(999).keys()].map(i => "i" + i).find(v => !used.has(v));
}

/* ---------- Changes and history ---------- */

let lastKey = null, lastTime = 0;
/** Apply a change. Changes with the same key in quick succession undo as one. */
function change(key, act, {structure = true} = {}) {
  const now = Date.now(), joined = key && key === lastKey && now - lastTime < 1500;
  if (!joined) remember();
  lastKey = key; lastTime = now;
  act(state.project);
  if (structure) renderAll();
  compileSoon();
}
function remember() {
  state.past.push(JSON.stringify(state.project)); state.future = [];
  let size = 0;   // long imported files: keep fewer steps, not all of memory
  for (let i = state.past.length - 1; i >= 0; i--) { size += state.past[i].length; if (size > 6e7 || state.past.length - i > 300) { state.past.splice(0, i); break; } }
}
function travel(from, to) {
  if (!from.length) return;
  to.push(JSON.stringify(state.project)); state.project = JSON.parse(from.pop()); lastKey = null;
  if (state.picked && !place(state.picked)) state.picked = null;
  renderAll(); compileSoon(0);
}
const undo = () => travel(state.past, state.future), redo = () => travel(state.future, state.past);

function load(project, note) {
  const seen = new Set(); let twice = false;
  state.project = project;
  for (const p of walk(project.items)) { if (!p.node.id || seen.has(p.node.id)) twice = true; seen.add(p.node.id); }
  if (twice) { let id = 0; for (const p of walk()) p.node.id = ++id; }
  Object.assign(state, {past: [], future: [], picked: null, compiled: null, folded: new Set()});
  diagram.view = null; lastKey = null;
  renderAll(); banner(note || "", true); compileSoon(0);
}

/* ---------- Compiling ---------- */

let timer = 0, busy = false, again = false;
function compileSoon(wait = 110) { clearTimeout(timer); timer = setTimeout(compileNow, wait); }
async function compileNow() {
  if (busy) { again = true; return; }
  busy = true; again = false;
  const project = state.project;
  try {
    const d = await post("/api/editor/compile", {project, hardware: state.hardware});
    if (project === state.project || !state.compiled) {
      state.problem = d.problem || null;
      if (!d.problem) { state.compiled = d; showCompiled(); }
    }
    const draft = JSON.stringify(project); if (draft.length < 3e6) { store("vlab-project", draft); store("vlab-scanner", state.hardware.scanner); }
  } catch (e) { state.problem = {node: null, field: "", message: e.message}; }
  busy = false;
  showProblem(); hints(); renderRows();
  if (again) compileNow();
  document.body.dataset.ready = "1";
}

const usable = () => state.compiled && !state.problem;

function showCompiled() {
  const d = state.compiled, names = new Map();
  for (const p of walk()) names.set(p.node.id, nameOf(p.node));
  diagram.show(d.view, d.nodes, names); highlight(); renderChecks();
}

let noted = "";
function banner(text, info = false, id = null) {
  if (info) noted = text;
  const b = $("banner"); b.hidden = !text; b.className = info ? "info" : "";
  b.replaceChildren(text, ...(id ? [make("button", {onclick: () => pick(id)}, "Show")] : []),
    ...(info && text ? [make("button", {onclick: () => banner("", true)}, "Close")] : []));
}
function showProblem() {
  const p = state.problem;
  $("run").disabled = $("export").disabled = $("source").disabled = !usable();
  if (!p) return banner(noted, true);
  const at = p.node && place(p.node);
  const words = {params: "Parameter", fov_mm: "Field of view", matrix: "Matrix"}, [first, ...rest] = p.field.split(".");
  const where = at ? `${nameOf(at.node)}: ` : words[first] ? `${[words[first], ...rest].join(" ")}: ` : "";
  banner(`${where}${p.message}`, false, at && at.node.id !== state.picked ? at.node.id : null);
}

/* ---------- Selection ---------- */

function pick(id, block = -1) {
  state.picked = id ?? null;
  const p = id && place(id);
  if (p) for (const q of walk()) if (q.node.type === "loop" && q.node !== p.node && blocksInclude(q.node, id)) state.folded.delete(q.node.id);
  highlight(block); renderRows(true); renderInspector(); showProblem();
}
const blocksInclude = (loop, id) => [...walk(loop.items)].some(p => p.node.id === id);

function highlight(block = -1) {
  const p = state.picked && place(state.picked), d = diagram;
  d.picked = p ? new Set(blocksIn(p.node)) : null; d.pickedBlock = -1;
  if (p?.node.type === "block" && d.view) {
    if (block < 0) {   // the first repetition in sight, else the first of all
      const all = d.nodes.flatMap((n, i) => n === p.node.id ? [i] : []);
      block = all.find(i => d.view.start[i] >= d.t0 && d.view.start[i] < d.t1) ?? all[0] ?? -1;
      if (block >= 0 && (d.view.start[block] < d.t0 || d.view.start[block] >= d.t1)) d.window(d.view.start[block] - .1 * (d.t1 - d.t0), d.t1 - d.t0);
    }
    d.pickedBlock = block;
  }
  d.draw(); drawK();
}
function drawK() {
  if (state.compiled) drawKSpace($("kspace"), state.compiled.view, diagram.pickedBlock, $("kplane").value.split(",").map(Number),
    state.compiled.matrix.map((n, i) => n / 2 * 1000 / state.compiled.fov_mm[i]));
}

/* ---------- New parts ---------- */

const trapezoid = (size, value, flat = 1000) => ({shape: "trapezoid", [size]: value, rise: 200, flat, fall: 200});
const PIECES = [
  {key: "pulse", label: "RF pulse", color: "--rf", hint: "Hard pulse", make: () => ({name: "Pulse", rf: {shape: "block", flip: 90, duration: 0.5, use: "e"}}), event: ["rf"]},
  {key: "slice", label: "Slice pulse", color: "--rf", hint: "Excitation with its slice gradient", make: () => ({name: "Excite", rf: {shape: "sinc", flip: 90, duration: 2, delay: 200, use: "e", tbw: 4, window: .46}, gz: trapezoid("flat_area", 800, 2000)}), event: ["rf", "gz"]},
  {key: "refocus", label: "Refocus", color: "--rf", hint: "Refocusing pulse with its slice gradient", make: () => ({name: "Refocus", rf: {shape: "sinc", flip: 180, duration: 2, delay: 200, phase: 90, use: "r", tbw: 4, window: .46}, gz: trapezoid("flat_area", 800, 2000)}), event: ["rf", "gz"]},
  {key: "gradient", label: "Gradient", color: "--gx", hint: "Gradient lobe", make: () => ({name: "Gradient", gx: trapezoid("area", 100)}), event: ["gx"]},
  {key: "read", label: "Readout", color: "--adc", hint: "Samples under a read gradient", make: () => ({name: "Read", gx: trapezoid("flat_area", 64000 / 220, 1280), adc: {samples: 64, dwell: 20, delay: 200}}), event: ["gx", "adc"]},
  {key: "spoil", label: "Spoiler", color: "--gz", hint: "Spoiler along the slice", make: () => ({name: "Spoil", gz: trapezoid("area", 800, 2000)}), event: ["gz"]},
  {key: "delay", label: "Delay", color: "--quiet", hint: "Wait", make: () => ({name: "Wait", duration: 5})},
  {key: "block", label: "Empty block", color: "--quiet", hint: "Block to fill in yourself", make: () => ({name: "Block", duration: 1})},
  {key: "loop", label: "Loop", color: "--accent", hint: "Repeats what is inside", make: () => ({type: "loop", name: "Loop", var: freeVar(), count: 4, items: []})},
];
/** With a slice or a field of view among the parameters the new part follows them. */
function newPart(key) {
  const node = {type: "block", ...PIECES.find(p => p.key === key).make()};
  const has = n => state.project.params.some(p => p.name === n);
  if ((key === "slice" || key === "refocus") && has("slice")) node.gz.flat_area = has("tbw") ? "1000*tbw/slice" : "4000/slice";
  if ((key === "slice" || key === "refocus") && has("slice") && has("tbw")) node.rf.tbw = "tbw";
  if (key === "read" && has("nx") && has("fov")) { node.gx.flat_area = "1000*nx/fov"; node.adc.samples = "nx"; node.gx.flat = has("dwell") ? "nx*dwell" : "nx*20"; if (has("dwell")) node.adc.dwell = "dwell"; }
  return freshIds(node);
}

/** where: "before" | "after" | "into" a node, or the end of the sequence without one. */
function insert(node, target = state.picked, where) {
  change(null, project => {
    const p = target && place(target);
    if (!p) project.items.push(node);
    else if (where === "into" || (!where && p.node.type === "loop")) p.node.items.push(node);
    else p.items.splice(p.index + (where === "before" ? 0 : 1), 0, node);
    if (p) state.folded.delete(p.node.id);
    state.picked = node.id;
  });
}
function addEvents(target, key) {
  const part = newPart(key), piece = PIECES.find(p => p.key === key), node = place(target).node;
  if (!piece.event || piece.event.some(e => node[e])) return insert(part, target, "after");
  change(null, () => { for (const e of piece.event) node[e] = part[e]; if (partsOf(node).length) delete node.duration; state.picked = target; });
}
function remove(id = state.picked) {
  const p = id && place(id); if (!p) return;
  change(null, () => { p.items.splice(p.index, 1); state.picked = (p.items[p.index] || p.items[p.index - 1] || p.parent)?.id ?? null; });
}
function duplicate(id = state.picked) {
  const p = id && place(id); if (p) insert(freshIds(renameLoops(copy(p.node))), id, "after");
}
/** A copy placed inside its own loop would use the loop variable twice. */
function renameLoops(node) {
  if (node.type !== "loop") return node;
  const used = new Set([...walk()].map(p => p.node.var));
  if (used.has(node.var)) { const to = freeVar(); if (state.project.params.every(p => p.name !== to)) { renameIn(node.items, node.var, to); node.var = to; } }
  return node;
}
function wrap(id = state.picked) {
  const p = id && place(id); if (!p) return;
  change(null, () => { const l = freshIds({type: "loop", name: "Loop", var: freeVar(), count: 2, items: []}); p.items.splice(p.index, 1, l); l.items.push(p.node); state.picked = l.id; });
}
function move(id, target, where) {
  const from = place(id); if (!from || id === target || (from.node.type === "loop" && target && blocksInclude(from.node, target))) return;
  change(null, project => {
    from.items.splice(from.index, 1);
    const p = target && place(target);
    if (!p) project.items.push(from.node);
    else if (where === "into") p.node.items.push(from.node);
    else p.items.splice(p.index + (where === "after" ? 1 : 0), 0, from.node);
    state.picked = id;
  });
}

/* ---------- Names in formulas ---------- */

const TEXT_FIELDS = new Set(["name", "note", "unit", "type", "shape", "use", "var", "id", "definitions", "shapes", "extensions"]);
function renameIn(value, from, to) {
  const word = new RegExp(`(?<![A-Za-z0-9_.])${from}(?![A-Za-z0-9_])`, "g");
  const go = o => { for (const k of Object.keys(o)) {
    if (!Array.isArray(o) && TEXT_FIELDS.has(k)) continue;
    if (typeof o[k] === "string") o[k] = o[k].replace(word, to); else if (o[k] && typeof o[k] === "object") go(o[k]);
  } };
  go(value);
}
/** A parameter may use another one anywhere in the list; the file wants the used one first. */
function sortParams(project) {
  const list = project.params, names = new Map(list.map(p => [p.name, p])), done = new Set(), open = new Set(), out = [];
  const visit = p => {
    if (done.has(p) || open.has(p)) return; open.add(p);
    if (typeof p.value === "string") for (const w of p.value.match(/[A-Za-z_]\w*/g) || []) if (names.has(w)) visit(names.get(w));
    open.delete(p); done.add(p); out.push(p);
  };
  list.forEach(visit); project.params = out;
}

/* ---------- Tree panel ---------- */

const ROW = 24; let flat = [], carried = null;
function renderRows(reveal = false) {
  if (!state.project) return;
  flat = []; const go = (items, depth) => items.forEach(node => { flat.push({node, depth}); if (node.type === "loop" && !state.folded.has(node.id)) go(node.items, depth + 1); });
  go(state.project.items, 0);
  const tree = $("tree"), rows = $("rows"); rows.style.height = `${flat.length * ROW + 30}px`;
  const at = flat.findIndex(r => r.node.id === state.picked);
  if (reveal && at >= 0) { if (at * ROW < tree.scrollTop) tree.scrollTop = at * ROW; else if ((at + 1) * ROW > tree.scrollTop + tree.clientHeight) tree.scrollTop = (at + 1) * ROW - tree.clientHeight; }
  const a = Math.max(0, Math.floor(tree.scrollTop / ROW) - 5), b = Math.min(flat.length, a + Math.ceil((tree.clientHeight || 600) / ROW) + 10);
  rows.replaceChildren(...flat.slice(a, b).map(({node, depth}, i) => {
    const loop = node.type === "loop", values = state.compiled?.values[node.id];
    const count = values?.count, note = loop ? (count ? `× ${show(count[0], 6)}` : "") : values?.duration_ms ? `${show(values.duration_ms[0])}${values.duration_ms[1] !== values.duration_ms[2] ? "…" : ""} ms` : "";
    const row = make("div", {className: "row", draggable: true, role: "treeitem", "aria-level": depth + 1, "aria-selected": node.id === state.picked, data: {id: node.id},
      style: `top:${(a + i) * ROW}px;padding-left:${4 + depth * 14}px`},
      loop ? make("span", {className: "fold", textContent: state.folded.has(node.id) ? "▸" : "▾"}) : null,
      make("span", {className: "label", textContent: nameOf(node)}),
      ...(loop ? [] : partsOf(node).map(k => make("i", {className: "chip", title: EVENTS[k], style: `background:var(--${k})`}))),
      make("span", {className: "times", textContent: note}));
    row.classList.toggle("picked", node.id === state.picked);
    row.classList.toggle("faulty", state.problem?.node === node.id);
    return row;
  }));
}

function setUpTree() {
  const tree = $("tree"), idOf = e => +e.target.closest?.(".row")?.dataset.id || null;
  tree.addEventListener("scroll", () => { if (!carried) renderRows(); });
  new ResizeObserver(() => renderRows()).observe(tree);
  tree.addEventListener("click", e => {
    const id = idOf(e);
    if (e.target.className === "fold") { state.folded.has(id) ? state.folded.delete(id) : state.folded.add(id); return renderRows(); }
    pick(id);
  });
  tree.addEventListener("dblclick", e => { if (idOf(e)) fitPicked(); });
  tree.addEventListener("dragstart", e => { carried = {id: idOf(e)}; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", "part"); });
  const side = e => {
    const row = e.target.closest?.(".row"); if (!row) return {id: null};
    const r = row.getBoundingClientRect(), f = (e.clientY - r.top) / r.height, node = place(+row.dataset.id).node;
    const into = node.type === "loop" || (carried.piece && PIECES.find(p => p.key === carried.piece).event);
    return {row, id: node.id, where: into && f > .28 && f < .72 ? "into" : f < .5 ? "before" : "after"};
  };
  const clear = () => tree.querySelectorAll(".drop-before,.drop-after,.drop-into").forEach(r => r.classList.remove("drop-before", "drop-after", "drop-into"));
  tree.addEventListener("dragover", e => { if (!carried) return; e.preventDefault(); clear(); const s = side(e); s.row?.classList.add(`drop-${s.where}`); });
  tree.addEventListener("dragleave", clear);
  tree.addEventListener("drop", e => {
    if (!carried) return; e.preventDefault(); e.stopPropagation(); clear();
    const s = side(e), c = carried; carried = null;
    if (c.id) return move(c.id, s.id, s.where);
    if (s.where === "into" && place(s.id).node.type === "block") return addEvents(s.id, c.piece);
    state.picked = null; insert(newPart(c.piece), s.id, s.where);
  });
  document.addEventListener("dragend", () => { carried = null; clear(); $("diagram").classList.remove("drop"); renderRows(); });

  $("palette").append(...PIECES.map(p => make("button", {draggable: true, title: `${p.hint}. Click to add after the selection, or drag into place.`, style: `border-left-color:var(${p.color})`, data: {piece: p.key},
    onclick: () => insert(newPart(p.key)), ondragstart: e => { carried = {piece: p.key}; e.dataTransfer.effectAllowed = "copy"; e.dataTransfer.setData("text/plain", "part"); }}, p.label)));
  const d = $("diagram");
  d.addEventListener("dragover", e => { if (carried) { e.preventDefault(); d.classList.add("drop"); } });
  d.addEventListener("dragleave", () => d.classList.remove("drop"));
  d.addEventListener("drop", e => {
    if (!carried) return; e.preventDefault(); e.stopPropagation(); d.classList.remove("drop");
    const c = carried, id = diagram.nodeAt(e) ?? null; carried = null;
    c.id ? move(c.id, id, "after") : insert(newPart(c.piece), id, "after");
  });
}

/* ---------- Parameters ---------- */

/** What is typed: a number stays a number, the rest is a formula. */
const typed = text => { const t = text.trim(); return /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) ? Number(t) : t; };

function renderParams() {
  const list = state.project.params;
  $("params").replaceChildren(...list.map((p, i) => {
    const row = make("div", {className: "param", title: p.note || ""});
    const key = make("input", {className: "key", value: p.name, spellcheck: false, "aria-label": "Name of the parameter"});
    key.onchange = () => {
      const from = p.name, to = key.value.trim(); if (!to || to === from) { key.value = from; return; }
      const taken = list.some(q => q !== p && q.name === to) || [...walk()].some(q => q.node.var === to);
      if (taken) { key.value = from; return banner(`The name ‘${to}’ is already in use.`, true); }
      change(null, project => { p.name = to; renameIn({params: project.params, items: project.items, fov_mm: project.fov_mm, matrix: project.matrix}, from, to); });
    };
    const value = make("input", {className: "value", spellcheck: false, "aria-label": `Value of ${p.name}`, data: {param: i}});
    value.onfocus = () => { value.value = p.value; value.select(); };
    value.oninput = () => change(`param-${i}`, () => { p.value = typed(value.value); }, {structure: false});
    value.onblur = () => { const before = state.project.params.map(q => q.name).join(); sortParams(state.project); if (state.project.params.map(q => q.name).join() !== before) { renderParams(); compileSoon(0); } hints(); };
    const unit = make("input", {className: "unit", value: p.unit || "", "aria-label": "Unit"});
    unit.onchange = () => change(null, () => { p.unit = unit.value; }, {structure: false});
    row.append(key, value, unit, make("button", {title: "Remove", "aria-label": `Remove ${p.name}`, onclick: () => change(null, project => { project.params.splice(project.params.indexOf(p), 1); })}, "×"));
    return row;
  }));
}

/* ---------- Inspector ---------- */

const RF_SHAPES = {block: "Block", sinc: "Sinc", gauss: "Gaussian", sech: "Hyperbolic secant", formula: "Formula"};
const USES = {e: "Excitation", r: "Refocusing", i: "Inversion", s: "Saturation", p: "Preparation", o: "Other", u: "Unknown"};
const F = (key, label, unit = "", title = "", extra = {}) => ({key, label, unit, title, ...extra});
const REPEAT = "A formula that is 0 leaves the event out in that repetition; the block keeps its length.";
const PULSE = [F("flip", "Flip angle", "°"), F("b1_ut", "Peak B1", "µT", "Leave empty to let the flip angle set the amplitude", {optional: true}), F("duration", "Duration", "ms"), F("delay", "Delay", "µs", "", {base: 0}), F("phase", "Phase", "°", "", {base: 0}), F("freq", "Offset", "Hz", "", {base: 0}), F("when", "Play if", "", REPEAT, {base: 1})];
const RF_FIELDS = {
  block: PULSE, sinc: [F("tbw", "Time × BW", "", "Time-bandwidth product"), F("window", "Window", "", "0 for none, 0.46 for Hamming, 0.5 for Hann"), ...PULSE], gauss: [F("tbw", "Time × BW", "", "Time-bandwidth product"), ...PULSE],
  sech: [F("beta", "Beta", "", "Steepness, for x from −1 to 1"), F("mu", "Mu", "", "Width of the frequency sweep"), ...PULSE.map(f => f.key === "b1_ut" ? {...f, optional: false, title: "Adiabatic pulses need a peak amplitude"} : f).filter(f => f.key !== "flip")],
  formula: [F("amplitude", "Amplitude", "", "Formula of x, from −1 to 1 over the pulse"), F("phase_curve", "Phase curve", "°", "Formula of x, from −1 to 1"), ...PULSE],
  imported: [F("amplitude_hz", "Amplitude", "Hz"), F("freq_hz", "Offset", "Hz"), F("phase_rad", "Phase", "rad")],
};
const RF_DEFAULTS = {tbw: 4, window: .46, beta: 5.3, mu: 5, amplitude: "cos(pi*x/2)", phase_curve: 0};
const TIMES = [F("rise", "Ramp up", "µs"), F("flat", "Plateau", "µs"), F("fall", "Ramp down", "µs"), F("delay", "Delay", "µs", "", {base: 0}), F("when", "Play if", "", REPEAT, {base: 1})];
const G_FIELDS = {
  trapezoid: TIMES,
  formula: [F("amplitude", "Amplitude", "mT/m", "Formula of the time t in ms since the start"), F("duration", "Duration", "ms"), F("delay", "Delay", "µs", "", {base: 0}), F("when", "Play if", "", REPEAT, {base: 1})],
  imported: [F("amplitude_hz_per_m", "Amplitude", "Hz/m")],
};
const SIZES = {amplitude: ["Amplitude", "mT/m"], area: ["Area", "1/m"], flat_area: ["Plateau area", "1/m"]};
const ADC_FIELDS = [F("samples", "Samples"), F("dwell", "Dwell time", "µs"), F("delay", "Delay", "µs", "", {base: 0}), F("phase", "Phase", "°", "", {base: 0}), F("freq", "Offset", "Hz", "", {base: 0}), F("when", "Play if", "", REPEAT, {base: 1})];

/** One line: label, input, unit, and below it the value of a formula or what is wrong. */
function field(owner, f, path, node) {
  const v = owner[f.key], id = `f-${path}`.replace(/\W/g, "-");
  const input = make("input", {id, value: v ?? (f.optional ? "" : f.base ?? ""), placeholder: f.placeholder || (f.optional ? "automatic" : ""), spellcheck: false, title: f.title || "", autocomplete: "off"});
  input.oninput = () => change(`${node?.id}-${path}`, () => {
    if (f.optional && !input.value.trim()) delete owner[f.key]; else owner[f.key] = f.text ? input.value : typed(input.value);
  }, {structure: false});
  if (f.text) input.addEventListener("change", () => { renderRows(); });
  return make("label", {className: `field${f.unit ? "" : " wide"}`, title: f.title || "", htmlFor: id, data: {path, node: node?.id ?? ""}}, make("span", {}, f.label), input, f.unit ? make("i", {}, f.unit) : null, make("div", {className: "hint"}));
}
const choose = (label, options, value, act) => {
  const s = make("select", {"aria-label": label}, ...Object.entries(options).map(([k, t]) => make("option", {value: k, selected: k === value}, t)));
  s.onchange = () => act(s.value);
  return make("label", {className: "field wide"}, make("span", {}, label), s);
};
const button = (text, title, act) => make("button", {title, onclick: act}, text);

function eventPanel(node, key) {
  const e = node[key], box = make("div", {className: "event"});
  const on = make("input", {type: "checkbox", checked: !!e});
  on.onchange = () => change(null, () => {
    if (!on.checked) { delete node[key]; if (!partsOf(node).length && node.duration === undefined) node.duration = 1; return; }
    node[key] = key === "rf" ? {shape: "block", flip: 90, duration: .5, use: "e"} : key === "adc" ? {samples: 64, dwell: 20} : trapezoid("area", 100);
    delete node.duration;
  });
  box.append(make("label", {}, on, make("span", {className: "dot", style: `background:var(--${key})`}), {rf: "RF pulse", gx: "Gradient x", gy: "Gradient y", gz: "Gradient z", adc: "Readout"}[key]));
  if (!e) return box;
  const fields = list => box.append(...list.map(f => field(e, f, `${key}.${f.key}`, node)));
  if (key === "adc") { fields(ADC_FIELDS); return box; }
  const shapes = key === "rf" ? RF_SHAPES : {trapezoid: "Trapezoid", formula: "Formula"};
  box.append(choose("Shape", e.shape === "imported" ? {imported: "From the file", ...shapes} : shapes, e.shape, to => change(null, () => { node[key] = reshape(key, e, to, node); })));
  if (key === "rf") {
    box.append(choose("Use", USES, e.use, u => change(null, () => { e.use = u; })));
    fields(RF_FIELDS[e.shape]);
  } else if (e.shape === "trapezoid") {
    const size = Object.keys(SIZES).find(s => s in e);
    box.append(choose("Set by", Object.fromEntries(Object.entries(SIZES).map(([k, [t]]) => [k, t])), size, to => resize(node, key, size, to)));
    fields([F(size, ...SIZES[size]), ...TIMES]);
  } else fields(G_FIELDS[e.shape]);
  box.append(make("div", {className: "field wide", data: {summary: key, node: node.id}}, make("span", {}, "Result"), make("span", {className: "hint"})));
  return box;
}

function reshape(key, old, to, node) {
  const v = state.compiled?.values[node.id] || {}, first = k => v[`${key}.${k}`]?.[0];
  if (key === "rf") {
    const keep = {shape: to, flip: old.flip ?? +(first("flip") ?? 90).toFixed(3), duration: old.duration ?? +((first("duration_us") ?? 1000) / 1000).toFixed(4), delay: old.delay ?? 0, phase: old.phase ?? 0, freq: old.freq ?? old.freq_hz ?? 0, use: old.use, when: old.when ?? 1};
    for (const f of RF_FIELDS[to]) if (f.key in RF_DEFAULTS) keep[f.key] = old.shape !== "imported" && f.key in old ? old[f.key] : RF_DEFAULTS[f.key];
    if (to === "sech") keep.b1_ut = old.b1_ut ?? 15; else if (old.b1_ut !== undefined && old.shape !== "sech") keep.b1_ut = old.b1_ut;
    return keep;
  }
  const amplitude = +(first("amplitude") ?? 10).toPrecision(4), us = first("duration_us") ?? 1000;
  if (to === "formula") return {shape: "formula", amplitude: `${amplitude}*sin(pi*t/${us / 1000})`, duration: us / 1000, delay: old.delay ?? 0, when: old.when ?? 1};
  const ramp = Math.min(200, Math.floor(us / 30) * 10);
  return {shape: "trapezoid", amplitude, rise: ramp, flat: Math.max(0, us - 2 * ramp), fall: ramp, delay: old.delay ?? 0, when: old.when ?? 1};
}

/** Another way to give the size, with the same gradient as result. */
function resize(node, key, from, to) {
  const v = state.compiled?.values[node.id], get = k => v?.[`${key}.${k}`]?.[0];
  if (!usable() || get("flat_us") === undefined) { renderInspector(); return banner("First repair the mistake above; the size follows from the timing.", true); }
  const per = {amplitude: 1, area: 0.0425774785 * (get("flat_us") + (get("rise_us") + get("fall_us")) / 2), flat_area: 0.0425774785 * get("flat_us")};
  if (!per[to]) { renderInspector(); return banner("Without a plateau there is no plateau area.", true); }
  const ratio = +(per[to] / per[from]).toPrecision(9);
  change(null, () => {
    const e = node[key], old = e[from]; delete e[from];
    node[key] = {shape: "trapezoid", [to]: typeof old === "number" ? +(old * ratio).toPrecision(9) : `(${old})*${ratio}`, ...e};
  });
}

function renderInspector() {
  const box = $("inspector"), p = state.picked && place(state.picked), project = state.project;
  const focus = document.activeElement?.closest?.("#inspector") && document.activeElement.id;
  if (!p) {
    const fov = (i, label) => field(project.fov_mm, F(i, label, "mm"), `fov_mm.${i}`), cells = (i, label) => field(project.matrix, F(i, label), `matrix.${i}`);
    box.replaceChildren(make("h2", {}, "Sequence"),
      field(project, F("field_t", "Field", "T"), "field_t"), fov(0, "FOV x"), fov(1, "FOV y"), fov(2, "Slice"), cells(0, "Matrix x"), cells(1, "Matrix y"),
      make("p", {className: "quiet"}, "Every number may be a formula with parameters, loop counters and functions such as sin, sqrt, mod and if. The field of view and matrix also set the grid of the virtual scan."),
      make("p", {className: "quiet"}, "Select a part in the structure or the diagram to change it. Drag its squares to change amplitude or length. Scroll to zoom, drag to move."),
      make("p", {className: "quiet"}, "Delete removes, ⌘D duplicates, ⌘C and ⌘V copy, ⌘Z takes back. On other systems use Ctrl for ⌘."));
  } else {
    const n = p.node, loop = n.type === "loop";
    box.replaceChildren(make("h2", {}, loop ? "Loop" : "Block"),
      make("div", {className: "actions"}, button("Duplicate", "Ctrl or ⌘ D", () => duplicate()), button("Loop", "Put this inside a new loop", () => wrap()), button("Remove", "Delete", () => remove())),
      field(n, F("name", "Name", "", "", {text: true}), "name", n));
    if (loop) {
      const name = field(n, F("var", "Counter", "", "Runs from 0 in the formulas inside", {text: true}), "var", n), input = name.querySelector("input");
      input.oninput = null;
      input.onchange = () => { const to = input.value.trim(); if (to && to !== n.var) change(null, () => { renameIn(n.items, n.var, to); n.var = to; }); };
      box.append(field(n, F("count", "Repeats"), "count", n), name);
      if (!n.items.length) box.append(make("p", {className: "quiet"}, "Drag parts into this loop, or select it and click a part to add."));
    } else {
      box.append(field(n, F("duration", "Duration", "ms", "Empty: as long as its longest event", {optional: true}), "duration", n));
      for (const key of Object.keys(EVENTS)) box.append(eventPanel(n, key));
    }
  }
  if (focus) $(focus)?.focus();
  hints();
}

const ALIAS = {"rf.duration": ["rf.duration_us", 1e-3], "rf.delay": ["rf.delay_us", 1], "adc.delay": ["adc.delay_us", 1], duration: ["duration_ms", 1]};
for (const g of AXES) { for (const k of ["rise", "flat", "fall", "delay"]) ALIAS[`${g}.${k}`] = [`${g}.${k}_us`, 1]; ALIAS[`${g}.duration`] = [`${g}.duration_us`, 1e-3]; }
const range = (v, scale = 1) => !v ? "" : v[1] === v[2] ? show(v[0] * scale, 4) : `${show(v[1] * scale, 4)} to ${show(v[2] * scale, 4)}`;

/** Values of formulas, warnings and mistakes at the fields they belong to. */
function hints() {
  if (!state.project) return;
  const c = state.compiled, problem = state.problem;
  for (const box of document.querySelectorAll("#inspector .field[data-path]")) {
    const {path, node} = box.dataset, hint = box.querySelector(".hint"), input = box.querySelector("input");
    const wrong = problem && String(problem.node ?? "") === node && (problem.field === path || (!node && path.startsWith(problem.field) && problem.field));
    const warning = c?.warnings.find(w => String(w.node ?? "") === node && w.field === path);
    const [name, scale] = ALIAS[path] || [path, 1];
    let text = "";
    if (wrong) text = problem.message;
    else if (warning) text = warning.message;
    else if (node && isNaN(input.value) && c?.values[node]?.[name]) text = `= ${range(c.values[node][name], scale)}`;
    else if (node && path === "duration" && !input.value && c?.values[node]) text = `= ${range(c.values[node].duration_ms)}`;
    else if (!node && isNaN(input.value) && c && /^(fov_mm|matrix)/.test(path)) { const [k, i] = path.split("."); text = `= ${show(c[k][i], 5)}`; }
    hint.textContent = text; hint.classList.toggle("wrong", !!wrong); input.classList.toggle("wrong", !!wrong);
  }
  for (const box of document.querySelectorAll("#inspector [data-summary]")) {
    const key = box.dataset.summary, v = c?.values[box.dataset.node] || {}, get = k => v[`${key}.${k}`];
    const parts = key === "rf" ? [["b1_ut", "µT peak"], ["flip", "°"]] : [["amplitude", "mT/m"], ["area", "1/m"]];
    box.querySelector(".hint").textContent = parts.filter(([k]) => get(k)).map(([k, u]) => `${range(get(k))} ${u}`.replace(" °", "°")).join(", ");
  }
  state.project.params.forEach((p, i) => {
    const input = document.querySelector(`[data-param="${i}"]`); if (!input) return;
    const formula = typeof p.value === "string", v = c?.params[i], wrong = problem?.field === `params.${p.name}`;
    if (document.activeElement !== input) input.value = formula && v !== undefined && !wrong ? show(v, 5) : p.value;
    input.classList.toggle("formula", formula); input.classList.toggle("wrong", !!wrong);
    input.title = wrong ? problem.message : [p.note, formula ? `= ${p.value}` : ""].filter(Boolean).join("\n");
  });
}

/* ---------- Timing and limits ---------- */

const LIMITS = {b1_peak: "Peak B1", sar_head_10s: "Head SAR, 10 s", sar_head_360s: "Head SAR, 6 min", b1_rms: "RMS B1", rf_duty_cycle: "RF duty cycle", gradient: "Gradient", slew: "Slew rate", gradient_rms: "RMS gradient", gradient_duty_cycle: "Gradient duty", acoustic_band: "Acoustic bands", pns: "Nerve stimulation", tr_dead_time: "RF ringdown"};
function renderChecks() {
  const d = state.compiled, t = d.view.timing, s = d.safety, long = d.view.duration_ms;
  const tr = t.tr_ms && (Math.abs(t.tr_ms[1] - t.tr_ms[0]) < 1e-3 ? show(t.tr_ms[0], 4) : `${show(t.tr_ms[0], 4)}–${show(t.tr_ms[1], 4)}`);
  const cells = [["TE", t.te_ms != null && `${show(t.te_ms, 4)} ms`], ["TR", tr && `${tr} ms`], ["TI", t.ti_ms != null && `${show(t.ti_ms, 4)} ms`], ["Total", long >= 1000 ? `${show(long / 1000, 4)} s` : `${show(long, 4)} ms`], ["Excitations", t.excitations], ["Readouts", t.readouts], ["Samples", t.samples], ["Blocks", d.nodes.length]];
  $("timing").replaceChildren(...cells.filter(c => c[1] || c[1] === 0).map(([k, v]) => make("div", {}, make("span", {}, k), make("div", {}, String(v)))));
  const verdict = {not_rejected: "Within the limits checked", rejected: "Over a limit", not_assessed: "Not fully assessed"}[s.verdict] || s.verdict;
  const rows = s.margins.map(m => {
    const r = m.ratio, over = r === null || r > 1 + 1e-9;
    return make("div", {className: `margin${over ? " over" : ""}`}, make("span", {}, LIMITS[m.limit] || m.limit.replaceAll("_", " ")), make("span", {className: "bar"}, make("i", {style: `width:${over ? 100 : Math.max(0, r) * 100}%`})), make("b", {}, r === null ? "–" : `${r < .095 ? (r * 100).toFixed(1) : Math.round(r * 100)}%`));
  });
  const list = (title, items) => items.length ? make("details", {}, make("summary", {}, title), make("ul", {}, ...items.map(i => make("li", {}, i)))) : null;
  const named = w => { const p = w.node && place(w.node); return `${p ? nameOf(p.node) + ": " : ""}${w.message}`; };
  const parts = [make("span", {className: `verdict ${s.verdict}`}, verdict), ...rows, s.verdict === "rejected" ? null : list("Remarks of the safety check (in Dutch)", s.reasons), list(`${d.warnings.length} times moved to the raster`, d.warnings.map(named))];
  $("limits").replaceChildren(...parts.filter(Boolean));
}

/* ---------- Direct changes in the diagram ---------- */

let held = null;
/** The literal number behind a value: the field itself or the one parameter it names. */
function handle(owner, key) {
  const v = owner[key];
  if (typeof v === "number") return {get: () => owner[key], set: x => { owner[key] = x; }};
  const p = state.project.params.find(q => q.name === String(v).trim());
  return p && typeof p.value === "number" ? {get: () => p.value, set: x => { p.value = x; }} : null;
}
const noHandle = name => banner(`The ${name} follows from a formula. Change the formula or its parameters.`, true);
function dragAmplitude(phase, track, block, factor) {
  if (phase === "end") { held = null; renderAll(); return; }
  if (phase === "start") {
    const node = place(diagram.nodes[block])?.node, e = node?.[track]; if (!e) return;
    const key = track === "rf" ? (e.shape === "imported" ? "amplitude_hz" : e.b1_ut !== undefined ? "b1_ut" : "flip") : e.shape === "imported" ? "amplitude_hz_per_m" : Object.keys(SIZES).find(s => s in e);
    const h = key && handle(e, key); if (!h) { held = null; return noHandle(key === "flip" ? "flip angle" : "amplitude"); }
    remember(); lastKey = null; held = {h, from: h.get()};
  }
  if (!held) return;
  held.h.set(+(held.from * (track === "rf" ? Math.max(0, factor) : factor)).toPrecision(3)); compileSoon(25); hintsOfDrag();
}
function dragLength(phase, block, ms) {
  if (phase === "end") { held = null; renderAll(); return; }
  const node = place(diagram.nodes[block])?.node; if (!node) return;
  if (phase === "start") {
    const floor = state.compiled.values[node.id]?.events_ms?.[2] ?? 0;
    if (node.duration !== undefined && !handle(node, "duration")) { held = null; return noHandle("length"); }
    remember(); lastKey = null; if (node.duration === undefined) node.duration = +ms.toFixed(2);
    held = {h: handle(node, "duration"), floor};
  }
  if (held) { held.h.set(Math.max(+ms.toFixed(ms > 100 ? 1 : 2), Math.ceil(held.floor * 100 - 1e-6) / 100)); compileSoon(25); hintsOfDrag(); }
}
/** Show the new number in the panels without rebuilding them. */
function hintsOfDrag() {
  for (const box of document.querySelectorAll("#inspector .field[data-path]")) {
    const p = place(+box.dataset.node); if (!p) continue;
    const v = box.dataset.path.split(".").reduce((o, k) => o?.[k], p.node), input = box.querySelector("input");
    if (v !== undefined) input.value = v;
  }
}

function fitPicked() {
  const d = diagram, p = state.picked && place(state.picked); if (!p || !d.view) return d.fit();
  if (d.pickedBlock >= 0) return d.fitBlocks(d.pickedBlock, d.pickedBlock);
  const set = new Set(blocksIn(p.node)), a = d.nodes.findIndex(n => set.has(n)); if (a < 0) return;
  let b = a; while (b + 1 < d.nodes.length && set.has(d.nodes[b + 1])) b++;
  d.fitBlocks(a, b);
}

/* ---------- Files ---------- */

function download(text, name, type = "text/plain") {
  const a = make("a", {href: URL.createObjectURL(new Blob([text], {type})), download: name});
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
const fileName = ext => `${(state.project.name || "sequence").trim().replace(/[^\w.-]+/g, "_").toLowerCase()}.${ext}`;
const saveProject = () => download(JSON.stringify(state.project, null, 1), fileName("json"), "application/json");

async function openFile(file) {
  try {
    const text = await file.text();
    if (/^\s*\{/.test(text)) {
      const project = JSON.parse(text);
      if (!Array.isArray(project.items) || project.format !== 1) throw new Error("this JSON file holds no sequence project");
      // The server checks every field before the current work makes way.
      await post("/api/editor/compile", {project});
      return load({name: "", params: [], ...project});
    }
    const d = await post("/api/editor/import", {seq_text: text, field_t: state.project.field_t});
    if (!d.project.name) d.project.name = file.name.replace(/\.seq$/i, "");
    load(d.project, d.notes.join(" "));
  } catch (e) { banner(`${file.name} was not opened: ${e.message}`, true); }
}

/* ---------- Everything together ---------- */

function renderAll() {
  if (document.activeElement !== $("name")) $("name").value = state.project.name;
  $("undo").disabled = !state.past.length; $("redo").disabled = !state.future.length;
  renderRows(); renderParams(); renderInspector(); highlight();
}

function theme(name) { document.documentElement.dataset.theme = name; store("vlab-theme", name); diagram?.draw(); drawK(); window.dispatchEvent(new Event("vlab-theme")); }
function tab(name) {
  for (const b of document.querySelectorAll("#tabs button")) b.setAttribute("aria-selected", b.dataset.tab === name);
  for (const p of document.querySelectorAll(".pane")) p.hidden = p.id !== `pane-${name}`;
  window.dispatchEvent(new Event("vlab-tab"));
}

var diagram = null;
async function start() {
  const wish = new URLSearchParams(location.search);
  document.documentElement.dataset.theme = wish.get("theme") || store("vlab-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  diagram = new Diagram($("diagram"), $("overview"), {pick, drag: dragAmplitude, stretch: dragLength, hover: t => { $("hover").textContent = t; }});
  new ResizeObserver(drawK).observe($("kspace"));
  setUpTree();
  $("theme").onclick = () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("tabs").onclick = e => e.target.dataset.tab && tab(e.target.dataset.tab);
  $("undo").onclick = undo; $("redo").onclick = redo;
  $("fit").onclick = () => diagram.fit(); $("fit-tr").onclick = () => diagram.fitTR(); $("fit-block").onclick = fitPicked;
  $("kplane").onchange = drawK;
  $("name").oninput = () => change("name", p => { p.name = $("name").value; }, {structure: false});
  $("add-param").onclick = () => {
    const names = new Set([...state.project.params.map(p => p.name), ...[...walk()].map(p => p.node.var)]);
    let i = 1; while (names.has(`p${i}`)) i++;
    change(null, p => { p.params.push({name: `p${i}`, value: 1, unit: "", note: ""}); });
    const key = $("params").lastElementChild.querySelector(".key"); key.focus(); key.select();
  };
  $("save").onclick = saveProject; $("export").onclick = () => usable() && download(state.compiled.seq_text, fileName("seq"));
  $("open").onclick = () => $("file").click();
  $("file").onchange = () => { if ($("file").files[0]) openFile($("file").files[0]); $("file").value = ""; };
  $("source").onclick = () => { $("file-text").textContent = state.compiled.seq_text.length > 2e6 ? state.compiled.seq_text.slice(0, 2e6) + "\n… (export the file to see the rest)" : state.compiled.seq_text; $("file-view").showModal(); };
  $("close-file").onclick = () => $("file-view").close();
  $("copy").onclick = () => navigator.clipboard.writeText(state.compiled.seq_text).then(() => { $("copy").textContent = "Copied"; setTimeout(() => { $("copy").textContent = "Copy"; }, 1500); });
  $("scanner").onchange = () => { if ($("scanner").value === "custom") return $("own-hardware").showModal(); state.hardware = {scanner: $("scanner").value}; compileSoon(0); };
  $("own-cancel").onclick = () => $("own-hardware").close();
  $("own-hardware").addEventListener("close", () => { $("scanner").value = state.hardware.scanner; });
  $("own-apply").onclick = async () => {
    try {
      const own = {scanner: "custom"};
      if ($("own-coil").value.trim()) own.coil = JSON.parse($("own-coil").value);
      if ($("own-gradients").value.trim()) own.gradients = JSON.parse($("own-gradients").value);
      await post("/api/editor/compile", {project: state.project, hardware: own});
      state.hardware = own; $("own-error").textContent = ""; $("own-hardware").close(); compileSoon(0);
    } catch (e) { $("own-error").textContent = e.message; }
  };
  $("new").onchange = () => { const t = state.templates.find(x => x.key === $("new").value); $("new").value = ""; if (t) { fitTo(t); replaceBy(copy(t.project)); } };
  document.addEventListener("dragover", e => { if (e.dataTransfer.types.includes("Files")) e.preventDefault(); });
  document.addEventListener("drop", e => { if (e.dataTransfer.files.length) { e.preventDefault(); openFile(e.dataTransfer.files[0]); } });
  document.addEventListener("keydown", keys);

  const empty = {key: "empty", project: {format: 1, name: "New sequence", field_t: 7, fov_mm: ["fov", "fov", "slice"], matrix: ["nx", "ny"], params: [{name: "fov", value: 220, unit: "mm", note: "Field of view"}, {name: "nx", value: 64, unit: "", note: "Samples per readout"}, {name: "ny", value: 64, unit: "", note: "Phase-encoding steps"}, {name: "slice", value: 5, unit: "mm", note: "Slice thickness"}], items: []}};
  state.templates = [...await (await fetch("/api/editor/templates")).json(), empty];
  $("new").append(...state.templates.map(t => make("option", {value: t.key}, t.key === "empty" ? "Empty sequence" : t.project.name)));
  let draft = null;
  if (!wish.has("template")) try { draft = JSON.parse(store("vlab-project")); } catch { /* damaged draft: start afresh */ }
  if (!Array.isArray(draft?.items) || !Array.isArray(draft?.params)) draft = null;
  const first = state.templates.find(t => t.key === wish.get("template")) || state.templates[0];
  if (!draft) fitTo(first);
  else if ([...$("scanner").options].some(o => o.value === store("vlab-scanner") && o.value !== "custom")) { state.hardware = {scanner: store("vlab-scanner")}; $("scanner").value = state.hardware.scanner; }
  load(draft || copy(first.project));
  const h = await (await fetch("/api/health")).json();
  $("health").textContent = `${h.version} · ${h.threads} threads`;
}

/** The scanner and the object that a template was made for. */
function fitTo(template) {
  if (!template.scanner) return;
  state.hardware = {scanner: template.scanner}; $("scanner").value = template.scanner;
  $("scan-form").elements.phantom.value = template.phantom; $("scan-form").elements.slice.value = template.points;
}

/** A new sequence takes the place of the old one, and undo brings that back. */
function replaceBy(project) {
  const past = [...state.past, JSON.stringify(state.project)];
  load(project); state.past = past; renderAll();
}

function keys(e) {
  const mod = e.metaKey || e.ctrlKey, k = e.key.toLowerCase();
  if (mod && k === "s") { e.preventDefault(); return saveProject(); }
  if ($("pane-sequence").hidden || document.querySelector("dialog[open]") || e.target.matches("input, select, textarea")) return;
  const stop = () => e.preventDefault();
  if (mod && k === "z") { stop(); return e.shiftKey ? redo() : undo(); }
  if (mod && k === "y") { stop(); return redo(); }
  if (mod && k === "d") { stop(); return duplicate(); }
  if (mod && k === "c" && state.picked && !String(getSelection())) { state.clip = copy(place(state.picked).node); return; }
  if (mod && k === "v" && state.clip) { stop(); return insert(freshIds(renameLoops(copy(state.clip)))); }
  if (mod || e.altKey) return;
  if (k === "delete" || k === "backspace") { stop(); return remove(); }
  if (k === "escape") return pick(null);
  const at = flat.findIndex(r => r.node.id === state.picked);
  if (k === "arrowdown" || k === "arrowup") { stop(); const r = flat[Math.min(flat.length - 1, Math.max(0, at + (k === "arrowdown" ? 1 : -1)))]; if (r) pick(r.node.id); }
  if (at >= 0 && flat[at].node.type === "loop" && (k === "arrowleft" || k === "arrowright")) { stop(); k === "arrowleft" ? state.folded.add(state.picked) : state.folded.delete(state.picked); renderRows(); }
}
start().catch(e => banner(e.message));
