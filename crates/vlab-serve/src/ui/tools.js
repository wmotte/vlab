"use strict";
// The other tabs: a virtual scan of the edited sequence, and four single calculations.

/** Send a form, keep the button busy and put a mistake where the result would be. */
function onForm(id, out, act) {
  const form = $(id), button = form.querySelector("button.primary");
  form.addEventListener("submit", async e => {
    e.preventDefault(); if (button.disabled) return;
    button.disabled = true; button.classList.add("busy");
    try { await act(Object.fromEntries([...form.elements].filter(i => i.name).map(i => [i.name, i.type === "checkbox" ? i.checked : i.type === "number" ? +i.value : i.value]))); }
    catch (x) { $(out).hidden = false; $(out).replaceChildren(make("span", {className: "bad-text"}, x.message)); }
    button.disabled = false; button.classList.remove("busy");
  });
}
const table = rows => make("div", {className: "kv"}, ...rows.flatMap(([k, v]) => [make("span", {}, k), make("span", {}, v)]));
const remarks = list => list?.length ? make("details", {}, make("summary", {}, `${list.length} remark${list.length > 1 ? "s" : ""}`), make("ul", {}, ...list.map(w => make("li", {}, w)))) : "";
function sequence() { if (!usable()) throw new Error("The sequence has a mistake; repair it in the editor first."); return state.compiled; }

let scanned = null;
function scanWhat() {
  if (!state.project) return;
  const c = state.compiled;
  $("scan-what").textContent = c ? `${state.project.name || "Sequence"}: ${c.matrix.join(" × ")}, ${c.fov_mm.slice(0, 2).map(v => show(v, 4)).join(" × ")} mm, slice ${show(c.fov_mm[2])} mm, ${show(state.project.field_t)} T.` : "";
  if (scanned && c && scanned !== c.seq_text && !$("scan-out").hidden) $("scan-status").textContent = "The sequence has changed since these images.";
}
onForm("scan-form", "scan-status", async f => {
  const c = sequence(), status = $("scan-status");
  status.textContent = "Scanning…";
  const d = await post("/api/editor/scan", {seq_text: c.seq_text, field_t: state.project.field_t, fov_mm: c.fov_mm, matrix: c.matrix, phantom: f.phantom,
    coils: f.coils, points: [f.plane, f.slice], whole_voxels: f.whole, snr: f.snr || 0, dummies: f.dummies, bound_pool: f.bound});
  scanned = c.seq_text; status.textContent = "";
  const size = [d.nx, d.ny];
  drawImage($("im-magnitude"), d.magnitude, ...size);
  const {values, ...scale} = phaseScale(d.magnitude, d.phase);
  drawImage($("im-phase"), values, ...size, {...scale, unit: "°"});
  const peak = Math.max(...d.kspace), log = d.kspace.map(v => Math.max(-4, Math.log10(v / peak || 1e-9)));
  drawImage($("im-kspace"), log, ...size, {lo: -4, hi: 0});
  $("im-kspace").nextElementSibling.replaceChildren(make("span", {}, "1/10 000 of the peak"), make("span", {}, "peak"));
  drawImage($("im-truth"), d.truth, ...size);
  $("scan-out").hidden = false;
  $("scan-out").replaceChildren(table([["Spins", d.spins.toLocaleString("en")], ["Voxels with signal", d.active_voxels.toLocaleString("en")], ["Samples", d.samples.toLocaleString("en")], ["Reconstruction", d.recon.replaceAll("_", " ")], ["Time", `${show(d.seconds)} s`]]), remarks(d.warnings));
});
$("run").onclick = () => { tab("scan"); $("scan-form").requestSubmit(); };

let signal = null, spectrum = null;
const paintSignal = () => signal && drawPlot($("signal-plot"), signal.magnitude.map((_, i) => i + 1), signal.magnitude, {x: "Readout", y: "Signal", dots: signal.magnitude.length < 100});
const paintSpectrum = () => spectrum && drawPlot($("spectrum-plot"), spectrum.ppm, spectrum.mag, {x: "ppm", y: "Signal", reverse: true});
onForm("signal-form", "signal-out", async f => {
  signal = await post("/api/pdg", {seq_text: sequence().seq_text, field_t: state.project.field_t, ...f});
  paintSignal(); $("signal-out").replaceChildren(table([["Readouts", String(signal.readouts)], ["Largest signal", show(Math.max(...signal.magnitude), 4)], ["Last signal", show(signal.magnitude.at(-1), 4)]]), remarks(signal.warnings));
});
onForm("fields-form", "fields-out", async f => {
  const d = await post("/api/em-thermal", f);
  drawImage($("im-b1"), d.b1_plus_slice_ut, d.n, d.n, {map: HEAT_MAP, unit: " µT"});
  drawImage($("im-temp"), d.temp_slice_c, d.n, d.n, {lo: Math.min(...d.temp_slice_c), map: HEAT_MAP, unit: " °C"});
  $("fields-out").hidden = false;
  $("fields-out").replaceChildren(table([["Peak SAR over 10 g", `${show(d.peak_sar_10g)} W/kg`], ["Whole-body SAR", `${show(d.whole_body_sar)} W/kg`], ["Highest temperature", `${d.peak_temp_c.toFixed(2)} °C`], ["Thermal dose (CEM43)", `${show(d.peak_cem43_min)} min`],
    ["Temperature limits of IEC 60601-2-33", d.within_iec_normal ? "Within normal mode" : d.within_iec_first_level ? "Within first-level mode" : "Exceeded"]]));
});
onForm("spectrum-form", "spectrum-out", async f => {
  spectrum = await post("/api/mrs", f);
  paintSpectrum(); $("spectrum-out").replaceChildren(table([["Transitions", String(spectrum.active_transitions)]]));
});
onForm("diffusion-form", "diffusion-out", async f => {
  const d = await post("/api/mc", f), m = d.mc_uncertainty?.signal?.magnitude;
  const one = v => Array.isArray(v) ? v.map(x => show(x, 4)).join(", ") : show(v, 4);
  $("diffusion-out").replaceChildren(table([["b value", `${show(d.b_s_m2 / 1e6, 4)} s/mm²`], ["Signal", one(m ? m.mean : d.magnitude)], ...(m?.mean_ci95 ? [["95% interval", m.mean_ci95.map(x => show(x, 5)).join(" to ")]] : []),
    ["Apparent diffusion coefficient", `${show(d.adc_m2_s * 1e9, 4)} µm²/ms`], ["Apparent kurtosis", one(d.kurtosis_app)], ["Hits on a membrane", show(d.membrane_reflections, 9)]]), remarks(d.warnings));
});
for (const e of ["vlab-tab", "vlab-theme", "resize"]) window.addEventListener(e, () => { scanWhat(); paintSignal(); paintSpectrum(); });
