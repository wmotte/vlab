//! Extended MRS capabilities:
//! - Large spin-system (>7 spins, up to 16 spins) cluster/subspace partitioning solver,
//! - 2D-MRS (COSY and J-PRESS) two-dimensional spectroscopy `(t1, t2) -> (f1, f2)`,
//! - 2D/3D-MRSI spatially encoded spectroscopic imaging grid over a heterogeneous phantom.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::fft_2d;

use crate::{
    JCoupling, MAX_SPINS, MrsResult, MrsSequence, MrsSettings, MrsStep, SpinSystem, simulate,
    spectrum::compute_spectrum,
};

/// Maximum total spins supported by cluster-partitioned large-system MRS.
pub const MAX_LARGE_SPINS: usize = 16;

/// Simulate a large spin system (up to `16` spins) by partitioning into connected J-coupled
/// clusters of size `<= MAX_SPINS (7)`.
///
/// If a connected component has `> 7` spins, the weakest scalar couplings in that component are
/// iteratively pruned (weak-coupling subspace approximation) until every cluster fits in `<= 7`
/// spins, and a warning records the maximum pruned `|J|` in Hz. For genuinely uncoupled clusters
/// (e.g. multi-moiety metabolites or macromolecule mixtures), the decomposition is exact.
pub fn simulate_large_system(
    system: &SpinSystem,
    sequence: &MrsSequence,
    settings: &MrsSettings,
) -> Result<MrsResult, Error> {
    let n = system.shifts_ppm.len();
    if n <= MAX_SPINS {
        return simulate(system, sequence, *settings);
    }
    if n > MAX_LARGE_SPINS {
        return Err(Kind::Usage
            .error(format!("large spin system has {n} spins, exceeding limit {MAX_LARGE_SPINS}")));
    }
    for c in &system.couplings {
        if c.i >= n || c.j >= n || c.i == c.j || !c.hz.is_finite() {
            return Err(Kind::Usage.error("invalid J-coupling index or value in large system"));
        }
    }

    // Keep edges sorted descending by |J|; prune weakest edge if any component exceeds MAX_SPINS.
    let mut active_edges: Vec<JCoupling> =
        system.couplings.iter().copied().filter(|c| c.hz != 0.0).collect();
    let mut max_pruned_hz = 0.0_f64;

    let components = loop {
        let comps = connected_components(n, &active_edges);
        if comps.iter().all(|c| c.len() <= MAX_SPINS) {
            break comps;
        }
        // Find weakest edge inside an oversized component and prune it.
        let mut drop_idx: Option<(usize, f64)> = None;
        for comp in &comps {
            if comp.len() <= MAX_SPINS {
                continue;
            }
            for (ei, e) in active_edges.iter().enumerate() {
                if comp.contains(&e.i) && comp.contains(&e.j) {
                    let w = e.hz.abs();
                    if drop_idx.is_none_or(|(_, best)| w < best) {
                        drop_idx = Some((ei, w));
                    }
                }
            }
        }
        match drop_idx {
            Some((ei, w)) => {
                max_pruned_hz = max_pruned_hz.max(w);
                active_edges.remove(ei);
            }
            None => break comps,
        }
    };

    let mut total_fid = vec![[0.0_f64; 2]; settings.samples];
    let mut active_transitions = 0usize;
    let mut warnings = Vec::new();
    if max_pruned_hz > 0.0 {
        warnings.push(format!(
            "large spin system ({n} spins) partitioned into {} clusters by pruning weak couplings up to {max_pruned_hz:.2} Hz",
            components.len()
        ));
    }

    let mut dwell_s = 1.0 / settings.bandwidth_hz;
    let mut freq_hz = Vec::new();
    let mut ppm = Vec::new();

    for (ci, comp) in components.iter().enumerate() {
        let mut local_map = vec![usize::MAX; n];
        let mut shifts = Vec::with_capacity(comp.len());
        for (li, &orig) in comp.iter().enumerate() {
            local_map[orig] = li;
            shifts.push(system.shifts_ppm[orig]);
        }
        let mut couplings = Vec::new();
        for e in &active_edges {
            let li = local_map[e.i];
            let lj = local_map[e.j];
            if li != usize::MAX && lj != usize::MAX {
                let (a, b) = if li < lj { (li, lj) } else { (lj, li) };
                couplings.push(JCoupling { i: a, j: b, hz: e.hz });
            }
        }
        let sub = SpinSystem {
            name: format!("{}_c{ci}", system.name),
            shifts_ppm: shifts,
            couplings,
            scale: system.scale,
            t2_s: system.t2_s,
            t1_s: system.t1_s,
        };
        let res = simulate(&sub, sequence, *settings)?;
        dwell_s = res.dwell_s;
        active_transitions += res.active_transitions;
        if freq_hz.is_empty() {
            freq_hz = res.freq_hz;
            ppm = res.ppm;
        }
        for (acc, v) in total_fid.iter_mut().zip(&res.fid) {
            acc[0] += v[0];
            acc[1] += v[1];
        }
        for w in res.warnings {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
    }

    let (spectrum, _) = compute_spectrum(&total_fid, settings.bandwidth_hz);
    let echo_signal = total_fid.first().copied().unwrap_or([0.0, 0.0]);
    Ok(MrsResult {
        metabolite: system.name.clone(),
        field_t: settings.field_t,
        center_ppm: settings.center_ppm,
        dwell_s,
        t2_s: system.t2_s,
        fid: total_fid,
        spectrum,
        freq_hz,
        ppm,
        echo_signal,
        active_transitions,
        selection_shift_m: Vec::new(),
        grid_difference: None,
        warnings,
    })
}

fn connected_components(n: usize, edges: &[JCoupling]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    for e in edges {
        adj[e.i].push(e.j);
        adj[e.j].push(e.i);
    }
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        seen[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// 2D-MRS pulse sequence family.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum TwoDimKind {
    /// 2D Correlated Spectroscopy: `90_x - t1 - 90_x - Acq(t2)` with coherence selection.
    Cosy,
    /// 2D J-resolved PRESS: `90 - TE1/2 - 180 - (TE1+TE2+t1)/2 - 180 - (TE2+t1)/2 - Acq(t2)`.
    JPress { te1_s: f64, te2_base_s: f64 },
}

/// Result of a 2D-MRS (`COSY` or `J-PRESS`) experiment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TwoDimMrsResult {
    pub metabolite: String,
    pub n_t1: usize,
    pub n_t2: usize,
    pub dt1_s: f64,
    pub dt2_s: f64,
    /// 2D time-domain matrix `fid_2d[i_t1][i_t2]` (`[re, im]`).
    pub fid_2d: Vec<Vec<[f64; 2]>>,
    /// 2D FFT-shifted frequency spectrum `spectrum_2d[i_f1][i_f2]` (`[re, im]`).
    pub spectrum_2d: Vec<Vec<[f64; 2]>>,
    pub f1_hz: Vec<f64>,
    pub f2_hz: Vec<f64>,
    pub f1_ppm: Vec<f64>,
    pub f2_ppm: Vec<f64>,
}

/// Simulate a 2D-MRS experiment (`COSY` or `J-PRESS`) with `n_t1` indirect increments of `dt1_s`.
pub fn simulate_2d_mrs(
    system: &SpinSystem,
    kind: TwoDimKind,
    n_t1: usize,
    dt1_s: f64,
    settings: &MrsSettings,
) -> Result<TwoDimMrsResult, Error> {
    if !(2..=2048).contains(&n_t1) || !dt1_s.is_finite() || dt1_s <= 0.0 {
        return Err(Kind::Usage.error("2D-MRS requires n_t1 in 2..=2048 and dt1_s > 0"));
    }
    let fids: Vec<Vec<[f64; 2]>> = (0..n_t1)
        .into_par_iter()
        .map(|k| -> Result<Vec<[f64; 2]>, Error> {
            let t1 = k as f64 * dt1_s;
            let seq = match kind {
                TwoDimKind::Cosy => MrsSequence::Custom {
                    steps: vec![
                        MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
                        MrsStep::Delay { duration_s: t1 },
                        MrsStep::CoherenceFilter { order: -1 },
                        MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
                    ],
                },
                TwoDimKind::JPress { te1_s, te2_base_s } => {
                    MrsSequence::Press { te1_s, te2_s: te2_base_s + t1 }
                }
            };
            Ok(simulate_large_system(system, &seq, settings)?.fid)
        })
        .collect::<Result<_, _>>()?;

    let n_t2 = settings.samples;
    let dt2_s = 1.0 / settings.bandwidth_hz;
    let bw1 = 1.0 / dt1_s;
    let bw2 = settings.bandwidth_hz;

    // 2D FFT along f2 (rows) and f1 (columns), then 2D fftshift.
    let mut spec_flat = vec![[0.0_f64; 2]; n_t1 * n_t2];
    for r in 0..n_t1 {
        for c in 0..n_t2 {
            spec_flat[r * n_t2 + c] = fids[r][c];
        }
    }
    fft_2d(&mut spec_flat, n_t2, n_t1, false);

    // FFT-shift both dimensions into ascending frequency order.
    let mut spectrum_2d = vec![vec![[0.0; 2]; n_t2]; n_t1];
    let s1 = n_t1 / 2;
    let s2 = n_t2 / 2;
    for r in 0..n_t1 {
        let sr = (r + s1) % n_t1;
        for c in 0..n_t2 {
            let sc = (c + s2) % n_t2;
            spectrum_2d[sr][sc] = spec_flat[r * n_t2 + c];
        }
    }
    let axis_hz = |n: usize, bw: f64| -> Vec<f64> {
        let half = (n / 2) as f64;
        (0..n).map(|k| (k as f64 - half) * bw / n as f64).collect()
    };
    let f1_hz = axis_hz(n_t1, bw1);
    let f2_hz = axis_hz(n_t2, bw2);
    let hz_per_ppm = GAMMA_HZ_PER_T * settings.field_t * 1e-6;
    let f1_ppm = f1_hz.iter().map(|&f| settings.center_ppm + f / hz_per_ppm).collect();
    let f2_ppm = f2_hz.iter().map(|&f| settings.center_ppm + f / hz_per_ppm).collect();

    Ok(TwoDimMrsResult {
        metabolite: system.name.clone(),
        n_t1,
        n_t2,
        dt1_s,
        dt2_s,
        fid_2d: fids,
        spectrum_2d,
        f1_hz,
        f2_hz,
        f1_ppm,
        f2_ppm,
    })
}

/// 2D/3D MRSI digital phantom with spatially varying metabolite concentrations, B0, and B1+.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MrsiPhantom {
    /// Grid dimensions `[nx, ny, nz]` (`nz = 1` for 2D-MRSI).
    pub dims: [usize; 3],
    /// Metabolite spin systems in the basis.
    pub metabolites: Vec<SpinSystem>,
    /// Per-metabolite spatial concentration maps `[metabolite][voxel]` (`nx * ny * nz`).
    pub concentrations: Vec<Vec<f64>>,
    /// Optional per-voxel static B0 offset in Hz.
    #[serde(default)]
    pub b0_hz: Vec<f64>,
    /// Optional per-voxel relative B1+ scale (empty = all `1.0`).
    #[serde(default)]
    pub b1_rel: Vec<f64>,
}

/// Result of a 2D/3D spatially encoded MRSI simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrsiResult {
    pub dims: [usize; 3],
    pub samples: usize,
    pub dwell_s: f64,
    pub freq_hz: Vec<f64>,
    pub ppm: Vec<f64>,
    /// Complex FID per voxel `[voxel][sample]`.
    pub voxel_fids: Vec<Vec<[f64; 2]>>,
    /// Complex FFT spectrum per voxel `[voxel][freq]`.
    pub voxel_spectra: Vec<Vec<[f64; 2]>>,
}

/// Simulate a 2D or 3D MRSI grid by generating per-voxel quantum FIDs across spatial B0/B1 maps,
/// optionally applying spatial k-space Hamming/Hann PSF filtering (`apply_kspace_hann = true`).
pub fn simulate_mrsi(
    phantom: &MrsiPhantom,
    sequence: &MrsSequence,
    settings: &MrsSettings,
    apply_kspace_hann: bool,
) -> Result<MrsiResult, Error> {
    let [nx, ny, nz] = phantom.dims;
    let n_vox = nx.saturating_mul(ny).saturating_mul(nz);
    if n_vox == 0 || n_vox > 65_536 {
        return Err(Kind::Usage.error("MRSI grid dims must yield 1..=65536 voxels"));
    }
    if phantom.metabolites.is_empty() || phantom.concentrations.len() != phantom.metabolites.len() {
        return Err(Kind::Usage.error("MRSI requires >= 1 metabolite matching concentrations"));
    }
    if phantom.concentrations.iter().any(|c| c.len() != n_vox) {
        return Err(Kind::Usage.error("MRSI concentration map length must match nx * ny * nz"));
    }
    if !phantom.b0_hz.is_empty() && phantom.b0_hz.len() != n_vox {
        return Err(Kind::Usage.error("MRSI b0_hz length must match nx * ny * nz"));
    }
    if !phantom.b1_rel.is_empty() && phantom.b1_rel.len() != n_vox {
        return Err(Kind::Usage.error("MRSI b1_rel length must match nx * ny * nz"));
    }

    let nonfinite = |v: &[f64]| v.iter().any(|x| !x.is_finite());
    if phantom.concentrations.iter().any(|c| nonfinite(c))
        || nonfinite(&phantom.b0_hz)
        || nonfinite(&phantom.b1_rel)
        || phantom.b1_rel.iter().any(|&b| b < 0.0)
    {
        return Err(Kind::Usage
            .error("MRSI concentrations, b0_hz and b1_rel must be finite, and b1_rel >= 0"));
    }

    // Group unique quantized B1 scales so quantum evolution runs once per unique (metabolite, b1).
    let mut b1_keys: Vec<i64> = Vec::new();
    let mut vox_b1_idx = vec![0usize; n_vox];
    for v in 0..n_vox {
        let b1 = if phantom.b1_rel.is_empty() { 1.0 } else { phantom.b1_rel[v] };
        let key = (b1 * 1e4).round() as i64;
        if let Some(pos) = b1_keys.iter().position(|&k| k == key) {
            vox_b1_idx[v] = pos;
        } else {
            vox_b1_idx[v] = b1_keys.len();
            b1_keys.push(key);
        }
    }

    let n_met = phantom.metabolites.len();
    let n_b1 = b1_keys.len();
    let basis: Vec<MrsResult> = (0..(n_met * n_b1))
        .into_par_iter()
        .map(|idx| {
            let m = idx / n_b1;
            let bi = idx % n_b1;
            let mut s = *settings;
            s.b1_scale = settings.b1_scale * (b1_keys[bi] as f64 * 1e-4);
            simulate_large_system(&phantom.metabolites[m], sequence, &s)
        })
        .collect::<Result<_, _>>()?;

    let samples = settings.samples;
    let dwell_s = basis[0].dwell_s;
    let freq_hz = basis[0].freq_hz.clone();
    let ppm = basis[0].ppm.clone();

    let mut voxel_fids: Vec<Vec<[f64; 2]>> = (0..n_vox)
        .into_par_iter()
        .map(|v| {
            let bi = vox_b1_idx[v];
            let b0 = if phantom.b0_hz.is_empty() { 0.0 } else { phantom.b0_hz[v] };
            let mut fid = vec![[0.0_f64; 2]; samples];
            for m in 0..n_met {
                let conc = phantom.concentrations[m][v];
                if conc == 0.0 {
                    continue;
                }
                let src = &basis[m * n_b1 + bi].fid;
                for (dst, &[sr, si]) in fid.iter_mut().zip(src) {
                    dst[0] += conc * sr;
                    dst[1] += conc * si;
                }
            }
            if b0 != 0.0 {
                let w = std::f64::consts::TAU * b0 * dwell_s;
                for (t, slot) in fid.iter_mut().enumerate() {
                    let (s, c) = (w * t as f64).sin_cos();
                    let (r, i) = (slot[0], slot[1]);
                    *slot = [r * c - i * s, r * s + i * c];
                }
            }
            fid
        })
        .collect();

    // Optional spatial k-space Hann filtering (exact 2D per z-slice PSF)
    if apply_kspace_hann {
        // One cell along an axis has no resolution to filter.
        let hann = |k: usize, n: usize| {
            let ks = if k <= n / 2 { k as f64 } else { (n - k) as f64 };
            0.5 * (1.0 + (std::f64::consts::PI * ks / (0.5 * n as f64)).cos())
        };
        for t in 0..samples {
            for z in 0..nz {
                let mut slice = vec![[0.0; 2]; nx * ny];
                for y in 0..ny {
                    for x in 0..nx {
                        slice[y * nx + x] = voxel_fids[(z * ny + y) * nx + x][t];
                    }
                }
                fft_2d(&mut slice, nx, ny, false);
                for ky in 0..ny {
                    let wy = hann(ky, ny);
                    for kx in 0..nx {
                        let w = wy * hann(kx, nx);
                        slice[ky * nx + kx][0] *= w;
                        slice[ky * nx + kx][1] *= w;
                    }
                }
                fft_2d(&mut slice, nx, ny, true);
                for y in 0..ny {
                    for x in 0..nx {
                        voxel_fids[(z * ny + y) * nx + x][t] = slice[y * nx + x];
                    }
                }
            }
        }
    }

    let voxel_spectra: Vec<Vec<[f64; 2]>> =
        voxel_fids.par_iter().map(|fid| compute_spectrum(fid, settings.bandwidth_hz).0).collect();

    Ok(MrsiResult { dims: phantom.dims, samples, dwell_s, freq_hz, ppm, voxel_fids, voxel_spectra })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn singlet() -> SpinSystem {
        SpinSystem {
            name: "singlet".into(),
            shifts_ppm: vec![0.0],
            couplings: Vec::new(),
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }
    }

    fn settings(samples: usize) -> MrsSettings {
        MrsSettings { center_ppm: 0.0, samples, bandwidth_hz: 1000.0, ..Default::default() }
    }

    fn phantom(dims: [usize; 3], at: usize) -> MrsiPhantom {
        let mut map = vec![0.0; dims.iter().product()];
        map[at] = 1.0;
        MrsiPhantom {
            dims,
            metabolites: vec![singlet()],
            concentrations: vec![map],
            b0_hz: Vec::new(),
            b1_rel: Vec::new(),
        }
    }

    #[test]
    fn the_hann_filter_works_on_every_grid() {
        // Of a point source on an even grid the filter leaves 1/2 per axis at the point and 1/4 in
        // the cells beside it. Grids that are no power of two once went without a filter, and
        // sides of different length were taken for each other.
        for (nx, ny) in [(8, 8), (6, 10), (4, 16), (16, 4)] {
            let (x, y) = (1, 2);
            let source = phantom([nx, ny, 1], y * nx + x);
            let run = |hann: bool| {
                simulate_mrsi(&source, &MrsSequence::PulseAcquire, &settings(4), hann).unwrap()
            };
            let (plain, soft) = (run(false), run(true));
            let one = plain.voxel_fids[y * nx + x][0];
            let share = |x: usize, y: usize| {
                let s = soft.voxel_fids[y * nx + x][0];
                (s[0] * one[0] + s[1] * one[1]) / (one[0] * one[0] + one[1] * one[1])
            };
            assert!((share(x, y) - 0.25).abs() < 1e-9, "{nx}x{ny}: {}", share(x, y));
            assert!((share(x + 1, y) - 0.125).abs() < 1e-9, "{nx}x{ny}: {}", share(x + 1, y));
            assert!((share(x, y + 1) - 0.125).abs() < 1e-9, "{nx}x{ny}: {}", share(x, y + 1));
            assert!(share(x + 2, y).abs() < 1e-9);
        }
    }

    #[test]
    fn a_2d_spectrum_with_two_lengths_is_the_transform_of_its_fids() {
        let kind = TwoDimKind::JPress { te1_s: 0.01, te2_base_s: 0.02 };
        // One line at 250 Hz, four bins from the middle of f2, that the echoes hold still in t1.
        let mut line = singlet();
        line.shifts_ppm[0] = 250.0 / (GAMMA_HZ_PER_T * 7.0e-6);
        let r = simulate_2d_mrs(&line, kind, 4, 0.002, &settings(16)).unwrap();
        let size = |f1: usize, f2: usize| r.spectrum_2d[f1][f2][0].hypot(r.spectrum_2d[f1][f2][1]);
        let whole: f64 = r.fid_2d.iter().flatten().map(|v| v[0].hypot(v[1])).sum();
        assert!((size(2, 12) - whole).abs() < 1e-9 * whole, "{} of {whole}", size(2, 12));
        for (f1, f2) in (0..4).flat_map(|a| (0..16).map(move |b| (a, b))) {
            assert!((f1, f2) == (2, 12) || size(f1, f2) < 1e-9 * whole, "{f1} {f2}");
        }
    }

    #[test]
    fn an_mrsi_phantom_with_impossible_values_is_refused() {
        let run =
            |p: &MrsiPhantom| simulate_mrsi(p, &MrsSequence::PulseAcquire, &settings(4), false);
        let good = phantom([2, 2, 1], 0);
        assert!(run(&good).is_ok());
        let mut p = good.clone();
        p.concentrations[0][1] = f64::NAN;
        assert!(run(&p).is_err());
        assert!(
            run(&MrsiPhantom { b0_hz: vec![0.0, f64::INFINITY, 0.0, 0.0], ..good.clone() })
                .is_err()
        );
        assert!(run(&MrsiPhantom { b1_rel: vec![1.0, -0.5, 1.0, 1.0], ..good }).is_err());
    }
}
