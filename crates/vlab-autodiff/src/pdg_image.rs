//! End-to-end differentiable 2D/3D Phase Distribution Graph (PDG) MRI image simulation and
//! optimisation (MRzero parity with finite pulses, two-pool MT, T2*, non-spoiled coherence
//! pathways, automatic equilibrium, and slice selection).
//!
//! Computes multi-coil k-space `y[readout][coil]` across all active voxels of an [`ImagePhantom`]
//! by grouping voxels sharing identical `(tissue_idx, b1_rel, b0_hz)` so each unique physical
//! tissue/field cell runs `Prepared::vjp` once, while preserving exact per-voxel spatial phase
//! encoding `exp(-i 2 pi k_r(free) . r_v)` and coil sensitivities `S_c(r_v)`.
//!
//! Computes exact reverse-mode VJPs w.r.t.:
//! - per-RF-event controls `[scale, phase_rad]`, and
//! - per-free-interval controls `[dt_s, dkx, dky, dkz]` (capturing both contrast/coherence-pathway
//!   derivatives through the PDG and spatial-encoding k-space trajectory derivatives).

use crate::pdg::{Control, Controls, Variable};
use crate::{Objective, ObjectiveEval, OptimConfig, OptimResult, optimize};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};
use std::f64::consts::TAU;
use vlab_image::ImagePhantom;
use vlab_primitives::complex::cmul;
use vlab_primitives::error::{Error, Kind};
use vlab_solvers::pdg::{PdgBatchCell, PdgSettings, Prepared};

/// Output of end-to-end differentiable 2D/3D PDG k-space simulation + reverse-mode VJP.
#[derive(Clone, Debug)]
pub struct PdgImageEval {
    /// Simulated complex multi-coil k-space `[readout][coil]` (`[re, im]`).
    pub kspace: Vec<Vec<[f64; 2]>>,
    /// Effective k-space coordinates `[readout]` in cycles/m after applying `free` deltas.
    pub k_per_m: Vec<[f64; 3]>,
    /// Exact gradients w.r.t. RF controls `[rf_idx] -> [dL/dscale, dL/dphase_rad]`.
    pub grad_rf: Vec<[f64; 2]>,
    /// Exact gradients w.r.t. free-interval controls `[interval] -> [dL/dt, dL/dkx, dL/dky, dL/dkz]`.
    pub grad_free: Vec<[f64; 4]>,
    /// Number of unique `(tissue, B1, B0)` PDG cells evaluated.
    pub unique_cells: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CellKey {
    tissue_idx: usize,
    b1_bits: u64,
    b0_bits: u64,
}

struct VoxelEntry {
    pos: [f64; 3],
    m0: f64,
    voxel_idx: usize,
}

struct CellGroup {
    tissue_idx: usize,
    b1_rel: f64,
    b0_hz: f64,
    voxels: Vec<VoxelEntry>,
}

fn group_voxels(phantom: &ImagePhantom) -> Vec<CellGroup> {
    let [nx, ny, nz] = phantom.dims;
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    let mut map: BTreeMap<CellKey, CellGroup> = BTreeMap::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v_idx = (iz * ny + iy) * nx + ix;
                let m0 = phantom.m0[v_idx];
                if m0 <= 0.0 {
                    continue;
                }
                let tissue_idx = phantom.tissue_idx[v_idx];
                let b1_rel = if has_b1 { phantom.b1_rel[v_idx] } else { 1.0 };
                let b0_hz = if has_b0 { phantom.b0_hz[v_idx] } else { 0.0 };
                let key = CellKey {
                    tissue_idx,
                    b1_bits: if b1_rel == 0.0 { 0 } else { b1_rel.to_bits() },
                    b0_bits: if b0_hz == 0.0 { 0 } else { b0_hz.to_bits() },
                };
                map.entry(key)
                    .or_insert_with(|| CellGroup { tissue_idx, b1_rel, b0_hz, voxels: Vec::new() })
                    .voxels
                    .push(VoxelEntry {
                        pos: phantom.voxel_center_m(ix, iy, iz),
                        m0,
                        voxel_idx: v_idx,
                    });
            }
        }
    }
    map.into_values().collect()
}

/// End-to-end differentiable 2D/3D PDG k-space forward simulation + exact reverse-mode VJP.
///
/// `bar_kspace[readout][coil]` is the upstream gradient `dL/d(Re y), dL/d(Im y)` of any real
/// scalar loss `L(kspace)` (e.g. k-space MSE, adjoint/FFT image loss, or a PyTorch neural
/// reconstruction loss).
pub fn pdg_image_forward_vjp(
    prepared: &Prepared,
    phantom: &ImagePhantom,
    base_settings: &PdgSettings,
    rf_controls: &[[f64; 2]],
    free_controls: &[[f64; 4]],
    bar_kspace: &[Vec<[f64; 2]>],
) -> Result<PdgImageEval, Error> {
    phantom.validate()?;
    let enc = prepared.readout_encoding();
    let n_read = enc.len();
    let n_rf = prepared.pulse_count();
    let n_free = prepared.intervals().count();
    let coils = phantom.coil_maps.len().max(1);

    if n_read == 0 {
        return Err(Kind::Usage.error("PDG sequence has no readouts"));
    }
    if rf_controls.len() != n_rf {
        return Err(Kind::Usage.error(format!(
            "rf_controls length ({}) must match pulse count ({n_rf})",
            rf_controls.len()
        )));
    }
    if !free_controls.is_empty() && free_controls.len() != n_free {
        return Err(Kind::Usage.error(format!(
            "free_controls length ({}) must be empty or match free interval count ({n_free})",
            free_controls.len()
        )));
    }
    if bar_kspace.len() != n_read || bar_kspace.iter().any(|r| r.len() != coils) {
        return Err(Kind::Usage.error(format!("bar_kspace shape must be [{n_read}][{coils}]")));
    }

    // Compute effective k-space position per readout from nominal k + free-interval moment deltas.
    let mut k_per_m = Vec::with_capacity(n_read);
    for (k_nom, contribs) in &enc {
        let mut k = *k_nom;
        if !free_controls.is_empty() {
            for &(fi, sign) in contribs {
                let d = free_controls[fi];
                k[0] += sign * d[1];
                k[1] += sign * d[2];
                k[2] += sign * d[3];
            }
        }
        k_per_m.push(k);
    }

    let groups = group_voxels(phantom);
    let unique_cells = groups.len();
    let use_coils = !phantom.coil_maps.is_empty();

    struct GroupOut {
        kspace: Vec<Vec<[f64; 2]>>,
        grad_rf: Vec<[f64; 2]>,
        grad_free: Vec<[f64; 4]>,
    }

    let group_results: Result<Vec<GroupOut>, Error> = groups
        .par_iter()
        .map(|g| {
            let tissue = &phantom.tissues[g.tissue_idx];
            let r2_prime = (1.0 / tissue.t2star - 1.0 / tissue.t2).max(0.0);
            let mut set = *base_settings;
            set.b1 *= g.b1_rel;
            set.b0_hz += g.b0_hz;

            // Single-pass spatial encoding accumulation:
            //   A_{g, r, c}   = sum_{v in g} m0_v S_c(r_v) exp(-i 2 pi k_r . r_v)
            //   dA_{g, r, c}/dk_a = sum_{v in g} (-i 2 pi r_{v, a}) m0_v S_c(r_v) exp(-i 2 pi k_r . r_v)
            // Computing A and dA/dk together eliminates the duplicate O(n_read * n_vox) trig pass!
            let mut a_rc = vec![vec![[0.0_f64; 2]; coils]; n_read];
            let mut da_rc = vec![vec![[[0.0_f64; 2]; 3]; coils]; n_read];
            let mut pdg_weights = vec![[0.0_f64; 2]; n_read];
            for r in 0..n_read {
                let kr = k_per_m[r];
                let need_dk = !enc[r].1.is_empty();
                for v in &g.voxels {
                    let ph = -TAU * (kr[0] * v.pos[0] + kr[1] * v.pos[1] + kr[2] * v.pos[2]);
                    let (sp, cp) = ph.sin_cos();
                    let e = [v.m0 * cp, v.m0 * sp];
                    if use_coils {
                        for c in 0..coils {
                            let p = cmul(e, phantom.coil_maps[c][v.voxel_idx]);
                            a_rc[r][c][0] += p[0];
                            a_rc[r][c][1] += p[1];
                            if need_dk {
                                // (-i * TAU * r_a) * p = [TAU * r_a * p.im, -TAU * r_a * p.re]
                                for axis in 0..3 {
                                    let f = TAU * v.pos[axis];
                                    da_rc[r][c][axis][0] += f * p[1];
                                    da_rc[r][c][axis][1] -= f * p[0];
                                }
                            }
                        }
                    } else {
                        a_rc[r][0][0] += e[0];
                        a_rc[r][0][1] += e[1];
                        if need_dk {
                            for axis in 0..3 {
                                let f = TAU * v.pos[axis];
                                da_rc[r][0][axis][0] += f * e[1];
                                da_rc[r][0][axis][1] -= f * e[0];
                            }
                        }
                    }
                }
                let mut wr = [0.0_f64; 2];
                for c in 0..coils {
                    let a_conj = [a_rc[r][c][0], -a_rc[r][c][1]];
                    let prod = cmul(bar_kspace[r][c], a_conj);
                    wr[0] += prod[0];
                    wr[1] += prod[1];
                }
                pdg_weights[r] = wr;
            }

            let vjp = prepared.vjp(
                &tissue.pools,
                r2_prime,
                &set,
                rf_controls,
                free_controls,
                &pdg_weights,
            )?;

            let mut kspace_g = vec![vec![[0.0_f64; 2]; coils]; n_read];
            let mut grad_free_g = if vjp.free_gradient.len() == n_free {
                vjp.free_gradient.clone()
            } else {
                vec![[0.0_f64; 4]; n_free]
            };

            for r in 0..n_read {
                let s_g = vjp.signal.transverse[r];
                for c in 0..coils {
                    kspace_g[r][c] = cmul(a_rc[r][c], s_g);
                }
                // Direct spatial-encoding derivative dL/dk_r in O(coils) using pre-accumulated dA/dk!
                if !enc[r].1.is_empty() {
                    let mut dk_r = [0.0_f64; 3];
                    for c in 0..coils {
                        let bk = bar_kspace[r][c];
                        for axis in 0..3 {
                            let dy = cmul(da_rc[r][c][axis], s_g);
                            dk_r[axis] += bk[0] * dy[0] + bk[1] * dy[1];
                        }
                    }
                    for &(fi, sign) in &enc[r].1 {
                        grad_free_g[fi][1] += sign * dk_r[0];
                        grad_free_g[fi][2] += sign * dk_r[1];
                        grad_free_g[fi][3] += sign * dk_r[2];
                    }
                }
            }

            Ok(GroupOut { kspace: kspace_g, grad_rf: vjp.gradient, grad_free: grad_free_g })
        })
        .collect();

    let mut kspace = vec![vec![[0.0_f64; 2]; coils]; n_read];
    let mut grad_rf = vec![[0.0_f64; 2]; n_rf];
    let mut grad_free = vec![[0.0_f64; 4]; n_free];
    for gr in group_results? {
        for r in 0..n_read {
            for c in 0..coils {
                kspace[r][c][0] += gr.kspace[r][c][0];
                kspace[r][c][1] += gr.kspace[r][c][1];
            }
        }
        for i in 0..n_rf {
            grad_rf[i][0] += gr.grad_rf[i][0];
            grad_rf[i][1] += gr.grad_rf[i][1];
        }
        for i in 0..n_free {
            for k in 0..4 {
                grad_free[i][k] += gr.grad_free[i][k];
            }
        }
    }

    Ok(PdgImageEval { kspace, k_per_m, grad_rf, grad_free, unique_cells })
}

/// Bounded end-to-end 2D/3D PDG imaging optimisation problem (plugs directly into [`optimize`]).
///
/// Minimises `0.5 * sum_{r,c} |y_{r,c} - target_{r,c}|^2` (k-space fidelity) or maximises
/// `Re(sum_{r,c} conj(weight_{r,c}) * y_{r,c})` over arbitrary bounded RF and free-interval
/// variables (including non-spoiled coherence pathways, MT, and k-space trajectories).
pub struct PdgImageProblem<'a> {
    pub prepared: &'a Prepared,
    pub phantom: &'a ImagePhantom,
    pub settings: PdgSettings,
    pub target_kspace: &'a [Vec<[f64; 2]>],
    pub variables: &'a [Variable],
    pub start: Controls,
}

impl PdgImageProblem<'_> {
    fn unpack(&self, x: &[f64]) -> Controls {
        let mut c = self.start.clone();
        for (&u, v) in x.iter().zip(self.variables) {
            let val = v.lower + u.clamp(0.0, 1.0) * (v.upper - v.lower);
            match v.control {
                Control::Scale => c.rf[v.index][0] = val,
                Control::PhaseRad => c.rf[v.index][1] = val,
                Control::Seconds => c.free[v.index][0] = val,
                Control::Kx => c.free[v.index][1] = val,
                Control::Ky => c.free[v.index][2] = val,
                Control::Kz => c.free[v.index][3] = val,
            }
        }
        c
    }

    /// Solve the bounded 2D/3D PDG image optimisation problem using L-BFGS-B or Adam.
    pub fn solve(&self, config: &OptimConfig) -> Result<(Controls, OptimResult), Error> {
        let mut seen = HashSet::new();
        let mut initial = Vec::with_capacity(self.variables.len());
        for v in self.variables {
            if !seen.insert((v.control, v.index))
                || !v.lower.is_finite()
                || !v.upper.is_finite()
                || v.upper <= v.lower
            {
                return Err(Kind::Usage.error("invalid or duplicate PdgImageProblem variable"));
            }
            let cur = match v.control {
                Control::Scale => self.start.rf[v.index][0],
                Control::PhaseRad => self.start.rf[v.index][1],
                Control::Seconds => self.start.free[v.index][0],
                Control::Kx => self.start.free[v.index][1],
                Control::Ky => self.start.free[v.index][2],
                Control::Kz => self.start.free[v.index][3],
            };
            initial.push(((cur - v.lower) / (v.upper - v.lower)).clamp(0.0, 1.0));
        }
        let result = optimize(self, &initial, config)?;
        let final_controls = self.unpack(&result.x);
        Ok((final_controls, result))
    }
}

impl Objective for PdgImageProblem<'_> {
    fn dim(&self) -> usize {
        self.variables.len()
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(0.0, 1.0); self.variables.len()]
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        let c = self.unpack(x);
        // Pass 1: evaluate forward k-space with zero upstream weights? No: pass dummy unit weights
        // or do a fast forward first -> actually we need `bar = y - target`, so 2-step:
        let n_read = self.target_kspace.len();
        let coils = self.phantom.coil_maps.len().max(1);
        let zeros = vec![vec![[0.0; 2]; coils]; n_read];
        let fwd = pdg_image_forward_vjp(
            self.prepared,
            self.phantom,
            &self.settings,
            &c.rf,
            &c.free,
            &zeros,
        )?;
        let mut loss = 0.0_f64;
        let mut bar = vec![vec![[0.0; 2]; coils]; n_read];
        for r in 0..n_read {
            for ch in 0..coils {
                let dr = fwd.kspace[r][ch][0] - self.target_kspace[r][ch][0];
                let di = fwd.kspace[r][ch][1] - self.target_kspace[r][ch][1];
                loss += 0.5 * (dr * dr + di * di);
                bar[r][ch] = [dr, di];
            }
        }
        let bwd = pdg_image_forward_vjp(
            self.prepared,
            self.phantom,
            &self.settings,
            &c.rf,
            &c.free,
            &bar,
        )?;
        let grad: Vec<f64> = self
            .variables
            .iter()
            .map(|v| {
                let raw = match v.control {
                    Control::Scale => bwd.grad_rf[v.index][0],
                    Control::PhaseRad => bwd.grad_rf[v.index][1],
                    Control::Seconds => bwd.grad_free[v.index][0],
                    Control::Kx => bwd.grad_free[v.index][1],
                    Control::Ky => bwd.grad_free[v.index][2],
                    Control::Kz => bwd.grad_free[v.index][3],
                };
                raw * (v.upper - v.lower)
            })
            .collect();
        Ok(ObjectiveEval { loss, objective: loss, penalty: 0.0, grad })
    }
}

/// Output of [`pdg_image_forward_gpu`]: `(kspace[readout][coil], unique_cells)`.
pub type PdgImageGpuOutput = (Vec<Vec<[f64; 2]>>, usize);

/// Forward 2D/3D multi-coil PDG k-space simulation accelerated on Apple Silicon Metal GPU.
///
/// Groups all active voxels by unique `(tissue_idx, B1, B0)` cell, dispatches all unique cells
/// in a single parallel Metal GPU kernel (`Prepared::eval_batch_metal`), and accumulates the
/// exact spatial-encoding multi-coil k-space `kspace[readout][coil]` across the phantom.
/// Returns `(kspace, unique_cells)`.
pub fn pdg_image_forward_gpu(
    prepared: &Prepared,
    phantom: &ImagePhantom,
    base_settings: &PdgSettings,
) -> Result<PdgImageGpuOutput, Error> {
    phantom.validate()?;
    let enc = prepared.readout_encoding();
    let n_read = enc.len();
    let coils = phantom.coil_maps.len().max(1);
    if n_read == 0 {
        return Err(Kind::Usage.error("PDG sequence has no readouts"));
    }
    let groups = group_voxels(phantom);
    let unique_cells = groups.len();
    let cells: Vec<PdgBatchCell> = groups
        .iter()
        .map(|g| {
            let tissue = &phantom.tissues[g.tissue_idx];
            PdgBatchCell {
                t1_s: tissue.t1,
                t2_s: tissue.t2,
                r2_prime_per_s: (1.0 / tissue.t2star - 1.0 / tissue.t2).max(0.0),
                b1_rel: g.b1_rel,
                b0_hz: g.b0_hz,
            }
        })
        .collect();

    let cell_sigs = prepared.eval_batch_metal(&cells, base_settings)?;
    let use_coils = !phantom.coil_maps.is_empty();

    let kspace: Vec<Vec<[f64; 2]>> = (0..n_read)
        .into_par_iter()
        .map(|r| {
            let kr = enc[r].0;
            let mut row = vec![[0.0_f64; 2]; coils];
            for (gi, g) in groups.iter().enumerate() {
                let s_g = cell_sigs[gi][r];
                for v in &g.voxels {
                    let ph = -TAU * (kr[0] * v.pos[0] + kr[1] * v.pos[1] + kr[2] * v.pos[2]);
                    let (sp, cp) = ph.sin_cos();
                    let e = cmul([v.m0 * cp, v.m0 * sp], s_g);
                    if use_coils {
                        for c in 0..coils {
                            let p = cmul(e, phantom.coil_maps[c][v.voxel_idx]);
                            row[c][0] += p[0];
                            row[c][1] += p[1];
                        }
                    } else {
                        row[0][0] += e[0];
                        row[0][1] += e[1];
                    }
                }
            }
            row
        })
        .collect();

    Ok((kspace, unique_cells))
}
