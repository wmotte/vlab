//! MR Fingerprinting (MRF) Bloch dictionary simulation, SVD temporal subspace compression,
//! inner-product quantitative parameter matching, and low-rank temporal subspace k-space
//! reconstruction (Ma et al. 2013, McGivney et al. 2014, Tamir et al. 2017).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};

/// Acquisition schedule for an MRF train (variable flip angles & TRs, optional inversion prep).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MrfSchedule {
    /// Flip angles per TR in degrees (length `T >= 2`).
    pub flips_deg: Vec<f64>,
    /// Repetition times per TR in seconds (length `T`).
    pub trs_s: Vec<f64>,
    /// Constant echo time in seconds (`0 <= te_s < min(trs_s)`).
    pub te_s: f64,
    /// Optional RF excitation phases per TR in radians (defaults to 0 when empty).
    #[serde(default)]
    pub phases_rad: Vec<f64>,
    /// Optional inversion-recovery preparation delay in seconds before TR 0.
    #[serde(default)]
    pub inversion_ti_s: Option<f64>,
    /// When `true` (FISP-style spoiled MRF), transverse magnetization is spoiled before each TR;
    /// when `false` (bSSFP-style MRF), full coherent transverse magnetization carries across TRs.
    #[serde(default = "default_true")]
    pub spoiled: bool,
}

fn default_true() -> bool {
    true
}

/// One parameter tuple in an MRF dictionary.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MrfAtomParams {
    pub t1_s: f64,
    pub t2_s: f64,
    #[serde(default = "default_one")]
    pub b1_rel: f64,
    #[serde(default)]
    pub b0_hz: f64,
}

fn default_one() -> f64 {
    1.0
}

/// Simulated MRF dictionary with unit-normalized complex atoms and original L2 norms.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrfDictionary {
    pub params: Vec<MrfAtomParams>,
    /// Unit-normalized complex fingerprints `[n_atoms][n_tr] = [re, im]`.
    pub atoms: Vec<Vec<[f64; 2]>>,
    /// Original pre-normalization L2 norms `[n_atoms]` (used to recover quantitative `M0`).
    pub norms: Vec<f64>,
    pub n_tr: usize,
}

/// Truncated SVD temporal subspace `U_K` (`[n_tr][rank]`) capturing dominant MRF signal energy.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrfSubspace {
    pub n_tr: usize,
    pub rank: usize,
    /// Orthonormal temporal basis vectors `[rank][n_tr]` (each vector unit-norm complex). A
    /// fingerprint `d` is approximated by `sum_k (sum_t conj(U_kt) d_t) U_k`.
    pub basis: Vec<Vec<[f64; 2]>>,
    /// Top singular values `sigma_0 >= sigma_1 >= ... >= sigma_{rank-1}`.
    pub singular_values: Vec<f64>,
    /// Fraction of total dictionary Frobenius energy captured by these `rank` components.
    pub energy_captured: f64,
}

/// Quantitative parameter maps recovered by MRF dictionary matching.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrfMatchResult {
    pub t1_s: Vec<f64>,
    pub t2_s: Vec<f64>,
    pub b1_rel: Vec<f64>,
    pub b0_hz: Vec<f64>,
    pub m0: Vec<f64>,
    pub correlation: Vec<f64>,
    pub best_index: Vec<usize>,
}

fn validate_schedule(sched: &MrfSchedule) -> Result<(), Error> {
    let n = sched.flips_deg.len();
    if n < 2 || sched.trs_s.len() != n {
        return Err(
            Kind::Usage.error("MRF schedule requires >= 2 TRs with matching flips_deg/trs_s")
        );
    }
    if !sched.phases_rad.is_empty() && sched.phases_rad.len() != n {
        return Err(Kind::Usage.error("MRF phases_rad length must match flips_deg"));
    }
    if !sched.te_s.is_finite() || sched.te_s < 0.0 {
        return Err(Kind::Usage.error("MRF te_s must be finite and >= 0"));
    }
    for (&fl, &tr) in sched.flips_deg.iter().zip(&sched.trs_s) {
        if !fl.is_finite() || !tr.is_finite() || tr <= sched.te_s {
            return Err(Kind::Usage.error("MRF TRs must be finite and > te_s"));
        }
    }
    if let Some(ti) = sched.inversion_ti_s
        && (!ti.is_finite() || ti < 0.0)
    {
        return Err(Kind::Usage.error("MRF inversion_ti_s must be finite and >= 0"));
    }
    Ok(())
}

/// Simulate one MRF fingerprint (unnormalized complex transverse signal `[re, im]` at each TE).
pub fn simulate_mrf_atom(sched: &MrfSchedule, p: MrfAtomParams) -> Result<Vec<[f64; 2]>, Error> {
    validate_schedule(sched)?;
    if !(p.t1_s.is_finite()
        && p.t2_s.is_finite()
        && p.b1_rel.is_finite()
        && p.b0_hz.is_finite()
        && p.t1_s > 0.0
        && p.t2_s > 0.0
        && p.t2_s <= p.t1_s * (1.0 + 1e-9)
        && p.b1_rel >= 0.0)
    {
        return Err(
            Kind::Usage.error("invalid MRF atom parameters (require 0 < T2 <= T1, B1 >= 0)")
        );
    }
    let mut m = [0.0_f64, 0.0, 1.0];
    if let Some(ti) = sched.inversion_ti_s {
        // Ideal 180-deg inversion followed by TI relaxation (transverse spoiled).
        let e1 = (-ti / p.t1_s).exp();
        m = [0.0, 0.0, -e1 + (1.0 - e1)];
    }
    let n = sched.flips_deg.len();
    let mut sig = Vec::with_capacity(n);
    let e1_te = (-sched.te_s / p.t1_s).exp();
    let e2_te = (-sched.te_s / p.t2_s).exp();
    let (sn_te, cs_te) = (TAU * p.b0_hz * sched.te_s).sin_cos();

    for i in 0..n {
        if sched.spoiled {
            m[0] = 0.0;
            m[1] = 0.0;
        }
        let alpha = (sched.flips_deg[i] * p.b1_rel).to_radians();
        let phi = if sched.phases_rad.is_empty() { 0.0 } else { sched.phases_rad[i] };
        // Rotate about axis (cos phi, sin phi, 0) by angle alpha (matching Bloch convention).
        let (sp, cp) = phi.sin_cos();
        let (sa, ca) = alpha.sin_cos();
        let mx_p = m[0] * cp + m[1] * sp;
        let my_p = -m[0] * sp + m[1] * cp;
        let my_r = my_p * ca + m[2] * sa;
        let mz_r = -my_p * sa + m[2] * ca;
        m = [mx_p * cp - my_r * sp, mx_p * sp + my_r * cp, mz_r];

        // Evolve to TE (PulseqB0Hz: +b0 turns by +2 pi b0 t; receiver signal is Mx - i My).
        let mx_e = (m[0] * cs_te - m[1] * sn_te) * e2_te;
        let my_e = (m[0] * sn_te + m[1] * cs_te) * e2_te;
        let mz_e = m[2] * e1_te + (1.0 - e1_te);
        // Demodulate by RF phase `phi` and record complex transverse signal.
        let s_re = mx_e * cp + my_e * sp;
        let s_im = mx_e * sp - my_e * cp;
        sig.push([s_re, s_im]);

        // Evolve remaining TR - TE.
        let rem = sched.trs_s[i] - sched.te_s;
        let e1_r = (-rem / p.t1_s).exp();
        let e2_r = (-rem / p.t2_s).exp();
        let (sn_r, cs_r) = (TAU * p.b0_hz * rem).sin_cos();
        m = [
            (mx_e * cs_r - my_e * sn_r) * e2_r,
            (mx_e * sn_r + my_e * cs_r) * e2_r,
            mz_e * e1_r + (1.0 - e1_r),
        ];
    }
    Ok(sig)
}

/// Simulate a complete MRF dictionary in parallel across `grid` parameter tuples.
pub fn simulate_mrf_dictionary(
    sched: &MrfSchedule,
    grid: &[MrfAtomParams],
) -> Result<MrfDictionary, Error> {
    validate_schedule(sched)?;
    if grid.is_empty() {
        return Err(Kind::Usage.error("MRF dictionary grid must be non-empty"));
    }
    let rows: Vec<(Vec<[f64; 2]>, f64)> = grid
        .par_iter()
        .map(|&p| {
            let mut raw = simulate_mrf_atom(sched, p)?;
            let norm = raw.iter().map(|&[r, i]| r * r + i * i).sum::<f64>().sqrt();
            if norm > 1e-30 {
                let inv = 1.0 / norm;
                for v in &mut raw {
                    v[0] *= inv;
                    v[1] *= inv;
                }
            }
            Ok((raw, norm))
        })
        .collect::<Result<_, Error>>()?;
    let (atoms, norms): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    Ok(MrfDictionary { params: grid.to_vec(), atoms, norms, n_tr: sched.flips_deg.len() })
}

#[inline]
fn cdot(a: &[[f64; 2]], b: &[[f64; 2]]) -> [f64; 2] {
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (&[ar, ai], &[br, bi]) in a.iter().zip(b) {
        // sum conj(a) * b
        re += ar * br + ai * bi;
        im += ar * bi - ai * br;
    }
    [re, im]
}

/// Compute the top-`rank` orthonormal temporal SVD basis `U_K` of an MRF dictionary using
/// deterministic complex Hermitian Jacobi eigendecomposition of the `T x T` Gram matrix
/// `G = D^H D`. The fingerprints are the rows of `D = W S V^H`, so they lie in the span of the
/// columns of `conj(V)`: those are the basis.
pub fn compute_svd_basis(dict: &MrfDictionary, rank: usize) -> Result<MrfSubspace, Error> {
    let t = dict.n_tr;
    if t == 0 || dict.atoms.is_empty() {
        return Err(Kind::Usage.error("cannot compute SVD basis of an empty MRF dictionary"));
    }
    if rank == 0 || rank > t {
        return Err(Kind::Usage.error(format!("SVD rank {rank} must lie in 1..={t}")));
    }
    // Build Hermitian `T x T` Gram matrix G_{ab} = sum_m conj(D_{m,a}) D_{m,b} (upper triangle).
    let (mut g_re, mut g_im) = if dict.atoms.len() >= 128 {
        dict.atoms
            .par_chunks(64)
            .fold(
                || (vec![0.0_f64; t * t], vec![0.0_f64; t * t]),
                |(mut gr, mut gi), chunk| {
                    for atom in chunk {
                        for a in 0..t {
                            let [ar, ai] = atom[a];
                            let row = a * t;
                            for b in a..t {
                                let [br, bi] = atom[b];
                                gr[row + b] += ar * br + ai * bi;
                                gi[row + b] += ar * bi - ai * br;
                            }
                        }
                    }
                    (gr, gi)
                },
            )
            .reduce(
                || (vec![0.0_f64; t * t], vec![0.0_f64; t * t]),
                |(mut gr0, mut gi0), (gr1, gi1)| {
                    for (a, b) in gr0.iter_mut().zip(&gr1) {
                        *a += *b;
                    }
                    for (a, b) in gi0.iter_mut().zip(&gi1) {
                        *a += *b;
                    }
                    (gr0, gi0)
                },
            )
    } else {
        let mut gr = vec![0.0_f64; t * t];
        let mut gi = vec![0.0_f64; t * t];
        for atom in &dict.atoms {
            for a in 0..t {
                let [ar, ai] = atom[a];
                let row = a * t;
                for b in a..t {
                    let [br, bi] = atom[b];
                    gr[row + b] += ar * br + ai * bi;
                    gi[row + b] += ar * bi - ai * br;
                }
            }
        }
        (gr, gi)
    };
    for a in 0..t {
        g_im[a * t + a] = 0.0;
        for b in (a + 1)..t {
            g_re[b * t + a] = g_re[a * t + b];
            g_im[b * t + a] = -g_im[a * t + b];
        }
    }
    let total_energy: f64 = (0..t).map(|i| g_re[i * t + i]).sum();

    // Direct T x T complex Hermitian cyclic Jacobi eigensolver:
    // For g_pq = r * exp(i phi), apply unitary U with U_pp = c, U_pq = s*e^{i phi},
    // U_qp = -s*e^{-i phi}, U_qq = c where tau = (g_qq - g_pp)/(2 r), t = sign(tau)/(|tau|+sqrt(1+tau^2)).
    let mut v_re = vec![0.0_f64; t * t];
    let mut v_im = vec![0.0_f64; t * t];
    for i in 0..t {
        v_re[i * t + i] = 1.0;
    }
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..t {
            for q in (p + 1)..t {
                let pr = g_re[p * t + q];
                let pi = g_im[p * t + q];
                let r_mag = pr.hypot(pi);
                max_off = max_off.max(r_mag);
                if r_mag <= 1e-14 {
                    continue;
                }
                let ep_re = pr / r_mag; // cos(phi)
                let ep_im = pi / r_mag; // sin(phi)
                let app = g_re[p * t + p];
                let aqq = g_re[q * t + q];
                let tau = (aqq - app) / (2.0 * r_mag);
                let t_rot = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t_rot * t_rot).sqrt();
                let s = t_rot * c;
                let s_ep_re = s * ep_re;
                let s_ep_im = s * ep_im;
                g_re[p * t + p] = app - t_rot * r_mag;
                g_re[q * t + q] = aqq + t_rot * r_mag;
                g_re[p * t + q] = 0.0;
                g_im[p * t + q] = 0.0;
                g_re[q * t + p] = 0.0;
                g_im[q * t + p] = 0.0;

                for k in 0..t {
                    if k != p && k != q {
                        let gkp_r = g_re[k * t + p];
                        let gkp_i = g_im[k * t + p];
                        let gkq_r = g_re[k * t + q];
                        let gkq_i = g_im[k * t + q];
                        // g'_kp = c * g_kp - s * e^{-i phi} * g_kq
                        let np_r = c * gkp_r - (s_ep_re * gkq_r + s_ep_im * gkq_i);
                        let np_i = c * gkp_i - (s_ep_re * gkq_i - s_ep_im * gkq_r);
                        // g'_kq = s * e^{+i phi} * g_kp + c * g_kq
                        let nq_r = (s_ep_re * gkp_r - s_ep_im * gkp_i) + c * gkq_r;
                        let nq_i = (s_ep_re * gkp_i + s_ep_im * gkp_r) + c * gkq_i;
                        g_re[k * t + p] = np_r;
                        g_im[k * t + p] = np_i;
                        g_re[p * t + k] = np_r;
                        g_im[p * t + k] = -np_i;
                        g_re[k * t + q] = nq_r;
                        g_im[k * t + q] = nq_i;
                        g_re[q * t + k] = nq_r;
                        g_im[q * t + k] = -nq_i;
                    }
                    let vkp_r = v_re[k * t + p];
                    let vkp_i = v_im[k * t + p];
                    let vkq_r = v_re[k * t + q];
                    let vkq_i = v_im[k * t + q];
                    v_re[k * t + p] = c * vkp_r - (s_ep_re * vkq_r + s_ep_im * vkq_i);
                    v_im[k * t + p] = c * vkp_i - (s_ep_re * vkq_i - s_ep_im * vkq_r);
                    v_re[k * t + q] = (s_ep_re * vkp_r - s_ep_im * vkp_i) + c * vkq_r;
                    v_im[k * t + q] = (s_ep_re * vkp_i + s_ep_im * vkp_r) + c * vkq_i;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..t).collect();
    order.sort_by(|&a, &b| g_re[b * t + b].total_cmp(&g_re[a * t + a]));

    let mut basis: Vec<Vec<[f64; 2]>> = Vec::with_capacity(rank);
    let mut singular_values = Vec::with_capacity(rank);
    let mut captured = 0.0_f64;
    for &col in order.iter().take(rank) {
        let eig = g_re[col * t + col].max(0.0);
        let mut v: Vec<[f64; 2]> =
            (0..t).map(|r| [v_re[r * t + col], -v_im[r * t + col]]).collect();
        let nrm = v.iter().map(|&[r, i]| r * r + i * i).sum::<f64>().sqrt();
        if nrm > 1e-30 {
            let inv = 1.0 / nrm;
            for z in &mut v {
                z[0] *= inv;
                z[1] *= inv;
            }
        }
        basis.push(v);
        singular_values.push(eig.sqrt());
        captured += eig;
    }
    let energy_captured =
        if total_energy > 1e-30 { (captured / total_energy).min(1.0) } else { 1.0 };
    Ok(MrfSubspace { n_tr: t, rank: basis.len(), basis, singular_values, energy_captured })
}

/// Project a full-length complex time series (or dictionary atom) onto an MRF SVD subspace.
pub fn project_to_subspace(
    subspace: &MrfSubspace,
    signal: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, Error> {
    if signal.len() != subspace.n_tr {
        return Err(Kind::Usage.error(format!(
            "signal length {} does not match subspace n_tr {}",
            signal.len(),
            subspace.n_tr
        )));
    }
    Ok(subspace.basis.iter().map(|b| cdot(b, signal)).collect())
}

/// Match measured voxel time series (full-length `n_tr` OR compressed `rank` when `subspace` is
/// `Some`) against `dict` using parallel maximum inner-product matching.
pub fn match_mrf_dictionary(
    dict: &MrfDictionary,
    voxels: &[Vec<[f64; 2]>],
    subspace: Option<&MrfSubspace>,
) -> Result<MrfMatchResult, Error> {
    if dict.atoms.is_empty() || voxels.is_empty() {
        return Err(Kind::Usage.error("MRF matching requires non-empty dictionary and voxels"));
    }
    // Prepare contiguous flattened dictionary `[n_atoms * want_len]` to eliminate pointer chasing.
    let n_atoms = dict.atoms.len();
    let (flat_dict, dict_scales, want_len): (Vec<[f64; 2]>, Vec<f64>, usize) =
        if let Some(sub) = subspace {
            let r = sub.rank;
            let mut dv = Vec::with_capacity(n_atoms * r);
            let mut ds = Vec::with_capacity(n_atoms);
            for (atom, &orig_norm) in dict.atoms.iter().zip(&dict.norms) {
                let start = dv.len();
                let mut pn2 = 0.0_f64;
                for b in &sub.basis {
                    let c = cdot(b, atom);
                    pn2 += c[0] * c[0] + c[1] * c[1];
                    dv.push(c);
                }
                let pn = pn2.sqrt();
                if pn > 1e-30 {
                    let inv = 1.0 / pn;
                    for z in &mut dv[start..] {
                        z[0] *= inv;
                        z[1] *= inv;
                    }
                }
                ds.push(orig_norm * pn);
            }
            (dv, ds, r)
        } else {
            let len = dict.n_tr;
            let mut dv = Vec::with_capacity(n_atoms * len);
            for atom in &dict.atoms {
                dv.extend_from_slice(atom);
            }
            (dv, dict.norms.clone(), len)
        };
    for v in voxels {
        if v.len() != want_len {
            return Err(Kind::Usage.error(format!(
                "voxel signal length {} does not match dictionary length {want_len}",
                v.len()
            )));
        }
    }

    let matched: Vec<(usize, f64, f64)> = voxels
        .par_iter()
        .map(|vox| {
            let v_norm = vox.iter().map(|&[r, i]| r * r + i * i).sum::<f64>().sqrt();
            if v_norm <= 1e-30 {
                return (0usize, 0.0_f64, 0.0_f64);
            }
            let mut best_idx = 0usize;
            let mut best_ip2 = -1.0_f64;
            for (idx, atom) in flat_dict.chunks_exact(want_len).enumerate() {
                let [dr, di] = cdot(atom, vox);
                let ip2 = dr * dr + di * di;
                if ip2 > best_ip2 {
                    best_ip2 = ip2;
                    best_idx = idx;
                }
            }
            let best_ip = best_ip2.max(0.0).sqrt();
            let corr = (best_ip / v_norm).clamp(0.0, 1.0);
            let scale = dict_scales[best_idx];
            let m0 = if scale > 1e-30 { best_ip / scale } else { 0.0 };
            (best_idx, m0, corr)
        })
        .collect();

    let n = voxels.len();
    let mut t1_s = Vec::with_capacity(n);
    let mut t2_s = Vec::with_capacity(n);
    let mut b1_rel = Vec::with_capacity(n);
    let mut b0_hz = Vec::with_capacity(n);
    let mut m0 = Vec::with_capacity(n);
    let mut correlation = Vec::with_capacity(n);
    let mut best_index = Vec::with_capacity(n);
    for (idx, amp, corr) in matched {
        let p = dict.params[idx];
        t1_s.push(p.t1_s);
        t2_s.push(p.t2_s);
        b1_rel.push(p.b1_rel);
        b0_hz.push(p.b0_hz);
        m0.push(amp);
        correlation.push(corr);
        best_index.push(idx);
    }
    Ok(MrfMatchResult { t1_s, t2_s, b1_rel, b0_hz, m0, correlation, best_index })
}

/// Frames that share a trajectory, with `exp(-i 2 pi k.r)` if it fits in memory.
struct Group<'a> {
    frames: Vec<usize>,
    ks: &'a [[f64; 3]],
    /// `[samples * voxels]`
    phases: Option<Vec<[f64; 2]>>,
}

/// Group the frames by trajectory. The normal operator then needs one small temporal Gram matrix
/// per trajectory instead of a transform per frame.
fn trajectory_groups<'a>(
    k_per_m_frames: &'a [Vec<[f64; 3]>],
    positions: &[[f64; 3]],
) -> Vec<Group<'a>> {
    let mut known: HashMap<Vec<[u64; 3]>, usize> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for (ti, ks) in k_per_m_frames.iter().enumerate() {
        let key: Vec<[u64; 3]> = ks.iter().map(|k| k.map(f64::to_bits)).collect();
        let gid = *known.entry(key).or_insert_with(|| {
            groups.push(Group { frames: Vec::new(), ks, phases: None });
            groups.len() - 1
        });
        groups[gid].frames.push(ti);
    }
    // At most 4 MiB of phases (16 B per entry).
    let unique_k: usize = groups.iter().map(|g| g.ks.len()).sum();
    if unique_k.saturating_mul(positions.len()) <= 262_144 {
        groups.par_iter_mut().for_each(|group| {
            let mut table = Vec::with_capacity(group.ks.len() * positions.len());
            for k in group.ks {
                table.extend(positions.iter().map(|r| turn(-TAU, k, r)));
            }
            group.phases = Some(table);
        });
    }
    groups
}

/// `exp(i sign (k . r))` with `sign` plus or minus `2 pi`.
#[inline]
fn turn(sign: f64, k: &[f64; 3], r: &[f64; 3]) -> [f64; 2] {
    let (sn, cs) = (sign * (k[0] * r[0] + k[1] * r[1] + k[2] * r[2])).sin_cos();
    [cs, sn]
}

/// `sum_k y(k) exp(i 2 pi k.r)` at one place.
fn adjoint_at(ks: &[[f64; 3]], ys: &[[f64; 2]], r: &[f64; 3]) -> [f64; 2] {
    let (mut fr, mut fi) = (0.0_f64, 0.0_f64);
    for (k, &[yr, yi]) in ks.iter().zip(ys) {
        let [cs, sn] = turn(TAU, k, r);
        fr += yr * cs - yi * sn;
        fi += yr * sn + yi * cs;
    }
    [fr, fi]
}

/// One sample of coefficient `k` of the image `p`, given the phase of every voxel.
#[inline]
fn project(
    phases: impl Iterator<Item = [f64; 2]>,
    p: &[[f64; 2]],
    k_rank: usize,
    k: usize,
) -> [f64; 2] {
    let (mut sr, mut si) = (0.0_f64, 0.0_f64);
    for (v, [cs, sn]) in phases.enumerate() {
        let [pr, pi] = p[v * k_rank + k];
        sr += pr * cs - pi * sn;
        si += pr * sn + pi * cs;
    }
    [sr, si]
}

/// The transform of every frame between subspace coefficients `[voxel * rank]` and samples.
struct SubspaceEncoding<'a> {
    subspace: &'a MrfSubspace,
    k_frames: &'a [Vec<[f64; 3]>],
    positions: Vec<[f64; 3]>,
    scale: f64,
    groups: Vec<Group<'a>>,
}

impl SubspaceEncoding<'_> {
    /// `out[v][rank] += (F^H y)[v]` for coefficient `k` of one group.
    fn group_adjoint(&self, group: &Group, yk: &[[f64; 2]], k: usize, out: &mut [[f64; 2]]) {
        let (nv, k_rank, scale) = (self.positions.len(), self.subspace.rank, self.scale);
        if let Some(table) = &group.phases {
            for (row, &[yr, yi]) in table.chunks_exact(nv).zip(yk) {
                for (v, &[cs, sn]) in row.iter().enumerate() {
                    // conj(exp(-i ph)) = exp(+i ph) = (cs, -sn)
                    out[v * k_rank + k][0] += (yr * cs + yi * sn) * scale;
                    out[v * k_rank + k][1] += (yi * cs - yr * sn) * scale;
                }
            }
        } else {
            for (v, r) in self.positions.iter().enumerate() {
                let [fr, fi] = adjoint_at(group.ks, yk, r);
                out[v * k_rank + k][0] += fr * scale;
                out[v * k_rank + k][1] += fi * scale;
            }
        }
    }

    /// Samples of coefficient `k` of the image `p` on the trajectory of one group.
    fn group_forward(&self, group: &Group, p: &[[f64; 2]], k: usize, yk: &mut [[f64; 2]]) {
        let (nv, k_rank) = (self.positions.len(), self.subspace.rank);
        if let Some(table) = &group.phases {
            for (row, y) in table.chunks_exact(nv).zip(yk) {
                *y = project(row.iter().copied(), p, k_rank, k);
            }
        } else {
            for (kp, y) in group.ks.iter().zip(yk) {
                *y = project(self.positions.iter().map(|r| turn(-TAU, kp, r)), p, k_rank, k);
            }
        }
    }

    /// `F^H y` of all frames. Per group the samples are first summed over time:
    /// `b[v][k] = sum_g (F_g^H (sum_{t in g} conj(U_{k,t}) y_t))[v]`.
    fn grouped_rhs(&self, kspace_frames: &[Vec<[f64; 2]>], b: &mut [[f64; 2]]) {
        let partials: Vec<Vec<[f64; 2]>> = self
            .groups
            .par_iter()
            .map(|group| {
                let mut acc = vec![[0.0_f64; 2]; b.len()];
                let mut yk = vec![[0.0_f64; 2]; group.ks.len()];
                for k in 0..self.subspace.rank {
                    yk.fill([0.0, 0.0]);
                    for &ti in &group.frames {
                        let [ur, ui] = self.subspace.basis[k][ti];
                        for (dst, &[yr, yi]) in yk.iter_mut().zip(&kspace_frames[ti]) {
                            // conj(U) * y
                            dst[0] += ur * yr + ui * yi;
                            dst[1] += ur * yi - ui * yr;
                        }
                    }
                    self.group_adjoint(group, &yk, k, &mut acc);
                }
                acc
            })
            .collect();
        add_all(b, &partials);
    }

    /// `M_{k,k'} = sum_{t in g} conj(U_{k,t}) U_{k',t}` of one group.
    fn gram(&self, group: &Group) -> Vec<[f64; 2]> {
        let (k_rank, basis) = (self.subspace.rank, &self.subspace.basis);
        let mut m = vec![[0.0_f64; 2]; k_rank * k_rank];
        for &ti in &group.frames {
            for k in 0..k_rank {
                let [ur, ui] = basis[k][ti];
                for kp in 0..k_rank {
                    let [vr, vi] = basis[kp][ti];
                    m[k * k_rank + kp][0] += ur * vr + ui * vi;
                    m[k * k_rank + kp][1] += ur * vi - ui * vr;
                }
            }
        }
        m
    }

    /// `ap[v][k] += sum_g sum_{k'} M^(g)_{k,k'} (F_g^H F_g p_{k'})[v]`.
    fn grouped_normal(&self, grams: &[Vec<[f64; 2]>], p: &[[f64; 2]], ap: &mut [[f64; 2]]) {
        let k_rank = self.subspace.rank;
        let partials: Vec<Vec<[f64; 2]>> = self
            .groups
            .par_iter()
            .zip(grams)
            .map(|(group, gram)| {
                let mut yk = vec![[0.0_f64; 2]; group.ks.len()];
                let mut fk = vec![[0.0_f64; 2]; p.len()];
                for k in 0..k_rank {
                    self.group_forward(group, p, k, &mut yk);
                    self.group_adjoint(group, &yk, k, &mut fk);
                }
                let mut out = vec![[0.0_f64; 2]; p.len()];
                for (out_v, fk_v) in out.chunks_exact_mut(k_rank).zip(fk.chunks_exact(k_rank)) {
                    for (o, row) in out_v.iter_mut().zip(gram.chunks_exact(k_rank)) {
                        for (&[mr, mi], &[fr, fi]) in row.iter().zip(fk_v) {
                            o[0] += mr * fr - mi * fi;
                            o[1] += mr * fi + mi * fr;
                        }
                    }
                }
                out
            })
            .collect();
        add_all(ap, &partials);
    }

    /// Samples of every frame for the coefficients `p`.
    fn frames_forward(&self, p: &[[f64; 2]], frames: &mut [Vec<[f64; 2]>]) {
        let (k_rank, basis) = (self.subspace.rank, &self.subspace.basis);
        frames.par_iter_mut().zip(self.k_frames).enumerate().for_each_init(
            || vec![[0.0_f64; 2]; self.positions.len()],
            |image, (ti, (ys, ks))| {
                for (v, slot) in image.iter_mut().enumerate() {
                    let (mut xr, mut xi) = (0.0, 0.0);
                    for k in 0..k_rank {
                        let [ur, ui] = basis[k][ti];
                        let [ar, ai] = p[v * k_rank + k];
                        xr += ur * ar - ui * ai;
                        xi += ur * ai + ui * ar;
                    }
                    *slot = [xr, xi];
                }
                for (k, y) in ks.iter().zip(ys) {
                    let (mut sr, mut si) = (0.0, 0.0);
                    for (r, &[xr, xi]) in self.positions.iter().zip(image.iter()) {
                        let [cs, sn] = turn(-TAU, k, r);
                        sr += xr * cs - xi * sn;
                        si += xr * sn + xi * cs;
                    }
                    *y = [sr, si];
                }
            },
        );
    }

    /// `out[v][k] += sum_t conj(U_{k,t}) (F_t^H y_t)[v]`, one frame after the other.
    fn frames_adjoint(&self, frames: &[Vec<[f64; 2]>], out: &mut [[f64; 2]]) {
        let k_rank = self.subspace.rank;
        out.par_chunks_exact_mut(k_rank).zip(&self.positions).for_each(|(out_v, r)| {
            for (ti, (ks, ys)) in self.k_frames.iter().zip(frames).enumerate() {
                let [fr, fi] = adjoint_at(ks, ys, r).map(|v| v * self.scale);
                for (k, o) in out_v.iter_mut().enumerate() {
                    let [ur, ui] = self.subspace.basis[k][ti];
                    o[0] += ur * fr + ui * fi;
                    o[1] += ur * fi - ui * fr;
                }
            }
        });
    }
}

fn add_all(sum: &mut [[f64; 2]], partials: &[Vec<[f64; 2]>]) {
    for part in partials {
        for (dst, src) in sum.iter_mut().zip(part) {
            dst[0] += src[0];
            dst[1] += src[1];
        }
    }
}

fn check_frames(
    n_tr: usize,
    k_per_m_frames: &[Vec<[f64; 3]>],
    kspace_frames: &[Vec<[f64; 2]>],
) -> Result<(), Error> {
    if k_per_m_frames.len() != n_tr || kspace_frames.len() != n_tr {
        return Err(Kind::Usage.error("k_per_m_frames and kspace_frames must have length n_tr"));
    }
    for (i, (k, y)) in k_per_m_frames.iter().zip(kspace_frames).enumerate() {
        if k.len() != y.len() {
            return Err(Kind::Usage.error(format!(
                "MRF frame {i} has {} k-space positions but {} samples",
                k.len(),
                y.len()
            )));
        }
        if !k.iter().flatten().chain(y.iter().flatten()).all(|v| v.is_finite()) {
            return Err(Kind::Usage.error(format!("MRF frame {i} holds a non-finite number")));
        }
    }
    Ok(())
}

/// Low-rank temporal subspace adjoint + Conjugate-Gradient reconstruction for multi-TR MRF k-space.
///
/// Solves `min_alpha sum_t || F_t (sum_k U_{k,t} alpha_k) - y_t ||_2^2 + lambda ||alpha||_2^2`,
/// with voxel `i` at `(i - n/2) * fov/n`, as in every other reconstruction and in the phantoms,
/// returning per-voxel compressed subspace coefficient vectors `[n_voxels][rank]` ready for direct
/// [`match_mrf_dictionary`] with `Some(&subspace)`.
pub fn reconstruct_mrf_subspace(
    dims: [usize; 3],
    fov_m: [f64; 3],
    subspace: &MrfSubspace,
    k_per_m_frames: &[Vec<[f64; 3]>],
    kspace_frames: &[Vec<[f64; 2]>],
    lambda: f64,
    max_iter: usize,
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    let t = subspace.n_tr;
    let k_rank = subspace.rank;
    check_frames(t, k_per_m_frames, kspace_frames)?;
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(Kind::Usage.error("MRF lambda must be finite and >= 0"));
    }
    if dims.contains(&0) || !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Kind::Usage.error("invalid dims or fov_m for MRF subspace reconstruction"));
    }
    let [nx, ny, nz] = dims;
    let nv = nx * ny * nz;
    let at = |i: usize, axis: usize| {
        (i as f64 - (dims[axis] / 2) as f64) * fov_m[axis] / dims[axis] as f64
    };
    let mut positions = Vec::with_capacity(nv);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                positions.push([at(ix, 0), at(iy, 1), at(iz, 2)]);
            }
        }
    }
    let scale = 1.0 / (nv as f64).max(1.0);

    let groups = trajectory_groups(k_per_m_frames, &positions);
    let use_grouped = groups.len() * k_rank < t;
    let enc = SubspaceEncoding { subspace, k_frames: k_per_m_frames, positions, scale, groups };
    let mut b = vec![[0.0_f64; 2]; nv * k_rank];
    let mut grams = Vec::new();
    let mut frames = Vec::new();
    if use_grouped {
        enc.grouped_rhs(kspace_frames, &mut b);
        grams = enc.groups.iter().map(|group| enc.gram(group)).collect();
    } else {
        enc.frames_adjoint(kspace_frames, &mut b);
        frames = k_per_m_frames.iter().map(|ks| vec![[0.0_f64; 2]; ks.len()]).collect();
    }

    let mut ap = vec![[0.0_f64; 2]; nv * k_rank];
    let mut x = vec![[0.0_f64; 2]; nv * k_rank];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rs_old: f64 = r.iter().map(|&[a, b]| a * a + b * b).sum();
    let b_norm = rs_old.sqrt().max(1e-30);
    for _ in 0..max_iter.max(1) {
        if rs_old.sqrt() / b_norm < 1e-8 {
            break;
        }
        ap.fill([0.0, 0.0]);
        if use_grouped {
            enc.grouped_normal(&grams, &p, &mut ap);
        } else {
            enc.frames_forward(&p, &mut frames);
            enc.frames_adjoint(&frames, &mut ap);
        }
        if lambda > 0.0 {
            for (o, &a) in ap.iter_mut().zip(&p) {
                o[0] += lambda * a[0];
                o[1] += lambda * a[1];
            }
        }
        let denom: f64 = p.iter().zip(&ap).map(|(&[pr, pi], &[ar, ai])| pr * ar + pi * ai).sum();
        if denom <= 1e-30 {
            break;
        }
        let alpha_step = rs_old / denom;
        for ((xi, ri), (&pi, &api)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&ap)) {
            xi[0] += alpha_step * pi[0];
            xi[1] += alpha_step * pi[1];
            ri[0] -= alpha_step * api[0];
            ri[1] -= alpha_step * api[1];
        }
        let rs_new: f64 = r.iter().map(|&[a, b]| a * a + b * b).sum();
        let beta = rs_new / rs_old.max(1e-30);
        for (pi, &ri) in p.iter_mut().zip(&r) {
            pi[0] = ri[0] + beta * pi[0];
            pi[1] = ri[1] + beta * pi[1];
        }
        rs_old = rs_new;
    }

    Ok(x.chunks_exact(k_rank).map(<[[f64; 2]]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrf_dictionary_svd_matching_and_subspace_recon_recover_exact_t1_t2() {
        let n_tr = 24;
        let flips_deg: Vec<f64> = (0..n_tr)
            .map(|i| 10.0 + 45.0 * (std::f64::consts::PI * i as f64 / n_tr as f64).sin())
            .collect();
        let trs_s: Vec<f64> = (0..n_tr).map(|i| 0.012 + 0.002 * ((i % 4) as f64)).collect();
        let sched = MrfSchedule {
            flips_deg,
            trs_s,
            te_s: 0.002,
            phases_rad: Vec::new(),
            inversion_ti_s: Some(0.02),
            spoiled: false,
        };
        let mut grid = Vec::new();
        for &t1 in &[0.6, 1.0, 1.5, 2.5] {
            for &t2 in &[0.04, 0.08, 0.14] {
                grid.push(MrfAtomParams { t1_s: t1, t2_s: t2, b1_rel: 1.0, b0_hz: 0.0 });
            }
        }
        let dict = simulate_mrf_dictionary(&sched, &grid).unwrap();
        let sub = compute_svd_basis(&dict, 5).unwrap();
        assert!(sub.energy_captured > 0.999, "SVD energy={}", sub.energy_captured);

        // 1. Exact recovery from full and compressed fingerprints.
        let true_a = simulate_mrf_atom(&sched, grid[4]).unwrap(); // T1=1.0, T2=0.08
        let true_b: Vec<[f64; 2]> = simulate_mrf_atom(&sched, grid[11])
            .unwrap()
            .into_iter()
            .map(|[r, i]| [2.0 * r, 2.0 * i])
            .collect();
        let full_m = match_mrf_dictionary(&dict, &[true_a.clone(), true_b.clone()], None).unwrap();
        assert_eq!(full_m.best_index, vec![4, 11]);
        assert!((full_m.m0[0] - 1.0).abs() < 1e-10 && (full_m.m0[1] - 2.0).abs() < 1e-10);
        assert!(full_m.correlation[0] > 0.999999);

        let proj_a = project_to_subspace(&sub, &true_a).unwrap();
        let proj_b = project_to_subspace(&sub, &true_b).unwrap();
        let svd_m = match_mrf_dictionary(&dict, &[proj_a, proj_b], Some(&sub)).unwrap();
        assert_eq!(svd_m.best_index, vec![4, 11]);
        assert!((svd_m.m0[1] - 2.0).abs() < 1e-2);

        // 2. Low-rank temporal subspace k-space reconstruction on a 4x4 phantom.
        let dims = [4, 4, 1];
        let fov = [0.08, 0.08, 0.01];
        let mut ks = Vec::new();
        for iy in 0..4 {
            let ky = (iy as f64 - 2.0) / fov[1];
            for ix in 0..4 {
                let kx = (ix as f64 - 2.0) / fov[0];
                ks.push([kx, ky, 0.0]);
            }
        }
        // Place tissue A at voxel 5 and tissue B at voxel 10.
        let mut pos = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                pos.push([(ix as f64 - 2.0) / 4.0 * fov[0], (iy as f64 - 2.0) / 4.0 * fov[1], 0.0]);
            }
        }
        let k_frames: Vec<Vec<[f64; 3]>> = (0..n_tr).map(|_| ks.clone()).collect();
        let y_frames: Vec<Vec<[f64; 2]>> = (0..n_tr)
            .map(|ti| {
                ks.iter()
                    .map(|kp| {
                        let mut acc = [0.0, 0.0];
                        for (vid, sig) in [(5usize, true_a[ti]), (10usize, true_b[ti])] {
                            let ph = -TAU * (kp[0] * pos[vid][0] + kp[1] * pos[vid][1]);
                            let (sn, cs) = ph.sin_cos();
                            acc[0] += sig[0] * cs - sig[1] * sn;
                            acc[1] += sig[0] * sn + sig[1] * cs;
                        }
                        acc
                    })
                    .collect()
            })
            .collect();
        let coeffs =
            reconstruct_mrf_subspace(dims, fov, &sub, &k_frames, &y_frames, 1e-6, 15).unwrap();
        let rec_match = match_mrf_dictionary(&dict, &coeffs, Some(&sub)).unwrap();
        assert_eq!(rec_match.best_index[5], 4);
        assert_eq!(rec_match.best_index[10], 11);

        // 3. Adversarial checks.
        assert!(compute_svd_basis(&dict, 0).is_err());
        assert!(
            simulate_mrf_atom(
                &sched,
                MrfAtomParams { t1_s: 0.1, t2_s: 0.5, b1_rel: 1.0, b0_hz: 0.0 }
            )
            .is_err()
        );
    }

    /// Fingerprints with RF phases and off-resonance are complex. The basis used to be the
    /// conjugate of theirs, so it held less of them than `energy_captured` said.
    #[test]
    fn subspace_holds_the_energy_it_reports_for_complex_fingerprints() {
        let n_tr = 30;
        let sched = MrfSchedule {
            flips_deg: (0..n_tr).map(|i| 10.0 + 50.0 * (0.2 * i as f64).sin().abs()).collect(),
            trs_s: (0..n_tr).map(|i| 0.012 + 0.001 * (i % 5) as f64).collect(),
            te_s: 0.003,
            phases_rad: (0..n_tr).map(|i| 0.05 * (i * i) as f64).collect(),
            inversion_ti_s: Some(0.02),
            spoiled: false,
        };
        let grid: Vec<MrfAtomParams> = [0.7, 1.2, 2.0]
            .into_iter()
            .flat_map(|t1_s| {
                [-12.0, 5.0, 20.0].map(|b0_hz| MrfAtomParams {
                    t1_s,
                    t2_s: 0.07,
                    b1_rel: 1.0,
                    b0_hz,
                })
            })
            .collect();
        let dict = simulate_mrf_dictionary(&sched, &grid).unwrap();
        for rank in [1, 2, 4] {
            let sub = compute_svd_basis(&dict, rank).unwrap();
            let kept: f64 = dict
                .atoms
                .iter()
                .map(|a| {
                    let c = project_to_subspace(&sub, a).unwrap();
                    c.iter().map(|&[r, i]| r * r + i * i).sum::<f64>()
                })
                .sum::<f64>()
                / grid.len() as f64;
            assert!(
                (kept - sub.energy_captured).abs() < 1e-9,
                "rank {rank}: keeps {kept}, reports {}",
                sub.energy_captured
            );
        }
    }

    /// A point on the voxel grid of the phantoms belongs in one voxel; the grid of the
    /// reconstruction used to lie half a voxel off for an even matrix.
    #[test]
    fn subspace_recon_puts_a_point_in_its_own_voxel() {
        let sub = MrfSubspace {
            n_tr: 2,
            rank: 1,
            basis: vec![vec![[0.6, 0.0], [0.0, 0.8]]],
            singular_values: vec![1.0],
            energy_captured: 1.0,
        };
        for n in [4usize, 5] {
            let (fov, half, voxel) = (0.08, (n / 2) as f64, 1usize);
            let x = (voxel as f64 - half) * fov / n as f64;
            let k: Vec<[f64; 3]> = (0..n).map(|i| [(i as f64 - half) / fov, 0.0, 0.0]).collect();
            let frames: Vec<Vec<[f64; 2]>> = sub.basis[0]
                .iter()
                .map(|&[ur, ui]| {
                    k.iter()
                        .map(|k| {
                            let (s, c) = (-TAU * k[0] * x).sin_cos();
                            [ur * c - ui * s, ur * s + ui * c]
                        })
                        .collect()
                })
                .collect();
            let recon = |frames: &[Vec<[f64; 2]>], lambda: f64| {
                let ks = [k.clone(), k.clone()];
                reconstruct_mrf_subspace(
                    [n, 1, 1],
                    [fov, 0.01, 0.01],
                    &sub,
                    &ks,
                    frames,
                    lambda,
                    20,
                )
            };
            let c = recon(&frames, 0.0).unwrap();
            for (i, c) in c.iter().enumerate() {
                let want = f64::from(u8::from(i == voxel));
                assert!((c[0][0] - want).hypot(c[0][1]) < 1e-9, "n {n}, voxel {i}: {:?}", c[0]);
            }
            let mut short = frames.clone();
            short[1].pop();
            assert!(recon(&short, 0.0).is_err(), "a missing sample is refused");
            assert!(recon(&frames, f64::NAN).is_err() && recon(&frames, -1.0).is_err());
        }
    }
}
