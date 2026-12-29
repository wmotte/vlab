//! Multi-channel pTx global and 10g local SAR via Virtual Observation Points (VOPs).
//!
//! Reference: Eichfelder & Gebhardt (2011), MRM 66:1468-1476, doi:10.1002/mrm.22927.
//! Design limits:
//! - Whole-head SAR: 2.0 W/kg (6 min) and 4.0 W/kg (10 s).
//! - Local 10g SAR: 10.0 / safety_factor W/kg (6 min, <= 7.1 W/kg for default margin 1.4)
//!   and twice that over 10 s.
//!
//! Every Q-matrix / VOP is verified to be Hermitian and positive semidefinite via
//! exact eigendecomposition; invalid matrices are never cleared.

use crate::{
    Nucleus,
    error::{Error, Kind},
    limits::{IEC_LOCAL_10G_LIMIT as SAFETY_IEC_LOCAL_10G, ROUNDING, SAR_WINDOWS},
    window::RunningTotal,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Maximum supported transmit channel count for dense VOP eigendecomposition.
const MAX_CHANNELS: usize = 16;
/// IEC 60601-2-33 normal mode local 10g SAR limit in the head (W/kg, 6 min).
pub const IEC_LOCAL_10G_LIMIT: f64 = SAFETY_IEC_LOCAL_10G;
/// Project head-average SAR design limit (W/kg, 6 min), matching `safety::SAR_WINDOWS`.
pub const HEAD_LIMIT_6MIN: f64 = SAR_WINDOWS[1].1;

pub use vlab_pulseq::seq::ptx::BlockDrive;

pub type Complex = [f64; 2];

/// Where the matrices of a local SAR model come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    /// Matrices from a heterogeneous anatomical field simulation of the real coil, or measured.
    FieldModel,
    /// Matrices from an analytical/EM uniform-sphere head benchmark without anatomical hotspots.
    UniformSphere,
    /// Made up to test the calculation. The outcome is 'not assessed' at best.
    Synthetic,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VopModel {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub source: String,
    /// Optional provenance marker matching `Evidence` (`field_model`,
    /// `uniform_sphere`, or `synthetic`). Synthetic VOPs are never cleared in `vlab check`.
    #[serde(default)]
    pub evidence: Option<Evidence>,
    /// Optional nominal field strength in tesla (e.g. 7.0) for frequency-match screening.
    #[serde(default)]
    pub field_t: Option<f64>,
    /// Optional target NMR nucleus (default `h1`), e.g. `"h1"`, `"na23"`, `"p31"`.
    #[serde(default)]
    pub nucleus: Option<String>,
    pub channels: usize,
    /// Conservative inter-subject / modelling safety factor (>= 1.0, default 1.4 per De Greef 2013)
    /// applied to local 10g VOP SAR (and to `q_head` unless `head_safety_factor` is specified).
    pub safety_factor: f64,
    /// Optional separate safety factor for whole-head average SAR `q_head` (>= 1.0).
    /// Set to `1.0` when `q_head` is already calibrated conservatively for whole-head SAR so the
    /// 2.0 W/kg head limit is not double-penalised by the 1.4x local-hotspot margin.
    #[serde(default)]
    pub head_safety_factor: Option<f64>,
    /// Optional default conversion from Pulseq Hz to transmit drive volts (V / Hz).
    pub volts_per_hz: Option<f64>,
    /// Optional per-channel peak transmit voltage limit (V).
    #[serde(default)]
    pub max_channel_volts: Option<f64>,
    /// Optional default per-channel complex weights (e.g. CP mode) for RF blocks without explicit
    /// per-channel shims, matching `safety::local::FieldModel::default_weights`.
    #[serde(default)]
    pub default_weights: Option<Vec<Complex>>,
    /// Highest |B1+| in the head per volt on each channel, in uT. Their sum bounds the peak of B1+;
    /// without it that peak is unknown.
    #[serde(default)]
    pub max_ut_per_volt: Option<Vec<f64>>,
    /// Whole-head average SAR Q-matrix (channels x channels, Hermitian PSD), in W/kg per V^2.
    pub q_head: Vec<Vec<Complex>>,
    /// Local 10g SAR VOP matrices (each channels x channels, Hermitian PSD), in W/kg per V^2.
    pub vops: Vec<Vec<Vec<Complex>>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SarWindow {
    pub seconds: f64,
    pub sar_w_per_kg: f64,
    pub limit_w_per_kg: f64,
    pub ratio: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_vop: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PtxSarReport {
    pub channels: usize,
    pub vop_count: usize,
    pub safety_factor: f64,
    pub head_safety_factor: f64,
    pub volts_per_hz: f64,
    pub peak_channel_volts: f64,
    pub peak_channel_b1_ut: f64,
    /// Upper bound of the peak of B1+, from the highest field of each channel by itself.
    pub b1_peak_bound_ut: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_channel_volts: Option<f64>,
    pub head_windows: Vec<SarWindow>,
    pub local_10g_windows: Vec<SarWindow>,
    pub exceeded: bool,
    pub reasons: Vec<String>,
}

/// Flat upper-triangular storage for an `n x n` Hermitian matrix, avoiding pointer chasing.
struct PackedHermitian {
    n: usize,
    diag: [f64; MAX_CHANNELS],
    /// Upper triangle `(i < j)` in row-major order.
    off: Vec<Complex>,
}

impl PackedHermitian {
    fn from_matrix(q: &[Vec<Complex>]) -> Self {
        let n = q.len();
        let mut diag = [0.0_f64; MAX_CHANNELS];
        let mut off = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for (i, row) in q.iter().enumerate() {
            diag[i] = row[i][0];
            for &entry in row.iter().skip(i + 1) {
                off.push(entry);
            }
        }
        Self { n, diag, off }
    }

    /// Computes the Hermitian Gram matrix `G = dt * sum_m (b_m^* b_m^T)` of one RF event.
    fn from_event_gram(drive: &BlockDrive) -> Self {
        let n = drive.channels;
        let mut diag = [0.0_f64; MAX_CHANNELS];
        let mut off = vec![[0.0_f64; 2]; n * n.saturating_sub(1) / 2];
        let dt = drive.dt_s;
        for b in drive.hz.chunks_exact(n) {
            let mut k = 0;
            for i in 0..n {
                let [bri, bii] = b[i];
                diag[i] += bri * bri + bii * bii;
                for &[brj, bij] in &b[(i + 1)..n] {
                    // conj(b_i) * b_j = (bri*brj + bii*bij) + i (bri*bij - bii*brj)
                    off[k][0] += bri * brj + bii * bij;
                    off[k][1] += bri * bij - bii * brj;
                    k += 1;
                }
            }
        }
        for d in diag.iter_mut().take(n) {
            *d *= dt;
        }
        for c in &mut off {
            c[0] *= dt;
            c[1] *= dt;
        }
        Self { n, diag, off }
    }

    /// Exact quadratic form `b^H Q b >= 0` for one time sample.
    #[inline]
    fn quad_form(&self, b: &[Complex]) -> f64 {
        let n = self.n;
        let mut sum = 0.0;
        let mut k = 0;
        for i in 0..n {
            let [bri, bii] = b[i];
            sum += self.diag[i] * (bri * bri + bii * bii);
            for &[brj, bij] in &b[(i + 1)..n] {
                let cr = bri * brj + bii * bij;
                let ci = bri * bij - bii * brj;
                let [qre, qim] = self.off[k];
                sum += 2.0 * (qre * cr - qim * ci);
                k += 1;
            }
        }
        sum.max(0.0)
    }

    /// Exact event energy `sum_m (b_m^H Q b_m) * dt` from precomputed event Gram matrix.
    #[inline]
    fn gram_energy(&self, gram: &Self) -> f64 {
        let mut sum = 0.0;
        for i in 0..self.n {
            sum += self.diag[i] * gram.diag[i];
        }
        for (&[qre, qim], &[gre, gim]) in self.off.iter().zip(&gram.off) {
            sum += 2.0 * (qre * gre - qim * gim);
        }
        sum.max(0.0)
    }
}

/// Guaranteed conservative upper bound on sliding-window average SAR (W/kg) using only
/// per-event energies and event time spans `[start, end]`, in O(events) time. A window that touches
/// a pulse counts all of its energy, at both ends of the window. Spans run in time order.
pub fn coarse_window_upper_bound(
    cycle_s: f64,
    spans: &[(f64, f64)],
    energies: &[f64],
    per_cycle: f64,
    window_s: f64,
) -> f64 {
    let m = spans.len();
    if m == 0 || per_cycle <= 0.0 {
        return 0.0;
    }
    let whole = (window_s / cycle_s).floor();
    let rest = (window_s - whole * cycle_s).clamp(0.0, cycle_s);
    if rest <= 0.0 {
        return (whole * per_cycle) / window_s;
    }
    let mut prefix = Vec::with_capacity(2 * m + 1);
    prefix.push(0.0);
    let mut acc = 0.0;
    for _ in 0..2 {
        for &e in energies {
            acc += e;
            prefix.push(acc);
        }
    }
    let span_start =
        |idx: usize| -> f64 { if idx < m { spans[idx].0 } else { spans[idx - m].0 + cycle_s } };
    let mut j = 0usize;
    let mut best_rest = 0.0_f64;
    for (i, &(_, end_i)) in spans.iter().enumerate() {
        let limit = end_i + rest + 1e-12;
        if j < i {
            j = i;
        }
        while j < i + m && span_start(j) <= limit {
            j += 1;
        }
        let sum = (prefix[j] - prefix[i]).min(per_cycle);
        best_rest = best_rest.max(sum);
    }
    (whole * per_cycle + best_rest) / window_s
}

/// Validates that `q` is `n x n`, finite, Hermitian, and positive semidefinite.
pub fn validate_hermitian_psd(q: &[Vec<Complex>], n: usize, label: &str) -> Result<(), Error> {
    if n == 0 || q.len() != n || q.iter().any(|r| r.len() != n) {
        return Err(Kind::Usage.error(format!("{label}: expected {n}x{n} matrix")));
    }
    let mut norm = 0.0_f64;
    for (i, row) in q.iter().enumerate() {
        for (j, &[re, im]) in row.iter().enumerate() {
            if !re.is_finite() || !im.is_finite() {
                return Err(Kind::Usage.error(format!("{label}: nonfinite entry at ({i},{j})")));
            }
            norm = norm.max(re.abs()).max(im.abs());
        }
    }
    if norm == 0.0 {
        return Ok(());
    }
    // The tolerances are relative to the largest entry.
    let tol = 1e-9 * norm;
    for i in 0..n {
        if q[i][i][1].abs() > tol {
            return Err(Kind::Usage.error(format!("{label}: non-real diagonal at ({i},{i})")));
        }
        for j in (i + 1)..n {
            let a = q[i][j];
            let b = q[j][i];
            if (a[0] - b[0]).abs() > tol || (a[1] + b[1]).abs() > tol {
                return Err(
                    Kind::Usage.error(format!("{label}: matrix is not Hermitian at ({i},{j})"))
                );
            }
        }
    }
    // Fast O(n^3/3) shifted complex Hermitian Cholesky check: if Q/norm + 1e-8 * I = L L^H
    // succeeds, every eigenvalue is guaranteed >= -1e-8 * norm. Only on failure do we run the
    // full 2n x 2n Jacobi eigensolver to report the exact minimum eigenvalue.
    if cholesky_hermitian_psd(q, n, norm, 1e-8) {
        return Ok(());
    }
    // Embed Hermitian Q = A + iB as real symmetric 2n x 2n matrix [[A, -B], [B, A]]
    // whose eigenvalues are those of Q (each with multiplicity 2).
    let m = 2 * n;
    let mut s = vec![0.0_f64; m * m];
    for i in 0..n {
        for j in 0..n {
            let a = 0.5 * (q[i][j][0] / norm + q[j][i][0] / norm);
            let b = 0.5 * (q[i][j][1] / norm - q[j][i][1] / norm);
            s[i * m + j] = a;
            s[(i + n) * m + (j + n)] = a;
            s[i * m + (j + n)] = -b;
            s[(i + n) * m + j] = b;
        }
    }
    let min_eig = min_eigenvalue_symmetric(&mut s, m);
    if !min_eig.is_finite() || min_eig < -1e-8 {
        return Err(Kind::Usage.error(format!(
            "{label}: matrix is not positive semidefinite (min eigenvalue {:.3e})",
            min_eig * norm
        )));
    }
    Ok(())
}

/// Fast complex Hermitian Cholesky factorization of `(Q / norm) + shift * I`.
/// Returns `true` iff the shifted Hermitian matrix is strictly positive definite.
fn cholesky_hermitian_psd(q: &[Vec<Complex>], n: usize, norm: f64, shift: f64) -> bool {
    let mut l = vec![[0.0_f64; 2]; n * n];
    let inv_norm = 1.0 / norm;
    for j in 0..n {
        let mut diag = q[j][j][0] * inv_norm + shift;
        for k in 0..j {
            let [re, im] = l[j * n + k];
            diag -= re * re + im * im;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return false;
        }
        let root = diag.sqrt();
        l[j * n + j] = [root, 0.0];
        let inv_root = 1.0 / root;
        for i in (j + 1)..n {
            let mut re = 0.5 * (q[i][j][0] + q[j][i][0]) * inv_norm;
            let mut im = 0.5 * (q[i][j][1] - q[j][i][1]) * inv_norm;
            for k in 0..j {
                let [ar, ai] = l[i * n + k];
                let [br, bi] = l[j * n + k];
                // L[i,k] * conj(L[j,k])
                re -= ar * br + ai * bi;
                im -= ai * br - ar * bi;
            }
            l[i * n + j] = [re * inv_root, im * inv_root];
        }
    }
    true
}

/// Validate that `mat` is an `n x n` Hermitian positive semidefinite complex matrix and return
/// a lower-triangular Cholesky factor `L` (`n x n`) satisfying `L L^H = mat` (up to `1e-8` rel.).
/// Supports arbitrary `n >= 1` (e.g. 32-channel receive noise covariance matrices) and handles
/// rank-deficient PSD matrices cleanly.
pub fn cholesky_hermitian_factor(
    mat: &[Vec<Complex>],
    label: &str,
) -> Result<Vec<Vec<Complex>>, Error> {
    let n = mat.len();
    if n == 0 {
        return Err(Kind::Usage.error(format!("{label}: matrix must not be empty")));
    }
    validate_hermitian_psd(mat, n, label)?;
    let mut norm = 0.0_f64;
    for row in mat {
        for &[re, im] in row {
            norm = norm.max(re.abs()).max(im.abs());
        }
    }
    let mut l = vec![vec![[0.0_f64; 2]; n]; n];
    if norm == 0.0 {
        return Ok(l);
    }
    let eps = 1e-12 * norm;
    for j in 0..n {
        let mut diag = mat[j][j][0];
        for &[re, im] in l[j].iter().take(j) {
            diag -= re * re + im * im;
        }
        if diag <= eps {
            // Rank-deficient PSD direction: column j is zero.
            continue;
        }
        let root = diag.sqrt();
        l[j][j] = [root, 0.0];
        let inv_root = 1.0 / root;
        for i in (j + 1)..n {
            let mut re = 0.5 * (mat[i][j][0] + mat[j][i][0]);
            let mut im = 0.5 * (mat[i][j][1] - mat[j][i][1]);
            for k in 0..j {
                let [ar, ai] = l[i][k];
                let [br, bi] = l[j][k];
                re -= ar * br + ai * bi;
                im -= ai * br - ar * bi;
            }
            l[i][j] = [re * inv_root, im * inv_root];
        }
    }
    Ok(l)
}

/// A Hermitian matrix that gives at least as much as `a` and as `b` for every drive:
/// `a + (b - a)+`, with `+` the part of the difference with positive eigenvalues. If one of the two
/// already dominates, the result is that one.
fn dominating_hermitian(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
    let n = a.len();
    let m = 2 * n;
    let norm =
        a.iter().chain(b).flatten().flatten().fold(0.0_f64, |s, v| s.max(v.abs())).max(1e-300);
    // The Hermitian difference D = A + iB as the real symmetric [[A, -B], [B, A]].
    let mut s = vec![0.0_f64; m * m];
    for i in 0..n {
        for j in 0..n {
            let re = 0.5 * ((b[i][j][0] - a[i][j][0]) + (b[j][i][0] - a[j][i][0])) / norm;
            let im = 0.5 * ((b[i][j][1] - a[i][j][1]) - (b[j][i][1] - a[j][i][1])) / norm;
            s[i * m + j] = re;
            s[(i + n) * m + (j + n)] = re;
            s[i * m + (j + n)] = -im;
            s[(i + n) * m + j] = im;
        }
    }
    let mut vectors = vec![0.0_f64; m * m];
    for i in 0..m {
        vectors[i * m + i] = 1.0;
    }
    let lowest = jacobi_symmetric(&mut s, m, Some(&mut vectors));
    let highest = (0..m).map(|k| s[k * m + k]).fold(f64::NEG_INFINITY, f64::max);
    if highest <= 1e-12 {
        return a.to_vec();
    }
    if lowest >= -1e-12 {
        return b.to_vec();
    }
    let mut out = a.to_vec();
    for i in 0..n {
        for j in 0..n {
            for k in 0..m {
                let l = s[k * m + k].max(0.0) * norm;
                out[i][j][0] += l * vectors[i * m + k] * vectors[j * m + k];
                out[i][j][1] += l * vectors[(i + n) * m + k] * vectors[j * m + k];
            }
        }
    }
    out
}

/// Lowest eigenvalue of a small real symmetric matrix with entries of order one.
fn min_eigenvalue_symmetric(a: &mut [f64], n: usize) -> f64 {
    jacobi_symmetric(a, n, None)
}

/// Classical cyclic Jacobi eigendecomposition for a small real symmetric matrix with entries of
/// order one. Returns the lowest eigenvalue; the diagonal of `a` then holds all of them, and the
/// columns of `vectors`, if it starts as the identity, hold the eigenvectors.
fn jacobi_symmetric(a: &mut [f64], n: usize, mut vectors: Option<&mut [f64]>) -> f64 {
    for _ in 0..64 {
        let mut off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off = off.max(a[p * n + q].abs());
            }
        }
        if off <= 1e-13 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }
                if let Some(v) = vectors.as_deref_mut() {
                    for r in 0..n {
                        let (vp, vq) = (v[r * n + p], v[r * n + q]);
                        v[r * n + p] = c * vp - s * vq;
                        v[r * n + q] = s * vp + c * vq;
                    }
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).fold(f64::INFINITY, f64::min)
}

fn matrix_trace(q: &[Vec<Complex>]) -> f64 {
    q.iter().enumerate().map(|(i, r)| r[i][0]).sum()
}

impl VopModel {
    /// Combine multiple position-specific VOP models (e.g. head-motion poses) into a single
    /// conservative union model. It holds the local 10g VOPs of every pose, a head Q-matrix that
    /// gives at least the head SAR of every pose for any drive, the tightest channel voltage limit
    /// and the highest B1+ peak bounds. Its evidence is that of the weakest pose. Poses that
    /// disagree on the field, the nucleus, `volts_per_hz` or `default_weights` have no union.
    pub fn union_positions(models: &[&VopModel]) -> Result<VopModel, Error> {
        let Some(&first) = models.first() else {
            return Err(Kind::Usage.error("union_positions requires at least one VopModel"));
        };
        first.validate()?;
        let mut out = first.clone();
        out.name = format!("union({} poses)", models.len());
        // A pose without its own head factor uses its local one.
        let mut head_factor = first.head_safety_factor.unwrap_or(first.safety_factor);
        for &m in &models[1..] {
            m.validate()?;
            if m.channels != out.channels {
                return Err(Kind::Usage.error(format!(
                    "union_positions: channel mismatch ({} vs {})",
                    m.channels, out.channels
                )));
            }
            if m.target_nucleus()? != out.target_nucleus()? {
                return Err(Kind::Usage.error("union_positions: nucleus mismatch across poses"));
            }
            if m.volts_per_hz != out.volts_per_hz {
                return Err(Kind::Usage.error(format!(
                    "union_positions: volts_per_hz differs across poses ({:?} vs {:?})",
                    m.volts_per_hz, out.volts_per_hz
                )));
            }
            if m.default_weights != out.default_weights {
                return Err(
                    Kind::Usage.error("union_positions: default_weights differ across poses")
                );
            }
            if let (Some(a), Some(b)) = (out.field_t, m.field_t)
                && a != b
            {
                return Err(
                    Kind::Usage.error(format!("union_positions: field mismatch ({b} T vs {a} T)"))
                );
            }
            out.field_t = out.field_t.or(m.field_t);
            // From weak to strong; a pose without a label is weaker than a stated field model.
            let strength = |e: Option<Evidence>| match e {
                Some(Evidence::Synthetic) => 0,
                Some(Evidence::UniformSphere) => 1,
                None => 2,
                Some(Evidence::FieldModel) => 3,
            };
            if strength(m.evidence) < strength(out.evidence) {
                out.evidence = m.evidence;
            }
            out.safety_factor = out.safety_factor.max(m.safety_factor);
            head_factor = head_factor.max(m.head_safety_factor.unwrap_or(m.safety_factor));
            out.max_channel_volts = match (out.max_channel_volts, m.max_channel_volts) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            if let (Some(a), Some(b)) = (&mut out.max_ut_per_volt, &m.max_ut_per_volt) {
                for (dst, &src) in a.iter_mut().zip(b) {
                    *dst = dst.max(src);
                }
            } else if m.max_ut_per_volt.is_none() {
                out.max_ut_per_volt = None;
            }
            out.q_head = dominating_hermitian(&out.q_head, &m.q_head);
            out.vops.extend(m.vops.iter().cloned());
        }
        if head_factor != out.safety_factor || out.head_safety_factor.is_some() {
            out.head_safety_factor = Some(head_factor);
        }
        Ok(out)
    }

    /// Target nucleus this VOP model is calibrated for (defaults to `Nucleus::H1`).
    pub fn target_nucleus(&self) -> Result<Nucleus, Error> {
        Nucleus::from_optional_name(self.nucleus.as_deref())
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.channels == 0 || self.channels > MAX_CHANNELS {
            return Err(Kind::Usage.error("VOP channels must be between 1 and 16"));
        }
        if !self.safety_factor.is_finite() || self.safety_factor < 1.0 {
            return Err(Kind::Usage.error("VOP safety_factor must be finite and at least 1.0"));
        }
        if let Some(hsf) = self.head_safety_factor
            && (!hsf.is_finite() || hsf < 1.0)
        {
            return Err(Kind::Usage.error("VOP head_safety_factor must be finite and at least 1.0"));
        }
        if let Some(f) = self.field_t
            && (!f.is_finite() || f <= 0.0)
        {
            return Err(Kind::Usage.error("VOP field_t must be positive and finite"));
        }
        self.target_nucleus()?;
        if let Some(v) = self.volts_per_hz
            && (!v.is_finite() || v <= 0.0)
        {
            return Err(Kind::Usage.error("VOP volts_per_hz must be positive and finite"));
        }
        if let Some(v) = self.max_channel_volts
            && (!v.is_finite() || v <= 0.0)
        {
            return Err(Kind::Usage.error("VOP max_channel_volts must be positive and finite"));
        }
        if let Some(w) = &self.default_weights
            && (w.len() != self.channels || !w.iter().flatten().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage
                .error("VOP default_weights must hold one finite complex number per channel"));
        }
        if let Some(most) = &self.max_ut_per_volt
            && (most.len() != self.channels || !most.iter().all(|v| v.is_finite() && *v > 0.0))
        {
            return Err(Kind::Usage
                .error("VOP max_ut_per_volt must hold one positive, finite number per channel"));
        }
        if self.vops.is_empty() {
            return Err(Kind::Usage.error("VOP model must contain at least one local SAR matrix"));
        }
        validate_hermitian_psd(&self.q_head, self.channels, "q_head")?;
        if matrix_trace(&self.q_head) <= 0.0 {
            return Err(Kind::Usage.error("q_head must be nonzero"));
        }
        let any_nonzero_vop = if self.vops.len() >= 16 {
            let results: Vec<Result<bool, Error>> = self
                .vops
                .par_iter()
                .enumerate()
                .map(|(i, v)| {
                    validate_hermitian_psd(v, self.channels, &format!("vops[{i}]"))?;
                    Ok(matrix_trace(v) > 0.0)
                })
                .collect();
            let mut any = false;
            for r in results {
                any |= r?;
            }
            any
        } else {
            let mut any = false;
            for (i, v) in self.vops.iter().enumerate() {
                validate_hermitian_psd(v, self.channels, &format!("vops[{i}]"))?;
                if matrix_trace(v) > 0.0 {
                    any = true;
                }
            }
            any
        };
        if !any_nonzero_vop {
            return Err(
                Kind::Usage.error("VOP model must contain at least one nonzero local SAR matrix")
            );
        }
        Ok(())
    }

    /// Evaluates head-average and worst-case local 10g SAR over 10 s and 6 min sliding windows
    /// assuming protons (`1H`). For X-nuclei use [`Self::evaluate_cycle_for_nucleus`].
    pub fn evaluate_cycle(
        &self,
        cycle_s: f64,
        drives: &[BlockDrive],
        volts_per_hz_override: Option<f64>,
    ) -> Result<PtxSarReport, Error> {
        self.evaluate_cycle_for_nucleus(cycle_s, drives, volts_per_hz_override, Nucleus::H1)
    }

    /// Evaluates head-average and worst-case local 10g SAR over 10 s and 6 min sliding windows
    /// for a given target `nucleus` (converting peak drive Hz to uT with `nucleus.gamma_hz_per_t()`).
    pub fn evaluate_cycle_for_nucleus(
        &self,
        cycle_s: f64,
        drives: &[BlockDrive],
        volts_per_hz_override: Option<f64>,
        nucleus: Nucleus,
    ) -> Result<PtxSarReport, Error> {
        self.validate()?;
        let gamma_hz_per_t = nucleus.gamma_hz_per_t()?;
        if !cycle_s.is_finite() || cycle_s <= 0.0 {
            return Err(Kind::Refused.error("sequence duration must be positive and finite"));
        }
        let v_per_hz = volts_per_hz_override
            .or(self.volts_per_hz)
            .ok_or_else(|| Kind::Usage.error("volts_per_hz is required for VOP SAR assessment"))?;
        if !v_per_hz.is_finite() || v_per_hz <= 0.0 {
            return Err(Kind::Usage.error("volts_per_hz must be positive and finite"));
        }

        let mut spans = Vec::with_capacity(drives.len());
        let mut total_edges = 2usize;
        let mut prev_end = 0.0_f64;
        let mut peak_channel_hz = 0.0_f64;
        for d in drives {
            if !d.dt_s.is_finite()
                || d.dt_s <= 0.0
                || !d.block_start_s.is_finite()
                || d.block_start_s < 0.0
                || !d.delay_s.is_finite()
                || d.delay_s < 0.0
            {
                return Err(Kind::Refused.error("invalid RF event timing"));
            }
            if d.channels != self.channels || !d.hz.len().is_multiple_of(self.channels) {
                return Err(Kind::Refused.error(format!(
                    "RF drive channel count does not match VOP model ({})",
                    self.channels
                )));
            }
            let n_samples = d.hz.len() / self.channels;
            let start = d.block_start_s + d.delay_s;
            let end = start + n_samples as f64 * d.dt_s;
            if start < prev_end - 1e-9 || end > cycle_s + 1e-9 {
                return Err(Kind::Refused.error("RF events are out of order or exceed cycle"));
            }
            prev_end = end;
            for &[re, im] in &d.hz {
                if !re.is_finite() || !im.is_finite() {
                    return Err(Kind::Refused.error("nonfinite RF drive sample"));
                }
                peak_channel_hz = peak_channel_hz.max(re.hypot(im));
            }
            spans.push((start, end));
            total_edges += n_samples + 1;
        }

        let peak_channel_volts = peak_channel_hz * v_per_hz;
        let peak_channel_b1_ut = (peak_channel_hz / gamma_hz_per_t) * 1e6;
        let b1_peak_bound_ut = self.max_ut_per_volt.as_ref().map(|most| {
            let bound =
                |b: &[Complex]| b.iter().zip(most).map(|(v, m)| v[0].hypot(v[1]) * m).sum::<f64>();
            let samples = drives.iter().flat_map(|d| d.hz.chunks_exact(self.channels));
            v_per_hz * samples.map(bound).fold(0.0, f64::max)
        });
        let head_safety_factor = self.head_safety_factor.unwrap_or(self.safety_factor);
        let head_scale = head_safety_factor * v_per_hz * v_per_hz;
        let scale = self.safety_factor * v_per_hz * v_per_hz;

        // Precompute per-event Hermitian Gram matrices once for fast exact energy & screening.
        let event_grams: Vec<PackedHermitian> =
            drives.iter().map(PackedHermitian::from_event_gram).collect();
        let mut edges_buf: Vec<(f64, f64)> = Vec::with_capacity(total_edges);

        // Exact sample-level evaluation of one Hermitian Q-matrix, cross-checked against
        // both the per-event sample sum and the independent Gram-matrix sum (Rule 7).
        let mut eval_exact = |q: &PackedHermitian, q_scale: f64| -> Result<(f64, f64), Error> {
            edges_buf.clear();
            edges_buf.push((0.0, 0.0));
            let mut sum = 0.0_f64;
            let mut per_event_sum = 0.0_f64;
            let mut gram_sum = 0.0_f64;
            for ((d, &(start, _)), gram) in drives.iter().zip(&spans).zip(&event_grams) {
                edges_buf.push((start, sum));
                let mut event_e = 0.0_f64;
                for (j, b) in d.hz.chunks_exact(self.channels).enumerate() {
                    let e = q_scale * q.quad_form(b) * d.dt_s;
                    sum += e;
                    event_e += e;
                    edges_buf.push((start + (j + 1) as f64 * d.dt_s, sum));
                }
                per_event_sum += event_e;
                gram_sum += q_scale * q.gram_energy(gram);
            }
            edges_buf.push((cycle_s, sum));
            let curve = RunningTotal { cycle: cycle_s, edges: &edges_buf };
            let a = curve.per_cycle();
            let tol = 1e-9 * a.max(per_event_sum).max(gram_sum).max(1e-18);
            if !curve.known() || (a - per_event_sum).abs() > tol || (a - gram_sum).abs() > tol {
                return Err(Kind::Unsettled.error("two VOP SAR energy sums disagree"));
            }
            Ok((curve.max_window(10.0) / 10.0, curve.max_window(360.0) / 360.0))
        };

        // Head SAR (scaled by `head_safety_factor`, defaulting to `safety_factor`).
        let q_head_packed = PackedHermitian::from_matrix(&self.q_head);
        let (head_10, head_360) = eval_exact(&q_head_packed, head_scale)?;
        let head_windows = vec![
            SarWindow {
                seconds: 10.0,
                sar_w_per_kg: head_10,
                limit_w_per_kg: 2.0 * HEAD_LIMIT_6MIN,
                ratio: head_10 / (2.0 * HEAD_LIMIT_6MIN),
                worst_vop: None,
            },
            SarWindow {
                seconds: 360.0,
                sar_w_per_kg: head_360,
                limit_w_per_kg: HEAD_LIMIT_6MIN,
                ratio: head_360 / HEAD_LIMIT_6MIN,
                worst_vop: None,
            },
        ];

        // Pack all VOP matrices once and screen with exact Gram-matrix event energies and
        // conservative sliding-window upper bounds, then evaluate exact sample curves only for
        // VOPs that can be worst.
        let packed_vops: Vec<PackedHermitian> =
            self.vops.iter().map(|v| PackedHermitian::from_matrix(v)).collect();
        let mut energies = vec![0.0_f64; drives.len()];
        let mut bounds: Vec<(usize, f64, f64)> = Vec::with_capacity(packed_vops.len());
        for (idx, packed) in packed_vops.iter().enumerate() {
            let mut per_cycle = 0.0_f64;
            for (dst, gram) in energies.iter_mut().zip(&event_grams) {
                let e = scale * packed.gram_energy(gram);
                *dst = e;
                per_cycle += e;
            }
            let ub10 = coarse_window_upper_bound(cycle_s, &spans, &energies, per_cycle, 10.0);
            let ub360 = coarse_window_upper_bound(cycle_s, &spans, &energies, per_cycle, 360.0);
            bounds.push((idx, ub10, ub360));
        }

        let mut exact_cache: Vec<Option<(f64, f64)>> = vec![None; packed_vops.len()];
        let mut worst_10 = (0.0_f64, 0usize);
        let mut worst_360 = (0.0_f64, 0usize);
        let update_worst = |best: &mut (f64, usize), val: f64, idx: usize| {
            if val > best.0 || (val == best.0 && val > 0.0 && idx < best.1) {
                *best = (val, idx);
            }
        };

        // Pass 1: exact worst VOP for 10 s window.
        bounds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(idx, ub10, _) in &bounds {
            if ub10 < worst_10.0 * (1.0 - 1e-12) {
                break;
            }
            let (s10, s360) = eval_exact(&packed_vops[idx], scale)?;
            exact_cache[idx] = Some((s10, s360));
            update_worst(&mut worst_10, s10, idx);
            update_worst(&mut worst_360, s360, idx);
        }

        // Pass 2: exact worst VOP for 360 s window (reusing any already-evaluated VOPs).
        bounds.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for &(idx, _, ub360) in &bounds {
            if ub360 < worst_360.0 * (1.0 - 1e-12) {
                break;
            }
            let (s10, s360) = if let Some(cached) = exact_cache[idx] {
                cached
            } else {
                let res = eval_exact(&packed_vops[idx], scale)?;
                exact_cache[idx] = Some(res);
                res
            };
            update_worst(&mut worst_10, s10, idx);
            update_worst(&mut worst_360, s360, idx);
        }

        let local_10g_windows = vec![
            SarWindow {
                seconds: 10.0,
                sar_w_per_kg: worst_10.0,
                limit_w_per_kg: 2.0 * IEC_LOCAL_10G_LIMIT,
                ratio: worst_10.0 / (2.0 * IEC_LOCAL_10G_LIMIT),
                worst_vop: Some(worst_10.1),
            },
            SarWindow {
                seconds: 360.0,
                sar_w_per_kg: worst_360.0,
                limit_w_per_kg: IEC_LOCAL_10G_LIMIT,
                ratio: worst_360.0 / IEC_LOCAL_10G_LIMIT,
                worst_vop: Some(worst_360.1),
            },
        ];

        let mut reasons = Vec::new();
        if let Some(limit_v) = self.max_channel_volts
            && (!peak_channel_volts.is_finite() || peak_channel_volts > limit_v * (1.0 + ROUNDING))
        {
            reasons.push(format!(
                "peak voltage per pTx channel is {:.2} V, at most {:.2} V allowed",
                peak_channel_volts, limit_v
            ));
        }
        for w in &head_windows {
            if !w.ratio.is_finite() || w.ratio > 1.0 + ROUNDING {
                reasons.push(format!(
                    "pTx head SAR is {:.2} W/kg in a window of {:.0} s, at most {:.1} W/kg allowed",
                    w.sar_w_per_kg, w.seconds, w.limit_w_per_kg
                ));
            }
        }
        for w in &local_10g_windows {
            if !w.ratio.is_finite() || w.ratio > 1.0 + ROUNDING {
                reasons.push(format!(
                    "local pTx SAR (10 g, VOP {}) is {:.2} W/kg in a window of {:.0} s, at most {:.1} W/kg allowed",
                    w.worst_vop.unwrap_or(0),
                    w.sar_w_per_kg,
                    w.seconds,
                    w.limit_w_per_kg
                ));
            }
        }
        let exceeded = !reasons.is_empty();
        Ok(PtxSarReport {
            channels: self.channels,
            vop_count: self.vops.len(),
            safety_factor: self.safety_factor,
            head_safety_factor,
            volts_per_hz: v_per_hz,
            peak_channel_volts,
            peak_channel_b1_ut,
            b1_peak_bound_ut,
            max_channel_volts: self.max_channel_volts,
            head_windows,
            local_10g_windows,
            exceeded,
            reasons,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(q_head: Vec<Vec<Complex>>) -> VopModel {
        VopModel {
            channels: q_head.len(),
            safety_factor: 1.4,
            vops: vec![q_head.clone()],
            q_head,
            ..Default::default()
        }
    }

    fn form(q: &[Vec<Complex>], b: &[Complex]) -> f64 {
        PackedHermitian::from_matrix(q).quad_form(b)
    }

    /// The matrix with the largest trace used to stand for all poses, so a drive of channel 2
    /// alone gave a head SAR of 0 while the second pose gives 0.9.
    #[test]
    fn union_head_matrix_bounds_every_pose() {
        let diag = |a: f64, b: f64| vec![vec![[a, 0.0], [0.0; 2]], vec![[0.0; 2], [b, 0.0]]];
        let (a, b) = (pose(diag(1.0, 0.0)), pose(diag(0.0, 0.9)));
        let u = VopModel::union_positions(&[&a, &b]).unwrap();
        assert!((form(&u.q_head, &[[0.0; 2], [1.0, 0.0]]) - 0.9).abs() < 1e-12);

        // Complex matrices without a common order: (x + iy)-type rank-one poses.
        let rank1 = |v: [Complex; 2]| -> Vec<Vec<Complex>> {
            (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| {
                            let ([a, b], [c, d]) = (v[i], v[j]);
                            [a * c + b * d, b * c - a * d]
                        })
                        .collect()
                })
                .collect()
        };
        let (a, b) =
            (pose(rank1([[1.0, 0.2], [0.3, -0.8]])), pose(rank1([[0.1, 0.9], [-0.7, 0.4]])));
        let u = VopModel::union_positions(&[&a, &b]).unwrap();
        u.validate().unwrap();
        for k in 0..64 {
            let (p, t) = (k as f64 * 0.7, k as f64 * 0.37);
            let drive = [[t.cos(), 0.0], [t.sin() * p.cos(), t.sin() * p.sin()]];
            let most = form(&a.q_head, &drive).max(form(&b.q_head, &drive));
            assert!(form(&u.q_head, &drive) >= most - 1e-12, "drive {k}");
        }
    }

    /// The first pose used to lend its scale, evidence and factors to all the others.
    #[test]
    fn union_refuses_other_scales_and_keeps_the_weakest_evidence() {
        let q = vec![vec![[1.0, 0.0]]];
        let base = VopModel {
            volts_per_hz: Some(0.2),
            evidence: Some(Evidence::FieldModel),
            head_safety_factor: Some(1.0),
            ..pose(q)
        };
        let mut other = base.clone();
        other.volts_per_hz = Some(0.4);
        assert!(VopModel::union_positions(&[&base, &other]).is_err());
        let mut other = base.clone();
        other.default_weights = Some(vec![[0.5, 0.0]]);
        assert!(VopModel::union_positions(&[&base, &other]).is_err());
        let mut other = base.clone();
        (other.evidence, other.head_safety_factor) = (Some(Evidence::Synthetic), None);
        let u = VopModel::union_positions(&[&base, &other]).unwrap();
        assert_eq!(u.evidence, Some(Evidence::Synthetic));
        // The second pose uses its local factor of 1.4 for the head; the union used to say 1.0.
        assert_eq!(u.head_safety_factor, Some(1.4));
    }
}
