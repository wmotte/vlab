use super::{
    compile::{CompiledPulse, CompiledSeq, Event},
    cpu::Around,
};
use crate::{ImagePhantom, ImageSettings, MAX_ACTIVE_SPINS, SpectralComponent};
use std::f64::consts::{PI, TAU};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::gauss_legendre;
use vlab_primitives::tissue::Tissue;

/// Largest error of the mean over a voxel of a phase that runs evenly across it, as a part of M0.
const MAX_MEAN_ERROR: f64 = 1e-6;
/// Coherences that lost all but this part of their signal to T2 do not count in `voxel_points`.
const LEAST_COHERENCE: f64 = 1e-6;
/// Points along one axis of a voxel.
const MAX_VOXEL_POINTS: usize = 4096;

pub struct Spin {
    pub pos: Vec3,
    pub weight: f64,
    /// Total static B0 offset (scanner `phantom.b0_hz` + chemical shift + T2' micro-offset) in Hz.
    pub b0_hz: f64,
    /// Object-fixed intrinsic B0 offset (chemical shift + T2' micro-offset only, without scanner
    /// `phantom.b0_hz`), used under motion so scanner-fixed B0 is evaluated Eulerian at `pos(t)`.
    pub b0_intrinsic_hz: f64,
    pub b1_rel: f64,
    /// Symmetric 3x3 diffusion tensor `[Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]` in `m^2/s`.
    pub diffusion_tensor_m2_s: [f64; 6],
    pub has_diffusion: bool,
    pub tissue_idx: usize,
    pub voxel_idx: usize,
    /// Whether this is the main species of the voxel, to which the compartment model of that voxel
    /// applies, and not one of the spectral components beside it.
    pub is_primary: bool,
}

/// Points in one voxel along each axis: place as a part of the voxel size from the centre, and
/// weight. The weights along an axis have a mean of one.
pub(super) type VoxelPoints = [Vec<(f64, f64)>; 3];

/// The middles of equal cells.
pub(super) fn even_points(sub: [usize; 3]) -> VoxelPoints {
    sub.map(|n| {
        let place = |k| if n == 1 { 0.0 } else { (k as f64 + 0.5) / n as f64 - 0.5 };
        (0..n).map(|k| (place(k), 1.0)).collect()
    })
}

/// The smallest Gauss-Legendre rule that averages every phase of up to `cycles` turns across the
/// voxel to within `MAX_MEAN_ERROR`. `None` above `MAX_VOXEL_POINTS`.
fn mean_rule(cycles: f64) -> Option<Vec<(f64, f64)>> {
    // A rule of n points follows about 2n/pi turns, so the search starts just below that.
    let least = (0.5 * PI * cycles).floor().max(1.0);
    if least > MAX_VOXEL_POINTS as f64 {
        return None;
    }
    (least as usize..=MAX_VOXEL_POINTS).find_map(|n| {
        let rule: Vec<(f64, f64)> =
            gauss_legendre(n).into_iter().map(|(x, w)| (x - 0.5, w * n as f64)).collect();
        let exact = (0..=64).all(|i| {
            let turns = cycles * i as f64 / 64.0;
            let sum: f64 = rule.iter().map(|&(x, w)| w * (TAU * turns * x).cos()).sum();
            let truth = if turns == 0.0 { 1.0 } else { (PI * turns).sin() / (PI * turns) };
            (sum / n as f64 - truth).abs() <= MAX_MEAN_ERROR
        });
        exact.then_some(rule)
    })
}

/// Points that average the signal over whole voxels.
///
/// Between two pulses, magnetisation is a sum of phases that run evenly across the voxel. A phase
/// takes up the gradient moment of an interval only while it is transverse, so it has at most the
/// sum of all moments, and what gathered it for longer than some T2 has died out.
pub(super) fn voxel_points(
    tape: &CompiledSeq,
    pulses: &[CompiledPulse],
    phantom: &ImagePhantom,
    max_t2: f64,
    rounds: usize,
    gamma_ratio: f64,
) -> Result<VoxelPoints, Error> {
    let size = phantom.voxel_size_m();
    let (mut gap, mut dt) = ([0.0_f64; 3], 0.0_f64);
    let (mut sum, mut rate, mut read, mut rf_span) =
        ([0.0_f64; 3], [0.0_f64; 3], [0.0_f64; 3], [0.0_f64; 3]);
    // Account for gradients active during slice-selective RF pulses so whole-voxel quadrature
    // resolves intra-voxel slice profiles accurately too.
    for p in pulses {
        if let Some(grad) = &p.grad_hz_per_m {
            let mut m = [0.0_f64; 3];
            for g in grad {
                for a in 0..3 {
                    m[a] += g[a].abs() * p.rf.dt;
                }
            }
            for a in 0..3 {
                rf_span[a] = rf_span[a].max(m[a]);
            }
        }
    }
    // The interval after the last pulse runs on up to the first one of the next repetition.
    let first = tape.events.iter().position(|e| matches!(e, Event::Pulse { .. }));
    let on = if rounds > 1 { first.map_or(0, |i| i + 1) } else { 0 };
    for ev in tape.events.iter().chain(&tape.events[..on]) {
        match *ev {
            Event::Wait { dt: wait, moment, .. } => {
                dt += wait;
                (0..3).for_each(|a| gap[a] += moment[a]);
            }
            Event::Pulse { halves, .. } => {
                for a in 0..3 {
                    let g_tot = gap[a].abs() + halves[0][a].abs() + halves[1][a].abs();
                    sum[a] += g_tot;
                    if g_tot != 0.0 && dt > 0.0 {
                        rate[a] = rate[a].max(g_tot / dt);
                    }
                }
                (gap, dt) = ([0.0; 3], 0.0);
            }
            Event::Sample { .. } => (0..3).for_each(|a| read[a] = read[a].max(gap[a].abs())),
        }
    }
    let alive = -LEAST_COHERENCE.ln() * max_t2;
    let mut points = even_points([1; 3]);
    for (a, points) in points.iter_mut().enumerate() {
        let held = (sum[a] * rounds as f64).min(rate[a] * alive);
        let cycles = (held + read[a] + rf_span[a]) * size[a] * gamma_ratio.abs();
        *points = mean_rule(cycles).ok_or_else(|| {
            Kind::Refused.error(format!(
                "magnetisation may hold {cycles:.0} turns of phase across a voxel along {}, more \
                 than whole voxels can average; use --sub-voxels",
                ['x', 'y', 'z'][a]
            ))
        })?;
    }
    // If any active tissue has T2* < T2, ensure at least 8 total quadrature points per voxel so
    // the Cauchy Lorentzian T2' frequency distribution is well resolved alongside spatial quadrature.
    let has_t2prime = phantom
        .tissue_idx
        .iter()
        .zip(&phantom.m0)
        .any(|(&i, &m)| m > 0.0 && phantom.tissues[i].t2star < phantom.tissues[i].t2);
    if has_t2prime {
        let total: usize = points.iter().map(Vec::len).product();
        if total < 8 {
            let need = 8usize.div_ceil(total.max(1));
            let cur_len = points[0].len();
            let target_n = (cur_len * need).max(8);
            points[0] = gauss_legendre(target_n)
                .into_iter()
                .map(|(x, w)| (x - 0.5, w * target_n as f64))
                .collect();
        }
    }
    Ok(points)
}

/// What stands in the way of the mean over whole voxels.
/// Supports 1-pool & 2-pool MT, T2* < T2 Lorentzian frequency spread, gradients during RF,
/// multiple spectral species (e.g. water + fat), and analytical isotropic/tensor diffusion;
/// refuses features whose spatial phase varies nonlinearly or stochastically within a voxel.
pub(super) fn whole_voxel_obstacle(settings: &ImageSettings, gated: bool) -> Option<&'static str> {
    [
        (settings.motion.as_ref().is_some_and(|m| !m.is_static()), "motion"),
        (settings.nonlinear.is_some(), "a nonlinear field model"),
        (settings.concomitant.is_some(), "concomitant fields"),
        (
            settings.b0_drift.as_ref().is_some_and(|d| d.varies_in_space()),
            "B0 drift that differs from place to place",
        ),
        (gated, "a trigger"),
    ]
    .into_iter()
    .find_map(|(hit, what)| hit.then_some(what))
}

/// Spins, tissues with those of the spectral components, active voxels, spread of every tissue.
type Built = (Vec<Spin>, Vec<Tissue>, usize, Vec<Spread>);

pub(super) fn build_spins(
    phantom: &ImagePhantom,
    points: &VoxelPoints,
    seed: u64,
) -> Result<Built, Error> {
    let [nx, ny, nz] = phantom.dims;
    let n_sub = points.iter().map(Vec::len).fold(1, usize::saturating_mul);
    let d = phantom.voxel_size_m();
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b0_grad_z = !phantom.b0_grad_z_hz_per_m.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    let has_diff_tensor = !phantom.diffusion_tensor_um2_ms.is_empty();
    let has_diff_iso = !phantom.diffusion_um2_ms.is_empty();
    let mut all_tissues = phantom.tissues.clone();
    let comp_tissue_base = all_tissues.len();
    for comp in &phantom.spectral_components {
        all_tissues.push(comp.tissue);
    }
    let is_mc_voxel = |v: usize| phantom.mc_idx.get(v).copied().flatten().is_some();
    let has_mrs_voxel = |v: usize| {
        phantom.mrs_concentrations.get(v).is_some_and(|row| row.iter().any(|&c| c > 0.0))
    };
    let active_primary =
        (0..phantom.voxel_count()).filter(|&i| phantom.m0[i] > 0.0 && !is_mc_voxel(i)).count();
    let active_extra: usize =
        phantom.spectral_components.iter().map(|c| c.m0.iter().filter(|&&m| m > 0.0).count()).sum();
    let active_voxels = (0..phantom.voxel_count())
        .filter(|&i| {
            phantom.m0[i] > 0.0
                || phantom.spectral_components.iter().any(|c| c.m0[i] > 0.0)
                || (is_mc_voxel(i) && phantom.m0[i] > 0.0)
                || has_mrs_voxel(i)
        })
        .count();
    let total_spins = active_primary.saturating_add(active_extra).saturating_mul(n_sub);
    if active_voxels == 0 {
        return Err(Kind::Usage.error("phantom has no active voxels (m0 > 0)"));
    }
    if total_spins > MAX_ACTIVE_SPINS {
        return Err(Kind::Refused
            .error(format!("active spins ({total_spins}) exceed limit {MAX_ACTIVE_SPINS}")));
    }
    let shares: Vec<f64> = (points[2].iter())
        .flat_map(|z| points[1].iter().map(move |y| z.1 * y.1))
        .flat_map(|zy| points[0].iter().map(move |x| zy * x.1 / n_sub as f64))
        .collect();
    let mut in_use = vec![false; all_tissues.len()];
    for (v, &i) in phantom.tissue_idx.iter().enumerate() {
        in_use[i] |= phantom.m0[v] > 0.0 && !is_mc_voxel(v);
    }
    for (c, comp) in phantom.spectral_components.iter().enumerate() {
        in_use[comp_tissue_base + c] = comp.m0.iter().any(|&m| m > 0.0);
    }
    let spreads =
        tissue_spreads(&all_tissues, &in_use, &shares, MAX_ACTIVE_SPINS / total_spins.max(1));
    let mut spins = Vec::with_capacity(total_spins);
    let (mut shifts, mut lines) = (vec![0.0; n_sub], Vec::new());
    let mut push_voxel_species =
        |v_idx: usize, center: Vec3, m0: f64, ti: usize, component: Option<&SpectralComponent>| {
            let extra_freq_hz = component.map_or(0.0, |c| c.freq_offset_hz);
            let t = &all_tissues[ti];
            let gamma_hz = t2prime_rate(t) / TAU;
            let spread = &spreads[ti];
            let base_b0 = (if has_b0 { phantom.b0_hz[v_idx] } else { 0.0 }) + extra_freq_hz;
            let b1_rel = if has_b1 { phantom.b1_rel[v_idx] } else { 1.0 };
            // The maps hold the diffusion of the water.
            let diffusion_tensor_m2_s = if let Some(c) = component {
                let d = c.diffusion_um2_ms * 1e-9;
                [d, d, d, 0.0, 0.0, 0.0]
            } else if has_diff_tensor {
                phantom.diffusion_tensor_um2_ms[v_idx].map(|v| v * 1e-9)
            } else if has_diff_iso {
                let d = phantom.diffusion_um2_ms[v_idx] * 1e-9;
                [d, d, d, 0.0, 0.0, 0.0]
            } else {
                [0.0; 6]
            };
            let has_diffusion = diffusion_tensor_m2_s[0] > 0.0
                || diffusion_tensor_m2_s[1] > 0.0
                || diffusion_tensor_m2_s[2] > 0.0;
            let mut sub_k = 0usize;
            let grad_z = if has_b0_grad_z { phantom.b0_grad_z_hz_per_m[v_idx] } else { 0.0 };
            // Deterministic per-voxel cyclic rotation breaks coherent spatial-frequency
            // correlation of sub-voxel T2' frequencies across neighbouring voxels.
            let voxel_shift = if n_sub > 1 && gamma_hz > 0.0 {
                let mut z = (v_idx as u64).wrapping_add(seed ^ 0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) as usize) % n_sub
            } else {
                0
            };
            spread_shifts(&shares, voxel_shift, &mut shifts);
            for &(oz, _) in &points[2] {
                for &(oy, _) in &points[1] {
                    for &(ox, _) in &points[0] {
                        let pos =
                            [center[0] + ox * d[0], center[1] + oy * d[1], center[2] + oz * d[2]];
                        // When sub-voxel sampling is enabled, trilinearly interpolate macroscopic B0
                        // (and B1+) at each sub-voxel position so intra-voxel / through-plane dB0
                        // gradients produce realistic dephasing and signal dropout.
                        let through_plane_b0 = grad_z * (oz * d[2]);
                        let local_b0 = if n_sub > 1 && has_b0 {
                            Around::new(phantom, pos).scalar(&phantom.b0_hz)
                                + extra_freq_hz
                                + through_plane_b0
                        } else {
                            base_b0 + through_plane_b0
                        };
                        let local_b1 = if n_sub > 1 && has_b1 {
                            Around::new(phantom, pos).scalar(&phantom.b1_rel)
                        } else {
                            b1_rel
                        };
                        lines.clear();
                        spread.lines(shifts[sub_k], &mut lines);
                        for &(x, part) in &lines {
                            let df = gamma_hz * x;
                            spins.push(Spin {
                                pos,
                                weight: m0 * shares[sub_k] * part,
                                b0_hz: local_b0 + df,
                                b0_intrinsic_hz: extra_freq_hz + through_plane_b0 + df,
                                b1_rel: local_b1,
                                diffusion_tensor_m2_s,
                                has_diffusion,
                                tissue_idx: ti,
                                voxel_idx: v_idx,
                                is_primary: component.is_none(),
                            });
                        }
                        sub_k += 1;
                    }
                }
            }
        };

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v_idx = (iz * ny + iy) * nx + ix;
                let center = phantom.voxel_center_m(ix, iy, iz);
                let m0 = phantom.m0[v_idx];
                if m0 > 0.0 && !is_mc_voxel(v_idx) {
                    push_voxel_species(v_idx, center, m0, phantom.tissue_idx[v_idx], None);
                }
                for (ci, comp) in phantom.spectral_components.iter().enumerate() {
                    let cm0 = comp.m0[v_idx];
                    if cm0 > 0.0 {
                        push_voxel_species(v_idx, center, cm0, comp_tissue_base + ci, Some(comp));
                    }
                }
            }
        }
    }
    Ok((spins, all_tissues, active_voxels, spreads))
}

/// Decay rate in 1/s that a tissue has on top of T2.
fn t2prime_rate(t: &Tissue) -> f64 {
    (1.0 / t.t2star - 1.0 / t.t2).max(0.0)
}

/// The frequencies that every point of a voxel carries for the decay by T2', in units of the half
/// width of their Lorentz distribution.
///
/// One frequency per point cannot follow `exp(-t / T2')`: the outermost two of `n` equal parts
/// still turn as a whole and leave `2 / n` of the signal. Unequal parts would need points of
/// unequal weight, and then a spoiler no longer cancels. So each point has several frequencies
/// `sinh(u)` with parts in proportion to `1 / cosh(u)`, equally spaced in `u`, that add up to the
/// weight of the point. The points take the grid at different shifts and refine it together.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lines {
    /// All spins on resonance.
    None,
    /// One frequency per point, at equal parts of the distribution.
    Quantiles,
    /// `count` frequencies per point at distance `step` in `u`.
    Grid { count: usize, step: f64 },
}

/// Frequency and weight of all spins in a voxel.
type VoxelLines = std::sync::Arc<Vec<(f64, f64)>>;

/// How the spins of one tissue decay by T2'.
#[derive(Clone, Debug)]
pub(crate) struct Spread {
    lines: Lines,
    points: usize,
    /// 1/T2' and 1/T2 in 1/s.
    rates: [f64; 2],
    all: VoxelLines,
}

impl Lines {
    /// Adds the frequencies and their parts for a point at `shift`, from -0.5 to 0.5.
    fn at(self, shift: f64, out: &mut Vec<(f64, f64)>) {
        match self {
            Lines::None => out.push((0.0, 1.0)),
            Lines::Quantiles => out.push(((PI * shift).tan(), 1.0)),
            Lines::Grid { count, step } => {
                let from = out.len();
                out.extend((0..count).map(|j| {
                    let u = step * (j as f64 - 0.5 * (count - 1) as f64 + shift);
                    (u.sinh(), 1.0 / u.cosh())
                }));
                let sum: f64 = out[from..].iter().map(|l| l.1).sum();
                out[from..].iter_mut().for_each(|l| l.1 /= sum);
            }
        }
    }

    /// Frequency and weight of all spins in a voxel whose points have these weights and shifts.
    fn voxel(self, shares: &[f64], shifts: &[f64]) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        for (&share, &shift) in shares.iter().zip(shifts) {
            let from = out.len();
            self.at(shift, &mut out);
            out[from..].iter_mut().for_each(|l| l.1 *= share);
        }
        out
    }
}

impl Spread {
    fn lines(&self, shift: f64, out: &mut Vec<(f64, f64)>) {
        self.lines.at(shift, out);
    }
}

/// Error of the free decay of these spins at time `t` in units of T2', as a part of M0 before T2.
fn decay_error(spins: &[(f64, f64)], t: f64) -> f64 {
    (spins.iter().map(|(x, w)| w * (x * t).cos()).sum::<f64>() - (-t).exp()).abs()
}

/// Largest error of the free decay over five times T2, for `ratio` = T2 / T2'.
fn worst_decay_error(spins: &[(f64, f64)], ratio: f64) -> f64 {
    const TIMES: usize = 200;
    (1..=TIMES)
        .map(|i| {
            let t = 5.0 * (i as f64 / TIMES as f64).powi(2);
            decay_error(spins, t * ratio) * (-t).exp()
        })
        .fold(0.0, f64::max)
}

/// Shift of every point in the distribution: the middle of its part when the points, turned round
/// by `turn`, are laid end to end. A stride keeps neighbours apart.
fn spread_shifts(shares: &[f64], turn: usize, shifts: &mut [f64]) {
    let n = shares.len();
    let mut stride = ((n as f64 * 0.618_033_988_749_895).round() as usize).max(1);
    while gcd(stride, n) != 1 {
        stride += 1;
    }
    // Point `k` has place `(k + turn) * stride % n`, so the walk along the places takes the
    // inverse of the stride.
    let back = (1..=n).find(|b| (b * stride) % n == 1 % n).unwrap_or(1);
    let mut sum = 0.0;
    for place in 0..n {
        let k = (place * back + n - turn % n) % n;
        shifts[k] = sum + 0.5 * shares[k] - 0.5;
        sum += shares[k];
    }
}

/// The fewest frequencies per point, up to `most`, that keep the decay within `T2STAR_GOAL`.
/// Without such a number, the one with the least error.
fn choose_lines(shares: &[f64], ratio: f64, most: usize) -> Lines {
    let shifts_of = |shares: &[f64]| {
        let mut shifts = vec![0.0; shares.len()];
        spread_shifts(shares, 0, &mut shifts);
        shifts
    };
    let error = worst_decay_error(&Lines::Quantiles.voxel(shares, &shifts_of(shares)), ratio);
    let mut best = (error, Lines::Quantiles);
    // More points only refine the grid further, so 64 settle the choice for any larger number.
    let few = vec![1.0 / 64.0; 64];
    let shares = if shares.len() > few.len() { &few } else { shares };
    let shifts = shifts_of(shares);
    for count in [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32] {
        if best.0 <= T2STAR_GOAL || count > most {
            break;
        }
        for i in 2..=20 {
            let lines = Lines::Grid { count, step: 0.2 * i as f64 };
            let error = worst_decay_error(&lines.voxel(shares, &shifts), ratio);
            if error < best.0 {
                best = (error, lines);
            }
        }
    }
    best.1
}

/// The spread of every tissue. `most` limits the spins per point.
fn tissue_spreads(tissues: &[Tissue], in_use: &[bool], shares: &[f64], most: usize) -> Vec<Spread> {
    let mut shifts = vec![0.0; shares.len()];
    spread_shifts(shares, 0, &mut shifts);
    let mut known: Vec<(Option<i32>, Lines, VoxelLines)> = Vec::new();
    (tissues.iter().zip(in_use))
        .map(|(t, &used)| {
            let rates = [t2prime_rate(t), 1.0 / t.t2];
            // The error grows with T2 / T2', so the next power of two serves all below it. Tissues
            // that differ a little then share their frequencies.
            let key = (used && shares.len() > 1 && rates[0] > 0.0)
                .then(|| (rates[0] / rates[1]).log2().ceil().max(-10.0) as i32);
            let at = known.iter().position(|k| k.0 == key).unwrap_or_else(|| {
                let lines = key.map_or(Lines::None, |k| choose_lines(shares, 2f64.powi(k), most));
                known.push((key, lines, lines.voxel(shares, &shifts).into()));
                known.len() - 1
            });
            let rates = if used { rates } else { [0.0, rates[1]] };
            Spread { lines: known[at].1, points: shares.len(), rates, all: known[at].2.clone() }
        })
        .collect()
}

/// Error of the decay by T2*, as a part of M0, for which the number of frequencies is chosen.
const T2STAR_GOAL: f64 = 0.005;
/// Largest error, as a part of M0, that the spins in a voxel may make in the decay by T2*.
const MAX_T2STAR_ERROR: f64 = 0.02;

/// Says so when the spins in one voxel do not follow `exp(-t / T2*)` at the times of the readouts.
pub(crate) fn t2star_warning(spreads: &[Spread], phase_times_s: &[f64]) -> Option<String> {
    let (first, last) = phase_times_s
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(a, b), t| (a.min(t.abs()), b.max(t.abs())));
    let mut worst = (0.0, 0.0, 0);
    for s in spreads.iter().filter(|s| s.rates[0] > 0.0) {
        if s.points == 1 {
            return Some(
                "T2* is shorter than T2, but one spin per voxel decays with T2; use more \
                 --sub-voxels"
                    .into(),
            );
        }
        for i in 0..64 {
            let time = first + (last - first) * i as f64 / 63.0;
            let error = decay_error(&s.all, s.rates[0] * time) * (-s.rates[1] * time).exp();
            if error > worst.0 {
                worst = (error, time, s.all.len());
            }
        }
    }
    (worst.0 > MAX_T2STAR_ERROR).then(|| {
        format!(
            "{} spins per voxel miss the decay by T2* by {:.1}% of M0 at {:.1} ms after the \
             excitation; use more --sub-voxels",
            worst.2,
            100.0 * worst.0,
            1e3 * worst.1
        )
    })
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
