//! What a real head and a real scan session add to a phantom: fibres that decay with their angle to
//! the main field, the prescan (shim and transmit reference), breathing and scanner drift.
//!
//! Everything here rewrites the phantom and the settings before the simulation, so every solver
//! behind [`crate::simulate_image`] sees the same head.

use crate::{ImagePhantom, ImageSettings, dipole_field_hz};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::TAU};
use vlab_hardware::motion::{DynamicB0Drift, MotionModel};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};

/// Steps of `sin^4` between fibres along and across the field. Voxels in one step share a tissue,
/// which misses R2* by at most `r2star_hz / (2 * ANGLE_STEPS)`.
const ANGLE_STEPS: f64 = 128.0;
/// Shim shapes that keep less than this part of their energy beside the earlier ones are left out.
const LEAST_PIVOT: f64 = 1e-9;
/// Scanner drift runs on for this long (s).
const DRIFT_END_S: f64 = 86_400.0;

/// Relaxation that depends on the angle `a` between fibres and the main field (+z):
/// `R2 = R2_table + r2_hz * (sin^4 a - mean)`, and likewise for R2*. The mean runs over all voxels
/// with fibres, weighted by M0, so that the tissue table keeps its meaning. The defaults are those
/// of `data/living_tissue.csv` (human corpus callosum at 7T, 10.1016/j.neuroimage.2013.01.051).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Fibres {
    /// Direction per voxel, of any length; `[0, 0, 0]` where there are no fibres.
    pub direction: Vec<Vec3>,
    /// Share of these fibres per voxel, next to those in `crossing`. Empty for equal shares.
    #[serde(default)]
    pub share: Vec<f64>,
    /// Bundles that cross them. A voxel decays with the mean of `sin^4` over its bundles.
    #[serde(default)]
    pub crossing: Vec<Bundle>,
    /// R2 across the field minus R2 along it (1/s).
    #[serde(default = "r2_hz")]
    pub r2_hz: f64,
    /// The same for R2* (1/s).
    #[serde(default = "r2star_hz")]
    pub r2star_hz: f64,
}

/// The adjustments a scanner makes before the scan, over all voxels with signal.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Prescan {
    /// 0: centre frequency only, 1: linear shims too, 2: second-order shims too. Leave out for none.
    #[serde(default)]
    pub shim_order: Option<u8>,
    /// Set the transmitter such that the mean of B1+ is the nominal one.
    #[serde(default)]
    pub transmit_reference: bool,
}

/// Swing of the main field with breathing: a sine, stronger towards the foot of the phantom (-z).
/// Defaults from `data/living_tissue.csv` (7T, 10.1002/mrm.10145).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Breathing {
    /// From top to trough, halfway up the phantom (Hz).
    pub field_swing_hz: f64,
    /// Breaths per minute.
    pub rate_per_min: f64,
    /// The swing is `1 + field_slope` times as large at the foot and `1 - field_slope` at the top.
    pub field_slope: f64,
    pub phase_rad: f64,
}

impl Default for Breathing {
    fn default() -> Self {
        Self { field_swing_hz: 2.7, rate_per_min: 15.0, field_slope: 0.5, phase_rad: 0.0 }
    }
}

fn r2_hz() -> f64 {
    1.1
}

fn r2star_hz() -> f64 {
    7.2
}

/// Leave a part out and nothing changes in it.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Realism {
    #[serde(default)]
    pub fibres: Option<Fibres>,
    #[serde(default)]
    pub prescan: Option<Prescan>,
    #[serde(default)]
    pub breathing: Option<Breathing>,
    /// Steady drift of the main field (Hz per minute), zero at the start of the scan.
    #[serde(default)]
    pub drift_hz_per_min: f64,
}

/// What was done to the phantom.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RealismReport {
    /// Voxels with fibres, and the mean of `sin^4` over them.
    pub fibre_voxels: usize,
    pub fibre_mean_sin4: Option<f64>,
    /// Field that the shim took away, as coefficients (Hz at 1 m or 1 m^2) of
    /// `1, x, y, z, xy, yz, xz, x^2 - y^2, 2z^2 - x^2 - y^2`.
    pub shim: Option<Vec<f64>>,
    /// Standard deviation of B0 (Hz) over the signal before and after the shim.
    pub b0_sd_hz: Option<[f64; 2]>,
    /// Factor on the transmit amplitude; the power, and with it SAR, goes with its square.
    pub transmit_scale: Option<f64>,
    pub warnings: Vec<String>,
}

impl Realism {
    /// Rewrite `phantom` and `settings`.
    pub fn apply(
        &self,
        phantom: &mut ImagePhantom,
        settings: &mut ImageSettings,
    ) -> Result<RealismReport, Error> {
        phantom.validate()?;
        let mut report = RealismReport::default();
        if let Some(f) = &self.fibres {
            f.apply(phantom, &mut report)?;
            if settings.motion.as_ref().is_some_and(MotionModel::has_rotation) {
                report.warnings.push(
                    "the relaxation of the fibres keeps the angle of the resting head while the \
                     head turns"
                        .into(),
                );
            }
        }
        if let Some(p) = &self.prescan {
            p.apply(phantom, settings, &mut report)?;
        }
        let mut modes: Vec<DynamicB0Drift> = settings.b0_drift.take().into_iter().collect();
        if let Some(b) = &self.breathing {
            modes.push(b.mode(phantom)?);
        }
        if !self.drift_hz_per_min.is_finite() {
            return Err(Kind::Usage.error("drift_hz_per_min must be finite"));
        }
        if self.drift_hz_per_min != 0.0 {
            modes.push(DynamicB0Drift {
                base_hz: self.drift_hz_per_min,
                times_s: vec![0.0, DRIFT_END_S],
                amplitudes: vec![0.0, DRIFT_END_S / 60.0],
                ..DynamicB0Drift::default()
            });
        }
        settings.b0_drift = DynamicB0Drift::sum(modes);
        Ok(report)
    }
}

/// Voxels with signal and their proton density, all species together.
fn signal(p: &ImagePhantom) -> Vec<(usize, f64)> {
    (0..p.voxel_count())
        .map(|i| (i, p.m0[i] + p.spectral_components.iter().map(|c| c.m0[i]).sum::<f64>()))
        .filter(|(_, m)| *m > 0.0)
        .collect()
}

fn place(p: &ImagePhantom, i: usize) -> Vec3 {
    let [nx, ny, _] = p.dims;
    p.voxel_center_m(i % nx, i / nx % ny, i / (nx * ny))
}

impl Default for Fibres {
    fn default() -> Self {
        Self {
            direction: Vec::new(),
            share: Vec::new(),
            crossing: Vec::new(),
            r2_hz: r2_hz(),
            r2star_hz: r2star_hz(),
        }
    }
}

/// One more bundle in every voxel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    /// Direction per voxel, of any length; `[0, 0, 0]` where the bundle is not.
    pub direction: Vec<Vec3>,
    /// Share per voxel. Empty for equal shares.
    #[serde(default)]
    pub share: Vec<f64>,
}

/// `sin^4` of the angle with the main field (+z); `None` without a direction.
fn sin4(d: &Vec3) -> Option<f64> {
    let largest = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    (largest > 0.0).then(|| {
        let [x, y, z] = d.map(|v| v / largest);
        ((x * x + y * y) / (x * x + y * y + z * z)).powi(2)
    })
}

impl Fibres {
    fn apply(&self, p: &mut ImagePhantom, report: &mut RealismReport) -> Result<(), Error> {
        let bad = |what: &str| Err(Kind::Usage.error(format!("fibres: {what}")));
        let bundles: Vec<(&[Vec3], &[f64])> = std::iter::once((&*self.direction, &*self.share))
            .chain(self.crossing.iter().map(|b| (&*b.direction, &*b.share)))
            .collect();
        for (direction, share) in &bundles {
            if direction.len() != p.voxel_count() {
                return bad("direction needs one vector per voxel");
            }
            if !direction.iter().flatten().all(|v| v.is_finite()) {
                return bad("direction must be finite");
            }
            if !(share.is_empty() || share.len() == p.voxel_count()) {
                return bad("share needs one number per voxel");
            }
            if !share.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return bad("share must be finite and >= 0");
            }
        }
        if ![self.r2_hz, self.r2star_hz].iter().all(|v| v.is_finite() && *v >= 0.0) {
            return bad("r2_hz and r2star_hz must be finite and >= 0");
        }
        let mut turned = Vec::new();
        for i in (0..p.voxel_count()).filter(|&i| p.m0[i] > 0.0) {
            let (mut sum, mut total) = (0.0, 0.0);
            for (direction, share) in &bundles {
                if let Some(s) = sin4(&direction[i]) {
                    let part = share.get(i).copied().unwrap_or(1.0);
                    sum += part * s;
                    total += part;
                }
            }
            if total <= 0.0 {
                continue;
            }
            let own_model = |idx: &[Option<usize>]| idx.get(i).copied().flatten().is_some();
            if own_model(&p.compartment_idx) || own_model(&p.mc_idx) {
                return bad("a voxel with its own compartment or Monte-Carlo model has its own \
                            relaxation; give it direction [0, 0, 0]");
            }
            turned.push((i, sum / total));
        }
        let weight: f64 = turned.iter().map(|&(i, _)| p.m0[i]).sum();
        if turned.is_empty() {
            return bad("no voxel with signal has a direction");
        }
        let mean = turned.iter().map(|&(i, s)| p.m0[i] * s).sum::<f64>() / weight;
        let mut made: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        for &(i, s) in &turned {
            let step = (s * ANGLE_STEPS).round();
            let from = p.tissue_idx[i];
            let to = if let Some(&to) = made.get(&(from, step as u32)) {
                to
            } else {
                let mut t = p.tissues[from];
                let change = step / ANGLE_STEPS - mean;
                let r2 = 1.0 / t.t2 + self.r2_hz * change;
                let r2star = 1.0 / t.t2star + self.r2star_hz * change;
                let water = 1.0 / t.pools.t2_water + self.r2_hz * change;
                if !(r2 > 0.0 && water > 0.0 && r2star >= r2 * (1.0 - 1e-9)) {
                    return Err(Kind::Refused.error(format!(
                        "fibres: tissue {from} would get R2 = {r2:.2} and R2* = {r2star:.2} per \
                         second; R2* must stay above R2 and both above zero"
                    )));
                }
                (t.t2, t.t2star, t.pools.t2_water) = (1.0 / r2, 1.0 / r2star, 1.0 / water);
                p.tissues.push(t);
                made.insert((from, step as u32), p.tissues.len() - 1);
                p.tissues.len() - 1
            };
            p.tissue_idx[i] = to;
        }
        report.fibre_voxels = turned.len();
        report.fibre_mean_sin4 = Some(mean);
        Ok(())
    }
}

/// The shapes that shim coils up to second order make; each obeys Laplace's equation.
fn shapes([x, y, z]: Vec3) -> [f64; 9] {
    [1.0, x, y, z, x * y, y * z, x * z, x * x - y * y, 2.0 * z * z - x * x - y * y]
}

impl Prescan {
    fn apply(
        &self,
        p: &mut ImagePhantom,
        settings: &ImageSettings,
        report: &mut RealismReport,
    ) -> Result<(), Error> {
        let inside = signal(p);
        let weight: f64 = inside.iter().map(|(_, m)| m).sum();
        if inside.is_empty() {
            return Err(Kind::Usage.error("prescan: the phantom has no signal"));
        }
        if let Some(order) = self.shim_order {
            let count = match order {
                0 => 1,
                1 => 4,
                2 => 9,
                _ => return Err(Kind::Usage.error("prescan: shim_order must be 0, 1 or 2")),
            };
            // The shim also answers the field of the head itself, which the simulation adds later.
            let mut field = if p.chi_ppm.is_empty() {
                vec![0.0; p.voxel_count()]
            } else {
                dipole_field_hz(
                    &p.chi_ppm,
                    p.dims,
                    p.fov_m,
                    settings.field_t,
                    [0.0, 0.0, 1.0],
                    true,
                    settings.nucleus,
                )?
            };
            for (f, b) in field.iter_mut().zip(&p.b0_hz) {
                *f += b;
            }
            let points: Vec<_> =
                inside.iter().map(|&(i, _)| (shapes(place(p, i)), field[i])).collect();
            let shim = fit(&points, count);
            let at = |s: &[f64; 9]| s.iter().zip(&shim).map(|(s, c)| s * c).sum::<f64>();
            let sd = |values: &mut dyn Iterator<Item = f64>| {
                let v: Vec<f64> = values.collect();
                let mean = v.iter().sum::<f64>() / v.len() as f64;
                (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
            };
            report.b0_sd_hz = Some([
                sd(&mut points.iter().map(|(_, f)| *f)),
                sd(&mut points.iter().map(|(s, f)| f - at(s))),
            ]);
            if p.b0_hz.is_empty() {
                p.b0_hz = vec![0.0; p.voxel_count()];
            }
            for i in 0..p.b0_hz.len() {
                p.b0_hz[i] -= at(&shapes(place(p, i)));
            }
            if p.dims[2] == 1 && order > 0 {
                report.warnings.push(
                    "a single slice does not show how the field runs through it, so the shim \
                     leaves b0_grad_z_hz_per_m alone"
                        .into(),
                );
            }
            report.shim = Some(shim);
        }
        if self.transmit_reference {
            if !p.tx_maps.is_empty() {
                return Err(Kind::Refused.error(
                    "prescan: the transmit reference is for one transmit channel; scale tx_maps \
                     yourself",
                ));
            }
            if p.b1_rel.is_empty() {
                return Err(Kind::Usage.error("prescan: transmit_reference needs b1_rel"));
            }
            let mean = inside.iter().map(|&(i, m)| m * p.b1_rel[i]).sum::<f64>() / weight;
            if mean <= 0.0 {
                return Err(Kind::Usage.error("prescan: B1+ is zero wherever there is signal"));
            }
            p.b1_rel.iter_mut().for_each(|b| *b /= mean);
            report.transmit_scale = Some(1.0 / mean);
        }
        Ok(())
    }
}

/// Least squares of the first `count` shapes. A shape that the voxels cannot tell from earlier ones,
/// such as z in a single slice, gets zero.
fn fit(points: &[([f64; 9], f64)], count: usize) -> Vec<f64> {
    let size: Vec<f64> = (0..count)
        .map(|a| points.iter().map(|(s, _)| s[a] * s[a]).sum::<f64>().sqrt())
        .map(|v| if v > 0.0 { 1.0 / v } else { 0.0 })
        .collect();
    let mut l = vec![[0.0_f64; 9]; count];
    let mut y = vec![0.0; count];
    for a in 0..count {
        let mut pivot = 0.0;
        for b in 0..=a {
            let mut sum = points.iter().map(|(s, _)| s[a] * s[b]).sum::<f64>() * size[a] * size[b];
            for k in 0..b {
                sum -= l[a][k] * l[b][k];
            }
            if a == b {
                pivot = sum;
            } else if l[b][b] > 0.0 {
                l[a][b] = sum / l[b][b];
            }
        }
        if pivot > LEAST_PIVOT {
            l[a][a] = pivot.sqrt();
            let mut sum = points.iter().map(|(s, f)| s[a] * f).sum::<f64>() * size[a];
            for k in 0..a {
                sum -= l[a][k] * y[k];
            }
            y[a] = sum / l[a][a];
        }
    }
    for a in (0..count).rev() {
        if l[a][a] > 0.0 {
            let later: f64 = (a + 1..count).map(|k| l[k][a] * y[k]).sum();
            y[a] = (y[a] - later) / l[a][a];
        }
    }
    y.iter().zip(&size).map(|(y, s)| y * s).collect()
}

impl Breathing {
    fn mode(&self, p: &ImagePhantom) -> Result<DynamicB0Drift, Error> {
        let all = [self.field_swing_hz, self.rate_per_min, self.field_slope, self.phase_rad];
        if !all.iter().all(|v| v.is_finite()) || self.rate_per_min <= 0.0 {
            return Err(Kind::Usage.error("breathing: needs finite numbers and rate_per_min > 0"));
        }
        let (low, high) = signal(p)
            .iter()
            .map(|&(i, _)| place(p, i)[2])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        let half = 0.5 * self.field_swing_hz;
        // 1 + slope at `low`, 1 - slope at `high`.
        let slope = if high > low { -2.0 * self.field_slope / (high - low) } else { 0.0 };
        let middle = if high > low { 0.5 * (low + high) } else { 0.0 };
        Ok(DynamicB0Drift {
            base_hz: half * (1.0 - slope * middle),
            grad_hz_per_m: [0.0, 0.0, half * slope],
            freq_hz: self.rate_per_min / 60.0,
            phase_rad: self.phase_rad.rem_euclid(TAU),
            ..DynamicB0Drift::default()
        })
    }
}
