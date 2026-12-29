//! 4D Functional MRI (fMRI) Simulator (POSSUM parity):
//! Couples a Balloon-Windkessel hemodynamic BOLD model (Buxton 1998 / Friston 2000),
//! physiological noise (cardiac & respiratory B0 and signal fluctuations), 3D rigid head
//! motion, dynamic rotating susceptibility B0 fields, and multi-volume 2D/3D GRE/EPI
//! image simulation with built-in GLM/Pearson activation analysis.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_hardware::motion::{DynamicB0Drift, MotionModel, SlicePhase};
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use crate::{ImagePhantom, ImageSettings, ReconMethod, engine, simulate_image};

/// Balloon-Windkessel hemodynamic BOLD parameters (Friston et al. 2000, NeuroImage 12:466-477).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BalloonWindkesselParams {
    /// Signal decay rate `kappa` in 1/s (default `0.65`).
    pub kappa_s: f64,
    /// Autoregulatory feedback rate `gamma` in 1/s (default `0.41`).
    pub gamma_s: f64,
    /// Hemodynamic transit time `tau` in s (default `0.98`).
    pub tau_s: f64,
    /// Grubb's vessel stiffness exponent `alpha` (default `0.32`).
    pub alpha: f64,
    /// Resting oxygen extraction fraction `E0` (default `0.34`).
    pub e0: f64,
    /// Resting venous blood volume fraction `V0` (default `0.02`).
    pub v0: f64,
    /// Field-dependent `Delta R2*` coupling scale (1/s per unit fractional BOLD; e.g. `12.0` at 7T, `4.5` at 3T).
    pub delta_r2star_scale_hz: f64,
}

impl Default for BalloonWindkesselParams {
    fn default() -> Self {
        Self {
            kappa_s: 0.65,
            gamma_s: 0.41,
            tau_s: 0.98,
            alpha: 0.32,
            e0: 0.34,
            v0: 0.02,
            delta_r2star_scale_hz: 12.0,
        }
    }
}

impl BalloonWindkesselParams {
    /// Shortest time constant that the integration follows.
    const SHORTEST_S: f64 = 1e-2;

    pub fn validate(&self) -> Result<(), Error> {
        let rate = |v: f64| v.is_finite() && v > 0.0 && v <= 1.0 / Self::SHORTEST_S;
        let part = |v: f64| v > 0.0 && v < 1.0;
        for (name, fits, rule) in [
            ("kappa_s", rate(self.kappa_s), "between 0 and 100 per second"),
            ("gamma_s", rate(self.gamma_s), "between 0 and 100 per second"),
            (
                "tau_s",
                self.tau_s.is_finite() && self.tau_s >= Self::SHORTEST_S,
                "a time of at least 0.01 s",
            ),
            ("alpha", (0.01..=1.0).contains(&self.alpha), "between 0.01 and 1"),
            ("e0", part(self.e0), "between 0 and 1"),
            ("v0", self.v0 == 0.0 || part(self.v0), "a part of the volume below 1"),
            ("delta_r2star_scale_hz", self.delta_r2star_scale_hz.is_finite(), "finite"),
        ] {
            if !fits {
                return Err(Kind::Usage.error(format!("balloon {name} must be {rule}")));
            }
        }
        Ok(())
    }

    /// Step in seconds that follows the fastest of the four equations.
    fn step_s(&self) -> f64 {
        let fastest = (1.0 / (self.alpha * self.tau_s)).max(self.kappa_s).max(self.gamma_s);
        0.05_f64.min(0.2 / fastest)
    }
}

/// Physiological cardiac and respiratory noise model for 4D-fMRI.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PhysioNoise {
    /// Cardiac frequency in Hz (e.g. `1.1` Hz = 66 bpm).
    pub cardiac_hz: f64,
    /// Fractional cardiac signal modulation amplitude (e.g. `0.005` = 0.5%).
    pub cardiac_sig_amp: f64,
    /// Respiratory frequency in Hz (e.g. `0.25` Hz = 15 breaths/min).
    pub resp_hz: f64,
    /// Respiratory global B0 off-resonance amplitude in Hz (e.g. `3.0` Hz at 7T).
    pub resp_b0_hz: f64,
    /// Standard deviation of the thermal noise in the real and in the imaginary part of a k-space
    /// sample, as a part of the largest sample of the volume at rest without noise.
    pub thermal_noise_std: f64,
}

impl PhysioNoise {
    fn validate(&self) -> Result<(), Error> {
        let size = |v: f64| v.is_finite() && v >= 0.0;
        if !size(self.cardiac_hz) || !size(self.resp_hz) || !size(self.thermal_noise_std) {
            return Err(Kind::Usage.error(
                "physio cardiac_hz, resp_hz and thermal_noise_std must be finite and not negative",
            ));
        }
        if self.cardiac_sig_amp.is_nan() || self.cardiac_sig_amp.abs() >= 1.0 {
            return Err(Kind::Usage.error("physio cardiac_sig_amp must lie between -1 and 1"));
        }
        if !self.resp_b0_hz.is_finite() {
            return Err(Kind::Usage.error("physio resp_b0_hz must be finite"));
        }
        Ok(())
    }

    /// Size of the signal at a time, as a part of its mean.
    fn heartbeat(&self, t_s: f64) -> f64 {
        1.0 + self.cardiac_sig_amp * (TAU * self.cardiac_hz * t_s).sin()
    }

    fn breathes(&self) -> bool {
        self.resp_hz > 0.0 && self.resp_b0_hz != 0.0
    }
}

/// Complete 4D-fMRI experiment specification.
#[derive(Clone, Debug)]
pub struct FmriSpec {
    /// Volume repetition time `TR_vol` in seconds (time between consecutive 4D frames).
    pub volume_tr_s: f64,
    /// Number of 4D volumes to acquire.
    pub n_volumes: usize,
    /// Echo time `TE` in seconds used for the BOLD `exp(-TE * delta_R2*(t))` modulation.
    pub te_s: f64,
    /// Neural stimulus boxcar/event paradigm `u(vol)` for each volume (`len == n_volumes`, in `[0, 1]`).
    pub stimulus: Vec<f64>,
    /// Per-voxel activation strength weight map (`len == nx * ny * nz`, `0.0` = inactive, `1.0` = active).
    pub activation_map: Vec<f64>,
    /// Balloon-Windkessel hemodynamic parameters.
    pub balloon: BalloonWindkesselParams,
    /// Optional cardiac + respiratory physiological noise model.
    pub physio: PhysioNoise,
    /// Optional per-volume 3D rigid head motion `[tx_m, ty_m, tz_m, rx_deg, ry_deg, rz_deg]`.
    /// Empty means stationary subject.
    pub head_motion_per_vol: Vec<[f64; 6]>,
    /// Base image simulation settings used for each volume.
    pub image_settings: ImageSettings,
}

/// Output of a 4D-fMRI simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FmriResult {
    pub dims: [usize; 3],
    pub n_volumes: usize,
    pub volume_tr_s: f64,
    /// Hemodynamic `delta_R2*(t)` (1/s, negative during positive BOLD activation) at each volume.
    pub delta_r2star_per_vol: Vec<f64>,
    /// Expected fractional BOLD regressor `y_bold(t)` at each volume (from Balloon-Windkessel).
    pub bold_regressor: Vec<f64>,
    /// Reconstructed magnitude volume time-series `volumes_mag[vol][voxel]`.
    pub volumes_mag: Vec<Vec<f64>>,
    /// Per-voxel Pearson correlation `r in [-1, 1]` between `volumes_mag[*][v]` and `bold_regressor`.
    pub correlation_map: Vec<f64>,
}

/// Integrate the Balloon-Windkessel ODE over `n_volumes` steps of `volume_tr_s` using sub-stepped RK4,
/// returning `(bold_fractional[vol], delta_r2star_hz[vol])` at the start of each volume. The
/// stimulus of a volume lasts for that volume, so it shows from the next one on.
pub fn integrate_balloon_windkessel(
    stimulus: &[f64],
    volume_tr_s: f64,
    p: BalloonWindkesselParams,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if stimulus.is_empty() || !volume_tr_s.is_finite() || volume_tr_s <= 0.0 {
        return Err(Kind::Usage.error("Balloon-Windkessel requires non-empty stimulus and TR > 0"));
    }
    p.validate()?;
    let dt_sub = p.step_s().min(volume_tr_s / 4.0);
    let n_sub = (volume_tr_s / dt_sub).ceil().max(1.0) as usize;
    let dt = volume_tr_s / n_sub as f64;

    let inv_alpha = 1.0 / p.alpha;
    let k1 = 7.0 * p.e0;
    let k2 = 2.0;
    let k3 = 2.0 * p.e0 - 0.2;

    // State: [s (vasodilatory), f (inflow), v (volume), q (deoxyHb)]
    let mut y = [0.0_f64, 1.0, 1.0, 1.0];
    let deriv = |st: [f64; 4], u: f64| -> [f64; 4] {
        let [s, f, v, q] = st;
        let f_clamped = f.max(0.05);
        let v_clamped = v.max(0.05);
        let e_f = 1.0 - (1.0 - p.e0).powf(1.0 / f_clamped);
        let ds = u - p.kappa_s * s - p.gamma_s * (f_clamped - 1.0);
        let df = s;
        let dv = (f_clamped - v_clamped.powf(inv_alpha)) / p.tau_s;
        let dq = (f_clamped * e_f / p.e0 - v_clamped.powf(inv_alpha - 1.0) * q) / p.tau_s;
        [ds, df, dv, dq]
    };

    let mut bold = Vec::with_capacity(stimulus.len());
    let mut dr2s = Vec::with_capacity(stimulus.len());

    for &u in stimulus {
        if !u.is_finite() {
            return Err(Kind::Usage.error("stimulus values must be finite"));
        }
        let [_s, _f, v, q] = y;
        let b_frac = p.v0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v));
        // Positive BOLD means *decrease* in R2* (longer T2* -> brighter GRE/EPI signal).
        let delta_r2 = -p.delta_r2star_scale_hz * b_frac;
        bold.push(b_frac);
        dr2s.push(delta_r2);
        for _ in 0..n_sub {
            let k_1 = deriv(y, u);
            let y2 = std::array::from_fn(|i| y[i] + 0.5 * dt * k_1[i]);
            let k_2 = deriv(y2, u);
            let y3 = std::array::from_fn(|i| y[i] + 0.5 * dt * k_2[i]);
            let k_3 = deriv(y3, u);
            let y4 = std::array::from_fn(|i| y[i] + dt * k_3[i]);
            let k_4 = deriv(y4, u);
            for i in 0..4 {
                y[i] += (dt / 6.0) * (k_1[i] + 2.0 * k_2[i] + 2.0 * k_3[i] + k_4[i]);
            }
            y[1] = y[1].max(0.1);
            y[2] = y[2].max(0.1);
            y[3] = y[3].max(0.05);
        }
    }

    Ok((bold, dr2s))
}

/// Simulate a full 4D-fMRI time series by driving `simulate_image` + `reconstruct` across
/// `spec.n_volumes` volumes with Balloon-Windkessel BOLD `delta R2*(t)`, physiological cardiac
/// and respiratory modulations, and per-volume 3D rigid head motion.
pub fn simulate_4d_fmri(
    seq: &Sequence,
    base_phantom: &ImagePhantom,
    spec: &FmriSpec,
) -> Result<FmriResult, Error> {
    base_phantom.validate()?;
    let n_vox = base_phantom.voxel_count();
    if spec.n_volumes < 2 || spec.stimulus.len() != spec.n_volumes {
        return Err(Kind::Usage.error("4D-fMRI requires n_volumes >= 2 matching stimulus length"));
    }
    if spec.activation_map.len() != n_vox {
        return Err(Kind::Usage.error("activation_map length must match phantom voxel_count"));
    }
    if !spec.head_motion_per_vol.is_empty() && spec.head_motion_per_vol.len() != spec.n_volumes {
        return Err(Kind::Usage.error("head_motion_per_vol length must match n_volumes"));
    }
    if !spec.te_s.is_finite() || spec.te_s <= 0.0 {
        return Err(Kind::Usage.error("4D-fMRI te_s must be finite and > 0"));
    }
    if !spec.activation_map.iter().all(|a| a.is_finite()) {
        return Err(Kind::Usage.error("activation_map must be finite"));
    }
    spec.physio.validate()?;

    let (bold_regressor, delta_r2star_per_vol) =
        integrate_balloon_windkessel(&spec.stimulus, spec.volume_tr_s, spec.balloon)?;

    // A pose that stays the same is one setting for the whole series.
    let still = spec.head_motion_per_vol.windows(2).all(|w| w[0] == w[1]);
    let settings_at = |vol: usize| {
        let mut set = spec.image_settings.clone();
        set.include_kspace = false;
        if let Some(&pose) = spec.head_motion_per_vol.get(vol) {
            // Static pose for this TR volume (rigid translation + Euler rotation).
            set.motion = Some(MotionModel::Rigid {
                times_s: vec![0.0, 1.0],
                translations_m: vec![[pose[0], pose[1], pose[2]]; 2],
                rotations_deg: vec![[pose[3], pose[4], pose[5]]; 2],
                periodic: false,
                pivot_m: [0.0; 3],
            });
        }
        set
    };
    let bold_gain =
        |vol: usize, activation: f64| (-spec.te_s * delta_r2star_per_vol[vol] * activation).exp();
    let heartbeat = |vol: usize| spec.physio.heartbeat(vol as f64 * spec.volume_tr_s);

    let parts = if still && !spec.physio.breathes() {
        parts_by_activation(base_phantom, spec)
    } else {
        None
    };
    let volumes_mag: Vec<Vec<f64>> = if let Some(parts) = parts {
        // The volumes differ only in the size of the magnetisation of each part.
        let gains = |vol: usize| -> Vec<f64> {
            parts.iter().map(|(act, _)| bold_gain(vol, *act) * heartbeat(vol)).collect()
        };
        volumes_from_parts(seq, base_phantom, &settings_at(0), &parts, spec, gains)?
    } else {
        let sigma = noise_at_rest(seq, [base_phantom], &settings_at(0), &spec.physio)?;
        let cycle_s: f64 = seq.blocks.iter().map(|b| b.duration).sum();
        (0..spec.n_volumes)
            .into_par_iter()
            .map(|vol| -> Result<Vec<f64>, Error> {
                let mut ph = base_phantom.clone();
                for (m0, &act) in ph.m0.iter_mut().zip(&spec.activation_map) {
                    if *m0 > 0.0 {
                        *m0 *= bold_gain(vol, act) * heartbeat(vol);
                    }
                }
                let mut set = settings_at(vol);
                if let Some(sigma) = sigma {
                    set.noise_sigma = sigma;
                    set.noise_seed = Some(volume_seed(&set, vol));
                }
                if spec.physio.breathes() {
                    // Breathing goes on while the volume is read; the recorded cycle starts at the
                    // time of the volume.
                    let start = vol as f64 * spec.volume_tr_s - set.dummies as f64 * cycle_s;
                    let breath = breathing_from(&spec.physio, start);
                    set.b0_drift =
                        DynamicB0Drift::sum(set.b0_drift.take().into_iter().chain([breath]));
                }
                simulate_image(seq, &ph, &set)?.magnitude.ok_or_else(no_image)
            })
            .collect::<Result<_, _>>()?
    };
    let correlation_map = correlate(&volumes_mag, &bold_regressor, n_vox);

    Ok(FmriResult {
        dims: base_phantom.dims,
        n_volumes: spec.n_volumes,
        volume_tr_s: spec.volume_tr_s,
        delta_r2star_per_vol,
        bold_regressor,
        volumes_mag,
        correlation_map,
    })
}

fn no_image() -> Error {
    Kind::Usage.error("4D-fMRI requires image reconstruction (set recon != None)")
}

/// Each volume has its own noise; the spins stay the same.
fn volume_seed(set: &ImageSettings, vol: usize) -> u64 {
    set.noise_seed.unwrap_or(set.seed).wrapping_add(vol as u64 * 0x9E37_79B9)
}

/// Standard deviation of the thermal noise in the units of the samples, from the largest sample of
/// these objects at rest.
fn noise_at_rest<'a>(
    seq: &Sequence,
    phantoms: impl IntoIterator<Item = &'a ImagePhantom>,
    set: &ImageSettings,
    physio: &PhysioNoise,
) -> Result<Option<f64>, Error> {
    if physio.thermal_noise_std == 0.0 {
        return Ok(None);
    }
    let quiet = ImageSettings {
        recon: ReconMethod::None,
        include_kspace: true,
        physio_noise_lambda: 0.0,
        verify_subvoxels: false,
        ..set.clone().with_noise(crate::NoiseModel::None)
    };
    let mut top = 0.0_f64;
    for phantom in phantoms {
        if phantom.m0.iter().any(|&m| m > 0.0) {
            let samples = simulate_image(seq, phantom, &quiet)?.kspace.unwrap_or_default();
            top = top.max(largest(&samples));
        }
    }
    Ok(Some(physio.thermal_noise_std * top))
}

fn largest(samples: &[Vec<[f64; 2]>]) -> f64 {
    samples.iter().flatten().fold(0.0_f64, |top, v| top.max(v[0].hypot(v[1])))
}

/// The phantom cut into parts of equal activation, when simulating those once takes less than
/// simulating every volume. The signal is a sum over the voxels and proportional to M0, as long as
/// all of it comes from the water of `m0`.
fn parts_by_activation(
    phantom: &ImagePhantom,
    spec: &FmriSpec,
) -> Option<Vec<(f64, ImagePhantom)>> {
    let set = &spec.image_settings;
    let water_only = phantom.spectral_components.is_empty()
        && phantom.compartment_idx.is_empty()
        && phantom.mc_idx.is_empty()
        && phantom.mrs_concentrations.is_empty();
    if !water_only || set.mre.is_some() || set.verify_subvoxels {
        return None;
    }
    let mut parts: Vec<(f64, ImagePhantom)> = Vec::new();
    for (i, (&m0, &act)) in phantom.m0.iter().zip(&spec.activation_map).enumerate() {
        if m0 <= 0.0 {
            continue;
        }
        let known = parts.iter().position(|(a, _)| *a == act);
        let k = known.unwrap_or_else(|| {
            let empty = vec![0.0; phantom.m0.len()];
            parts.push((act, ImagePhantom { m0: empty, ..phantom.clone() }));
            parts.len() - 1
        });
        parts[k].1.m0[i] = m0;
        if parts.len() >= spec.n_volumes {
            return None;
        }
    }
    (!parts.is_empty()).then_some(parts)
}

/// Simulate every part once, and make each volume from the sum of the parts times their `gains`.
fn volumes_from_parts(
    seq: &Sequence,
    phantom: &ImagePhantom,
    set: &ImageSettings,
    parts: &[(f64, ImagePhantom)],
    spec: &FmriSpec,
    gains: impl Fn(usize) -> Vec<f64> + Sync,
) -> Result<Vec<Vec<f64>>, Error> {
    if set.recon == ReconMethod::None {
        return Err(no_image());
    }
    let mut set = set.clone();
    let quiet = ImageSettings {
        physio_noise_lambda: 0.0,
        ..set.clone().with_noise(crate::NoiseModel::None)
    };
    crate::check_settings(seq, phantom, &quiet)?;
    let mc = Default::default();
    let sims = parts
        .iter()
        .map(|(_, part)| engine::run_simulation(seq, part, &quiet, None, &mc))
        .collect::<Result<Vec<_>, _>>()?;
    let add = |gains: &[f64]| -> Vec<Vec<[f64; 2]>> {
        let mut sum = vec![vec![[0.0; 2]; sims[0].coils]; sims[0].kspace.len()];
        for (sim, gain) in sims.iter().zip(gains) {
            for (to, from) in sum.iter_mut().flatten().zip(sim.kspace.iter().flatten()) {
                to[0] += gain * from[0];
                to[1] += gain * from[1];
            }
        }
        sum
    };
    if spec.physio.thermal_noise_std > 0.0 {
        set.noise_sigma = spec.physio.thermal_noise_std * largest(&add(&vec![1.0; sims.len()]));
    }
    let factor = crate::check_settings(seq, phantom, &set)?;
    (0..spec.n_volumes)
        .into_par_iter()
        .map(|vol| {
            let mut kspace = add(&gains(vol));
            let mut set = set.clone();
            if spec.physio.thermal_noise_std > 0.0 {
                set.noise_seed = Some(volume_seed(&set, vol));
            }
            let rows = kspace.iter_mut().map(Vec::as_mut_slice);
            engine::add_noise(rows.zip(&sims[0].dwell_s), &set, factor.as_ref());
            let noise = factor.as_ref();
            crate::reconstruct_simulation(seq, &sims[0], &kspace, phantom, &set, noise)
                .map(|image| image.magnitude)
        })
        .collect()
}

/// Pearson correlation of every voxel with the regressor, zero where either stays the same.
fn correlate(volumes_mag: &[Vec<f64>], regressor: &[f64], n_vox: usize) -> Vec<f64> {
    let n = regressor.len() as f64;
    let mean_r = regressor.iter().sum::<f64>() / n;
    let var_r: f64 = regressor.iter().map(|&r| (r - mean_r).powi(2)).sum();
    let mut map = vec![0.0_f64; n_vox];
    if var_r <= 1e-24 {
        return map;
    }
    for (v, slot) in map.iter_mut().enumerate() {
        let mean_y = volumes_mag.iter().map(|vol| vol[v]).sum::<f64>() / n;
        let (mut cov, mut var_y) = (0.0_f64, 0.0_f64);
        for (vol, r) in volumes_mag.iter().zip(regressor) {
            let dy = vol[v] - mean_y;
            cov += dy * (r - mean_r);
            var_y += dy * dy;
        }
        if var_y > 1e-24 {
            *slot = (cov / (var_y.sqrt() * var_r.sqrt())).clamp(-1.0, 1.0);
        }
    }
    map
}

/// 2D multi-slice excitation acquisition order within one volume TR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SliceOrder {
    /// Sequential bottom-to-top: `0, 1, 2, ..., nz - 1`.
    Ascending,
    /// Sequential top-to-bottom: `nz - 1, ..., 1, 0`.
    Descending,
    /// Interleaved even-then-odd: `0, 2, 4, ..., 1, 3, 5, ...` (standard clinical fMRI EPI).
    #[default]
    Interleaved,
}

impl SliceOrder {
    /// Return the slice acquisition sequence `order[step] = iz`.
    pub fn sequence(self, nz: usize) -> Vec<usize> {
        match self {
            Self::Ascending => (0..nz).collect(),
            Self::Descending => (0..nz).rev().collect(),
            Self::Interleaved => {
                let mut seq = Vec::with_capacity(nz);
                for iz in (0..nz).step_by(2) {
                    seq.push(iz);
                }
                for iz in (1..nz).step_by(2) {
                    seq.push(iz);
                }
                seq
            }
        }
    }
}

/// Return `true` if `seq` applies non-constant z-gradient encoding across ADC readouts (3D),
/// or `false` for a 2D slice acquisition (even if it uses a z-spoiler after ADC or slice select).
fn sequence_has_kz_encoding(seq: &Sequence) -> bool {
    let mut kz = 0.0_f64;
    let mut kz_min = f64::INFINITY;
    let mut kz_max = f64::NEG_INFINITY;
    let mut saw_adc = false;
    let wave_area = |w: &[(f64, f64)]| -> f64 {
        w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum()
    };
    for blk in &seq.blocks {
        if blk.rf.is_some() {
            kz = 0.0;
        }
        if blk.adc.is_some() {
            kz_min = kz_min.min(kz);
            kz_max = kz_max.max(kz);
            saw_adc = true;
        }
        if let Some(gi) = blk.gradients[2] {
            kz += wave_area(&seq.gradients[gi]) * vlab_primitives::GAMMA_HZ_PER_T;
            if blk.adc.is_some() {
                kz_min = kz_min.min(kz);
                kz_max = kz_max.max(kz);
            }
        }
    }
    saw_adc && (kz_max - kz_min) > 1e-3
}

/// Extract a single 2D slice `iz` (`dims = [nx, ny, 1]`) from a 3D [`ImagePhantom`] for true
/// 2D multi-slice EPI fMRI simulation, preserving all optional per-voxel field/tissue maps.
fn slice_phantom_z(ph: &ImagePhantom, iz: usize) -> ImagePhantom {
    let [nx, ny, nz] = ph.dims;
    let n_xy = nx * ny;
    let lo = iz * n_xy;
    let hi = lo + n_xy;
    let slice_vec = |v: &[f64]| if v.is_empty() { Vec::new() } else { v[lo..hi].to_vec() };
    ImagePhantom {
        dims: [nx, ny, 1],
        fov_m: [ph.fov_m[0], ph.fov_m[1], ph.fov_m[2] / nz as f64],
        tissues: ph.tissues.clone(),
        m0: ph.m0[lo..hi].to_vec(),
        tissue_idx: ph.tissue_idx[lo..hi].to_vec(),
        b0_hz: slice_vec(&ph.b0_hz),
        b0_grad_z_hz_per_m: slice_vec(&ph.b0_grad_z_hz_per_m),
        chi_ppm: slice_vec(&ph.chi_ppm),
        b1_rel: slice_vec(&ph.b1_rel),
        coil_maps: ph.coil_maps.iter().map(|c| c[lo..hi].to_vec()).collect(),
        tx_maps: ph.tx_maps.iter().map(|c| c[lo..hi].to_vec()).collect(),
        diffusion_um2_ms: slice_vec(&ph.diffusion_um2_ms),
        diffusion_tensor_um2_ms: if ph.diffusion_tensor_um2_ms.is_empty() {
            Vec::new()
        } else {
            ph.diffusion_tensor_um2_ms[lo..hi].to_vec()
        },
        spectral_components: ph
            .spectral_components
            .iter()
            .map(|sc| crate::SpectralComponent { m0: sc.m0[lo..hi].to_vec(), ..sc.clone() })
            .collect(),
        compartment_models: ph.compartment_models.clone(),
        compartment_idx: if ph.compartment_idx.is_empty() {
            Vec::new()
        } else {
            ph.compartment_idx[lo..hi].to_vec()
        },
        mc_substrates: ph.mc_substrates.clone(),
        mc_idx: if ph.mc_idx.is_empty() { Vec::new() } else { ph.mc_idx[lo..hi].to_vec() },
        mc_settings: ph.mc_settings.clone(),
        mrs_systems: ph.mrs_systems.clone(),
        mrs_concentrations: if ph.mrs_concentrations.is_empty() {
            Vec::new()
        } else {
            ph.mrs_concentrations[lo..hi].to_vec()
        },
        mrs_settings: ph.mrs_settings,
    }
}

/// Build intra-volume rigid motion sampled across `seq_dur` starting at physical time `t_start`.
fn intra_volume_motion(
    m_times: &[f64],
    m_poses: &[[f64; 6]],
    t_start: f64,
    window_s: f64,
    seq_dur: f64,
    n_knots: usize,
) -> Option<MotionModel> {
    if m_poses.is_empty() {
        return None;
    }
    let mut times_s = Vec::with_capacity(n_knots);
    let mut translations_m = Vec::with_capacity(n_knots);
    let mut rotations_deg = Vec::with_capacity(n_knots);
    for k in 0..n_knots {
        let frac = k as f64 / (n_knots - 1) as f64;
        let t_local = frac * seq_dur;
        let t_phys = t_start + frac * window_s;
        let p = eval_pose(m_times, m_poses, t_phys);
        times_s.push(t_local);
        translations_m.push([p[0], p[1], p[2]]);
        rotations_deg.push([p[3], p[4], p[5]]);
    }
    Some(MotionModel::Rigid {
        times_s,
        translations_m,
        rotations_deg,
        periodic: false,
        pivot_m: [0.0; 3],
    })
}

/// The field of the breathing for a sequence that starts at `start` seconds.
fn breathing_from(physio: &PhysioNoise, start: f64) -> DynamicB0Drift {
    DynamicB0Drift {
        base_hz: physio.resp_b0_hz,
        freq_hz: physio.resp_hz,
        phase_rad: TAU * physio.resp_hz * start,
        ..DynamicB0Drift::default()
    }
}

/// Specification for continuous-time 4D-fMRI with intra-volume rigid motion per EPI readout
/// and 2D multi-slice interleaved spin-history longitudinal magnetization coupling (POSSUM parity).
#[derive(Clone, Debug)]
pub struct ContinuousFmriSpec {
    /// Core 4D-fMRI specification (BOLD, physio, image settings, volume TR, n_volumes).
    pub base: FmriSpec,
    /// Slice excitation order (`Ascending`, `Descending`, or `Interleaved`).
    pub slice_order: SliceOrder,
    /// Nominal slice excitation flip angle in degrees (used for spin-history `cos(alpha)` saturation;
    /// e.g. `70.0`–`90.0`).
    pub flip_angle_deg: f64,
    /// Number of dummy volume TRs simulated before volume 0 to reach steady-state `M_z` (default `5`).
    pub dummy_volumes: usize,
    /// Number of through-plane sub-slices per nominal slice for continuous spin-history tracking
    /// (default `5`).
    pub sub_slices: usize,
    /// Optional dense continuous motion timestamps in seconds (`[0, n_volumes * volume_tr_s]`).
    /// When empty, `base.head_motion_per_vol` is linearly interpolated continuously across volume TRs.
    pub motion_times_s: Vec<f64>,
    /// 6-DOF rigid poses `[tx_m, ty_m, tz_m, rx_deg, ry_deg, rz_deg]` at `motion_times_s`.
    pub motion_poses: Vec<[f64; 6]>,
    /// Number of time knots sampled inside each EPI readout for intra-volume motion (default `16`).
    pub intra_volume_motion_knots: usize,
}

/// Output of [`simulate_4d_fmri_continuous`], extending [`FmriResult`] with per-volume
/// pre-excitation longitudinal spin-history maps `spin_history_mz[vol][voxel]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContinuousFmriResult {
    pub fmri: FmriResult,
    /// Mean pre-excitation longitudinal magnetization `M_z^-(vol, voxel)` (normalized to `1.0`
    /// equilibrium; steady-state stationary value is `(1 - E1) / (1 - E1 cos(alpha))`).
    pub spin_history_mz: Vec<Vec<f64>>,
    /// Slice acquisition order actually used (`order[rank] = iz`).
    pub slice_sequence: Vec<usize>,
}

/// Evaluate piecewise-linear 6-DOF pose `[tx, ty, tz, rx, ry, rz]` at arbitrary time `t_s`.
#[inline]
fn eval_pose(times: &[f64], poses: &[[f64; 6]], t_s: f64) -> [f64; 6] {
    if poses.is_empty() {
        return [0.0; 6];
    }
    if poses.len() == 1 || t_s <= times[0] {
        return poses[0];
    }
    let last = poses.len() - 1;
    if t_s >= times[last] {
        return poses[last];
    }
    let idx = times.partition_point(|&tm| tm <= t_s).saturating_sub(1).min(last - 1);
    let dt = times[idx + 1] - times[idx];
    let w = if dt > 1e-15 { ((t_s - times[idx]) / dt).clamp(0.0, 1.0) } else { 0.0 };
    std::array::from_fn(|k| poses[idx][k] + w * (poses[idx + 1][k] - poses[idx][k]))
}

/// Compute exact multi-slice interleaved spin-history longitudinal magnetization `M_z^-(vol, voxel)`
/// under continuous 3D rigid head motion (`tz`, pitch `rx`, roll `ry`) across `n_volumes` TRs.
///
/// Tracks `sub_slices` physical sub-voxels per slice in anatomical coordinates so through-plane
/// motion moves freshly-excited spins into adjacent slices (causing dark saturation bands) and
/// fresh/relaxed spins into excited slices (causing bright recovery bands), persisting across
/// multiple `T1` cycles even after motion stops.
#[allow(clippy::too_many_arguments)]
pub fn compute_multislice_spin_history(
    phantom: &ImagePhantom,
    volume_tr_s: f64,
    n_volumes: usize,
    slice_order: SliceOrder,
    flip_angle_deg: f64,
    dummy_volumes: usize,
    sub_slices: usize,
    motion_times_s: &[f64],
    motion_poses: &[[f64; 6]],
) -> Result<Vec<Vec<f64>>, Error> {
    phantom.validate()?;
    if !volume_tr_s.is_finite() || volume_tr_s <= 0.0 || n_volumes == 0 {
        return Err(Kind::Usage.error("spin-history requires volume_tr_s > 0 and n_volumes > 0"));
    }
    if !flip_angle_deg.is_finite() || !(0.0..=180.0).contains(&flip_angle_deg) {
        return Err(Kind::Usage.error("flip_angle_deg must lie in [0, 180]"));
    }
    if motion_times_s.len() != motion_poses.len() {
        return Err(Kind::Usage.error("motion_times_s and motion_poses must have equal length"));
    }
    if motion_times_s.windows(2).any(|w| !w[0].is_finite() || !w[1].is_finite() || w[1] < w[0]) {
        return Err(Kind::Usage.error("motion_times_s must be finite and non-decreasing"));
    }
    let [nx, ny, nz] = phantom.dims;
    let n_vox = nx * ny * nz;
    let sub_z = sub_slices.max(1);
    let dz = phantom.fov_m[2] / nz as f64;
    let half_dz = 0.5 * dz;
    let sub_dz = dz / sub_z as f64;
    let inv_sub_dz = 1.0 / sub_dz;
    let z_origin = -0.5 * phantom.fov_m[2];
    let slice_tr = volume_tr_s / nz as f64;
    let order = slice_order.sequence(nz);
    let alpha_rad = flip_angle_deg.to_radians();
    let has_b1 = !phantom.b1_rel.is_empty();

    let n_xy = nx * ny;
    let nz_sub = nz * sub_z;
    let mut mz_state = vec![1.0_f64; n_xy * nz_sub];
    let mut t_last = vec![0.0_f64; n_xy * nz_sub];
    let mut sub_inv_t1 = vec![1.0 / 1.5; n_xy * nz_sub];
    let mut sub_cos_alpha = vec![alpha_rad.cos(); n_xy * nz_sub];
    let mut sub_pos_z = vec![0.0_f64; nz_sub];
    for iz in 0..nz {
        let z0 = z_origin + iz as f64 * dz;
        for s in 0..sub_z {
            sub_pos_z[iz * sub_z + s] = z0 + (s as f64 + 0.5) * sub_dz;
        }
    }
    let slice_centers: Vec<f64> = (0..nz).map(|iz| z_origin + (iz as f64 + 0.5) * dz).collect();
    let xy_pos: Vec<[f64; 2]> = (0..n_xy)
        .map(|xy| {
            let ix = xy % nx;
            let iy = xy / nx;
            let c = phantom.voxel_center_m(ix, iy, 0);
            [c[0], c[1]]
        })
        .collect();
    for iz in 0..nz {
        for xy in 0..n_xy {
            let v = iz * n_xy + xy;
            let inv_t1 = 1.0 / phantom.tissues[phantom.tissue_idx[v]].t1.max(1e-4);
            let ca = (alpha_rad * if has_b1 { phantom.b1_rel[v] } else { 1.0 }).cos();
            let base = xy * nz_sub + iz * sub_z;
            for s in 0..sub_z {
                sub_inv_t1[base + s] = inv_t1;
                sub_cos_alpha[base + s] = ca;
            }
        }
    }

    let total_vols = dummy_volumes + n_volumes;
    let mut out_mz = Vec::with_capacity(n_volumes);
    let use_par = n_xy >= 1024;

    for v_abs in 0..total_vols {
        let is_recorded = v_abs >= dummy_volumes;
        let t_vol_phys =
            if is_recorded { (v_abs - dummy_volumes) as f64 * volume_tr_s } else { 0.0 };
        let t_vol_sim = v_abs as f64 * volume_tr_s;
        let mut vol_mz = if is_recorded { vec![1.0_f64; n_vox] } else { Vec::new() };

        for (rank, &iz_slice) in order.iter().enumerate() {
            let t_sim = t_vol_sim + rank as f64 * slice_tr;
            let t_phys = if is_recorded { t_vol_phys + rank as f64 * slice_tr } else { 0.0 };
            let pose = eval_pose(motion_times_s, motion_poses, t_phys);
            let z_target = slice_centers[iz_slice];
            // Precompute row 2 of Rz * Ry * Rx once per slice instead of per sub-voxel!
            let (sx, cx) = pose[3].to_radians().sin_cos();
            let (sy, cy) = pose[4].to_radians().sin_cos();
            let r20 = -sy;
            let r21 = cy * sx;
            let r22 = cy * cx;
            let tz = pose[2];

            // Compute exact sub-slice index range [ks_lo, ks_hi) directly in O(1) when r22 > 0.1
            // (eliminates 10-50x wasted loop iterations over unexcited slices!).
            let update_col = |xy: usize, mz_col: &mut [f64], tl_col: &mut [f64]| -> f64 {
                let [px, py] = xy_pos[xy];
                let z_bias = r20 * px + r21 * py + tz;
                let (ks_lo, ks_hi) = if r22 > 0.1 {
                    let z_a_lo = (z_target - half_dz - z_bias) / r22;
                    let z_a_hi = (z_target + half_dz - z_bias) / r22;
                    let lo = ((z_a_lo - z_origin) * inv_sub_dz).floor().max(0.0) as usize;
                    let hi = (((z_a_hi - z_origin) * inv_sub_dz).ceil().max(0.0) as usize + 1)
                        .min(nz_sub);
                    (lo.min(nz_sub), hi)
                } else {
                    (0, nz_sub)
                };
                let col_off = xy * nz_sub;
                let mut sum_mz = 0.0_f64;
                let mut sum_w = 0.0_f64;
                for ks in ks_lo..ks_hi {
                    let z_scan = z_bias + r22 * sub_pos_z[ks];
                    if (z_scan - z_target).abs() <= half_dz {
                        let dt = (t_sim - tl_col[ks]).max(0.0);
                        let e1 = (-dt * sub_inv_t1[col_off + ks]).exp();
                        let mz_pre = 1.0 - (1.0 - mz_col[ks]) * e1;
                        sum_mz += mz_pre;
                        sum_w += 1.0;
                        mz_col[ks] = mz_pre * sub_cos_alpha[col_off + ks];
                        tl_col[ks] = t_sim;
                    }
                }
                if sum_w > 0.0 { sum_mz / sum_w } else { 1.0 }
            };

            if is_recorded {
                let slice_dst = &mut vol_mz[iz_slice * n_xy..(iz_slice + 1) * n_xy];
                if use_par {
                    mz_state
                        .par_chunks_mut(nz_sub)
                        .zip(t_last.par_chunks_mut(nz_sub))
                        .zip(slice_dst.par_iter_mut())
                        .enumerate()
                        .for_each(|(xy, ((mz_col, tl_col), dst))| {
                            *dst = update_col(xy, mz_col, tl_col);
                        });
                } else {
                    for (xy, dst) in slice_dst.iter_mut().enumerate() {
                        let off = xy * nz_sub;
                        *dst = update_col(
                            xy,
                            &mut mz_state[off..off + nz_sub],
                            &mut t_last[off..off + nz_sub],
                        );
                    }
                }
            } else if use_par {
                mz_state
                    .par_chunks_mut(nz_sub)
                    .zip(t_last.par_chunks_mut(nz_sub))
                    .enumerate()
                    .for_each(|(xy, (mz_col, tl_col))| {
                        let _ = update_col(xy, mz_col, tl_col);
                    });
            } else {
                for xy in 0..n_xy {
                    let off = xy * nz_sub;
                    let _ = update_col(
                        xy,
                        &mut mz_state[off..off + nz_sub],
                        &mut t_last[off..off + nz_sub],
                    );
                }
            }
        }
        if is_recorded {
            out_mz.push(vol_mz);
        }
    }

    Ok(out_mz)
}

/// Simulate continuous-time 4D-fMRI with:
/// 1. Continuous intra-volume rigid head motion sampled across each volume's EPI readout window,
/// 2. Exact 2D multi-slice interleaved spin-history longitudinal coupling (`M_z^-` persistence
///    across slices and `T1` recovery cycles under through-plane motion), and
/// 3. Balloon-Windkessel BOLD `delta R2*(t)` + slice-timed cardiac/respiratory physiological noise.
pub fn simulate_4d_fmri_continuous(
    seq: &Sequence,
    base_phantom: &ImagePhantom,
    spec: &ContinuousFmriSpec,
) -> Result<ContinuousFmriResult, Error> {
    base_phantom.validate()?;
    let b = &spec.base;
    let n_vox = base_phantom.voxel_count();
    if b.n_volumes < 2 || b.stimulus.len() != b.n_volumes {
        return Err(Kind::Usage.error("4D-fMRI requires n_volumes >= 2 matching stimulus length"));
    }
    if b.activation_map.len() != n_vox {
        return Err(Kind::Usage.error("activation_map length must match phantom voxel_count"));
    }
    if !b.te_s.is_finite() || b.te_s <= 0.0 {
        return Err(Kind::Usage.error("4D-fMRI te_s must be finite and > 0"));
    }
    if !b.activation_map.iter().all(|a| a.is_finite()) {
        return Err(Kind::Usage.error("activation_map must be finite"));
    }
    b.physio.validate()?;
    if !spec.motion_times_s.is_empty() && spec.motion_times_s.len() != spec.motion_poses.len() {
        return Err(Kind::Usage.error("motion_times_s and motion_poses must have equal length"));
    }

    // Build continuous motion trajectory either from explicit knots or from head_motion_per_vol.
    let (m_times, m_poses): (Vec<f64>, Vec<[f64; 6]>) = if !spec.motion_times_s.is_empty() {
        (spec.motion_times_s.clone(), spec.motion_poses.clone())
    } else if !b.head_motion_per_vol.is_empty() {
        if b.head_motion_per_vol.len() != b.n_volumes {
            return Err(Kind::Usage.error("head_motion_per_vol length must match n_volumes"));
        }
        (
            (0..b.n_volumes).map(|v| v as f64 * b.volume_tr_s).collect(),
            b.head_motion_per_vol.clone(),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let (bold_regressor, delta_r2star_per_vol) =
        integrate_balloon_windkessel(&b.stimulus, b.volume_tr_s, b.balloon)?;

    let spin_history_mz = compute_multislice_spin_history(
        base_phantom,
        b.volume_tr_s,
        b.n_volumes,
        spec.slice_order,
        spec.flip_angle_deg,
        spec.dummy_volumes,
        spec.sub_slices,
        &m_times,
        &m_poses,
    )?;

    // Stationary reference steady-state M_z per voxel (used to express spin-history as a clean
    // multiplicative modulation `M_z^-(vol, v) / M_z_ss(v)` relative to equilibrium imaging).
    let alpha_rad = spec.flip_angle_deg.to_radians();
    let has_b1 = !base_phantom.b1_rel.is_empty();
    let mz_ss: Vec<f64> = (0..n_vox)
        .map(|v| {
            let t1 = base_phantom.tissues[base_phantom.tissue_idx[v]].t1.max(1e-4);
            let e1 = (-b.volume_tr_s / t1).exp();
            let eff_a = alpha_rad * if has_b1 { base_phantom.b1_rel[v] } else { 1.0 };
            let denom = (1.0 - e1 * eff_a.cos()).max(1e-6);
            ((1.0 - e1) / denom).max(1e-6)
        })
        .collect();

    let [nx, ny, nz] = base_phantom.dims;
    let n_xy = nx * ny;
    let slice_sequence = spec.slice_order.sequence(nz);
    let mut slice_rank = vec![0usize; nz];
    for (rank, &iz) in slice_sequence.iter().enumerate() {
        slice_rank[iz] = rank;
    }
    let slice_tr = b.volume_tr_s / nz as f64;
    let seq_dur: f64 = seq.blocks.iter().map(|blk| blk.duration).sum::<f64>().max(1e-4);
    let n_knots = spec.intra_volume_motion_knots.max(2);
    let is_2d_multislice = nz > 1 && !sequence_has_kz_encoding(seq);

    let slices: Vec<ImagePhantom> = if is_2d_multislice && b.physio.thermal_noise_std > 0.0 {
        (0..nz).map(|iz| slice_phantom_z(base_phantom, iz)).collect()
    } else {
        Vec::new()
    };
    let at_rest = if is_2d_multislice { &slices[..] } else { std::slice::from_ref(base_phantom) };
    let sigma = noise_at_rest(seq, at_rest, &b.image_settings, &b.physio)?;

    let volumes_mag: Vec<Vec<f64>> = (0..b.n_volumes)
        .into_par_iter()
        .map(|vol| -> Result<Vec<f64>, Error> {
            let t_vol = vol as f64 * b.volume_tr_s;
            let dr2 = delta_r2star_per_vol[vol];
            let mut ph = base_phantom.clone();

            // Slice-timed cardiac + spin-history + BOLD amplitude modulation; respiratory B0 now
            // evolves continuously during every slice's readout (including long EPI > 50 ms) at
            // each slice's exact acquisition phase.
            let has_resp = b.physio.breathes();
            for (iz, &rank) in slice_rank.iter().enumerate() {
                let t_slice = t_vol + rank as f64 * slice_tr;
                let card_mod = b.physio.heartbeat(t_slice);
                let base_off = iz * n_xy;
                for local in 0..n_xy {
                    let i = base_off + local;
                    if ph.m0[i] <= 0.0 {
                        continue;
                    }
                    let act = b.activation_map[i];
                    let bold_gain = (-b.te_s * dr2 * act).exp();
                    let sh_ratio = spin_history_mz[vol][i] / mz_ss[i];
                    ph.m0[i] *= bold_gain * card_mod * sh_ratio;
                }
            }

            let mut set = b.image_settings.clone();
            set.include_kspace = false;
            let dummy_offset = set.dummies as f64 * seq_dur;
            if let Some(sigma) = sigma {
                set.noise_sigma = sigma;
                set.noise_seed = Some(volume_seed(&set, vol));
            }

            if is_2d_multislice {
                // True 2D multi-slice acquisition: simulate each slice independently at its own
                // slice-timed respiratory B0 phase and intra-volume rigid motion window.
                let mut vol_mag = vec![0.0_f64; n_vox];
                for (iz, &rank) in slice_rank.iter().enumerate() {
                    let t_slice = t_vol + rank as f64 * slice_tr;
                    let ph_slice = slice_phantom_z(&ph, iz);
                    let mut set_s = set.clone();
                    if let Some(seed) = &mut set_s.noise_seed {
                        *seed = seed.wrapping_add((iz as u64 + 1) * 0xBF58_476D);
                    }
                    if has_resp {
                        let breath = breathing_from(&b.physio, t_slice - dummy_offset);
                        set_s.b0_drift =
                            DynamicB0Drift::sum(set_s.b0_drift.take().into_iter().chain([breath]));
                    }
                    if let Some(m) = intra_volume_motion(
                        &m_times,
                        &m_poses,
                        t_slice,
                        slice_tr.min(seq_dur.max(0.5 * slice_tr)),
                        seq_dur,
                        n_knots,
                    ) {
                        set_s.motion = Some(m);
                    }
                    let sim = simulate_image(seq, &ph_slice, &set_s)?;
                    let mag = sim.magnitude.ok_or_else(no_image)?;
                    vol_mag[iz * n_xy..(iz + 1) * n_xy].copy_from_slice(&mag);
                }
                return Ok(vol_mag);
            }

            if has_resp {
                let breath = if nz == 1 {
                    breathing_from(&b.physio, t_vol - dummy_offset)
                } else {
                    let phases_rad: Vec<f64> = slice_rank
                        .iter()
                        .map(|&rank| {
                            let t_slice = t_vol + rank as f64 * slice_tr - dummy_offset;
                            TAU * b.physio.resp_hz * t_slice
                        })
                        .collect();
                    DynamicB0Drift {
                        base_hz: b.physio.resp_b0_hz,
                        freq_hz: b.physio.resp_hz,
                        phase_rad: 0.0,
                        slice_phase: Some(SlicePhase {
                            z_origin_m: -0.5 * base_phantom.fov_m[2],
                            dz_m: base_phantom.fov_m[2] / nz as f64,
                            phases_rad,
                        }),
                        ..DynamicB0Drift::default()
                    }
                };
                set.b0_drift = DynamicB0Drift::sum(set.b0_drift.take().into_iter().chain([breath]));
            }
            if let Some(m) = intra_volume_motion(
                &m_times,
                &m_poses,
                t_vol,
                b.volume_tr_s.min(seq_dur.max(0.5 * b.volume_tr_s)),
                seq_dur,
                n_knots,
            ) {
                set.motion = Some(m);
            }

            let sim = simulate_image(seq, &ph, &set)?;
            sim.magnitude.ok_or_else(no_image)
        })
        .collect::<Result<_, _>>()?;

    let correlation_map = correlate(&volumes_mag, &bold_regressor, n_vox);

    Ok(ContinuousFmriResult {
        fmri: FmriResult {
            dims: base_phantom.dims,
            n_volumes: b.n_volumes,
            volume_tr_s: b.volume_tr_s,
            delta_r2star_per_vol,
            bold_regressor,
            volumes_mag,
            correlation_map,
        },
        spin_history_mz,
        slice_sequence,
    })
}
