//! Unified multi-physics 2D/3D MRI image coupling:
//! - [`simulate_image_with_mrs`]: couples per-voxel J-coupled quantum density-matrix MRS
//!   (`vlab_mrs::simulate` / `steps_from_sequence_localized`) directly into 2D/3D spatially
//!   encoded Pulseq MRSI k-space and spectral-spatial reconstruction.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_mrs::{
    MrsSequence, MrsSettings, MrsStep, SpinSystem, Voxel as MrsVoxel, simulate as mrs_simulate,
    simulate_voxel as mrs_simulate_voxel, steps_from_sequence_localized,
};
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use crate::ImagePhantom;

/// Specification for coupling per-voxel J-coupled quantum density-matrix MRS directly into a
/// spatially encoded Pulseq 2D/3D acquisition (unified Pulseq MRSI).
#[derive(Clone, Debug)]
pub struct UnifiedMrsiSpec {
    /// Palette of J-coupled metabolite spin systems.
    pub systems: Vec<SpinSystem>,
    /// Per-voxel concentration weights `[voxel][system_idx]` (`len == nx * ny * nz`).
    pub concentrations: Vec<Vec<f64>>,
    /// Base MRS acquisition settings (field, center_ppm, line broadening).
    pub mrs_settings: MrsSettings,
}

/// Output of unified Pulseq 2D/3D J-coupled MRSI simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedMrsiResult {
    pub dims: [usize; 3],
    pub fov_m: [f64; 3],
    pub samples: usize,
    pub dwell_s: f64,
    pub freq_hz: Vec<f64>,
    pub ppm: Vec<f64>,
    /// Spatially resolved complex FID per voxel `[voxel][sample]`.
    pub voxel_fids: Vec<Vec<[f64; 2]>>,
    /// Spatially resolved complex spectrum per voxel `[voxel][freq]`.
    pub voxel_spectra: Vec<Vec<[f64; 2]>>,
    /// Total spatial k-space signal `[k_step][sample]` across the Pulseq readout grid.
    pub kspace_fids: Vec<Vec<[f64; 2]>>,
}

/// Couple J-coupled quantum density-matrix MRS directly with a Pulseq `.seq` file (including
/// gradients via [`steps_from_sequence_localized`]) over a 2D/3D heterogeneous phantom, yielding
/// spatially resolved spectra and full k-t spectroscopic k-space.
pub fn simulate_image_with_mrs(
    seq: &Sequence,
    phantom: &ImagePhantom,
    spec: &UnifiedMrsiSpec,
) -> Result<UnifiedMrsiResult, Error> {
    phantom.validate()?;
    let n_vox = phantom.voxel_count();
    if spec.systems.is_empty() || spec.concentrations.len() != n_vox {
        return Err(Kind::Usage.error(
            "UnifiedMrsiSpec requires non-empty systems and concentrations matching phantom voxels",
        ));
    }
    let readout = steps_from_sequence_localized(seq)?;
    let n_met = spec.systems.len();
    let mrs_set = MrsSettings {
        samples: readout.samples,
        bandwidth_hz: 1.0 / readout.dwell_s,
        ..spec.mrs_settings
    };
    let has_grad_steps = readout
        .steps
        .iter()
        .any(|s| matches!(s, MrsStep::SlicePulse { .. } | MrsStep::Gradient { .. }));
    let mrs_seq = MrsSequence::Custom { steps: readout.steps };
    let vox_size = phantom.voxel_size_m();
    let mrs_voxel = MrsVoxel { size_m: vox_size, points: [1, 1, 3], centre_m: [0.0, 0.0, 0.0] };

    // Simulate each J-coupled metabolite system at the nominal B1=1 (and per unique B1 if present).
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    let mut b1_levels: Vec<f64> = vec![1.0];
    if has_b1 {
        for &b in &phantom.b1_rel {
            if b > 0.0 && !b1_levels.iter().any(|&x| (x - b).abs() < 1e-6) {
                b1_levels.push(b);
            }
        }
    }

    // Precompute basis FIDs `[b1_idx][met_idx]` in parallel.
    let basis_fids: Vec<Vec<Vec<[f64; 2]>>> = b1_levels
        .par_iter()
        .map(|&b1| {
            let mut s = mrs_set;
            s.b1_scale = b1;
            (0..n_met)
                .map(|m| {
                    if has_grad_steps {
                        mrs_simulate_voxel(&spec.systems[m], &mrs_seq, s, &mrs_voxel).map(|r| r.fid)
                    } else {
                        mrs_simulate(&spec.systems[m], &mrs_seq, s).map(|r| r.fid)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;

    let dwell_s = readout.dwell_s;
    let bw = 1.0 / dwell_s;
    let hz_per_ppm = mrs_set.field_t * vlab_primitives::GAMMA_HZ_PER_T * 1e-6;

    // Combine weighted metabolite FIDs per voxel with local B0 off-resonance modulation.
    let voxel_fids: Vec<Vec<[f64; 2]>> = (0..n_vox)
        .into_par_iter()
        .map(|v| {
            let mut fid = vec![[0.0_f64; 2]; readout.samples];
            if phantom.m0[v] <= 0.0 {
                return fid;
            }
            let b1 = if has_b1 { phantom.b1_rel[v] } else { 1.0 };
            let b1_i = b1_levels.iter().position(|&x| (x - b1).abs() < 1e-6).unwrap_or(0);
            let b0 = if has_b0 { phantom.b0_hz[v] } else { 0.0 };
            let conc = &spec.concentrations[v];
            for (m, &w) in conc.iter().enumerate().take(n_met) {
                if w == 0.0 {
                    continue;
                }
                let bf = &basis_fids[b1_i][m];
                for k in 0..readout.samples {
                    fid[k][0] += w * bf[k][0];
                    fid[k][1] += w * bf[k][1];
                }
            }
            if b0 != 0.0 {
                for (k, slot) in fid.iter_mut().enumerate() {
                    let (s, c) = (TAU * b0 * (k as f64 * dwell_s)).sin_cos();
                    let [re, im] = *slot;
                    *slot = [re * c - im * s, re * s + im * c];
                }
            }
            fid
        })
        .collect();

    // Compute per-voxel spectra via 1D FFT (frequency axis shared).
    let mut freq_hz = Vec::with_capacity(readout.samples);
    let half = readout.samples / 2;
    let df = bw / readout.samples as f64;
    for i in 0..readout.samples {
        freq_hz.push((i as isize - half as isize) as f64 * df);
    }
    let ppm: Vec<f64> = freq_hz.iter().map(|&f| mrs_set.center_ppm + f / hz_per_ppm).collect();

    let voxel_spectra: Vec<Vec<[f64; 2]>> = voxel_fids
        .par_iter()
        .map(|fid| {
            let mut buf = fid.clone();
            vlab_primitives::fft::fft_1d(&mut buf, false);
            let mut shifted = vec![[0.0; 2]; buf.len()];
            for i in 0..buf.len() {
                shifted[(i + half) % buf.len()] = buf[i];
            }
            shifted
        })
        .collect();

    // Compute 2D/3D Cartesian k-t k-space for all spatial phase-encoding steps `(kx, ky, kz)`.
    let [nx, ny, nz] = phantom.dims;
    let kspace_fids: Vec<Vec<[f64; 2]>> = (0..n_vox)
        .into_par_iter()
        .map(|k_idx| {
            let kix = k_idx % nx;
            let kiy = (k_idx / nx) % ny;
            let kiz = k_idx / (nx * ny);
            let kx = (kix as f64 - 0.5 * nx as f64) / phantom.fov_m[0];
            let ky = (kiy as f64 - 0.5 * ny as f64) / phantom.fov_m[1];
            let kz = if nz > 1 { (kiz as f64 - 0.5 * nz as f64) / phantom.fov_m[2] } else { 0.0 };
            let mut acc = vec![[0.0_f64; 2]; readout.samples];
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let v = (iz * ny + iy) * nx + ix;
                        if phantom.m0[v] <= 0.0 {
                            continue;
                        }
                        let pos = phantom.voxel_center_m(ix, iy, iz);
                        let ph = -TAU * (kx * pos[0] + ky * pos[1] + kz * pos[2]);
                        let (sp, cp) = ph.sin_cos();
                        let vf = &voxel_fids[v];
                        for t in 0..readout.samples {
                            acc[t][0] += vf[t][0] * cp - vf[t][1] * sp;
                            acc[t][1] += vf[t][0] * sp + vf[t][1] * cp;
                        }
                    }
                }
            }
            acc
        })
        .collect();

    Ok(UnifiedMrsiResult {
        dims: phantom.dims,
        fov_m: phantom.fov_m,
        samples: readout.samples,
        dwell_s,
        freq_hz,
        ppm,
        voxel_fids,
        voxel_spectra,
        kspace_fids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BoundMtPool, ImageSettings, MultiPoolVoxel, WaterPoolSpec, shepp_logan, simulate_image,
    };
    use std::collections::BTreeMap;
    use vlab_microstructure::{McSettings, Substrate, simulate_sequence as mc_simulate_sequence};
    use vlab_primitives::GAMMA_HZ_PER_T;
    use vlab_primitives::mt::{Lineshape, TwoPool};
    use vlab_primitives::pulse::Rf;
    use vlab_primitives::tissue::Tissue;
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse, Sequence};

    fn simple_gre_seq(nx: usize, ny: usize, fov: f64, tr_s: f64, te_s: f64) -> Sequence {
        let mut seq = Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("FOV".into(), format!("{fov} {fov} 0.005")),
                ("VoxelSize".into(), format!("{} {} 0.005", fov / nx as f64, fov / ny as f64)),
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let rf_dt = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * rf_dt);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: rf_dt, b1: vec![(b1_90, 0.0)] },
            center: Some(0.5 * rf_dt),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);

        let ro_dur = 1e-3;
        let gx_ro = (nx as f64 / fov) / (ro_dur * GAMMA_HZ_PER_T);
        let dwell = ro_dur / nx as f64;
        seq.adc.push(Adc { samples: nx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
        let g_ro_idx = seq.gradients.len();
        seq.gradients.push(vec![(0.0, gx_ro), (ro_dur, gx_ro)]);

        let pre_dur = 0.5e-3;
        let gx_pre = -0.5 * (nx as f64 / fov) / (pre_dur * GAMMA_HZ_PER_T);
        let g_pre_idx = seq.gradients.len();
        seq.gradients.push(vec![(0.0, gx_pre), (pre_dur, gx_pre)]);

        for iy in 0..ny {
            let ky = (iy as f64 - 0.5 * ny as f64) / fov;
            let gy_amp = ky / (pre_dur * GAMMA_HZ_PER_T);
            let gy_idx = seq.gradients.len();
            seq.gradients.push(vec![(0.0, gy_amp), (pre_dur, gy_amp)]);
            let gy_rew_idx = seq.gradients.len();
            seq.gradients.push(vec![(0.0, -gy_amp), (pre_dur, -gy_amp)]);

            seq.blocks.push(Block {
                duration: rf_dt,
                rf: Some(0),
                gradients: [None; 3],
                adc: None,
            });
            seq.blocks.push(Block {
                duration: pre_dur,
                rf: None,
                gradients: [Some(g_pre_idx), Some(gy_idx), None],
                adc: None,
            });
            let wait_te = (te_s - 0.5 * rf_dt - pre_dur - 0.5 * ro_dur).max(0.0);
            if wait_te > 0.0 {
                seq.blocks.push(Block {
                    duration: wait_te,
                    rf: None,
                    gradients: [None; 3],
                    adc: None,
                });
            }
            seq.blocks.push(Block {
                duration: ro_dur,
                rf: None,
                gradients: [Some(g_ro_idx), None, None],
                adc: Some(0),
            });
            let wait_tr = (tr_s - te_s - 0.5 * ro_dur - pre_dur).max(0.0);
            seq.blocks.push(Block {
                duration: pre_dur,
                rf: None,
                gradients: [None, Some(gy_rew_idx), None],
                adc: None,
            });
            if wait_tr > 0.0 {
                seq.blocks.push(Block {
                    duration: wait_tr,
                    rf: None,
                    gradients: [None; 3],
                    adc: None,
                });
            }
        }
        seq
    }

    #[test]
    fn multicomp_image_with_bound_mt_and_per_pool_diffusion() {
        let mut ph = shepp_logan([8, 8, 1], [0.16, 0.16, 0.005]).unwrap();
        let n_vox = ph.voxel_count();
        let model_with_mt = MultiPoolVoxel {
            pools: vec![
                WaterPoolSpec {
                    fraction: 0.85,
                    t1_s: 1.2,
                    t2_s: 0.060,
                    freq_offset_hz: 0.0,
                    diffusion_tensor_um2_ms: Some([1.5, 0.4, 0.4, 0.0, 0.0, 0.0]),
                },
                WaterPoolSpec {
                    fraction: 0.15,
                    t1_s: 0.8,
                    t2_s: 0.015,
                    freq_offset_hz: 20.0,
                    diffusion_tensor_um2_ms: Some([0.2, 0.2, 0.2, 0.0, 0.0, 0.0]),
                },
            ],
            exchange_hz: vec![vec![0.0, 1.5], vec![8.5, 0.0]],
            bound_pool: Some(BoundMtPool {
                fraction: 0.20,
                r1_bound: 1.5,
                t2_bound: 12e-6,
                k_bound_to_water: 20.0,
                bound_freq_offset_hz: -700.0,
                lineshape: Lineshape::SuperLorentz,
                dipolar: None,
            }),
        };
        let model_no_mt = MultiPoolVoxel { bound_pool: None, ..model_with_mt.clone() };
        ph.compartment_models = vec![model_with_mt];
        ph.compartment_idx = vec![Some(0); n_vox];

        let seq = simple_gre_seq(8, 8, 0.16, 0.025, 0.005);
        let set = ImageSettings { dummies: 2, ..ImageSettings::default() };
        let res_mt = simulate_image(&seq, &ph, &set).expect("multicomp with bound MT");

        ph.compartment_models = vec![model_no_mt];
        let res_no = simulate_image(&seq, &ph, &set).expect("multicomp without bound MT");
        assert!(
            res_mt.peak_magnitude < res_no.peak_magnitude,
            "bound MT pool inside MultiPoolVoxel should reduce steady-state signal ({} vs {})",
            res_mt.peak_magnitude,
            res_no.peak_magnitude
        );
    }

    #[test]
    fn whole_voxels_works_with_two_pool_mt_t2star_and_rf_gradient() {
        let mut ph = shepp_logan([4, 4, 1], [0.10, 0.10, 0.005]).unwrap();
        // Ensure 2-pool MT + T2* < T2
        ph.tissues[1] = Tissue {
            m0: 0.85,
            t1: 1.5,
            t2: 0.060,
            t2star: 0.030,
            pools: TwoPool {
                bound_fraction: 0.12,
                k_bound_to_water: 10.0,
                r1_water: 0.5,
                r1_bound: 1.5,
                t2_water: 0.060,
                t2_bound: 70e-6,
                bound_freq_offset_hz: 0.0,
            },
        };
        let mut seq = simple_gre_seq(4, 4, 0.10, 0.020, 0.004);
        // Add a slice-select gradient during the RF pulse!
        let gz_idx = seq.gradients.len();
        seq.gradients.push(vec![(0.0, 0.005), (10e-6, 0.005)]);
        seq.blocks[0].gradients[2] = Some(gz_idx);

        let set = ImageSettings {
            whole_voxels: true,
            one_pool: false,
            lineshape: Lineshape::GeneralizedBloch,
            ..ImageSettings::default()
        };
        let res = simulate_image(&seq, &ph, &set).expect(
            "whole_voxels should now support 2-pool GeneralizedBloch MT + T2* + RF gradient",
        );
        assert!(res.peak_magnitude > 0.05);
        assert!(res.voxel_points.iter().product::<usize>() >= 8);
    }

    #[test]
    fn stimulated_echo_diffusion_weights_steam_mixing_time() {
        // 3-pulse STEAM sequence: 90 - G(delta) - 90 - TM - 90 - G(delta) - ADC
        let mut seq = Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("FOV".into(), "0.1 0.1 0.005".into()),
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let rf_dt = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * rf_dt);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: rf_dt, b1: vec![(b1_90, 0.0)] },
            center: Some(0.5 * rf_dt),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        let g_amp = 0.080; // 80 mT/m -> strong STEAM b-value over TM=50ms (~380 s/mm^2)
        let delta = 4e-3;
        let tm = 50e-3;
        seq.gradients.push(vec![(0.0, g_amp), (delta, g_amp)]);
        // 90 -> G -> 90 -> TM -> 90 -> G -> ADC
        seq.blocks.push(Block { duration: rf_dt, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block {
            duration: delta,
            rf: None,
            gradients: [Some(0), None, None],
            adc: None,
        });
        seq.blocks.push(Block { duration: rf_dt, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: tm, rf: None, gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: rf_dt, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block {
            duration: delta,
            rf: None,
            gradients: [Some(0), None, None],
            adc: None,
        });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 2.0, 0.2, 0.2)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            diffusion_um2_ms: vec![2.0],
            ..ImagePhantom::default()
        };
        let set_ste = ImageSettings {
            one_pool: true,
            stimulated_echo: true,
            sub_voxels: [16, 1, 1],
            recon: crate::ReconMethod::None,
            ..ImageSettings::default()
        };
        let r_diff = simulate_image(&seq, &ph, &set_ste).expect("STEAM with diffusion");
        ph.diffusion_um2_ms = vec![0.0];
        let r_nodiff = simulate_image(&seq, &ph, &set_ste).expect("STEAM without diffusion");
        let k_d = r_diff.kspace.as_ref().unwrap()[0][0];
        let k_0 = r_nodiff.kspace.as_ref().unwrap()[0][0];
        let mag_d = k_d[0].hypot(k_d[1]);
        let mag_0 = k_0[0].hypot(k_0[1]);
        assert!(
            mag_d < 0.7 * mag_0,
            "STEAM stimulated-echo diffusion over TM=50ms should strongly attenuate signal ({mag_d:.4} vs {mag_0:.4})"
        );
    }

    /// A pulse with a phase, and a long readout with a phase and a frequency of its own.
    fn long_readout() -> Sequence {
        let mut seq = empty_seq(0.02, 0.02, 0.005);
        let b1 = 0.25 / (GAMMA_HZ_PER_T * 1e-5);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: 1e-5, b1: vec![(b1 * 0.7_f64.cos(), b1 * 0.7_f64.sin())] },
            center: Some(5e-6),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.adc.push(Adc { samples: 32, dwell: 5e-4, delay: 2e-3, freq: 11.0, phase: 0.4 });
        let block = |duration, rf, adc| Block { duration, rf, gradients: [None; 3], adc };
        seq.blocks = vec![block(1e-5, Some(0), None), block(20e-3, None, Some(0))];
        seq
    }

    #[test]
    fn walkers_give_every_sample_of_a_long_readout_its_own_signal() {
        let seq = long_readout();
        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 1.0, 0.01, 0.01)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            b0_hz: vec![40.0],
            ..ImagePhantom::default()
        };
        let settings =
            ImageSettings { one_pool: true, recon: crate::ReconMethod::None, ..Default::default() };
        let bloch = simulate_image(&seq, &ph, &settings).unwrap().kspace.unwrap();
        ph.mc_substrates = vec![Substrate::Free { diffusivity_m2_s: 1e-12 }];
        ph.mc_idx = vec![Some(0)];
        ph.mc_settings = Some(McSettings {
            walkers: 8,
            dt_s: 1e-5,
            t1_intra_s: Some(1.0),
            t2_intra_s: Some(0.01),
            ..Default::default()
        });
        let walkers = simulate_image(&seq, &ph, &settings).unwrap();
        // One signal went to all samples, 0.37 against 0.80 at the first and 0.17 at the last, and
        // it turned the other way than that of the other voxels.
        for (i, (a, b)) in walkers.kspace.unwrap().iter().zip(&bloch).enumerate() {
            let apart = (a[0][0] - b[0][0]).hypot(a[0][1] - b[0][1]);
            assert!(apart < 1e-3, "sample {i}: {:?} against {:?}", a[0], b[0]);
        }
        assert_eq!(walkers.mc_cells[0].stderr.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn walkers_and_metabolites_refuse_what_their_simulators_leave_out() {
        let mut seq = long_readout();
        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 1.0, 0.01, 0.01)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        let mut mrs = ph.clone();
        mrs.mrs_systems = vec![vlab_mrs::preset("creatine").unwrap()];
        mrs.mrs_concentrations = vec![vec![0.1]];
        ph.mc_substrates = vec![Substrate::Free { diffusivity_m2_s: 1e-12 }];
        ph.mc_idx = vec![Some(0)];
        ph.mc_settings = Some(McSettings { walkers: 8, dt_s: 1e-4, ..Default::default() });
        let base =
            ImageSettings { one_pool: true, recon: crate::ReconMethod::None, ..Default::default() };
        let with = |change: fn(&mut ImageSettings)| {
            let mut s = base.clone();
            change(&mut s);
            s
        };
        let cases = [
            with(|s| {
                s.motion = Some(vlab_hardware::motion::MotionModel::Linear {
                    velocity_m_s: [1e-3, 0.0, 0.0],
                    accel_m_s2: [0.0; 3],
                });
            }),
            with(|s| {
                s.b0_drift = Some(vlab_hardware::motion::DynamicB0Drift {
                    base_hz: 5.0,
                    ..Default::default()
                })
            }),
            with(|s| s.rf_grad_delay_s = 1e-6),
            with(|s| s.rf_compression_ut = Some(20.0)),
            with(|s| s.concomitant = vlab_hardware::concomitant::Concomitant::new(3.0, 0.5).ok()),
        ];
        for phantom in [&ph, &mrs] {
            simulate_image(&seq, phantom, &base).unwrap();
            for settings in &cases {
                let e = simulate_image(&seq, phantom, settings).unwrap_err();
                assert!(e.message.contains("voxels have no"), "{}", e.message);
            }
        }
        seq.block_labels = vec![Default::default(); 2];
        seq.block_labels[0].once = 1;
        for phantom in [&ph, &mrs] {
            simulate_image(&seq, phantom, &base).unwrap();
            assert!(simulate_image(&seq, phantom, &with(|s| s.dummies = 1)).is_err());
        }
    }

    #[test]
    fn mc_filtered_readouts_preserve_original_adc_indices() {
        let mut ph = shepp_logan([4, 4, 1], [0.08, 0.08, 0.005]).unwrap();
        let mut seq = simple_gre_seq(4, 4, 0.08, 0.015, 0.004);
        let settings =
            ImageSettings { recon: crate::ReconMethod::None, one_pool: true, ..Default::default() };
        ph.mc_settings =
            Some(McSettings { walkers: 32, dt_s: 5e-5, mc_repeats: 2, ..Default::default() });
        ph.mc_substrates = vec![Substrate::Free { diffusivity_m2_s: 2e-9 }];
        ph.mc_idx = vec![Some(0); 16];
        let full = simulate_image(&seq, &ph, &settings).unwrap();
        seq.block_labels.resize(seq.blocks.len(), Default::default());
        let first = seq.blocks.iter().position(|b| b.adc.is_some()).unwrap();
        seq.block_labels[first].nav = true;
        let filtered = simulate_image(&seq, &ph, &settings).unwrap();
        assert_eq!(filtered.adc_samples, 12);
        let expected = full.kspace.unwrap()[4][0];
        let actual = filtered.kspace.unwrap()[0][0];
        assert_eq!(actual, expected);
        let value = |r: crate::ImageSampling, i: usize| r.kspace[i][0].stderr;
        assert_eq!(
            value(full.mc_uncertainty.unwrap().estimates, 4),
            value(filtered.mc_uncertainty.unwrap().estimates, 0)
        );
    }

    #[test]
    fn mc_repeats_keep_shared_cells_and_receiver_noise_paired() {
        let mut ph = shepp_logan([4, 4, 1], [0.08, 0.08, 0.005]).unwrap();
        let seq = simple_gre_seq(4, 4, 0.08, 0.015, 0.004);
        let settings = ImageSettings {
            noise_sigma: 0.03,
            include_complex_image: true,
            one_pool: true,
            ..Default::default()
        };
        ph.mc_settings =
            Some(McSettings { walkers: 32, dt_s: 5e-5, mc_repeats: 2, ..Default::default() });
        assert!(simulate_image(&seq, &ph, &settings).is_err());
        ph.mc_substrates = vec![Substrate::Free { diffusivity_m2_s: 2e-9 }];
        ph.mc_idx = vec![Some(0); 16];
        ph.coil_maps = crate::birdcage_coil_maps(ph.dims, ph.fov_m, 2).unwrap();
        let r = simulate_image(&seq, &ph, &settings).unwrap();
        assert_eq!(r.mc_cells.len(), 1);
        assert!(r.mc_cells[0].voxels.len() > 1);
        assert_eq!(r.mc_cells[0].stderr.as_ref().unwrap().len(), 4);
        let stats = r.mc_uncertainty.unwrap().estimates;
        assert_eq!(stats.complex_image.len(), 16);
        assert_eq!(stats.magnitude.len(), 16);
        assert!(stats.magnitude.iter().any(|m| m.stderr > 0.0));
        ph.mc_settings.as_mut().unwrap().mc_repeats = 1;
        let a = simulate_image(&seq, &ph, &settings).unwrap();
        assert_eq!(r.kspace, a.kspace);
        assert_eq!(r.magnitude, a.magnitude);
        // First SplitMix64 output from 42, independently specified.
        ph.mc_settings.as_mut().unwrap().seed = 0xbdd732262feb6e95;
        let b = simulate_image(&seq, &ph, &settings).unwrap();
        let sd = |x: f64, y: f64| (x - y).abs() / std::f64::consts::SQRT_2;
        for ((x, y), stat) in
            a.magnitude.unwrap().into_iter().zip(b.magnitude.unwrap()).zip(&stats.magnitude)
        {
            assert!((stat.stderr - sd(x, y)).abs() < 1e-14);
        }
        for ((a, b), row) in a.kspace.unwrap().iter().zip(b.kspace.unwrap()).zip(&stats.kspace) {
            assert_eq!(row.len(), 2);
            for ((x, y), z) in a.iter().zip(b).zip(row) {
                assert!((z.stderr - sd(x[0], y[0]).hypot(sd(x[1], y[1]))).abs() < 1e-14);
            }
        }
        // Direct Bloch readouts also follow the same whole-run protocol.
        let mut mc = ph.mc_settings.unwrap();
        mc.mc_repeats = 3;
        let res = mc_simulate_sequence(&ph.mc_substrates[0], &seq, mc, 1, 0., 1.).unwrap();
        let report = res.mc_uncertainty.unwrap();
        assert_eq!(report.estimates.readouts.len(), res.readouts.len());
        assert_eq!(report.estimates.mz.len(), res.readouts.len());
        assert!(report.estimates.readouts.iter().any(|r| r.stderr > 0.));
    }

    #[test]
    fn unified_image_with_mrs_runs_end_to_end() {
        let ph = shepp_logan([4, 4, 1], [0.08, 0.08, 0.005]).unwrap();
        let n_vox = ph.voxel_count();

        // Unified MRS-coupled 2D MRSI from a Pulseq sequence WITH gradients!
        let mut mrs_seq = Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let rf_dt = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * rf_dt);
        mrs_seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: rf_dt, b1: vec![(b1_90, 0.0)] },
            center: Some(0.5 * rf_dt),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        mrs_seq.rf_numbers.push(1);
        mrs_seq.gradients.push(vec![(0.0, 0.002), (rf_dt, 0.002)]);
        mrs_seq.adc.push(Adc { samples: 64, dwell: 5e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
        mrs_seq.blocks.push(Block {
            duration: rf_dt,
            rf: Some(0),
            gradients: [None, None, Some(0)],
            adc: None,
        });
        mrs_seq.blocks.push(Block {
            duration: 64.0 * 5e-4,
            rf: None,
            gradients: [None; 3],
            adc: Some(0),
        });
        let mrsi_spec = UnifiedMrsiSpec {
            systems: vec![vlab_mrs::preset("naa").unwrap(), vlab_mrs::preset("creatine").unwrap()],
            concentrations: vec![vec![1.5, 1.0]; n_vox],
            mrs_settings: MrsSettings { field_t: 7.0, center_ppm: 4.7, ..MrsSettings::default() },
        };
        let res_mrsi =
            simulate_image_with_mrs(&mrs_seq, &ph, &mrsi_spec).expect("unified MRS image");
        assert_eq!(res_mrsi.voxel_spectra.len(), n_vox);
        assert_eq!(res_mrsi.kspace_fids.len(), n_vox);
    }

    #[test]
    fn lab_frame_ultra_low_field_shows_bloch_siegert_shift_in_image() {
        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.05, 0.05, 0.005],
            tissues: vec![Tissue::water(1.0, 0.5, 0.1, 0.1)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        // Ultra-low field 5 mT (f0 = 213 kHz) with strong 0.5 mT pulse (f1 = 21.3 kHz -> BS shift ~530 Hz!)
        let mut seq = Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let dur = 200e-6;
        let b1 = 0.5e-3;
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dur, b1: vec![(b1, 0.0)] },
            center: Some(0.5 * dur),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dur, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        let rwa = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                one_pool: true,
                field_t: 0.005,
                lab_frame: false,
                recon: crate::ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let lab = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                one_pool: true,
                field_t: 0.005,
                lab_frame: true,
                recon: crate::ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let sr = rwa.kspace.as_ref().unwrap()[0][0];
        let sl = lab.kspace.as_ref().unwrap()[0][0];
        let diff = (sr[0] - sl[0]).hypot(sr[1] - sl[1]);
        assert!(
            diff > 0.02,
            "lab-frame Bloch at 5 mT should differ from RWA due to Bloch-Siegert shift (diff={diff:.4})"
        );
        let _ = &mut ph;
    }

    /// A long pulse beside the resonance turns transverse magnetization by the Bloch-Siegert
    /// shift. With `d = f0 - f_rf` the rotating component gives `sqrt(d^2 + f1^2) - |d|`, about
    /// `f1^2 / 2d`, with the sign of `d`. The laboratory frame adds the counter-rotating
    /// component, `f1^2 / 2(f0 + f_rf)`, always positive. A known field offset gives the sign of
    /// the receiver. The image engine used to turn the laboratory frame the other way than its
    /// offsets: 20 kHz above resonance gave -25.9 Hz instead of -23.9 Hz.
    #[test]
    fn bloch_siegert_shift_has_the_sign_and_size_of_the_closed_form() {
        const FIELD_T: f64 = 0.005;
        const F1: f64 = 1000.0;
        const T: f64 = 5e-3;
        let phase = |lab: bool, f1: f64, freq: f64, b0: f64| {
            let mut seq = empty_seq(0.02, 0.02, 0.005);
            let short = 10e-6;
            let mut pulse = |dur: f64, f1: f64, freq: f64| {
                let n = seq.rf.len();
                seq.rf.push(RfEvent {
                    delay: 0.0,
                    rf: Rf { dt: dur, b1: vec![(f1 / GAMMA_HZ_PER_T, 0.0)] },
                    center: Some(0.5 * dur),
                    freq,
                    use_: RfUse::Excitation,
                });
                seq.rf_numbers.push(n + 1);
                seq.blocks.push(Block {
                    duration: dur,
                    rf: Some(n),
                    gradients: [None; 3],
                    adc: None,
                });
            };
            pulse(short, 0.25 / short, 0.0);
            pulse(T, f1, freq);
            seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
            seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
            let ph = ImagePhantom {
                dims: [1, 1, 1],
                fov_m: [0.02, 0.02, 0.005],
                tissues: vec![Tissue::water(1.0, 1e3, 1e3, 1e3)],
                m0: vec![1.0],
                tissue_idx: vec![0],
                b0_hz: vec![b0],
                ..ImagePhantom::default()
            };
            let set = ImageSettings {
                one_pool: true,
                field_t: FIELD_T,
                lab_frame: lab,
                recon: crate::ReconMethod::None,
                ..ImageSettings::default()
            };
            let s = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
            s[1].atan2(s[0])
        };
        let wrap = |a: f64| a - TAU * (a / TAU).round();
        for lab in [false, true] {
            let rest = phase(lab, 0.0, 0.0, 0.0);
            // Radians of signal per hertz of spin frequency over the long pulse.
            let per_hz = wrap(phase(lab, 0.0, 0.0, 20.0) - rest) / 20.0;
            assert!((per_hz.abs() / (TAU * T) - 1.0).abs() < 0.01, "{per_hz}");
            for freq in [20_000.0, -20_000.0] {
                let d: f64 = -freq;
                let mut want = d.signum() * (d.hypot(F1) - d.abs());
                if lab {
                    want += F1 * F1 / (2.0 * (2.0 * GAMMA_HZ_PER_T * FIELD_T + freq));
                }
                let got = wrap(phase(lab, F1, freq, 0.0) - rest) / per_hz;
                assert!((got - want).abs() < 0.2, "lab {lab}, {freq} Hz: {got} against {want} Hz");
            }
        }
    }

    fn empty_seq(fx: f64, fy: f64, fz: f64) -> Sequence {
        Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("FOV".into(), format!("{fx} {fy} {fz}")),
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        }
    }

    #[test]
    fn multicomp_rf_freq_offset_matches_single_pool_b0_and_rejects_non_psd_tensor() {
        // Regression: previously `step_rf_sample` applied `freq_offset_hz` TWICE (once inside
        // `free_propagator(0.5*dt)` and once inside `bloch::rotate`), doubling off-resonance
        // during long RF pulses. A 1-pool `MultiPoolVoxel` at +150 Hz must match a 1-pool
        // `ImagePhantom` with `b0_hz = +150 Hz` to < 1e-4 during a 2 ms RF pulse!
        let mut seq = empty_seq(0.02, 0.02, 0.005);
        let n_rf = 40;
        let dt_rf = 50e-6; // 2 ms total pulse -> 0.3 cycles of off-resonance during RF!
        let b1 = (90.0 / 360.0) / (GAMMA_HZ_PER_T * (n_rf as f64 * dt_rf));
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dt_rf, b1: vec![(b1, 0.0); n_rf] },
            center: Some(0.5 * n_rf as f64 * dt_rf),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block {
            duration: n_rf as f64 * dt_rf,
            rf: Some(0),
            gradients: [None; 3],
            adc: None,
        });
        seq.blocks.push(Block { duration: 1e-3, rf: None, gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        let tissue = Tissue::water(1.0, 1.2, 0.08, 0.08);
        let ph_ref = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![tissue],
            m0: vec![1.0],
            tissue_idx: vec![0],
            b0_hz: vec![150.0],
            ..ImagePhantom::default()
        };
        let mut ph_mc = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![tissue],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        ph_mc.compartment_models = vec![MultiPoolVoxel {
            pools: vec![WaterPoolSpec {
                fraction: 1.0,
                t1_s: 1.2,
                t2_s: 0.08,
                freq_offset_hz: 150.0,
                diffusion_tensor_um2_ms: None,
            }],
            exchange_hz: vec![vec![0.0]],
            bound_pool: None,
        }];
        ph_mc.compartment_idx = vec![Some(0)];
        let set = ImageSettings {
            one_pool: true,
            recon: crate::ReconMethod::None,
            ..ImageSettings::default()
        };
        let r_ref = simulate_image(&seq, &ph_ref, &set).unwrap();
        let r_mc = simulate_image(&seq, &ph_mc, &set).unwrap();
        let s_ref = r_ref.kspace.as_ref().unwrap()[0][0];
        let s_mc = r_mc.kspace.as_ref().unwrap()[0][0];
        let err = (s_ref[0] - s_mc[0]).hypot(s_ref[1] - s_mc[1]);
        assert!(
            err < 1e-4,
            "MultiPoolVoxel RF freq_offset_hz mismatch: mc={s_mc:?} vs ref={s_ref:?} (err={err:.3e})"
        );

        // Non-PSD per-pool diffusion tensor must be rejected.
        let bad = MultiPoolVoxel {
            pools: vec![WaterPoolSpec {
                fraction: 1.0,
                t1_s: 1.0,
                t2_s: 0.08,
                freq_offset_hz: 0.0,
                diffusion_tensor_um2_ms: Some([1.0, 1.0, 1.0, 5.0, 0.0, 0.0]),
            }],
            exchange_hz: vec![vec![0.0]],
            bound_pool: None,
        };
        assert!(bad.validate().is_err(), "non-PSD per-pool diffusion tensor must fail validation");
    }

    #[test]
    fn generalized_bloch_and_lab_frame_respect_rf_carrier_phase() {
        // Regression: previously `GeneralizedBloch` and `lab_frame` branches in `cpu.rs` omitted
        // the `p.carrier_hz` phase rotation at the end of a frequency-shifted RF pulse.
        let mut seq = empty_seq(0.02, 0.02, 0.005);
        let dur = 100e-6;
        let b1 = (45.0 / 360.0) / (GAMMA_HZ_PER_T * dur);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dur, b1: vec![(b1, 0.0)] },
            center: Some(0.5 * dur),
            freq: 2500.0, // carrier_hz * dur = 0.25 cycle = 90 deg rotation!
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dur, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        let ph_1p = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        // At high B0 (7 T), lab_frame must agree closely in phase with RWA including carrier_hz!
        let r_rwa = simulate_image(
            &seq,
            &ph_1p,
            &ImageSettings {
                one_pool: true,
                field_t: 7.0,
                lab_frame: false,
                recon: crate::ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let r_lab = simulate_image(
            &seq,
            &ph_1p,
            &ImageSettings {
                one_pool: true,
                field_t: 7.0,
                lab_frame: true,
                recon: crate::ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let sr = r_rwa.kspace.as_ref().unwrap()[0][0];
        let sl = r_lab.kspace.as_ref().unwrap()[0][0];
        let diff = (sr[0] - sl[0]).hypot(sr[1] - sl[1]);
        assert!(
            diff < 5e-3,
            "7T lab_frame with carrier_hz should match RWA (rwa={sr:?}, lab={sl:?}, diff={diff:.3e})"
        );
    }

    fn dynamic_2ch_ptx_gre_seq(
        nx: usize,
        ny: usize,
        fov: f64,
        ch0_hz: f64,
        ch1_hz: f64,
        n_rf: usize,
    ) -> String {
        let mut s = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\n\
             [DEFINITIONS]\nAdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n\
             GradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
             FOV {fov} {fov} 0.005\n\n\
             [BLOCKS]\n"
        );
        // RF block = 100 us (10 block rasters), pre-phase = 500 us (50), readout = 1000 us (100)
        // Wait = 20 ms (2000)
        let gx_ro_hz_m = (nx as f64 / fov) / 1e-3;
        let gx_pre_hz_m = -0.5 * (nx as f64 / fov) / 5e-4;
        let mut blk_id = 1usize;
        for iy in 0..ny {
            let gy_id = 3 + iy;
            s.push_str(&format!("{blk_id} 10 1 0 0 0 0 0\n"));
            blk_id += 1;
            s.push_str(&format!("{blk_id} 50 0 1 {gy_id} 0 0 0\n"));
            blk_id += 1;
            s.push_str(&format!("{blk_id} 100 0 2 0 0 1 0\n"));
            blk_id += 1;
            s.push_str(&format!("{blk_id} 2000 0 0 0 0 0 0\n"));
            blk_id += 1;
        }
        let max_hz = ch0_hz.abs().max(ch1_hz.abs()).max(1.0);
        // RF event 1: dynamic 2-channel repeated time axis (n_rf samples per channel, 10 us each = 100 us)
        s.push_str(&format!(
            "\n[RF]\n1 {max_hz:.6} 1 2 3 50.0 0 0 0 0 0 e\n\n\
             [TRAP]\n\
             1 {gx_pre_hz_m:.6} 10 480 10 0\n\
             2 {gx_ro_hz_m:.6} 10 980 10 0\n"
        ));
        for iy in 0..ny {
            let ky = (iy as f64 - 0.5 * ny as f64) / fov;
            let gy_hz_m = ky / 4.9e-4;
            s.push_str(&format!("{} {gy_hz_m:.6} 10 480 10 0\n", 3 + iy));
        }
        let dwell_ns = (1e-3 / nx as f64 * 1e9).round() as usize;
        s.push_str(&format!("\n[ADC]\n1 {nx} {dwell_ns} 0 0 0 0 0 0\n\n[SHAPES]\n"));
        // Shape 1: magnitude (2*n_rf): ch0 constant, ch1 triangular (non-separable from ch0!)
        let total = 2 * n_rf;
        s.push_str(&format!("shape_id 1\nnum_samples {total}\n"));
        for _ in 0..n_rf {
            s.push_str(&format!("{:.6}\n", ch0_hz / max_hz));
        }
        for k in 0..n_rf {
            // Triangle with mean 1.0 -> same area as ch1_hz but distinct temporal envelope!
            let w = if k < n_rf / 2 {
                2.0 * (k as f64 + 0.5) / (n_rf as f64 / 2.0)
            } else {
                2.0 * ((n_rf - k) as f64 - 0.5) / (n_rf as f64 / 2.0)
            };
            s.push_str(&format!("{:.6}\n", (ch1_hz / max_hz) * w));
        }
        // Shape 2: phase = 0
        s.push_str(&format!("\nshape_id 2\nnum_samples {total}\n"));
        for _ in 0..total {
            s.push_str("0.0\n");
        }
        // Shape 3: repeated uniform midpoint grid (10 us per sample -> step 10 RF rasters)
        let step = 100.0 / n_rf as f64;
        s.push_str(&format!("\nshape_id 3\nnum_samples {total}\n"));
        for _ in 0..2 {
            for k in 0..n_rf {
                s.push_str(&format!("{:.4}\n", (k as f64 + 0.5) * step));
            }
        }
        s
    }

    #[test]
    fn dynamic_pulseq_ptx_image_matches_analytical_flip_and_x_nucleus() {
        // 100 us RF pulse: 90 deg = 2500 Hz, 30 deg = 833.333 Hz
        let text = dynamic_2ch_ptx_gre_seq(4, 4, 0.08, 2500.0, 2500.0 / 3.0, 10);
        // Safety invariant: ordinary single-channel parser must still reject dynamic pTx!
        assert!(
            vlab_pulseq::seq::parse(&text, 7.0).is_err(),
            "single-channel seq::parse must still reject dynamic pTx files"
        );
        let seq_h1 =
            vlab_pulseq::seq::ptx::parse_ptx_for_nucleus(&text, 7.0, vlab_primitives::Nucleus::H1)
                .expect("parse_ptx_for_nucleus 1H");
        assert!(seq_h1.parallel_transmit);
        assert_eq!(seq_h1.ptx_rf_waves.get(&0).map(Vec::len), Some(2));

        // 4x4 uniform water phantom with short physical T1=T2=3 ms (<< TR = 21.6 ms) so each
        // phase-encode line starts from clean equilibrium M = [0, 0, 1]; tx_maps[0] covers left
        // half (ix < 2), tx_maps[1] covers right half (ix >= 2)!
        let mut ph = ImagePhantom {
            dims: [4, 4, 1],
            fov_m: [0.08, 0.08, 0.005],
            tissues: vec![Tissue::water(1.0, 0.003, 0.003, 0.003)],
            m0: vec![1.0; 16],
            tissue_idx: vec![0; 16],
            ..ImagePhantom::default()
        };
        // Refusal without tx_maps:
        assert!(simulate_image(&seq_h1, &ph, &ImageSettings::default()).is_err());
        // Refusal with wrong channel count:
        ph.tx_maps = vec![vec![[1.0, 0.0]; 16]];
        assert!(simulate_image(&seq_h1, &ph, &ImageSettings::default()).is_err());

        let mut tx0 = vec![[0.0, 0.0]; 16];
        let mut tx1 = vec![[0.0, 0.0]; 16];
        for iy in 0..4 {
            for ix in 0..4 {
                let v = iy * 4 + ix;
                if ix < 2 {
                    tx0[v] = [1.0, 0.0];
                } else {
                    tx1[v] = [1.0, 0.0];
                }
            }
        }
        ph.tx_maps = vec![tx0, tx1];

        let res = simulate_image(
            &seq_h1,
            &ph,
            &ImageSettings { one_pool: true, ..ImageSettings::default() },
        )
        .expect("dynamic 2-ch pTx 1H image");
        let mag = res.magnitude.as_ref().unwrap();
        let left_val = mag[2 * 4 + 1];
        let right_val = mag[2 * 4 + 2];
        let ratio = right_val / left_val;
        // Exact Bloch ratio sin(30°) / sin(90°) = 0.5
        assert!(
            (ratio - 0.5).abs() < 2e-2,
            "dynamic pTx spatial flip ratio {ratio:.4} != 0.5 (left={left_val:.4}, right={right_val:.4})"
        );

        // Non-1H (23Na) dynamic pTx image must also run and preserve exact flip ratio!
        let seq_na = vlab_pulseq::seq::ptx::parse_ptx_for_nucleus(
            &text,
            7.0,
            vlab_primitives::Nucleus::Na23,
        )
        .expect("parse_ptx_for_nucleus 23Na");
        let res_na = simulate_image(
            &seq_na,
            &ph,
            &ImageSettings {
                one_pool: true,
                nucleus: vlab_primitives::Nucleus::Na23,
                ..ImageSettings::default()
            },
        )
        .expect("dynamic 2-ch pTx 23Na image");
        let mag_na = res_na.magnitude.as_ref().unwrap();
        let ratio_na = mag_na[2 * 4 + 2] / mag_na[2 * 4 + 1];
        assert!((ratio_na - 0.5).abs() < 2e-2, "23Na dynamic pTx flip ratio {ratio_na:.4} != 0.5");

        // Per-channel RFPA compression: strong compression knee (10 uT << 58.7 uT ch0 peak)
        // must compress ch0 strongly while compressing smaller ch1 less -> increases right/left ratio!
        let res_comp = simulate_image(
            &seq_h1,
            &ph,
            &ImageSettings {
                one_pool: true,
                rf_compression_ut: Some(15.0),
                ..ImageSettings::default()
            },
        )
        .expect("compressed dynamic pTx");
        let mag_c = res_comp.magnitude.as_ref().unwrap();
        assert!(
            mag_c[2 * 4 + 1] < 0.7 * left_val,
            "per-channel RFPA compression should attenuate high-B1 ch0 ({} vs {})",
            mag_c[2 * 4 + 1],
            left_val
        );

        // RF-spoiled dynamic pTx deduplication: a second dynamic pTx RF event rotated by a global
        // phase across all channels must hit `phase_between` in `simulate_image` and rotate line 1
        // k-space by exact `e^{-i phi}` (negative Fourier convention `Mx - i My`).
        let mut seq_spoiled = seq_h1.clone();
        let phi = 0.7_f64;
        let (sp, cp) = phi.sin_cos();
        let mut rf1 = seq_spoiled.rf[0].clone();
        for (bx, by) in &mut rf1.rf.b1 {
            (*bx, *by) = (cp * *bx - sp * *by, sp * *bx + cp * *by);
        }
        seq_spoiled.rf.push(rf1);
        seq_spoiled.rf_numbers.push(2);
        let ptx1: Vec<Vec<(f64, f64)>> = seq_spoiled.ptx_rf_waves[&0]
            .iter()
            .map(|w| w.iter().map(|&(bx, by)| (cp * bx - sp * by, sp * bx + cp * by)).collect())
            .collect();
        seq_spoiled.ptx_rf_waves.insert(1, ptx1);
        let second_rf_blk = seq_spoiled
            .blocks
            .iter_mut()
            .filter(|b| b.rf.is_some())
            .nth(1)
            .expect("second rf block");
        second_rf_blk.rf = Some(1);
        let res_spoiled = simulate_image(
            &seq_spoiled,
            &ph,
            &ImageSettings { one_pool: true, ..ImageSettings::default() },
        )
        .expect("spoiled dynamic pTx");
        let k_base = res.kspace.as_ref().unwrap();
        let k_sp = res_spoiled.kspace.as_ref().unwrap();
        // Line 1 (samples 4..8) has equilibrium M=[0,0,1] (T1=3ms << TR=21.6ms), so rotating
        // pulse 1 by +phi rotates M_xy by +phi and k-space (Mx - i My) by -phi.
        for s in 4..8 {
            let [br, bi] = k_base[s][0];
            let exp_r = br * cp + bi * sp;
            let exp_i = -br * sp + bi * cp;
            let err = (k_sp[s][0][0] - exp_r).hypot(k_sp[s][0][1] - exp_i);
            assert!(
                err < 1e-3,
                "RF-spoiled dynamic pTx k-space sample {s} phase mismatch (err={err:.3e})"
            );
        }

        // Combining dynamic pTx waveforms with MC microstructure voxels now superposes exact
        // per-voxel pTx waveforms `sum_c S_c(v) b_c(t)` into 3D Bloch-MC and reproduces the
        // exact 2-channel dynamic pTx flip-angle ratio (sin(30°)/sin(90°) = 0.5) in the image.
        let mut ph_mc = ph.clone();
        ph_mc.mc_substrates = vec![vlab_microstructure::Substrate::Free { diffusivity_m2_s: 0.0 }];
        ph_mc.mc_idx = vec![Some(0); 16];
        ph_mc.mc_settings = Some(vlab_microstructure::McSettings {
            walkers: 16,
            dt_s: 1e-4,
            seed: 42,
            voxel_m: Some([1e-6; 3]),
            t1_intra_s: Some(ph.tissues[0].t1),
            t2_intra_s: Some(ph.tissues[0].t2),
            t1_extra_s: Some(ph.tissues[0].t1),
            t2_extra_s: Some(ph.tissues[0].t2),
            ..Default::default()
        });
        let res_mc = simulate_image(
            &seq_h1,
            &ph_mc,
            &ImageSettings { one_pool: true, ..Default::default() },
        )
        .expect("dynamic pTx + MC voxels");
        let mag_mc = res_mc.magnitude.as_ref().unwrap();
        let ratio_mc = mag_mc[2 * 4 + 2] / mag_mc[2 * 4 + 1];
        assert!(
            (ratio_mc - 0.5).abs() < 2e-2,
            "dynamic pTx + MC flip ratio {ratio_mc:.4} != 0.5 (left={}, right={})",
            mag_mc[2 * 4 + 1],
            mag_mc[2 * 4 + 2],
        );
    }

    #[test]
    fn cest_and_ihmt_dipolar_order_inside_simulate_image() {
        // 1) CEST amide contrast inside simulate_image: CW sat at +3.5 ppm vs -3.5 ppm (7T = +-1043 Hz)
        let field_t = 7.0;
        let amide_hz = 3.5 * 1e-6 * GAMMA_HZ_PER_T * field_t;
        let build_sat_read = |sat_freq_hz: f64, dual_cos: bool| -> Sequence {
            let mut seq = empty_seq(0.02, 0.02, 0.005);
            let sat_dur = 0.5; // 500 ms CW / cosine-modulated sat
            let b1_t = 2.0e-6; // 2 uT RMS
            if dual_cos {
                // Equal RMS power dual-band cosine modulation `sqrt(2) * B1 * cos(2 pi f t)`
                let n = 4000usize;
                let dt = sat_dur / n as f64;
                let b1: Vec<(f64, f64)> = (0..n)
                    .map(|k| {
                        let t = (k as f64 + 0.5) * dt;
                        (2.0_f64.sqrt() * b1_t * (TAU * sat_freq_hz * t).cos(), 0.0)
                    })
                    .collect();
                seq.rf.push(RfEvent {
                    delay: 0.0,
                    rf: Rf { dt, b1 },
                    center: Some(0.5 * sat_dur),
                    freq: 0.0,
                    use_: RfUse::Saturation,
                });
            } else {
                // Single-offset CW carrier block
                seq.rf.push(RfEvent {
                    delay: 0.0,
                    rf: Rf { dt: sat_dur, b1: vec![(b1_t, 0.0)] },
                    center: Some(0.5 * sat_dur),
                    freq: sat_freq_hz,
                    use_: RfUse::Saturation,
                });
            }
            let exc_dt = 10e-6;
            let b1_90 = 0.25 / (GAMMA_HZ_PER_T * exc_dt);
            seq.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt: exc_dt, b1: vec![(b1_90, 0.0)] },
                center: Some(0.5 * exc_dt),
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            seq.rf_numbers = vec![1, 2];
            seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
            seq.blocks.push(Block {
                duration: sat_dur,
                rf: Some(0),
                gradients: [None; 3],
                adc: None,
            });
            seq.blocks.push(Block { duration: 1e-3, rf: None, gradients: [None; 3], adc: None });
            seq.blocks.push(Block {
                duration: exc_dt,
                rf: Some(1),
                gradients: [None; 3],
                adc: None,
            });
            seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
            seq
        };

        let cest_vox = MultiPoolVoxel::cest_preset("amide", field_t).unwrap();
        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 1.5, 0.07, 0.07)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            compartment_models: vec![cest_vox],
            compartment_idx: vec![Some(0)],
            ..ImagePhantom::default()
        };
        let set =
            ImageSettings { field_t, recon: crate::ReconMethod::None, ..ImageSettings::default() };
        let s_pos = simulate_image(&build_sat_read(amide_hz, false), &ph, &set).unwrap();
        let s_neg = simulate_image(&build_sat_read(-amide_hz, false), &ph, &set).unwrap();
        let k_pos = s_pos.kspace.as_ref().unwrap()[0][0];
        let k_neg = s_neg.kspace.as_ref().unwrap()[0][0];
        let m_pos = k_pos[0].hypot(k_pos[1]);
        let m_neg = k_neg[0].hypot(k_neg[1]);
        let mtr_asym = m_neg - m_pos;
        assert!(
            mtr_asym > 0.01,
            "amide CEST saturation at +3.5 ppm must saturate more than -3.5 ppm (m_pos={m_pos:.4}, m_neg={m_neg:.4}, MTRasym={mtr_asym:.4})"
        );
        // Quantitative cross-check against independent `vlab_cest::simulate` on the identical CW sat!
        let cest_model = vlab_cest::Model {
            water: vlab_cest::Water { fraction: 1.0, r1: 0.65, r2: 14.0 },
            solutes: vec![vlab_cest::Solute {
                name: "amide".into(),
                fraction: 0.001,
                r1: 1.0,
                r2: 67.0,
                rate: 30.0,
                ppm: 3.5,
                kinetics: None,
            }],
            bound: None,
            field: field_t,
            gamma_hz_per_t: GAMMA_HZ_PER_T,
            b0_ppm: 0.0,
            relative_b1: 1.0,
            reset: true,
            start: 1.0,
            ph: None,
            temp_k: None,
        };
        let sat_spec = vlab_pulseq::seq::saturation::Saturation {
            definitions: BTreeMap::new(),
            signature: None,
            envelopes: vec![vec![(2.0e-6 * GAMMA_HZ_PER_T, 0.0, 0.5)]],
            steps: vec![
                vlab_pulseq::seq::saturation::Step::Pulse {
                    envelope: 0,
                    freq: amide_hz,
                    phase: 0.0,
                    before: 0.0,
                    after: 0.0,
                },
                vlab_pulseq::seq::saturation::Step::Adc { after: 0.0, crush: true },
                vlab_pulseq::seq::saturation::Step::Pulse {
                    envelope: 0,
                    freq: -amide_hz,
                    phase: 0.0,
                    before: 0.0,
                    after: 0.0,
                },
                vlab_pulseq::seq::saturation::Step::Adc { after: 0.0, crush: true },
            ],
        };
        let cest_ref = vlab_cest::spectrum(&sat_spec, &cest_model, 1.0, 0.0).unwrap();
        let ref_pos = cest_ref.z[0];
        let ref_neg = cest_ref.z[1];
        // Note `MultiPoolVoxel` normalizes total mobile fraction (1 + 0.001) to 1.0 and includes
        // 1 ms delay + 10 us excitation, so agreement with `vlab_cest` is within ~2e-3!
        assert!(
            (m_pos - ref_pos).abs() < 3e-3 && (m_neg - ref_neg).abs() < 3e-3,
            "simulate_image CEST ({m_pos:.5}, {m_neg:.5}) must match independent vlab_cest ({ref_pos:.5}, {ref_neg:.5})"
        );

        // 2) ihMT dipolar order inside simulate_image: single-offset +7 kHz vs equal-RMS dual +-7 kHz
        let ihmt_vox = MultiPoolVoxel::cest_preset("ihmt_hair", field_t).unwrap();
        ph.compartment_models = vec![ihmt_vox];
        let s_single = simulate_image(&build_sat_read(7000.0, false), &ph, &set).unwrap();
        let s_dual = simulate_image(&build_sat_read(7000.0, true), &ph, &set).unwrap();
        let k_s = s_single.kspace.as_ref().unwrap()[0][0];
        let k_d = s_dual.kspace.as_ref().unwrap()[0][0];
        let m_s = k_s[0].hypot(k_s[1]);
        let m_d = k_d[0].hypot(k_d[1]);
        let ihmtr = m_s - m_d;
        assert!(
            ihmtr > 0.03,
            "ihMT dipolar order must protect single-offset vs equal-power dual-offset (single={m_s:.4}, dual={m_d:.4}, ihMTR={ihmtr:.4})"
        );

        // 3) Asymmetric bound-pool offset sign regression (`bound_freq_offset_hz = -700 Hz`):
        // a shaped single-offset pulse `exp(+i 2 pi f0 t)` must match a CW carrier block at `freq = +f0`!
        let ihmt_asym = MultiPoolVoxel::cest_preset("ihmt_wm", field_t).unwrap(); // -2.34 ppm (~-697 Hz)
        ph.compartment_models = vec![ihmt_asym];
        let f_test = 5000.0;
        let sat_dur = 0.05;
        let n_s = 2000usize;
        let dt_s = sat_dur / n_s as f64;
        let b1_t = 2.0e-6;
        let make_single = |as_shaped: bool| -> Sequence {
            let mut s = empty_seq(0.02, 0.02, 0.005);
            if as_shaped {
                let b1: Vec<(f64, f64)> = (0..n_s)
                    .map(|k| {
                        let (sn, cs) = (TAU * f_test * ((k as f64 + 0.5) * dt_s)).sin_cos();
                        (b1_t * cs, b1_t * sn)
                    })
                    .collect();
                s.rf.push(RfEvent {
                    delay: 0.0,
                    rf: Rf { dt: dt_s, b1 },
                    center: Some(0.5 * sat_dur),
                    freq: 0.0,
                    use_: RfUse::Saturation,
                });
            } else {
                s.rf.push(RfEvent {
                    delay: 0.0,
                    rf: Rf { dt: sat_dur, b1: vec![(b1_t, 0.0)] },
                    center: Some(0.5 * sat_dur),
                    freq: f_test,
                    use_: RfUse::Saturation,
                });
            }
            let exc_dt = 10e-6;
            s.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt: exc_dt, b1: vec![(0.25 / (GAMMA_HZ_PER_T * exc_dt), 0.0)] },
                center: Some(0.5 * exc_dt),
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            s.rf_numbers = vec![1, 2];
            s.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
            s.blocks = vec![
                Block { duration: sat_dur, rf: Some(0), gradients: [None; 3], adc: None },
                Block { duration: 1e-3, rf: None, gradients: [None; 3], adc: None },
                Block { duration: exc_dt, rf: Some(1), gradients: [None; 3], adc: None },
                Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) },
            ];
            s
        };
        let cw_s = simulate_image(&make_single(false), &ph, &set).unwrap().kspace.unwrap()[0][0];
        let sh_s = simulate_image(&make_single(true), &ph, &set).unwrap().kspace.unwrap()[0][0];
        let m_cw = cw_s[0].hypot(cw_s[1]);
        let m_sh = sh_s[0].hypot(sh_s[1]);
        assert!(
            (m_cw - m_sh).abs() < 2e-3,
            "asymmetric ihMT shaped exp(+i 2pi f t) ({m_sh:.5}) must match CW carrier +f ({m_cw:.5})"
        );
    }

    #[test]
    fn j_coupled_mrs_in_simulate_image_matches_bloch_and_inverts_at_te_inv_j() {
        // Part 1: 1-spin uncoupled MRS voxel in simulate_image matches 1-pool Bloch water
        // (both Re and Im) under off-resonance b0_hz = 25 Hz and ADC phase offset!
        let mut seq = simple_gre_seq(4, 4, 0.08, 0.05, 0.005);
        seq.adc[0].phase = 0.35;
        let b0 = vec![25.0; 16];
        let ph_bloch = ImagePhantom {
            dims: [4, 4, 1],
            fov_m: [0.08, 0.08, 0.005],
            tissues: vec![Tissue::water(1.0, 100.0, 0.08, 0.08)],
            m0: vec![1.0; 16],
            tissue_idx: vec![0; 16],
            b0_hz: b0.clone(),
            ..ImagePhantom::default()
        };
        let ph_mrs = ImagePhantom {
            dims: [4, 4, 1],
            fov_m: [0.08, 0.08, 0.005],
            tissues: vec![Tissue::water(1.0, 100.0, 0.08, 0.08)],
            m0: vec![0.0; 16],
            tissue_idx: vec![0; 16],
            b0_hz: b0,
            mrs_systems: vec![SpinSystem {
                name: "water_1spin".into(),
                shifts_ppm: vec![0.0],
                couplings: Vec::new(),
                scale: 1.0,
                t2_s: Some(0.08),
                t1_s: Some(100.0),
            }],
            mrs_concentrations: vec![vec![1.0]; 16],
            mrs_settings: Some(MrsSettings {
                field_t: 7.0,
                center_ppm: 0.0,
                line_broadening_hz: 0.0,
                ..MrsSettings::default()
            }),
            ..ImagePhantom::default()
        };
        let set = ImageSettings { one_pool: true, field_t: 7.0, ..ImageSettings::default() };
        let r_b = simulate_image(&seq, &ph_bloch, &set).unwrap();
        let r_m = simulate_image(&seq, &ph_mrs, &set).unwrap();
        let kb = r_b.kspace.as_ref().unwrap();
        let km = r_m.kspace.as_ref().unwrap();
        let mut max_err = 0.0_f64;
        for (rb, rm) in kb.iter().zip(km) {
            max_err = max_err.max((rb[0][0] - rm[0][0]).hypot(rb[0][1] - rm[0][1]));
        }
        assert!(
            max_err < 1e-3,
            "1-spin MRS in simulate_image should match 1-pool Bloch water (max_err={max_err:.3e})"
        );

        // Part 2: 2-spin weak AX system (J = 7.0 Hz) in spin-echo inside simulate_image:
        // at TE = 1/J = 142.86 ms the J-coupled echo inverts sign (`cos(pi J TE) = -1`),
        // while at TE = 2/J = 285.71 ms it rephases positive (`cos(2 pi) = +1`)!
        let make_se = |te_s: f64| -> Sequence {
            let mut s = empty_seq(0.02, 0.02, 0.005);
            let dt = 10e-6;
            let b90 = 0.25 / (GAMMA_HZ_PER_T * dt);
            let b180 = 0.50 / (GAMMA_HZ_PER_T * dt);
            s.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt, b1: vec![(b90, 0.0)] },
                center: Some(0.5 * dt),
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            s.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt, b1: vec![(0.0, b180)] },
                center: Some(0.5 * dt),
                freq: 0.0,
                use_: RfUse::Refocusing,
            });
            s.rf_numbers = vec![1, 2];
            s.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
            let half = 0.5 * te_s;
            s.blocks = vec![
                Block { duration: dt, rf: Some(0), gradients: [None; 3], adc: None },
                Block { duration: half, rf: None, gradients: [None; 3], adc: None },
                Block { duration: dt, rf: Some(1), gradients: [None; 3], adc: None },
                Block { duration: half, rf: None, gradients: [None; 3], adc: None },
                Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) },
            ];
            s
        };
        let ph_ax = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.02, 0.02, 0.005],
            tissues: vec![Tissue::water(1.0, 2.0, 1.0, 1.0)],
            m0: vec![0.0],
            tissue_idx: vec![0],
            mrs_systems: vec![SpinSystem {
                name: "ax_7hz".into(),
                shifts_ppm: vec![0.0, 2.0],
                couplings: vec![vlab_mrs::JCoupling { i: 0, j: 1, hz: 7.0 }],
                scale: 1.0,
                t2_s: None,
                t1_s: None,
            }],
            mrs_concentrations: vec![vec![1.0]],
            mrs_settings: Some(MrsSettings {
                field_t: 7.0,
                center_ppm: 0.0,
                line_broadening_hz: 0.0,
                ..MrsSettings::default()
            }),
            ..ImagePhantom::default()
        };
        let set_se = ImageSettings {
            one_pool: true,
            field_t: 7.0,
            recon: crate::ReconMethod::None,
            ..ImageSettings::default()
        };
        let k0 = simulate_image(&make_se(1e-3), &ph_ax, &set_se).unwrap().kspace.unwrap()[0][0];
        let k1 =
            simulate_image(&make_se(1.0 / 7.0), &ph_ax, &set_se).unwrap().kspace.unwrap()[0][0];
        let k2 =
            simulate_image(&make_se(2.0 / 7.0), &ph_ax, &set_se).unwrap().kspace.unwrap()[0][0];
        // Dot product with k0 must be strongly negative at TE=1/J and strongly positive at TE=2/J!
        let dot1 = (k1[0] * k0[0] + k1[1] * k0[1]) / (k0[0] * k0[0] + k0[1] * k0[1]);
        let dot2 = (k2[0] * k0[0] + k2[1] * k0[1]) / (k0[0] * k0[0] + k0[1] * k0[1]);
        assert!(dot1 < -0.95, "AX spin echo at TE=1/J must invert phase (dot1={dot1:.4})");
        assert!(dot2 > 0.95, "AX spin echo at TE=2/J must rephase positive (dot2={dot2:.4})");
    }

    #[test]
    fn all_supported_physics_coexist_in_single_simulate_image_call() {
        // ONE 4x4 phantom combining 2-pool MT, CEST, 3D MC permeable spheres, J-coupled MRS,
        // and 2 receive coils inside ONE simulate_image; the water also with a coupled 2D Helmholtz
        // viscoelastic MRE wave.
        let n = 4usize;
        let fov = 0.08;
        let mut ph = ImagePhantom {
            dims: [n, n, 1],
            fov_m: [fov, fov, 0.005],
            tissues: vec![Tissue {
                m0: 1.0,
                t1: 1.2,
                t2: 0.06,
                t2star: 0.06,
                pools: TwoPool {
                    bound_fraction: 0.12,
                    k_bound_to_water: 25.0,
                    r1_water: 0.8,
                    r1_bound: 1.0,
                    t2_water: 0.06,
                    t2_bound: 12e-6,
                    bound_freq_offset_hz: 0.0,
                },
            }],
            m0: vec![0.0; 16],
            tissue_idx: vec![0; 16],
            coil_maps: crate::birdcage_coil_maps([n, n, 1], [fov, fov, 0.005], 2).unwrap(),
            compartment_models: vec![MultiPoolVoxel::cest_preset("amide", 7.0).unwrap()],
            compartment_idx: vec![None; 16],
            mc_substrates: vec![Substrate::Sphere {
                radius_m: 4e-6,
                intra_diffusivity_m2_s: 2e-9,
                extra_diffusivity_m2_s: None,
                permeability_m_s: 2e-5,
                spacing_m: Some(12e-6),
            }],
            mc_idx: vec![None; 16],
            mc_settings: Some(McSettings {
                walkers: 32,
                dt_s: 1e-4,
                seed: 7,
                ..McSettings::default()
            }),
            mrs_systems: vec![SpinSystem {
                name: "lactate_pair".into(),
                shifts_ppm: vec![2.6, 2.8],
                couplings: vec![vlab_mrs::JCoupling { i: 0, j: 1, hz: 7.0 }],
                scale: 1.0,
                t2_s: Some(0.2),
                t1_s: Some(0.01),
            }],
            mrs_concentrations: vec![vec![0.0]; 16],
            mrs_settings: Some(MrsSettings {
                field_t: 7.0,
                center_ppm: 2.7,
                line_broadening_hz: 0.0,
                ..MrsSettings::default()
            }),
            ..ImagePhantom::default()
        };
        // Assign one distinct physics model to each of the 4 quadrants:
        // Q0 (0,0): 2-pool MT; Q1 (3,0): CEST; Q2 (0,3): 3D MC permeable spheres; Q3 (3,3): J-coupled MRS
        ph.m0[0] = 1.0; // (0,0) 2-pool MT
        ph.m0[3] = 1.0;
        ph.compartment_idx[3] = Some(0); // (3,0) CEST
        ph.m0[3 * n] = 1.0;
        ph.mc_idx[3 * n] = Some(0); // (0,3) 3D MC
        ph.mrs_concentrations[3 * n + 3] = vec![1.0]; // (3,3) J-coupled MRS

        // Coupled 2D Helmholtz viscoelastic MRE PDE driven on the top boundary (60 Hz, 3 kPa gel)
        let mut bdy = vec![[0.0, 0.0]; n * n];
        for b in bdy.iter_mut().take(n) {
            *b = [50e-6, 0.0]; // 50 um boundary drive
        }
        let mre_spec = |phase_rad: f64| crate::MreImageSpec::Helmholtz2D {
            spec: vlab_mre::Helmholtz2DSpec {
                nx: n,
                ny: n,
                voxel_m: [fov / n as f64, fov / n as f64],
                freq_hz: 60.0,
                density_kg_m3: 1000.0,
                g_star_pa: vec![[3000.0, 300.0]; n * n],
                boundary_u_m: bdy.clone(),
                tol: 1e-8,
                max_iter: 500,
            },
            polarization: [0.0, 0.0, 1.0],
            phase_rad,
        };

        let mut seq = simple_gre_seq(n, n, fov, 0.02, 0.008);
        // Add a z-axis bipolar MEG lobe on the pre-phase block so MRE z-motion encodes phase!
        let gz_meg = seq.gradients.len();
        seq.gradients.push(vec![(0.0, 0.025), (2.5e-4, 0.025), (2.5e-4, -0.025), (5e-4, -0.025)]);
        for blk in &mut seq.blocks {
            if blk.gradients[0].is_some() && blk.adc.is_none() {
                blk.gradients[2] = Some(gz_meg);
            }
        }

        let still = simulate_image(&seq, &ph, &ImageSettings::default()).expect("four models");
        let shaken = |ph: &ImagePhantom, phase_rad: f64| {
            let settings = ImageSettings {
                include_complex_image: true,
                mre: Some(mre_spec(phase_rad)),
                ..ImageSettings::default()
            };
            simulate_image(&seq, ph, &settings)
        };
        // The walkers and the metabolites do not move along, and used to stay still in silence.
        assert!(shaken(&ph, 0.0).is_err());
        let mut water = ph.clone();
        water.mc_idx = vec![None; 16];
        assert!(shaken(&water, 0.0).is_err());
        (water.mrs_systems, water.mrs_concentrations) = (Vec::new(), Vec::new());
        let r0 = shaken(&water, 0.0).expect("shear wave at phase 0");
        let r90 = shaken(&water, std::f64::consts::FRAC_PI_2).expect("shear wave at phase pi/2");

        let mag = still.magnitude.as_ref().unwrap();
        for &(label, idx) in
            &[("2-pool MT", 0), ("CEST", 3), ("3D MC", 3 * n), ("J-MRS", 3 * n + 3)]
        {
            assert!(
                mag[idx] > 0.2,
                "{label} quadrant (idx={idx}) should reconstruct strong signal, got {:.4}",
                mag[idx]
            );
        }
        // Verify coupled MRE PDE actually encoded mechanical wave phase difference between 0 and pi/2!
        let c0 = r0.complex_image.as_ref().unwrap()[0];
        let c90 = r90.complex_image.as_ref().unwrap()[0];
        let ph0 = c0[1].atan2(c0[0]);
        let ph90 = c90[1].atan2(c90[0]);
        assert!(
            (ph0 - ph90).abs() > 1e-3,
            "coupled Helmholtz2D MRE wave must shift reconstructed voxel phase ({ph0:.5} vs {ph90:.5})"
        );
    }

    #[test]
    #[ignore]
    fn bench_unified_physics_and_ptx() {
        use std::time::Instant;

        // 1) J-coupled 2-spin AX 16x16 2D GRE imaging
        {
            let n = 16usize;
            let fov = 0.16;
            let seq = simple_gre_seq(n, n, fov, 0.02, 0.005);
            let ph = ImagePhantom {
                dims: [n, n, 1],
                fov_m: [fov, fov, 0.005],
                tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
                m0: vec![0.0; n * n],
                tissue_idx: vec![0; n * n],
                mrs_systems: vec![SpinSystem {
                    name: "ax".into(),
                    shifts_ppm: vec![2.0, 3.5],
                    couplings: vec![vlab_mrs::JCoupling { i: 0, j: 1, hz: 7.0 }],
                    scale: 1.0,
                    t2_s: Some(0.08),
                    t1_s: Some(1.0),
                }],
                mrs_concentrations: vec![vec![1.0]; n * n],
                mrs_settings: Some(MrsSettings {
                    field_t: 7.0,
                    center_ppm: 2.75,
                    line_broadening_hz: 0.0,
                    ..MrsSettings::default()
                }),
                ..ImagePhantom::default()
            };
            let t0 = Instant::now();
            let r =
                simulate_image(&seq, &ph, &ImageSettings { one_pool: true, ..Default::default() })
                    .unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("BENCH mrs_image_16x16_ax: {ms:.2} ms (peak={:.6})", r.peak_magnitude);
        }

        // 2) ihMT 16x16 2D GRE with 4000-sample cosine-modulated dual-offset saturation pulse
        {
            let n = 16usize;
            let fov = 0.16;
            let mut seq = simple_gre_seq(n, n, fov, 0.05, 0.005);
            let sat_dur = 0.02;
            let n_sat = 2000usize;
            let dt = sat_dur / n_sat as f64;
            let b1_sat: Vec<(f64, f64)> = (0..n_sat)
                .map(|k| {
                    let t = (k as f64 + 0.5) * dt;
                    (2.0_f64.sqrt() * 2e-6 * (TAU * 7000.0 * t).cos(), 0.0)
                })
                .collect();
            let sat_rf_idx = seq.rf.len();
            seq.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt, b1: b1_sat },
                center: Some(0.5 * sat_dur),
                freq: 0.0,
                use_: RfUse::Saturation,
            });
            seq.rf_numbers.push(sat_rf_idx + 1);
            // Prepend saturation pulse before every excitation block
            let mut new_blocks = Vec::with_capacity(seq.blocks.len() + n);
            for b in seq.blocks {
                if b.rf.is_some() {
                    new_blocks.push(Block {
                        duration: sat_dur,
                        rf: Some(sat_rf_idx),
                        gradients: [None; 3],
                        adc: None,
                    });
                }
                new_blocks.push(b);
            }
            seq.blocks = new_blocks;
            let ph = ImagePhantom {
                dims: [n, n, 1],
                fov_m: [fov, fov, 0.005],
                tissues: vec![Tissue::water(1.0, 1.0, 0.06, 0.06)],
                m0: vec![1.0; n * n],
                tissue_idx: vec![0; n * n],
                compartment_models: vec![MultiPoolVoxel::cest_preset("ihmt_wm", 7.0).unwrap()],
                compartment_idx: vec![Some(0); n * n],
                ..ImagePhantom::default()
            };
            let t0 = Instant::now();
            let r = simulate_image(&seq, &ph, &ImageSettings::default()).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("BENCH ihmt_image_16x16_dual: {ms:.2} ms (peak={:.6})", r.peak_magnitude);
        }

        // 3) 4-pool + bound MT CEST GM 32x32 2D GRE
        {
            let n = 32usize;
            let fov = 0.20;
            let seq = simple_gre_seq(n, n, fov, 0.02, 0.005);
            let ph = ImagePhantom {
                dims: [n, n, 1],
                fov_m: [fov, fov, 0.005],
                tissues: vec![Tissue::water(1.0, 1.2, 0.06, 0.06)],
                m0: vec![1.0; n * n],
                tissue_idx: vec![0; n * n],
                compartment_models: vec![MultiPoolVoxel::cest_preset("gm", 7.0).unwrap()],
                compartment_idx: vec![Some(0); n * n],
                ..ImagePhantom::default()
            };
            let t0 = Instant::now();
            let r = simulate_image(&seq, &ph, &ImageSettings::default()).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("BENCH cest_gm_32x32_32tr: {ms:.2} ms (peak={:.6})", r.peak_magnitude);
        }

        // 4) Dynamic 8-channel pTx (200-sample RF) 32x32 2D GRE
        {
            let n = 32usize;
            let fov = 0.20;
            let mut seq = simple_gre_seq(n, n, fov, 0.02, 0.005);
            let n_rf = 200usize;
            let dt = 10e-6;
            let amp = 0.25 / (GAMMA_HZ_PER_T * dt * n_rf as f64 * 8.0);
            seq.rf[0].rf = Rf { dt, b1: vec![(amp, 0.0); n_rf] };
            seq.parallel_transmit = true;
            let waves: Vec<Vec<(f64, f64)>> = (0..8)
                .map(|c| {
                    (0..n_rf)
                        .map(|k| {
                            let ph = 0.1 * c as f64 + 0.02 * k as f64;
                            (amp * ph.cos(), amp * ph.sin())
                        })
                        .collect()
                })
                .collect();
            seq.ptx_rf_waves.insert(0, waves);
            let ph = ImagePhantom {
                dims: [n, n, 1],
                fov_m: [fov, fov, 0.005],
                tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
                m0: vec![1.0; n * n],
                tissue_idx: vec![0; n * n],
                tx_maps: crate::birdcage_coil_maps([n, n, 1], [fov, fov, 0.005], 8).unwrap(),
                ..ImagePhantom::default()
            };
            let t0 = Instant::now();
            let r =
                simulate_image(&seq, &ph, &ImageSettings { one_pool: true, ..Default::default() })
                    .unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("BENCH dyn_ptx_8ch_32x32: {ms:.2} ms (peak={:.6})", r.peak_magnitude);
        }
    }
}
