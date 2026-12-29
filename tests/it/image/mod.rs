//! Complete 2D/3D MRI image simulation and reconstruction tests (`vlab::image`).
#![allow(unused_imports)]

use std::{collections::BTreeMap, f64::consts::PI};
use vlab::{
    GAMMA_HZ_PER_T,
    image::{
        ImagePhantom, ImageSettings, ReconMethod, birdcage_coil_maps, brain_slice, shepp_logan,
        simulate_image, sphere_phantom,
    },
    seq::{Adc, Block, RfEvent, RfUse, Sequence, Waveform},
    tissue::Tissue,
};

pub(super) fn empty_seq() -> Sequence {
    Sequence { version: (1, 5, 0), ..Sequence::default() }
}

pub(super) fn hard_pulse(flip_deg: f64, dur_s: f64, use_: RfUse) -> RfEvent {
    let b1 = (flip_deg.to_radians() / (2.0 * PI * GAMMA_HZ_PER_T * dur_s), 0.0);
    RfEvent {
        delay: 0.0,
        rf: vlab::pulse::Rf { dt: dur_s, b1: vec![b1] },
        center: Some(0.5 * dur_s),
        freq: 0.0,
        use_,
    }
}

pub(super) fn flat_grad(g_t_m: f64, dur_s: f64) -> Waveform {
    vec![(0.0, g_t_m), (dur_s, g_t_m)]
}

/// Build a clean Cartesian 2D multi-line GRE Pulseq `Sequence` covering `nx x ny` over `fov_m`.
pub(super) fn cartesian_2d_gre(
    size: [usize; 2],
    fov_m: [f64; 2],
    flip_deg: f64,
    read_dur_s: f64,
    pre_dur_s: f64,
    tr_wait_s: f64,
    mt_sat: Option<(f64, f64, f64)>, // (b1_t, dur_s, freq_hz)
) -> Sequence {
    let [nx, ny] = size;
    let mut seq = empty_seq();
    seq.definitions.insert("GradientRasterTime".into(), "1e-5".into());
    seq.definitions.insert("RadiofrequencyRasterTime".into(), "1e-5".into());

    let exc_idx = seq.rf.len();
    seq.rf.push(hard_pulse(flip_deg, 10e-6, RfUse::Excitation));

    let sat_idx = mt_sat.map(|(b1_t, dur_s, freq_hz)| {
        let idx = seq.rf.len();
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: vlab::pulse::Rf { dt: dur_s, b1: vec![(b1_t, 0.0)] },
            center: Some(0.5 * dur_s),
            freq: freq_hz,
            use_: RfUse::Saturation,
        });
        idx
    });

    // Readout gradient: dk_x = 1 / fov_x -> total span across nx samples is nx / fov_x,
    // sample spacing dwell = read_dur_s / nx -> gamma * Gx * dwell = 1 / fov_x.
    let dwell = read_dur_s / nx as f64;
    let gx_read = 1.0 / (GAMMA_HZ_PER_T * fov_m[0] * dwell);
    let gx_read_idx = seq.gradients.len();
    seq.gradients.push(flat_grad(gx_read, read_dur_s));

    // Prephaser shifts k_x to -(nx / 2) / fov_x at the centre of the first ADC sample (dwell / 2).
    let target_kx0 = -((nx / 2) as f64) / fov_m[0] - 0.5 / fov_m[0];
    let gx_pre = target_kx0 / (GAMMA_HZ_PER_T * pre_dur_s);
    let gx_pre_idx = seq.gradients.len();
    seq.gradients.push(flat_grad(gx_pre, pre_dur_s));

    let adc_idx = seq.adc.len();
    seq.adc.push(Adc { samples: nx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });

    // Spoiler at end of each line (strong z gradient so transverse decays or resets cleanly via long TR).
    let gz_spoil = seq.gradients.len();
    seq.gradients.push(flat_grad(0.05, 1e-3));

    for iy in 0..ny {
        let ky = (iy as f64 - (ny / 2) as f64) / fov_m[1];
        let gy = ky / (GAMMA_HZ_PER_T * pre_dur_s);
        let gy_idx = seq.gradients.len();
        seq.gradients.push(flat_grad(gy, pre_dur_s));

        if let Some(si) = sat_idx {
            let sdur = seq.rf[si].rf.duration();
            seq.blocks.push(Block {
                duration: sdur,
                rf: Some(si),
                gradients: [None, None, None],
                adc: None,
            });
        }
        // Excitation
        seq.blocks.push(Block {
            duration: 10e-6,
            rf: Some(exc_idx),
            gradients: [None, None, None],
            adc: None,
        });
        // Prephaser + phase encode
        seq.blocks.push(Block {
            duration: pre_dur_s,
            rf: None,
            gradients: [Some(gx_pre_idx), Some(gy_idx), None],
            adc: None,
        });
        // Readout
        seq.blocks.push(Block {
            duration: read_dur_s,
            rf: None,
            gradients: [Some(gx_read_idx), None, None],
            adc: Some(adc_idx),
        });
        // Spoiler + TR recovery wait
        seq.blocks.push(Block {
            duration: 1e-3,
            rf: None,
            gradients: [None, None, Some(gz_spoil)],
            adc: None,
        });
        if tr_wait_s > 0.0 {
            seq.blocks.push(Block {
                duration: tr_wait_s,
                rf: None,
                gradients: [None, None, None],
                adc: None,
            });
        }
    }
    seq
}

/// Build a 2D radial-spoke Pulseq `Sequence` (`n_spokes` spokes x `n_read` samples).
pub(super) fn radial_2d_gre(n_spokes: usize, n_read: usize, fov_m: f64, flip_deg: f64) -> Sequence {
    let mut seq = empty_seq();
    seq.definitions.insert("GradientRasterTime".into(), "1e-5".into());
    let exc_idx = seq.rf.len();
    seq.rf.push(hard_pulse(flip_deg, 10e-6, RfUse::Excitation));

    let read_dur = 0.8e-3;
    let pre_dur = 0.4e-3;
    let dwell = read_dur / n_read as f64;
    let g_read = 1.0 / (GAMMA_HZ_PER_T * fov_m * dwell);
    let k0 = -((n_read / 2) as f64 + 0.5) / fov_m;
    let g_pre = k0 / (GAMMA_HZ_PER_T * pre_dur);

    let adc_idx = seq.adc.len();
    seq.adc.push(Adc { samples: n_read, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });

    for s in 0..n_spokes {
        let ang = PI * s as f64 / n_spokes as f64;
        let (sn, co) = ang.sin_cos();
        let gx_p = seq.gradients.len();
        seq.gradients.push(flat_grad(g_pre * co, pre_dur));
        let gy_p = seq.gradients.len();
        seq.gradients.push(flat_grad(g_pre * sn, pre_dur));
        let gx_r = seq.gradients.len();
        seq.gradients.push(flat_grad(g_read * co, read_dur));
        let gy_r = seq.gradients.len();
        seq.gradients.push(flat_grad(g_read * sn, read_dur));

        seq.blocks.push(Block {
            duration: 10e-6,
            rf: Some(exc_idx),
            gradients: [None; 3],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: pre_dur,
            rf: None,
            gradients: [Some(gx_p), Some(gy_p), None],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: read_dur,
            rf: None,
            gradients: [Some(gx_r), Some(gy_r), None],
            adc: Some(adc_idx),
        });
        seq.blocks.push(Block { duration: 10.0, rf: None, gradients: [None; 3], adc: None });
    }
    seq
}

/// `S_c(k) = sum_r m0(r) C_c(r) exp(-2 pi i (k.r + B0(r) t))`, term by term.
pub(super) fn direct_kspace(
    ph: &ImagePhantom,
    k: &[[f64; 3]],
    times_s: &[f64],
) -> Vec<Vec<[f64; 2]>> {
    let [nx, ny, nz] = ph.dims;
    let coils = ph.coil_maps.len().max(1);
    let mut out = vec![vec![[0.0; 2]; coils]; k.len()];
    for i in (0..nx * ny * nz).filter(|&i| ph.m0[i] > 0.0) {
        let r = ph.voxel_center_m(i % nx, i / nx % ny, i / (nx * ny));
        let b0 = ph.b0_hz.get(i).copied().unwrap_or(0.0);
        for (j, (row, q)) in out.iter_mut().zip(k).enumerate() {
            let t = times_s.get(j).copied().unwrap_or(0.0);
            let turn = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + b0 * t;
            let (s, c) = (-2.0 * PI * turn).sin_cos();
            for (h, v) in row.iter_mut().enumerate() {
                let m = ph.coil_maps.get(h).map_or([1.0, 0.0], |map| map[i]);
                v[0] += ph.m0[i] * (c * m[0] - s * m[1]);
                v[1] += ph.m0[i] * (c * m[1] + s * m[0]);
            }
        }
    }
    out
}

pub(super) fn disk(n: usize, fov: f64) -> ImagePhantom {
    sphere_phantom([n, n, 1], [fov, fov, 5e-3], 0.3 * fov, Tissue::water(1.0, 0.3, 0.3, 0.3))
        .unwrap()
}

/// Mean inside the object and root-mean-square error over the whole image, truth `m0`.
pub(super) fn against_truth(ph: &ImagePhantom, mag: &[f64]) -> (f64, f64) {
    let inside: Vec<f64> =
        mag.iter().zip(&ph.m0).filter(|(_, m)| **m > 0.0).map(|(a, _)| *a).collect();
    let mean = inside.iter().sum::<f64>() / inside.len() as f64;
    let sq: f64 = mag.iter().zip(&ph.m0).map(|(a, m)| (a - m).powi(2)).sum();
    (mean, (sq / mag.len() as f64).sqrt())
}

pub(super) fn one_pool(recon: ReconMethod) -> ImageSettings {
    ImageSettings { one_pool: true, recon, ..Default::default() }
}

pub(super) fn one_voxel(tissue: Tissue) -> ImagePhantom {
    ImagePhantom {
        dims: [1; 3],
        fov_m: [1e-3; 3],
        tissues: vec![tissue],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    }
}

pub(super) fn block(duration: f64, rf: Option<usize>, adc: Option<usize>) -> Block {
    Block { duration, rf, gradients: [None; 3], adc }
}

mod advanced;
mod forward;
mod realism;
mod recon;
