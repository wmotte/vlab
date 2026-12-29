//! Magnetic Resonance Elastography (MRE):
//! - [`meg`]: exact complex motion-encoding gradient (MEG) sensitivity,
//! - [`extract`]: multi-offset complex wave-field extraction,
//! - [`forward`]: 2D heterogeneous viscoelastic Helmholtz forward solver,
//! - [`invert`]: 2D/3D direct & curl viscoelastic Helmholtz elastogram inversion,
//! - [`weak`]: one modulus per region of known outline, from the weak form,
//! - [`unwrap`]: exact 2D DCT-II Poisson phase unwrapping and multi-frequency k-MDEV.
//!
//! All quantities use SI units (metres, seconds, hertz, pascals, kg/m^3, radians).

#![forbid(unsafe_code)]

mod extract;
mod fit;
mod forward;
mod quality;
pub use fit::{Fit, FitSpec, Observation, fit_fields};
pub use quality::{Orientation, Quality, QualitySpec, quality};
mod invert;
mod meg;
pub mod navier3d;
mod unwrap;
mod weak;

pub use extract::{ExtractedWave, PhaseSign, extract_wave_field};
pub use forward::{Helmholtz2DSpec, WaveField2D, solve_helmholtz_2d};
pub use invert::{
    Elastogram, HelmholtzInversionSpec, RegionModulus, curl_laplacian_noise_gain,
    directional_filter_3d, directional_helmholtz_inversion, helmholtz_inversion,
    helmholtz_inversion_curl, helmholtz_inversion_curl_3d, region_moduli,
};
pub use meg::{EncodingWindow, meg_encoding_efficiency};
pub use navier3d::{Navier3DSpec, WaveField3D, solve_navier_3d};
pub use unwrap::{
    Unwrap3DResult, Unwrap3DSpec, UnwrapMode, WrapReport, detect_phase_wraps, kmdev_inversion,
    unwrap_phase_2d, unwrap_phase_3d,
};
pub use vlab_hardware::motion::{ShearWaveSpec, viscoelastic_wavenumber};
pub use weak::{WeakModuli, WeakSpec, region_moduli_weak};

#[cfg(test)]
mod tests {
    use super::*;

    /// Shear waves in three directions through uniform gel, with white noise of `noise` per component.
    fn noisy(dims: [usize; 3], h: [f64; 3], g: f64, f: f64, noise: f64) -> Vec<[[f64; 2]; 3]> {
        let k = std::f64::consts::TAU * f / (g / 1000.0).sqrt();
        let mut seed = 7_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963);
            ((seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 6.0_f64.sqrt() * noise
        };
        (0..dims.iter().product())
            .map(|i| {
                let at = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
                [1, 2, 0].map(|a| {
                    // The discrete wavenumber, so that only the noise can move the outcome.
                    let kh = 2.0 * (k * h[a] / 2.0).asin();
                    let (s, c) = (kh * at[a] as f64).sin_cos();
                    [c + draw(), -s + draw()]
                })
            })
            .collect()
    }

    #[test]
    fn the_modulus_of_a_region_is_free_of_the_noise_that_softens_a_map() {
        let (dims, h, g, f) = ([40, 40, 30], [0.003, 0.003, 0.0025], 8000.0, 40.0);
        let n = dims.iter().product();
        let spec = |noise: f64| HelmholtzInversionSpec {
            dims,
            voxel_m: h,
            freq_hz: f,
            density_kg_m3: 1000.0,
            smooth_sigma_vox: 1.0,
            laplacian_floor_rel: 0.0,
            noise_m: Some(noise),
        };
        // Uniform numbers of variance `noise^2 / 2` in both parts: `noise` is the complex RMS.
        for noise in [0.0, 0.08] {
            let u = noisy(dims, h, g, f, noise);
            let labels = vec![1; n];
            let r = &region_moduli(&spec(noise), &u, &labels, None).unwrap()[0];
            let got = r.modulus_pa.unwrap();
            assert!((got[0] / g - 1.0).abs() < 0.03, "noise {noise}: {got:?}");
            assert!(got[1].abs() < 0.03 * g, "noise {noise}: {got:?}");
            let plain =
                region_moduli(&spec(0.0), &u, &labels, None).unwrap()[0].modulus_pa.unwrap();
            assert_eq!(plain[0] < 0.8 * g, noise > 0.0, "without correction {plain:?}");
        }
        // Only noise: the predicted power explains all of it, smoothing included.
        let pure: Vec<_> = noisy(dims, h, g, f, 1.0)
            .iter()
            .zip(noisy(dims, h, g, f, 0.0))
            .map(|(a, b)| [0, 1, 2].map(|c| [a[c][0] - b[c][0], a[c][1] - b[c][1]]))
            .collect();
        let r = &region_moduli(&spec(1.0), &pure, &vec![1; n], None).unwrap()[0];
        assert!((r.noise_share - 1.0).abs() < 0.05, "{r:?}");
        let map = helmholtz_inversion_curl_3d(&spec(1.0), &pure, None).unwrap();
        let used: Vec<f64> =
            (0..n).filter(|&i| map.valid[i]).map(|i| map.laplacian_snr[i]).collect();
        let rms = (used.iter().map(|v| v * v).sum::<f64>() / used.len() as f64).sqrt();
        assert!((rms - 1.0).abs() < 0.03, "Laplacian over its noise {rms}");
        assert!(region_moduli(&spec(1.0), &pure, &[1], None).is_err());
    }

    #[test]
    fn the_directional_inversion_knows_the_shape_of_a_voxel_and_checks_its_input() {
        // A standing wave at 45 degrees in voxels of 1 x 4 mm, with a whole number of waves along
        // both axes. The filter must find its direction in metres.
        let (dims, voxel_m) = ([64, 16, 1], [1e-3, 4e-3, 1e-3]);
        let k = std::f64::consts::TAU * 2.0 / 64e-3;
        let wave = |sign: f64| -> Vec<[f64; 2]> {
            (0..64 * 16)
                .map(|i| {
                    let (x, y) = ((i % 64) as f64 * 1e-3, (i / 64) as f64 * 4e-3);
                    let (s, c) = (sign * k * (x + y)).sin_cos();
                    [c, s]
                })
                .collect()
        };
        let one = wave(1.0);
        // Direction 1 of 8 lies at 45 degrees: the whole wave passes, and nothing at 135 degrees.
        let parts = crate::invert::directional_parts(&one, dims, voxel_m, 8).unwrap();
        let size = |p: &[[f64; 2]]| p.iter().map(|v| v[0].hypot(v[1])).sum::<f64>() / 1024.0;
        assert!((size(&parts[1]) - 1.0).abs() < 1e-9, "{}", size(&parts[1]));
        assert!(size(&parts[3]) < 1e-9 && size(&parts[5]) < 1e-9, "{}", size(&parts[3]));

        let u: Vec<[[f64; 2]; 3]> = (one.iter().zip(wave(-1.0)))
            .map(|(a, b)| [[0.0; 2], [0.0; 2], [a[0] + b[0], a[1] + b[1]]])
            .collect();
        let g = 1000.0 * (std::f64::consts::TAU * 60.0).powi(2) / (2.0 * k * k);
        let spec = HelmholtzInversionSpec {
            dims,
            voxel_m,
            freq_hz: 60.0,
            density_kg_m3: 1000.0,
            smooth_sigma_vox: 0.0,
            laplacian_floor_rel: 0.05,
            noise_m: None,
        };
        let el = directional_helmholtz_inversion(&spec, &u, 8).unwrap();
        // The discrete Laplacian of this wave is known, so the stiffness is as well.
        let lap = |h: f64| 2.0 * (1.0 - (k * h).cos()) / (h * h);
        let seen = g * 2.0 * k * k / (lap(1e-3) + lap(4e-3));
        for i in (0..1024).filter(|&i| el.valid[i]) {
            assert!((el.storage_modulus_pa[i] / seen - 1.0).abs() < 1e-9);
        }
        assert_eq!(el.valid.iter().filter(|&&v| v).count(), 62 * 14);
        // The warnings of the other inversions, which this one never gave.
        assert!(el.warnings.iter().any(|w| w.contains("noise_m")), "{:?}", el.warnings);

        let refused = |s: &HelmholtzInversionSpec, u: &[[[f64; 2]; 3]], n: usize| {
            directional_helmholtz_inversion(s, u, n).is_err()
        };
        let mut bad = u.clone();
        bad[5][2][0] = f64::NAN;
        assert!(refused(&spec, &bad, 8) && refused(&spec, &u, 0) && refused(&spec, &u, 65));
        // A voxel of nothing gave a stiffness of zero, a negative density a negative one.
        assert!(refused(&HelmholtzInversionSpec { voxel_m: [0.0; 3], ..spec }, &u, 8));
        assert!(refused(&HelmholtzInversionSpec { density_kg_m3: -1.0, ..spec }, &u, 8));
        assert!(refused(&HelmholtzInversionSpec { noise_m: Some(1e-7), ..spec }, &u, 8));
    }
}
