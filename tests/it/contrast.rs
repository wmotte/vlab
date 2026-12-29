//! Tests for the contrasts that `vlab::compartment` gets from exchange and from walls:
//!
//! - CEST: the z-spectrum of water with an exchanging solute, against a plain integration of the
//!   Bloch-McConnell equations written here, with the sign of the frequency checked two ways,
//! - spin-lock: the decay under a locking pulse against the same integration, and its rate
//!   against the formula for R1rho with exchange,
//! - several fibre directions in one voxel: linear against spherical diffusion encoding,
//! - restricted diffusion in a sphere and a cylinder: against the Gaussian-phase formulas with
//!   many terms, and against a random walk between reflecting walls.
//!
//! Every margin below was fixed from the accuracy of its reference before the simulator ran.

use crate::common;

use common::{Builder, VOXEL, mag};
use std::{f64::consts::PI, path::Path};
use vlab::{
    GAMMA, GAMMA_HZ_PER_T,
    compartment::{
        self, HZ_PER_PPM, Lineshape, PresetOptions, Restriction, Settings as CSettings, Shape,
        VoxelModel, WaterExchange, WaterPool, sphere_axes,
    },
    pulse::Rf,
    seq::{RfUse, Sequence, Waveform},
};

type Vec3 = [f64; 3];

fn once() -> CSettings {
    CSettings { cycles: Some(1), ..Default::default() }
}

fn water(name: &str, fraction: f64, t1: f64, t2: f64) -> WaterPool {
    WaterPool {
        name: name.into(),
        fraction,
        t1,
        t2,
        t2star: t2,
        freq_offset_hz: 0.0,
        diffusion: [[0.0; 3]; 3],
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    }
}

fn voxel(name: &str, water: Vec<WaterPool>, water_exchange: Vec<WaterExchange>) -> VoxelModel {
    VoxelModel {
        name: name.into(),
        m0: 1.0,
        water,
        bound: vec![],
        water_exchange,
        bound_exchange: vec![],
    }
}

// ---------------------------------------------------------------------------
// Water with one exchanging solute: a second model, written without the simulator
// ---------------------------------------------------------------------------

/// Bulk water and a solute that swaps protons with it.
#[derive(Clone, Copy)]
struct Solution {
    /// Solute protons per water proton.
    ratio: f64,
    /// Rate from solute to water, in 1/s.
    k: f64,
    /// How far the solute resonates above the water, in Hz.
    shift: f64,
    r1: f64,
    r2_water: f64,
    r2_solute: f64,
}

impl Solution {
    fn rest(&self) -> [f64; 6] {
        let total = 1.0 + self.ratio;
        [0.0, 0.0, 1.0 / total, 0.0, 0.0, self.ratio / total]
    }

    fn model(&self) -> VoxelModel {
        let rest = self.rest();
        let mut solute = water("solute", rest[5], 1.0 / self.r1, 1.0 / self.r2_solute);
        solute.freq_offset_hz = self.shift;
        voxel(
            "solution",
            vec![water("water", rest[2], 1.0 / self.r1, 1.0 / self.r2_water), solute],
            vec![WaterExchange { from: 1, to: 0, rate: self.k }],
        )
    }

    /// Bloch-McConnell equations in the frame of a pulse of `w1` rad/s along x that lies
    /// `pulse_hz` above the water.
    fn slope(&self, m: &[f64; 6], w1: f64, pulse_hz: f64) -> [f64; 6] {
        let rest = self.rest();
        let back = self.k * self.ratio; // water to solute, from detailed balance
        let mut d = [0.0; 6];
        for (pool, (shift, r2)) in
            [(0.0, self.r2_water), (self.shift, self.r2_solute)].into_iter().enumerate()
        {
            let o = 3 * pool;
            let off = 2.0 * PI * (shift - pulse_hz);
            d[o] = -off * m[o + 1] - r2 * m[o];
            d[o + 1] = off * m[o] - w1 * m[o + 2] - r2 * m[o + 1];
            d[o + 2] = w1 * m[o + 1] - self.r1 * (m[o + 2] - rest[o + 2]);
        }
        for axis in 0..3 {
            let flow = self.k * m[3 + axis] - back * m[axis];
            d[axis] += flow;
            d[3 + axis] -= flow;
        }
        d
    }

    /// Fourth-order Runge-Kutta over `time`, in steps of at most 2 microseconds.
    fn run(&self, mut m: [f64; 6], w1: f64, pulse_hz: f64, time: f64) -> [f64; 6] {
        let steps = (time / 2e-6).ceil().max(1.0) as usize;
        let h = time / steps as f64;
        let nudge = |m: &[f64; 6], d: &[f64; 6], f: f64| {
            let mut out = *m;
            for i in 0..6 {
                out[i] += f * d[i];
            }
            out
        };
        for _ in 0..steps {
            let k1 = self.slope(&m, w1, pulse_hz);
            let k2 = self.slope(&nudge(&m, &k1, h / 2.0), w1, pulse_hz);
            let k3 = self.slope(&nudge(&m, &k2, h / 2.0), w1, pulse_hz);
            let k4 = self.slope(&nudge(&m, &k3, h), w1, pulse_hz);
            for i in 0..6 {
                m[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        m
    }
}

/// A block pulse of `b1` tesla that lies `shift_hz` above the centre frequency, as Pulseq
/// writes it: `exp(+2 pi i f t)`.
fn shifted_block(b1: f64, shift_hz: f64, duration: f64, dt: f64) -> Rf {
    let n = (duration / dt).round() as usize;
    let samples = (0..n)
        .map(|i| {
            let (s, c) = (2.0 * PI * shift_hz * (i as f64 + 0.5) * dt).sin_cos();
            (b1 * c, b1 * s)
        })
        .collect();
    Rf { dt, b1: samples }
}

const CRUSH: f64 = 2e-3;

/// Saturation, a crusher, then an instant 90 degree pulse that reads what is left along z.
fn saturate_and_read(pulse: Rf, shift_hz: f64) -> Sequence {
    Builder::new()
        .rf_event(pulse, shift_hz, RfUse::Preparation)
        .spoil(CRUSH, 8.0)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .read()
        .finish()
}

#[test]
fn cest_z_spectrum_matches_bloch_mcconnell() {
    // Amide-like protons 3.5 ppm above the water, saturated for 2 s with 1 microtesla.
    let liquid = Solution {
        ratio: 0.002,
        k: 280.0,
        shift: 3.5 * HZ_PER_PPM,
        r1: 0.5,
        r2_water: 1.0 / 0.055,
        r2_solute: 1.0 / 0.020,
    };
    let model = liquid.model();
    let rest = liquid.rest();
    let (b1, t_sat, dt) = (1e-6, 2.0, 10e-6);
    let w1 = GAMMA * b1;

    // A pulse made of 10 microsecond samples is weaker than the ideal one by the factor
    // sinc(f dt), at most 4e-4 here, and the reference is good to 1e-5. Margin: 1e-3 of the
    // resting magnetisation of each pool.
    let margin = 1e-3;
    let mut z = Vec::new();
    for ppm in [-5.0, -3.5, -2.0, -0.5, 0.5, 2.0, 3.5, 5.0] {
        let shift = ppm * HZ_PER_PPM;
        let reference = liquid.run(liquid.run(rest, w1, shift, t_sat), 0.0, shift, CRUSH);
        let seq = saturate_and_read(shifted_block(b1, shift, t_sat, dt), shift);
        let out = compartment::simulate(&seq, &model, &once()).unwrap();
        // The instant pulse turns what each pool kept along z into its signal.
        for (pool, at) in [(0, 2), (1, 5)] {
            let (got, want) = (mag(out.compartments[pool][0]) / rest[at], reference[at] / rest[at]);
            assert!(
                (got - want).abs() < margin,
                "{ppm} ppm, pool {pool}: Mz/M0 = {got:.5}, Bloch-McConnell gives {want:.5}"
            );
        }
        let signal = mag(out.total[0]);
        assert!((signal - (reference[2] + reference[5])).abs() < margin, "{ppm} ppm: {signal}");
        z.push((ppm, signal));
    }
    let at = |ppm: f64| z.iter().find(|p| p.0 == ppm).unwrap().1;
    // The dip sits on the side of the solute, and it is deep: about a quarter of the signal.
    let asymmetry = at(-3.5) - at(3.5);
    assert!(asymmetry > 0.15, "asymmetry at 3.5 ppm: {asymmetry:.4}");

    // The same solute below the water puts the dip on the other side.
    let mirrored = Solution { shift: -liquid.shift, ..liquid }.model();
    let below = |ppm: f64| {
        let shift = ppm * HZ_PER_PPM;
        let seq = saturate_and_read(shifted_block(b1, shift, t_sat, dt), shift);
        mag(compartment::simulate(&seq, &mirrored, &once()).unwrap().total[0])
    };
    assert!((below(3.5) - at(-3.5)).abs() < 1e-6 && (below(-3.5) - at(3.5)).abs() < 1e-6);

    // A pulse at the centre frequency in a field that is 3.5 ppm too low lies 3.5 ppm above the
    // water as well. `Settings::b0` counts how far the spins lie above the centre frequency.
    let on_centre = saturate_and_read(Rf { dt: t_sat / 8.0, b1: vec![(b1, 0.0); 8] }, 0.0);
    for ppm in [3.5, -3.5] {
        let set = CSettings { b0: -ppm * HZ_PER_PPM, ..once() };
        let got = mag(compartment::simulate(&on_centre, &model, &set).unwrap().total[0]);
        assert!((got - at(ppm)).abs() < margin, "field route at {ppm} ppm: {got} vs {}", at(ppm));
    }
}

#[test]
fn cest_presets_show_noe_amide_and_glutamate() {
    let csv = Path::new("data/compartments.csv");
    // The pulse stays at the centre frequency and the field moves, see the test above.
    let z = |model: &VoxelModel, ppm: f64, b1: f64, t_sat: f64| {
        let seq = saturate_and_read(Rf { dt: t_sat, b1: vec![(b1, 0.0)] }, 0.0);
        let set = CSettings { b0: -ppm * HZ_PER_PPM, ..once() };
        let rest = saturate_and_read(Rf { dt: t_sat, b1: vec![(0.0, 0.0)] }, 0.0);
        mag(compartment::simulate(&seq, model, &set).unwrap().total[0])
            / mag(compartment::simulate(&rest, model, &set).unwrap().total[0])
    };
    for name in ["cest_gm", "cest_wm"] {
        let load = |scale: f64| {
            let opts = PresetOptions { target_scale: scale, ..Default::default() };
            compartment::load_preset(csv, name, opts).unwrap()
        };
        let model = load(1.0);
        assert_eq!(
            model.water.iter().map(|w| w.name.as_str()).collect::<Vec<_>>(),
            ["water", "amide", "noe", "glutamate"]
        );
        // The pool sizes in the table count against the bulk water.
        let bulk = model.water[0].fraction;
        let ratio = |i: usize| model.water[i].fraction / bulk;
        let (amide, noe) = if name == "cest_gm" { (0.00025, 0.0118) } else { (0.00022, 0.0239) };
        assert!((ratio(1) - amide).abs() < 1e-12 && (ratio(2) - noe).abs() < 1e-12);
        assert!((model.water[1].freq_offset_hz - 3.5 * HZ_PER_PPM).abs() < 1e-9);
        assert!((model.water[2].freq_offset_hz + 3.5 * HZ_PER_PPM).abs() < 1e-9);

        // At 1 microtesla the NOE pool below the water outweighs the amides above it, so the
        // asymmetry at 3.5 ppm is negative. Liu 2013 reports that for both tissues.
        let low = z(&model, 3.5, 1e-6, 4.0) - z(&model, -3.5, 1e-6, 4.0);
        assert!(low > 0.0, "{name}: Z(+3.5) - Z(-3.5) = {low:.4} at 1 uT");

        // With 3.6 microtesla for 1 s, as in Cai 2012, more glutamate deepens the dip at 3 ppm.
        let glu_cest = |m: &VoxelModel| {
            let (up, down) = (z(m, 3.0, 3.6e-6, 1.0), z(m, -3.0, 3.6e-6, 1.0));
            (down - up) / down
        };
        let (base, more) = (glu_cest(&model), glu_cest(&load(1.5)));
        assert!(more > base + 0.002, "{name}: GluCEST {base:.4} -> {more:.4} with +50% glutamate");
        // Printed for the documentation: run with `--nocapture`.
        let millimolar = if name == "cest_gm" { 10.0 } else { 6.25 };
        println!(
            "{name}: Z asymmetry at 3.5 ppm and 1 uT = {:+.4}; GluCEST at 3 ppm = {:.2}%, \
             {:.2}% per mM",
            -low,
            100.0 * base,
            100.0 * (more - base) / (0.5 * millimolar)
        );
    }
}

#[test]
fn spin_lock_decay_follows_exchange() {
    // Glutamate-like protons: 3 ppm above the water, 2000 exchanges per second, same T1 and T2
    // as the water so that the formula below applies.
    let liquid = Solution {
        ratio: 0.003,
        k: 2000.0,
        shift: 3.0 * HZ_PER_PPM,
        r1: 0.5,
        r2_water: 1.0 / 0.055,
        r2_solute: 1.0 / 0.055,
    };
    let model = liquid.model();
    let rest = liquid.rest();
    let delta = 2.0 * PI * liquid.shift;
    let share = liquid.ratio / (1.0 + liquid.ratio);

    let mut rates = Vec::new();
    for lock_hz in [100.0, 500.0, 2000.0] {
        let b1 = lock_hz / GAMMA_HZ_PER_T;
        let mut signal = Vec::new();
        for t_lock in [30e-3, 60e-3] {
            // 90 degrees about x, then a locking pulse along y, then read at once.
            let lock = Rf { dt: t_lock / 4.0, b1: vec![(0.0, b1); 4] };
            let seq = Builder::new()
                .pulse(90.0, 0.0, RfUse::Excitation)
                .rf_event(lock, 0.0, RfUse::Preparation)
                .read()
                .finish();
            let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0]);
            // In the reference the lock lies along x, and so does the magnetisation at the start.
            let start = [rest[2], 0.0, 0.0, rest[5], 0.0, 0.0];
            let m = liquid.run(start, 2.0 * PI * lock_hz, 0.0, t_lock);
            let want = (m[0] + m[3]).hypot(m[1] + m[4]);
            // The steps of the simulator and of the reference are both good to 1e-5.
            assert!(
                (got / want - 1.0).abs() < 1e-3,
                "{lock_hz} Hz, {t_lock} s: {got:.6} vs Bloch-McConnell {want:.6}"
            );
            signal.push(got);
        }
        let r1rho = (signal[0] / signal[1]).ln() / 30e-3;
        // On resonance R1rho = R2 + Rex, with Rex = p k delta^2 / (delta^2 + w1^2 + k^2) for a
        // small share p of exchanging protons (Trott and Palmer 2002). Against the slowest
        // eigenvalue of the full equations this form is within 1% of Rex for these numbers, so
        // the margin is 2% of Rex.
        let w1 = 2.0 * PI * lock_hz;
        let rex = share * liquid.k * delta * delta / (delta * delta + w1 * w1 + liquid.k.powi(2));
        assert!(
            (r1rho - liquid.r2_water - rex).abs() < 0.02 * rex,
            "{lock_hz} Hz: R1rho = {r1rho:.4}, formula {:.4}",
            liquid.r2_water + rex
        );
        rates.push(r1rho);
    }
    // Dispersion: a stronger lock leaves less of the exchange.
    assert!(rates[0] > rates[1] + 0.5 && rates[1] > rates[2] + 0.5, "R1rho: {rates:?}");
}

// ---------------------------------------------------------------------------
// Several directions in one voxel
// ---------------------------------------------------------------------------

/// Three bipolar gradient pairs after one excitation, each along its own direction. Every pair
/// refocuses itself before the next one starts, so the b-tensor is the sum of three tensors
/// `b_pair * n n^T`: along three perpendicular axes that is spherical encoding, three times the
/// same axis is linear encoding with the same timing.
fn three_pairs(directions: [Vec3; 3], g: f64, lobe: f64) -> Sequence {
    let mut b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation);
    for n in directions {
        let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let along = n.map(|x| g * x / norm);
        b = b.grad_const(lobe, along).grad_const(lobe, along.map(|x| -x));
    }
    b.read().finish()
}

fn quad(n: Vec3, d: &[[f64; 3]; 3]) -> f64 {
    let norm2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| n[i] * d[i][j] * n[j])
        .sum::<f64>()
        / norm2
}

/// Error function, from its series; exact to rounding for the small arguments used here.
fn erf(x: f64) -> f64 {
    let (mut sum, mut term) = (x, x);
    for n in 1..60 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    2.0 / PI.sqrt() * sum
}

#[test]
fn linear_and_spherical_encoding_tell_dispersed_fibres_from_round_cells() {
    let (t1, t2, lobe) = (1.0_f64, 0.08_f64, 8e-3_f64);
    // b = 1 ms/um^2 in total, a third from each pair: b_pair = (2/3) (gamma g)^2 lobe^3.
    let b_pair = 1e9 / 3.0;
    let g = (1.5 * b_pair / lobe.powi(3)).sqrt() / GAMMA;
    let decay = (-6.0 * lobe / t2).exp();

    // 60% of the water in thin fibres that point every way (2 um^2/ms along, none across), 40%
    // free with the same mean diffusivity of 2/3 um^2/ms.
    let (d_fibre, share) = (2.0, 0.6);
    let mut pools = Vec::new();
    for (i, (axis, weight)) in sphere_axes().into_iter().enumerate() {
        let mut pool = water(&format!("fibre_{i}"), share * weight, t1, t2);
        pool.diffusion = WaterPool::aniso_diffusion(d_fibre, 0.0, axis);
        pools.push(pool);
    }
    let mut free = water("free", 1.0 - share, t1, t2);
    free.diffusion = WaterPool::iso_diffusion(d_fibre / 3.0);
    pools.push(free.clone());
    let fibres = voxel("fibres", pools, vec![]);

    // The twin: the same mean diffusivity, but nothing that is anisotropic on any scale.
    let mut round = free;
    round.fraction = 1.0;
    let round = voxel("round", vec![round], vec![]);

    let frame = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let run = |seq: &Sequence, model: &VoxelModel| {
        mag(compartment::simulate(seq, model, &once()).unwrap().total[0])
    };
    let expected = |model: &VoxelModel, directions: [Vec3; 3]| -> f64 {
        model
            .water
            .iter()
            .map(|w| {
                let b_d: f64 = directions.iter().map(|n| b_pair * quad(*n, &w.diffusion)).sum();
                w.fraction * (-b_d).exp()
            })
            .sum::<f64>()
            * decay
    };

    // Each pool decays as exp(-B:D); the simulator integrates that exactly. Margin 1e-5.
    let spherical = run(&three_pairs(frame, g, lobe), &fibres);
    let want = expected(&fibres, frame);
    assert!((spherical / want - 1.0).abs() < 1e-5, "spherical: {spherical} vs {want}");
    let bd = 3.0 * b_pair * d_fibre * 1e-9;
    let powder = (PI / (4.0 * bd)).sqrt() * erf(bd.sqrt());
    for n in [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.3, -0.5, 0.81]] {
        let linear = run(&three_pairs([n; 3], g, lobe), &fibres);
        let want = expected(&fibres, [n; 3]);
        assert!((linear / want - 1.0).abs() < 1e-5, "linear along {n:?}: {linear} vs {want}");
        // Sixteen axes stand in for all directions: at b D = 2 their sum is within 2.8e-4 of the
        // average over the sphere, whatever the direction of the gradient. Margin 3e-4.
        let sticks = (linear / decay - (1.0 - share) * (-bd / 3.0).exp()) / share;
        assert!((sticks / powder - 1.0).abs() < 3e-4, "along {n:?}: {sticks} vs powder {powder}");
        // Fibres lose less signal under linear than under spherical encoding.
        assert!(linear > spherical * 1.05, "linear {linear} vs spherical {spherical}");
    }
    // Without anything anisotropic the two encodings give the same signal.
    let (lin, sph) = (
        run(&three_pairs([[0.0, 0.0, 1.0]; 3], g, lobe), &round),
        run(&three_pairs(frame, g, lobe), &round),
    );
    assert!((lin / sph - 1.0).abs() < 1e-9, "round cells: linear {lin} vs spherical {sph}");
}

#[test]
fn microstructure_presets_have_the_geometry_they_name() {
    let csv = Path::new("data/compartments.csv");
    let grey = compartment::load_preset(csv, "micro_gm", PresetOptions::default()).unwrap();
    assert_eq!(grey.water.len(), 18);
    let neurites: f64 = grey.water[..16].iter().map(|w| w.fraction).sum();
    assert!((neurites - 0.075).abs() < 1e-12);
    // Mean diffusivity of the neurites: a third of the value along them, in every direction.
    for n in [[1.0, 0.0, 0.0], [0.2, 0.9, -0.4]] {
        let mean: f64 = grey.water[..16].iter().map(|w| w.fraction * quad(n, &w.diffusion)).sum();
        assert!((mean / neurites / (2.0e-9 / 3.0) - 1.0).abs() < 1e-12);
    }
    let soma = grey.water[16].restriction.expect("the cell bodies have walls");
    assert_eq!(soma.shape, Shape::Sphere);
    assert!((soma.radius - 8.9e-6).abs() < 1e-12 && (soma.diffusivity - 3.0e-9).abs() < 1e-18);
    let balloon = compartment::load_preset(
        csv,
        "micro_gm",
        PresetOptions { target_scale: 2.0, ..Default::default() },
    )
    .unwrap();
    assert!((balloon.water[16].restriction.unwrap().radius - 17.8e-6).abs() < 1e-12);

    // Two bundles: the first along --axis, the second across it at the angle from the table.
    let axis = [1.0, 1.0, 0.0];
    let white =
        compartment::load_preset(csv, "micro_wm", PresetOptions { axis, ..Default::default() })
            .unwrap();
    let names: Vec<_> = white.water.iter().map(|w| w.name.as_str()).collect();
    assert_eq!(names, ["bundle_a_intra", "bundle_a_extra", "bundle_b_intra", "bundle_b_extra"]);
    let along = |i: usize, n: Vec3| quad(n, &white.water[i].diffusion);
    assert!((along(0, axis) - 2.2e-9).abs() < 1e-18 && along(2, axis).abs() < 1e-18);
    assert!((along(1, axis) - 1.7e-9).abs() < 1e-18 && (along(3, axis) - 0.6e-9).abs() < 1e-18);
    let share_b = white.water[2].fraction + white.water[3].fraction;
    assert!((share_b - 0.3).abs() < 1e-12);
    // A larger share for the crossing bundle; more than everything is refused.
    let more = PresetOptions { axis, target_scale: 1.5, ..Default::default() };
    let crossed = compartment::load_preset(csv, "micro_wm", more).unwrap();
    assert!((crossed.water[2].fraction + crossed.water[3].fraction - 0.45).abs() < 1e-12);
    let all = PresetOptions { target_scale: 4.0, ..Default::default() };
    assert!(compartment::load_preset(csv, "micro_wm", all).is_err());
}

// ---------------------------------------------------------------------------
// Restricted diffusion
// ---------------------------------------------------------------------------

fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) < 0.0) == (f(lo) < 0.0) { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// Derivative of the Bessel function J1, from the power series of J0 and J2.
fn j1_slope(x: f64) -> f64 {
    let series = |order: i32| {
        let mut term = (0.5 * x).powi(order) / (1..=order).map(f64::from).product::<f64>();
        let mut sum = term;
        for k in 1..200 {
            term *= -(0.25 * x * x) / (k as f64 * (k + order) as f64);
            sum += term;
        }
        sum
    };
    0.5 * (series(0) - series(2))
}

/// Eigenvalues `mu` between reflecting walls of radius 1, and the weight of each in the
/// correlation of one coordinate. Sixty terms for a sphere, eight for a cylinder: the weights
/// fall with the fourth power of `mu`.
fn wall_terms(shape: Shape) -> Vec<(f64, f64)> {
    match shape {
        Shape::Sphere => (1..=60)
            .map(|m| {
                let f = |x: f64| x * x.cos() - (1.0 - 0.5 * x * x) * x.sin();
                let mu = bisect(f, (m as f64 - 0.5) * PI, m as f64 * PI);
                (mu, 2.0 / (mu * mu * (mu * mu - 2.0)))
            })
            .collect(),
        Shape::Cylinder => {
            // One zero of J1' between each pair of these points.
            let near = [1.0, 3.5, 7.0, 10.0, 13.5, 16.5, 19.5, 22.5, 25.5];
            near.windows(2)
                .map(|w| {
                    let mu = bisect(j1_slope, w[0], w[1]);
                    (mu, 2.0 / (mu * mu * (mu * mu - 1.0)))
                })
                .collect()
        }
    }
}

/// Logarithm of the signal of two gradient pulses of `g` T/m and length `delta`, their starts
/// `big_delta` apart, between reflecting walls: Murday and Cotts (1968) for a sphere, and the
/// same form with the zeros of J1' for a cylinder (Neuman 1974).
fn murday_cotts(shape: Shape, radius: f64, d: f64, g: f64, delta: f64, big_delta: f64) -> f64 {
    let mut sum = 0.0;
    for (mu, weight) in wall_terms(shape) {
        let rate = mu * mu * d / (radius * radius);
        let bracket = 2.0 * delta
            - (2.0 + (-rate * (big_delta - delta)).exp()
                - 2.0 * (-rate * delta).exp()
                - 2.0 * (-rate * big_delta).exp()
                + (-rate * (big_delta + delta)).exp())
                / rate;
        sum += weight * radius * radius / rate * bracket;
    }
    -(GAMMA * g).powi(2) * sum
}

/// The same loss for any effective gradient `g(t)` along one axis, by small steps in time: the
/// phase of a spin is Gaussian with the variance that the correlation of its position gives.
fn gaussian_phase(shape: Shape, radius: f64, d: f64, g: impl Fn(f64) -> f64, time: f64) -> f64 {
    let steps = 40_000;
    let h = time / steps as f64;
    let mut sum = 0.0;
    for (mu, weight) in wall_terms(shape) {
        let rate = mu * mu * d / (radius * radius);
        let decay = (-rate * h).exp();
        let (mut memory, mut loss) = (0.0, 0.0);
        for i in 0..steps {
            let u = GAMMA * g((i as f64 + 0.5) * h);
            let next = memory * decay + u * (1.0 - decay) / rate;
            // Exact integral of u * memory over the step for constant u.
            loss += u * (memory * (1.0 - decay) / rate + u * (h - (1.0 - decay) / rate) / rate);
            memory = next;
        }
        sum += weight * radius * radius * loss;
    }
    -sum
}

fn cell(shape: Shape, radius: f64, d: f64, axis: Vec3, t1: f64, t2: f64) -> VoxelModel {
    let mut pool = water("cell", 1.0, t1, t2);
    pool.restriction = Some(Restriction { shape, radius, diffusivity: d, axis });
    voxel("cell", vec![pool], vec![])
}

fn pgse(g: Vec3, delta: f64, big_delta: f64) -> Sequence {
    Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, g)
        .wait(big_delta - delta)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(delta, g)
        .wait(big_delta - delta)
        .read()
        .finish()
}

#[test]
fn sphere_matches_murday_cotts_from_narrow_to_wide_pulses() {
    let (t1, t2) = (2.0, 0.1);
    let mut seen = Vec::new();
    for radius in [2e-6, 5e-6, 10e-6, 20e-6] {
        for d in [1e-9, 3e-9] {
            for (delta, big_delta) in [(1e-3, 40e-3), (10e-3, 30e-3), (18e-3, 20e-3)] {
                // A gradient that leaves about 70% of the signal.
                let unit = murday_cotts(Shape::Sphere, radius, d, 1.0, delta, big_delta);
                let g = (0.35 / -unit).sqrt();
                let want = murday_cotts(Shape::Sphere, radius, d, g, delta, big_delta).exp();
                let model = cell(Shape::Sphere, radius, d, [0.0, 0.0, 1.0], t1, t2);
                let seq = pgse([0.0, 0.0, g], delta, big_delta);
                let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0])
                    / (-2.0 * big_delta / t2).exp();
                // The simulator follows six terms and one for the rest, which holds less than
                // 1e-4 of the correlation. Margin on the signal: 1e-4.
                assert!(
                    (got - want).abs() < 1e-4,
                    "R={radius}, D={d}, delta={delta}, Delta={big_delta}: {got:.6} vs {want:.6}"
                );
                seen.push(radius * radius / (d * big_delta));
            }
        }
    }
    // The cases run from water that crosses the cell many times to water that hardly does.
    let (least, most) = seen.iter().fold((f64::MAX, 0.0_f64), |(a, b), &x| (a.min(x), b.max(x)));
    assert!(least < 0.05 && most > 10.0, "R^2 / (D Delta) from {least} to {most}");

    // The output says how far the gradients went: q R = 1.2 in the case below.
    // Long after narrow pulses the signal only knows the size of the cell: exp(-q^2 R^2 / 5).
    let (radius, d, delta, big_delta) = (5e-6, 3e-9, 0.2e-3, 60e-3);
    let q = 1.2 / radius;
    let g = q / (GAMMA * delta);
    let model = cell(Shape::Sphere, radius, d, [0.0, 0.0, 1.0], t1, t2);
    let seq = pgse([g, 0.0, 0.0], delta, big_delta);
    let out = compartment::simulate(&seq, &model, &once()).unwrap();
    assert!((out.wall_reach - 1.2).abs() < 1e-9, "q R = {}", out.wall_reach);
    let got = mag(out.total[0]) / (-2.0 * big_delta / t2).exp();
    // The pulse is not infinitely narrow. While it lasts the water moves as if free, over a
    // mean square of 2 D delta, a third of which comes off the loss: the exponent is smaller
    // by at most the fraction 5 D delta / (3 R^2), 4% here.
    let limit = (-q * q * radius * radius / 5.0).exp();
    let short = 5.0 * d * delta / (3.0 * radius * radius);
    assert!(
        got > limit && got < limit.powf(1.0 - short),
        "{got} vs exp(-q^2 R^2 / 5) = {limit}, pulse correction at most {short:.3}"
    );
}

#[test]
fn sphere_remembers_across_storage_ramps_and_several_echoes() {
    let (t1, t2, radius, d) = (1.5, 0.08, 10e-6, 2e-9);
    let model = cell(Shape::Sphere, radius, d, [0.0, 0.0, 1.0], t1, t2);

    // Stimulated echo: between the two gradient pulses the magnetisation waits along z.
    let (delta, tm, crush) = (5e-3, 60e-3, 2e-3);
    let g = 24.0 / VOXEL / delta / GAMMA_HZ_PER_T;
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g])
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(crush, 10.0)
        .wait(tm - crush)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g])
        .read()
        .finish();
    let walls = murday_cotts(Shape::Sphere, radius, d, g, delta, delta + tm).exp();
    assert!(walls > 0.5 && walls < 0.8, "the gradient should matter: {walls}");
    let want = 0.5 * (-2.0 * delta / t2).exp() * (-tm / t1).exp() * walls;
    let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0]);
    assert!((got / want - 1.0).abs() < 2e-4, "stimulated echo: {got:.6} vs {want:.6}");

    // Trapezoids around one refocusing pulse, against the Gaussian phase by small steps.
    let (ramp, flat, gap, g) = (1.5e-3, 6e-3, 9e-3, 0.12);
    let lobe = flat + 2.0 * ramp;
    let shape: Waveform = vec![(0.0, 0.0), (ramp, g), (ramp + flat, g), (lobe, 0.0)];
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_wave(lobe, 1, shape.clone())
        .wait(gap)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_wave(lobe, 1, shape)
        .wait(gap)
        .read()
        .finish();
    let trapezoid = |t: f64| {
        if t < ramp {
            g * t / ramp
        } else if t < ramp + flat {
            g
        } else if t < lobe {
            g * (lobe - t) / ramp
        } else {
            0.0
        }
    };
    let period = lobe + gap;
    let effective = |t: f64| if t < period { -trapezoid(t) } else { trapezoid(t - period) };
    let want = gaussian_phase(Shape::Sphere, radius, d, effective, 2.0 * period).exp();
    let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0])
        / (-2.0 * period / t2).exp();
    assert!(want > 0.3 && want < 0.9, "the gradient should matter: {want}");
    assert!((got - want).abs() < 1e-4, "trapezoids: {got:.6} vs {want:.6}");

    // Three bipolar pairs along one axis and two refocusing pulses: every pulse turns the
    // sign of all the gradients before it.
    let (lobe, g) = (4e-3, 0.15);
    let pair = |b: Builder| b.grad_const(lobe, [g, 0.0, 0.0]).grad_const(lobe, [-g, 0.0, 0.0]);
    let seq = pair(
        pair(pair(Builder::new().pulse(90.0, 0.0, RfUse::Excitation)).pulse(
            180.0,
            PI / 2.0,
            RfUse::Refocusing,
        ))
        .pulse(180.0, PI / 2.0, RfUse::Refocusing),
    )
    .read()
    .finish();
    let effective = |t: f64| {
        let pair_index = (t / (2.0 * lobe)).floor() as i32;
        let first_half = (t / lobe).floor() as i32 % 2 == 0;
        let turns = if pair_index % 2 == 0 { 1.0 } else { -1.0 };
        turns * if first_half { g } else { -g }
    };
    let want = gaussian_phase(Shape::Sphere, radius, d, effective, 6.0 * lobe).exp();
    let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0])
        / (-6.0 * lobe / t2).exp();
    assert!(want > 0.3 && want < 0.9, "the gradient should matter: {want}");
    assert!((got - want).abs() < 1e-4, "three pairs: {got:.6} vs {want:.6}");
}

/// Pseudo-random numbers (xorshift64*), so that the walk is the same on every run.
struct Dice(u64);

impl Dice {
    /// Uniform in (-1, 1).
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// Signal of spins that walk at random inside a sphere with reflecting walls, under two
/// gradient pulses along z around a refocusing pulse. Returns the mean and its standard error.
fn random_walk(radius: f64, d: f64, g: f64, delta: f64, big_delta: f64, seed: u64) -> (f64, f64) {
    let (walkers, dt) = (20_000, 10e-6);
    let reach = (6.0 * d * dt).sqrt(); // uniform steps with the variance 2 D dt per axis
    let steps = ((big_delta + delta) / dt).round() as usize;
    let mut dice = Dice(seed);
    let (mut sum, mut sum_sq) = (0.0, 0.0);
    for _ in 0..walkers {
        let mut r = loop {
            let p = [dice.next() * radius, dice.next() * radius, dice.next() * radius];
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] < radius * radius {
                break p;
            }
        };
        let mut phase = 0.0;
        for i in 0..steps {
            let before = r[2];
            for x in &mut r {
                *x += reach * dice.next();
            }
            let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            if dist > radius {
                let back = (2.0 * radius - dist) / dist;
                for x in &mut r {
                    *x *= back;
                }
            }
            let t = (i as f64 + 0.5) * dt;
            let sign = if t < delta {
                -1.0
            } else if t >= big_delta && t < big_delta + delta {
                1.0
            } else {
                0.0
            };
            phase += sign * GAMMA * g * 0.5 * (before + r[2]) * dt;
        }
        sum += phase.cos();
        sum_sq += phase.cos().powi(2);
    }
    let n = walkers as f64;
    let mean = sum / n;
    (mean, ((sum_sq / n - mean * mean) / n).sqrt())
}

#[test]
fn sphere_matches_a_random_walk_between_walls() {
    // A third model that knows nothing of eigenvalues or of the Gaussian phase. Margin: 0.01 on
    // the signal, for the scatter of 20 000 walkers (three standard errors are about 0.006),
    // their finite steps, and the Gaussian phase itself, which is good to better than 0.005
    // while more than 70% of the signal is left.
    let (t1, t2) = (2.0, 0.1);
    for (radius, d, delta, big_delta, seed) in
        [(10e-6, 2e-9, 10e-3, 30e-3, 11), (20e-6, 3e-9, 5e-3, 12e-3, 12)]
    {
        let unit = murday_cotts(Shape::Sphere, radius, d, 1.0, delta, big_delta);
        let g = (0.25 / -unit).sqrt();
        let (walk, error) = random_walk(radius, d, g, delta, big_delta, seed);
        assert!(error < 0.0025, "scatter of the walk: {error}");
        let model = cell(Shape::Sphere, radius, d, [0.0, 0.0, 1.0], t1, t2);
        let seq = pgse([0.0, 0.0, g], delta, big_delta);
        let got = mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0])
            / (-2.0 * big_delta / t2).exp();
        assert!(got > 0.7 && got < 0.85, "the gradient should matter: {got}");
        assert!(
            (got - walk).abs() < 0.01,
            "R={radius}: simulator {got:.4}, random walk {walk:.4} +- {error:.4}"
        );
    }
}

#[test]
fn cylinder_restricts_across_and_lets_water_run_along() {
    let (t1, t2, radius, d) = (2.0, 0.1, 6e-6, 2e-9);
    let (delta, big_delta, g) = (8e-3, 25e-3, 0.08);
    let axis = [1.0, 0.0, 1.0];
    let mut model = cell(Shape::Cylinder, radius, d, axis, t1, t2);
    model.water[0].diffusion = WaterPool::aniso_diffusion(d * 1e9, 0.0, axis);
    let run = |direction: Vec3| {
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        let seq = pgse(direction.map(|x| g * x / norm), delta, big_delta);
        mag(compartment::simulate(&seq, &model, &once()).unwrap().total[0])
            / (-2.0 * big_delta / t2).exp()
    };
    let b = (GAMMA * g * delta).powi(2) * (big_delta - delta / 3.0);
    let free = (-b * d).exp();
    let walls = murday_cotts(Shape::Cylinder, radius, d, g, delta, big_delta).exp();
    assert!(walls > 0.5 && walls < 0.95 && free < 0.5 * walls, "walls {walls}, free {free}");

    // Along the axis the water is free; across it, in either direction, it meets the wall.
    assert!((run(axis) / free - 1.0).abs() < 1e-4, "along: {} vs {free}", run(axis));
    for across in [[0.0, 1.0, 0.0], [1.0, 0.0, -1.0], [1.0, 3.0, -1.0]] {
        assert!(
            (run(across) - walls).abs() < 1e-4,
            "across {across:?}: {} vs {walls}",
            run(across)
        );
    }
    // At 45 degrees half of the b-value acts along and half across; the two losses multiply.
    let oblique = run([1.0, 2.0_f64.sqrt(), 1.0]);
    let want = (0.5 * (free.ln() + walls.ln())).exp();
    assert!((oblique - want).abs() < 1e-4, "oblique: {oblique} vs {want}");
}

#[test]
fn wider_cell_bodies_lose_more_signal_and_remember_longer() {
    let csv = Path::new("data/compartments.csv");
    let load = |scale: f64| {
        let opts = PresetOptions {
            target_scale: scale,
            lineshape: Lineshape::Lorentz,
            ..Default::default()
        };
        compartment::load_preset(csv, "micro_gm", opts).unwrap()
    };
    let soma = |scale: f64, delta: f64, big_delta: f64, g: f64| {
        let model = load(scale);
        let out =
            compartment::simulate(&pgse([0.0, 0.0, g], delta, big_delta), &model, &once()).unwrap();
        // Signal of the cell bodies alone, per unit of their water and without T2 decay.
        mag(out.compartments[16][0])
            / (model.m0 * model.water[16].fraction * (-2.0 * big_delta / model.water[16].t2).exp())
    };
    // 40 mT/m for 10 ms: q times the radius is 1 for the normal cell and 2 for the wide one, the
    // range in which the Gaussian phase holds.
    let (delta, g) = (10e-3, 0.04);
    // Normal cell bodies against balloon cells of twice the width (Muhlebner 2012).
    let (normal, balloon) = (soma(1.0, delta, 30e-3, g), soma(2.0, delta, 30e-3, g));
    assert!(balloon < normal - 0.05, "normal {normal:.4}, balloon {balloon:.4}");
    // The table values go into the formula directly as well.
    for (scale, got) in [(1.0, normal), (2.0, balloon)] {
        let want = murday_cotts(Shape::Sphere, 8.9e-6 * scale, 3.0e-9, g, delta, 30e-3).exp();
        assert!((got - want).abs() < 1e-4, "scale {scale}: {got:.6} vs {want:.6}");
    }
    // A longer wait between the pulses: the loss keeps growing for the wide cell and has
    // almost stopped for the normal one.
    let later = |scale: f64| soma(scale, delta, 60e-3, g).ln() / soma(scale, delta, 30e-3, g).ln();
    assert!(
        later(1.0) < 1.02 && later(2.0) > 1.05,
        "normal {}, balloon {}",
        later(1.0),
        later(2.0)
    );
    println!(
        "micro_gm cell bodies, delta 10 ms, 40 mT/m: normal {normal:.4}, balloon {balloon:.4}; \
         loss at Delta 60 ms against 30 ms: normal x{:.3}, balloon x{:.3}",
        later(1.0),
        later(2.0)
    );
}
