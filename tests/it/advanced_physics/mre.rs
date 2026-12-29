use crate::common;
#[allow(unused_imports)]
use common::Builder;
#[allow(unused_imports)]
use std::{collections::BTreeMap, f64::consts::PI, path::Path};
#[allow(unused_imports)]
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, PresetOptions},
    hardware::{
        motion::MotionModel,
        nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm},
    },
    pdg::{self, PdgSettings},
    pulse::block,
    seq::{Adc, Block, RfUse, Sequence},
    signal::{self, Program, Settings, Spread},
    tissue::Tissue,
    trajectory,
};

#[test]
fn mre_meg_efficiency_shear_wave_jacobian_helmholtz_and_adversarial_guards() {
    use vlab::{
        Nucleus,
        hardware::motion::{MotionModel, ShearWaveSpec},
        mre::{
            EncodingWindow, Helmholtz2DSpec, HelmholtzInversionSpec, PhaseSign, extract_wave_field,
            helmholtz_inversion, meg_encoding_efficiency, solve_helmholtz_2d,
            viscoelastic_wavenumber,
        },
        seq::{Block, Sequence},
    };

    // 1. Exact MEG encoding efficiency for a 1-cycle bipolar square gradient (f = 50 Hz, T = 20 ms):
    //    G(t) = +G0 on [0, T/2], -G0 on [T/2, T] -> xi = gamma * G0 * (4 i / omega).
    let freq_hz = 50.0;
    let period = 1.0 / freq_hz;
    let g0 = 0.015;
    let mut seq = Builder::new().finish();
    seq.gradients.push(vec![(0.0, g0), (0.5 * period, g0)]);
    seq.gradients.push(vec![(0.0, -g0), (0.5 * period, -g0)]);
    seq.blocks.push(Block {
        duration: 0.5 * period,
        rf: None,
        gradients: [None, None, Some(0)],
        adc: None,
    });
    seq.blocks.push(Block {
        duration: 0.5 * period,
        rf: None,
        gradients: [None, None, Some(1)],
        adc: None,
    });
    let whole = EncodingWindow::of(&seq, None, None, &[]).unwrap();
    let xi = meg_encoding_efficiency(&seq, 2, freq_hz, &whole, Nucleus::H1).unwrap();
    let expected_imag = 4.0 * GAMMA_HZ_PER_T * g0 / freq_hz; // 4 * gamma_rad * G0 / (2*pi*f)
    assert!(xi[0].abs() < 1e-6, "real part should vanish for symmetric bipolar MEG: {xi:?}");
    assert!(
        (xi[1] - expected_imag).abs() < 1e-6 * expected_imag,
        "MEG imag {} vs exact {}",
        xi[1],
        expected_imag
    );

    // Spin-echo MEG with same-polarity lobes straddling a 180-deg refocusing pulse at t = T/2
    // produces the exact opposite sign on the first lobe -> identical sensitivity magnitude.
    let mut se_seq: Sequence = seq.clone();
    se_seq.blocks[1].gradients = [None, None, Some(0)];
    let split = EncodingWindow::of(&se_seq, None, None, &[0.5 * period]).unwrap();
    let xi_se = meg_encoding_efficiency(&se_seq, 2, freq_hz, &split, Nucleus::H1).unwrap();
    assert!(
        (xi_se[0] + xi[0]).hypot(xi_se[1] + xi[1]) < 1e-6 * expected_imag,
        "spin-echo split MEG mismatch: {xi_se:?} vs -{xi:?}"
    );

    // 2. ShearWave Jacobian matches finite differences to < 1e-7.
    let wave = MotionModel::viscoelastic_shear_wave(ShearWaveSpec {
        amplitude_m: [0.0, 0.0, 25e-6],
        freq_hz: 60.0,
        phase_rad: 0.4,
        propagation_dir: [1.0, 0.5, 0.0],
        origin_m: [0.0; 3],
        density_kg_m3: 1000.0,
        storage_modulus_pa: 3000.0,
        loss_modulus_pa: 900.0,
    })
    .unwrap();
    let x0 = [0.012, -0.008, 0.003];
    let t = 0.007;
    let jac = wave.local_jacobian_at(x0, t);
    let h = 1e-7;
    for j in 0..3 {
        let mut xp = x0;
        let mut xm = x0;
        xp[j] += h;
        xm[j] -= h;
        let dp = wave.position(xp, t);
        let dm = wave.position(xm, t);
        for i in 0..3 {
            let fd = (dp[i] - dm[i]) / (2.0 * h);
            assert!(
                (jac[i][j] - fd).abs() < 1e-7,
                "ShearWave Jacobian[{i}][{j}]: analytic={} vs fd={fd}",
                jac[i][j]
            );
        }
    }

    // 3. Heterogeneous 2D viscoelastic Helmholtz PDE solver + direct inversion round-trip:
    //    soft brain background (G* = 2.5 + 0.7i kPa) with stiff inclusion (G* = 6.0 + 1.5i kPa).
    let (nx, ny) = (40usize, 40usize);
    let dx = 2.0e-3;
    let f_mre = 60.0;
    let rho = 1000.0;
    let g_bg = [2500.0, 700.0];
    let g_inc = [6000.0, 1500.0];
    let (k_bg, a_bg) = viscoelastic_wavenumber(f_mre, rho, g_bg[0], g_bg[1]).unwrap();
    let mut g_map = vec![g_bg; nx * ny];
    let mut bnd = vec![[0.0, 0.0]; nx * ny];
    let cx = (nx as f64 - 1.0) * 0.5;
    let cy = (ny as f64 - 1.0) * 0.5;
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            let dist_vox = (ix as f64 - cx).hypot(iy as f64 - cy);
            if dist_vox <= 7.5 {
                g_map[idx] = g_inc;
            }
            if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny {
                let x = ix as f64 * dx;
                let env = 20e-6 * (-a_bg * x).exp();
                let (s, c) = (-k_bg * x).sin_cos();
                bnd[idx] = [env * c, env * s];
            }
        }
    }
    let solved = solve_helmholtz_2d(&Helmholtz2DSpec {
        nx,
        ny,
        voxel_m: [dx, dx],
        freq_hz: f_mre,
        density_kg_m3: rho,
        g_star_pa: g_map,
        boundary_u_m: bnd,
        tol: 1e-10,
        max_iter: 1000,
    })
    .unwrap();
    assert!(
        solved.residual < 1e-9,
        "2D Helmholtz BiCGSTAB did not converge: residual={} after {} iters",
        solved.residual,
        solved.iterations
    );
    let wf_model = solved.into_motion_model([0.0; 3], 5e-3, [0.0, 0.0, 1.0], 0.0).unwrap();
    assert!(wf_model.has_rotation() && !wf_model.is_static());

    let elasto = helmholtz_inversion(
        &HelmholtzInversionSpec {
            dims: [nx, ny, 1],
            voxel_m: [dx, dx, 5e-3],
            freq_hz: f_mre,
            density_kg_m3: rho,
            smooth_sigma_vox: 0.0,
            laplacian_floor_rel: 1e-4,
            noise_m: None,
        },
        &solved.u_m,
        None,
    )
    .unwrap();
    // Interior of background (away from inclusion boundary) and centre of stiff inclusion must
    // recover exact discrete G' and G'' to < 1e-5!
    let bg_idx = 6 * nx + 6;
    let inc_idx = (ny / 2) * nx + (nx / 2);
    assert!(elasto.valid[bg_idx] && elasto.valid[inc_idx]);
    assert!(
        (elasto.storage_modulus_pa[bg_idx] - g_bg[0]).abs() < 1e-3
            && (elasto.loss_modulus_pa[bg_idx] - g_bg[1]).abs() < 1e-3,
        "background G* mismatch: ({}, {}) vs {g_bg:?}",
        elasto.storage_modulus_pa[bg_idx],
        elasto.loss_modulus_pa[bg_idx]
    );
    assert!(
        (elasto.storage_modulus_pa[inc_idx] - g_inc[0]).abs() < 1e-3
            && (elasto.loss_modulus_pa[inc_idx] - g_inc[1]).abs() < 1e-3,
        "inclusion G* mismatch: ({}, {}) vs {g_inc:?}",
        elasto.storage_modulus_pa[inc_idx],
        elasto.loss_modulus_pa[inc_idx]
    );

    // 4. Adversarial input guards return clean Err without panicking.
    assert!(viscoelastic_wavenumber(0.0, 1000.0, 3000.0, 500.0).is_err());
    assert!(viscoelastic_wavenumber(60.0, 1000.0, -10.0, 500.0).is_err());
    assert!(viscoelastic_wavenumber(60.0, 1000.0, 3000.0, -1.0).is_err());
    assert!(
        MotionModel::ShearWave {
            amplitude_m: [0.0, 0.0, 1e-5],
            freq_hz: 60.0,
            phase_rad: 0.0,
            wavevector_rad_m: [0.0; 3],
            attenuation_per_m: 10.0,
            origin_m: [0.0; 3],
        }
        .validate()
        .is_err()
    );
    assert!(
        MotionModel::WaveField {
            dims: [0, 4, 1],
            origin_m: [0.0; 3],
            voxel_m: [1e-3; 3],
            freq_hz: 60.0,
            phase_rad: 0.0,
            re_m: vec![],
            im_m: vec![],
        }
        .validate()
        .is_err()
    );
    let dummy_img = vec![[1.0, 0.0]; 4];
    let sign = PhaseSign::Signal;
    assert!(extract_wave_field(&[&dummy_img, &dummy_img], &[0.0, PI], [100.0, 0.0], sign).is_err());
    assert!(
        extract_wave_field(
            &[&dummy_img, &dummy_img, &dummy_img],
            &[0.0, PI, 2.0 * PI],
            [100.0, 0.0],
            sign
        )
        .is_err()
    );
    assert!(
        extract_wave_field(
            &[&dummy_img, &dummy_img, &dummy_img],
            &[0.0, 2.0 * PI / 3.0, 4.0 * PI / 3.0],
            [0.0, 0.0],
            sign,
        )
        .is_err()
    );
    assert!(
        helmholtz_inversion(
            &HelmholtzInversionSpec {
                dims: [2, 2, 1],
                voxel_m: [1e-3; 3],
                freq_hz: 60.0,
                density_kg_m3: 1000.0,
                smooth_sigma_vox: 0.0,
                laplacian_floor_rel: 0.01,
                noise_m: None,
            },
            &dummy_img,
            None,
        )
        .is_err()
    );
}

type C = [f64; 2];

fn times(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn over(a: C, b: C) -> C {
    let d = b[0] * b[0] + b[1] * b[1];
    times(a, [b[0] / d, -b[1] / d])
}

fn root(a: C) -> C {
    let r = a[0].hypot(a[1]).sqrt();
    let (s, c) = (0.5 * a[1].atan2(a[0])).sin_cos();
    [r * c, r * s]
}

/// `exp(-i k x)`.
fn wave(k: C, x: f64) -> C {
    let (s, c) = (-k[0] * x).sin_cos();
    [(k[1] * x).exp() * c, (k[1] * x).exp() * s]
}

fn off(a: C, b: C) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// A shear wave that meets a stiffer half under an angle, against the exact outcome: the
/// displacement and the stress `G dU/dx` are equal on both sides, so that it reflects with
/// `(G1 k1x - G2 k2x) / (G1 k1x + G2 k2x)`.
#[test]
fn mre_solver_keeps_the_stress_across_an_interface() {
    use vlab::mre::{Helmholtz2DSpec, solve_helmholtz_2d};

    let (g1, g2, freq, rho) = ([2500.0, 250.0], [8000.0, 800.0], 60.0, 1000.0);
    let w2 = rho * (2.0 * PI * freq).powi(2);
    let ky = 60.0;
    let along_x = |g: C| {
        let k2 = over([w2, 0.0], g);
        root([k2[0] - ky * ky, k2[1]])
    };
    let (k1, k2) = (along_x(g1), along_x(g2));
    let (z1, z2) = (times(g1, k1), times(g2, k2));
    let r = over([z1[0] - z2[0], z1[1] - z2[1]], [z1[0] + z2[0], z1[1] + z2[1]]);
    assert!(r[0] < -0.2, "a stiffer half turns the reflected displacement over: {r:?}");
    let exact = |x: f64, y: f64| -> C {
        let u = if x < 0.0 {
            let (a, b) = (wave(k1, x), times(r, wave([-k1[0], -k1[1]], x)));
            [a[0] + b[0], a[1] + b[1]]
        } else {
            times([1.0 + r[0], r[1]], wave(k2, x))
        };
        times(u, wave([ky, 0.0], y)).map(|v| 1e-5 * v)
    };
    let worst = |n: usize| {
        // The interface lies halfway between two columns.
        let dx = 0.06 / n as f64;
        let at = |i: usize| (i as f64 - (n / 2) as f64 + 0.5) * dx;
        let every = || (0..n * n).map(|i| (at(i % n), at(i / n)));
        let solved = solve_helmholtz_2d(&Helmholtz2DSpec {
            nx: n,
            ny: n,
            voxel_m: [dx, dx],
            freq_hz: freq,
            density_kg_m3: rho,
            g_star_pa: every().map(|(x, _)| if x < 0.0 { g1 } else { g2 }).collect(),
            boundary_u_m: every().map(|(x, y)| exact(x, y)).collect(),
            tol: 1e-7,
            max_iter: 8000,
        })
        .unwrap();
        every().zip(&solved.u_m).map(|((x, y), &u)| off(u, exact(x, y)) / 1e-5).fold(0.0, f64::max)
    };
    let (coarse, fine) = (worst(40), worst(80));
    assert!(fine < 0.02 && fine < 0.3 * coarse, "{coarse} and {fine} at half the step");
}

/// A plane shear wave that meets a stiffer cylinder, against the series of cylindrical waves. For
/// every order the displacement and the stress `G dU/dr` are equal on both sides of the edge.
#[test]
fn mre_solver_scatters_from_a_cylinder() {
    use vlab::mre::{Helmholtz2DSpec, solve_helmholtz_2d};
    const ORDERS: usize = 24;

    let add = |a: C, b: C| [a[0] + b[0], a[1] + b[1]];
    let scaled = |a: C, f: f64| [f * a[0], f * a[1]];
    // J and H2 = J - i Y of order 0 up to ORDERS: the power series for J, Neumann's series for Y0,
    // the Wronskian for Y1 and the recurrence, stable upwards, for the rest.
    let cylinder = |z: C| -> (Vec<C>, Vec<C>) {
        let half = scaled(z, 0.5);
        let minus_q = scaled(times(half, half), -1.0);
        let mut lead = [1.0, 0.0];
        let j: Vec<C> = (0..2 * ORDERS)
            .map(|n| {
                if n > 0 {
                    lead = scaled(times(lead, half), 1.0 / n as f64);
                }
                let (mut sum, mut term) = (lead, lead);
                for m in 1..60 {
                    term = scaled(times(term, minus_q), 1.0 / (m * (m + n)) as f64);
                    sum = add(sum, term);
                }
                sum
            })
            .collect();
        let log =
            [half[0].hypot(half[1]).ln() + std::f64::consts::EULER_GAMMA, half[1].atan2(half[0])];
        let mut y = vec![scaled(times(log, j[0]), 2.0 / PI)];
        for k in 1..ORDERS {
            let sign = if k % 2 == 1 { 4.0 } else { -4.0 };
            y[0] = add(y[0], scaled(j[2 * k], sign / (PI * k as f64)));
        }
        let wronskian = over([-2.0 / PI, 0.0], z);
        y.push(over(add(times(j[1], y[0]), wronskian), j[0]));
        for n in 1..ORDERS {
            let next = scaled(over(y[n], z), 2.0 * n as f64);
            y.push(add(next, scaled(y[n - 1], -1.0)));
        }
        let h = j.iter().zip(&y).map(|(j, y)| [j[0] + y[1], j[1] - y[0]]).collect();
        (j, h)
    };
    let slope = |f: &[C], n: usize, z: C| {
        if n == 0 { scaled(f[1], -1.0) } else { add(f[n - 1], scaled(over(f[n], z), -(n as f64))) }
    };

    let (g1, g2, freq, rho, radius) = ([2500.0, 250.0], [8000.0, 800.0], 60.0, 1000.0, 0.0107);
    let w2 = [rho * (2.0 * PI * freq).powi(2), 0.0];
    let (k1, k2) = (root(over(w2, g1)), root(over(w2, g2)));
    let (z1, z2) = (scaled(k1, radius), scaled(k2, radius));
    let ((j1, h1), (j2, _)) = (cylinder(z1), cylinder(z2));
    let (s1, s2) = (times(g1, k1), times(g2, k2));
    // Per order the scattered wave outside and the wave inside.
    let parts: Vec<(C, C)> = (0..ORDERS)
        .map(|n| {
            let (dj1, dh1, dj2) = (slope(&j1, n, z1), slope(&h1, n, z1), slope(&j2, n, z2));
            let minus = |a: C, b: C| add(a, scaled(b, -1.0));
            let (inner, outer) = (times(s2, dj2), |d: C| times(s1, d));
            let b = over(
                minus(times(j1[n], inner), times(outer(dj1), j2[n])),
                minus(times(outer(dh1), j2[n]), times(h1[n], inner)),
            );
            (b, over(add(j1[n], times(b, h1[n])), j2[n]))
        })
        .collect();
    let exact = |x: f64, y: f64| -> C {
        let (r, angle) = (x.hypot(y), y.atan2(x));
        let inside = r < radius;
        let (j, h) = cylinder(scaled(if inside { k2 } else { k1 }, r));
        let mut u = if inside { [0.0; 2] } else { wave(k1, x) };
        let mut turn = [1.0, 0.0];
        for (n, &(b, c)) in parts.iter().enumerate() {
            let radial = if inside { times(c, j[n]) } else { times(b, h[n]) };
            let share = if n == 0 { 1.0 } else { 2.0 * (n as f64 * angle).cos() };
            u = add(u, scaled(times(turn, radial), share));
            turn = times(turn, [0.0, -1.0]);
        }
        u
    };
    // The two sides of the edge agree, and the cylinder changes the wave a lot.
    let mut most = 0.0_f64;
    for i in 0..12 {
        let (s, c) = (PI * f64::from(i) / 6.0).sin_cos();
        let (r, e) = (radius, 1e-9);
        let gap = off(exact((r - e) * c, (r - e) * s), exact((r + e) * c, (r + e) * s));
        assert!(gap < 1e-6, "{gap:.1e}");
        most = most.max(off(exact(r * c, r * s), wave(k1, r * c)));
    }
    assert!(most > 0.3, "{most}");

    let typical = |n: usize| {
        let dx = 0.05 / n as f64;
        let at = |i: usize| (i as f64 - 0.5 * (n - 1) as f64) * dx;
        let places: Vec<_> = (0..n * n).map(|i| (at(i % n), at(i / n))).collect();
        let want: Vec<C> = places.iter().map(|&(x, y)| exact(x, y)).collect();
        let solved = solve_helmholtz_2d(&Helmholtz2DSpec {
            nx: n,
            ny: n,
            voxel_m: [dx, dx],
            freq_hz: freq,
            density_kg_m3: rho,
            g_star_pa: places
                .iter()
                .map(|p| if p.0.hypot(p.1) < radius { g2 } else { g1 })
                .collect(),
            boundary_u_m: want.clone(),
            tol: 1e-7,
            max_iter: 8000,
        })
        .unwrap();
        let error = |power: i32| {
            want.iter().zip(&solved.u_m).map(|(a, b)| off(*a, *b).powi(power)).sum::<f64>()
        };
        let worst = want.iter().zip(&solved.u_m).map(|(a, b)| off(*a, *b)).fold(0.0, f64::max);
        ((error(2) / (n * n) as f64).sqrt(), worst)
    };
    let sizes = [40, 80, 160].map(typical);
    let ((coarse, _), (fine, worst)) = (sizes[0], sizes[2]);
    assert!(fine < 0.005 && worst < 0.02 && fine < 0.35 * coarse, "{sizes:?}");
}

/// Waves in a large plate with 1 percent damping, or none, where the iteration stalls. The grid is
/// wider than high in one case and the other way round in the other.
#[test]
fn mre_solver_reaches_the_plane_wave_in_large_plates_with_little_damping() {
    use vlab::mre::{Helmholtz2DSpec, solve_helmholtz_2d};

    // Without the direct solution the first plate still stands at a residual of 0.016 after 20,000
    // iterations and the second needs more than the 300 given here. The band runs along the shorter
    // side, so both orders of the sides are here.
    for (nx, ny, dx, g) in [(100, 80, 2e-3, [2000.0, 0.0]), (60, 75, 5e-4, [2000.0, 0.0])] {
        let (freq, rho) = (60.0, 1000.0);
        // The wave of the grid itself along x: 2 - 2 cos(k dx) = rho omega^2 dx^2 / G.
        let part = over([rho * (2.0 * PI * freq * dx).powi(2), 0.0], g);
        let cos = [1.0 - 0.5 * part[0], -0.5 * part[1]];
        let sin = root([1.0 - (cos[0] * cos[0] - cos[1] * cos[1]), -2.0 * cos[0] * cos[1]]);
        // exp(-i k dx), one step along the wave.
        let step = [cos[0] + sin[1], cos[1] - sin[0]];
        let mut along = vec![[1e-6, 0.0]];
        for i in 1..nx {
            along.push(times(along[i - 1], step));
        }
        let solved = solve_helmholtz_2d(&Helmholtz2DSpec {
            nx,
            ny,
            voxel_m: [dx, dx],
            freq_hz: freq,
            density_kg_m3: rho,
            g_star_pa: vec![g; nx * ny],
            boundary_u_m: (0..nx * ny).map(|i| along[i % nx]).collect(),
            tol: 1e-9,
            max_iter: 300,
        })
        .unwrap();
        let worst =
            solved.u_m.iter().enumerate().map(|(i, &u)| off(u, along[i % nx])).fold(0.0, f64::max);
        assert!(worst < 1e-11, "{nx} x {ny}: {worst:.1e} m");
    }
}

/// The equation is linear, so the size of the drive cannot matter, and an unfinished solution is no
/// answer.
#[test]
fn mre_solver_scales_with_its_drive_and_never_returns_an_unfinished_wave() {
    use vlab::{
        error::Kind,
        mre::{Helmholtz2DSpec, solve_helmholtz_2d},
    };

    let sized = |n: usize, drive: f64, max_iter: usize| Helmholtz2DSpec {
        nx: n,
        ny: n,
        voxel_m: [1e-3; 2],
        freq_hz: 60.0,
        density_kg_m3: 1000.0,
        g_star_pa: vec![[3000.0, 900.0]; n * n],
        boundary_u_m: (0..n * n).map(|i| [if i % n == 0 { drive } else { 0.0 }, 0.0]).collect(),
        tol: 1e-9,
        max_iter,
    };
    let spec = |drive, max_iter| sized(40, drive, max_iter);
    let large = solve_helmholtz_2d(&spec(1.0, 2000)).unwrap();
    let small = solve_helmholtz_2d(&spec(1e-12, 2000)).unwrap();
    for (a, b) in large.u_m.iter().zip(&small.u_m) {
        assert!(off(*a, b.map(|v| v * 1e12)) < 1e-7);
    }
    // Without enough iterations the direct solution takes over, unless the grid is too large for it.
    let direct = solve_helmholtz_2d(&spec(1.0, 5)).unwrap();
    for (a, b) in large.u_m.iter().zip(&direct.u_m) {
        assert!(off(*a, *b) < 1e-7);
    }
    assert_eq!(solve_helmholtz_2d(&sized(300, 1e-5, 5)).unwrap_err().kind, Kind::Unsettled);
    assert!(solve_helmholtz_2d(&spec(0.0, 5)).unwrap().u_m.iter().all(|u| *u == [0.0; 2]));
}

/// Gradients before the excitation and after the echo encode nothing, and the refocusing pulse of
/// the file turns what came before it.
#[test]
fn mre_encoding_runs_from_the_excitation_to_the_echo() {
    use vlab::{
        Nucleus,
        mre::{EncodingWindow, meg_encoding_efficiency},
        seq::{Adc, Block, RfEvent, RfUse},
    };

    let (freq, g0, step) = (50.0, 0.02, 5e-3);
    let mut seq = Builder::new().finish();
    seq.gradients.push(vec![(0.0, g0), (step, g0)]);
    let pulse = |angle: f64, use_| RfEvent {
        delay: 0.0,
        rf: block(1e-6, angle),
        center: None,
        freq: 0.0,
        use_,
    };
    seq.rf = vec![pulse(90.0, RfUse::Excitation), pulse(180.0, RfUse::Refocusing)];
    seq.adc.push(Adc { samples: 2, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    let lobe = Block { duration: step, rf: None, gradients: [None, None, Some(0)], adc: None };
    let rf = |i| Block { duration: 1e-6, rf: Some(i), gradients: [None; 3], adc: None };
    let read = Block { duration: 2e-6, rf: None, gradients: [None; 3], adc: Some(0) };
    // Lobe, excitation, lobe, refocusing, lobe, readout, lobe.
    seq.blocks = vec![lobe.clone(), rf(0), lobe.clone(), rf(1), lobe.clone(), read, lobe.clone()];
    let window = EncodingWindow::of(&seq, None, None, &[]).unwrap();
    assert!((window.from_s - (step + 0.5e-6)).abs() < 1e-12);
    assert!((window.to_s - (3.0 * step + 3e-6)).abs() < 1e-12);
    assert_eq!(window.refocus_s.len(), 1);
    let xi = meg_encoding_efficiency(&seq, 2, freq, &window, Nucleus::H1).unwrap();
    // int over [a, b] of exp(i w t) is (e^(iwb) - e^(iwa)) / (i w); minus the first lobe plus the second.
    let w = 2.0 * PI * freq;
    let part = |a: f64, b: f64| {
        let scale = 2.0 * PI * GAMMA_HZ_PER_T * g0 / w;
        [scale * ((w * b).sin() - (w * a).sin()), scale * ((w * a).cos() - (w * b).cos())]
    };
    let (one, two) =
        (part(step + 1e-6, 2.0 * step + 1e-6), part(2.0 * step + 2e-6, 3.0 * step + 2e-6));
    let want = [two[0] - one[0], two[1] - one[1]];
    assert!(off(xi, want) < 1e-9 * want[0].hypot(want[1]), "{xi:?} against {want:?}");

    // Two turns give the sign back to the first part and turn the middle.
    let cut = |refocus: &[f64]| {
        let window = EncodingWindow::of(&seq, Some(step + 1e-6), Some(2.0 * step + 1e-6), refocus);
        meg_encoding_efficiency(&seq, 2, freq, &window.unwrap(), Nucleus::H1).unwrap()
    };
    let at = |share: f64| step + 1e-6 + share * step;
    let (a, b, c) = (part(at(0.0), at(0.25)), part(at(0.25), at(0.75)), part(at(0.75), at(1.0)));
    let want = [a[0] - b[0] + c[0], a[1] - b[1] + c[1]];
    assert!(off(cut(&[at(0.25), at(0.75)]), want) < 1e-9 * want[0].hypot(want[1]));

    // Which excitation or readout counts is not for the program to guess.
    let mut twice = seq.clone();
    twice.blocks.extend(seq.blocks.clone());
    assert!(EncodingWindow::of(&twice, None, None, &[]).is_err());
    assert_eq!(
        EncodingWindow::of(&twice, Some(window.from_s), Some(window.to_s), &[]).unwrap(),
        window
    );
    seq.rf[0].use_ = RfUse::Undefined;
    assert!(EncodingWindow::of(&seq, None, None, &[]).is_err());
    assert!(EncodingWindow::of(&seq, Some(0.01), Some(0.01), &[]).is_err());
    assert!(EncodingWindow::of(&seq, Some(f64::NAN), None, &[]).is_err());
}

/// Known displacements of several radians and any phase come back with their sign, and voxels
/// without one vibration are marked.
#[test]
fn mre_extraction_unwraps_over_the_offsets_and_marks_what_does_not_fit() {
    use vlab::mre::{PhaseSign, extract_wave_field};

    let xi = [30_000.0, -40_000.0];
    let images = |n: usize, amplitude: f64, sign: f64| -> (Vec<f64>, Vec<Vec<C>>, Vec<C>) {
        // Not in order, and shifted by whole turns.
        let offsets: Vec<f64> =
            (0..n).map(|m| 2.0 * PI * ((m * (n - 1)) as f64 / n as f64 + 1.0)).collect();
        let u: Vec<C> = (0..24)
            .map(|v| {
                let (s, c) = (v as f64 * PI / 12.0 + 0.05).sin_cos();
                over([amplitude * c, amplitude * s], xi)
            })
            .collect();
        let shots = offsets
            .iter()
            .map(|t| {
                let image = |(v, &u): (usize, &C)| {
                    let phase = sign * times(times(xi, u), [t.cos(), t.sin()])[0] + 0.3 * v as f64;
                    [0.7 * phase.cos(), 0.7 * phase.sin()]
                };
                u.iter().enumerate().map(image).collect()
            })
            .collect();
        (offsets, shots, u)
    };
    // The limit is pi over twice the sine of half the step.
    for (n, amplitude) in [(3, 1.7), (4, 2.2), (8, 2.6), (8, 4.0), (12, 6.0)] {
        for (sign, name) in [(1.0, PhaseSign::Signal), (-1.0, PhaseSign::Image)] {
            let (offsets, shots, u) = images(n, amplitude, sign);
            let shots: Vec<&[C]> = shots.iter().map(Vec::as_slice).collect();
            let got = extract_wave_field(&shots, &offsets, xi, name).unwrap();
            assert!((got.wrap_limit_rad - PI / (2.0 * (PI / n as f64).sin())).abs() < 1e-9);
            assert!(amplitude < got.wrap_limit_rad);
            for (v, (a, b)) in got.wave_re_im.iter().zip(&u).enumerate() {
                assert!(got.valid[v] && got.fit_residual_rad[v] < 1e-9);
                assert!(off(*a, *b) < 1e-9 * amplitude / 50_000.0, "n {n} voxel {v}: {a:?} {b:?}");
            }
        }
    }
    // Too large a phase shows with eight offsets, and so do a voxel without signal and one that jumps.
    let (offsets, shots, _) = images(8, 4.6, 1.0);
    let refs: Vec<&[C]> = shots.iter().map(Vec::as_slice).collect();
    let got = extract_wave_field(&refs, &offsets, xi, PhaseSign::Signal).unwrap();
    assert!(got.valid.iter().all(|v| !v) && got.wave_re_im.iter().all(|u| *u == [0.0; 2]));
    let (offsets, mut shots, _) = images(8, 1.0, 1.0);
    shots[3][0] = [0.0; 2];
    shots[5][1] = times(shots[5][1], [-1.0, 0.0]);
    let refs: Vec<&[C]> = shots.iter().map(Vec::as_slice).collect();
    let got = extract_wave_field(&refs, &offsets, xi, PhaseSign::Signal).unwrap();
    assert_eq!(got.valid.iter().filter(|v| !**v).count(), 2);
    assert!(!got.valid[0] && !got.valid[1]);
}

/// Plane waves on a grid have an exact discrete answer: the Laplacian of `exp(-i k.x)` is itself times
/// `sum (2 cos(k_a h) - 2) / h^2`.
mod mre_inversion {
    use super::*;
    use vlab::mre::{
        HelmholtzInversionSpec, helmholtz_inversion, helmholtz_inversion_curl,
        viscoelastic_wavenumber,
    };

    const H: f64 = 2e-3;

    fn spec(dims: [usize; 3], sigma: f64) -> HelmholtzInversionSpec {
        HelmholtzInversionSpec {
            dims,
            voxel_m: [H; 3],
            freq_hz: 60.0,
            density_kg_m3: 1000.0,
            smooth_sigma_vox: sigma,
            laplacian_floor_rel: 0.0,
            noise_m: None,
        }
    }

    fn field(dims: [usize; 3], k: C, dir: [f64; 3]) -> Vec<C> {
        let [nx, ny, nz] = dims;
        (0..nx * ny * nz)
            .map(|i| {
                let at = [i % nx, i / nx % ny, i / (nx * ny)].map(|v| v as f64 * H);
                wave(k, at[0] * dir[0] + at[1] * dir[1] + at[2] * dir[2]).map(|v| 1e-5 * v)
            })
            .collect()
    }

    /// `G*` that the stencil gives for this wave.
    fn discrete(k: C, dir: [f64; 3]) -> C {
        let mut sum = [0.0; 2];
        for d in dir {
            let (a, b) = (wave(k, d * H), wave(k, -d * H));
            sum = [sum[0] + a[0] + b[0] - 2.0, sum[1] + a[1] + b[1]];
        }
        let w = 2.0 * PI * 60.0;
        over([-1000.0 * w * w * H * H, 0.0], sum)
    }

    fn shear() -> C {
        let (k, alpha) = viscoelastic_wavenumber(60.0, 1000.0, 3000.0, 900.0).unwrap();
        [k, -alpha]
    }

    #[test]
    fn valid_voxels_have_their_whole_kernel_in_the_data() {
        let (dims, dir) = ([31, 25, 1], [0.8, 0.6, 0.0]);
        let u = field(dims, shear(), dir);
        let want = discrete(shear(), dir);
        assert!((want[0] / 3000.0 - 1.0).abs() < 0.02);
        for (sigma, edge) in [(0.0, 1), (1.0, 4), (2.0, 7), (3.0, 10)] {
            let out = helmholtz_inversion(&spec(dims, sigma), &u, None).unwrap();
            for i in 0..u.len() {
                let (x, y) = (i % 31, i / 31);
                let inside = x >= edge && x + edge < 31 && y >= edge && y + edge < 25;
                assert_eq!(out.valid[i], inside, "sigma {sigma} at {x}, {y}");
                if inside {
                    let got = [out.storage_modulus_pa[i], out.loss_modulus_pa[i]];
                    assert!(off(got, want) < 1e-6 * want[0], "sigma {sigma}: {got:?} {want:?}");
                }
            }
        }
        // One bad voxel takes every kernel with it that reaches it.
        let mut mask = vec![true; u.len()];
        mask[12 * 31 + 15] = false;
        let mut broken = u.clone();
        broken[12 * 31 + 15] = [1.0, 0.0];
        let out = helmholtz_inversion(&spec(dims, 1.0), &broken, Some(&mask)).unwrap();
        for i in (0..u.len()).filter(|&i| out.valid[i]) {
            assert!((out.storage_modulus_pa[i] - want[0]).abs() < 1e-6 * want[0]);
        }
        assert!(out.valid[12 * 31 + 20] && !out.valid[12 * 31 + 19] && !out.valid[12 * 31 + 15]);
    }

    #[test]
    fn two_voxels_along_an_axis_are_refused() {
        let dir = [0.6, 0.0, 0.8];
        for (dims, works) in [([20, 12, 2], false), ([20, 12, 3], true), ([1, 1, 1], false)] {
            let out = helmholtz_inversion(&spec(dims, 0.0), &field(dims, shear(), dir), None);
            assert_eq!(out.is_ok(), works, "{dims:?}");
        }
    }

    /// Compression at 1500 m/s hardly bends over the grid, so it passes for stiffness in one component.
    #[test]
    fn the_curl_leaves_only_shear() {
        let (dims, dir) = ([14, 13, 12], [0.6, 0.0, 0.8]);
        let turn = field(dims, shear(), dir);
        let press = field(dims, [2.0 * PI * 60.0 / 1500.0, 0.0], dir);
        // Shear moves across its direction, along (-0.8, 0, 0.6) and y; compression moves along it.
        let across = [-0.8, 0.5, 0.6];
        let u: Vec<[C; 3]> = turn
            .iter()
            .zip(&press)
            .map(|(s, p)| [0, 1, 2].map(|c| [0, 1].map(|k| across[c] * s[k] + 0.7 * dir[c] * p[k])))
            .collect();
        let want = discrete(shear(), dir);
        let out = helmholtz_inversion_curl(&spec(dims, 0.0), &u, None).unwrap();
        assert_eq!(out.valid.iter().filter(|v| **v).count(), 10 * 9 * 8);
        let worst = |g: &vlab::mre::Elastogram| {
            (0..u.len())
                .filter(|&i| g.valid[i])
                .map(|i| off([g.storage_modulus_pa[i], g.loss_modulus_pa[i]], want) / want[0])
                .fold(0.0, f64::max)
        };
        let error = worst(&out);
        assert!(error < 1e-3, "{error}");
        let one: Vec<C> = u.iter().map(|u| u[2]).collect();
        assert!(worst(&helmholtz_inversion(&spec(dims, 0.0), &one, None).unwrap()) > 0.3);
        assert!(helmholtz_inversion_curl(&spec([14, 13, 11], 0.0), &u, None).is_err());
    }

    /// The Laplacian of drawn noise against the ratio that comes with the moduli.
    #[test]
    fn noise_on_the_displacement_gives_the_reported_uncertainty() {
        let dims = [40, 41, 40];
        let dir = [1.0, 0.0, 0.0];
        // A long wave: then the noise of U itself is negligible next to that of its Laplacian.
        let k = [60.0, 0.0];
        let clean = field(dims, k, dir);
        let mut seed = 5_u64;
        let mut draw = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-300)
        };
        for (sigma, noise) in [(0.0, 1.6e-9), (1.0, 3e-8)] {
            let u: Vec<C> = clean
                .iter()
                .map(|u| {
                    // Real and imaginary part together have the given root mean square.
                    let (size, turn) = ((-draw().ln()).sqrt() * noise, 2.0 * PI * draw());
                    [u[0] + size * turn.cos(), u[1] + size * turn.sin()]
                })
                .collect();
            let set = HelmholtzInversionSpec { noise_m: Some(noise), ..spec(dims, sigma) };
            let out = helmholtz_inversion(&set, &u, None).unwrap();
            let want = discrete(k, dir);
            let (mut sum, mut snr, mut n) = (0.0, 0.0, 0.0);
            for i in (0..u.len()).filter(|&i| out.valid[i]) {
                let g = [out.storage_modulus_pa[i], out.loss_modulus_pa[i]];
                sum += (off(over(want, g), [1.0, 0.0])).powi(2);
                snr += out.laplacian_snr[i];
                n += 1.0;
            }
            // want / G = 1 + noise of the Laplacian over it, less that of U, which is far smaller.
            let ratio = (sum / n).sqrt() * snr / n;
            assert!((ratio - 1.0).abs() < 0.05, "sigma {sigma}: {ratio}");
        }
        let set = HelmholtzInversionSpec { noise_m: Some(1e-6), ..spec(dims, 0.0) };
        let out = helmholtz_inversion(&set, &clean, None).unwrap();
        assert!(out.warnings.iter().any(|w| w.contains("too low")));
    }
}

#[test]
fn wave_field_neither_moves_nor_bends_more_outside_its_grid() {
    use vlab::hardware::motion::MotionModel;

    let model = MotionModel::WaveField {
        dims: [3, 1, 1],
        origin_m: [0.0; 3],
        voxel_m: [1e-3; 3],
        freq_hz: 50.0,
        phase_rad: 0.0,
        re_m: vec![[0.0, 0.0, 1e-6], [0.0, 0.0, 2e-6], [0.0, 0.0, 5e-6]],
        im_m: vec![[0.0; 3]; 3],
    };
    for (x, slope) in [(-1e-3, 0.0), (0.5e-3, 1e-3), (1.5e-3, 3e-3), (2.5e-3, 0.0)] {
        let step = 1e-6;
        let (a, b) =
            (model.position([x - step, 0.0, 0.0], 0.0), model.position([x + step, 0.0, 0.0], 0.0));
        assert!(((b[2] - a[2]) / (2.0 * step) - slope).abs() < 1e-9);
        assert!((model.local_jacobian_at([x, 0.0, 0.0], 0.0)[2][0] - slope).abs() < 1e-9, "at {x}");
    }
}
