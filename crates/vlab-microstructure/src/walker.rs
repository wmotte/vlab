use std::f64::consts::TAU;
use vlab_primitives::GAMMA;
use vlab_primitives::error::Error;
use vlab_primitives::linalg::{dot3, sub3};

use super::{
    MAX_SPAWN_TRIES,
    flow::CompiledVelocity,
    geometry::{
        ClosedCylinderData, CompiledSubstrate, CylRegion, EventPlan, MeshData, ParallelPlatesData,
        PeriodicCylindersData, PeriodicSpheresData, RelaxFactors, classify_cylinder_grid,
    },
    multicomp::{MultiCompData, WallDynamics},
    myelin::myelin_dipole_omega,
    step::{
        AnnulusGeom, Walls, step_ball, step_disk, step_in_annulus, step_mesh,
        step_periodic_cylinders, step_periodic_spheres, step_plates, wrap3,
    },
};

/// Deterministic, fast 64-bit PRNG (`Xoshiro256**`) with cached Box-Muller Gaussian pair.
pub(super) struct Rng {
    s: [u64; 4],
    cached_norm: Option<f64>,
}

/// Next number of SplitMix64.
pub(super) fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// Generator of walker `id`. The number is hashed before SplitMix64 fills the state: that adds
    /// a constant per word, so numbers a constant apart would share three of the four words.
    pub(super) fn for_walker(seed: u64, id: usize) -> Self {
        Self::from_seed(seed ^ split_mix(&mut (id as u64)))
    }

    pub(super) fn from_seed(mut seed: u64) -> Self {
        let mut next_sm = || split_mix(&mut seed);
        Self { s: [next_sm(), next_sm(), next_sm(), next_sm()], cached_norm: None }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline(always)]
    pub(super) fn uniform_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    #[inline(always)]
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.cached_norm.take() {
            return v;
        }
        let u1 = self.uniform_open();
        let u2 = self.uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (TAU * u2).sin_cos();
        self.cached_norm = Some(r * s);
        r * c
    }

    #[inline(always)]
    pub(super) fn normal3(&mut self) -> [f64; 3] {
        [self.normal(), self.normal(), self.normal()]
    }
}

/// Per-echo chunk accumulator (allocated once per Rayon chunk, never per walker or step).
#[derive(Clone, Default)]
pub(super) struct EchoAcc {
    pub(super) re: f64,
    pub(super) im: f64,
    pub(super) norm2: f64,
    pub(super) wz: [f64; 2],
    pub(super) comp_w0: [f64; 3],
    pub(super) comp_re: [f64; 3],
    pub(super) comp_im: [f64; 3],
}

#[inline(always)]
fn record_echoes(
    step_idx: usize,
    phi: f64,
    weights: (f64, f64),
    region: u8,
    plan: &EventPlan,
    next_echo: &mut usize,
    echoes: &mut [EchoAcc],
) {
    let (weight, init_weight) = weights;
    let done = step_idx + 1;
    while *next_echo < plan.echo_steps.len() && plan.echo_steps[*next_echo] == done {
        let (s, c) = phi.sin_cos();
        let wc = weight * c;
        let ws = weight * s;
        let slot = &mut echoes[*next_echo];
        slot.re += wc;
        slot.im += ws;
        slot.norm2 += weight * weight;
        slot.wz[0] += init_weight * wc;
        slot.wz[1] += init_weight * ws;
        let ri = (region as usize).min(2);
        slot.comp_w0[ri] += init_weight;
        slot.comp_re[ri] += wc;
        slot.comp_im[ri] += ws;
        *next_echo += 1;
    }
}

#[inline(always)]
fn apply_refocus(step_idx: usize, b0_sign: &mut f64, plan: &EventPlan, next_ref: &mut usize) {
    while *next_ref < plan.refocus_steps.len() && plan.refocus_steps[*next_ref] == step_idx {
        *b0_sign = -*b0_sign;
        *next_ref += 1;
    }
}

pub(super) struct WalkOut {
    /// Total phase, and the part of it from local fields.
    pub(super) phi: f64,
    pub(super) phi_b0: f64,
    pub(super) weight: f64,
    pub(super) init_weight: f64,
    pub(super) region: u8,
    pub(super) omega_sum: f64,
    pub(super) msd: f64,
    pub(super) walls: Walls,
}

struct WalkCtx<'a> {
    waves: &'a [[f64; 3]],
    dt_s: f64,
    g_fac: f64,
    vel: &'a CompiledVelocity,
    wall_dyn: WallDynamics,
    plan: &'a EventPlan,
}

impl WalkCtx<'_> {
    #[inline]
    fn drift_at(&self, pos: [f64; 3], step_idx: usize) -> [f64; 3] {
        if !self.vel.is_active() {
            return [0.0; 3];
        }
        let v = self.vel.eval(pos, (step_idx as f64 + 0.5) * self.dt_s);
        [v[0] * self.dt_s, v[1] * self.dt_s, v[2] * self.dt_s]
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_walker(
    sub: &CompiledSubstrate,
    waves: &[[f64; 3]],
    dt_s: f64,
    vel: &CompiledVelocity,
    wall_dyn: WallDynamics,
    plan: &EventPlan,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> Result<WalkOut, Error> {
    let ctx = WalkCtx { waves, dt_s, g_fac: 0.5 * GAMMA * dt_s, vel, wall_dyn, plan };
    Ok(match sub {
        CompiledSubstrate::Free { sigma, relax } => walk_free(&ctx, *sigma, *relax, echoes, rng),
        CompiledSubstrate::ParallelPlates(d) => walk_plates(d, &ctx, echoes, rng),
        CompiledSubstrate::ClosedSphere { radius, sigma, relax } => {
            walk_closed_sphere(&ctx, *radius, *sigma, *relax, echoes, rng)
        }
        CompiledSubstrate::PeriodicSpheres(d) => walk_periodic_spheres(d, &ctx, echoes, rng),
        CompiledSubstrate::ClosedCylinder(d) => walk_closed_cylinder(d, &ctx, echoes, rng),
        CompiledSubstrate::PeriodicCylinders(d) => walk_periodic_cylinders(d, &ctx, echoes, rng),
        CompiledSubstrate::Mesh(d) => walk_mesh(d, &ctx, echoes, rng)?,
        CompiledSubstrate::MultiComp(d) => walk_multicomp(d, &ctx, echoes, rng)?,
    })
}

fn walk_free(
    ctx: &WalkCtx<'_>,
    sigma: f64,
    relax: RelaxFactors,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let mut r = [0.0_f64; 3];
    let mut phi = 0.0_f64;
    let mut weight = 1.0_f64;
    let track_echo = !ctx.plan.echo_steps.is_empty();
    let mut next_echo = 0usize;
    for (step_idx, &g) in ctx.waves.iter().enumerate() {
        let dr = rng.normal3();
        let dv = ctx.drift_at(r, step_idx);
        let next = [
            r[0] + sigma * dr[0] + dv[0],
            r[1] + sigma * dr[1] + dv[1],
            r[2] + sigma * dr[2] + dv[2],
        ];
        phi += ctx.g_fac
            * (g[0] * (r[0] + next[0]) + g[1] * (r[1] + next[1]) + g[2] * (r[2] + next[2]));
        r = next;
        if track_echo {
            weight *= relax.step_in;
            record_echoes(step_idx, phi, (weight, 1.0), 0, ctx.plan, &mut next_echo, echoes);
        }
    }
    if !track_echo {
        weight = relax.step_in.powi(ctx.waves.len() as i32);
    }
    WalkOut {
        phi,
        phi_b0: 0.0,
        weight,
        init_weight: 1.0,
        region: 0,
        omega_sum: 0.0,
        msd: dot3(r, r),
        walls: Walls::default(),
    }
}

fn walk_plates(
    d: &ParallelPlatesData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let spacing = d.spacing;
    let sigma = d.sigma;
    let relax = d.relax;
    let waves_local = &d.waves_local;
    let mut x_n = rng.uniform_open() * spacing;
    let mut x_u = 0.0_f64;
    let mut x_v = 0.0_f64;
    let x_n0 = x_n;
    let mut cell = 0_i64;
    let mut phi = 0.0_f64;
    let mut weight = 1.0_f64;
    let mut walls = Walls::default();
    let track_echo = !ctx.plan.echo_steps.is_empty();
    let mut next_echo = 0usize;

    for (step_idx, &[gu, gv, gn]) in waves_local.iter().enumerate() {
        let prev_u = x_u;
        let prev_v = x_v;
        let prev_n = cell as f64 * spacing + x_n;

        let [u, v, n] = d.basis;
        let dv = if ctx.vel.is_active() {
            let lab = [
                x_u * u[0] + x_v * v[0] + prev_n * n[0],
                x_u * u[1] + x_v * v[1] + prev_n * n[1],
                x_u * u[2] + x_v * v[2] + prev_n * n[2],
            ];
            let d3 = ctx.drift_at(lab, step_idx);
            [dot3(d3, u), dot3(d3, v), dot3(d3, n)]
        } else {
            [0.0; 3]
        };

        x_u += sigma * rng.normal() + dv[0];
        x_v += sigma * rng.normal() + dv[1];
        let rem = sigma * rng.normal() + dv[2];
        weight *= step_plates(d, &mut x_n, &mut cell, rem, &mut walls, rng);
        let next_n = cell as f64 * spacing + x_n;
        phi += ctx.g_fac * (gu * (prev_u + x_u) + gv * (prev_v + x_v) + gn * (prev_n + next_n));
        if track_echo {
            weight *= relax.step_in;
            record_echoes(step_idx, phi, (weight, 1.0), 0, ctx.plan, &mut next_echo, echoes);
        }
    }
    if !track_echo {
        weight *= relax.step_in.powi(waves_local.len() as i32);
    }
    let dn = cell as f64 * spacing + x_n - x_n0;
    WalkOut {
        phi,
        phi_b0: 0.0,
        weight,
        init_weight: 1.0,
        region: 0,
        omega_sum: 0.0,
        msd: x_u * x_u + x_v * x_v + dn * dn,
        walls,
    }
}

fn walk_closed_sphere(
    ctx: &WalkCtx<'_>,
    radius: f64,
    sigma: f64,
    relax: RelaxFactors,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let dyn_active = ctx.wall_dyn.is_active();
    let s0 = ctx.wall_dyn.scale_at(0.0);
    let q0 = sample_uniform_ball(radius, rng);
    let r0 = [q0[0] * s0, q0[1] * s0, q0[2] * s0];
    let mut q = q0;
    let mut r = r0;
    let mut phi = 0.0_f64;
    let mut weight = 1.0_f64;
    let mut walls = Walls::default();
    let track_echo = !ctx.plan.echo_steps.is_empty();
    let mut next_echo = 0usize;

    for (step_idx, &g) in ctx.waves.iter().enumerate() {
        let s_cur =
            if dyn_active { ctx.wall_dyn.scale_at(step_idx as f64 * ctx.dt_s) } else { 1.0 };
        let s_next =
            if dyn_active { ctx.wall_dyn.scale_at((step_idx + 1) as f64 * ctx.dt_s) } else { 1.0 };
        let inv_s = 1.0 / s_cur;
        let dv = ctx.drift_at(r, step_idx);
        let dq = [
            (sigma * rng.normal() + dv[0]) * inv_s,
            (sigma * rng.normal() + dv[1]) * inv_s,
            (sigma * rng.normal() + dv[2]) * inv_s,
        ];
        weight *= step_ball(&mut q, dq, radius, relax.surf_in, &mut walls);
        let r_next = [q[0] * s_next, q[1] * s_next, q[2] * s_next];
        phi += ctx.g_fac
            * (g[0] * (r[0] + r_next[0]) + g[1] * (r[1] + r_next[1]) + g[2] * (r[2] + r_next[2]));
        r = r_next;
        if track_echo {
            weight *= relax.step_in;
            record_echoes(step_idx, phi, (weight, 1.0), 0, ctx.plan, &mut next_echo, echoes);
        }
    }
    if !track_echo {
        weight *= relax.step_in.powi(ctx.waves.len() as i32);
    }
    let d = sub3(r, r0);
    WalkOut {
        phi,
        phi_b0: 0.0,
        weight,
        init_weight: 1.0,
        region: 0,
        omega_sum: 0.0,
        msd: dot3(d, d),
        walls,
    }
}

fn walk_periodic_spheres(
    d: &PeriodicSpheresData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let r0 = [
        (rng.uniform_open() - 0.5) * d.spacing,
        (rng.uniform_open() - 0.5) * d.spacing,
        (rng.uniform_open() - 0.5) * d.spacing,
    ];
    let mut r = r0;
    let mut inside = dot3(r, r) < d.radius * d.radius;
    let mut phi_grad = 0.0_f64;
    let mut phi_b0 = 0.0_f64;
    let mut b0_sign = 1.0_f64;
    let mut omega_sum = 0.0_f64;
    let mut weight = 1.0_f64;
    let mut walls = Walls::default();
    let mut next_ref = 0usize;
    let mut next_echo = 0usize;

    for (step_idx, &g) in ctx.waves.iter().enumerate() {
        apply_refocus(step_idx, &mut b0_sign, ctx.plan, &mut next_ref);
        weight *= if inside { d.relax.step_in } else { d.relax.step_ex };
        let mut next = r;
        let unit = rng.normal3();
        let dv = ctx.drift_at(r, step_idx);
        weight *= step_periodic_spheres(d, &mut next, &mut inside, unit, dv, &mut walls, rng);
        phi_grad += ctx.g_fac
            * (g[0] * (r[0] + next[0]) + g[1] * (r[1] + next[1]) + g[2] * (r[2] + next[2]));
        if d.dipole.active {
            let mid = [0.5 * (r[0] + next[0]), 0.5 * (r[1] + next[1]), 0.5 * (r[2] + next[2])];
            let omega = d.dipole.omega(wrap3(mid, d.spacing), inside);
            phi_b0 += b0_sign * omega * ctx.dt_s;
            omega_sum += omega * ctx.dt_s;
        }
        r = next;
        let region = if inside { 0 } else { 2 };
        record_echoes(
            step_idx,
            b0_sign * (phi_grad + phi_b0),
            (weight, 1.0),
            region,
            ctx.plan,
            &mut next_echo,
            echoes,
        );
    }
    let disp = sub3(r, r0);
    WalkOut {
        phi: b0_sign * (phi_grad + phi_b0),
        phi_b0: b0_sign * phi_b0,
        weight,
        init_weight: 1.0,
        region: if inside { 0 } else { 2 },
        omega_sum,
        msd: dot3(disp, disp),
        walls,
    }
}

fn walk_closed_cylinder(
    d: &ClosedCylinderData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let has_sheath = d.outer_radius > d.radius;
    let spawn_r = if has_sheath && d.myelin_density > 0.0 { d.outer_radius } else { d.radius };
    let (mut xu, mut xv) = sample_uniform_disk(spawn_r, rng);
    let (xu0, xv0) = (xu, xv);
    let mut xw = 0.0_f64;
    let r_sq = d.radius * d.radius;
    let r_out_sq = d.outer_radius * d.outer_radius;
    let in_myelin = has_sheath && d.myelin_density > 0.0 && (xu * xu + xv * xv) > r_sq;
    let init_weight = if in_myelin { d.myelin_density } else { 1.0 };
    let region = if in_myelin { 1 } else { 0 };
    let mut phi_grad = 0.0_f64;
    let mut phi_b0 = 0.0_f64;
    let mut b0_sign = 1.0_f64;
    let mut omega_sum = 0.0_f64;
    let mut weight = init_weight;
    let mut walls = Walls::default();
    let mut next_ref = 0usize;
    let mut next_echo = 0usize;
    let inner_omega = if d.dipole.active && has_sheath && !in_myelin {
        d.dipole.int_coeff_rad_s * (d.outer_radius / d.radius).ln()
    } else {
        0.0
    };
    let step_relax = if in_myelin { d.relax.step_myelin } else { d.relax.step_in };
    let track_echo = !ctx.plan.echo_steps.is_empty();
    let ann = AnnulusGeom {
        r_in: d.radius,
        r_in_sq: r_sq,
        r_out: d.outer_radius,
        r_out_sq,
        surf_factor: d.relax.surf_myelin,
    };
    let (two_cx, two_cy) = (2.0 * d.center[0], 2.0 * d.center[1]);

    for (step_idx, &[gu, gv, gw]) in d.waves_local.iter().enumerate() {
        apply_refocus(step_idx, &mut b0_sign, ctx.plan, &mut next_ref);
        let (pu, pv, pw) = (xu, xv, xw);
        if in_myelin {
            if d.sigma_myelin > 0.0 {
                xw += d.sigma_myelin * rng.normal();
                let su = d.sigma_myelin * rng.normal();
                let sv = d.sigma_myelin * rng.normal();
                let wf = step_in_annulus(&mut xu, &mut xv, su, sv, ann, &mut walls);
                weight *= wf;
            }
            phi_grad +=
                ctx.g_fac * (gu * (pu + xu + two_cx) + gv * (pv + xv + two_cy) + gw * (pw + xw));
            if d.dipole.active {
                let omega =
                    d.dipole.sheath_self_omega(0.5 * (pu + xu), 0.5 * (pv + xv), r_sq, r_out_sq);
                phi_b0 += b0_sign * omega * ctx.dt_s;
                omega_sum += omega * ctx.dt_s;
            }
        } else {
            let [u, v, w] = d.basis;
            let dv = if ctx.vel.is_active() {
                let lab = [
                    (xu + d.center[0]) * u[0] + (xv + d.center[1]) * v[0] + xw * w[0],
                    (xu + d.center[0]) * u[1] + (xv + d.center[1]) * v[1] + xw * w[1],
                    (xu + d.center[0]) * u[2] + (xv + d.center[1]) * v[2] + xw * w[2],
                ];
                let d3 = ctx.drift_at(lab, step_idx);
                [dot3(d3, u), dot3(d3, v), dot3(d3, w)]
            } else {
                [0.0; 3]
            };
            xw += d.sigma * rng.normal() + dv[2];
            let su = d.sigma * rng.normal() + dv[0];
            let sv = d.sigma * rng.normal() + dv[1];
            weight *= step_disk(&mut xu, &mut xv, [su, sv], d.radius, d.relax.surf_in, &mut walls);
            phi_grad +=
                ctx.g_fac * (gu * (pu + xu + two_cx) + gv * (pv + xv + two_cy) + gw * (pw + xw));
            if inner_omega != 0.0 {
                phi_b0 += b0_sign * inner_omega * ctx.dt_s;
                omega_sum += inner_omega * ctx.dt_s;
            }
        }
        if track_echo {
            weight *= step_relax;
            record_echoes(
                step_idx,
                b0_sign * (phi_grad + phi_b0),
                (weight, init_weight),
                region,
                ctx.plan,
                &mut next_echo,
                echoes,
            );
        }
    }
    if !track_echo {
        weight *= step_relax.powi(d.waves_local.len() as i32);
    }
    let du = xu - xu0;
    let dv = xv - xv0;
    WalkOut {
        phi: b0_sign * (phi_grad + phi_b0),
        phi_b0: b0_sign * phi_b0,
        weight,
        init_weight,
        region,
        omega_sum,
        msd: du * du + dv * dv + xw * xw,
        walls,
    }
}

fn walk_periodic_cylinders(
    d: &PeriodicCylindersData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> WalkOut {
    let allow_myelin = d.myelin_density > 0.0;
    let (mut xu, mut xv, mut comp) = {
        let mut found = (d.cyls[0].cx, d.cyls[0].cy, CylRegion::Intra(0));
        for _ in 0..MAX_SPAWN_TRIES {
            let x = rng.uniform_open() * d.box_size[0];
            let y = rng.uniform_open() * d.box_size[1];
            let c = classify_cylinder_grid(x, y, &d.cyls, &d.grid, d.box_size);
            if allow_myelin || !matches!(c, CylRegion::Myelin(_)) {
                found = (x, y, c);
                break;
            }
        }
        found
    };
    let (xu0, xv0) = (xu, xv);
    let mut xw = 0.0_f64;
    let init_weight = if matches!(comp, CylRegion::Myelin(_)) { d.myelin_density } else { 1.0 };
    let mut phi_grad = 0.0_f64;
    let mut phi_b0 = 0.0_f64;
    let mut b0_sign = 1.0_f64;
    let mut omega_sum = 0.0_f64;
    let mut weight = init_weight;
    let mut walls = Walls::default();
    let mut next_ref = 0usize;
    let mut next_echo = 0usize;

    for (step_idx, &[gu, gv, gw]) in d.waves_local.iter().enumerate() {
        apply_refocus(step_idx, &mut b0_sign, ctx.plan, &mut next_ref);
        let (pu, pv, pw) = (xu, xv, xw);
        let (sig, keep) = match comp {
            CylRegion::Intra(_) => (d.sigma_in, d.relax.step_in),
            CylRegion::Myelin(_) => (d.sigma_myelin, d.relax.step_myelin),
            CylRegion::Extra => (d.sigma_ex, d.relax.step_ex),
        };
        weight *= keep;
        if sig > 0.0 || ctx.vel.is_active() {
            let [u, v, w] = d.basis;
            let dv = if ctx.vel.is_active() {
                let lab = [
                    xu * u[0] + xv * v[0] + xw * w[0],
                    xu * u[1] + xv * v[1] + xw * w[1],
                    xu * u[2] + xv * v[2] + xw * w[2],
                ];
                let d3 = ctx.drift_at(lab, step_idx);
                [dot3(d3, u), dot3(d3, v), dot3(d3, w)]
            } else {
                [0.0; 3]
            };
            xw += sig * rng.normal() + dv[2];
            let step = [sig * rng.normal() + dv[0], sig * rng.normal() + dv[1]];
            weight *=
                step_periodic_cylinders(d, &mut xu, &mut xv, &mut comp, step, &mut walls, rng);
        }

        phi_grad += ctx.g_fac * (gu * (pu + xu) + gv * (pv + xv) + gw * (pw + xw));
        if d.dipole.active {
            let mx = (0.5 * (pu + xu)).rem_euclid(d.box_size[0]);
            let my = (0.5 * (pv + xv)).rem_euclid(d.box_size[1]);
            let omega =
                myelin_dipole_omega([mx, my], comp, &d.cyls, d.box_size, d.dipole, &d.field);
            phi_b0 += b0_sign * omega * ctx.dt_s;
            omega_sum += omega * ctx.dt_s;
        }
        record_echoes(
            step_idx,
            b0_sign * (phi_grad + phi_b0),
            (weight, init_weight),
            comp.code(),
            ctx.plan,
            &mut next_echo,
            echoes,
        );
    }
    let du = xu - xu0;
    let dv = xv - xv0;
    WalkOut {
        phi: b0_sign * (phi_grad + phi_b0),
        phi_b0: b0_sign * phi_b0,
        weight,
        init_weight,
        region: comp.code(),
        omega_sum,
        msd: du * du + dv * dv + xw * xw,
        walls,
    }
}

fn walk_mesh(
    d: &MeshData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> Result<WalkOut, Error> {
    let (r0, mut inside) = d.spawn(rng)?;
    let mut r = r0;
    let mut phi_grad = 0.0_f64;
    let mut phi_b0 = 0.0_f64;
    let mut b0_sign = 1.0_f64;
    let mut omega_sum = 0.0_f64;
    let mut weight = 1.0_f64;
    let mut walls = Walls::default();
    let has_refocus = !ctx.plan.refocus_steps.is_empty();
    let mut next_ref = 0usize;
    let mut next_echo = 0usize;

    for (step_idx, &g) in ctx.waves.iter().enumerate() {
        if has_refocus {
            apply_refocus(step_idx, &mut b0_sign, ctx.plan, &mut next_ref);
        }
        let mut cur = r;
        weight *= if inside { d.relax.step_in } else { d.relax.step_ex };
        let sig = if inside { d.sigma_in } else { d.sigma_ex };
        let dv = ctx.drift_at(r, step_idx);
        let step =
            [sig * rng.normal() + dv[0], sig * rng.normal() + dv[1], sig * rng.normal() + dv[2]];
        weight *= step_mesh(d, &mut cur, &mut inside, step, &mut walls, rng);
        phi_grad +=
            ctx.g_fac * (g[0] * (r[0] + cur[0]) + g[1] * (r[1] + cur[1]) + g[2] * (r[2] + cur[2]));
        if d.dipole.active {
            let mid = [0.5 * (r[0] + cur[0]), 0.5 * (r[1] + cur[1]), 0.5 * (r[2] + cur[2])];
            let om = match d.periodic_box {
                Some(pbox) => d.dipole.omega_periodic(mid, d.periodic_origin, pbox),
                None => d.dipole.omega(mid),
            };
            phi_b0 += b0_sign * om * ctx.dt_s;
            omega_sum += om * ctx.dt_s;
        }
        r = cur;
        let region = if inside { 0 } else { 2 };
        record_echoes(
            step_idx,
            b0_sign * (phi_grad + phi_b0),
            (weight, 1.0),
            region,
            ctx.plan,
            &mut next_echo,
            echoes,
        );
    }
    let disp = sub3(r, r0);
    Ok(WalkOut {
        phi: b0_sign * (phi_grad + phi_b0),
        phi_b0: b0_sign * phi_b0,
        weight,
        init_weight: 1.0,
        region: if inside { 0 } else { 2 },
        omega_sum,
        msd: dot3(disp, disp),
        walls,
    })
}

fn walk_multicomp(
    d: &MultiCompData,
    ctx: &WalkCtx<'_>,
    echoes: &mut [EchoAcc],
    rng: &mut Rng,
) -> Result<WalkOut, Error> {
    let (mut q, mut comp, init_weight) = d.spawn(rng)?;
    let extra = d.extra_id();
    let dyn_active = d.wall_dynamics.is_active();
    let s0 = d.wall_dynamics.scale_at(0.0);
    let r0 = [q[0] * s0, q[1] * s0, q[2] * s0];
    let mut r_unwrapped = r0;
    let mut phi_grad = 0.0_f64;
    let mut phi_b0 = 0.0_f64;
    let mut omega_sum = 0.0_f64;
    let mut b0_sign = 1.0_f64;
    let mut weight = init_weight;
    let mut walls = Walls::default();
    let has_refocus = !ctx.plan.refocus_steps.is_empty();
    let mut next_ref = 0usize;
    let mut next_echo = 0usize;
    let mut om_prev = d.omega_rad_s(comp, q);

    for (step_idx, &g) in ctx.waves.iter().enumerate() {
        if has_refocus {
            apply_refocus(step_idx, &mut b0_sign, ctx.plan, &mut next_ref);
        }
        let s_cur =
            if dyn_active { d.wall_dynamics.scale_at(step_idx as f64 * ctx.dt_s) } else { 1.0 };
        let s_next = if dyn_active {
            d.wall_dynamics.scale_at((step_idx + 1) as f64 * ctx.dt_s)
        } else {
            1.0
        };
        let inv_s = 1.0 / s_cur;
        let prev_comp = comp;
        let sig = d.sigma(comp) * inv_s;
        let dv = ctx.drift_at(r_unwrapped, step_idx);
        let step_q = [
            sig * rng.normal() + dv[0] * inv_s,
            sig * rng.normal() + dv[1] * inv_s,
            sig * rng.normal() + dv[2] * inv_s,
        ];
        let (surf, dq) = d.step_walker(&mut q, &mut comp, step_q, &mut walls, rng);
        weight *= surf;
        // Geometric-mean T2 decay if compartment changed mid-step.
        let e2 = if comp == prev_comp {
            d.e2_step(comp)
        } else {
            (d.e2_step(prev_comp) * d.e2_step(comp)).sqrt()
        };
        weight *= e2;
        let om_next = d.omega_rad_s(comp, q);
        let om = 0.5 * (om_prev + om_next);
        om_prev = om_next;
        if om != 0.0 {
            phi_b0 += b0_sign * om * ctx.dt_s;
            omega_sum += om * ctx.dt_s;
        }
        let r_prev = r_unwrapped;
        if dyn_active {
            // Physical displacement includes both diffusive motion and membrane expansion.
            let dr_sw = [(s_next - s_cur) * q[0], (s_next - s_cur) * q[1], (s_next - s_cur) * q[2]];
            r_unwrapped = [
                r_prev[0] + s_cur * dq[0] + dr_sw[0],
                r_prev[1] + s_cur * dq[1] + dr_sw[1],
                r_prev[2] + s_cur * dq[2] + dr_sw[2],
            ];
        } else {
            r_unwrapped = [r_prev[0] + dq[0], r_prev[1] + dq[1], r_prev[2] + dq[2]];
        }
        phi_grad += ctx.g_fac
            * (g[0] * (r_prev[0] + r_unwrapped[0])
                + g[1] * (r_prev[1] + r_unwrapped[1])
                + g[2] * (r_prev[2] + r_unwrapped[2]));
        let region = if comp == extra { 2 } else { 0 };
        record_echoes(
            step_idx,
            b0_sign * (phi_grad + phi_b0),
            (weight, init_weight),
            region,
            ctx.plan,
            &mut next_echo,
            echoes,
        );
    }
    let disp = sub3(r_unwrapped, r0);
    Ok(WalkOut {
        phi: b0_sign * (phi_grad + phi_b0),
        phi_b0: b0_sign * phi_b0,
        weight,
        init_weight,
        region: if comp == extra { 2 } else { 0 },
        omega_sum,
        msd: dot3(disp, disp),
        walls,
    })
}

pub(super) fn sample_uniform_disk(radius: f64, rng: &mut Rng) -> (f64, f64) {
    let r = radius * rng.uniform_open().sqrt();
    let (s, c) = (TAU * rng.uniform_open()).sin_cos();
    (r * c, r * s)
}

pub(super) fn sample_uniform_ball(radius: f64, rng: &mut Rng) -> [f64; 3] {
    loop {
        let x = 2.0 * rng.uniform_open() - 1.0;
        let y = 2.0 * rng.uniform_open() - 1.0;
        let z = 2.0 * rng.uniform_open() - 1.0;
        if x * x + y * y + z * z <= 1.0 {
            return [x * radius, y * radius, z * radius];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Neighbouring walkers start from states without a word in common, also when the seeds of two
    /// runs lie as far apart as SplitMix64 steps.
    #[test]
    fn walkers_share_no_part_of_their_state() {
        let mut words = std::collections::HashSet::new();
        for seed in [7, 7_u64.wrapping_add(0x9E37_79B9_7F4A_7C15)] {
            for id in 0..5000 {
                for word in Rng::for_walker(seed, id).s {
                    assert!(words.insert(word), "walker {id} of seed {seed} repeats a word");
                }
            }
        }
    }
}
