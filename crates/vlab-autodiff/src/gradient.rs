//! Exact reverse-mode automatic differentiation for MRI gradient hardware constraints:
//! - **IEC 60601-2-33 hyperbolic PNS** convolution and exact transpose-convolution adjoint,
//! - **Parametric multi-exponential GIRF / eddy-current** filter and exact recursive adjoint,
//! - **`GradientDesignProblem`**: direct L-BFGS-B / Adam waveform optimisation targeting
//!   arbitrary gradient moments `(m0, m1, m2)` after eddy-current distortion under amplitude,
//!   slew-rate, and PNS safety limits.

use super::objectives::{Objective, ObjectiveEval};
use serde::{Deserialize, Serialize};
use vlab_hardware::{
    concomitant::Concomitant,
    pns::{SafeAxis, fft},
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};

/// Above this waveform length, IEC PNS convolution & transpose switch to exact O(N log N) FFT.
const PNS_FFT_THRESHOLD: usize = 512;

/// Differentiable IEC 60601-2-33 hyperbolic PNS constraint penalty.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PnsConstraint {
    /// Chronaxie time constant `c` in seconds (e.g. `0.36e-3` s).
    pub chronaxie_s: f64,
    /// Rheobase slew-rate threshold `s_min` in T/(m*s) (e.g. `20.0` T/m/s).
    pub s_min_t_m_s: f64,
    /// Allowed fractional PNS threshold `R_limit` (e.g. `0.8` = 80% of stimulation threshold).
    pub limit_fraction: f64,
    /// Quadratic penalty weight on `sum_k max(0, |R_k| - limit)^2 * dt`.
    pub weight: f64,
}

impl PnsConstraint {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.chronaxie_s.is_finite()
            || self.chronaxie_s <= 0.0
            || !self.s_min_t_m_s.is_finite()
            || self.s_min_t_m_s <= 0.0
            || !self.limit_fraction.is_finite()
            || self.limit_fraction < 0.0
            || !self.weight.is_finite()
            || self.weight < 0.0
        {
            return Err(Kind::Usage.error("invalid PnsConstraint parameters"));
        }
        Ok(())
    }
}

/// Computes the exact causal IEC PNS kernel `h[d]` for lags `0..=n`, plus optional precomputed FFT.
fn iec_kernel(pns: &PnsConstraint, n: usize, dt_s: f64) -> Vec<f64> {
    let scale = dt_s / pns.s_min_t_m_s;
    (0..=n)
        .map(|d| {
            let denom = pns.chronaxie_s + (d as f64 + 0.5) * dt_s;
            scale * pns.chronaxie_s / (denom * denom)
        })
        .collect()
}

/// Exact causal discrete convolution `y[k] = sum_{j=0..=k} h[k - j] * x[j]` (length `m`).
fn causal_convolve(x: &[f64], h: &[f64], h_fft: Option<&[[f64; 2]]>) -> Vec<f64> {
    let m = x.len();
    if let Some(hf) = h_fft {
        let n_fft = hf.len();
        let mut buf = vec![[0.0; 2]; n_fft];
        for (slot, &v) in buf.iter_mut().zip(x) {
            slot[0] = v;
        }
        fft(&mut buf, false);
        for (b, &k) in buf.iter_mut().zip(hf) {
            *b = [b[0] * k[0] - b[1] * k[1], b[0] * k[1] + b[1] * k[0]];
        }
        fft(&mut buf, true);
        return buf[..m].iter().map(|c| c[0]).collect();
    }
    let mut y = vec![0.0_f64; m];
    for (j, &xj) in x.iter().enumerate() {
        if xj != 0.0 {
            for (dst, &hd) in y[j..].iter_mut().zip(h) {
                *dst += xj * hd;
            }
        }
    }
    y
}

/// Exact transpose correlation `bar_x[j] = sum_{k=j..m} h[k - j] * bar_y[k]` (length `m`).
fn causal_correlate(bar_y: &[f64], h: &[f64], h_fft: Option<&[[f64; 2]]>) -> Vec<f64> {
    let m = bar_y.len();
    if let Some(hf) = h_fft {
        let n_fft = hf.len();
        let mut buf = vec![[0.0; 2]; n_fft];
        for (slot, &v) in buf.iter_mut().zip(bar_y) {
            slot[0] = v;
        }
        fft(&mut buf, false);
        // Multiply by conj(H_fft) for exact transpose correlation.
        for (b, &k) in buf.iter_mut().zip(hf) {
            *b = [b[0] * k[0] + b[1] * k[1], -b[0] * k[1] + b[1] * k[0]];
        }
        fft(&mut buf, true);
        return buf[..m].iter().map(|c| c[0]).collect();
    }
    let h_back: Vec<f64> = h.iter().rev().copied().collect();
    let mut bar_x = vec![0.0_f64; m];
    for (k, &by) in bar_y.iter().enumerate() {
        if by != 0.0 {
            for (b, &hd) in bar_x[..=k].iter_mut().zip(&h_back[(m - 1) - k..]) {
                *b += by * hd;
            }
        }
    }
    bar_x
}

fn kernel_fft_if_large(h: &[f64]) -> Option<Vec<[f64; 2]>> {
    if h.len() <= PNS_FFT_THRESHOLD + 1 {
        return None;
    }
    let n_fft = (2 * h.len()).next_power_of_two();
    let mut buf = vec![[0.0; 2]; n_fft];
    for (slot, &v) in buf.iter_mut().zip(h) {
        slot[0] = v;
    }
    fft(&mut buf, false);
    Some(buf)
}

/// Evaluate exact discrete IEC PNS response `R[0..=n]` for gradient waveform `g[0..n]` (T/m)
/// sampled at `dt_s`, which returns to zero after its last step, and return `(penalty_loss, d(penalty)/dg)`.
/// Automatically uses exact O(N log N) FFT convolution/correlation above 512 samples.
pub fn pns_penalty_and_grad(
    pns: &PnsConstraint,
    g: &[f64],
    dt_s: f64,
) -> Result<(f64, Vec<f64>), Error> {
    pns.validate()?;
    let n = g.len();
    if n == 0 || !dt_s.is_finite() || dt_s <= 0.0 || !g.iter().all(|v| v.is_finite()) {
        return Err(
            Kind::Usage.error("pns_penalty_and_grad requires non-empty finite g and dt_s > 0")
        );
    }
    let inv_dt = 1.0 / dt_s;
    let slew: Vec<f64> = (0..=n)
        .map(|j| {
            let before = if j == 0 { 0.0 } else { g[j - 1] };
            (g.get(j).copied().unwrap_or(0.0) - before) * inv_dt
        })
        .collect();
    let h = iec_kernel(pns, n, dt_s);
    let h_fft = kernel_fft_if_large(&h);
    let response = causal_convolve(&slew, &h, h_fft.as_deref());

    let mut loss = 0.0_f64;
    let mut bar_r = vec![0.0_f64; n + 1];
    for (k, &r) in response.iter().enumerate() {
        let ex = r.abs() - pns.limit_fraction;
        if ex > 0.0 {
            loss += pns.weight * ex * ex * dt_s;
            bar_r[k] = 2.0 * pns.weight * ex * dt_s * r.signum();
        }
    }
    if loss == 0.0 {
        return Ok((0.0, vec![0.0; n]));
    }
    let bar_slew = causal_correlate(&bar_r, &h, h_fft.as_deref());
    let grad = bar_slew.windows(2).map(|b| (b[0] - b[1]) * inv_dt).collect();
    Ok((loss, grad))
}

/// Evaluate exact 3-axis Euclidean vector IEC PNS penalty `sum_k max(0, |R(k)| - limit)^2 dt`
/// and reverse-mode gradient `d(penalty)/dg` for 3D gradient waveform `g[0..n]` (T/m).
pub fn vector_pns_penalty_and_grad(
    axes: &[PnsConstraint; 3],
    limit_fraction: f64,
    weight: f64,
    g: &[[f64; 3]],
    dt_s: f64,
) -> Result<(f64, Vec<[f64; 3]>), Error> {
    for ax in axes {
        ax.validate()?;
    }
    let n = g.len();
    if n == 0
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !limit_fraction.is_finite()
        || limit_fraction < 0.0
        || !weight.is_finite()
        || weight < 0.0
        || !g.iter().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid inputs to vector_pns_penalty_and_grad"));
    }
    let inv_dt = 1.0 / dt_s;
    let mut kernels = Vec::with_capacity(3);
    let mut h_ffts = Vec::with_capacity(3);
    let mut responses = Vec::with_capacity(3);
    for (a, pns) in axes.iter().enumerate() {
        let slew: Vec<f64> = (0..=n)
            .map(|j| {
                let before = if j == 0 { 0.0 } else { g[j - 1][a] };
                (g.get(j).map_or(0.0, |v| v[a]) - before) * inv_dt
            })
            .collect();
        let h = iec_kernel(pns, n, dt_s);
        let hf = kernel_fft_if_large(&h);
        responses.push(causal_convolve(&slew, &h, hf.as_deref()));
        kernels.push(h);
        h_ffts.push(hf);
    }

    let mut loss = 0.0_f64;
    let mut bar_r = [vec![0.0_f64; n + 1], vec![0.0_f64; n + 1], vec![0.0_f64; n + 1]];
    for k in 0..=n {
        let (rx, ry, rz) = (responses[0][k], responses[1][k], responses[2][k]);
        let norm = (rx * rx + ry * ry + rz * rz).sqrt();
        let ex = norm - limit_fraction;
        if ex > 0.0 && norm > 0.0 {
            loss += weight * ex * ex * dt_s;
            let fac = 2.0 * weight * ex * dt_s / norm;
            bar_r[0][k] = fac * rx;
            bar_r[1][k] = fac * ry;
            bar_r[2][k] = fac * rz;
        }
    }

    if loss == 0.0 {
        return Ok((0.0, vec![[0.0_f64; 3]; n]));
    }

    let mut grad = vec![[0.0_f64; 3]; n];
    for a in 0..3 {
        let bar_slew = causal_correlate(&bar_r[a], &kernels[a], h_ffts[a].as_deref());
        for j in 0..n {
            grad[j][a] = (bar_slew[j] - bar_slew[j + 1]) * inv_dt;
        }
    }
    Ok((loss, grad))
}

/// Evaluate exact 3-axis Hebrank & Gebhardt SAFE 3-filter PNS penalty and O(N) reverse-mode
/// recursive adjoint for a 3D gradient waveform `g[0..n]` (T/m) sampled at `dt_s`.
pub fn safe_pns_penalty_and_grad(
    axes: &[SafeAxis; 3],
    limit_fraction: f64,
    weight: f64,
    g: &[[f64; 3]],
    dt_s: f64,
) -> Result<(f64, Vec<[f64; 3]>), Error> {
    let n = g.len();
    if n == 0
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !limit_fraction.is_finite()
        || limit_fraction < 0.0
        || !weight.is_finite()
        || weight < 0.0
        || !g.iter().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid inputs to safe_pns_penalty_and_grad"));
    }
    for ax in axes {
        if !ax.g_scale.is_finite()
            || ax.g_scale <= 0.0
            || !ax.tau_s.iter().all(|t| t.is_finite() && *t > 0.0)
            || !ax.a.iter().all(|w| w.is_finite() && *w >= 0.0)
            || ax.a.iter().sum::<f64>() <= 0.0
        {
            return Err(Kind::Usage.error("invalid SafeAxis parameters"));
        }
    }

    let inv_dt = 1.0 / dt_s;
    let m = n + 1;
    let mut slews = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    let mut ys = [vec![[0.0; 3]; m], vec![[0.0; 3]; m], vec![[0.0; 3]; m]];
    let mut rs = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    let mut alphas = [[0.0; 3]; 3];
    let mut betas = [[0.0; 3]; 3];

    for a in 0..3 {
        let cfg = &axes[a];
        for f in 0..3 {
            let alpha = -(-dt_s / cfg.tau_s[f]).exp_m1();
            alphas[a][f] = alpha;
            betas[a][f] = 1.0 - alpha;
        }
        let mut y = [0.0; 3];
        for j in 0..m {
            let before = if j == 0 { 0.0 } else { g[j - 1][a] };
            let s = (g.get(j).map_or(0.0, |v| v[a]) - before) * inv_dt;
            slews[a][j] = s;
            let inputs = [s, s.abs(), s];
            for f in 0..3 {
                y[f] = betas[a][f] * y[f] + alphas[a][f] * inputs[f];
            }
            ys[a][j] = y;
            rs[a][j] =
                (cfg.a[0] * y[0].abs() + cfg.a[1] * y[1] + cfg.a[2] * y[2].abs()) / cfg.g_scale;
        }
    }

    let mut loss = 0.0_f64;
    let mut bar_r = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    for j in 0..m {
        let (rx, ry, rz) = (rs[0][j], rs[1][j], rs[2][j]);
        let norm = (rx * rx + ry * ry + rz * rz).sqrt();
        let ex = norm - limit_fraction;
        if ex > 0.0 && norm > 0.0 {
            loss += weight * ex * ex * dt_s;
            let fac = 2.0 * weight * ex * dt_s / norm;
            bar_r[0][j] = fac * rx;
            bar_r[1][j] = fac * ry;
            bar_r[2][j] = fac * rz;
        }
    }

    if loss == 0.0 {
        return Ok((0.0, vec![[0.0_f64; 3]; n]));
    }

    let mut grad = vec![[0.0_f64; 3]; n];
    for a in 0..3 {
        let cfg = &axes[a];
        let mut adj_y = [0.0_f64; 3];
        let mut bar_slew = vec![0.0_f64; m];
        for j in (0..m).rev() {
            let br = bar_r[a][j] / cfg.g_scale;
            let y = ys[a][j];
            let s = slews[a][j];
            let sgn = |v: f64| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            };
            adj_y[0] = betas[a][0] * adj_y[0] + br * cfg.a[0] * sgn(y[0]);
            adj_y[1] = betas[a][1] * adj_y[1] + br * cfg.a[1];
            adj_y[2] = betas[a][2] * adj_y[2] + br * cfg.a[2] * sgn(y[2]);
            bar_slew[j] = alphas[a][0] * adj_y[0]
                + alphas[a][1] * sgn(s) * adj_y[1]
                + alphas[a][2] * adj_y[2];
        }
        for j in 0..n {
            grad[j][a] = (bar_slew[j] - bar_slew[j + 1]) * inv_dt;
        }
    }
    Ok((loss, grad))
}

/// Differentiable concomitant (Maxwell) field phase penalty `weight * phi_cycles(r_m)^2`
/// and exact gradient `d(penalty)/dg` for a 3D gradient waveform `g[0..n]` (T/m) sampled at `dt_s`.
pub fn concomitant_penalty_and_grad(
    conc: Concomitant,
    r_m: Vec3,
    weight: f64,
    g: &[[f64; 3]],
    dt_s: f64,
) -> Result<(f64, Vec<[f64; 3]>), Error> {
    let n = g.len();
    if n == 0
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !weight.is_finite()
        || weight < 0.0
        || !r_m.iter().all(|v| v.is_finite())
        || !g.iter().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid inputs to concomitant_penalty_and_grad"));
    }
    let a = conc.alpha;
    let b = 1.0 - a;
    let [x, y, z] = r_m;
    let scale = GAMMA_HZ_PER_T * dt_s / (2.0 * conc.b0_t);
    let mut phi = 0.0_f64;
    for &gv in g {
        let bx = gv[0] * z - a * gv[2] * x;
        let by = gv[1] * z - b * gv[2] * y;
        phi += scale * (bx * bx + by * by);
    }
    let loss = weight * phi * phi;
    let dloss_dphi = 2.0 * weight * phi;
    let dphi_fac = 2.0 * scale * dloss_dphi;
    let grad = g
        .iter()
        .map(|&gv| {
            let bx = gv[0] * z - a * gv[2] * x;
            let by = gv[1] * z - b * gv[2] * y;
            [dphi_fac * bx * z, dphi_fac * by * z, dphi_fac * (-a * x * bx - b * y * by)]
        })
        .collect();
    Ok((loss, grad))
}

/// Differentiable multi-exponential GIRF / eddy-current filter:
/// `g_act[k] = g[k] - sum_m a_m * e_m[k]`, where
/// `e_m[k] = beta_m * e_m[k-1] + (g[k] - g[k-1])`, `beta_m = exp(-dt / tau_m)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GirfFilter {
    /// Pairs of `(amplitude, time_constant_s)` for each eddy-current mode.
    pub modes: Vec<(f64, f64)>,
}

impl GirfFilter {
    pub fn validate(&self) -> Result<(), Error> {
        for &(a, tau) in &self.modes {
            if !a.is_finite() || !tau.is_finite() || tau <= 0.0 {
                return Err(Kind::Usage.error("GirfFilter modes require finite amp and tau > 0"));
            }
        }
        Ok(())
    }

    /// Forward eddy-current distortion `g -> g_act`.
    pub fn forward(&self, g: &[f64], dt_s: f64) -> Vec<f64> {
        let n = g.len();
        let mut out = g.to_vec();
        for &(amp, tau) in &self.modes {
            if amp == 0.0 {
                continue;
            }
            let beta = (-dt_s / tau).exp();
            let mut e = 0.0_f64;
            let mut prev = 0.0_f64;
            for k in 0..n {
                let dg = g[k] - prev;
                e = beta * e + dg;
                out[k] -= amp * e;
                prev = g[k];
            }
        }
        out
    }
}

/// Exact reverse-mode VJP of `GirfFilter::forward`: given `bar_g_act = dL / d(g_act)`,
/// returns `bar_g = dL / dg` in `O(n * n_modes)`.
pub fn girf_forward_vjp(filter: &GirfFilter, g: &[f64], dt_s: f64, bar_g_act: &[f64]) -> Vec<f64> {
    let n = g.len().min(bar_g_act.len());
    let mut grad = bar_g_act[..n].to_vec();
    for &(amp, tau) in &filter.modes {
        if amp == 0.0 {
            continue;
        }
        let beta = (-dt_s / tau).exp();
        // Reverse recurrence for `e[k] = beta * e[k-1] + g[k] - g[k-1]` with `out[k] -= amp * e[k]`:
        // `bar_e[k] = -amp * bar_g_act[k] + beta * bar_e[k+1]`.
        let mut bar_e = 0.0_f64;
        for k in (0..n).rev() {
            bar_e = -amp * bar_g_act[k] + beta * bar_e;
            grad[k] += bar_e;
            if k > 0 {
                grad[k - 1] -= bar_e;
            }
        }
    }
    grad
}

/// Target moments `(m0, m1, m2)` in SI units `(T*s/m, T*s^2/m, T*s^3/m)` for gradient waveform design.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MomentTarget {
    pub m0: f64,
    pub m1: f64,
    pub m2: Option<f64>,
    pub w0: f64,
    pub w1: f64,
    pub w2: f64,
}

/// Differentiable gradient waveform design problem under amplitude, slew-rate, GIRF eddy-current,
/// and IEC PNS constraints.
pub struct GradientDesignProblem {
    pub n_steps: usize,
    pub dt_s: f64,
    pub g_max_t_m: f64,
    pub target: MomentTarget,
    pub slew_weight: f64,
    pub energy_weight: f64,
    pub pns: Option<PnsConstraint>,
    pub girf: Option<GirfFilter>,
}

impl Objective for GradientDesignProblem {
    fn dim(&self) -> usize {
        self.n_steps
    }

    fn check(&self) -> Result<(), Error> {
        let weights =
            [self.slew_weight, self.energy_weight, self.target.w0, self.target.w1, self.target.w2];
        if self.n_steps == 0
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.0
            || !self.g_max_t_m.is_finite()
            || self.g_max_t_m <= 0.0
            || !self.target.m0.is_finite()
            || !self.target.m1.is_finite()
            || !self.target.m2.is_none_or(f64::is_finite)
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(Kind::Usage
                .error("GradientDesignProblem: invalid steps, limits, targets or weights"));
        }
        if let Some(gf) = &self.girf {
            gf.validate()?;
        }
        self.pns.as_ref().map_or(Ok(()), PnsConstraint::validate)
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(-self.g_max_t_m, self.g_max_t_m); self.n_steps]
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        self.check()?;
        if x.len() != self.n_steps || !x.iter().all(|v| v.is_finite()) {
            return Err(
                Kind::Usage.error("GradientDesignProblem: x must be finite with len == n_steps")
            );
        }
        let g_act = match &self.girf {
            Some(gf) => gf.forward(x, self.dt_s),
            None => x.to_vec(),
        };

        let mut m0 = 0.0_f64;
        let mut m1 = 0.0_f64;
        let mut m2 = 0.0_f64;
        for (k, &gk) in g_act.iter().enumerate() {
            let t = (k as f64 + 0.5) * self.dt_s;
            let gdt = gk * self.dt_s;
            m0 += gdt;
            m1 += gdt * t;
            m2 += gdt * t * t;
        }
        let e0 = m0 - self.target.m0;
        let e1 = m1 - self.target.m1;
        let e2 = self.target.m2.map_or(0.0, |t2| m2 - t2);
        let objective = self.target.w0 * e0 * e0
            + self.target.w1 * e1 * e1
            + self.target.m2.map_or(0.0, |_| self.target.w2 * e2 * e2);

        let mut bar_act = vec![0.0_f64; self.n_steps];
        for (k, dst) in bar_act.iter_mut().enumerate() {
            let t = (k as f64 + 0.5) * self.dt_s;
            let mut d = 2.0 * self.target.w0 * e0 + 2.0 * self.target.w1 * e1 * t;
            if self.target.m2.is_some() {
                d += 2.0 * self.target.w2 * e2 * t * t;
            }
            *dst = d * self.dt_s;
        }

        let mut grad = match &self.girf {
            Some(gf) => girf_forward_vjp(gf, x, self.dt_s, &bar_act),
            None => bar_act,
        };

        let mut penalty = 0.0_f64;
        if self.energy_weight > 0.0 {
            for (k, &xk) in x.iter().enumerate() {
                penalty += self.energy_weight * xk * xk * self.dt_s;
                grad[k] += 2.0 * self.energy_weight * xk * self.dt_s;
            }
        }
        if self.slew_weight > 0.0 {
            let inv_dt = 1.0 / self.dt_s;
            for k in 0..self.n_steps {
                let prev = if k == 0 { 0.0 } else { x[k - 1] };
                let s = (x[k] - prev) * inv_dt;
                penalty += self.slew_weight * s * s * self.dt_s;
                let ds = 2.0 * self.slew_weight * s;
                grad[k] += ds;
                if k > 0 {
                    grad[k - 1] -= ds;
                }
            }
            let s_end = -x[self.n_steps - 1] * inv_dt;
            penalty += self.slew_weight * s_end * s_end * self.dt_s;
            grad[self.n_steps - 1] -= 2.0 * self.slew_weight * s_end;
        }
        if let Some(pns) = &self.pns {
            let (p_loss, p_grad) = pns_penalty_and_grad(pns, x, self.dt_s)?;
            penalty += p_loss;
            for (dst, src) in grad.iter_mut().zip(p_grad) {
                *dst += src;
            }
        }

        Ok(ObjectiveEval { loss: objective + penalty, objective, penalty, grad })
    }
}
