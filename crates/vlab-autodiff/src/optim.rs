//! Direct gradient-based optimisers in pure Rust: Projected L-BFGS-B (with Bertsekas
//! projected Armijo backtracking line search) and Projected Adam.

use super::objectives::{Objective, ObjectiveEval};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use vlab_primitives::error::{Error, Kind};

/// Gradient-based optimisation algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Method {
    /// Limited-memory BFGS with box/convex projection and backtracking Armijo line search.
    #[default]
    LbfgsB,
    /// Projected Adam (first-order adaptive moment estimation) with best-iterate tracking.
    Adam,
}

/// Configuration for `optimize`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimConfig {
    #[serde(default)]
    pub method: Method,
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    /// Stop when infinity-norm of the projected gradient drops below `grad_tol`.
    #[serde(default = "default_grad_tol")]
    pub grad_tol: f64,
    /// Stop when relative loss decrease drops below `rel_tol` (L-BFGS-B).
    #[serde(default = "default_rel_tol")]
    pub rel_tol: f64,
    /// L-BFGS history size `m` (default 10).
    #[serde(default = "default_history")]
    pub history: usize,
    /// Step size (learning rate) for Adam (default 0.05).
    #[serde(default = "default_lr")]
    pub learning_rate: f64,
    /// Optional directional finite-difference gradient check at the starting point (default false).
    #[serde(default)]
    pub verify_gradient: bool,
}

fn default_max_iters() -> usize {
    100
}
fn default_grad_tol() -> f64 {
    1e-7
}
fn default_rel_tol() -> f64 {
    1e-11
}
fn default_history() -> usize {
    10
}
fn default_lr() -> f64 {
    0.05
}

impl Default for OptimConfig {
    fn default() -> Self {
        OptimConfig {
            method: Method::LbfgsB,
            max_iters: default_max_iters(),
            grad_tol: default_grad_tol(),
            rel_tol: default_rel_tol(),
            history: default_history(),
            learning_rate: default_lr(),
            verify_gradient: false,
        }
    }
}

/// One iteration record in `OptimResult::history`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct IterRecord {
    pub iter: usize,
    pub loss: f64,
    pub objective: f64,
    pub penalty: f64,
    pub proj_grad_inf: f64,
}

/// Output of `optimize`.
#[derive(Clone, Debug)]
pub struct OptimResult {
    pub x: Vec<f64>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub final_objective: f64,
    pub final_penalty: f64,
    pub grad: Vec<f64>,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
    pub stop_reason: String,
    pub history: Vec<IterRecord>,
    /// Runtime convergence, line-search, and optional gradient-verification warnings.
    pub warnings: Vec<String>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn norm_l2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Whether the loss and every derivative are numbers, so that a step can be judged by them.
fn usable(ev: &ObjectiveEval) -> bool {
    ev.loss.is_finite() && ev.grad.iter().all(|g| g.is_finite())
}

/// Whether the search converged, and why it stops.
type Ending = (bool, &'static str);

/// The first evaluation, and whether the search is over before it starts. Without any slope at all
/// there is no way to go: that is only an answer if nothing is left to gain.
fn start<O: Objective + ?Sized>(
    obj: &O,
    x: &[f64],
    cfg: &OptimConfig,
) -> Result<(ObjectiveEval, f64, Option<Ending>), Error> {
    let ev = obj.evaluate(x)?;
    if !usable(&ev) {
        return Err(Kind::Refused.error("the loss or its gradient at the start is not finite"));
    }
    let pg_inf = projected_grad_inf(obj, x, &ev.grad);
    let done = if ev.objective != 0.0 && ev.grad.iter().all(|&g| g == 0.0) {
        Some((false, "stationary_start"))
    } else {
        (pg_inf <= cfg.grad_tol).then_some((true, "grad_tol"))
    };
    Ok((ev, pg_inf, done))
}

/// Infinity norm of the projected gradient `x - proj(x - g)` (zero iff KKT stationary).
fn projected_grad_inf<O: Objective + ?Sized>(obj: &O, x: &[f64], g: &[f64]) -> f64 {
    let mut trial: Vec<f64> = x.iter().zip(g).map(|(&xi, &gi)| xi - gi).collect();
    obj.project(&mut trial);
    x.iter().zip(&trial).map(|(&xi, &ti)| (xi - ti).abs()).fold(0.0_f64, f64::max)
}

/// Run direct gradient-based optimisation on any `Objective`.
pub fn optimize<O: Objective + ?Sized>(
    obj: &O,
    x0: &[f64],
    cfg: &OptimConfig,
) -> Result<OptimResult, Error> {
    let dim = obj.dim();
    if dim == 0 {
        return Err(Kind::Usage.error("cannot optimise a problem with zero parameters"));
    }
    if x0.len() != dim {
        return Err(Kind::Usage.error(format!(
            "initial vector length {} does not match problem dimension {dim}",
            x0.len()
        )));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(Kind::Usage.error("initial parameter vector contains non-finite values"));
    }
    if !cfg.grad_tol.is_finite()
        || cfg.grad_tol < 0.0
        || !cfg.rel_tol.is_finite()
        || cfg.rel_tol < 0.0
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.0
    {
        return Err(Kind::Usage.error("invalid optimiser tolerances or learning_rate"));
    }
    obj.check()?;
    let bounds = obj.bounds();
    if bounds.len() != dim || bounds.iter().any(|&(lo, hi)| lo.is_nan() || hi.is_nan() || lo > hi) {
        return Err(
            Kind::Usage.error("objective bounds must have length dim with lo <= hi and no NaN")
        );
    }
    match cfg.method {
        Method::LbfgsB => run_lbfgs_b(obj, x0, cfg),
        Method::Adam => run_adam(obj, x0, cfg),
    }
}

/// Optional directional finite-difference self-check of the objective gradient at `x`.
/// Returns the number of extra objective evaluations performed.
fn check_directional_gradient<O: Objective + ?Sized>(
    obj: &O,
    x: &[f64],
    ev: &ObjectiveEval,
    bounds: &[(f64, f64)],
    warnings: &mut Vec<String>,
) -> Result<usize, Error> {
    let n = x.len();
    let mut dir: Vec<f64> = (0..n)
        .map(|i| {
            let (lo, hi) = bounds[i];
            let blocked = (lo.is_finite()
                && x[i] <= lo + 1e-12 * (1.0 + lo.abs())
                && ev.grad[i] > 0.0)
                || (hi.is_finite() && x[i] >= hi - 1e-12 * (1.0 + hi.abs()) && ev.grad[i] < 0.0);
            if blocked { 0.0 } else { -ev.grad[i] }
        })
        .collect();
    let dn = norm_l2(&dir);
    if !dn.is_finite() || dn <= 1e-12 {
        return Ok(0);
    }
    for v in &mut dir {
        *v /= dn;
    }
    let eps = 1e-6_f64;
    let mut xp: Vec<f64> = x.iter().zip(&dir).map(|(&xi, &di)| xi + eps * di).collect();
    let mut xm: Vec<f64> = x.iter().zip(&dir).map(|(&xi, &di)| xi - eps * di).collect();
    obj.project(&mut xp);
    obj.project(&mut xm);
    let dp: Vec<f64> = xp.iter().zip(x).map(|(&a, &b)| a - b).collect();
    let dm: Vec<f64> = xm.iter().zip(x).map(|(&a, &b)| a - b).collect();
    let lp = norm_l2(&dp);
    let lm = norm_l2(&dm);
    let (fd, ana, evals) = if lp > 0.5 * eps && lm > 0.5 * eps {
        let ep = obj.evaluate(&xp)?;
        let em = obj.evaluate(&xm)?;
        if !(ep.loss.is_finite() && em.loss.is_finite()) {
            warnings.push("gradient check encountered non-finite finite-difference loss".into());
            return Ok(2);
        }
        let step_vec: Vec<f64> = xp.iter().zip(&xm).map(|(&a, &b)| a - b).collect();
        (ep.loss - em.loss, dot(&ev.grad, &step_vec), 2)
    } else if lp > 0.5 * eps {
        let ep = obj.evaluate(&xp)?;
        if !ep.loss.is_finite() {
            warnings.push("gradient check encountered non-finite forward-difference loss".into());
            return Ok(1);
        }
        (ep.loss - ev.loss, dot(&ev.grad, &dp), 1)
    } else {
        return Ok(0);
    };
    let denom = fd.abs().max(ana.abs()).max(1e-9);
    let rel = (fd - ana).abs() / denom;
    if !rel.is_finite() || rel > 1e-2 {
        warnings.push(format!(
            "gradient check mismatch at start: analytical directional change {ana:.4e} vs finite difference {fd:.4e} (rel error {rel:.2e})"
        ));
    }
    Ok(evals)
}

fn push_optim_warnings(
    warnings: &mut Vec<String>,
    converged: bool,
    stop_reason: &str,
    max_iters: usize,
    grad_tol: f64,
    pg_inf: f64,
) {
    if stop_reason == "line_search_failed" {
        warnings.push(format!(
            "line search failed along descent direction (projected grad {pg_inf:.2e}); check objective smoothness or gradient consistency"
        ));
    } else if stop_reason == "stationary_start" {
        warnings.push(
            "objective gradient is identically zero at the starting point with non-zero objective; check initial parameters"
                .into(),
        );
    } else if !converged && stop_reason == "max_iters" {
        warnings.push(format!(
            "optimiser reached max_iters ({max_iters}) without meeting grad_tol ({grad_tol:.2e}); final projected grad {pg_inf:.2e}"
        ));
    }
}

/// The last steps and gradient changes of L-BFGS, which together stand for the curvature.
struct Curvature {
    most: usize,
    pairs: VecDeque<CurvaturePair>,
}

struct CurvaturePair {
    step: Vec<f64>,
    change: Vec<f64>,
    rho: f64,
}

impl Curvature {
    /// Two-loop recursion on the free coordinates: about the inverse Hessian times the gradient.
    fn times(&self, grad: &[f64], active: &[bool]) -> Vec<f64> {
        let free = |i: &usize| !active[*i];
        let n = grad.len();
        let mut q: Vec<f64> = (0..n).map(|i| if active[i] { 0.0 } else { grad[i] }).collect();
        let mut alphas = vec![0.0; self.pairs.len()];
        for (pair, alpha) in self.pairs.iter().zip(&mut alphas).rev() {
            *alpha = pair.rho * dot(&pair.step, &q);
            for i in (0..n).filter(free) {
                q[i] -= *alpha * pair.change[i];
            }
        }
        // Initial Hessian scaling gamma = (s^T y) / (y^T y).
        let gamma = if let Some(last) = self.pairs.back() {
            let yy = dot(&last.change, &last.change);
            if yy > 1e-30 { (dot(&last.step, &last.change) / yy).clamp(1e-12, 1e12) } else { 1.0 }
        } else {
            // On the very first iteration, normalise step if gradient is huge.
            unit_scale(&q)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for (pair, alpha) in self.pairs.iter().zip(alphas) {
            let diff = alpha - pair.rho * dot(&pair.change, &r);
            for i in (0..n).filter(free) {
                r[i] += pair.step[i] * diff;
            }
        }
        r
    }

    /// Keep the step from `x` to `x_new`, unless the curvature along it is not positive.
    fn add(&mut self, (x, grad): (&[f64], &[f64]), (x_new, grad_new): (&[f64], &[f64])) {
        let step = minus(x_new, x);
        let change = minus(grad_new, grad);
        let sy = dot(&step, &change);
        if sy > 1e-14 * norm_l2(&step) * norm_l2(&change) && sy.is_finite() {
            if self.pairs.len() == self.most {
                self.pairs.pop_front();
            }
            self.pairs.push_back(CurvaturePair { step, change, rho: 1.0 / sy });
        }
    }
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| a - b).collect()
}

/// Shorten a vector longer than 1 to length 1.
fn unit_scale(v: &[f64]) -> f64 {
    let length = norm_l2(v);
    if length > 1.0 { 1.0 / length } else { 1.0 }
}

/// `-g`, at most of length 1: a strict descent direction under any convex projection.
fn steepest_descent(grad: &[f64]) -> Vec<f64> {
    let scale = unit_scale(grad);
    grad.iter().map(|&g| -g * scale).collect()
}

/// `P_C(x + step * d)`.
fn projected_step<O: Objective + ?Sized>(obj: &O, x: &[f64], d: &[f64], step: f64) -> Vec<f64> {
    let mut to: Vec<f64> = x.iter().zip(d).map(|(&xi, &di)| xi + step * di).collect();
    obj.project(&mut to);
    to
}

/// The box constraints that hold back the descent. Coupled convex projections such as
/// `|B1| <= B1_max` disks cannot be masked coordinate-wise without violating the convex projection
/// descent theorem; [`descends`] checks those.
fn active_bounds(x: &[f64], grad: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (lo.is_finite() && x[i] <= lo + 1e-12 * (1.0 + lo.abs()) && grad[i] > 0.0)
                || (hi.is_finite() && x[i] >= hi - 1e-12 * (1.0 + hi.abs()) && grad[i] < 0.0)
        })
        .collect()
}

/// Whether `d` goes down, also along the actual convex projection `P_C(x + eps * d) - x`. Coupled
/// curved boundaries (e.g. `|B1| <= B1_max`) can turn an L-BFGS direction into one that does not.
fn descends<O: Objective + ?Sized>(obj: &O, x: &[f64], grad: &[f64], d: &[f64]) -> bool {
    let slope = dot(grad, d);
    let length = norm_l2(d);
    if !(slope.is_finite() && slope < 0.0 && length > 0.0) {
        return false;
    }
    let near = projected_step(obj, x, d, 1e-6 / length.max(1.0));
    let along: f64 = grad.iter().zip(near.iter().zip(x)).map(|(&g, (&a, &b))| g * (a - b)).sum();
    along < 0.0
}

/// Projected Armijo backtracking from one point.
struct LineSearch<'a, O: ?Sized> {
    obj: &'a O,
    x: &'a [f64],
    ev: &'a ObjectiveEval,
    evaluations: &'a mut usize,
}

impl<O: Objective + ?Sized> LineSearch<'_, O> {
    /// Share of the expected decrease that a step must reach.
    const ENOUGH: f64 = 1e-4;

    /// The first point along `d` that is low enough. With `expand`, a full step that is accepted
    /// at once is made longer, so that concave or shallow regions without L-BFGS curvature are
    /// crossed in a single search rather than crawled through.
    fn along(&mut self, d: &[f64], expand: bool) -> Result<Option<Point>, Error> {
        let x_norm = norm_l2(self.x);
        let mut step = 1.0;
        for _ in 0..30 {
            if step < 1e-12 {
                break;
            }
            let x_try = projected_step(self.obj, self.x, d, step);
            let dx = minus(&x_try, self.x);
            if norm_l2(&dx) <= 1e-15 * (1.0 + x_norm) {
                break;
            }
            let g_dx = dot(&self.ev.grad, &dx);
            if g_dx < 0.0 {
                let ev_try = self.obj.evaluate(&x_try)?;
                *self.evaluations += 1;
                if usable(&ev_try) && ev_try.loss <= self.ev.loss + Self::ENOUGH * g_dx {
                    let found = (x_try, ev_try);
                    return if expand && step == 1.0 {
                        self.expanded(d, found).map(Some)
                    } else {
                        Ok(Some(found))
                    };
                }
            }
            step *= 0.5;
        }
        Ok(None)
    }

    /// Double the step while the slope stays strongly negative (weak Wolfe fails), until the
    /// curvature turns or the boundary is reached.
    fn expanded(&mut self, d: &[f64], mut best: Point) -> Result<Point, Error> {
        let slope = dot(&self.ev.grad, d);
        let mut step = 2.0;
        for _ in 0..20 {
            if dot(&best.1.grad, d) >= 0.9 * slope {
                break;
            }
            let x_next = projected_step(self.obj, self.x, d, step);
            // Stop expanding if projection pinned every coordinate (no movement).
            let moved =
                x_next.iter().zip(&best.0).map(|(&a, &b)| (a - b).abs()).fold(0.0_f64, f64::max);
            if moved <= 1e-15 {
                break;
            }
            let g_dx = dot(&self.ev.grad, &minus(&x_next, self.x));
            let ev_next = self.obj.evaluate(&x_next)?;
            *self.evaluations += 1;
            if usable(&ev_next)
                && ev_next.loss < best.1.loss
                && ev_next.loss <= self.ev.loss + Self::ENOUGH * g_dx
            {
                best = (x_next, ev_next);
                step *= 2.0;
            } else {
                break;
            }
        }
        Ok(best)
    }
}

type Point = (Vec<f64>, ObjectiveEval);

fn run_lbfgs_b<O: Objective + ?Sized>(
    obj: &O,
    x0: &[f64],
    cfg: &OptimConfig,
) -> Result<OptimResult, Error> {
    let bounds = obj.bounds();
    let mut x = x0.to_vec();
    obj.project(&mut x);

    let (mut ev, mut pg_inf, done) = start(obj, &x, cfg)?;
    let initial_loss = ev.loss;
    let mut evaluations = 1usize;
    let mut warnings = Vec::new();
    if cfg.verify_gradient {
        evaluations += check_directional_gradient(obj, &x, &ev, &bounds, &mut warnings)?;
    }
    let mut curvature = Curvature { most: cfg.history.max(1), pairs: VecDeque::new() };
    let mut history = vec![IterRecord {
        iter: 0,
        loss: ev.loss,
        objective: ev.objective,
        penalty: ev.penalty,
        proj_grad_inf: pg_inf,
    }];

    let (mut converged, reason) = done.unwrap_or((false, "max_iters"));
    let mut stop_reason = reason.to_string();
    let mut iterations = 0usize;
    let mut stagnant_iters = 0usize;

    for iter in 1..=cfg.max_iters {
        if done.is_some() {
            break;
        }
        let active = active_bounds(&x, &ev.grad, &bounds);
        let mut d: Vec<f64> = curvature.times(&ev.grad, &active).iter().map(|&v| -v).collect();
        let quasi_newton = descends(obj, &x, &ev.grad, &d);
        if !quasi_newton {
            curvature.pairs.clear();
            d = steepest_descent(&ev.grad);
            if dot(&ev.grad, &d) >= 0.0 {
                converged = true;
                stop_reason = "stationary".to_string();
                break;
            }
        }

        let mut search = LineSearch { obj, x: &x, ev: &ev, evaluations: &mut evaluations };
        let mut accepted = search.along(&d, curvature.pairs.is_empty())?;
        // If the L-BFGS direction failed, retry once with the steepest descent.
        if accepted.is_none() && quasi_newton {
            curvature.pairs.clear();
            accepted = search.along(&steepest_descent(&ev.grad), false)?;
        }
        let Some((x_new, ev_new)) = accepted else {
            // `start` and the end of every step have compared the gradient with `grad_tol`.
            stop_reason = "line_search_failed".to_string();
            break;
        };
        curvature.add((&x, &ev.grad), (&x_new, &ev_new.grad));

        let prev_loss = ev.loss;
        x = x_new;
        ev = ev_new;
        iterations = iter;
        pg_inf = projected_grad_inf(obj, &x, &ev.grad);
        history.push(IterRecord {
            iter,
            loss: ev.loss,
            objective: ev.objective,
            penalty: ev.penalty,
            proj_grad_inf: pg_inf,
        });

        if pg_inf <= cfg.grad_tol {
            converged = true;
            stop_reason = "grad_tol".to_string();
            break;
        }
        let change = (prev_loss - ev.loss).abs();
        if change <= cfg.rel_tol * prev_loss.abs().max(ev.loss.abs()) {
            stagnant_iters += 1;
            // Guard against premature convergence on a single tiny line-search step while
            // projected gradient is still large.
            if pg_inf <= 100.0 * cfg.grad_tol || stagnant_iters >= 3 {
                converged = true;
                stop_reason = "rel_tol".to_string();
                break;
            }
        } else {
            stagnant_iters = 0;
        }
    }

    push_optim_warnings(
        &mut warnings,
        converged,
        &stop_reason,
        cfg.max_iters,
        cfg.grad_tol,
        pg_inf,
    );
    Ok(OptimResult {
        x,
        initial_loss,
        final_loss: ev.loss,
        final_objective: ev.objective,
        final_penalty: ev.penalty,
        grad: ev.grad,
        iterations,
        evaluations,
        converged,
        stop_reason,
        history,
        warnings,
    })
}

fn run_adam<O: Objective + ?Sized>(
    obj: &O,
    x0: &[f64],
    cfg: &OptimConfig,
) -> Result<OptimResult, Error> {
    let n = obj.dim();
    let bounds = obj.bounds();
    let mut x = x0.to_vec();
    obj.project(&mut x);

    let (mut ev, mut pg_inf, done) = start(obj, &x, cfg)?;
    let initial_loss = ev.loss;
    let mut evaluations = 1usize;
    let mut warnings = Vec::new();
    if cfg.verify_gradient {
        evaluations += check_directional_gradient(obj, &x, &ev, &bounds, &mut warnings)?;
    }

    let mut best_x = x.clone();
    let mut best_ev = ev.clone();

    let (beta1, beta2, eps) = (0.9_f64, 0.999_f64, 1e-8_f64);
    let mut m1 = vec![0.0; n];
    let mut m2 = vec![0.0; n];

    let mut history = vec![IterRecord {
        iter: 0,
        loss: ev.loss,
        objective: ev.objective,
        penalty: ev.penalty,
        proj_grad_inf: pg_inf,
    }];

    let (mut converged, reason) = done.unwrap_or((false, "max_iters"));
    let mut stop_reason = reason.to_string();
    let mut iterations = 0usize;

    for iter in 1..=cfg.max_iters {
        if done.is_some() {
            break;
        }
        let b1_corr = 1.0 - beta1.powi(iter as i32);
        let b2_corr = 1.0 - beta2.powi(iter as i32);
        for i in 0..n {
            let g = ev.grad[i];
            m1[i] = beta1 * m1[i] + (1.0 - beta1) * g;
            m2[i] = beta2 * m2[i] + (1.0 - beta2) * g * g;
            let m_hat = m1[i] / b1_corr;
            let v_hat = m2[i] / b2_corr;
            x[i] -= cfg.learning_rate * m_hat / (v_hat.sqrt() + eps);
        }
        obj.project(&mut x);
        ev = obj.evaluate(&x)?;
        if !usable(&ev) {
            return Err(Kind::Refused.error(format!(
                "the loss or its gradient is not finite after {iter} steps; try a smaller \
                 learning_rate"
            )));
        }
        evaluations += 1;
        iterations = iter;

        if ev.loss < best_ev.loss {
            best_x = x.clone();
            best_ev = ev.clone();
        }
        pg_inf = projected_grad_inf(obj, &x, &ev.grad);
        history.push(IterRecord {
            iter,
            loss: ev.loss,
            objective: ev.objective,
            penalty: ev.penalty,
            proj_grad_inf: pg_inf,
        });
        if pg_inf <= cfg.grad_tol {
            converged = true;
            stop_reason = "grad_tol".to_string();
            break;
        }
    }

    // The result is the best step, which need not be the last.
    pg_inf = projected_grad_inf(obj, &best_x, &best_ev.grad);
    if done.is_none() {
        converged = pg_inf <= cfg.grad_tol;
        stop_reason = if converged { "grad_tol" } else { "max_iters" }.to_string();
    }

    push_optim_warnings(
        &mut warnings,
        converged,
        &stop_reason,
        cfg.max_iters,
        cfg.grad_tol,
        pg_inf,
    );
    Ok(OptimResult {
        x: best_x,
        initial_loss,
        final_loss: best_ev.loss,
        final_objective: best_ev.objective,
        final_penalty: best_ev.penalty,
        grad: best_ev.grad,
        iterations,
        evaluations,
        converged,
        stop_reason,
        history,
        warnings,
    })
}
