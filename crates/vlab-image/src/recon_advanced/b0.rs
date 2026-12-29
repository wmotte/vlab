use super::{
    NufftPlan, NufftScratch, cg_sense_reconstruct, check_kspace_inputs, map_power,
    sense::{add_all, conjugate_gradient},
};
use crate::{ImagePhantom, recon::ReconstructedImage};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use vlab_primitives::complex::{cadd, cconj, cmul, invert_complex_into};
use vlab_primitives::error::{Error, Kind};

const MAX_SEGMENTS: usize = 256;

type Image = Vec<[f64; 2]>;

/// Weights `a_l(t_m)` that minimise the error of `exp(-i 2 pi f t)` over `|f| <= half_hz`.
fn segment_weights(
    times_s: &[f64],
    tau_nodes: &[f64],
    half_hz: f64,
) -> Result<Vec<Vec<f64>>, Error> {
    let n_seg = tau_nodes.len();
    let mut seg_weights = vec![vec![0.0_f64; times_s.len()]; n_seg];
    if n_seg == 1 {
        seg_weights[0].fill(1.0);
        return Ok(seg_weights);
    }
    let sinc = |x: f64| -> f64 {
        if x.abs() < 1e-12 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        }
    };
    let bw = 2.0 * half_hz;
    // Real symmetric Gram matrix G_{pq} = sinc(2 * half_hz * (tau_p - tau_q)) + 1e-10 * I.
    let mut gram = vec![[0.0_f64; 2]; n_seg * n_seg];
    for p in 0..n_seg {
        for q in 0..n_seg {
            let v = sinc(bw * (tau_nodes[p] - tau_nodes[q]));
            gram[p * n_seg + q] = [if p == q { v + 1e-10 } else { v }, 0.0];
        }
    }
    let mut work_a = Vec::with_capacity(n_seg * n_seg);
    let mut gram_inv = Vec::with_capacity(n_seg * n_seg);
    invert_complex_into(&gram, n_seg, &mut work_a, &mut gram_inv)?;
    let mut r_vec = vec![0.0_f64; n_seg];
    for (m, &t) in times_s.iter().enumerate() {
        for p in 0..n_seg {
            r_vec[p] = sinc(bw * (t - tau_nodes[p]));
        }
        for (l, seg_w) in seg_weights.iter_mut().enumerate().take(n_seg) {
            let mut acc = 0.0;
            let row = l * n_seg;
            for p in 0..n_seg {
                acc += gram_inv[row + p][0] * r_vec[p];
            }
            seg_w[m] = acc;
        }
    }
    Ok(seg_weights)
}

/// The encoding `E` with B0, as a sum over time segments of a Fourier transform between two
/// multiplications.
struct Segmented<'a> {
    plan: NufftPlan,
    n: usize,
    n_samples: usize,
    coil_maps: Option<&'a [Image]>,
    uniform: Image,
    inv_power: f64,
    weights: Vec<Vec<f64>>,
    active: Vec<bool>,
    active_segs: Vec<usize>,
    /// `exp(-i 2 pi b tau_l)` for the first segment, and the factor from one to the next.
    first_turn: Image,
    step_turn: Image,
    /// The same for every active segment, if it fits in memory.
    phases: Option<Vec<Image>>,
}

/// What one thread needs to go through the segments of one coil.
struct Buffers {
    scratch: NufftScratch,
    image: Image,
    samples: Image,
    turn: Image,
}

/// One buffer per segment, to do the segments of a single coil in parallel.
struct PerSegment {
    samples: Vec<Image>,
    images: Vec<Image>,
}

impl Segmented<'_> {
    fn buffers(&self) -> Buffers {
        Buffers {
            scratch: NufftScratch::for_plan(&self.plan),
            image: vec![[0.0; 2]; self.n],
            samples: vec![[0.0; 2]; self.n_samples],
            turn: if self.phases.is_none() { vec![[0.0; 2]; self.n] } else { Vec::new() },
        }
    }

    fn map(&self, coil: usize) -> &[[f64; 2]] {
        self.coil_maps.map_or(&self.uniform, |maps| &maps[coil])
    }

    fn advance(&self, turn: &mut [[f64; 2]]) {
        for (p, &s) in turn.iter_mut().zip(&self.step_turn) {
            *p = cmul(*p, s);
        }
    }

    /// Call `f` with every active segment and its phase map.
    fn each_segment(&self, turn: &mut [[f64; 2]], mut f: impl FnMut(usize, &[[f64; 2]])) {
        if let Some(phases) = &self.phases {
            for (&l, ph) in self.active_segs.iter().zip(phases) {
                f(l, ph);
            }
            return;
        }
        turn.copy_from_slice(&self.first_turn);
        for (l, &active) in self.active.iter().enumerate() {
            if active {
                f(l, turn);
            }
            self.advance(turn);
        }
    }

    /// Samples of one segment without its weights.
    fn segment_forward(
        &self,
        (map, ph): (&[[f64; 2]], &[[f64; 2]]),
        x: &[[f64; 2]],
        image: &mut [[f64; 2]],
        samples: &mut [[f64; 2]],
        scratch: &mut NufftScratch,
    ) {
        for i in 0..self.n {
            image[i] = cmul(cmul(map[i], ph[i]), x[i]);
        }
        self.plan.forward_into(image, samples, scratch);
    }

    /// `sum += weights of segment l * samples`.
    fn weigh(&self, l: usize, samples: &[[f64; 2]], sum: &mut [[f64; 2]]) {
        for ((acc, v), &w) in sum.iter_mut().zip(samples).zip(&self.weights[l]) {
            acc[0] += w * v[0];
            acc[1] += w * v[1];
        }
    }

    /// The transform back of segment `l` of `y`, before the maps.
    fn segment_adjoint(
        &self,
        l: usize,
        y: &[[f64; 2]],
        samples: &mut [[f64; 2]],
        image: &mut [[f64; 2]],
        scratch: &mut NufftScratch,
    ) {
        for ((d, v), &w) in samples.iter_mut().zip(y).zip(&self.weights[l]) {
            *d = [v[0] * w, v[1] * w];
        }
        self.plan.adjoint_into(samples, image, scratch);
    }

    /// Conjugate maps, divided by the power of the coils.
    fn unmap(&self, map: [f64; 2], ph: [f64; 2], v: [f64; 2]) -> [f64; 2] {
        cmul(cmul(cconj(map), cconj(ph)), v.map(|v| v * self.inv_power))
    }

    /// `y = E x` for one coil.
    fn forward(&self, coil: usize, x: &[[f64; 2]], y: &mut [[f64; 2]], buf: &mut Buffers) {
        let Buffers { scratch, image, samples, turn } = buf;
        y.fill([0.0, 0.0]);
        self.each_segment(turn, |l, ph| {
            self.segment_forward((self.map(coil), ph), x, image, samples, scratch);
            self.weigh(l, samples, y);
        });
    }

    /// `out += E^H y` for one coil.
    fn adjoint(&self, coil: usize, y: &[[f64; 2]], out: &mut [[f64; 2]], buf: &mut Buffers) {
        let Buffers { scratch, image, samples, turn } = buf;
        let map = self.map(coil);
        self.each_segment(turn, |l, ph| {
            self.segment_adjoint(l, y, samples, image, scratch);
            for i in 0..self.n {
                out[i] = cadd(out[i], self.unmap(map[i], ph[i], image[i]));
            }
        });
    }

    /// Buffers to spread one coil over the threads, if that is worth it.
    fn per_segment(&self) -> Option<PerSegment> {
        let segs = self.active_segs.len();
        (self.phases.is_some() && segs >= 4).then(|| PerSegment {
            samples: vec![vec![[0.0; 2]; self.n_samples]; segs],
            images: vec![vec![[0.0; 2]; self.n]; segs],
        })
    }

    /// As `forward` for a single coil, with the segments in parallel.
    fn forward_parallel(&self, x: &[[f64; 2]], y: &mut [[f64; 2]], per: &mut PerSegment) {
        let phases = self.phases.as_ref().expect("precomputed segment phases");
        per.samples.par_iter_mut().zip(phases).for_each_init(
            || (NufftScratch::for_plan(&self.plan), vec![[0.0_f64; 2]; self.n]),
            |(scratch, image), (samples, ph)| {
                self.segment_forward((self.map(0), ph), x, image, samples, scratch);
            },
        );
        y.fill([0.0, 0.0]);
        for (&l, samples) in self.active_segs.iter().zip(&per.samples) {
            self.weigh(l, samples, y);
        }
    }

    /// As `adjoint` for a single coil, with the segments in parallel.
    fn adjoint_parallel(&self, y: &[[f64; 2]], out: &mut [[f64; 2]], per: &mut PerSegment) {
        let phases = self.phases.as_ref().expect("precomputed segment phases");
        let map = self.map(0);
        per.images.par_iter_mut().zip(phases).zip(&self.active_segs).for_each_init(
            || (NufftScratch::for_plan(&self.plan), vec![[0.0_f64; 2]; self.n_samples]),
            |(scratch, samples), ((image, ph), &l)| {
                self.segment_adjoint(l, y, samples, image, scratch);
                for i in 0..self.n {
                    image[i] = self.unmap(map[i], ph[i], image[i]);
                }
            },
        );
        add_all(out, &per.images);
    }
}

/// Iterative time-segmented **B0-corrected reconstruction** (Sutton, Noll & Fessler 2003):
/// models `y_c(m) = sum_r S_c(r) x(r) exp(-i 2 pi (k_m . r + B0(r) * t_m))` by expanding
/// `exp(-i 2 pi B0(r) t_m) ≈ sum_{l=0}^{L-1} a_l(t_m) exp(-i 2 pi B0(r) tau_l)` over `L` time
/// segments and solving `(E^H E + lambda I) x = E^H y` via Conjugate Gradient.
/// Works for both Cartesian (EPI distortion unwarping) and non-Cartesian (spiral deblurring).
/// `times_s` is the time over which B0 has acted: since the excitation, negative before a spin echo.
///
/// The centre of the B0 range is demodulated exactly. For the rest, the weights `a_l` are the least
/// squares fit over that range, with 2.4 segments per cycle between its ends and six more.
pub fn b0_corrected_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    times_s: &[f64],
    kspace: &[Vec<[f64; 2]>],
    reg_lambda: f64,
    max_iter: usize,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, reg_lambda)?;
    if times_s.len() != kspace.len() || !times_s.iter().all(|t| t.is_finite()) {
        return Err(Kind::Usage
            .error("b0_corrected_reconstruct requires finite matching times_s and kspace"));
    }
    if coils > 1 && phantom.coil_maps.len() != coils {
        return Err(Kind::Usage.error(
            "multi-coil B0-corrected reconstruction requires coil_maps matching k-space coils",
        ));
    }
    if phantom.b0_hz.is_empty() || phantom.b0_hz.iter().all(|&b| b == 0.0) {
        return cg_sense_reconstruct(phantom, k_per_m, kspace, reg_lambda, max_iter);
    }
    let n = phantom.voxel_count();
    let has_maps = phantom.coil_maps.len() == coils;
    // The normal equations divided by the power of the maps have the same solution.
    let inv_power = if has_maps { 1.0 / map_power(&phantom.coil_maps, n) } else { 1.0 };

    let range = |v: &[f64]| {
        v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
    };
    let (b_min, b_max) = range(&phantom.b0_hz);
    let (centre_hz, half_hz) = (0.5 * (b_min + b_max), 0.5 * (b_max - b_min));
    let (t_min, t_max) = range(times_s);
    let dt_span = (t_max - t_min).max(0.0);
    let cycles = half_hz * dt_span;
    // Optimal L2 band-limited time-segmentation interpolator (Sutton, Noll & Fessler 2003):
    // minimizes int_{-f_max}^{f_max} |e^{-i 2 pi f t} - sum_l a_l(t) e^{-i 2 pi f tau_l}|^2 df
    // using L = ceil(2.4 * (2 * half_hz * dt_span)) + 6 segments (2-4x fewer than Lagrange!).
    let n_seg = if cycles <= 1e-12 {
        1usize
    } else {
        let needed = (2.4 * 2.0 * cycles).ceil() as usize + 6;
        if needed > MAX_SEGMENTS {
            return Err(Kind::Refused.error(format!(
                "B0 range +-{half_hz:.1} Hz over {:.1} ms needs {needed} optimal time segments (limit {MAX_SEGMENTS})",
                dt_span * 1e3
            )));
        }
        needed
    };
    let step_s = if n_seg > 1 { dt_span / (n_seg - 1) as f64 } else { 0.0 };
    let first_s = t_min;
    let tau_nodes: Vec<f64> = (0..n_seg).map(|l| first_s + l as f64 * step_s).collect();

    let n_samples = times_s.len();
    let weights = segment_weights(times_s, &tau_nodes, half_hz)?;

    // `exp(-i 2 pi b tau_l)` runs through the segments by one factor per voxel and step.
    let turns = |t: f64| -> Vec<[f64; 2]> {
        phantom
            .b0_hz
            .iter()
            .map(|&b0| {
                let (si, co) = (-TAU * (b0 - centre_hz) * t).sin_cos();
                [co, si]
            })
            .collect()
    };
    let (first_turn, step_turn) = (turns(first_s), turns(step_s));
    let active: Vec<bool> = weights.iter().map(|w| w.iter().any(|&v| v != 0.0)).collect();
    let mut enc = Segmented {
        plan: NufftPlan::new(k_per_m, phantom.dims, phantom.fov_m)?,
        n,
        n_samples,
        coil_maps: has_maps.then_some(phantom.coil_maps.as_slice()),
        uniform: if has_maps { Vec::new() } else { vec![[1.0, 0.0]; n] },
        inv_power,
        weights,
        active_segs: (0..n_seg).filter(|&l| active[l]).collect(),
        active,
        first_turn,
        step_turn,
        phases: None,
    };
    // At most 32 MiB of phase maps saves working them out again in every iteration.
    if enc.active_segs.len() * n <= 2_097_152 {
        let mut table = Vec::with_capacity(enc.active_segs.len());
        enc.each_segment(&mut vec![[0.0; 2]; n], |_, ph| table.push(ph.to_vec()));
        enc.phases = Some(table);
    }

    // Samples of one coil with the centre frequency taken out.
    let demodulated = |c: usize| -> Image {
        kspace
            .iter()
            .zip(times_s)
            .map(|(row, &t)| {
                let (si, co) = (TAU * centre_hz * t).sin_cos();
                cmul(row[c], [co, si])
            })
            .collect()
    };
    let mut rhs = vec![[0.0_f64; 2]; n];
    let (reg, tol) = (reg_lambda.max(0.0), 1e-6);
    let cg = if coils >= 2 {
        let mut coil_out = vec![vec![[0.0_f64; 2]; n]; coils];
        coil_out.par_iter_mut().enumerate().for_each_init(
            || enc.buffers(),
            |buf, (c, dst)| enc.adjoint(c, &demodulated(c), dst, buf),
        );
        add_all(&mut rhs, &coil_out);
        conjugate_gradient(n, &rhs, reg, max_iter, tol, |x, out| {
            coil_out.par_iter_mut().enumerate().for_each_init(
                || (enc.buffers(), vec![[0.0_f64; 2]; n_samples]),
                |(buf, y), (c, dst)| {
                    dst.fill([0.0, 0.0]);
                    enc.forward(c, x, y, buf);
                    enc.adjoint(c, y, dst, buf);
                },
            );
            add_all(out, &coil_out);
        })?
    } else if let Some(mut per) = enc.per_segment() {
        let mut y = demodulated(0);
        enc.adjoint_parallel(&y, &mut rhs, &mut per);
        conjugate_gradient(n, &rhs, reg, max_iter, tol, |x, out| {
            enc.forward_parallel(x, &mut y, &mut per);
            enc.adjoint_parallel(&y, out, &mut per);
        })?
    } else {
        let mut buf = enc.buffers();
        let mut y = demodulated(0);
        enc.adjoint(0, &y, &mut rhs, &mut buf);
        conjugate_gradient(n, &rhs, reg, max_iter, tol, |x, out| {
            enc.forward(0, x, &mut y, &mut buf);
            enc.adjoint(0, &y, out, &mut buf);
        })?
    };
    let magnitude: Vec<f64> = cg.x.iter().map(|v| v[0].hypot(v[1])).collect();
    let mut warnings = Vec::new();
    if !cg.converged {
        warnings.push(format!(
            "B0-corrected CG reconstruction did not converge in {} iterations (relative residual {:.2e})",
            cg.iterations, cg.residual
        ));
    }
    Ok(ReconstructedImage {
        method: format!("b0-corrected-s{n_seg}"),
        magnitude,
        complex_image: cg.x,
        g_factor: None,
        residual: Some(cg.residual),
        converged: Some(cg.converged),
        warnings,
    })
}
