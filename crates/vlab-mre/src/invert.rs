use serde::{Deserialize, Serialize};
use std::{borrow::Cow, f64::consts::TAU};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::{cadd as c_add, cmul as c_mul, cnorm2 as c_norm2, csub as c_sub};
use vlab_primitives::error::{Error, Kind};

pub(crate) const MAX_MRE_VOXELS: usize = 1 << 22;
const MAX_SMOOTH_SIGMA_VOX: f64 = 64.0;
const MIN_LAPLACIAN_SNR: f64 = 5.0;

/// Settings for 2D/3D direct viscoelastic Helmholtz elastogram inversion.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelmholtzInversionSpec {
    /// Grid dimensions `[nx, ny, nz]`, each 1 or at least 3. Along an axis of one voxel the wave is
    /// taken as constant: a wave that also travels through a 2D slice under a sine `s` with the
    /// plane makes `G*` too large by `1 / (1 - s^2)`.
    pub dims: [usize; 3],
    /// Voxel spacing `[dx, dy, dz]` in metres.
    pub voxel_m: Vec3,
    /// Mechanical driving frequency in Hz.
    pub freq_hz: f64,
    /// Tissue density in kg/m^3 (typically `1000.0` for soft tissue / brain).
    pub density_kg_m3: f64,
    /// Optional separable Gaussian pre-smoothing width in voxels (`0.0` disables smoothing).
    #[serde(default)]
    pub smooth_sigma_vox: f64,
    /// Relative floor on `|nabla^2 U|` (`0.0..1.0`, e.g. `0.02`) masking near-zero denominators.
    #[serde(default = "default_laplacian_floor")]
    pub laplacian_floor_rel: f64,
    /// Noise on the displacement in metres: root-mean-square of its complex value per voxel and
    /// component, before smoothing. With it the outcome holds `laplacian_snr`.
    #[serde(default)]
    pub noise_m: Option<f64>,
}

fn default_laplacian_floor() -> f64 {
    0.02
}

/// Reconstructed viscoelastic mechanical property maps (flat `nx * ny * nz`, x-fastest).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Elastogram {
    pub dims: [usize; 3],
    /// Shear storage modulus `G' = Re(G*)` in Pa.
    pub storage_modulus_pa: Vec<f64>,
    /// Shear loss modulus `G'' = Im(G*)` in Pa.
    pub loss_modulus_pa: Vec<f64>,
    /// Complex shear modulus magnitude `|G*|` in Pa.
    pub shear_stiffness_pa: Vec<f64>,
    /// Viscoelastic shear wave phase speed `c_s = omega / k` in m/s.
    pub wave_speed_m_s: Vec<f64>,
    /// Voxels whose smoothing kernel and stencil lie wholly in the data, with sufficient Laplacian.
    pub valid: Vec<bool>,
    /// The Laplacian over its noise, empty without `noise_m`. The relative noise of `G*` is about one
    /// over this, and noise pulls the mean down by a factor `1 - exp(-snr^2)`, the median by more.
    pub laplacian_snr: Vec<f64>,
    /// Runtime inversion quality warnings (unphysical moduli, coarse wavelength sampling, empty mask).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let rad = (3.0 * sigma).ceil() as usize;
    let mut k = Vec::with_capacity(2 * rad + 1);
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0;
    for i in 0..=(2 * rad) {
        let d = i as f64 - rad as f64;
        let w = (-d * d * inv).exp();
        k.push(w);
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }
    k
}

pub(crate) fn smooth_complex_3d<'a>(
    data: &'a [[f64; 2]],
    dims: [usize; 3],
    active_axes: [bool; 3],
    sigma: f64,
) -> Cow<'a, [[f64; 2]]> {
    let [nx, ny, nz] = dims;
    if sigma <= 0.0 {
        return Cow::Borrowed(data);
    }
    let mut cur = data.to_vec();
    let kern = gaussian_kernel(sigma);
    let rad = kern.len() / 2;
    let mut tmp = vec![[0.0, 0.0]; cur.len()];

    // X pass
    if active_axes[0] {
        for iz in 0..nz {
            for iy in 0..ny {
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let mut acc = [0.0, 0.0];
                    for (ki, &w) in kern.iter().enumerate() {
                        let j = (ix as isize + ki as isize - rad as isize)
                            .clamp(0, (nx - 1) as isize) as usize;
                        acc[0] += w * cur[row + j][0];
                        acc[1] += w * cur[row + j][1];
                    }
                    tmp[row + ix] = acc;
                }
            }
        }
        std::mem::swap(&mut cur, &mut tmp);
    }
    // Y pass
    if active_axes[1] {
        for iz in 0..nz {
            let z_off = iz * ny * nx;
            for iy in 0..ny {
                for ix in 0..nx {
                    let mut acc = [0.0, 0.0];
                    for (ki, &w) in kern.iter().enumerate() {
                        let j = (iy as isize + ki as isize - rad as isize)
                            .clamp(0, (ny - 1) as isize) as usize;
                        let v = cur[z_off + j * nx + ix];
                        acc[0] += w * v[0];
                        acc[1] += w * v[1];
                    }
                    tmp[z_off + iy * nx + ix] = acc;
                }
            }
        }
        std::mem::swap(&mut cur, &mut tmp);
    }
    // Z pass
    if active_axes[2] {
        let plane = nx * ny;
        for iz in 0..nz {
            for idx2d in 0..plane {
                let mut acc = [0.0, 0.0];
                for (ki, &w) in kern.iter().enumerate() {
                    let j = (iz as isize + ki as isize - rad as isize).clamp(0, (nz - 1) as isize)
                        as usize;
                    let v = cur[j * plane + idx2d];
                    acc[0] += w * v[0];
                    acc[1] += w * v[1];
                }
                tmp[iz * plane + idx2d] = acc;
            }
        }
        std::mem::swap(&mut cur, &mut tmp);
    }
    Cow::Owned(cur)
}

/// Curl of a displacement in three components, by central differences. It removes the part of the
/// wave that only compresses, which would otherwise pass for a very stiff shear wave. Voxels at the
/// ends of an axis of at least three get zero.
fn curl(spec: &HelmholtzInversionSpec, u: &[[[f64; 2]; 3]]) -> [Vec<[f64; 2]>; 3] {
    let [nx, ny, nz] = spec.dims;
    let step = [1, nx, nx * ny];
    let mut out = [0; 3].map(|_| vec![[0.0, 0.0]; u.len()]);
    for idx in 0..u.len() {
        let at = [idx % nx, idx / nx % ny, idx / (nx * ny)];
        if (0..3).any(|a| spec.dims[a] > 1 && (at[a] == 0 || at[a] + 1 == spec.dims[a])) {
            continue;
        }
        // Derivative of component `c` along axis `a`.
        let slope = |c: usize, a: usize| -> [f64; 2] {
            if [nx, ny, nz][a] == 1 {
                return [0.0, 0.0];
            }
            let d = c_sub(u[idx + step[a]][c], u[idx - step[a]][c]);
            d.map(|v| v / (2.0 * spec.voxel_m[a]))
        };
        for (c, q) in out.iter_mut().enumerate() {
            let (a, b) = ((c + 1) % 3, (c + 2) % 3);
            q[idx] = c_sub(slope(b, a), slope(a, b));
        }
    }
    out
}

/// `ok` where every voxel within `reach` along each axis longer than one is `ok` and in the grid.
fn eroded(ok: &[bool], dims: [usize; 3], reach: usize) -> Vec<bool> {
    let mut out = ok.to_vec();
    if reach == 0 {
        return out;
    }
    let step = [1, dims[0], dims[0] * dims[1]];
    let mut line = Vec::new();
    for a in 0..3 {
        let (n, s) = (dims[a], step[a]);
        if n == 1 {
            continue;
        }
        for start in (0..out.len()).filter(|i| i / s % n == 0) {
            // Good voxels in a row before each one, up and then down the line; the ends count as bad.
            let mut run = 0;
            line.clear();
            line.extend((0..n).map(|k| {
                run = if out[start + k * s] { run + 1 } else { 0 };
                run > reach
            }));
            run = 0;
            for k in (0..n).rev() {
                run = if out[start + k * s] { run + 1 } else { 0 };
                out[start + k * s] = line[k] && run > reach;
            }
        }
    }
    out
}

/// Root-mean-square gain of the Laplacian after smoothing for white noise of one, 1/m^2.
fn laplacian_noise_gain(spec: &HelmholtzInversionSpec) -> f64 {
    let kern = if spec.smooth_sigma_vox > 0.0 {
        gaussian_kernel(spec.smooth_sigma_vox)
    } else {
        vec![1.0]
    };
    let at = |i: isize| usize::try_from(i).ok().and_then(|i| kern.get(i)).copied().unwrap_or(0.0);
    // Sums of squares and products of the kernel along one axis and its second difference.
    let (mut plain, mut second, mut cross) = (0.0, 0.0, 0.0);
    for i in -1..=kern.len() as isize {
        let d = at(i - 1) - 2.0 * at(i) + at(i + 1);
        plain += at(i) * at(i);
        second += d * d;
        cross += d * at(i);
    }
    let axes: Vec<f64> = (0..3)
        .filter(|&a| spec.dims[a] > 1)
        .map(|a| 1.0 / (spec.voxel_m[a] * spec.voxel_m[a]))
        .collect();
    let mut sum = 0.0;
    for (i, a) in axes.iter().enumerate() {
        for (j, b) in axes.iter().enumerate() {
            sum += a
                * b
                * if i == j {
                    second * plain.powi(axes.len() as i32 - 1)
                } else {
                    cross * cross * plain.powi(axes.len() as i32 - 2)
                };
        }
    }
    sum.sqrt()
}

/// Direct 2D/3D viscoelastic algebraic Helmholtz inversion of one component of the displacement:
/// `G*(r) = -rho * omega^2 * U(r) / nabla^2 U(r)`.
///
/// This takes `G*` as locally uniform and the wave as pure shear: it is wrong in the voxels at an
/// interface, and a compressional part makes it wrong everywhere (see [`helmholtz_inversion_curl`]).
/// `mask` leaves out voxels without a trusted displacement, and with them all that would use them.
pub fn helmholtz_inversion(
    spec: &HelmholtzInversionSpec,
    wave_re_im: &[[f64; 2]],
    mask: Option<&[bool]>,
) -> Result<Elastogram, Error> {
    let n = checked_size(spec, wave_re_im.len(), mask)?;
    if !wave_re_im.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("wave_re_im contains non-finite values"));
    }
    let ok = mask.map_or_else(|| vec![true; n], <[bool]>::to_vec);
    invert(spec, &[wave_re_im], &ok, laplacian_noise_gain(spec))
}

/// As [`helmholtz_inversion`] for a displacement in three components, after taking its curl. The
/// shear part of the wave obeys the same equation; the compressional part has no curl.
pub fn helmholtz_inversion_curl(
    spec: &HelmholtzInversionSpec,
    wave: &[[[f64; 2]; 3]],
    mask: Option<&[bool]>,
) -> Result<Elastogram, Error> {
    let n = checked_size(spec, wave.len(), mask)?;
    if !wave.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("the displacement contains non-finite values"));
    }
    if spec.noise_m.is_some() {
        return Err(Kind::Usage.error("noise_m is for one component: the curl changes the noise"));
    }
    let ok = mask.map_or_else(|| vec![true; n], <[bool]>::to_vec);
    let q = curl(spec, wave);
    invert(spec, &[&q[0], &q[1], &q[2]], &eroded(&ok, spec.dims, 1), 0.0)
}

/// White displacement noise after smoothing, 3D curl and Laplacian `L`, summed over the three
/// components of the curl `q` for unit variance per displacement component: the expected `|L|^2`
/// (`1/m^6`) and `conj(L) q` (`1/m^4`). The second is negative: noise passes for a very short wave.
fn curl_noise(spec: &HelmholtzInversionSpec) -> [f64; 2] {
    let kern = if spec.smooth_sigma_vox > 0.0 {
        gaussian_kernel(spec.smooth_sigma_vox)
    } else {
        vec![1.0]
    };
    // Every step is separable, so the 3D sums are products of sums along one axis.
    let n = kern.len() as isize;
    let line = |f: &dyn Fn(isize) -> f64| (-2..n + 2).map(f).collect::<Vec<f64>>();
    let at = |i: isize| usize::try_from(i).ok().and_then(|i| kern.get(i)).copied().unwrap_or(0.0);
    let slope = |i: isize| 0.5 * (at(i + 1) - at(i - 1));
    let g = line(&at);
    let s = line(&|i| at(i - 1) - 2.0 * at(i) + at(i + 1));
    let d = line(&slope);
    let sd = line(&|i| slope(i - 1) - 2.0 * slope(i) + slope(i + 1));
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let used = |a: usize| spec.dims[a] > 1;
    let inv_h2 = |a: usize| 1.0 / (spec.voxel_m[a] * spec.voxel_m[a]);
    let (mut power, mut cross) = (0.0, 0.0);
    for k in (0..3).filter(|&k| used(k)) {
        // Along each axis the plain and the twice differenced kernel; axis `k` has the slope.
        let pair = |a: usize| if a == k { (&d, &sd) } else { (&g, &s) };
        for m in (0..3).filter(|&m| used(m)) {
            let one = |a: usize, x: &[f64]| if used(a) { dot(pair(a).0, x) } else { 1.0 };
            let along: f64 =
                (0..3).map(|a| one(a, if a == m { pair(a).1 } else { pair(a).0 })).product();
            cross += inv_h2(k) * inv_h2(m) * along;
            for l in (0..3).filter(|&l| used(l)) {
                let both: f64 = (0..3)
                    .filter(|&a| used(a))
                    .map(|a| {
                        let (p, q) = pair(a);
                        dot(if a == m { q } else { p }, if a == l { q } else { p })
                    })
                    .product();
                power += inv_h2(k) * inv_h2(m) * inv_h2(l) * both;
            }
        }
    }
    // Each slope occurs in two components of the curl, on independent displacements.
    [2.0 * power, 2.0 * cross]
}

/// Exact RMS noise gain (`1/m^3`) of smoothing, 3D curl and Laplacian under unit-variance white
/// displacement noise in each of the three components.
pub fn curl_laplacian_noise_gain(spec: &HelmholtzInversionSpec) -> f64 {
    curl_noise(spec)[0].sqrt()
}

/// One modulus for a region of uniform tissue.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegionModulus {
    pub label: u32,
    /// Voxels used: labelled, and with the smoothing kernel and stencil wholly in the data.
    pub voxels: usize,
    /// `[G', G'']` in Pa; absent when no voxel is left or the Laplacian is all noise.
    pub modulus_pa: Option<[f64; 2]>,
    /// Part of the summed `|L|^2` that `noise_m` accounts for.
    pub noise_share: f64,
}

/// One complex modulus per label (0 is left out): least squares of the curl-Helmholtz equation over
/// all voxels of the region, less the exact expected contribution of the noise `spec.noise_m`.
///
/// Noise makes a direct inversion too soft, and smoothing it away mixes a small inclusion with its
/// surroundings. With the noise subtracted, light smoothing is enough.
pub fn region_moduli(
    spec: &HelmholtzInversionSpec,
    wave: &[[[f64; 2]; 3]],
    labels: &[u32],
    mask: Option<&[bool]>,
) -> Result<Vec<RegionModulus>, Error> {
    let n = checked_size(spec, wave.len(), mask)?;
    if spec.dims[2] < 3 || labels.len() != n {
        return Err(Kind::Usage.error("region_moduli needs a 3D volume and one label per voxel"));
    }
    if !wave.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("the displacement contains non-finite values"));
    }
    let noise = spec
        .noise_m
        .ok_or_else(|| Kind::Usage.error("region_moduli needs noise_m, 0 for noiseless data"))?;
    let ok = mask.map_or_else(|| vec![true; n], <[bool]>::to_vec);
    let q = curl(spec, wave);
    let (inside, top, below) = products(spec, &[&q[0], &q[1], &q[2]], &eroded(&ok, spec.dims, 1))?;
    let mut sums = std::collections::BTreeMap::<u32, (usize, [f64; 2], f64)>::new();
    for i in (0..n).filter(|&i| labels[i] > 0) {
        let sum = sums.entry(labels[i]).or_default();
        if inside[i] {
            *sum = (sum.0 + 1, c_add(sum.1, top[i]), sum.2 + below[i]);
        }
    }
    let [power, cross] = curl_noise(spec).map(|v| v * noise * noise);
    let rho_w2 = spec.density_kg_m3 * (TAU * spec.freq_hz).powi(2);
    Ok(sums
        .into_iter()
        .map(|(label, (voxels, t, b))| {
            let count = voxels as f64;
            let left = b - count * power;
            RegionModulus {
                label,
                voxels,
                modulus_pa: (left > 0.0)
                    .then(|| [-rho_w2 * (t[0] - count * cross) / left, -rho_w2 * t[1] / left]),
                noise_share: if b > 0.0 { count * power / b } else { 0.0 },
            }
        })
        .collect())
}

/// Strict 3D curl-Helmholtz inversion requiring `dims[2] >= 3` (refuses 2D slices where out-of-plane
/// curl derivatives vanish) and propagating `spec.noise_m` through [`curl_laplacian_noise_gain`].
pub fn helmholtz_inversion_curl_3d(
    spec: &HelmholtzInversionSpec,
    wave: &[[[f64; 2]; 3]],
    mask: Option<&[bool]>,
) -> Result<Elastogram, Error> {
    if spec.dims[2] < 3 {
        return Err(Kind::Usage.error(
            "helmholtz_inversion_curl_3d requires a 3D volume (dims[2] >= 3) for full 3D curl derivatives",
        ));
    }
    let n = checked_size(spec, wave.len(), mask)?;
    if !wave.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("the displacement contains non-finite values"));
    }
    let ok = mask.map_or_else(|| vec![true; n], <[bool]>::to_vec);
    let q = curl(spec, wave);
    let gain = curl_laplacian_noise_gain(spec);
    invert(spec, &[&q[0], &q[1], &q[2]], &eroded(&ok, spec.dims, 1), gain)
}

/// Checks the settings and the sizes; gives the number of voxels.
pub(crate) fn checked_size(
    spec: &HelmholtzInversionSpec,
    len: usize,
    mask: Option<&[bool]>,
) -> Result<usize, Error> {
    let [nx, ny, nz] = spec.dims;
    if spec.dims.iter().any(|&d| d == 0 || d == 2) || spec.dims == [1; 3] {
        return Err(Kind::Usage.error(
            "helmholtz_inversion needs 1 or at least 3 voxels along each axis, and one axis of 3",
        ));
    }
    let n = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| Kind::Usage.error("helmholtz_inversion dims overflow"))?;
    if n > MAX_MRE_VOXELS || len != n || mask.is_some_and(|m| m.len() != n) {
        return Err(Kind::Usage.error("the wave and its mask must match dims and stay in limits"));
    }
    if spec.voxel_m.iter().any(|&v| !v.is_finite() || v <= 0.0)
        || !spec.freq_hz.is_finite()
        || spec.freq_hz <= 0.0
        || !spec.density_kg_m3.is_finite()
        || spec.density_kg_m3 <= 0.0
        || !spec.smooth_sigma_vox.is_finite()
        || spec.smooth_sigma_vox < 0.0
        || spec.smooth_sigma_vox > MAX_SMOOTH_SIGMA_VOX
        || !spec.laplacian_floor_rel.is_finite()
        || spec.laplacian_floor_rel < 0.0
        || spec.noise_m.is_some_and(|v| !v.is_finite() || v < 0.0)
    {
        return Err(
            Kind::Usage.error("invalid physical or smoothing parameter in helmholtz_inversion")
        );
    }
    Ok(n)
}

/// The voxels whose kernel and stencil lie in the data, and per voxel the sums over the components
/// `q` of `conj(L) q` and of `|L|^2`, with `L` the Laplacian of `q` after smoothing.
#[expect(clippy::type_complexity)]
fn products(
    spec: &HelmholtzInversionSpec,
    q: &[&[[f64; 2]]],
    ok: &[bool],
) -> Result<(Vec<bool>, Vec<[f64; 2]>, Vec<f64>), Error> {
    let (dims, n) = (spec.dims, ok.len());
    let radius =
        if spec.smooth_sigma_vox > 0.0 { (3.0 * spec.smooth_sigma_vox).ceil() as usize } else { 0 };
    let clean = eroded(ok, dims, radius);
    let step = [1, dims[0], dims[0] * dims[1]];
    let axes: Vec<(usize, f64)> = (0..3)
        .filter(|&a| dims[a] > 1)
        .map(|a| (step[a], 1.0 / (spec.voxel_m[a] * spec.voxel_m[a])))
        .collect();
    let omega = TAU * spec.freq_hz;
    let rho_w2 = spec.density_kg_m3 * omega * omega;
    if !(rho_w2.is_finite() && axes.iter().all(|a| a.1.is_finite())) {
        return Err(Kind::Usage.error("voxel_m or freq_hz overflows finite Helmholtz coefficients"));
    }
    let edge = |idx: usize| {
        (0..3).any(|a| {
            dims[a] > 1 && matches!(idx / step[a] % dims[a], i if i == 0 || i + 1 == dims[a])
        })
    };
    let interior: Vec<bool> = (0..n)
        .map(|i| clean[i] && !edge(i) && axes.iter().all(|&(s, _)| clean[i - s] && clean[i + s]))
        .collect();

    // Per voxel: sum of conj(L) q and of |L|^2.
    let mut top = vec![[0.0, 0.0]; n];
    let mut below = vec![0.0; n];
    for part in q {
        let u = smooth_complex_3d(part, dims, dims.map(|d| d > 1), spec.smooth_sigma_vox);
        for i in (0..n).filter(|&i| interior[i]) {
            let mut l = [0.0, 0.0];
            for &(s, w) in &axes {
                for (k, v) in l.iter_mut().enumerate() {
                    *v += (u[i - s][k] - 2.0 * u[i][k] + u[i + s][k]) * w;
                }
            }
            top[i] = c_add(top[i], c_mul([l[0], -l[1]], u[i]));
            below[i] += c_norm2(l);
        }
    }
    Ok((interior, top, below))
}

/// Least squares over the components `q`, which obey the same equation:
/// `G* = -rho omega^2 sum conj(L) q / sum |L|^2`, with `L` the Laplacian of `q`.
fn invert(
    spec: &HelmholtzInversionSpec,
    q: &[&[[f64; 2]]],
    ok: &[bool],
    noise_gain: f64,
) -> Result<Elastogram, Error> {
    let (dims, n) = (spec.dims, ok.len());
    let (interior, top, below) = products(spec, q, ok)?;
    let omega = TAU * spec.freq_hz;
    let rho_w2 = spec.density_kg_m3 * omega * omega;

    let most = below.iter().copied().fold(0.0, f64::max);
    let floor = (spec.laplacian_floor_rel * spec.laplacian_floor_rel * most).max(1e-60);

    let mut out = Elastogram {
        dims,
        storage_modulus_pa: vec![0.0; n],
        loss_modulus_pa: vec![0.0; n],
        shear_stiffness_pa: vec![0.0; n],
        wave_speed_m_s: vec![0.0; n],
        valid: vec![false; n],
        laplacian_snr: Vec::new(),
        warnings: Vec::new(),
    };
    let coarsest = (0..3)
        .filter(|&a| spec.dims[a] > 1)
        .map(|a| spec.voxel_m[a])
        .fold(f64::MIN_POSITIVE, f64::max);
    // An elastic tissue has no loss, and noise puts half of its voxels below zero.
    let slack = |i: usize| match spec.noise_m {
        Some(noise) if noise > 0.0 => 3.0 * noise * noise_gain / below[i].sqrt(),
        _ => 1e-6,
    };
    let (mut n_valid, mut n_unphysical, mut min_ppw) = (0_usize, 0_usize, f64::INFINITY);
    for i in (0..n).filter(|&i| interior[i]) {
        if below[i] < floor || c_norm2(top[i]) == 0.0 {
            continue;
        }
        let g = top[i].map(|v| -rho_w2 * v / below[i]);
        let g_abs = g[0].hypot(g[1]);
        if !g_abs.is_finite() {
            continue;
        }
        out.storage_modulus_pa[i] = g[0];
        out.loss_modulus_pa[i] = g[1];
        out.shear_stiffness_pa[i] = g_abs;
        // Without storage (a viscous fluid) a damped wave still runs.
        if g[0] >= 0.0 && g_abs > 0.0 {
            let speed = (2.0 * g_abs * g_abs / (spec.density_kg_m3 * (g_abs + g[0]))).sqrt();
            out.wave_speed_m_s[i] = speed;
            min_ppw = min_ppw.min(speed / spec.freq_hz / coarsest);
        }
        n_unphysical += usize::from(g[0] <= 0.0 || g[1] < -slack(i) * g_abs);
        n_valid += 1;
        out.valid[i] = true;
    }
    if n_valid == 0 {
        out.warnings.push(
            "Helmholtz inversion produced 0 valid voxels (all masked by boundary or laplacian_floor_rel)"
                .into(),
        );
    }
    if n_unphysical * 10 > n_valid {
        out.warnings.push(format!(
            "Helmholtz inversion produced {n_unphysical}/{n_valid} ({:.1}%) unphysical voxels with G' <= 0 or G'' < 0",
            100.0 * n_unphysical as f64 / n_valid as f64
        ));
    }
    if min_ppw < 6.0 {
        out.warnings.push(format!(
            "Helmholtz inversion sees wavelengths down to {min_ppw:.2} voxels (< 6); the discrete Laplacian overestimates the stiffness"
        ));
    }
    match spec.noise_m {
        None => out.warnings.push(
            "noise_m is not given: noise makes a direct inversion too soft, unsmoothed data most"
                .into(),
        ),
        Some(noise) if noise > 0.0 => {
            out.laplacian_snr = below.iter().map(|b| b.sqrt() / (noise * noise_gain)).collect();
            let used = || (0..n).filter(|&i| out.valid[i]);
            let weak = used().filter(|&i| out.laplacian_snr[i] < MIN_LAPLACIAN_SNR).count();
            if weak > 0 {
                out.warnings.push(format!(
                    "in {weak} of {} valid voxels the Laplacian is less than {MIN_LAPLACIAN_SNR} \
                     times its noise: the moduli there are too low; smooth more",
                    used().count()
                ));
            }
        }
        Some(_) => {}
    }
    Ok(out)
}

fn fft_3d_inplace(buf: &mut [[f64; 2]], dims: [usize; 3], inverse: bool) {
    vlab_primitives::fft::fft_3d(buf, dims, inverse);
}

/// 2D/3D k-space directional cone filtering (Manduca et al. 2003, Med Image Anal 7:465-473):
/// decomposes a complex wave field into `n_dirs` propagation directions using smooth `cos^2`
/// angular cones so opposing / reflected standing waves (e.g. inside the skull) are separated
/// before Helmholtz or k-MDEV inversion.
pub fn directional_filter_3d(
    u: &[[f64; 2]],
    dims: [usize; 3],
    n_dirs: usize,
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    directional_parts(u, dims, [1.0; 3], n_dirs)
}

/// As [`directional_filter_3d`] for voxels of any shape: the angle of a wave follows from its
/// spatial frequency per metre, not per voxel.
pub(crate) fn directional_parts(
    u: &[[f64; 2]],
    dims: [usize; 3],
    voxel_m: [f64; 3],
    n_dirs: usize,
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    let [nx, ny, nz] = dims;
    let n = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| Kind::Usage.error("directional_filter_3d: grid dimension overflow"))?;
    if u.len() != n || n == 0 || n_dirs == 0 {
        return Err(Kind::Usage.error("directional_filter_3d: invalid input length or n_dirs"));
    }
    let is_3d = nz > 1;
    let dirs: Vec<[f64; 3]> = if !is_3d {
        (0..n_dirs)
            .map(|d| {
                let ang = TAU * (d as f64) / (n_dirs as f64);
                [ang.cos(), ang.sin(), 0.0]
            })
            .collect()
    } else {
        // Fibonacci sphere directions for isotropic 3D wave decomposition.
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..n_dirs)
            .map(|d| {
                let y = 1.0 - 2.0 * (d as f64 + 0.5) / (n_dirs as f64);
                let r = (1.0 - y * y).max(0.0).sqrt();
                let th = golden * d as f64;
                [r * th.cos(), y, r * th.sin()]
            })
            .collect()
    };

    let mut kspace = u.to_vec();
    fft_3d_inplace(&mut kspace, dims, false);
    // Relative to the finest voxel, so that only the shape of a voxel counts.
    let finest = voxel_m.iter().copied().fold(f64::INFINITY, f64::min);
    let freq = |idx: usize, axis: usize| -> f64 {
        let len = dims[axis];
        let turns = if len <= 1 {
            0.0
        } else if idx <= len / 2 {
            idx as f64 / len as f64
        } else {
            (idx as f64 - len as f64) / len as f64
        };
        turns * (finest / voxel_m[axis])
    };
    let mut out = Vec::with_capacity(dirs.len());
    for dir in &dirs {
        let mut filt = vec![[0.0_f64; 2]; n];
        for iz in 0..nz {
            let kz = freq(iz, 2);
            for iy in 0..ny {
                let ky = freq(iy, 1);
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let kx = freq(ix, 0);
                    let kmag = (kx * kx + ky * ky + kz * kz).sqrt();
                    if kmag > 1e-12 {
                        let cos_a = (kx * dir[0] + ky * dir[1] + kz * dir[2]) / kmag;
                        if cos_a > 0.0 {
                            let w = cos_a * cos_a;
                            let v = kspace[row + ix];
                            filt[row + ix] = [v[0] * w, v[1] * w];
                        }
                    }
                }
            }
        }
        fft_3d_inplace(&mut filt, dims, true);
        out.push(filt);
    }
    Ok(out)
}

/// Most directions of [`directional_helmholtz_inversion`]: each costs three copies of the wave.
const MAX_DIRECTIONS: usize = 64;

/// Directionally filtered 2D/3D Helmholtz inversion: separates interfering/reflected standing
/// waves into `n_dirs` directional components (see [`directional_filter_3d`]; the angles take the
/// shape of the voxel into account) and combines the per-direction least-squares normal equations
/// weighted by wave energy `|nabla^2 U_d|^2` (prevents standing-wave node blowups in bounded
/// skull/brain phantoms).
///
/// The displacement goes in as it is, without a curl: take the curl first when it holds a
/// compressional part. There is no mask, because a Fourier transform needs the whole block, and
/// no `noise_m`, because the filter makes the noise of neighbours depend on each other.
pub fn directional_helmholtz_inversion(
    spec: &HelmholtzInversionSpec,
    u: &[[[f64; 2]; 3]],
    n_dirs: usize,
) -> Result<Elastogram, Error> {
    let n = checked_size(spec, u.len(), None)?;
    if !u.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("the displacement contains non-finite values"));
    }
    if !(1..=MAX_DIRECTIONS).contains(&n_dirs) {
        return Err(Kind::Usage
            .error(format!("the number of directions must lie between 1 and {MAX_DIRECTIONS}")));
    }
    if spec.noise_m.is_some() {
        return Err(Kind::Usage
            .error("noise_m is for unfiltered data: the directional filter changes the noise"));
    }
    let mut waves: Vec<Vec<[f64; 2]>> = Vec::with_capacity(3 * n_dirs);
    for comp in 0..3 {
        let one: Vec<[f64; 2]> = u.iter().map(|v| v[comp]).collect();
        waves.extend(directional_parts(&one, spec.dims, spec.voxel_m, n_dirs)?);
    }
    let waves: Vec<&[[f64; 2]]> = waves.iter().map(Vec::as_slice).collect();
    invert(spec, &waves, &vec![true; n], 0.0)
}
