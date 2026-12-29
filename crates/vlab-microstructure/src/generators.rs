//! Parametric 3D triangle-mesh generators for undulating (sinusoidal) and branching axons,
//! compatible with both CPU and Mac Metal GPU BVH Monte-Carlo diffusion.

use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};

use crate::{SpawnRegion, Substrate};

/// Generate a closed 3D undulating (sinusoidal) cylindrical axon mesh along `z in [0, length_m]`:
///   `x_center(z) = amplitude_m * sin(2 pi z / wavelength_m)`
///   `y_center(z) = 0`
///
/// When `periodic_z` is true and `length_m` is an integer multiple of `wavelength_m`, the mesh
/// is open at the `z = 0` and `z = length_m` faces and carries `periodic_box_m` so walkers wrap
/// seamlessly along `z` (matching infinite undulating white-matter fibres). Otherwise end caps
/// close the cylinder so `SpawnRegion::Intra` / `Extra` work via ray parity.
#[allow(clippy::too_many_arguments)]
pub fn undulating_axon_mesh(
    radius_m: f64,
    amplitude_m: f64,
    wavelength_m: f64,
    length_m: f64,
    n_radial: usize,
    n_axial: usize,
    diffusivity_m2_s: f64,
    permeability_m_s: f64,
    periodic_box_xy_m: Option<[f64; 2]>,
) -> Result<Substrate, Error> {
    if !radius_m.is_finite()
        || radius_m <= 0.0
        || !amplitude_m.is_finite()
        || amplitude_m < 0.0
        || !wavelength_m.is_finite()
        || wavelength_m <= 0.0
        || !length_m.is_finite()
        || length_m <= 0.0
        || n_radial < 6
        || n_axial < 4
    {
        return Err(Kind::Usage.error("invalid undulating_axon_mesh parameters"));
    }

    let mut vertices = Vec::with_capacity((n_axial + 1) * n_radial + 2);
    let mut triangles = Vec::with_capacity(n_axial * n_radial * 2 + 2 * n_radial);

    for iz in 0..=n_axial {
        let z = length_m * iz as f64 / n_axial as f64;
        let phase = TAU * z / wavelength_m;
        let cx = amplitude_m * phase.sin();
        let dxdz = amplitude_m * (TAU / wavelength_m) * phase.cos();
        // Frenet normal in x-z plane perpendicular to tangent (dxdz, 0, 1)
        let t_norm = (1.0 + dxdz * dxdz).sqrt();
        let nx = 1.0 / t_norm;
        let nz = -dxdz / t_norm;
        for ir in 0..n_radial {
            let th = TAU * ir as f64 / n_radial as f64;
            let (st, ct) = th.sin_cos();
            let px = cx + radius_m * ct * nx;
            let py = radius_m * st;
            let pz = z + radius_m * ct * nz;
            vertices.push([px, py, pz]);
        }
    }

    for iz in 0..n_axial {
        let row0 = iz * n_radial;
        let row1 = (iz + 1) * n_radial;
        for ir in 0..n_radial {
            let jr = (ir + 1) % n_radial;
            let a = row0 + ir;
            let b = row0 + jr;
            let c = row1 + jr;
            let d = row1 + ir;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }

    let (periodic_box_m, spawn_bounds_m, spawn_region) = if let Some([lx, ly]) = periodic_box_xy_m {
        if !lx.is_finite()
            || !ly.is_finite()
            || lx <= 2.0 * (radius_m + amplitude_m)
            || ly <= 2.0 * radius_m
        {
            return Err(Kind::Usage.error("periodic_box_xy_m must enclose the undulating axon"));
        }
        (
            Some([lx, ly, length_m]),
            Some([[-0.5 * lx, -0.5 * ly, 0.0], [0.5 * lx, 0.5 * ly, length_m]]),
            SpawnRegion::All,
        )
    } else {
        // Close both ends with fan caps so the mesh is watertight for SpawnRegion::Intra/Extra.
        let c_bot = vertices.len();
        vertices.push([0.0, 0.0, 0.0]);
        let c_top = vertices.len();
        let top_x = amplitude_m * (TAU * length_m / wavelength_m).sin();
        vertices.push([top_x, 0.0, length_m]);
        let top_row = n_axial * n_radial;
        for ir in 0..n_radial {
            let jr = (ir + 1) % n_radial;
            triangles.push([c_bot, jr, ir]);
            triangles.push([c_top, top_row + ir, top_row + jr]);
        }
        (None, None, SpawnRegion::Intra)
    };

    Ok(Substrate::TriangleMesh {
        vertices,
        triangles,
        diffusivity_m2_s,
        extra_diffusivity_m2_s: None,
        permeability_m_s,
        spawn_bounds_m,
        spawn_region,
        periodic_box_m,
    })
}

/// Generate a closed 3D Y-branching (bifurcating) axon mesh:
/// a trunk along `z in [0, trunk_len_m]` splitting into two daughter branches tilted by
/// `+-half_angle_deg` in the `x-z` plane over length `branch_len_m`.
#[allow(clippy::too_many_arguments)]
pub fn branching_axon_mesh(
    radius_m: f64,
    trunk_len_m: f64,
    branch_len_m: f64,
    half_angle_deg: f64,
    n_radial: usize,
    n_axial: usize,
    diffusivity_m2_s: f64,
    permeability_m_s: f64,
) -> Result<Substrate, Error> {
    if !radius_m.is_finite()
        || radius_m <= 0.0
        || !trunk_len_m.is_finite()
        || trunk_len_m <= 0.0
        || !branch_len_m.is_finite()
        || branch_len_m <= 0.0
        || !half_angle_deg.is_finite()
        || !(5.0..=80.0).contains(&half_angle_deg)
        || n_radial < 6
        || n_axial < 2
    {
        return Err(Kind::Usage.error("invalid branching_axon_mesh parameters"));
    }

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();

    // Helper: append a closed tubular segment from p0 to p1 with radius r.
    let mut add_tube = |p0: [f64; 3], p1: [f64; 3], r: f64| {
        let dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-18);
        let t = [dir[0] / len, dir[1] / len, dir[2] / len];
        // Choose normal u in x-z plane perpendicular to t, v = y-axis
        let u = [t[2], 0.0, -t[0]];
        let v = [0.0, 1.0, 0.0];

        let base = vertices.len();
        for iz in 0..=n_axial {
            let s = iz as f64 / n_axial as f64;
            let c = [p0[0] + s * dir[0], p0[1] + s * dir[1], p0[2] + s * dir[2]];
            for ir in 0..n_radial {
                let th = TAU * ir as f64 / n_radial as f64;
                let (st, ct) = th.sin_cos();
                vertices.push([
                    c[0] + r * (ct * u[0] + st * v[0]),
                    c[1] + r * (ct * u[1] + st * v[1]),
                    c[2] + r * (ct * u[2] + st * v[2]),
                ]);
            }
        }
        for iz in 0..n_axial {
            let r0 = base + iz * n_radial;
            let r1 = base + (iz + 1) * n_radial;
            for ir in 0..n_radial {
                let jr = (ir + 1) % n_radial;
                triangles.push([r0 + ir, r0 + jr, r1 + jr]);
                triangles.push([r0 + ir, r1 + jr, r1 + ir]);
            }
        }
        let c0 = vertices.len();
        vertices.push(p0);
        let c1 = vertices.len();
        vertices.push(p1);
        let top = base + n_axial * n_radial;
        for ir in 0..n_radial {
            let jr = (ir + 1) % n_radial;
            triangles.push([c0, base + jr, base + ir]);
            triangles.push([c1, top + ir, top + jr]);
        }
    };

    let (sa, ca) = half_angle_deg.to_radians().sin_cos();
    let junc = [0.0, 0.0, trunk_len_m];
    let left_end = [-branch_len_m * sa, 0.0, trunk_len_m + branch_len_m * ca];
    let right_end = [branch_len_m * sa, 0.0, trunk_len_m + branch_len_m * ca];
    // Daughter radius follows Murray's law r_d = r / 2^(1/3)
    let r_daughter = radius_m * 0.5_f64.cbrt();
    add_tube([0.0, 0.0, 0.0], junc, radius_m);
    add_tube(junc, left_end, r_daughter);
    add_tube(junc, right_end, r_daughter);

    Ok(Substrate::TriangleMesh {
        vertices,
        triangles,
        diffusivity_m2_s,
        extra_diffusivity_m2_s: None,
        permeability_m_s,
        spawn_bounds_m: None,
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    })
}
