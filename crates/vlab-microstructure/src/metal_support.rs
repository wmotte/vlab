//! What the Metal kernels cover. They give the answer of the CPU or refuse; never something else.

use crate::{McSettings, Substrate};
use vlab_primitives::error::{Error, Kind};

/// Which kernel would run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Phase and transverse weight along an effective gradient waveform.
    Walk,
    /// Full Bloch vectors along a Pulseq sequence.
    Bloch,
}

/// Refuse every setting that the kernel for this substrate would leave out.
///
/// The settings are taken apart without `..`, so a new field does not compile until someone has
/// decided here whether the kernels know it.
pub(crate) fn refuse_unsupported(
    substrate: &Substrate,
    settings: &McSettings,
    flows: bool,
    route: Route,
) -> Result<(), Error> {
    let McSettings {
        // Handled by every kernel, or before one starts.
        walkers: _,
        mc_repeats: _,
        dt_s: _,
        seed: _,
        t1_intra_s,
        t2_intra_s,
        surface_relaxivity_m_s: _,
        surface_mt_rate_m_s: _,
        mt_saturation: _,
        nucleus: _,
        voxel_m: _,
        use_metal: _,
        t1_extra_s,
        t2_extra_s,
        // Without water or a field in the sheath these change nothing, on the CPU either.
        t1_myelin_s: _,
        t2_myelin_s: _,
        myelin_diffusivity_m2_s: _,
        field_t: _,
        b0_dir: _,
        lorentz_radius_m: _,
        mesh_myelin_thickness_m: _,
        refocus_b0: _,
        refocus_times_s: _,
        myelin_chi_iso_ppm,
        myelin_chi_aniso_ppm,
        myelin_shift_ppm,
        myelin_water_density,
        sphere_chi_ppm,
        echo_times_s,
        // `flows` holds the outcome of both.
        velocity_m_s: _,
        velocity_field: _,
        wall_dynamics,
    } = settings;
    let refuse = |what: &str| {
        Err(Kind::Refused
            .error(format!("Metal Monte-Carlo does not cover {what}; leave out use_metal")))
    };
    if flows {
        if route != Route::Walk {
            return refuse("flow on Bloch-MC");
        }
        let geom_ok = matches!(substrate, Substrate::Free { .. })
            || matches!(
                substrate,
                Substrate::ParallelPlates { permeability_m_s, .. } if *permeability_m_s == 0.0
            )
            || matches!(
                substrate,
                Substrate::Sphere { permeability_m_s, spacing_m: None, .. } if *permeability_m_s == 0.0
            )
            || matches!(
                substrate,
                Substrate::Cylinders { cylinders, box_size_m: None, permeability_m_s, .. }
                    if cylinders.len() == 1 && *permeability_m_s == 0.0
            );
        if !geom_ok {
            return refuse("flow on this substrate");
        }
        if matches!(settings.velocity_field.as_ref(), Some(crate::VelocityField::Grid3D { .. })) {
            return refuse("Grid3D velocity_field");
        }
    }
    if wall_dynamics.is_active() {
        return refuse("moving walls (wall_dynamics)");
    }
    if matches!(substrate, Substrate::MultiCompartmentMesh { .. } | Substrate::Composite { .. }) {
        return refuse("several cell types or mixed bodies");
    }
    if route == Route::Walk && !echo_times_s.is_empty() {
        return refuse("echo_times_s");
    }
    // The kernel for periodic cylinders knows the sheaths, their fields and all three waters.
    if route == Route::Walk && matches!(substrate, Substrate::Cylinders { box_size_m: Some(_), .. })
    {
        return Ok(());
    }
    let field = [myelin_chi_iso_ppm, myelin_chi_aniso_ppm, myelin_shift_ppm, sphere_chi_ppm];
    if field.iter().any(|&&v| v != 0.0) {
        return refuse("susceptibility fields on this substrate");
    }
    if *myelin_water_density != 0.0 {
        return refuse("myelin water on this substrate");
    }
    if let Substrate::TriangleMesh { extra_diffusivity_m2_s, periodic_box_m, .. } = substrate {
        if extra_diffusivity_m2_s.is_some() {
            return refuse("a mesh with its own diffusivity outside");
        }
        if periodic_box_m.is_some() {
            return refuse("a periodic mesh");
        }
        let differs = |extra: &Option<f64>, intra: &Option<f64>| extra.is_some() && extra != intra;
        if differs(t2_extra_s, t2_intra_s)
            || (route == Route::Bloch && differs(t1_extra_s, t1_intra_s))
        {
            return refuse("a mesh with its own T1 or T2 outside");
        }
    }
    Ok(())
}
