# Displacement and phase contrast

Before inversion, the data can be checked with `vlab mre quality input.json`
or `vlab.mre_quality(spec)`. The input required is `dims`, `voxel_m`, a
boolean mask `valid`, and `wave_xyz_re_im` in metres, with three complex pairs
for each voxel and x varying fastest. You may also include `noise_m` (complex
RMS per component) and `phase_rad` (one spatial map for each encoding and
phase step). Spatial jumps of more than π are reported separately from values
outside the principal range, though neither is certain proof of wrapping. The
phase and orientation of the data are not changed by this command.

To check the orientation, the power of the divergence is compared with that of
the curl for 24 permutations of the axes and choices of sign, up to a global
sign. No order is suggested if the best ratio is more than half that of the
runner-up, or is indeterminate. This check should only be used in a region
where shear dominates. The warning given for an RMS SNR below 10 follows the
gelatin protocol. The gradient wavelength is 2π times the ratio of the norm of
the displacement to that of its gradient. This is an approximation for a
single plane wave which is well sampled, and may be biased by offsets,
interfering waves and noise. If the noise level is supplied, `mre invert`
returns the reciprocal of the Laplacian SNR, where this is available and
valid, as `confidence.relative_noise_approx`. This is only a local estimate of
noise, and does not include modelling error or spatial bias.

## Full-field fit

`vlab mre fit input.json` or `vlab.mre_fit(spec)` fits the storage modulus and
viscosity of each region to data at two or more frequencies. A rectangular 3D
block is needed, with no samples missing. The material is assumed to be
isotropic and of Kelvin–Voigt type, with shear modulus G*(ω) = G + iωη and a
fixed, real first Lamé parameter. There must be some interior voxels in every
region. Displacements at the boundary are fixed to those measured, and do not
contribute to the residual.

| Input | Meaning |
|---|---|
| `dims`, `voxel_m`, `density_kg_m3`, `lambda_pa` | Common grid, density and first Lamé parameter |
| `labels` | Zero-based region index at each voxel, x fastest |
| `initial` | One pair [G in Pa, η in Pa s] per region |
| `steps`, `target_steps` | Initial and final search increments in the same units |
| `observations` | Array of objects with `freq_hz` and `wave_xyz_re_im` |
| `solver_tol`, `max_iterations` | Relative forward residual tolerance and iteration cap |
| `max_sweeps` | Search limit from 1 through 256 |

The mean squared relative error of the field, over all frequencies, is
minimized by coordinate search, and the increments are halved after any sweep
which gives no improvement. If the forward solution does not converge, it is
refused. You should check `step_target_reached`, compare several starting
points, and look at the residual, since a small final step does not show that
the parameters are identifiable. Each sweep can require four forward solutions
per region and frequency. A discrete shear wave is used in the
[analytical test](../crates/vlab-mre/src/fit.rs). In a retrospective
comparison using gelatin, the fit disagreed with the compression test.

## Velocity samples and flow cycles

Several calculations can be given at once to `vlab flow input.json` or
`vlab.flow(spec)`, using one or more of `sections`, `cycles` and `rotation`.

```json
{"sections":[{"name":"inlet","velocity_m_s":[0.25,0.75],
 "area_mm2":[2,2],"venc_m_s":1,"measured_ml_s":2}]}
```

Each section represents a single frame. Velocities, whether measured or from
CFD, should first be projected on a consistent unit normal. The flow is the
signed integral over the area, in ml/s. The phase has the same positive sign
as in `vlab signal`, with ideal encoding πv/VENC, and cancellation within the
samples supplied is allowed for by taking the complex average. If
`signal_weights` are given (these are optional, and must not be negative),
only the MR average is affected. Velocities which reach VENC are flagged, and
no apparent velocity is given at a numerical null. To include the actual
gradients and the history of the magnetization, use the image simulator.

For each comparison of cycles, a `name`, a `source` and a `target` are needed.
Both curves consist of arrays `times_s` and `flow_ml_s`, covering one complete
period with uniform sampling, and without repeating the end point. The mean
spacing is used, so the times may be rounded. Check the sign conventions
before comparing different cross sections. Each rotation requires `name`,
`rpm`, `ratio` and `tilt_deg`.
