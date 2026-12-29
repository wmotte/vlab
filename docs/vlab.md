# `vlab` — Installation, CLI & Python Guide

`vlab` is a double-precision Rust MRI simulator and safety-screening engine for Pulseq 1.3/1.4/1.5 sequences, with an installable Python interface (`import vlab`), zero-copy native C-ABI bindings (`import vlab.ffi`), Apple Silicon Metal GPU acceleration (`--features metal`), native C `libmpi` / Slurm / HPC SPMD and TCP multi-node cluster execution (`vlab worker`/`cluster`), and a zero-dependency local web GUI (`vlab ui`).

See [confidence in a simulated contrast](confidence.md) for paired field and tissue scenarios, grid checks and calibrated prediction intervals. See also [displacement and phase contrast](mre-flow.md).

## 1. Install (Linux & macOS)

Requirements:
- Rust toolchain `>= 1.100` (`rustup`)
- Python `3.12` (managed via `uv` or `pip`)

```sh
# 1. Build the Rust CLI binary and native shared library (target/release/vlab + libvlab.{so,dylib})
cargo build --release --locked

# Optional on Apple Silicon macOS: enable Metal GPU kernels (--metal)
cargo build --release --locked --features vlab/metal,vlab-cdylib/metal

# Optional on Linux/macOS with OpenMPI or MPICH (`mpicc`): enable native C libmpi SPMD (`--mpi`)
cargo build --release --locked --features mpi -p vlab-cli --bin vlab

# Optional fast incremental CLI binary for local development (target/quick/vlab):
cargo quick

# Optional library-only build (excludes clap/vlab-cli):
cargo build --release --locked -p vlab --lib

# Optional self-contained platform wheel bundling `vlab` + `libvlab.{dylib,so}` (zero Rust needed on install):
python3 scripts/build_wheel.py --profile release --out-dir dist
pip install dist/vlab-*.whl

# 2. Install the Python package (editable)
uv sync --locked
# or with pip:
pip install -e .
```

If you relocate the compiled binary or shared library outside `target/release/`, point Python to them with:

```sh
export VLAB_BIN=/path/to/vlab
export VLAB_LIB=/path/to/libvlab.so   # or .dylib on macOS
```

## 2. Python Quickstart

```python
import vlab

# Safety design screening (not clinical clearance)
report = vlab.check("tests/seq/cycle_alias.seq", field=7.0)
print("Verdict:", report["report"]["verdict"])

# Phase Distribution Graph (PDG) simulation
pdg = vlab.pdg("tests/seq/cycle_alias.seq", t1_ms=1000, t2_ms=80, cycles=50)
print("PDG signal:", pdg["tissues"]["custom"]["signal"][0])

# Zero-copy native FFI (in-process libvlab, no subprocess/JSON overhead)
from pathlib import Path
trans, long_z = vlab.ffi.pdg_seq(
    Path("tests/seq/cycle_alias.seq").read_text(),
    t1_s=1.0, t2_s=0.08, cycles=50,
)
print("FFI PDG |Mxy|:", abs(trans[0]))
```

## 3. Available Solvers

| Module / CLI | Python API | What it computes |
|---|---|---|
| `vlab check` | `vlab.check(...)` | RF/SAR, PNS (IEC & SAFE), local/pTx VOP SAR, Maxwell, and gradient acoustic SPL (dBA) + coil thermal screening (`--acoustic`). Without a known SAR the tissue temperature is `null`. Below 5 T a head SAR factor under 2.5·(B0/7)² W/kg per µT² (an assumption, 0.459 at 3 T) and VOPs made for another field strength are reported as not assessed |
| `vlab signal` | `vlab.signal(...)` | Isochromat 1-pool Bloch (CPU & Mac Metal GPU `--metal`), ultra-low-field lab-frame Bloch (`--lab-frame`), & 2-pool MT (Lorentz, Super-Lorentz, Generalized Bloch), GIRF, motion (per place with `--at`), Maxwell. `--lab-frame` needs one pool and spins that stay in place, and also applies to `--sensitivity` |
| `vlab pdg` | `vlab.pdg(...)`, `vlab.ffi.pdg_seq(...)` | Phase Distribution Graph (MRzero style) with finite pulses, MT (incl. Generalized Bloch), hardware-projected intervals (`project_pdg_intervals`), second-order HVP/Hessian (`torch_pdg.hvp` / `create_graph=True`), & Apple Silicon Metal batched PDG (`--metal`). `--metal` runs the water pool only, so tissue with a bound pool needs `--one-pool` or `--t1-ms` |
| `vlab compartment` | `vlab.compartment(...)` | Multi-compartment Bloch-Torrey-McConnell (diffusion, flow, NEXI, MT). `--lineshape generalized-bloch` is refused: this solver has the Lorentz and Super-Lorentz lines |
| `vlab cest` | `vlab.cest(...)` | Multi-pool Bloch-McConnell CEST saturation Z-spectra with pH/Arrhenius kinetics, Lorentz/Super-Lorentz MT, and batched Apple Silicon Metal GPU (`--metal`). With `--metal` the point with the strongest pulses is also worked out on the CPU in double precision; the largest difference is in the output, and above 2e-3 the result is refused unless `--allow-uncertain` is given |
| `vlab image` | `vlab.image(...)` | Unified 2D/3D Pulseq 1.3/1.4/1.5 (incl. simultaneous RF+ADC SWIFT/ZTE blocks, off-resonance CW+gradient pulses, ADC phase modulation & dynamic 2–64 ch pTx via `--tx-coils` / `tx_maps` on CPU & Metal GPU for any nucleus) image simulation combining 1-pool, 2-pool MT (Lorentz, Super-Lorentz, Generalized Bloch incl. time-varying RF gradients), lab-frame Bloch (incl. time-varying RF gradients), `MultiPoolVoxel` (CEST solute exchange via `--cest-preset`, inhomogeneous MT dipolar order, semi-solid MT & per-pool diffusion tensors), 3D laminar/pulsatile `PoiseuilleFlow`, 3D Eulerian RK4 `FlowField` (a periodic box must fit inside its grid), curved `FlowPaths` & TOF inflow reset, STEAM stimulated-echo diffusion, native per-voxel 3D MC permeable-wall/myelin diffusion (`mc_substrates`, incl. dynamic pTx superposition), native per-voxel J-coupled quantum MRS (`mrs_systems`), coupled 2D Helmholtz / 3D Navier viscoelastic MRE PDEs (`--mre-spec`), and uneven/edge-sampled RF + FFT/SENSE/GRAPPA/ESPIRiT/L1-Wavelet/L+S/SMS-CAIPI/NUFFT/B0/Metal-adjoint recon + pure-Rust HDF5 ISMRMRD (`.h5`/`.mrd`), NIfTI-1 (`.nii`, `--nifti-out`) & BART (`.cfl`/`.hdr`, `--bart-out`) I/O |
| `vlab seq-gen` | `vlab.seq_gen(...)` | Pure-Rust MD5-signed Pulseq 1.5.0 template generator (`gre`, `se`, `tse`, `bssfp`, `epi`, `mp2rage`, `flair`, `cest`, `press`) |
| `vlab mrf` | `vlab.mrf(...)` | MR Fingerprinting Bloch dictionary simulation, Hermitian Jacobi SVD temporal subspace compression, inner-product quantitative matching & trajectory-grouped CG low-rank subspace k-space reconstruction |
| `vlab qsm` | `vlab.qsm(...)` | Multi-echo complex $R_2^*$ & $B_0$ field-map fitting, homodyne SWI, and 3D QSM dipole inversion (TKD & regularized CG) |
| `vlab kinetics` | `vlab.kinetics(...)` | DCE-MRI Parker AIF + Extended Tofts forward/SPGR/fitting, DSC-MRI gamma-variate bolus Volterra deconvolution (rCBV/rCBF/MTT/TTP), and hyperpolarized $^{13}\mathrm{C}$ 3-site metabolic exchange. DSC needs evenly spaced rising times and a signal above zero |
| `vlab fmri` | `vlab.fmri(...)` | 4D-fMRI simulator (Balloon-Windkessel BOLD, physiological cardiac/respiratory noise, rigid head motion, continuous intra-volume motion & 2D multi-slice interleaved spin-history) |
| `vlab mc-diffusion` | `vlab.mc_diffusion(...)` | 3D Monte-Carlo diffusion & Bloch-MC with permeable walls, composite mixed substrates (spheres + cylinders + meshes), nested organelles, dynamic wall swelling, multi-compartment labeled triangle meshes with cross-cell exchange, exact periodic BVH meshes (STL/OBJ/PLY), `VelocityField` & myelin dipoles (CPU & Mac Metal GPU) |
| `vlab mrs` | `vlab.mrs(...)` | Quantum density-matrix MRS (Hilbert & Spinach-style Liouville/IK-basis up to 32 spins with 3D localized `SlicePulse`/`Gradient`, Redfield NOE/CCR/chemical exchange, general quadrupolar $I=3/2,5/2,7/2$ with shaped/slice Pulseq pulses & $\tau_c$ Redfield, full Pulseq 1.5 `b0_offsets`/ADC `phase_mod`/`RF_SHIMS`/X-nuclei support via `--seq-file` & `--voxel`, unified Pulseq MRSI `--mrsi-image-spec`, built-in LCModel/Osprey spectral fitting + CRLB, 2D-COSY/J-PRESS, 2D/3D-MRSI). The FID turns as $e^{+2\pi i f t}$, with the receiver at the frequency of the ADC. `--tr-ms` with `--t1-ms` starts from the steady state of the pulses in the sequence. The modes that read a JSON file refuse options that they do not use |
| `vlab mre` | `vlab.mre_meg`, `mre_solve_2d`, `mre_solve_3d`, `mre_extract`, `mre_invert`, `mre_regions` | MR Elastography: MEG efficiency, 2D scalar Helmholtz & 3D coupled anisotropic viscoelastic Navier wave equation solver (`solve3d`), wave extraction, curl/elastogram inversion & one modulus per region of known outline from the weak form (`regions`). A 3D wave that did not converge is reported as such and is refused as a motion model |
| `vlab biot-savart` | `vlab.biot_savart(...)`, `vlab.ffi.biot_savart_loop_array(...)` | 3D Biot-Savart magnetic fields & RF coil $B_1^+ / B_1^-$ maps |
| `vlab em-thermal` | `vlab.em_thermal(...)` | 3D uniform (CPU & Mac Metal GPU `--metal`) & graded non-uniform Maxwell FDTD with a convolutional absorbing layer (CPML) and fields reported at voxel centres, lumped R/L/C/port circuit co-simulation, multi-port S-parameters (`S11`/`S12`), IEEE 62704-1 10g-Q VOP compression, & 3D Explicit/Implicit-ADI Pennes bio-heat with vasodilation thermoregulation (`CEM43`, IEC 39°C/40°C). Unknown input fields are refused |
| `vlab grad` / `optimize` | `vlab.grad(...)`, `vlab.optimize(...)` | Analytical $O(1)$ reverse-mode autodiff (GRAPE 1-pool/2-pool MT, sequences, pTx, SMEX, 2D/3D spoiled-GRE, end-to-end 2D/3D PDG imaging & full general Bloch/2-pool-MT image VJP `mode: image_bloch` with motion/flow/GIRF/nonlinear/concomitant fields; CPU & Mac Metal GPU `--metal`) |
| `vlab worker` / `cluster` | `vlab.cluster(...)` | Native C `libmpi` SPMD (`--features mpi`, launched with `mpirun -n N vlab cluster --mpi <spec.json>` or `srun`), Slurm/OpenMPI/PMI/PMIx SPMD over TCP + shared-filesystem rendezvous (`--hpc`), and explicit TCP workers (`--workers`) for `signal-sweep`, `pdg-sweep`, `mc-diffusion`, `image`, `cest-sweep`, `em-fdtd-channels`, and `mrs-grid` (with `ReconMethod` and extended physics options, plus chunked streaming frames up to 1 GiB). A TCP worker reachable from other machines requires a shared key (`--key-file` or `VLAB_CLUSTER_KEY`) |
| `vlab ui` | — | Local web page (`http://127.0.0.1:8765/`) with a [visual sequence editor](#sequence-editor), virtual scans of the edited sequence, and single calculations for PDG, EM/thermal SAR, MRS and MC |

### Sequence editor

`vlab ui --open` starts the page. It needs no internet connection, and the work in progress stays in the browser.

The server answers only its own page: a request that names another host or comes from another web page gets status 403, and a calculation has to arrive as `application/json` (415 otherwise). Reach it as `localhost`, by a plain IP address, or by the name given with `--host`.

- **Structure.** A sequence is a list of blocks and loops. Click a part in the palette to add it after the selection, or drag it into place; loops may contain loops. A block holds at most one RF pulse, one gradient per axis and one readout.
- **Formulas.** Every number may be a formula with the parameters on the left, the counters of the surrounding loops (from 0), `pi`, `gamma` (MHz/T) and functions such as `sin`, `sqrt`, `mod`, `min` and `if(condition, yes, no)`. With ‘Play if’ an event stays out of some repetitions while the block keeps its length, for example `i >= dummies`.
- **Pulses and gradients.** Pulses: block, sinc, Gaussian, hyperbolic secant, or your own formula. Trapezoids are set by amplitude, area or plateau area; other gradients are a formula of time.
- **Diagram.** Scroll to zoom and drag to move. The squares on the selected block change its amplitude and length. The panels below show k-space, TE, TR and TI, and how close the sequence comes to the limits of the chosen scanner.
- **Files.** ‘Save’ keeps the project with its formulas as JSON. ‘Export .seq’ writes a signed Pulseq 1.5 file. ‘Open’ reads both, and Pulseq 1.4. A Pulseq file has no formulas or loops, so it opens as a plain list of at most 20,000 blocks.
- **Scan.** ‘Run scan’ images a brain slice, a rat brain, a Shepp–Logan object or a water sphere with exactly the exported file. More points through the slice cost time but suppress false echoes; the remarks under the images say when there are too few.

The rat brain is also available on the command line: `vlab image --phantom rat-brain --size 96,96 --fov-mm 19.2,19.2,1`. It is one coronal slice of the Waxholm Space atlas at 0.2 mm ([Papp 2014](https://doi.org/10.1016/j.neuroimage.2014.04.001)), with the tissue values of `data/rat_7t_invivo.csv` and a computed main field.

Conventions worth knowing for the image and coil solvers:

- **Nucleus.** `vlab image --nucleus na23` reads the Hz/m, Hz and ppm of the file with the gyromagnetic ratio of that nucleus, which is how Pulseq writes them.
- **Trajectory.** With `--gradient-model` the spins feel the distorted gradients, while the image is reconstructed at the nominal k-space positions, so a delay gives its ghost. `--measured-trajectory` reconstructs at the real positions, as after a measurement with a field camera.
- **Noise.** `--noise-sigma` is the standard deviation per sample of the real and of the imaginary part. `--noise-density` divides by the root of the dwell time instead, and `--noise-covariance` takes a matrix between the coils and whitens the data and coil maps before reconstruction. `--noise-cov` takes the same matrix in absolute units, `E[e e^H]` of the complex noise per sample, and needs no other noise option.
- **Warnings** (`result.warnings`) appear when the spins in a voxel do not follow T2*, when positions of the Cartesian grid were not measured, when a radial, spiral or other free trajectory is sampled more coarsely than the field of view asks for, when readouts at one k-space position differ, as with several contrasts in one file, and when a stimulated echo carries encoding that the k-space positions leave out.
- **T2\*.** With more than one point per voxel, every point carries a few weighted frequencies of the Lorentz distribution of T2′, as few as keep a free decay within 0.5% of M0 (at most 32, and fewer when the spins would exceed the limit). `active_spins` counts them all. With one point per voxel the signal decays with T2, and a warning says so.
- **Stimulated echo.** The k-space positions count from the last excitation. For STEAM or DENSE, `--stimulated-echo` adds what the first two of three pulses stored along B0, for every later readout of that store. The signal holds all echoes, so the sequence has to crush the others, with several `--sub-voxels` along the crusher.
- **Whole voxels.** A grid of `--sub-voxels` can bring magnetisation of earlier repetitions back into phase that a real voxel averages out. `--whole-voxels` averages over the rectangular voxel and picks the number of points from the largest gradient phase that can build up (`result.voxel_points`). It supports 1-pool water and 2-pool MT (incl. Generalized Bloch), Lorentzian $T_2^* < T_2$ spread, gradients during RF pulses, multiple spectral species (e.g. water + fat), and analytical isotropic/tensor diffusion, while refusing motion, nonlinear/concomitant fields, B0 drift, and triggers.
- **Breathing in `vlab fmri`.** The field goes on during the readout. With `continuous` and more than one slice, every slice keeps the field of its start: that misses at most 0.02 rad within a readout of 50 ms at 2.7 Hz from top to trough, but it leaves out the ghost of a sequence with several excitations per volume.
- **BOLD and noise in `vlab fmri`.** A volume carries the BOLD effect at its start, so the first is at rest. `thermal_noise_std` is relative to the largest k-space sample of the volume at rest, per sample for the real and the imaginary part, and every volume draws its own noise. Balloon parameters without a steady state, such as a time constant of zero or less, are refused. When the head lies still and does not breathe, volumes that differ only in activation come from a few shared simulations; the images are the same as when each volume is simulated by itself.
- **MR fingerprinting.** `vlab mrf` puts voxel `i` at `(i - n/2)` times the voxel size, like the other reconstructions. It refuses unknown keys in the JSON, frames whose positions and samples differ in number, and `voxels` next to `kspace_recon`.
- **Laboratory frame.** With `vlab image --lab-frame` a pulse has a linear field, whose counter-rotating component raises the resonance by about `f1^2 / 4 f0`. The carrier is that of the pulse, with its frequency offset. `vlab signal --lab-frame` has the same sign, and both follow a gradient during the pulse.
- **Diffusion during pulses.** Spins with a diffusion coefficient lose signal to gradients during a pulse too, also when the pulse stores or flips the magnetisation.
- **Simulated walkers and metabolites.** Voxels with `mc_substrates` or `mrs_systems` have a simulator of their own. It refuses motion, field drift, nonlinear and concomitant fields, an RF-gradient delay, RF compression, triggers and the laboratory frame.
- **Blocks for one repetition.** With `--dummies`, blocks under `ONCE 1` play in the first repetition only, and those under `ONCE 2` in the last only.
- **Real head and session.** `--realism` (Python `realism=`) takes a JSON with any of the parts below. Leave a part out and nothing changes in it; the report comes back as `realism`. The defaults are the 7T values in [`living_tissue.csv`](../data/living_tissue.csv).
  - `fibres`: `direction` holds one vector per voxel, in the order of `m0`, and `[0, 0, 0]` where there are no fibres. R2 and R2* then follow `sin^4` of the angle with the main field, by `r2_hz` (1.1/s) and `r2star_hz` (7.2/s). Their mean over the fibres stays that of the tissue table. For fibres that cross in a voxel, `share` gives the part of these fibres and `crossing` holds a list of further bundles, each with its own `direction` and `share`; the voxel takes the mean of `sin^4` over them. R2* needs enough `--sub-voxels`. The angle is that of the resting head, also when the head turns.
  - `prescan`: `shim_order` 0, 1 or 2 fits centre frequency, linear and second-order shims to all voxels with signal, including the field of `chi_ppm`. The shim stays with the scanner when the head moves, and its coils have no limit on their current. `transmit_reference` scales `b1_rel` to a mean of one; SAR goes with the square of the reported `transmit_scale`, which `vlab check` does not know about.
  - `breathing`: a sine in the main field, `{}` for 2.7 Hz from top to trough at 15 breaths per minute, half as strong again at the foot of the phantom (-z) and half as weak at the top.
  - `drift_hz_per_min`: steady drift from the start of the scan, dummies included.
- **Several field changes at once.** A `--b0-drift` file can list more of them under `also`, each with its own place and time dependence.
- **Raw data** (`--ismrmrd-in`). Positions without a trajectory follow from the encoded matrix, the encode steps, `<encodingLimits>` and `center_sample`; a reversed line is turned around first, and samples under `discard_pre` and `discard_post` are dropped. Noise, calibration, navigator and phase-correction readouts stay out of the image (`noise_acquisitions`, `left_out_acquisitions`). A file with several slices, contrasts, sets or repetitions needs `--slc`, `--eco`, `--set` or `--rep`. `--nifti-out` and `--bart-out` work here too; noise settings do not. For `--recon b0-corrected`, files that `vlab` wrote hold the time since the excitation. In other files every readout counts from its own centre, and a warning says so.
- **Reconstruction options.** `--apodization`, `--partial-fourier`, `--tv-lambda` and `--crop-readout-os` start from the same whitened data and times as the plain reconstruction. After cropping, `dims` and `fov_m` give the size of the image that is left.
- **Coil maps.** `vlab biot-savart` with `rf_wavelength_m` gives the retarded field in a uniform medium. The receive sensitivity for `coil_maps` is the complex conjugate of `b1_minus_t`.

### Options that change nothing are refused

An option that would have no effect stops the command with an explanation, instead of being ignored. The Python wrappers do the same with a `ValueError`. `vlab options` prints every command with its options as JSON; the tests of the wrappers and of the sandbox read that list, so a new option cannot be forgotten.

- **`--voxel-mm`** takes three sizes, or one for a cube. **`--pulse-use`** takes a full name or its first letter (`refocusing` or `r`), for all pulses whose use the file leaves out or for one (`2=r`). Every command reads both in the same way.
- **RF chain.** `--rf-am-pm-deg` needs `--rf-compression-ut`, and `--rf-droop-tau-ms` needs `--rf-droop-frac`. With `--rf-grad-delay-us` the pulses come late or early while the receiver keeps the k-space positions of the file, so the phase error stays in the signal. A note says so when no pulse plays during a gradient, because the delay then changes at most the timing.
- **`vlab signal`.** Every route (`--at`, `--confidence`, `--motion`, `--summary` and the table) reports the choices that set it apart from the file with the defaults, such as `lineshape`, `nucleus` and `given`.
- **`vlab seq-gen`** refuses options that the chosen `--kind` does not use, an MP2RAGE flip angle above 10 degrees, and an echo, inversion or repetition time that does not fit or is not on the 10 us raster. Times run from the middle of a pulse to the middle of a pulse or readout.
- **`vlab qsm`** and **`vlab cluster`** refuse unknown or unused fields in their JSON. `vlab trajectory` takes `--field` and `--nucleus` only together with `--sequence`.

### Conventions of `vlab pdg` and `vlab compartment`

- **T2′ during a pulse.** `vlab pdg` cuts a long pulse into parts, so that spins dephase while it plays, and keeps trains whole. `line_error` is the error in M/M0 that remains for the pulses as they were played. `vlab compartment` cuts weak pulses too, and follows the T2′ line frequency by frequency when a strong one would otherwise be off by more than 0.5%.
- **Longitudinal magnetisation** is the mean over the voxel, including what pulses stored along B0 with a phase that varies over it.
- **State cap.** When pruned states could still hold more than 1% of M0 at a readout, `within_tolerance` is false and a steady-state run stops early, since more cycles do not bring them back.
- **Fast exchange** between pools that diffuse differently is refused above 262,144 steps under the gradients. Merge such pools into one.

### RF derivatives in the PDG

`vlab.ffi.pdg_rf_vjp` returns the complex signal and the gradient of
`Re(sum(conj(weights) * signal))`. The two columns of the gradient give the
derivatives with respect to the amplitude multiplier and phase increment
in radians. Each RF block gets a separate row even if it reuses an RF event.

```python
from pathlib import Path
import vlab

text = Path("tests/seq/cycle_alias.seq").read_text()
signal, gradient = vlab.ffi.pdg_rf_vjp(
    text, [[1.0, 0.0]], [1.0 + 0.0j], cycles=3, t1_s=1.0, t2_s=0.08
)
```

The example measures the real part of the final readout. A weight of `1j`
selects the imaginary part. The receiver reference stays fixed at the phase
from the input file. Controls apply to the pulses after any hardware correction
and repeat every cycle. The number of T2′ subdivisions and the reported
`line_error` refer to the nominal waveform. Check the final design with the
actual RF waveform when changing pulse amplitudes.

The CLI accepts `vlab pdg FILE --cycles 3 --rf-vjp request.json`. For the
example, use `{"controls":[[1,0]],"weights":[[1,0]]}` and add
`--t1-ms 1000 --t2-ms 80`. Each tissue has an `rf_vjp` array. The same
dictionary works as `vlab.pdg(..., rf_vjp=request)`. In Rust use
`pdg::Prepared::rf_vjp` for repeated evaluations with the same sequence.

The derivative solver accepts non-selective pulses and one slice axis, with
water alone or a second pool with Lorentzian or Super-Lorentzian absorption.
For automatic equilibrium, omit `--cycles` in the CLI or set `cycles=0` in
the FFI. The FFI defaults to one cycle. The solver checks the derivative
as well as the signal for convergence. A fixed `slice_samples` still requires
agreement with a finer grid.

### Timing, gradient moments and design

```python
import numpy as np

nrf, nread, layout = vlab.ffi.pdg_layout(text)
rf = np.tile([1.0, 0.0], (nrf, 1))
delta = np.zeros((len(layout), 4))
signal, drf, dfree = vlab.ffi.pdg_vjp(
    text, rf, np.ones(nread), delta, cycles=3, t1_s=1.0, t2_s=0.08
)
```

Each row of `layout` gives the zero-based block index, absolute start in
seconds, duration in seconds and three gradient moments in cycles/m.
RF edges, readout centres and block boundaries split the free intervals.
Each row of `delta` adds seconds and three moments to one interval. The
nominal waveform stretches at constant area. The added moment comes from
a uniform gradient. The total duration must remain positive. The receiver,
reference trajectory, integrated eddy-current phase and waveforms during RF
stay fixed. At the cusp of the T2′ envelope the solver uses the symmetric
derivative. These continuous controls have no raster or hardware constraints.

For repeated evaluations use `with vlab.ffi.PdgPreparedHandle(text) as h`.
Call `h.vjp(rf, weights, **settings)` for RF alone or
`h.joint_vjp(rf, weights, delta, **settings)` for both sets of controls.
The handle reuses the parsed sequence. Keep it open until each call returns.

Use `pdg::Prepared::vjp` in Rust. In the CLI, `"free":[]` requests all the
interval derivatives at the nominal settings. A nonempty array must have
one row per interval. The response includes `intervals` and `rf_blocks`
and a `free_vjp` per tissue. Supply either `weights` per readout or
`image_weights` per image. Each pair is a real and imaginary component.

The full graph retains paths at signal nulls. For long trains, explicitly set
`--prune-tol` or `prune_tol` to a positive value. In Rust also set
`prune_vjp: true`. The derivative then holds the retained paths fixed.
`pruned_bound` bounds discarded signal only. Check the result at a smaller
threshold. At equilibrium the pruned solver stores one cycle and solves
the adjoint fixed point. Exceeding the state or memory budget returns an error.

A request for a FLAIR sequence, for example, maximises the difference
between the real image signals in GM and WM. Coefficients in `contrast` apply
to the named tissues including their M0. The score is the mean across field
settings. Variables use zero-based pulse indices for `scale` and `phase_rad`
and interval indices for `seconds`, `kx`, `ky` and `kz`. Each has a lower and
upper bound. `design.controls` and `design.free` can seed another run.
Check `design.converged` and the warnings for each tissue.

```sh
vlab pdg flair.seq --cycles 1 --tissue GM,WM --prune-tol 1e-8 --rf-vjp request.json
```

With PyTorch installed, `vlab.torch_pdg.projection` and `vlab.torch_pdg.signal` accept CPU or Apple MPS tensors for controls, weights and interval deltas, and support both first- and second-order autograd (`create_graph=True`, `torch_pdg.hvp`, and Hessians). The field settings and tissue parameters are constants.

```python
import torch
from vlab.torch_pdg import projection

p = torch.tensor(rf, requires_grad=True)
w = torch.ones(nread, dtype=torch.complex128)
d = torch.tensor(delta, requires_grad=True)
score = projection(text, p, w, d, cycles=3, t1_s=1.0, t2_s=0.08)
(-score).backward()
```

### Complex readouts in PyTorch

`vlab.torch_pdg.signal` returns the complex128 readout vector. PyTorch can
differentiate any real loss built from this vector with respect to the RF
controls and interval deltas. The graph survives closing the prepared
sequence. Use `retain_graph=True` to differentiate several losses on one run.

```python
from pathlib import Path
import torch
from vlab.ffi import PdgPreparedHandle, pdg_layout
from vlab.torch_pdg import signal

text = Path("tests/seq/cycle_alias.seq").read_text()
nrf, nread, layout = pdg_layout(text)
rf = torch.tensor([[1., 0.]] * nrf, dtype=torch.float64, requires_grad=True)
dt = torch.zeros((len(layout), 4), dtype=torch.float64, requires_grad=True)
with PdgPreparedHandle(text) as sequence:
    y = signal(sequence, rf, dt, cycles=1, t1_s=1., t2_s=0.08)
target = torch.full((nread,), 0.5 + 0.1j, dtype=torch.complex128)
loss = (y - target).abs().square().mean()
loss.backward()
```

This interface accepts non-selective pulses and a fixed cycle count. It
provides first derivatives on CPU. For automatic equilibrium or one slice
axis use `projection`. In Rust, `Prepared::linearize` returns the signal and
a reusable `Pullback`. Call `backward` with one complex weight per readout.

`r2_prime_gauss_per_s` adds Gaussian frequency spread with standard deviation
in rad/s. In the CLI use `--r2-prime-gauss-per-s`. This is independent of
the Lorentzian rate set by T2 and T2*. The fast mode applies both envelopes
to the signed dephasing time. If the spread affects excitation, pass
`resolve_gaussian=True` to `signal` or to the NumPy VJP, or use
`Prepared::linearize_gaussian`. This option follows the static Gaussian
offset through the entire RF waveform. It uses a separate graph per
frequency and supports the same sequences as `signal`. The grid is limited
to 513 frequencies. The graphs share a combined memory budget.

For long trains with pruning, the solver can keep a pulse whole if its
subdivisions would create too many pathways. Check `line_error` and the
warnings in the CLI. This estimate concerns the pulse response from
equilibrium. The numerical comparison
covers the complex loss, the Gaussian quadrature and the long-train limit.

### Conventions of `vlab grad` and `vlab optimize`

- **Region.** With `pulseq_file` the spins fill the same region as in `vlab signal`, including `VoxelSpan`, and each readout is taken where it passes the centre of k-space. `"object": "voxel"` keeps to one voxel, also when a slab is thicker. `voxel_mm` sets a size that the file leaves out.
- **Spins.** Files and sequences with gradients use 512 `spins` by default, and tissue with T2* below T2 uses 8 `t2star_points`. `warnings` says what a coarser choice leaves out.
- **Parallel transmit.** An exported pulse with a gradient gets a ramp before it and a ramp with a rewinding lobe after it, so the file has no jumps and the phase at the end of the pulse stays. A gradient above 40 mT/m or 200 T/m/s is refused.
- **`mode: image_bloch`** follows the image engine step by step and refuses what it has no derivative for: the lab frame, the Generalized Bloch line shape, exchanging pools per voxel, random walkers, metabolites, elastography, amplifier compression and pulse shapes per transmit channel. Diffusion, flow, concomitant and nonlinear fields and a gradient model do count.
- **Block durations** (`block_dt_s`) have no derivative together with a gradient model, because eddy currents outlast a block. The default controls then leave them out, and asking for them is refused.
- **`--check-grad`** in this mode compares every derivative with a difference of the image engine: RF scale and phase, block durations, gradient scale, pulse samples, and the maps of M0, B0 and B1. `grad_check.by_control` holds the error per kind, relative to the largest derivative of that kind.

### Conventions of `vlab mc-diffusion`

- **Voxel.** With `--bloch` the walkers lie spread over the voxel: `voxel_m` in the settings, or else the definition `VoxelSize` of the file. Crushers and spoilers dephase them as they do tissue. Without a voxel size, a file that leaves gradient moment between two pulses is refused.
- **Refocusing.** Without `--bloch` every walker follows one fully refocused echo. A declared refocusing pulse well below 180 degrees then gives an entry in `warnings`.
- **Surfaces.** `surface_relaxivity_m_s` acts on every wall encounter, also when the walker crosses. `surface_mt_rate_m_s` is the exchange with membrane macromolecules. It costs transverse magnetisation whatever their saturation, and in `--bloch` it pulls $M_z$ towards `1 - mt_saturation`.
- **Local fields.** The field of a periodic packing is the sum over the whole lattice. `lorentz_radius_m` cuts it off at a sharp radius instead.
- **Scattered magnetic spheres.** A composite substrate of spheres alone takes `sphere_chi_ppm`, one value for all of them. Give the places in `components`. With `periodic_box_m` (three equal sides) and `spawn_bounds_m`, whose lower corner places the box, the field is the sum over every periodic image; without a box the spheres lie in unbounded water. Overlapping spheres, cylinders, meshes, moving walls and `lorentz_radius_m` are refused. The time per step grows with the number of spheres: 80 add about 0.7 µs per step on one thread.
- **Spheres through a face.** A sphere of a composite substrate that sticks out of `periodic_box_m` comes back in at the opposite face. Cylinders and meshes do not, so keep those inside. The start region must fit in the box.
- **Diffusivity between the cells.** Leave out `extra_diffusivity_m2_s` to use the intracellular value. An explicit 0 means still water.
- **Meshes & flow.** A triangle mesh lies in unbounded water unless `periodic_box_m` is given for exact 3D periodic ray/segment splitting and periodic myelin dipole summation (27 nearest unit-cell images). Closed manifold meshes support separate `extra_diffusivity_m2_s` with detailed-balance wall crossing and direct import from ASCII/binary STL, OBJ, or ASCII/binary-LE PLY (`--mesh-file`, `--mesh-scale-m`, or `load_mesh_file`). Spatially/temporally varying `velocity_field` (`Uniform`, `PoiseuilleTube`, `Shear`, `Pulsatile`, `Grid3D`) advects walkers across all substrates. Built-in generators provide watertight undulating and branching axon meshes (`undulating_axon_mesh`, `branching_axon_mesh`).
- **Time step.** `dt_s` is the largest step. Fast oscillating gradients and long waveform samples are divided further. A step far larger than the cell is refused, with the largest step that works. Narrow passages between cylinders, spheres, or triangle-mesh features ask for shorter steps, or diffusion comes out too low; `warnings` then gives the step to use.

## 4. Runnable Examples

Run the standalone examples directly from the repository root:

```sh
uv run --locked python examples/python/01_quickstart_gre.py
uv run --locked python examples/python/02_microstructure_and_mrs.py
uv run --locked python examples/python/03_mre_and_autodiff.py
uv run --locked python examples/python/04_confidence.py
```

## 5. Tests

```sh
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo test --workspace --locked                       # or: cargo nextest run --workspace --locked
uv run --locked pytest -q                             # reference program, traps and Python interface
```

`.github/workflows/check.yml` runs the same steps on Linux.

> **Safety notice:** `vlab check` screens design limits during virtual development. A `not_rejected` result never clears a sequence for human scanning.
