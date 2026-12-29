"""Core MRI physics, safety, spectroscopy, CEST, ihMT, trajectory, and image wrappers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from ._cli import VlabError, VlabTimeoutError, find_binary, json_arg, run_json, unused


def version(*, timeout: float = 15.0) -> str:
    """Return the version string reported by the compiled `vlab` binary."""
    try:
        proc = subprocess.run(
            [str(find_binary()), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise VlabTimeoutError(f"vlab --version timed out after {timeout}s", "timeout") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise VlabError(f"failed to query vlab version: {exc}", "lab_error") from exc
    return proc.stdout.strip()


def _append_rf_chain(
    args: list[Any],
    *,
    rf_compression_ut: float | None = None,
    rf_am_pm_deg: float = 0.0,
    rf_grad_delay_us: float = 0.0,
    rf_droop_frac: float = 0.0,
    rf_droop_tau_ms: float = 10.0,
) -> None:
    if rf_compression_ut is not None:
        args += ["--rf-compression-ut", rf_compression_ut]
    else:
        unused("without rf_compression_ut", rf_am_pm_deg=(rf_am_pm_deg, 0.0))
    if rf_am_pm_deg != 0.0:
        args += ["--rf-am-pm-deg", rf_am_pm_deg]
    if rf_grad_delay_us != 0.0:
        args += ["--rf-grad-delay-us", rf_grad_delay_us]
    if rf_droop_frac != 0.0:
        args += ["--rf-droop-frac", rf_droop_frac, "--rf-droop-tau-ms", rf_droop_tau_ms]
    else:
        unused("without rf_droop_frac", rf_droop_tau_ms=(rf_droop_tau_ms, 10.0))


def check(
    seq_file: str | Path,
    *,
    field: float = 7.0,
    coil: str | Path | None = None,
    pns: str | Path | None = None,
    vops: str | Path | None = None,
    volts_per_hz: float | None = None,
    concomitant: bool = False,
    concomitant_alpha: float = 0.5,
    concomitant_z0_mm: str | None = None,
    gradient_model: str | Path | None = None,
    field_model: str | Path | None = None,
    cardiac_pns: bool = False,
    bioheat_duration_min: float | None = None,
    acoustic: bool = False,
    grad_amp: dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Run design safety screening (`vlab check`) on a Pulseq `.seq` file."""
    args: list[Any] = ["check", Path(seq_file), "--field", field]
    if coil is not None:
        args += ["--coil", Path(coil)]
    if pns is not None:
        args += ["--pns", Path(pns)]
    if vops is not None:
        args += ["--vops", Path(vops)]
        if volts_per_hz is not None:
            args += ["--volts-per-hz", volts_per_hz]
    elif volts_per_hz is not None:
        raise ValueError("volts_per_hz requires vops to be set")
    if concomitant:
        args += ["--concomitant", "--concomitant-alpha", concomitant_alpha]
        if concomitant_z0_mm is not None:
            args += ["--concomitant-z0-mm", concomitant_z0_mm]
    else:
        unused(
            "without concomitant=True",
            concomitant_alpha=(concomitant_alpha, 0.5),
            concomitant_z0_mm=(concomitant_z0_mm, None),
        )
    if gradient_model is not None:
        args += ["--gradient-model", Path(gradient_model)]
    if field_model is not None:
        args += ["--field-model", Path(field_model)]
    if cardiac_pns:
        args.append("--cardiac-pns")
    if bioheat_duration_min is not None:
        args += ["--bioheat-duration-min", bioheat_duration_min]
    if acoustic:
        args.append("--acoustic")
    if grad_amp is not None:
        with json_arg(grad_amp) as amp_path:
            return run_json([*args, "--grad-amp", amp_path])
    return run_json(args)


def pulse(
    name: str | None = None,
    *,
    file: str | Path | None = None,
    index: int = 0,
    start: str = "z",
    tissue: str = "GM",
    input_csv: str | Path | None = None,
    one_pool: bool = False,
    peak_ut: float | None = None,
    b1: str | float = "0.2:1.4:0.1",
    b0: str | float = "-500:500:100",
    lineshape: str = "lorentz",
    t2b_us: float | None = None,
    bound_offset_ppm: float | None = None,
    field: float = 7.0,
    nucleus: str = "h1",
) -> dict[str, Any]:
    """Evaluate a named or file-backed RF pulse (`vlab pulse`)."""
    if name is not None and file is not None:
        raise ValueError("provide either `name` or `file` in vlab.pulse, not both")
    args: list[Any] = [
        "pulse",
        "--start",
        start,
        "--tissue",
        tissue,
        "--b1",
        b1,
        "--b0",
        b0,
        "--lineshape",
        lineshape,
        "--field",
        field,
        "--nucleus",
        nucleus,
    ]
    if name is not None:
        args.append(name)
    if file is not None:
        args += ["--file", Path(file), "--index", index]
    else:
        unused("without file", index=(index, 0))
    if input_csv is not None:
        args += ["--input", Path(input_csv)]
    if one_pool:
        args.append("--one-pool")
    if peak_ut is not None:
        args += ["--peak-ut", peak_ut]
    if t2b_us is not None:
        args += ["--t2b-us", t2b_us]
    if bound_offset_ppm is not None:
        args += ["--bound-offset-ppm", bound_offset_ppm]
    return run_json(args)


def confidence(study: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Assess aligned endpoints or paired differences in one batch, with optional calibration."""
    with json_arg(study) as path:
        return run_json(["confidence", path])["confidence"]


def signal(
    seq_file: str | Path,
    *,
    tissues: list[str] | None = None,
    input_csv: str | Path | None = None,
    confidence: bool = False,
    bayes: dict[str, Any] | str | Path | None = None,
    confidence_inputs: list[str | Path] | None = None,
    fractions: list[float] | None = None,
    one_pool: bool = False,
    lineshape: str | None = None,
    t2b_us: float | None = None,
    b1: str | float = "1",
    b0: str | float = "0",
    cycles: int | None = None,
    spins: int | None = None,
    refine: bool = False,
    field: float = 7.0,
    lab_frame: bool = False,
    gradient_model: str | Path | None = None,
    motion: dict[str, Any] | str | Path | None = None,
    concomitant: bool = False,
    at: str | None = None,
    rf_compression_ut: float | None = None,
    rf_am_pm_deg: float = 0.0,
    rf_grad_delay_us: float = 0.0,
    rf_droop_frac: float = 0.0,
    rf_droop_tau_ms: float = 10.0,
    metal: bool = False,
) -> dict[str, Any]:
    """Simulate isochromat Bloch / two-pool MT readout signals (`vlab signal`)."""
    if concomitant and at is None:
        raise ValueError("concomitant=True requires `at` (e.g. at='0,0,50') in vlab.signal")
    args: list[Any] = ["signal", Path(seq_file), "--b1", b1, "--b0", b0, "--field", field]
    if confidence or confidence_inputs or fractions or bayes is not None:
        args.append("--confidence")
    for path in confidence_inputs or []:
        args += ["--confidence-input", Path(path)]
    if fractions:
        args += ["--fractions", ",".join(map(str, fractions))]
    if input_csv is not None:
        args += ["--input", Path(input_csv)]
    if tissues:
        args += ["--tissue", ",".join(tissues)]
    if one_pool:
        args.append("--one-pool")
    if lineshape is not None:
        args += ["--lineshape", lineshape]
    if t2b_us is not None:
        args += ["--t2b-us", t2b_us]
    if cycles is not None:
        args += ["--cycles", cycles]
    if spins is not None:
        args += ["--spins", spins]
    if refine:
        args.append("--refine")
    if lab_frame:
        args.append("--lab-frame")
    if gradient_model is not None:
        args += ["--gradient-model", Path(gradient_model)]
    if at is not None:
        args += ["--at", at]
    if concomitant:
        args.append("--concomitant")
    if metal:
        args.append("--metal")
    _append_rf_chain(
        args,
        rf_compression_ut=rf_compression_ut,
        rf_am_pm_deg=rf_am_pm_deg,
        rf_grad_delay_us=rf_grad_delay_us,
        rf_droop_frac=rf_droop_frac,
        rf_droop_tau_ms=rf_droop_tau_ms,
    )
    from contextlib import ExitStack

    with ExitStack() as stack:
        if bayes is not None:
            args += ["--bayes", stack.enter_context(json_arg(bayes))]
        if motion is not None:
            args += ["--motion", stack.enter_context(json_arg(motion))]
        return run_json(args)


def pdg(
    seq_file: str | Path,
    *,
    t1_ms: float | None = None,
    t2_ms: float | None = None,
    t2star_ms: float | None = None,
    tissues: list[str] | None = None,
    one_pool: bool = False,
    lineshape: str | None = None,
    t2b_us: float | None = None,
    b1: str | float = "1",
    b0: str | float = "0",
    cycles: int | None = None,
    diffusion_um2_ms: float = 0.0,
    r2_prime_gauss_per_s: float = 0.0,
    field: float = 7.0,
    slice_samples: int | None = None,
    raw: bool = False,
    prune_tol: float | None = None,
    rf_vjp: dict[str, Any] | str | Path | None = None,
    record_all_cycles: bool = False,
    rf_compression_ut: float | None = None,
    rf_am_pm_deg: float = 0.0,
    rf_grad_delay_us: float = 0.0,
    rf_droop_frac: float = 0.0,
    rf_droop_tau_ms: float = 10.0,
    metal: bool = False,
) -> dict[str, Any]:
    """Run Phase Distribution Graph (PDG) simulation (`vlab pdg`) on a Pulseq `.seq` file."""
    if (t1_ms is None) != (t2_ms is None):
        raise ValueError("t1_ms and t2_ms must both be provided together in vlab.pdg")
    if t2star_ms is not None and t1_ms is None:
        raise ValueError("t2star_ms requires both t1_ms and t2_ms in vlab.pdg")
    args: list[Any] = [
        "pdg",
        Path(seq_file),
        "--b1",
        b1,
        "--b0",
        b0,
        "--diffusion-um2-ms",
        diffusion_um2_ms,
        "--field",
        field,
    ]
    if t1_ms is not None and t2_ms is not None:
        args += ["--t1-ms", t1_ms, "--t2-ms", t2_ms]
        if t2star_ms is not None:
            args += ["--t2star-ms", t2star_ms]
        unused("next to t1_ms and t2_ms", tissues=(tissues, None))
    elif tissues:
        args += ["--tissue", ",".join(tissues)]
    if one_pool:
        args.append("--one-pool")
    if lineshape is not None:
        args += ["--lineshape", lineshape]
    if t2b_us is not None:
        args += ["--t2b-us", t2b_us]
    if cycles is not None:
        args += ["--cycles", cycles]
    if slice_samples is not None:
        args += ["--slice-samples", slice_samples]
    if r2_prime_gauss_per_s:
        args += ["--r2-prime-gauss-per-s", r2_prime_gauss_per_s]
    if prune_tol is not None:
        args += ["--prune-tol", prune_tol]
    if raw:
        args.append("--raw")
    if record_all_cycles:
        args.append("--record-all-cycles")
    if metal:
        args.append("--metal")
    _append_rf_chain(
        args,
        rf_compression_ut=rf_compression_ut,
        rf_am_pm_deg=rf_am_pm_deg,
        rf_grad_delay_us=rf_grad_delay_us,
        rf_droop_frac=rf_droop_frac,
        rf_droop_tau_ms=rf_droop_tau_ms,
    )
    if rf_vjp is not None:
        with json_arg(rf_vjp) as spec:
            return run_json([*args, "--rf-vjp", spec])
    return run_json(args)


def compartment(
    seq_file: str | Path,
    *,
    preset: str | None = None,
    model: dict[str, Any] | str | Path | None = None,
    lineshape: str | None = None,
    b1: str | float = "1",
    b0: str | float = "0",
    cycles: int | None = None,
    field: float = 7.0,
    ph: float | None = None,
    temperature_c: float | None = None,
    rf_compression_ut: float | None = None,
    rf_am_pm_deg: float = 0.0,
    rf_grad_delay_us: float = 0.0,
    rf_droop_frac: float = 0.0,
    rf_droop_tau_ms: float = 10.0,
) -> dict[str, Any]:
    """Run multi-compartment Bloch-Torrey-McConnell simulation (`vlab compartment`)."""
    args: list[Any] = ["compartment", Path(seq_file), "--b1", b1, "--b0", b0, "--field", field]
    if preset is not None:
        args += ["--preset", preset]
    if lineshape is not None:
        args += ["--lineshape", lineshape]
    if cycles is not None:
        args += ["--cycles", cycles]
    if ph is not None:
        args += ["--ph", ph]
    if temperature_c is not None:
        args += ["--temperature-c", temperature_c]
    _append_rf_chain(
        args,
        rf_compression_ut=rf_compression_ut,
        rf_am_pm_deg=rf_am_pm_deg,
        rf_grad_delay_us=rf_grad_delay_us,
        rf_droop_frac=rf_droop_frac,
        rf_droop_tau_ms=rf_droop_tau_ms,
    )
    if model is not None:
        with json_arg(model) as model_path:
            return run_json([*args, "--model", model_path])
    return run_json(args)


def cest(
    seq_file: str | Path,
    pools: dict[str, Any] | str | Path,
    *,
    b1: str | float = "1",
    b0: str | float = "0",
    allow_uncertain: bool = False,
    metal: bool = False,
) -> dict[str, Any]:
    """Run Bloch-McConnell CEST Z-spectrum simulation (`vlab cest`)."""
    with json_arg(pools) as pools_path:
        args: list[Any] = ["cest", Path(seq_file), "--pools", pools_path, "--b1", b1, "--b0", b0]
        if allow_uncertain:
            args.append("--allow-uncertain")
        if metal:
            args.append("--metal")
        return run_json(args)


def ihmt(
    spec: dict[str, Any] | list[dict[str, Any]] | str | Path,
    *,
    seq: str | Path | None = None,
    field: float = 7.0,
    spgr_echoes: bool = False,
    after: list[int] | None = None,
) -> dict[str, Any]:
    """Run inhomogeneous MT dipolar-order simulation (`vlab ihmt`)."""
    if spgr_echoes and seq is not None:
        raise ValueError("spgr_echoes=True conflicts with `seq` in vlab.ihmt")
    if after is not None and not spgr_echoes:
        raise ValueError("`after` requires spgr_echoes=True in vlab.ihmt")
    with json_arg(spec) as spec_path:
        args: list[Any] = ["ihmt", spec_path]
        if spgr_echoes:
            args.append("--spgr-echoes")
            if after:
                args += ["--after", ",".join(map(str, after))]
        elif seq is not None:
            args += ["--seq", Path(seq), "--field", field]
        if seq is None:
            unused("without seq", field=(field, 7.0))
        return run_json(args)


def trajectory(
    spec: dict[str, Any] | str | Path,
    *,
    sequence: str | Path | None = None,
    input_csv: str | Path | None = None,
    metal: bool = False,
    gradient_model: str | Path | None = None,
    field_model: str | Path | None = None,
    concomitant: bool = False,
    concomitant_alpha: float = 0.5,
    field: float = 7.0,
    nucleus: str = "h1",
) -> dict[str, Any]:
    """Run 3D non-Cartesian trajectory encoding (`vlab trajectory`)."""
    if (gradient_model is not None or concomitant) and sequence is None:
        raise ValueError("gradient_model and concomitant require `sequence` in vlab.trajectory")
    if sequence is None:
        unused("without sequence", field=(field, 7.0), nucleus=(nucleus, "h1"))
    if not concomitant:
        unused("without concomitant=True", concomitant_alpha=(concomitant_alpha, 0.5))
    with json_arg(spec) as spec_path:
        args: list[Any] = ["trajectory", spec_path]
        if sequence is not None:
            args += ["--sequence", Path(sequence), "--field", field, "--nucleus", nucleus]
        if input_csv is not None:
            args += ["--input", Path(input_csv)]
        if metal:
            args.append("--metal")
        if gradient_model is not None:
            args += ["--gradient-model", Path(gradient_model)]
        if field_model is not None:
            args += ["--field-model", Path(field_model)]
        if concomitant:
            args += ["--concomitant", "--concomitant-alpha", concomitant_alpha]
        return run_json(args)


def acquisition(
    seq_file: str | Path,
    *,
    gradients: str | Path | None = None,
    field_model: str | Path | None = None,
    at: str | None = None,
    field: float = 7.0,
) -> dict[str, Any]:
    """Extract readout layout, k-space trajectory, b-matrices, and pTx shims (`vlab acquisition`)."""
    if (field_model is None) != (at is None):
        raise ValueError("field_model and `at` must both be provided together in vlab.acquisition")
    args: list[Any] = ["acquisition", Path(seq_file), "--field", field]
    if gradients is not None:
        args += ["--gradients", Path(gradients)]
    if field_model is not None and at is not None:
        args += ["--field-model", Path(field_model), "--at", at]
    return run_json(args)


def image(
    seq_file: str | Path | None = None,
    *,
    ismrmrd_in: str | Path | None = None,
    phantom: str = "brain",
    phantom_file: dict[str, Any] | str | Path | None = None,
    size: str | None = None,
    recon: str | None = None,
    one_pool: bool = False,
    lineshape: str | None = None,
    t2b_us: float | None = None,
    metal: bool = False,
    coils: int | None = None,
    tx_coils: int | None = None,
    field: float = 7.0,
    lab_frame: bool = False,
    motion: dict[str, Any] | str | Path | None = None,
    mre_spec: dict[str, Any] | str | Path | None = None,
    realism: dict[str, Any] | str | Path | None = None,
    cest_preset: str | None = None,
    slc: int | None = None,
    eco: int | None = None,
    set_idx: int | None = None,
    rep: int | None = None,
    include_nav: bool = False,
    include_noise: bool = False,
    apodization: str | None = None,
    partial_fourier: str | None = None,
    tv_lambda: float = 0.0,
    crop_readout_os: int = 1,
    rf_compression_ut: float | None = None,
    rf_am_pm_deg: float = 0.0,
    rf_grad_delay_us: float = 0.0,
    rf_droop_frac: float = 0.0,
    rf_droop_tau_ms: float = 10.0,
    mc_repeats: int | None = None,
    complex_image: bool = False,
    no_kspace: bool = False,
    ismrmrd_out: str | Path | None = None,
    nifti_out: str | Path | None = None,
    bart_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run 2D/3D spatially encoded image simulation and reconstruction (`vlab image`),
    or directly load & reconstruct an HDF5 ISMRMRD `.h5` / `.mrd` raw-data file (`ismrmrd_in`)."""
    from contextlib import ExitStack

    if (seq_file is None) == (ismrmrd_in is None):
        raise ValueError("provide either `seq_file` or `ismrmrd_in` in vlab.image, not both")
    args: list[Any] = ["image", "--field", field]
    if mc_repeats is not None:
        args += ["--mc-repeats", mc_repeats]
    if complex_image:
        args.append("--complex-image")
    if no_kspace:
        args.append("--no-kspace")
    if seq_file is not None:
        args.insert(1, Path(seq_file))
    if phantom_file is None:
        args += ["--phantom", phantom]
    else:
        unused("next to phantom_file", phantom=(phantom, "brain"))
    if ismrmrd_in is not None:
        args += ["--ismrmrd-in", Path(ismrmrd_in)]
    if size is not None:
        args += ["--size", size]
    if recon is not None:
        args += ["--recon", recon]
    if one_pool:
        args.append("--one-pool")
    if lineshape is not None:
        args += ["--lineshape", lineshape]
    if t2b_us is not None:
        args += ["--t2b-us", t2b_us]
    if metal:
        args.append("--metal")
    if coils is not None:
        args += ["--coils", coils]
    if tx_coils is not None:
        args += ["--tx-coils", tx_coils]
    if lab_frame:
        args.append("--lab-frame")
    if cest_preset is not None:
        args += ["--cest-preset", cest_preset]
    if slc is not None:
        args += ["--slc", slc]
    if eco is not None:
        args += ["--eco", eco]
    if set_idx is not None:
        args += ["--set", set_idx]
    if rep is not None:
        args += ["--rep", rep]
    if include_nav:
        args.append("--include-nav")
    if include_noise:
        args.append("--include-noise")
    if apodization is not None:
        args += ["--apodization", apodization]
    if partial_fourier is not None:
        args += ["--partial-fourier", partial_fourier]
    if tv_lambda != 0.0:
        args += ["--tv-lambda", tv_lambda]
    if crop_readout_os != 1:
        args += ["--crop-readout-os", crop_readout_os]
    if ismrmrd_out is not None:
        args += ["--ismrmrd-out", Path(ismrmrd_out)]
    if nifti_out is not None:
        args += ["--nifti-out", Path(nifti_out)]
    if bart_out is not None:
        args += ["--bart-out", Path(bart_out)]
    _append_rf_chain(
        args,
        rf_compression_ut=rf_compression_ut,
        rf_am_pm_deg=rf_am_pm_deg,
        rf_grad_delay_us=rf_grad_delay_us,
        rf_droop_frac=rf_droop_frac,
        rf_droop_tau_ms=rf_droop_tau_ms,
    )
    with ExitStack() as stack:
        if phantom_file is not None:
            p_path = stack.enter_context(json_arg(phantom_file))
            args += ["--phantom-file", p_path]
        if motion is not None:
            m_path = stack.enter_context(json_arg(motion))
            args += ["--motion", m_path]
        if mre_spec is not None:
            mre_path = stack.enter_context(json_arg(mre_spec))
            args += ["--mre-spec", mre_path]
        if realism is not None:
            args += ["--realism", stack.enter_context(json_arg(realism))]
        return run_json(args)


def mc_diffusion(
    spec: dict[str, Any] | str | Path,
    *,
    seq_file: str | Path | None = None,
    mesh_file: str | Path | None = None,
    mesh_scale_m: float = 1.0,
    mc_repeats: int | None = None,
    walkers: int | None = None,
    dt_us: float | None = None,
    seed: int | None = None,
    bloch: bool = False,
    metal: bool = False,
    cycles: int | None = None,
    field: float = 7.0,
) -> dict[str, Any]:
    """Run 3D microstructural Monte-Carlo diffusion or Bloch-MC simulation (`vlab mc-diffusion`)."""
    if mesh_file is None:
        unused("without mesh_file", mesh_scale_m=(mesh_scale_m, 1.0))
    with json_arg(spec) as spec_path:
        args: list[Any] = ["mc-diffusion", spec_path, "--field", field]
        if seq_file is not None:
            args += ["--seq-file", Path(seq_file)]
        if mesh_file is not None:
            args += ["--mesh-file", Path(mesh_file), "--mesh-scale-m", mesh_scale_m]
        if mc_repeats is not None:
            args += ["--mc-repeats", mc_repeats]
        if walkers is not None:
            args += ["--walkers", walkers]
        if dt_us is not None:
            args += ["--dt-us", dt_us]
        if seed is not None:
            args += ["--seed", seed]
        if bloch:
            args.append("--bloch")
            if cycles is not None:
                args += ["--cycles", cycles]
        elif cycles is not None:
            raise ValueError("cycles requires bloch=True in vlab.mc_diffusion")
        if metal:
            args.append("--metal")
        return run_json(args)


def mrs(
    *,
    metabolite: str | None = "gaba",
    sequence: str = "pulse-acquire",
    field: float = 7.0,
    te_ms: float | None = None,
    samples: int = 256,
    bandwidth_hz: float = 4000.0,
    line_broadening_hz: float | None = None,
    t2_ms: float | None = None,
    no_t2: bool = False,
    seq_file: str | Path | None = None,
    voxel: str | None = None,
    quadrupolar_spec: dict[str, Any] | str | Path | None = None,
    liouville_spec: dict[str, Any] | str | Path | None = None,
    fit_spec: dict[str, Any] | str | Path | None = None,
    twod_spec: dict[str, Any] | str | Path | None = None,
    mrsi_spec: dict[str, Any] | str | Path | None = None,
    mrsi_image_spec: dict[str, Any] | str | Path | None = None,
    tr_ms: float | None = None,
    t1_ms: float | None = None,
    mm_baseline: bool = False,
    mm_scale: float = 0.15,
    gaussian_hz: float = 0.0,
    eddy_phase_rad: float = 0.0,
    eddy_tau_ms: float = 50.0,
) -> dict[str, Any]:
    """Run quantum density-matrix, Liouville IK-basis, quadrupolar, 2D, MRSI, or fitted MRS (`vlab mrs`)."""
    pulsed = {
        "sequence": (sequence, "pulse-acquire"),
        "te_ms": (te_ms, None),
        "samples": (samples, 256),
        "bandwidth_hz": (bandwidth_hz, 4000.0),
    }
    for flag, payload, allow_seq in [
        ("--quadrupolar-spec", quadrupolar_spec, True),
        ("--liouville-spec", liouville_spec, True),
        ("--fit-spec", fit_spec, False),
        ("--twod-spec", twod_spec, False),
        ("--mrsi-spec", mrsi_spec, False),
        ("--mrsi-image-spec", mrsi_image_spec, False),
    ]:
        if payload is not None:
            name = flag.removeprefix("--").replace("-", "_")
            specs = {"quadrupolar_spec": quadrupolar_spec, "liouville_spec": liouville_spec, "fit_spec": fit_spec,
                     "twod_spec": twod_spec, "mrsi_spec": mrsi_spec, "mrsi_image_spec": mrsi_image_spec}
            unused(
                f"next to {name}",
                **{other: (spec, None) for other, spec in specs.items() if other != name},
                **pulsed,
                metabolite=(metabolite, "gaba"),
                line_broadening_hz=(line_broadening_hz, None),
                t2_ms=(t2_ms, None),
                no_t2=(no_t2, False),
                tr_ms=(tr_ms, None),
                t1_ms=(t1_ms, None),
                mm_baseline=(mm_baseline, False),
                mm_scale=(mm_scale, 0.15),
                gaussian_hz=(gaussian_hz, 0.0),
                eddy_phase_rad=(eddy_phase_rad, 0.0),
                eddy_tau_ms=(eddy_tau_ms, 50.0),
            )
            if not allow_seq:
                unused(f"next to {name}", seq_file=(seq_file, None), voxel=(voxel, None))
            if seq_file is None:
                unused(f"next to {name} without seq_file", field=(field, 7.0))
            with json_arg(payload) as p:
                spec_args: list[Any] = ["mrs", flag, p]
                if allow_seq and seq_file is not None:
                    spec_args += ["--seq-file", Path(seq_file), "--field", field]
                if allow_seq and voxel is not None:
                    spec_args += ["--voxel", voxel]
                return run_json(spec_args)
    args: list[Any] = ["mrs", "--field", field]
    if metabolite is not None:
        args += ["--metabolite", metabolite]
    if seq_file is not None:
        args += ["--seq-file", Path(seq_file)]
        if voxel is not None:
            args += ["--voxel", voxel]
        unused("next to seq_file", **pulsed)
    else:
        unused("without seq_file", voxel=(voxel, None))
        args += [
            "--sequence",
            sequence,
            "--samples",
            samples,
            "--bandwidth-hz",
            bandwidth_hz,
        ]
        if te_ms is not None:
            args += ["--te-ms", te_ms]
    if line_broadening_hz is not None:
        args += ["--line-broadening-hz", line_broadening_hz]
    if t2_ms is not None:
        args += ["--t2-ms", t2_ms]
    if no_t2:
        args.append("--no-t2")
    if tr_ms is not None or t1_ms is not None:
        if tr_ms is None or t1_ms is None:
            raise ValueError("tr_ms and t1_ms must both be provided together in vlab.mrs")
        args += ["--tr-ms", tr_ms, "--t1-ms", t1_ms]
    if mm_baseline:
        args += ["--mm-baseline", "--mm-scale", mm_scale]
    else:
        unused("without mm_baseline=True", mm_scale=(mm_scale, 0.15))
    if gaussian_hz != 0.0:
        args += ["--gaussian-hz", gaussian_hz]
    if eddy_phase_rad != 0.0:
        args += ["--eddy-phase-rad", eddy_phase_rad, "--eddy-tau-ms", eddy_tau_ms]
    else:
        unused("without eddy_phase_rad", eddy_tau_ms=(eddy_tau_ms, 50.0))
    return run_json(args)


def fmri(
    seq_file: str | Path,
    spec: dict[str, Any] | str | Path,
    *,
    field: float = 7.0,
    one_pool: bool = False,
    metal: bool = False,
) -> dict[str, Any]:
    """Run 4D-fMRI (or continuous multi-slice spin-history 4D-fMRI) simulation (`vlab fmri`)."""
    with json_arg(spec) as spec_path:
        args: list[Any] = ["fmri", Path(seq_file), spec_path, "--field", field]
        if one_pool:
            args.append("--one-pool")
        if metal:
            args.append("--metal")
        return run_json(args)


def em_thermal(
    spec: dict[str, Any] | str | Path,
    *,
    mode: str = "fdtd",
    metal: bool = False,
) -> dict[str, Any]:
    """Run 3D Maxwell FDTD (`fdtd`, `fdtd-nonuniform`, `s-params`, `fdtd-10g-vops`) or Pennes bio-heat (`thermal`)."""
    with json_arg(spec) as spec_path:
        args: list[Any] = ["em-thermal", "--mode", mode, spec_path]
        if metal:
            args.append("--metal")
        return run_json(args)


def cluster(
    workers: list[str] | str | None = None,
    spec: dict[str, Any] | str | Path | None = None,
    *,
    ping: bool = False,
    mpi: bool = False,
    hpc: bool = False,
    rendezvous_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Coordinate a distributed job over TCP workers, Slurm/HPC SPMD, or native C `libmpi`."""
    args: list[Any] = ["cluster"]
    if ping:
        unused("next to ping=True", spec=(spec, None))
    if mpi or hpc:
        unused("over MPI or a cluster queue", workers=(workers, None))
    if not hpc:
        unused("without hpc=True", rendezvous_dir=(rendezvous_dir, None))
    if mpi:
        unused("next to mpi=True", hpc=(hpc, False))
        args.append("--mpi")
    elif hpc:
        args.append("--hpc")
        if rendezvous_dir is not None:
            args.extend(["--rendezvous-dir", str(rendezvous_dir)])
    elif workers is not None:
        worker_str = ",".join(workers) if isinstance(workers, list) else workers
        args.extend(["--workers", worker_str])
    if ping or spec is None:
        return run_json([*args, "--ping"])
    with json_arg(spec) as spec_path:
        return run_json([*args, spec_path])


def flow(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Compare measured flow cycles or compute complex phase contrast from sampled velocities."""
    with json_arg(spec) as path:
        return run_json(["flow", path])


def ensemble(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Run paired vlab scenarios. Always inspect screening_exit_code for check scenarios."""
    with json_arg(spec) as path:
        return run_json(["ensemble", path])


def seq_gen(
    kind: str,
    *,
    out: str | Path | None = None,
    tr_ms: float | None = None,
    te_ms: float | None = None,
    ti_ms: float | None = None,
    flip_deg: float | None = None,
    matrix: int = 16,
    fov_mm: float = 192.0,
    echo_train: int | None = None,
    no_rf_spoiling: bool = False,
    field: float | None = None,
) -> dict[str, Any]:
    """Generate a signed Pulseq 1.5.0 template sequence (`vlab seq-gen`).

    What is left out gets the default of the template. A value that the template does not use is
    refused.
    """
    args: list[Any] = ["seq-gen", "--kind", kind, "--matrix", matrix, "--fov-mm", fov_mm]
    for option, value in {
        "--tr-ms": tr_ms,
        "--te-ms": te_ms,
        "--ti-ms": ti_ms,
        "--flip-deg": flip_deg,
        "--echo-train": echo_train,
        "--field": field,
    }.items():
        if value is not None:
            args += [option, value]
    if no_rf_spoiling:
        args.append("--no-rf-spoiling")
    if out is not None:
        args += ["--out", Path(out)]
    return run_json(args)


def mrf(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Run MRF Bloch dictionary simulation, SVD compression, matching, and subspace recon (`vlab mrf`)."""
    with json_arg(spec) as path:
        return run_json(["mrf", path])


def qsm(spec: dict[str, Any] | str | Path, *, mode: str = "cg") -> dict[str, Any]:
    """Run multi-echo R2*/B0 fitting (`fit`), 3D QSM (`tkd`, `cg`), or homodyne SWI (`swi`) (`vlab qsm`)."""
    with json_arg(spec) as path:
        return run_json(["qsm", "--mode", mode, path])


def kinetics(spec: dict[str, Any] | str | Path, *, mode: str = "dce") -> dict[str, Any]:
    """Run DCE Tofts (`dce`, `dce-fit`), DSC perfusion (`dsc`), or hyperpolarized 13C (`hyperpol-c13`)."""
    with json_arg(spec) as path:
        return run_json(["kinetics", "--mode", mode, path])
