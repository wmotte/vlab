"""Magnetic Resonance Elastography (MRE) CLI wrappers for `vlab mre`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._cli import json_arg, run_json, unused


def mre_meg(
    seq_file: str | Path,
    *,
    axis: str = "z",
    freq_hz: float = 60.0,
    refocus_ms: float | list[float] | None = None,
    from_ms: float | None = None,
    to_ms: float | None = None,
    nucleus: str = "1H",
    field: float = 7.0,
) -> dict[str, Any]:
    """Compute exact complex MEG motion-encoding efficiency xi (rad/m) (`vlab mre meg`)."""
    args: list[Any] = [
        "mre",
        "meg",
        Path(seq_file),
        "--axis",
        axis,
        "--freq-hz",
        freq_hz,
        "--nucleus",
        nucleus,
        "--field",
        field,
    ]
    if refocus_ms is not None:
        times = refocus_ms if isinstance(refocus_ms, list) else [refocus_ms]
        args += ["--refocus-ms", ",".join(map(str, times))]
    if from_ms is not None:
        args += ["--from-ms", from_ms]
    if to_ms is not None:
        args += ["--to-ms", to_ms]
    return run_json(args)


def mre_solve_2d(
    spec: dict[str, Any] | str | Path,
    *,
    motion_out: str | Path | None = None,
    polarization: str = "0,0,1",
    origin_mm: str = "0,0,0",
    slice_thickness_mm: float = 2.0,
    phase_rad: float = 0.0,
) -> dict[str, Any]:
    """Solve the heterogeneous 2D viscoelastic Helmholtz wave equation (`vlab mre solve2d`)."""
    if motion_out is None:
        unused(
            "without motion_out",
            polarization=(polarization, "0,0,1"),
            origin_mm=(origin_mm, "0,0,0"),
            slice_thickness_mm=(slice_thickness_mm, 2.0),
            phase_rad=(phase_rad, 0.0),
        )
    with json_arg(spec) as spec_path:
        args: list[Any] = ["mre", "solve2d", spec_path]
        if motion_out is not None:
            args += [
                "--motion-out",
                Path(motion_out),
                "--polarization",
                polarization,
                "--origin-mm",
                origin_mm,
                "--slice-thickness-mm",
                slice_thickness_mm,
                "--phase-rad",
                phase_rad,
            ]
        return run_json(args)


def mre_solve_3d(
    spec: dict[str, Any] | str | Path,
    *,
    motion_out: str | Path | None = None,
    origin_mm: str = "0,0,0",
    phase_rad: float = 0.0,
) -> dict[str, Any]:
    """Solve the 3D coupled viscoelastic anisotropic Navier wave equation (`vlab mre solve3d`)."""
    if motion_out is None:
        unused("without motion_out", origin_mm=(origin_mm, "0,0,0"), phase_rad=(phase_rad, 0.0))
    with json_arg(spec) as spec_path:
        args: list[Any] = ["mre", "solve3d", spec_path]
        if motion_out is not None:
            args += [
                "--motion-out",
                Path(motion_out),
                "--origin-mm",
                origin_mm,
                "--phase-rad",
                phase_rad,
            ]
        return run_json(args)


def mre_extract(
    phase_offset_images: list[list[list[float]]],
    offsets_rad: list[float],
    encoding_eff_rad_per_m: list[float],
    *,
    phase_sign: str = "image",
) -> dict[str, Any]:
    """Extract complex displacement wave field U(r) from multi-offset MRE images (`vlab mre extract`)."""
    payload = {
        "phase_offset_images": phase_offset_images,
        "offsets_rad": offsets_rad,
        "encoding_eff_rad_per_m": encoding_eff_rad_per_m,
    }
    with json_arg(payload) as path:
        return run_json(["mre", "extract", path, "--phase-sign", phase_sign])


def mre_invert(
    spec: dict[str, Any],
    wave_re_im: list[list[float]] | None = None,
    *,
    wave_xyz_re_im: list[list[list[float]]] | None = None,
    valid: list[bool] | None = None,
    labels: list[int] | None = None,
    curl_3d: bool = False,
) -> dict[str, Any]:
    """Run direct 2D/3D viscoelastic Helmholtz elastogram inversion (`vlab mre invert`)."""
    payload = {"spec": spec, "wave_re_im": wave_re_im, "wave_xyz_re_im": wave_xyz_re_im, "valid": valid,
               "labels": labels}
    with json_arg({k: v for k, v in payload.items() if v is not None}) as path:
        args: list[Any] = ["mre", "invert", path]
        if curl_3d:
            args.append("--curl-3d")
        return run_json(args)


def mre_regions(
    spec: dict[str, Any],
    wave_xyz_re_im: list[list[list[float]]],
    fractions: list[list[float]],
    *,
    places: list[bool] | None = None,
    valid: list[bool] | None = None,
) -> dict[str, Any]:
    """Estimate one modulus per region of known outline from the weak form (`vlab mre regions`)."""
    payload = {"spec": spec, "wave_xyz_re_im": wave_xyz_re_im, "fractions": fractions, "places": places, "valid": valid}
    with json_arg({k: v for k, v in payload.items() if v is not None}) as path:
        return run_json(["mre", "regions", path])


def mre_kmdev(
    specs: list[dict[str, Any]],
    waves_re_im: list[list[list[float]]],
    *,
    valid: list[bool] | None = None,
) -> dict[str, Any]:
    """Run multi-frequency k-MDEV shear-wave speed inversion (`vlab mre kmdev`)."""
    payload: dict[str, Any] = {"specs": specs, "waves_re_im": waves_re_im}
    if valid is not None:
        payload["valid"] = valid
    with json_arg(payload) as path:
        return run_json(["mre", "kmdev", path])


def mre_unwrap_2d(wrapped_rad: list[float], nx: int, ny: int) -> dict[str, Any]:
    """Run exact 2D DCT-II Poisson phase unwrapping (`vlab mre unwrap2d`)."""
    with json_arg({"nx": nx, "ny": ny, "wrapped_rad": wrapped_rad}) as path:
        return run_json(["mre", "unwrap2d", path])


def mre_fit(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Fit regional Kelvin-Voigt parameters using the 3D Navier forward solver."""
    with json_arg(spec) as path:
        return run_json(["mre", "fit", path])


def mre_quality(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Check phase, motion axes and displacement quality before inversion."""
    with json_arg(spec) as path:
        return run_json(["mre", "quality", path])
