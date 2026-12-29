"""Electromagnetic coil and differentiable pulse/sequence optimisation wrappers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._cli import json_arg, run_json, unused


def biot_savart(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Evaluate 3D Biot-Savart magnetic fields and RF coil maps (`vlab biot-savart`)."""
    with json_arg(spec) as path:
        return run_json(["biot-savart", path])


def grad(
    spec: dict[str, Any] | str | Path,
    *,
    check_grad: bool = False,
    fd_eps: float | None = None,
    metal: bool = False,
) -> dict[str, Any]:
    """Compute exact reverse-mode adjoint gradients (`vlab grad`: pulse, sequence, ptx, or image_bloch)."""
    if not check_grad:
        unused("without check_grad=True", fd_eps=(fd_eps, None))
    with json_arg(spec) as path:
        args: list[Any] = ["grad", path]
        if check_grad:
            args.append("--check-grad")
            if fd_eps is not None:
                args += ["--fd-eps", fd_eps]
        if metal:
            args.append("--metal")
        return run_json(args)


def optimize(spec: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Run direct gradient-based RF pulse, sequence, pTx, or full Bloch image optimization (`vlab optimize`)."""
    with json_arg(spec) as path:
        return run_json(["optimize", path])
