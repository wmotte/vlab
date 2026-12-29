"""Subprocess JSON runner and binary discovery for the public `vlab` Python interface."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ._errors import (
    VlabError,
    VlabFfiError,
    VlabFileError,
    VlabRefusedError,
    VlabTimeoutError,
    VlabUnsettledError,
    VlabUsageError,
    unused,
    vlab_error,
)

__all__ = [
    "VlabError",
    "VlabFfiError",
    "VlabFileError",
    "VlabRefusedError",
    "VlabTimeoutError",
    "VlabUnsettledError",
    "VlabUsageError",
    "find_binary",
    "json_arg",
    "run_json",
    "unused",
    "vlab_error",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]


def find_binary() -> Path:
    """Locate the compiled `vlab` binary (`VLAB_BIN`, `VLAB`, `target/release`, `target/debug`, `PATH`)."""
    for env_key in ("VLAB_BIN", "VLAB"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser().resolve()
            if p.exists():
                return p
            raise FileNotFoundError(f"{env_key} points to missing binary: {p}")
    bundled = Path(__file__).resolve().parent / "_bin" / "vlab"
    if bundled.exists():
        return bundled
    for profile in ("release", "quick", "debug"):
        candidate = _REPO_ROOT / "target" / profile / "vlab"
        if candidate.exists():
            return candidate
    on_path = shutil.which("vlab")
    if on_path:
        return Path(on_path).resolve()
    raise FileNotFoundError(
        "Could not locate `vlab` binary. Build with `cargo build --release --locked` "
        "or set VLAB_BIN=/path/to/vlab."
    )


@contextlib.contextmanager
def json_arg(spec: dict[str, Any] | str | Path):
    """Yield a filesystem path for either a JSON file path or an in-memory dict."""
    if isinstance(spec, (str, Path)):
        yield Path(spec)
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "spec.json"
        path.write_text(json.dumps(spec, allow_nan=False))
        yield path


def run_json(args: list[str | Path | float | int], *, timeout: float = 900.0) -> dict[str, Any]:
    """Run `vlab <args...>` and return the parsed JSON dictionary."""
    cmd = [str(find_binary()), *(str(a) for a in args)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise VlabTimeoutError(f"vlab timed out after {timeout}s: {exc}", "timeout") from exc
    except OSError as exc:
        raise VlabError(f"failed to execute vlab: {exc}", "lab_error") from exc
    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        detail = (proc.stderr or proc.stdout).strip()
        raise VlabError(f"vlab did not return JSON ({detail or exc})", "lab_error") from exc
    if "error" in payload:
        err = payload["error"]
        raise vlab_error(err.get("message", "unknown error"), err.get("code", "usage"))
    # Check and ensembles containing checks use exit codes 2 (rejected) and 3 (not_assessed).
    if proc.returncode and not (len(args) > 0 and str(args[0]) in ("check", "ensemble") and proc.returncode in (2, 3)):
        raise VlabError(proc.stderr.strip() or f"vlab exited with code {proc.returncode}", "lab_error")
    return payload
