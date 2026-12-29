#!/usr/bin/env python3
"""Build a self-contained PEP 427 platform wheel for `vlab` bundling `vlab` + `libvlab`.

Usage:
    python3 scripts/build_wheel.py [--profile release] [--out-dir dist] [--version 0.1.0]

The resulting wheel installs with plain `pip install dist/vlab-*.whl` without needing Rust or
environment variables (`vlab._cli.find_binary()` and `vlab.ffi.find_library()` automatically
discover the bundled `vlab/_bin/vlab` executable and `libvlab.{dylib,so}` shared library).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import stat
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def platform_tag() -> str:
    raw = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    if sys.platform == "darwin":
        arch = platform.machine().lower()
        return f"macosx_14_0_{arch}"
    return raw


def record_entry(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def write_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, *, executable: bool = False) -> str:
    info = zipfile.ZipInfo(arcname)
    info.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(info, data)
    return record_entry(arcname, data)


def build_wheel(profile: str, out_dir: Path, version: str) -> Path:
    bin_path = ROOT / "target" / profile / ("vlab.exe" if sys.platform == "win32" else "vlab")
    ext = {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")
    prefix = "" if sys.platform == "win32" else "lib"
    lib_path = ROOT / "target" / profile / f"{prefix}vlab.{ext}"
    if not bin_path.exists():
        raise FileNotFoundError(
            f"Missing compiled binary {bin_path}. Build with `cargo build --release --locked` first."
        )

    tag = platform_tag()
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / f"vlab-{version}-py3-none-{tag}.whl"
    dist_info = f"vlab-{version}.dist-info"
    records: list[str] = []

    with zipfile.ZipFile(wheel_path, "w") as zf:
        pkg_dir = ROOT / "python" / "vlab"
        for src in sorted(pkg_dir.rglob("*.py")):
            rel = src.relative_to(ROOT / "python").as_posix()
            records.append(write_zip_bytes(zf, rel, src.read_bytes()))

        records.append(write_zip_bytes(zf, f"vlab/_bin/{bin_path.name}", bin_path.read_bytes(), executable=True))
        if lib_path.exists():
            records.append(
                write_zip_bytes(zf, f"vlab/_bin/{lib_path.name}", lib_path.read_bytes(), executable=True)
            )

        metadata = (
            "Metadata-Version: 2.1\n"
            "Name: vlab\n"
            f"Version: {version}\n"
            "Summary: Virtual MRI scanner, physics solvers, autodiff, and safety screening engine\n"
            "License: Apache-2.0\n"
            "Requires-Python: >=3.12\n"
            "Requires-Dist: numpy>=2\n"
        ).encode()
        records.append(write_zip_bytes(zf, f"{dist_info}/METADATA", metadata))

        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: vlab-build-wheel\n"
            "Root-Is-Purelib: false\n"
            f"Tag: py3-none-{tag}\n"
        ).encode()
        records.append(write_zip_bytes(zf, f"{dist_info}/WHEEL", wheel_meta))

        entry_points = b"[console_scripts]\nvlab-py = vlab._cli:find_binary\n"
        records.append(write_zip_bytes(zf, f"{dist_info}/entry_points.txt", entry_points))

        records.append(f"{dist_info}/RECORD,,")
        write_zip_bytes(zf, f"{dist_info}/RECORD", ("\n".join(records) + "\n").encode())

    return wheel_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="release", choices=("release", "quick", "debug"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    ap.add_argument("--version", default=os.environ.get("VLAB_VERSION", "0.1.0"))
    args = ap.parse_args()
    whl = build_wheel(args.profile, args.out_dir, args.version)
    size_mb = whl.stat().st_size / (1024 * 1024)
    print(f"Built {whl} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
