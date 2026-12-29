"""Quickstart: safety screening, PDG (CLI + zero-copy FFI), and 2D GRE image simulation."""

import tempfile
from pathlib import Path

import numpy as np
import pypulseq as pp
import vlab


def build_tiny_2d_gre(path: Path, n: int = 16, fov_m: float = 0.20) -> Path:
    """Create a minimal 16x16 2D Cartesian GRE Pulseq 1.5 sequence."""
    sys = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    seq = pp.Sequence(sys)
    rf = pp.make_block_pulse(flip_angle=np.deg2rad(30.0), duration=200e-6, system=sys, use="excitation")
    dk = 1.0 / fov_m
    gx = pp.make_trapezoid("x", flat_area=n * dk, flat_time=0.64e-3, system=sys)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2.0, duration=0.4e-3, system=sys)
    adc = pp.make_adc(num_samples=n, duration=gx.flat_time, delay=gx.rise_time, system=sys)
    for line in range(n):
        ky_area = (line - n // 2) * dk
        gy_pre = pp.make_trapezoid("y", area=ky_area, duration=0.4e-3, system=sys)
        gy_rew = pp.make_trapezoid("y", area=-ky_area, duration=0.4e-3, system=sys)
        seq.add_block(rf)
        seq.add_block(gx_pre, gy_pre)
        seq.add_block(gx, adc)
        seq.add_block(gy_rew)
        seq.add_block(pp.make_delay(0.02))
    seq.set_definition("FOV", [fov_m, fov_m, 0.005])
    seq.set_definition("VoxelSize", [fov_m / n, fov_m / n, 0.005])
    seq.write(str(path))
    return path


def main() -> None:
    print(f"vlab version: {vlab.version()}")
    with tempfile.TemporaryDirectory() as tmp:
        seq_path = build_tiny_2d_gre(Path(tmp) / "gre16.seq")

        # 1. Design screening
        chk = vlab.check(seq_path, field=7.0)
        print("Safety verdict:", chk["report"]["verdict"])

        # 2. PDG via CLI and zero-copy native FFI on a single-cycle sequence
        sample_seq = Path(__file__).resolve().parents[2] / "tests/seq/cycle_alias.seq"
        pdg_cli = vlab.pdg(sample_seq, t1_ms=1000.0, t2_ms=80.0, cycles=20)
        sig_cli = complex(*pdg_cli["tissues"]["custom"]["signal"][0])
        trans_ffi, _ = vlab.ffi.pdg_seq(
            sample_seq.read_text(), field_t=7.0, t1_s=1.0, t2_s=0.08, t2star_s=0.08, cycles=20
        )
        print(f"PDG |Mxy|: CLI={abs(sig_cli):.6f}, FFI={abs(trans_ffi[0]):.6f}")

        # 3. Complete 2D image simulation + Cartesian FFT reconstruction
        img = vlab.image(seq_path, phantom="shepp-logan", size="16,16", recon="fft", one_pool=True)
        mag = np.asarray(img["result"]["magnitude"], dtype=float).reshape(16, 16)
        print(f"2D GRE reconstructed 16x16 image: max={mag.max():.4f}, mean={mag.mean():.4f}")


if __name__ == "__main__":
    main()
