"""Microstructure Monte-Carlo diffusion, 7T GABA MEGA-PRESS MRS, and Biot-Savart coil maps."""

import numpy as np
import vlab


def main() -> None:
    # 1. Restricted sphere PGSE diffusion via `vlab mc-diffusion`
    mc = vlab.mc_diffusion(
        {
            "substrate": {
                "kind": "sphere",
                "radius_m": 4.0e-6,
                "intra_diffusivity_m2_s": 2.0e-9,
                "extra_diffusivity_m2_s": 0.0,
                "permeability_m_s": 0.0,
            },
            "schedule": {
                "kind": "pgse",
                "g_t_m": [0.06, 0.0, 0.0],
                "delta_s": 5.0e-3,
                "big_delta_s": 20.0e-3,
            },
        },
        walkers=10_000,
        dt_us=50.0,
        seed=7,
    )
    print(f"MC sphere PGSE: b={mc['result']['b_s_m2'] * 1e-6:.1f} s/mm^2, |S|={mc['result']['magnitude']:.4f}")

    # 2. 7T GABA MEGA-PRESS J-difference editing via `vlab mrs`
    mrs_out = vlab.mrs(metabolite="gaba", sequence="mega-press-diff", te_ms=68.0, field=7.0, samples=256)
    diff_spec = np.asarray(mrs_out["diff_spectrum"], dtype=float)
    peak_diff = float(np.hypot(diff_spec[:, 0], diff_spec[:, 1]).max())
    print(f"7T GABA MEGA-PRESS diff peak magnitude: {peak_diff:.4f}")

    # 3. Zero-copy 3D Biot-Savart 8-channel loop array B1+ / B1- maps via `vlab.ffi`
    pts = np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.04, 0.02]], dtype=np.float64)
    b1p, b1m = vlab.ffi.biot_savart_loop_array(pts, channels=8)
    print(f"8-ch Biot-Savart at isocentre: |B1+|={np.abs(b1p[0]).mean() * 1e6:.3f} uT/A, |B1-|={np.abs(b1m[0]).mean() * 1e6:.3f} uT/A")


if __name__ == "__main__":
    main()
