"""2D viscoelastic MRE forward + Helmholtz inversion and autodiff RF pulse optimization."""

import cmath
import math

import vlab


def main() -> None:
    # 1. Heterogeneous 2D viscoelastic Helmholtz MRE forward + direct inversion
    nx, ny = 24, 24
    dx = dy = 2.0e-3
    freq_hz = 60.0
    rho = 1000.0
    g_bg = [3000.0, 500.0]
    g_inc = [6000.0, 1000.0]

    g_star = []
    boundary = []
    omega = 2.0 * math.pi * freq_hz
    k_bg = cmath.sqrt(rho * omega * omega / complex(*g_bg))
    for iy in range(ny):
        for ix in range(nx):
            r2 = (ix - nx / 2) ** 2 + (iy - ny / 2) ** 2
            g_star.append(g_inc if r2 <= 9.0 else g_bg)
            u = 20e-6 * cmath.exp(1j * k_bg * (ix * dx))
            boundary.append([u.real, u.imag])

    solved = vlab.mre_solve_2d({
        "nx": nx,
        "ny": ny,
        "voxel_m": [dx, dy],
        "freq_hz": freq_hz,
        "density_kg_m3": rho,
        "g_star_pa": g_star,
        "boundary_u_m": boundary,
    })
    elasto = vlab.mre_invert(
        {
            "dims": [nx, ny, 1],
            "voxel_m": [dx, dy, 5.0e-3],
            "freq_hz": freq_hz,
            "density_kg_m3": rho,
            "smooth_sigma_vox": 0.0,
            "laplacian_floor_rel": 0.01,
        },
        solved["wave"]["u_m"],
    )["elastogram"]
    bg_i = 5 * nx + 5
    inc_i = (ny // 2) * nx + (nx // 2)
    print(
        f"MRE inversion: bg G*=({elasto['storage_modulus_pa'][bg_i]:.1f}, {elasto['loss_modulus_pa'][bg_i]:.1f}) Pa, "
        f"inclusion G*=({elasto['storage_modulus_pa'][inc_i]:.1f}, {elasto['loss_modulus_pa'][inc_i]:.1f}) Pa"
    )

    # 2. Direct L-BFGS-B autodiff optimization of a 1-pool 90-deg excitation pulse
    opt = vlab.optimize({
        "mode": "pulse",
        "tissue": {"name": "water", "t1_ms": 1500.0, "t2_ms": 80.0},
        "one_pool": True,
        "dt_us": 100.0,
        "b1_ut": [[2.0, 0.0]] * 16,
        "b1_max_ut": 18.0,
        "points": [
            {"b1": 1.0, "b0_hz": 0.0, "target": {"kind": "state", "water": [0.0, 1.0, 0.0]}}
        ],
        "optimizer": {"method": "lbfgs-b", "max_iters": 25},
    })
    print(
        f"Autodiff pulse optimization: loss {opt['initial_loss']:.4f} -> {opt['final_loss']:.4f} "
        f"in {opt['iterations']} iterations"
    )


if __name__ == "__main__":
    main()
