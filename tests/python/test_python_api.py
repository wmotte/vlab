"""End-to-end tests for the installable `vlab` Python interface, `vlab.ffi`, and examples."""

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vlab

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SEQ = ROOT / "tests/seq/cycle_alias.seq"


def test_python_api_wrappers_and_ffi_agree():
    assert "vlab" in vlab.version()
    assert vlab.find_binary().exists()
    assert vlab.find_library().exists()

    chk = vlab.check(SAMPLE_SEQ, field=7.0)
    assert chk["report"]["verdict"] in ("not_rejected", "rejected", "not_assessed")

    # PDG CLI vs zero-copy native FFI agreement
    pdg_cli = vlab.pdg(SAMPLE_SEQ, t1_ms=1000.0, t2_ms=80.0, cycles=15)
    sig_cli = complex(*pdg_cli["tissues"]["custom"]["signal"][0])
    trans_ffi, _ = vlab.ffi.pdg_seq(
        SAMPLE_SEQ.read_text(), field_t=7.0, t1_s=1.0, t2_s=0.08, t2star_s=0.08, cycles=15
    )
    assert abs(sig_cli - trans_ffi[0]) < 1e-10

    controls = [[0.83, 0.19]]
    spec = {"controls": controls, "weights": [[0.3, -0.5]]}
    row = vlab.pdg(SAMPLE_SEQ, t1_ms=1000, t2_ms=80, cycles=3, rf_vjp=spec)["tissues"]["custom"]
    signal, grad = vlab.ffi.pdg_rf_vjp(
        SAMPLE_SEQ.read_text(), controls, [0.3 - 0.5j], t1_s=1, t2_s=0.08, cycles=3, m0=0.7
    )
    np.testing.assert_allclose(signal, [0.7 * complex(*row["signal"][0])], atol=1e-12, rtol=0)
    np.testing.assert_allclose(grad, 0.7 * np.array(row["rf_vjp"]), atol=1e-12, rtol=0)
    with pytest.raises(RuntimeError, match="one control"):
        vlab.ffi.pdg_rf_vjp(SAMPLE_SEQ.read_text(), controls * 2, [1j])

    text = SAMPLE_SEQ.read_text()
    nrf, nread, layout = vlab.ffi.pdg_layout(text)
    assert (nrf, nread) == (1, 1) and layout.shape[1] == 6 and np.all(layout[:, 2] > 0)
    joint = vlab.pdg(SAMPLE_SEQ, t1_ms=1000, t2_ms=80, cycles=3, rf_vjp={**spec, "free": []})
    signal, rf, free = vlab.ffi.pdg_vjp(text, controls, [0.3 - 0.5j], t1_s=1, t2_s=0.08, cycles=3)
    result = joint["tissues"]["custom"]
    np.testing.assert_allclose(signal, [complex(*result["signal"][0])], atol=1e-12, rtol=0)
    np.testing.assert_allclose(rf, result["rf_vjp"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(free, result["free_vjp"], atol=1e-12, rtol=0)
    with vlab.ffi.PdgPreparedHandle(text) as handle:
        opts = {"t1_s": 1.0, "t2_s": 0.08, "cycles": 3}
        plain = handle.vjp(controls, [0.3 - 0.5j], **opts)
        joint = handle.joint_vjp(controls, [0.3 - 0.5j], np.zeros_like(free), **opts)
        for actual, expected in zip((*plain, *joint), (signal, rf, signal, rf, free), strict=True):
            np.testing.assert_array_equal(actual, expected)
    opts = {"t1_s": 1.0, "t2_s": 0.08, "cycles": 3, "r2_prime_gauss_per_s": 83.0}
    spread = vlab.pdg(
        SAMPLE_SEQ, t1_ms=1000, t2_ms=80, cycles=3, rf_vjp={**spec, "free": []},
        r2_prime_gauss_per_s=83.0,
    )
    assert spread["r2_prime_gauss_per_s"] == 83.0
    reference = vlab.ffi.pdg_vjp(text, controls, [0.3 - 0.5j], **opts)
    assert abs(reference[0][0] - signal[0]) > 1e-6
    np.testing.assert_array_equal(reference[2], spread["tissues"]["custom"]["free_vjp"])
    with vlab.ffi.PdgPreparedHandle(text) as handle:
        prepared = handle.joint_vjp(controls, [0.3 - 0.5j], np.zeros_like(free), **opts)
        for actual, expected in zip(prepared, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(RuntimeError, match="closed"):
        handle.joint_vjp(controls, [1j], np.zeros_like(free))
    with pytest.raises(RuntimeError, match="invalid PDG settings"):
        vlab.ffi.pdg_simulate(text, cycles=1, r2_prime_gauss_per_s=-1.0)
    with pytest.raises(ValueError, match="intervals"):
        vlab.ffi.pdg_vjp(text, controls, [1j], free=[[0, 0, 0]])
    with pytest.raises(RuntimeError):
        vlab.ffi.pdg_vjp(text, controls, [1j], free=np.ones((len(layout) + 1, 4)))

    # Biot-Savart native FFI
    pts = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0]], dtype=np.float64)
    b1p, b1m = vlab.ffi.biot_savart_loop_array(pts, channels=4)
    assert b1p.shape == (2, 4) and b1m.shape == (2, 4)
    assert np.all(np.isfinite(b1p)) and np.abs(b1p[0]).mean() > 0.0

    # MRE MEG CLI wrapper
    meg = vlab.mre_meg(SAMPLE_SEQ, axis="z", freq_hz=60.0)
    assert meg["axis"] == "z" and meg["freq_hz"] == 60.0

    # Clean VlabError on invalid arguments
    with pytest.raises(vlab.VlabError):
        vlab.pdg(SAMPLE_SEQ, t1_ms=-10.0, t2_ms=80.0)


def test_python_api_adversarial_validation_and_wrappers():
    # Negative cycles / slice_samples must raise ValueError instead of wrapping to usize::MAX
    with pytest.raises(ValueError, match="cycles"):
        vlab.ffi.pdg_seq(
            SAMPLE_SEQ.read_text(), field_t=7.0, t1_s=1.0, t2_s=0.08, t2star_s=0.08, cycles=-1
        )
    with pytest.raises(ValueError, match="slice_samples"):
        vlab.ffi.pdg_seq(
            SAMPLE_SEQ.read_text(),
            field_t=7.0,
            t1_s=1.0,
            t2_s=0.08,
            t2star_s=0.08,
            slice_samples=-4,
        )

    # vlab.signal concomitant=True requires `at`
    with pytest.raises(ValueError, match="at"):
        vlab.signal(SAMPLE_SEQ, concomitant=True)

    # vlab.pdg partial tissue parameters must raise ValueError instead of silently dropping
    with pytest.raises(ValueError, match="t1_ms"):
        vlab.pdg(SAMPLE_SEQ, t1_ms=1000.0)
    with pytest.raises(ValueError, match="t2star_ms"):
        vlab.pdg(SAMPLE_SEQ, t2star_ms=40.0)

    # vlab.check volts_per_hz without vops must raise ValueError
    with pytest.raises(ValueError, match="vops"):
        vlab.check(SAMPLE_SEQ, volts_per_hz=1.0)

    spec = {
        "substrate": {"kind": "free", "diffusivity_m2_s": 2e-9},
        "schedule": {"kind": "pgse", "g_t_m": [0.18, 0, 0], "delta_s": 0.003, "big_delta_s": 0.01},
    }
    mc = vlab.mc_diffusion(spec, walkers=64, dt_us=100, mc_repeats=4)["result"]["mc_uncertainty"]
    assert mc["repeats"] == 4 and mc["walkers_per_repeat"] == 64
    assert len(mc["signal"]["re"]["mean_ci95"]) == 2

    # vlab.mc_diffusion cycles without bloch=True must raise ValueError
    with pytest.raises(ValueError, match="bloch"):
        vlab.mc_diffusion({"kind": "free", "diffusivity_m2_s": 1e-9}, cycles=2)

    # vlab.mrs(seq_file=...) must not pass conflicting --sequence/--samples/--bandwidth-hz
    mrs_out = vlab.mrs(metabolite="naa", seq_file=SAMPLE_SEQ)
    assert "result" in mrs_out and len(mrs_out["result"]["fid"]) > 0

    # Super-Lorentz lineshape option in vlab.signal, vlab.image, and vlab.compartment
    evidence = {"source": "synthetic", "prior_mass": [1, 1], "credible_mass": 0.95,
                "observations": [{"endpoint": 0, "observed": -0.02, "sigma": 0.01}]}
    sig_lor = vlab.signal(SAMPLE_SEQ, tissues=["WM", "GM"], lineshape="lorentz", cycles=2,
                          fractions=[0.5, 1], bayes={"GM": evidence})
    assert sum(sig_lor["confidence"]["reports"][1]["bayes"]["posterior"]) == pytest.approx(1)
    assert len(sig_lor["confidence"]["reports"][1]["scenarios"]) == 2
    sig_sl = vlab.signal(SAMPLE_SEQ, tissues=["WM"], lineshape="super-lorentz", t2b_us=12.0, cycles=2)
    assert "WM" in sig_lor["tissues"] and "WM" in sig_sl["tissues"]
    with pytest.raises(vlab.VlabError):
        vlab.signal(SAMPLE_SEQ, tissues=["WM"], lineshape="super-lorentz", t2b_us=0.0, cycles=1)
    comp_sl = vlab.compartment(SAMPLE_SEQ, preset="gm_myelin", lineshape="super-lorentz", cycles=1)
    assert "total_signal" in comp_sl

    # vlab.pdg supports super-lorentz lineshape for 2-pool WM and still refuses invalid t2b_us
    pdg_sl = vlab.pdg(SAMPLE_SEQ, tissues=["WM"], lineshape="super-lorentz", cycles=1)
    assert "WM" in pdg_sl["tissues"]
    with pytest.raises(vlab.VlabError):
        vlab.pdg(SAMPLE_SEQ, tissues=["WM"], t2b_us=0.0, cycles=1)
    pdg_custom = vlab.pdg(SAMPLE_SEQ, tissues=["WM"], lineshape="lorentz", t2b_us=20.0, cycles=1)
    assert "WM" in pdg_custom["tissues"]


@pytest.mark.parametrize(
    "script",
    [
        "examples/python/01_quickstart_gre.py",
        "examples/python/02_microstructure_and_mrs.py",
        "examples/python/03_mre_and_autodiff.py",
    ],
)
def test_standalone_python_examples_run_cleanly(script):
    proc = subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"{script} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip()


def _pairs(values):
    return np.stack([np.real(values), np.imag(values)], -1).tolist()


def test_mre_chain_from_phase_to_stiffness():
    """Images of a known shear wave plus compression, to displacement and stiffness."""
    freq, rho, h, n = 60.0, 1000.0, 1.5e-3, 16
    k, xi = 420.0 - 60.0j, 2.0e4 * np.exp(0.7j)
    _, y, _ = (a.ravel() for a in np.meshgrid(*[h * np.arange(n)] * 3, indexing="ij"))
    shear, press = 4e-5 * np.exp(-1j * k * y), 4e-5 * np.exp(-1j * 120.0 * y)
    turns = 2 * np.pi * np.arange(8) / 8
    phase = np.array([np.real(xi * np.exp(1j * t) * shear) for t in turns])
    enc = [xi.real, xi.imag]
    for sign, name in ((-1, "image"), (1, "signal")):
        got = vlab.mre_extract([_pairs(m) for m in np.exp(1j * sign * phase)], turns.tolist(), enc, phase_sign=name)
        u = np.array(got["wave_re_im"]) @ [1, 1j]
        assert all(got["valid"])
        np.testing.assert_allclose(u, shear, atol=1e-6 * 4e-5)

    # On a grid the Laplacian of exp(-iky) is (2 cos(kh) - 2) / h^2, so this is the modulus it must give.
    modulus = -rho * (2 * np.pi * freq) ** 2 / ((2 * np.cos(k * h) - 2) / h**2)
    spec = {"dims": [n, n, n], "voxel_m": [h, h, h], "freq_hz": freq, "density_kg_m3": rho}
    out = vlab.mre_invert(spec, wave_xyz_re_im=np.stack([_pairs(shear), _pairs(press), _pairs(0 * y)], 1).tolist())["elastogram"]
    use = np.array(out["valid"])
    assert use.sum() > 100
    np.testing.assert_allclose(np.array(out["storage_modulus_pa"])[use], modulus.real, rtol=1e-6)
    np.testing.assert_allclose(np.array(out["loss_modulus_pa"])[use], modulus.imag, rtol=1e-6)


def test_an_unfinished_wave_is_not_written(tmp_path):
    n = 300  # too large for the direct solution that takes over after `max_iter` steps
    edge = np.zeros((n, n), complex)
    edge[:, 0] = 1e-9
    spec = {"nx": n, "ny": n, "voxel_m": [1e-3, 1e-3], "freq_hz": 60.0, "density_kg_m3": 1000.0,
            "g_star_pa": [[2000.0, 400.0]] * n**2, "boundary_u_m": _pairs(edge.ravel())}  # fmt: skip
    out = tmp_path / "wave.json"
    with pytest.raises(vlab.VlabError):
        vlab.mre_solve_2d(spec | {"max_iter": 3}, motion_out=out)
    assert not out.exists()
    small = 20
    keep = spec | {"nx": small, "ny": small, "g_star_pa": spec["g_star_pa"][: small**2],
                   "boundary_u_m": _pairs(edge[:small, :small].ravel())}  # fmt: skip
    vlab.mre_solve_2d(keep, motion_out=out)
    assert out.exists()


def test_package_exposes_all_cli_solvers():
    proc = subprocess.run(
        [sys.executable, "-c", "import vlab, vlab.ffi"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # New CLI wrappers: pulse, acquisition, trajectory, ihmt, cest validation
    listed = vlab.pulse("list")
    assert isinstance(listed, list) and any(p["name"] == "hs1-utrecht" for p in listed)
    with pytest.raises(ValueError, match="either"):
        vlab.pulse("list", file=SAMPLE_SEQ)

    acq = vlab.acquisition(SAMPLE_SEQ, field=7.0)
    assert "lines" in acq and len(acq["lines"]) > 0
    with pytest.raises(ValueError, match="field_model"):
        vlab.acquisition(SAMPLE_SEQ, at="0,0,0")

    with pytest.raises(ValueError, match="sequence"):
        vlab.trajectory({"points_m": [[0.0, 0.0, 0.0]]}, concomitant=True)
    with pytest.raises(ValueError, match="spgr_echoes"):
        vlab.ihmt({}, after=[1])
    with pytest.raises(ValueError, match="conflicts"):
        vlab.ihmt({}, seq=SAMPLE_SEQ, spgr_echoes=True)

    assert callable(vlab.cest)


def test_unified_physics_cli_wrappers_and_torch_pdg_hvp():
    # Generalized Bloch MT and ultra-low-field lab-frame Bloch through CLI/Python
    sig_gb = vlab.signal(SAMPLE_SEQ, tissues=["WM"], lineshape="generalized-bloch", cycles=1)
    assert "WM" in sig_gb["tissues"]
    sig_lf = vlab.signal(SAMPLE_SEQ, tissues=["GM"], field=0.005, one_pool=True, lab_frame=True, cycles=1)
    assert "GM" in sig_lf["tissues"]
    pdg_gb = vlab.pdg(SAMPLE_SEQ, tissues=["WM"], lineshape="generalized-bloch", cycles=1)
    assert "WM" in pdg_gb["tissues"]

    # 4D-fMRI CLI/Python wrapper
    fmri_out = vlab.fmri(
        SAMPLE_SEQ,
        {
            "volume_tr_s": 2.0,
            "te_s": 0.03,
            "stimulus": [0.0, 1.0, 1.0, 0.0],
            "dims": [4, 4, 1],
            "fov_mm": [80.0, 80.0, 5.0],
        },
        one_pool=True,
    )
    assert fmri_out["solver"] == "4d-fmri"
    assert fmri_out["result"]["n_volumes"] == 4 and len(fmri_out["result"]["correlation_map"]) == 16

    # 3D Navier MRE CLI/Python wrapper
    n = 5
    nv = n**3
    bdy_u = [[[0.0, 0.0]] * 3 for _ in range(nv)]
    for iy in range(n):
        for iz in range(n):
            bdy_u[(0 * n + iy) * n + iz][2] = [1e-6, 0.0]
    mre3d = vlab.mre_solve_3d(
        {
            "dims": [n, n, n],
            "voxel_m": [2e-3, 2e-3, 2e-3],
            "freq_hz": 60.0,
            "density_kg_m3": 1000.0,
            "mu_star_pa": [[3000.0, 300.0]] * nv,
            "lambda_star_pa": [[12000.0, 0.0]] * nv,
            "boundary_u_m": bdy_u,
            "max_iter": 200,
            "tol": 1e-4,
        }
    )
    assert mre3d["solver"] == "navier-3d"
    assert mre3d["wave"]["converged"]

    # Extended MRS CLI/Python wrappers: Liouville/Redfield, general quadrupolar, and LCModel fitting
    liouv = vlab.mrs(
        liouville_spec={
            "system": {
                "name": "pair",
                "shifts_ppm": [2.0, 3.0],
                "couplings": [{"i": 0, "j": 1, "hz": 7.0}],
            },
            "steps": [{"kind": "hard-pulse", "angle_deg": 90.0, "phase_deg": 0.0}],
            "redfield": {
                "r1_per_s": [0.8, 0.8],
                "r2_per_s": [5.0, 5.0],
                "noe": [{"i": 0, "j": 1, "sigma_per_s": 0.3}],
            },
            "config": {"max_spin_order": 2},
            "settings": {
                "samples": 64,
                "bandwidth_hz": 1000.0,
                "field_t": 7.0,
                "center_ppm": 2.5,
                "line_broadening_hz": 0.0,
            },
        }
    )
    assert liouv["solver"] == "liouville-ik-mrs" and len(liouv["result"]["fid"]) == 64

    quad = vlab.mrs(
        quadrupolar_spec={
            "system": {
                "spin_twice": 3,
                "freq_hz": 0.0,
                "quadrupolar_hz": 40.0,
                "redfield": {
                    "omega_q_rms_rad_s": 2.0 * np.pi * 200.0,
                    "tau_c_s": 2e-8,
                    "omega_0_rad_s": 2.0 * np.pi * 78.6e6,
                },
            },
            "steps": [{"kind": "hard-pulse", "angle_deg": 90.0, "phase_deg": 0.0}],
            "samples": 32,
            "bandwidth_hz": 500.0,
        }
    )
    assert quad["solver"] == "quadrupolar-mrs" and len(quad["result"]["fid"]) == 32

    fid = liouv["result"]["fid"]
    fit = vlab.mrs(
        fit_spec={
            "data_fid": fid,
            "basis": [{"name": "pair", "fid": fid}],
            "config": {"bandwidth_hz": 1000.0, "baseline_order": 0},
        }
    )
    assert fit["solver"] == "mrs-spectral-fit"
    assert abs(fit["result"]["metabolites"][0]["amplitude"] - 1.0) < 0.05


def test_torch_pdg_second_order_hvp():
    torch = pytest.importorskip("torch")
    from vlab import torch_pdg

    text = SAMPLE_SEQ.read_text()
    rf = torch.tensor([[0.85, 0.2]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.7 - 0.3j], dtype=torch.complex128)
    v = torch.tensor([[0.6, -0.8]], dtype=torch.float64)
    g_rf, hv_rf = torch_pdg.hvp(text, rf, w, v, cycles=3, t1_s=1.0, t2_s=0.08)

    # Independent central finite difference of first-order gradient
    h = 2e-5
    rf_p = (rf.detach() + h * v).requires_grad_(True)
    rf_m = (rf.detach() - h * v).requires_grad_(True)
    (g_p,) = torch.autograd.grad(
        torch_pdg.projection(text, rf_p, w, cycles=3, t1_s=1.0, t2_s=0.08), (rf_p,)
    )
    (g_m,) = torch.autograd.grad(
        torch_pdg.projection(text, rf_m, w, cycles=3, t1_s=1.0, t2_s=0.08), (rf_m,)
    )
    fd_hv = (g_p - g_m) / (2.0 * h)
    np.testing.assert_allclose(hv_rf.numpy(), fd_hv.numpy(), rtol=1e-4, atol=1e-6)
    assert float(torch.linalg.norm(g_rf)) > 1e-4


def test_hdf5_ismrmrd_image_bloch_flow_and_pulseq_mrs_python_api(tmp_path):
    h5py = pytest.importorskip("h5py")

    # 1. Direct HDF5 ISMRMRD write -> h5py verify -> vlab read back
    h5_path = tmp_path / "sim.h5"
    img = vlab.image(
        SAMPLE_SEQ,
        phantom="sphere",
        size="4,4",
        coils=2,
        recon="none",
        motion={
            "kind": "poiseuille_flow",
            "axis": [0.0, 0.0, 1.0],
            "radius_m": 0.02,
            "v_max_m_s": 0.2,
        },
        ismrmrd_out=h5_path,
    )
    assert h5_path.exists()
    with h5py.File(h5_path, "r") as f:
        xml = f["dataset/xml"][0]
        if isinstance(xml, bytes):
            xml = xml.decode()
        assert "<ismrmrdHeader" in xml
        assert len(f["dataset/data"]) > 0
        assert f["dataset/data"][0]["head"]["active_channels"] == 2
    reloaded = vlab.image(ismrmrd_in=h5_path, size="4,4", recon="none")
    assert reloaded["solver"] == "image-ismrmrd"
    assert reloaded["coils"] == 2
    assert reloaded["adc_samples"] == img["result"]["adc_samples"]
    assert "<ismrmrdHeader" in reloaded["xml_header"]

    # 2. Reverse-mode autodiff of full Bloch image via CLI/Python with --check-grad
    n_adc = img["result"]["adc_samples"]
    grad_out = vlab.grad(
        {
            "mode": "image_bloch",
            "pulseq_file": str(SAMPLE_SEQ),
            "phantom": {
                "dims": [2, 2, 1],
                "fov_m": [0.08, 0.08, 0.005],
                "tissues": [
                    {
                        "m0": 1.0,
                        "t1": 0.8,
                        "t2": 0.08,
                        "t2star": 0.08,
                        "pools": {
                            "bound_fraction": 0.0,
                            "k_bound_to_water": 0.0,
                            "r1_water": 1.25,
                            "r1_bound": 1.25,
                            "t2_water": 0.08,
                            "t2_bound": 70e-6,
                            "bound_freq_offset_hz": 0.0,
                        },
                    }
                ],
                "m0": [1.0, 0.8, 0.6, 0.9],
                "tissue_idx": [0, 0, 0, 0],
            },
            "bar_kspace": [[[0.5, -0.25]] for _ in range(n_adc)],
            "one_pool": True,
            "want_phantom_grad": True,
        },
        check_grad=True,
    )
    assert grad_out["mode"] == "image_bloch"
    assert grad_out["grad_check"]["max_rel_err"] < 1e-5
    assert len(grad_out["grad_m0"]) == 4

    # 3. Pulseq-driven Liouville IK-basis and quadrupolar MRS
    liouv_seq = vlab.mrs(
        liouville_spec={
            "system": {
                "name": "ax",
                "shifts_ppm": [2.0, 3.5],
                "couplings": [{"i": 0, "j": 1, "hz": 10.0}],
                "scale": 1.0,
                "t2_s": 0.1,
            },
            "config": {"max_spin_order": 2},
            "settings": {"field_t": 7.0, "center_ppm": 2.75},
        },
        seq_file=SAMPLE_SEQ,
    )
    assert liouv_seq["solver"] == "liouville-ik-mrs" and len(liouv_seq["result"]["fid"]) > 0

    quad_seq = vlab.mrs(
        quadrupolar_spec={
            "system": {
                "spin_twice": 3,
                "freq_hz": 0.0,
                "quadrupolar_hz": 40.0,
            }
        },
        seq_file=SAMPLE_SEQ,
    )
    assert quad_seq["solver"] == "quadrupolar-mrs" and len(quad_seq["result"]["fid"]) > 0

    # 4. Unified vlab.image CLI smoke test: CEST preset + coupled MRE PDE + dynamic pTx
    cest_img = vlab.image(SAMPLE_SEQ, phantom="sphere", size="4,4", cest_preset="amide", recon="none")
    assert cest_img["solver"] == "image" and cest_img["cest_preset"] == "amide"

    bdy = [[0.0, 0.0] for _ in range(16)]
    for ix in range(4):
        bdy[ix] = [20e-6, 0.0]
    mre_img = vlab.image(
        SAMPLE_SEQ,
        phantom="sphere",
        size="4,4",
        one_pool=True,
        recon="none",
        mre_spec={
            "kind": "helmholtz2_d",
            "spec": {
                "nx": 4,
                "ny": 4,
                "voxel_m": [0.05, 0.05],
                "freq_hz": 60.0,
                "density_kg_m3": 1000.0,
                "g_star_pa": [[3000.0, 300.0]] * 16,
                "boundary_u_m": bdy,
                "tol": 1e-6,
                "max_iter": 200,
            },
            "polarization": [0.0, 0.0, 1.0],
            "phase_rad": 0.0,
        },
    )
    assert mre_img["solver"] == "image" and "mre_spec" in mre_img

    ptx_seq_path = tmp_path / "dyn_2ch_ptx.seq"
    ptx_seq_path.write_text(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\n"
        "[DEFINITIONS]\nAdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n"
        "GradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\n"
        "[BLOCKS]\n1 10 1 0 0 0 0 0\n2 10 0 0 0 0 1 0\n\n"
        "[RF]\n1 2000 1 2 3 50.0 0 0 0 0 0 e\n\n"
        "[ADC]\n1 2 10000 0 0 0 0 0 0\n\n"
        "[SHAPES]\nshape_id 1\nnum_samples 4\n1.0\n0.8\n0.5\n0.9\n\n"
        "shape_id 2\nnum_samples 4\n0.0\n0.1\n0.2\n0.0\n\n"
        "shape_id 3\nnum_samples 4\n25.0\n75.0\n25.0\n75.0\n"
    )
    ptx_img = vlab.image(ptx_seq_path, phantom="sphere", size="4,4", tx_coils=2, one_pool=True, recon="none")
    assert ptx_img["solver"] == "image" and ptx_img["result"]["adc_samples"] == 2


def test_confidence_contract():
    report = vlab.confidence({"unit": "Pa", "scenarios": [{"name": "gel", "values": [2, None]}]})
    assert report["calibration_status"] == "not_assessed"
    assert report["endpoints"][1]["range"] is None


def test_image_pdg_passes_only_names_the_solver_knows():
    """`image_pdg` always failed: it gave each cell `b1_scale`, a name `pdg_vjp` does not have.
    This one needs no PyTorch, so it also runs in the project's own environment."""
    import ast
    import inspect

    source = ast.parse((Path(vlab.__file__).parent / "torch_pdg.py").read_text())
    body = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "image_pdg")
    given = {
        n.slice.value for n in ast.walk(body)
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "cell_set"
    }  # fmt: skip
    assert {"t1_s", "t2_s", "b1", "b0_hz"} <= given
    known = inspect.signature(vlab.ffi._pdg_vjp).parameters.keys() | inspect.signature(vlab.ffi._make_tissue).parameters.keys()
    assert given <= known


def test_image_pdg_is_the_sum_over_voxels_of_the_signal_at_their_own_b1():
    torch = pytest.importorskip("torch")
    from vlab import torch_pdg

    text = SAMPLE_SEQ.read_text()
    real = torch.float64
    controls = torch.tensor([[0.83, 0.19]], dtype=real, requires_grad=True)
    m0, t1, t2 = [0.7, 1.1, 0.4], [1.0, 1.3, 1.0], [0.08, 0.05, 0.08]
    b1, b0 = [0.7, 1.2, 1.0], [0.0, 15.0, -20.0]
    where, k = [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [-0.03, 0.01, 0.0]], [[7.0, -11.0, 0.0]]

    def kspace(scale_and_phase):
        return torch_pdg.image_pdg(
            text, scale_and_phase, None, *(torch.tensor(x, dtype=real) for x in (where, m0, t1, t2, k)),
            b0_hz=torch.tensor(b0, dtype=real), b1_rel=torch.tensor(b1, dtype=real), cycles=3,
        )  # fmt: skip

    def by_hand(scale, phase):
        total = 0j
        for v in range(3):
            s, _ = vlab.ffi.pdg_rf_vjp(
                text, [[scale, phase]], [1.0], t1_s=t1[v], t2_s=t2[v], b1=b1[v], b0_hz=b0[v], cycles=3
            )
            total += m0[v] * s[0] * np.exp(-2j * np.pi * np.dot(k[0], where[v]))
        return total

    got = kspace(controls)
    assert got.shape == (1, 1)
    assert abs(complex(got.detach()[0, 0]) - by_hand(0.83, 0.19)) < 1e-12
    (grad,) = torch.autograd.grad(got.real.sum(), controls)
    h = 1e-5
    numeric = [
        (by_hand(0.83 + h, 0.19) - by_hand(0.83 - h, 0.19)).real / (2 * h),
        (by_hand(0.83, 0.19 + h) - by_hand(0.83, 0.19 - h)).real / (2 * h),
    ]
    np.testing.assert_allclose(grad.numpy()[0], numeric, rtol=0, atol=1e-7)


def test_ffi_knows_every_lineshape_of_the_command_line():
    tissue = {"t1_s": 1.2, "t2_s": 0.04, "bound_fraction": 0.12, "k_bound_to_water": 20.0, "r1_water": 0.6}
    found = {
        shape: vlab.ffi.pdg_seq(SAMPLE_SEQ.read_text(), lineshape=shape, cycles=2, **tissue)[0][0]
        for shape in ("lorentz", "super-lorentz", "generalized-bloch")
    }
    assert len(set(found.values())) == 3
    with pytest.raises(ValueError, match="generalized-bloch"):
        vlab.ffi.pdg_seq(SAMPLE_SEQ.read_text(), lineshape="gauss")


# What an argument needs beside it, or a value to try where the type of the default does not tell.
_TOGETHER = {
    "rf_am_pm_deg": {"rf_compression_ut": 8.0},
    "rf_droop_tau_ms": {"rf_droop_frac": 0.1},
    "concomitant_alpha": {"concomitant": True},
    "concomitant_z0_mm": {"concomitant": True},
    "concomitant_radius_m": {"concomitant": True},
    "concomitant_voxel_m": {"concomitant": True},
    "volts_per_hz": {"vops": "v.json"},
    "fd_eps": {"check_grad": True},
}
_NEEDS = {
    "check": {},
    "pulse": {"index": {"file": "p.seq"}},
    "signal": {"concomitant": {"at": "0,0,5"}},
    "pdg": {"t1_ms": {"t2_ms": 50.0}, "t2_ms": {"t1_ms": 900.0}, "t2star_ms": {"t1_ms": 900.0, "t2_ms": 50.0}},
    "compartment": {},
    "cest": {},
    "ihmt": {"field": {"seq": "p.seq"}, "after": {"spgr_echoes": True}},
    "trajectory": {name: {"sequence": "p.seq"} for name in ("gradient_model", "concomitant", "field", "nucleus")}
    | {"concomitant_alpha": {"sequence": "p.seq", "concomitant": True}},
    "acquisition": {"field_model": {"at": "0,0,5"}, "at": {"field_model": "m.json"}},
    "image": {},
    "mc_diffusion": {"mesh_scale_m": {"mesh_file": "m.stl"}, "cycles": {"bloch": True}},
    "mrs": {"voxel": {"seq_file": "p.seq"}, "tr_ms": {"t1_ms": 900.0}, "t1_ms": {"tr_ms": 900.0},
            "mm_scale": {"mm_baseline": True}, "eddy_tau_ms": {"eddy_phase_rad": 0.5}},
    "fmri": {},
    "em_thermal": {},
    "cluster": {"rendezvous_dir": {"hpc": True}},
    "seq_gen": {},
    "qsm": {},
    "kinetics": {},
    "grad": {},
    "mre_meg": {},
    "mre_solve_2d": {n: {"motion_out": "m.json"} for n in ("polarization", "origin_mm", "slice_thickness_mm", "phase_rad")},
    "mre_solve_3d": {n: {"motion_out": "m.json"} for n in ("origin_mm", "phase_rad")},
}  # fmt: skip
_FIRST = {"image": {"seq_file": "a.seq"}, "fmri": {"seq_file": "a.seq", "spec": "s.json"}, "seq_gen": {"kind": "gre"}}


def _other(parameter):
    """A value unlike the default, by the type of the argument."""
    default, kind = parameter.default, str(parameter.annotation)
    if isinstance(default, bool):
        return not default
    if isinstance(default, (int, float)):
        return default + 1
    for name, value in {"list[int]": [3], "list[float]": [0.3], "list[str]": ["GM"], "list[": ["x.csv"],
                        "Path": "x.json", "str": "other", "float": 3.5, "int": 3}.items():  # fmt: skip
        if name in kind:
            return value
    if parameter.annotation is inspect.Parameter.empty:
        return "other"
    raise AssertionError(f"no value for {parameter}")


def _every_argument_counts(function, name, calls, needs, first, options, skipped=()):
    """Each argument changes the command, or is refused where the command would leave it out."""

    def command(**arguments):
        calls.clear()
        function(**{**first, **arguments})
        words = [str(a) for a in calls[-1]]
        assert {w for w in words if w.startswith("--")} <= options, (name, words)
        return words

    for key, parameter in inspect.signature(function).parameters.items():
        if parameter.default is inspect.Parameter.empty or key in first or key in skipped:
            continue
        beside = needs.get(key, _TOGETHER.get(key, {}))
        given = {**beside, key: _other(parameter)}
        assert command(**given) != command(**beside if set(beside) - {"t1_ms", "t2_ms", "tr_ms", "at", "field_model"} else {}), (
            f"{name}: {key} changes nothing"
        )
        if beside:
            with pytest.raises(ValueError):
                command(**{key: given[key]})
            assert not calls, f"{name}: {key} was left out without a word"


@pytest.fixture
def known_options():
    proc = subprocess.run([str(vlab.find_binary()), "options"], capture_output=True, text=True, check=True)
    commands = json.loads(proc.stdout)["commands"]
    return {name: {o["option"] for o in options if o["option"]} for name, options in commands.items()}


@pytest.mark.parametrize("name", _NEEDS)
def test_every_argument_of_a_wrapper_reaches_the_command_or_is_refused(name, monkeypatch, known_options):
    from vlab import _autodiff, _mre, _solvers

    calls = []
    for module in (_autodiff, _mre, _solvers):
        monkeypatch.setattr(module, "run_json", lambda args, **_: calls.append(args))
    function = getattr(vlab, name)
    needed = [k for k, p in inspect.signature(function).parameters.items() if p.default is inspect.Parameter.empty]
    first = _FIRST.get(name, dict.fromkeys(needed, "x.json"))
    # The words after `vlab mre` are commands of their own, which `vlab options` does not list.
    options = known_options.get(name.replace("_", "-"))
    if options is None:
        options = {"--axis", "--freq-hz", "--nucleus", "--field", "--refocus-ms", "--from-ms", "--to-ms", "--motion-out",
                   "--polarization", "--origin-mm", "--slice-thickness-mm", "--phase-rad"}  # fmt: skip
    # A cluster without a job is pinged anyway, and the other source of an image comes below.
    skipped = {"ping", "ismrmrd_in"}
    _every_argument_counts(function, name, calls, _NEEDS[name], first, options, skipped)
    if name == "image":
        function(ismrmrd_in="raw.h5")
        assert "--ismrmrd-in" in calls[-1]


def test_every_wrapper_with_arguments_is_checked():
    simple = {"json_arg", "run_json", "vlab_error", "biot_savart", "confidence", "ensemble", "flow", "mrf", "optimize", "version", "find_binary", "find_library",
              "mre_extract", "mre_invert", "mre_regions", "mre_kmdev", "mre_unwrap_2d", "mre_fit", "mre_quality"}  # fmt: skip
    wrappers = {n for n in vlab.__all__ if inspect.isfunction(getattr(vlab, n))}
    assert wrappers - simple == set(_NEEDS)


def test_a_wrapper_refuses_arguments_that_exclude_each_other():
    spec = {"spec": 1}
    for call, word in [
        (lambda: vlab.mrs(fit_spec=spec, t2_ms=30.0), "t2_ms"),
        (lambda: vlab.mrs(fit_spec=spec, twod_spec=spec), "twod_spec"),
        (lambda: vlab.mrs(fit_spec=spec, seq_file="a.seq"), "seq_file"),
        (lambda: vlab.mrs(liouville_spec=spec, field=3.0), "field"),
        (lambda: vlab.mrs(seq_file="a.seq", te_ms=30.0), "te_ms"),
        (lambda: vlab.pdg("a.seq", t1_ms=900.0, t2_ms=50.0, tissues=["GM"]), "tissues"),
        (lambda: vlab.cluster(["h:1"], spec, ping=True), "spec"),
        (lambda: vlab.cluster(["h:1"], spec, mpi=True), "workers"),
        (lambda: vlab.image("a.seq", phantom="sphere", phantom_file=spec), "phantom"),
    ]:
        with pytest.raises(ValueError, match=f"{word} has no effect"):
            call()
