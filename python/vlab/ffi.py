"""Zero-copy in-process Python / NumPy binding to `libvlab` via `ctypes`.

Calls the Rust `cdylib` (`target/release/libvlab.dylib` or `.so`) directly on C-contiguous
NumPy arrays using `#[repr(C)]` request structs — eliminating JSON serialisation and
subprocess overhead for large 3D phantoms, pTx optimisation loops, PDG sweeps, Biot-Savart
coil maps, and Apple Metal GPU excitation.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Self

import numpy as np

from ._errors import VlabFfiError, vlab_error

_ROOT = Path(__file__).resolve().parents[2]
_LIB_CACHE: ctypes.CDLL | None = None

_FFI_CODE_BY_RC = {1: "usage", 2: "file", 3: "refused", 4: "unsettled", 5: "native_error"}


def _raise_ffi_error(rc: int, err: ctypes.Array[ctypes.c_char]) -> None:
    msg = err.value.decode("utf-8", errors="replace")
    raise vlab_error(msg, _FFI_CODE_BY_RC.get(rc, "native_error"))

_C_DP = ctypes.POINTER(ctypes.c_double)
_C_CP = ctypes.c_char_p
_C_SZ = ctypes.c_size_t
_C_ERR = ctypes.POINTER(ctypes.c_char)


class _FfiTissue(ctypes.Structure):
    _fields_ = [
        ("m0", ctypes.c_double),
        ("t1_s", ctypes.c_double),
        ("t2_s", ctypes.c_double),
        ("t2star_s", ctypes.c_double),
        ("bound_fraction", ctypes.c_double),
        ("k_bound_to_water", ctypes.c_double),
        ("r1_water", ctypes.c_double),
        ("r1_bound", ctypes.c_double),
        ("t2_bound_s", ctypes.c_double),
        ("bound_freq_offset_hz", ctypes.c_double),
        ("lineshape", ctypes.c_uint32),
    ]


class _FfiTrajectoryReq(ctypes.Structure):
    _fields_ = [
        ("n", _C_SZ),
        ("m", _C_SZ),
        ("channels", _C_SZ),
        ("xyz_m", _C_DP),
        ("receive", _C_DP),
        ("b0_hz", _C_DP),
        ("r2star_per_s", _C_DP),
        ("image", _C_DP),
        ("k_per_m", _C_DP),
        ("times_s", _C_DP),
        ("field_model_json", _C_CP),
        ("motion_json", _C_CP),
        ("out_samples", _C_DP),
    ]


class _FfiPtxExciteReq(ctypes.Structure):
    _fields_ = [
        ("n", _C_SZ),
        ("samples", _C_SZ),
        ("channels", _C_SZ),
        ("dt_s", ctypes.c_double),
        ("tissue", ctypes.POINTER(_FfiTissue)),
        ("xyz_m", _C_DP),
        ("b0_hz", _C_DP),
        ("hz_per_volt", _C_DP),
        ("volts", _C_DP),
        ("grad_t_m", _C_DP),
        ("use_metal", ctypes.c_uint8),
        ("out_states", _C_DP),
    ]


class _FfiPtxEvalReq(ctypes.Structure):
    _fields_ = [
        ("n", _C_SZ),
        ("samples", _C_SZ),
        ("channels", _C_SZ),
        ("dt_s", ctypes.c_double),
        ("tissue", ctypes.POINTER(_FfiTissue)),
        ("xyz_m", _C_DP),
        ("b0_hz", _C_DP),
        ("hz_per_volt", _C_DP),
        ("weights", _C_DP),
        ("target_flip_deg", _C_DP),
        ("volts", _C_DP),
        ("grad_t_m", _C_DP),
        ("objective_kind", ctypes.c_uint32),
        ("penalties_json", _C_CP),
        ("vops_json", _C_CP),
        ("out_loss", _C_DP),
        ("out_grad_volts", _C_DP),
    ]


class _FfiPdgReq(ctypes.Structure):
    _fields_ = [
        ("seq_text", _C_CP),
        ("field_t", ctypes.c_double),
        ("tissue", ctypes.POINTER(_FfiTissue)),
        ("b1", ctypes.c_double),
        ("b0_hz", ctypes.c_double),
        ("cycles", _C_SZ),
        ("diffusion_m2_s", ctypes.c_double),
        ("slice_samples", _C_SZ),
        ("out_capacity", _C_SZ),
        ("out_len", ctypes.POINTER(_C_SZ)),
        ("out_transverse", _C_DP),
        ("out_longitudinal", _C_DP),
    ]


class _FfiPdgVjpReq(ctypes.Structure):
    _fields_ = _FfiPdgReq._fields_[:7] + [
        ("pulses", _C_SZ),
        ("readouts", _C_SZ),
        ("controls", _C_DP),
        ("weights", _C_DP),
        ("signal", _C_DP),
        ("gradient", _C_DP),
    ]


class _FfiPdgJointReq(ctypes.Structure):
    _fields_ = [
        ("rf", _FfiPdgVjpReq),
        ("prune_tol", ctypes.c_double),
        ("slice_samples", _C_SZ),
        ("intervals", _C_SZ),
        ("free", _C_DP),
        ("free_gradient", _C_DP),
    ]


class _FfiBiotSavartReq(ctypes.Structure):
    _fields_ = [
        ("channels", _C_SZ),
        ("ring_radius_m", ctypes.c_double),
        ("loop_radius_m", ctypes.c_double),
        ("z_center_m", ctypes.c_double),
        ("segments_per_loop", _C_SZ),
        ("wire_radius_m", ctypes.c_double),
        ("rf_wavelength_m", ctypes.c_double),
        ("n_points", _C_SZ),
        ("xyz_m", _C_DP),
        ("out_b1_plus", _C_DP),
        ("out_b1_minus", _C_DP),
    ]


class _FfiSignalTableReq(ctypes.Structure):
    _fields_ = [
        ("seq_text", _C_CP),
        ("field_t", ctypes.c_double),
        ("tissue", ctypes.POINTER(_FfiTissue)),
        ("n_fields", _C_SZ),
        ("b1", _C_DP),
        ("b0_hz", _C_DP),
        ("cycles", _C_SZ),
        ("out_readout_capacity", _C_SZ),
        ("out_readouts", ctypes.POINTER(_C_SZ)),
        ("out_transverse", _C_DP),
    ]


class _FfiCheckReq(ctypes.Structure):
    _fields_ = [
        ("seq_text", _C_CP),
        ("field_t", ctypes.c_double),
        ("coil_json", _C_CP),
        ("joint_gradients", ctypes.c_uint32),
        ("out_verdict", ctypes.POINTER(ctypes.c_int)),
        ("out_peak_b1_ut", _C_DP),
        ("out_peak_grad_mt_per_m", _C_DP),
        ("out_peak_slew_t_per_m_per_s", _C_DP),
        ("out_head_sar_w_per_kg", _C_DP),
    ]


def find_library() -> Path:
    """Locate the compiled `libvlab` shared library (`VLAB_LIB`, then `release`, `quick`, `debug`)."""
    override = os.environ.get("VLAB_LIB")
    if override:
        p = Path(override).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"VLAB_LIB points to missing file: {p}")
    ext = {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")
    prefix = "" if sys.platform == "win32" else "lib"
    name = f"{prefix}vlab.{ext}"
    bundled = Path(__file__).resolve().parent / "_bin" / name
    if bundled.exists():
        return bundled
    for profile in ("release", "quick", "debug"):
        p = _ROOT / "target" / profile / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Native library {name} not found in target/release or target/debug. "
        "Run `cargo build --release --locked` first."
    )


library_path = find_library


def _load_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(find_library()))
    for sym, req_ty in (
        ("vlab_ffi_trajectory_encode", _FfiTrajectoryReq),
        ("vlab_ffi_ptx_excite", _FfiPtxExciteReq),
        ("vlab_ffi_ptx_eval", _FfiPtxEvalReq),
        ("vlab_ffi_pdg_seq", _FfiPdgReq),
        ("vlab_ffi_pdg_rf_vjp", _FfiPdgVjpReq),
        ("vlab_ffi_pdg_vjp", _FfiPdgJointReq),
        ("vlab_ffi_biot_savart_loop_array", _FfiBiotSavartReq),
        ("vlab_ffi_signal_table", _FfiSignalTableReq),
        ("vlab_ffi_check_seq", _FfiCheckReq),
    ):
        fn = getattr(lib, sym)
        fn.argtypes = [ctypes.POINTER(req_ty), _C_ERR, _C_SZ]
        fn.restype = ctypes.c_int
    lib.vlab_ffi_pdg_seq_voigt.argtypes = [ctypes.POINTER(_FfiPdgReq), ctypes.c_double, _C_DP, _C_ERR, _C_SZ]
    lib.vlab_ffi_pdg_seq_voigt.restype = ctypes.c_int
    lib.vlab_ffi_pdg_apply.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_FfiPdgJointReq),
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_void_p),
        _C_DP,
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_pdg_apply.restype = ctypes.c_int
    lib.vlab_ffi_pdg_backward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_FfiPdgJointReq),
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_pdg_backward.restype = ctypes.c_int
    lib.vlab_ffi_pdg_pullback_free.argtypes = [ctypes.c_void_p]
    lib.vlab_ffi_pdg_pullback_free.restype = None
    # Stateful opaque handles for repeated optimization loops.
    lib.vlab_ffi_ptx_problem_new.argtypes = [
        ctypes.POINTER(_FfiPtxEvalReq),
        ctypes.POINTER(ctypes.c_void_p),
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_ptx_problem_new.restype = ctypes.c_int
    lib.vlab_ffi_ptx_problem_eval.argtypes = [
        ctypes.c_void_p,
        _C_DP,
        _C_DP,
        _C_DP,
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_ptx_problem_eval.restype = ctypes.c_int
    lib.vlab_ffi_ptx_problem_free.argtypes = [ctypes.c_void_p]
    lib.vlab_ffi_ptx_problem_free.restype = None

    lib.vlab_ffi_pdg_prepared_new.argtypes = [
        _C_CP,
        ctypes.c_double,
        ctypes.POINTER(_C_SZ),
        ctypes.POINTER(_C_SZ),
        ctypes.POINTER(ctypes.c_void_p),
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_pdg_prepared_new.restype = ctypes.c_int
    lib.vlab_ffi_pdg_prepared_vjp.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_FfiPdgVjpReq),
        _C_ERR,
        _C_SZ,
    ]
    lib.vlab_ffi_pdg_prepared_vjp.restype = ctypes.c_int
    lib.vlab_ffi_pdg_prepared_joint_vjp.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_FfiPdgJointReq), _C_ERR, _C_SZ,
    ]
    lib.vlab_ffi_pdg_prepared_joint_vjp.restype = ctypes.c_int
    lib.vlab_ffi_pdg_layout.argtypes = [
        _C_CP, ctypes.c_double, ctypes.POINTER(_C_SZ), _C_DP, _C_SZ, _C_ERR, _C_SZ,
    ]
    lib.vlab_ffi_pdg_layout.restype = ctypes.c_int
    lib.vlab_ffi_pdg_prepared_free.argtypes = [ctypes.c_void_p]
    lib.vlab_ffi_pdg_prepared_free.restype = None
    _LIB_CACHE = lib
    return lib


def _f64(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _c128_as_f64(arr) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.complex128)
    return a.view(np.float64)


def _ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_DP)


def _opt_json_bytes(obj) -> bytes | None:
    if obj is None:
        return None
    if isinstance(obj, (str, bytes)):
        return obj.encode("utf-8") if isinstance(obj, str) else obj
    return json.dumps(obj).encode("utf-8")


_LINESHAPES = {
    "lorentz": 0,
    "lorentzian": 0,
    "super-lorentz": 1,
    "super-lorentzian": 1,
    "superlorentz": 1,
    "superlorentzian": 1,
    "generalized-bloch": 2,
}


def _make_tissue(
    *,
    m0: float = 1.0,
    t1_s: float = 1.2,
    t2_s: float = 0.05,
    t2star_s: float | None = None,
    bound_fraction: float = 0.0,
    k_bound_to_water: float = 0.0,
    r1_water: float = 0.0,
    r1_bound: float = 1.0,
    t2_bound_s: float = 12e-6,
    bound_freq_offset_hz: float = 0.0,
    lineshape: str = "lorentz",
) -> _FfiTissue:
    ls = _LINESHAPES.get(lineshape.lower().replace("_", "-"))
    if ls is None:
        raise ValueError(f"unknown lineshape {lineshape!r}: use one of {', '.join(sorted(set(_LINESHAPES)))}")
    return _FfiTissue(
        m0=float(m0),
        t1_s=float(t1_s),
        t2_s=float(t2_s),
        t2star_s=float(t2_s if t2star_s is None else t2star_s),
        bound_fraction=float(bound_fraction),
        k_bound_to_water=float(k_bound_to_water),
        r1_water=float(r1_water),
        r1_bound=float(r1_bound),
        t2_bound_s=float(t2_bound_s),
        bound_freq_offset_hz=float(bound_freq_offset_hz),
        lineshape=ls,
    )


def trajectory_encode(
    xyz_m: np.ndarray,
    receive: np.ndarray,
    b0_hz: np.ndarray,
    r2star_per_s: np.ndarray,
    image: np.ndarray,
    k_per_m: np.ndarray,
    times_s: np.ndarray,
    *,
    field_model: dict | str | None = None,
    motion: dict | str | None = None,
) -> np.ndarray:
    """Zero-copy multi-coil trajectory receiver encoding returning `(M, C)` complex128 k-space."""
    lib = _load_lib()
    xyz = _f64(xyz_m)
    recv_c = np.ascontiguousarray(receive, dtype=np.complex128)
    b0 = _f64(b0_hz)
    r2 = _f64(r2star_per_s)
    img_c = np.ascontiguousarray(image, dtype=np.complex128)
    k = _f64(k_per_m)
    t = _f64(times_s)

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_m must have shape (N, 3)")
    n = xyz.shape[0]
    if recv_c.ndim != 2 or recv_c.shape[0] != n:
        raise ValueError("receive must have shape (N, C)")
    c = recv_c.shape[1]
    if k.ndim != 2 or k.shape[1] != 3:
        raise ValueError("k_per_m must have shape (M, 3)")
    m = k.shape[0]
    if b0.shape != (n,) or r2.shape != (n,) or img_c.shape != (n,) or t.shape != (m,):
        raise ValueError("input array shapes do not match (N, M, C)")

    out_c = np.empty((m, c), dtype=np.complex128)
    out_f = out_c.view(np.float64)
    err = ctypes.create_string_buffer(1024)
    fm_bytes = _opt_json_bytes(field_model)
    mot_bytes = _opt_json_bytes(motion)
    req = _FfiTrajectoryReq(
        n=n,
        m=m,
        channels=c,
        xyz_m=_ptr(xyz),
        receive=_ptr(_c128_as_f64(recv_c)),
        b0_hz=_ptr(b0),
        r2star_per_s=_ptr(r2),
        image=_ptr(_c128_as_f64(img_c)),
        k_per_m=_ptr(k),
        times_s=_ptr(t),
        field_model_json=fm_bytes,
        motion_json=mot_bytes,
        out_samples=_ptr(out_f),
    )
    rc = lib.vlab_ffi_trajectory_encode(ctypes.byref(req), err, len(err))
    if rc != 0:
        _raise_ffi_error(rc, err)
    return out_c


def ptx_excite(
    xyz_m: np.ndarray,
    b0_hz: np.ndarray,
    hz_per_volt: np.ndarray,
    volts: np.ndarray,
    dt_s: float,
    *,
    grad_t_m: np.ndarray | None = None,
    use_metal: bool = False,
    **tissue_kwargs,
) -> np.ndarray:
    """Zero-copy 3D multi-channel pTx Bloch excitation returning `(N, 6)` float64 states."""
    lib = _load_lib()
    xyz = _f64(xyz_m)
    b0 = _f64(b0_hz)
    sens = np.ascontiguousarray(hz_per_volt, dtype=np.complex128)
    drv = np.ascontiguousarray(volts, dtype=np.complex128)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_m must have shape (N, 3)")
    n = xyz.shape[0]
    if b0.shape != (n,):
        raise ValueError("b0_hz must have shape (N,)")
    if sens.ndim != 2 or sens.shape[0] != n or drv.ndim != 2 or drv.shape[1] != sens.shape[1]:
        raise ValueError("hz_per_volt (N, C) and volts (S, C) must match")
    s, c = drv.shape
    g_arr = None if grad_t_m is None else _f64(grad_t_m)
    if g_arr is not None and g_arr.shape != (s, 3):
        raise ValueError("grad_t_m must have shape (S, 3)")

    tis = _make_tissue(**tissue_kwargs)
    out = np.empty((n, 6), dtype=np.float64)
    err = ctypes.create_string_buffer(1024)
    req = _FfiPtxExciteReq(
        n=n,
        samples=s,
        channels=c,
        dt_s=float(dt_s),
        tissue=ctypes.pointer(tis),
        xyz_m=_ptr(xyz),
        b0_hz=_ptr(b0),
        hz_per_volt=_ptr(_c128_as_f64(sens)),
        volts=_ptr(_c128_as_f64(drv)),
        grad_t_m=_ptr(g_arr) if g_arr is not None else None,
        use_metal=1 if use_metal else 0,
        out_states=_ptr(out),
    )
    rc = lib.vlab_ffi_ptx_excite(ctypes.byref(req), err, len(err))
    if rc != 0:
        _raise_ffi_error(rc, err)
    return out


def ptx_eval_grad(
    xyz_m: np.ndarray,
    b0_hz: np.ndarray,
    hz_per_volt: np.ndarray,
    volts: np.ndarray,
    target_flip_deg: np.ndarray,
    dt_s: float,
    *,
    weights: np.ndarray | None = None,
    grad_t_m: np.ndarray | None = None,
    objective: str = "magnitude-flip",
    penalties: dict | str | None = None,
    vops: dict | str | None = None,
    **tissue_kwargs,
) -> tuple[float, np.ndarray]:
    """Zero-copy exact loss and complex gradient `dL/d(volts)` of shape `(S, C)` for pTx."""
    lib = _load_lib()
    xyz = _f64(xyz_m)
    b0 = _f64(b0_hz)
    sens = np.ascontiguousarray(hz_per_volt, dtype=np.complex128)
    drv = np.ascontiguousarray(volts, dtype=np.complex128)
    flips = _f64(target_flip_deg)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or drv.ndim != 2:
        raise ValueError("xyz_m must have shape (N, 3) and volts must have shape (S, C)")
    n = xyz.shape[0]
    s, c = drv.shape
    w = np.ones(n, dtype=np.float64) if weights is None else _f64(weights)
    g_arr = None if grad_t_m is None else _f64(grad_t_m)
    if b0.shape != (n,) or sens.shape != (n, c) or flips.shape != (n,) or w.shape != (n,):
        raise ValueError("invalid voxel, sensitivity, flip, or weight shapes for ptx_eval_grad")
    if g_arr is not None and g_arr.shape != (s, 3):
        raise ValueError("grad_t_m must have shape (S, 3)")
    obj_id = {"magnitude-flip": 0, "inversion": 1}.get(objective.lower())
    if obj_id is None:
        raise ValueError("objective must be 'magnitude-flip' or 'inversion'")

    tis = _make_tissue(**tissue_kwargs)
    loss = ctypes.c_double(0.0)
    grad_c = np.empty((s, c), dtype=np.complex128)
    grad_f = grad_c.view(np.float64)
    err = ctypes.create_string_buffer(1024)
    pen_bytes = _opt_json_bytes(penalties)
    vop_bytes = _opt_json_bytes(vops)
    req = _FfiPtxEvalReq(
        n=n,
        samples=s,
        channels=c,
        dt_s=float(dt_s),
        tissue=ctypes.pointer(tis),
        xyz_m=_ptr(xyz),
        b0_hz=_ptr(b0),
        hz_per_volt=_ptr(_c128_as_f64(sens)),
        weights=_ptr(w),
        target_flip_deg=_ptr(flips),
        volts=_ptr(_c128_as_f64(drv)),
        grad_t_m=_ptr(g_arr) if g_arr is not None else None,
        objective_kind=obj_id,
        penalties_json=pen_bytes,
        vops_json=vop_bytes,
        out_loss=ctypes.pointer(loss),
        out_grad_volts=_ptr(grad_f),
    )
    rc = lib.vlab_ffi_ptx_eval(ctypes.byref(req), err, len(err))
    if rc != 0:
        _raise_ffi_error(rc, err)
    return float(loss.value), grad_c


def _warn_pdg_line(error):
    if error > 1e-3:
        warnings.warn(
            f"PDG intra-pulse dephasing estimate {error:.3g} M0 exceeds 0.001. "
            "Check the pulse subdivision and line_error in the CLI.",
            RuntimeWarning,
            stacklevel=3,
        )


def pdg_simulate(
    seq_text: str,
    *,
    field_t: float = 7.0,
    b1: float = 1.0,
    b0_hz: float = 0.0,
    cycles: int = 0,
    diffusion_m2_s: float = 0.0,
    r2_prime_gauss_per_s: float = 0.0,
    slice_samples: int = 0,
    **tissue_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy PDG simulation directly from Pulseq text returning `(transverse, longitudinal)`.

    With `slice_samples=0` the sub-slabs of a slice-selective pulse are refined automatically. A
    signal without steady state or with unresolved sub-slabs raises `RuntimeError`.
    """
    if cycles < 0:
        raise ValueError(f"cycles must be >= 0 (0 = auto steady state), got {cycles}")
    if slice_samples < 0:
        raise ValueError(f"slice_samples must be >= 0 (0 = auto), got {slice_samples}")
    lib = _load_lib()
    raw = seq_text.encode("utf-8")
    tis = _make_tissue(**tissue_kwargs)
    err = ctypes.create_string_buffer(1024)
    cap = 256
    out_t = np.empty(cap, dtype=np.complex128)
    out_l = np.empty(cap, dtype=np.float64)
    n_read = ctypes.c_size_t(0)
    req = _FfiPdgReq(
        seq_text=raw,
        field_t=float(field_t),
        tissue=ctypes.pointer(tis),
        b1=float(b1),
        b0_hz=float(b0_hz),
        cycles=int(cycles),
        diffusion_m2_s=float(diffusion_m2_s),
        slice_samples=int(slice_samples),
        out_capacity=cap,
        out_len=ctypes.pointer(n_read),
        out_transverse=_ptr(out_t.view(np.float64)),
        out_longitudinal=_ptr(out_l),
    )
    line = ctypes.c_double()
    rc = lib.vlab_ffi_pdg_seq_voigt(
        ctypes.byref(req), r2_prime_gauss_per_s, ctypes.byref(line), err, len(err)
    )
    if rc != 0 and n_read.value > cap:
        cap = int(n_read.value)
        out_t = np.empty(cap, dtype=np.complex128)
        out_l = np.empty(cap, dtype=np.float64)
        req.out_capacity = cap
        req.out_transverse = _ptr(out_t.view(np.float64))
        req.out_longitudinal = _ptr(out_l)
        rc = lib.vlab_ffi_pdg_seq_voigt(
            ctypes.byref(req), r2_prime_gauss_per_s, ctypes.byref(line), err, len(err)
        )
    if rc != 0:
        _raise_ffi_error(rc, err)
    _warn_pdg_line(line.value)
    r = int(n_read.value)
    return out_t[:r].copy(), out_l[:r].copy()


def _pdg_vjp(
    seq_text: str,
    controls: np.ndarray,
    weights: np.ndarray,
    *,
    free,
    prepared=None,
    deferred=False,
    resolve_gaussian: bool = False,
    r2_prime_gauss_per_s: float = 0.0,
    prune_tol: float = 0.0,
    slice_samples: int = 0,
    field_t: float = 7.0,
    b1: float = 1.0,
    b0_hz: float = 0.0,
    cycles: int = 1,
    diffusion_m2_s: float = 0.0,
    **tissue_kwargs,
):
    if np.iscomplexobj(controls) or not 0 <= cycles <= 10_000_000 or int(cycles) != cycles:
        raise ValueError("expected real controls and an integer cycle count from 0 to 10000000")
    if int(slice_samples) != slice_samples or not 0 <= slice_samples <= 65536:
        raise ValueError("invalid slice_samples")
    params = _f64(controls)
    seed = np.ascontiguousarray(weights, dtype=np.complex128)
    if params.ndim != 2 or params.shape[1] != 2 or seed.ndim != 1:
        raise ValueError("expected (pulses, 2) controls and (readouts,) complex weights")
    signal = np.empty_like(seed)
    grad = np.empty_like(params)
    tissue = _make_tissue(**tissue_kwargs)
    req = _FfiPdgVjpReq(
        seq_text.encode("utf-8"),
        field_t,
        ctypes.pointer(tissue),
        b1,
        b0_hz,
        int(cycles),
        diffusion_m2_s,
        len(params),
        len(seed),
        _ptr(params),
        _ptr(seed.view(np.float64)),
        _ptr(signal.view(np.float64)),
        _ptr(grad),
    )
    delta = grad_free = None
    if free is not None:
        if np.iscomplexobj(free):
            raise ValueError("expected real free controls")
        delta = _f64(free)
        if delta.ndim != 2 or delta.shape[1] != 4:
            raise ValueError("expected (intervals, 4) free controls")
        grad_free = np.empty_like(delta)
    joint = _FfiPdgJointReq(
        req,
        float(prune_tol),
        int(slice_samples),
        0 if delta is None else len(delta),
        None if delta is None else _ptr(delta),
        None if grad_free is None else _ptr(grad_free),
    )
    err = ctypes.create_string_buffer(1024)
    lib = _load_lib()
    tape = _PdgPullback(lib, len(params), None if delta is None else len(delta)) if deferred else None
    line = ctypes.c_double()
    rc = lib.vlab_ffi_pdg_apply(
        None if prepared is None else prepared._handle,
        ctypes.byref(joint),
        r2_prime_gauss_per_s,
        int(bool(resolve_gaussian)),
        None if tape is None else ctypes.byref(tape.handle),
        ctypes.byref(line),
        err,
        len(err),
    )
    if rc:
        _raise_ffi_error(rc, err)
    _warn_pdg_line(line.value)
    if tape is not None:
        return signal, tape
    return signal, grad, grad_free


class _PdgPullback:
    """Owns the native graph independently of the prepared input and its buffers."""

    def __init__(self, lib, pulses, intervals):
        self.lib = lib
        self.pulses, self.intervals = pulses, intervals
        self.handle = ctypes.c_void_p()

    def backward(self, weights):
        seed = np.ascontiguousarray(weights, dtype=np.complex128)
        if seed.ndim != 1:
            raise ValueError("expected one complex weight per readout")
        rf = np.empty((self.pulses, 2))
        free = None if self.intervals is None else np.empty((self.intervals, 4))
        req = _FfiPdgVjpReq(
            pulses=self.pulses, readouts=len(seed), weights=_ptr(seed.view(np.float64)), gradient=_ptr(rf)
        )
        joint = _FfiPdgJointReq(
            rf=req,
            intervals=self.intervals or 0,
            free_gradient=None if free is None else _ptr(free),
        )
        err = ctypes.create_string_buffer(1024)
        if (rc := self.lib.vlab_ffi_pdg_backward(self.handle, ctypes.byref(joint), err, len(err))):
            _raise_ffi_error(rc, err)
        return rf, free

    def __del__(self):
        if getattr(self,"handle",None):
            self.lib.vlab_ffi_pdg_pullback_free(self.handle)


def pdg_rf_vjp(
    seq_text: str, controls: np.ndarray, weights: np.ndarray, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """Signal and RF gradient of Re(vdot(weights, signal)). Give one [scale, phase_rad]
    per RF block. Use cycles=0 for automatic equilibrium, slice_samples=0 for automatic slabs.
    """
    signal, grad, _ = _pdg_vjp(seq_text, controls, weights, free=None, **kwargs)
    return signal, grad


def pdg_layout(seq_text: str, *, field_t: float = 7.0) -> tuple[int, int, np.ndarray]:
    """RF count, readout count and nominal [block, start_s, duration_s, kx, ky, kz] rows."""
    fn = _load_lib().vlab_ffi_pdg_layout
    err = ctypes.create_string_buffer(1024)
    sizes = (_C_SZ * 3)()
    raw = seq_text.encode("utf-8")
    if (rc := fn(raw, field_t, sizes, None, 0, err, len(err))):
        _raise_ffi_error(rc, err)
    rows = np.empty((sizes[2], 6))
    if (rc := fn(raw, field_t, sizes, _ptr(rows), len(rows), err, len(err))):
        _raise_ffi_error(rc, err)
    return sizes[0], sizes[1], rows


def pdg_vjp(
    seq_text: str, controls: np.ndarray, weights: np.ndarray, free: np.ndarray | None = None, **kwargs
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signal, RF gradient and free gradient, with a fixed receiver and reference trajectory.

    Each free row adds [seconds, cycles/m on x, y, z] to a nominal interval.
    The gradient waveform stretches at constant area plus a uniform extra gradient.
    """
    if free is None:
        _, _, layout = pdg_layout(seq_text, field_t=kwargs.get("field_t", 7.0))
        free = np.zeros((len(layout), 4))
    return _pdg_vjp(seq_text, controls, weights, free=free, **kwargs)


def signal_table(
    seq_text: str,
    b1: np.ndarray,
    b0_hz: np.ndarray,
    *,
    field_t: float = 7.0,
    cycles: int = 0,
    **tissue_kwargs,
) -> np.ndarray:
    """Zero-copy parallel Bloch / two-pool MT signal evaluation over `(b1, b0_hz)` pairs.

    Returns a complex128 array of shape `(n_fields, n_readouts)`.
    """
    lib = _load_lib()
    b1_a = _f64(b1).ravel()
    b0_a = _f64(b0_hz).ravel()
    if b1_a.shape != b0_a.shape or b1_a.size == 0:
        raise ValueError("b1 and b0_hz must be non-empty 1D arrays of equal length")
    if cycles < 0:
        raise ValueError("cycles must be >= 0 (0 = auto steady state)")
    raw = seq_text.encode("utf-8")
    tis = _make_tissue(**tissue_kwargs)
    err = ctypes.create_string_buffer(1024)
    n_read = ctypes.c_size_t(0)
    q_req = _FfiSignalTableReq(
        seq_text=raw,
        field_t=float(field_t),
        tissue=ctypes.pointer(tis),
        n_fields=0,
        b1=None,
        b0_hz=None,
        cycles=int(cycles),
        out_readout_capacity=0,
        out_readouts=ctypes.pointer(n_read),
        out_transverse=None,
    )
    if (rc := lib.vlab_ffi_signal_table(ctypes.byref(q_req), err, len(err))) != 0:
        _raise_ffi_error(rc, err)
    nr = int(n_read.value)
    out_c = np.empty((b1_a.size, nr), dtype=np.complex128)
    req = _FfiSignalTableReq(
        seq_text=raw,
        field_t=float(field_t),
        tissue=ctypes.pointer(tis),
        n_fields=b1_a.size,
        b1=_ptr(b1_a),
        b0_hz=_ptr(b0_a),
        cycles=int(cycles),
        out_readout_capacity=nr,
        out_readouts=ctypes.pointer(n_read),
        out_transverse=_ptr(out_c.view(np.float64)),
    )
    if (rc := lib.vlab_ffi_signal_table(ctypes.byref(req), err, len(err))) != 0:
        _raise_ffi_error(rc, err)
    return out_c


def check_seq(
    seq_text: str,
    *,
    field_t: float = 7.0,
    coil: dict | str | None = None,
    joint_gradients: bool = False,
) -> dict[str, object]:
    """Fast in-process Pulseq safety screening without subprocess or JSON overhead."""
    lib = _load_lib()
    raw = seq_text.encode("utf-8")
    coil_bytes = _opt_json_bytes(coil)
    verdict = ctypes.c_int(-1)
    peak_b1 = ctypes.c_double(0.0)
    peak_g = ctypes.c_double(0.0)
    peak_s = ctypes.c_double(0.0)
    head_sar = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(1024)
    req = _FfiCheckReq(
        seq_text=raw,
        field_t=float(field_t),
        coil_json=coil_bytes,
        joint_gradients=1 if joint_gradients else 0,
        out_verdict=ctypes.pointer(verdict),
        out_peak_b1_ut=ctypes.pointer(peak_b1),
        out_peak_grad_mt_per_m=ctypes.pointer(peak_g),
        out_peak_slew_t_per_m_per_s=ctypes.pointer(peak_s),
        out_head_sar_w_per_kg=ctypes.pointer(head_sar),
    )
    if (rc := lib.vlab_ffi_check_seq(ctypes.byref(req), err, len(err))) != 0:
        _raise_ffi_error(rc, err)
    v_str = {0: "not_rejected", 2: "rejected", 3: "not_assessed"}.get(verdict.value, "unknown")
    return {
        "verdict": v_str,
        "verdict_code": int(verdict.value),
        "peak_b1_ut": float(peak_b1.value),
        "peak_grad_mt_per_m": float(peak_g.value),
        "peak_slew_t_per_m_per_s": float(peak_s.value),
        "head_sar_w_per_kg": float(head_sar.value),
    }


class PtxProblemHandle:
    """Reusable stateful handle for zero-overhead repeated pTx loss+gradient evaluation."""

    def __init__(
        self,
        xyz_m: np.ndarray,
        b0_hz: np.ndarray,
        hz_per_volt: np.ndarray,
        target_flip_deg: np.ndarray,
        samples: int,
        dt_s: float,
        *,
        weights: np.ndarray | None = None,
        grad_t_m: np.ndarray | None = None,
        objective: str = "magnitude-flip",
        penalties: dict | str | None = None,
        vops: dict | str | None = None,
        **tissue_kwargs,
    ) -> None:
        self._lib = _load_lib()
        self._handle = ctypes.c_void_p(0)
        xyz = _f64(xyz_m)
        b0 = _f64(b0_hz)
        sens = np.ascontiguousarray(hz_per_volt, dtype=np.complex128)
        flips = _f64(target_flip_deg)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or sens.ndim != 2:
            raise ValueError("xyz_m must have shape (N, 3) and hz_per_volt must have shape (N, C)")
        n, c = sens.shape
        self.samples = int(samples)
        self.channels = int(c)
        w = np.ones(n, dtype=np.float64) if weights is None else _f64(weights)
        g_arr = None if grad_t_m is None else _f64(grad_t_m)
        if b0.shape != (n,) or flips.shape != (n,) or w.shape != (n,):
            raise ValueError("invalid voxel, flip, or weight shapes for PtxProblemHandle")
        if g_arr is not None and g_arr.shape != (self.samples, 3):
            raise ValueError("grad_t_m must have shape (samples, 3)")
        obj_id = {"magnitude-flip": 0, "inversion": 1}.get(objective.lower())
        if obj_id is None:
            raise ValueError("objective must be 'magnitude-flip' or 'inversion'")
        tis = _make_tissue(**tissue_kwargs)
        err = ctypes.create_string_buffer(1024)
        pen_bytes = _opt_json_bytes(penalties)
        vop_bytes = _opt_json_bytes(vops)
        req = _FfiPtxEvalReq(
            n=n,
            samples=self.samples,
            channels=self.channels,
            dt_s=float(dt_s),
            tissue=ctypes.pointer(tis),
            xyz_m=_ptr(xyz),
            b0_hz=_ptr(b0),
            hz_per_volt=_ptr(_c128_as_f64(sens)),
            weights=_ptr(w),
            target_flip_deg=_ptr(flips),
            volts=None,
            grad_t_m=_ptr(g_arr) if g_arr is not None else None,
            objective_kind=obj_id,
            penalties_json=pen_bytes,
            vops_json=vop_bytes,
            out_loss=None,
            out_grad_volts=None,
        )
        rc = self._lib.vlab_ffi_ptx_problem_new(
            ctypes.byref(req), ctypes.byref(self._handle), err, len(err)
        )
        if rc != 0:
            _raise_ffi_error(rc, err)

    def eval(self, volts: np.ndarray) -> tuple[float, np.ndarray]:
        if not self._handle:
            raise VlabFfiError("PtxProblemHandle has been closed", "native_error")
        drv = np.ascontiguousarray(volts, dtype=np.complex128)
        if drv.shape != (self.samples, self.channels):
            raise ValueError(f"volts must have shape ({self.samples}, {self.channels})")
        loss = ctypes.c_double(0.0)
        grad_c = np.empty((self.samples, self.channels), dtype=np.complex128)
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.vlab_ffi_ptx_problem_eval(
            self._handle,
            _ptr(_c128_as_f64(drv)),
            ctypes.pointer(loss),
            _ptr(grad_c.view(np.float64)),
            err,
            len(err),
        )
        if rc != 0:
            _raise_ffi_error(rc, err)
        return float(loss.value), grad_c

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vlab_ffi_ptx_problem_free(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class PdgPreparedHandle:
    """Reusable pre-parsed Pulseq handle for repeated PDG RF-control VJP calls."""

    def __init__(self, seq_text: str, *, field_t: float = 7.0) -> None:
        self._lib = _load_lib()
        self._handle = ctypes.c_void_p(0)
        pulses = ctypes.c_size_t(0)
        readouts = ctypes.c_size_t(0)
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.vlab_ffi_pdg_prepared_new(
            seq_text.encode("utf-8"),
            float(field_t),
            ctypes.byref(pulses),
            ctypes.byref(readouts),
            ctypes.byref(self._handle),
            err,
            len(err),
        )
        if rc != 0:
            _raise_ffi_error(rc, err)
        self.pulses = int(pulses.value)
        self.readouts = int(readouts.value)
        self.field_t = float(field_t)
        self._seq_text = seq_text

    def _evaluate(self, controls, weights, free, settings):
        if not self._handle:
            raise VlabFfiError("PdgPreparedHandle has been closed", "native_error")
        if np.shape(controls) != (self.pulses, 2) or np.shape(weights) != (self.readouts,):
            raise ValueError(f"expected controls ({self.pulses}, 2) and weights ({self.readouts},)")
        return _pdg_vjp(
            "", controls, weights, free=free, field_t=self.field_t, prepared=self, **settings
        )

    def vjp(self, controls, weights, **settings) -> tuple[np.ndarray, np.ndarray]:
        """Like pdg_rf_vjp, without parsing the sequence again."""
        signal, grad, _ = self._evaluate(controls, weights, None, settings)
        return signal, grad

    def joint_vjp(self, controls, weights, free, **settings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Like pdg_vjp, with explicit interval deltas from pdg_layout."""
        if free is None:
            raise ValueError("supply one row per free interval")
        return self._evaluate(controls, weights, free, settings)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vlab_ffi_pdg_prepared_free(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def biot_savart_loop_array(
    xyz_m: np.ndarray,
    *,
    channels: int = 8,
    ring_radius_m: float = 0.14,
    loop_radius_m: float = 0.055,
    z_center_m: float = 0.0,
    segments_per_loop: int = 48,
    wire_radius_m: float = 1e-3,
    rf_wavelength_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy 3D Biot-Savart `(B1+, B1-)` maps in tesla for a circular loop array.

    Returns `(b1_plus, b1_minus)` complex128 arrays of shape `(N, channels)`.
    """
    lib = _load_lib()
    xyz = _f64(xyz_m)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_m must have shape (N, 3)")
    if int(channels) <= 0:
        raise ValueError("channels must be > 0")
    n = xyz.shape[0]
    b1p = np.empty((n, int(channels)), dtype=np.complex128)
    b1m = np.empty((n, int(channels)), dtype=np.complex128)
    err = ctypes.create_string_buffer(1024)
    req = _FfiBiotSavartReq(
        channels=int(channels),
        ring_radius_m=float(ring_radius_m),
        loop_radius_m=float(loop_radius_m),
        z_center_m=float(z_center_m),
        segments_per_loop=int(segments_per_loop),
        wire_radius_m=float(wire_radius_m),
        rf_wavelength_m=float(rf_wavelength_m),
        n_points=n,
        xyz_m=_ptr(xyz),
        out_b1_plus=_ptr(b1p.view(np.float64)),
        out_b1_minus=_ptr(b1m.view(np.float64)),
    )
    rc = lib.vlab_ffi_biot_savart_loop_array(ctypes.byref(req), err, len(err))
    if rc != 0:
        _raise_ffi_error(rc, err)
    return b1p, b1m


# Short convenience aliases matching the Rust FFI symbols
pdg_seq = pdg_simulate
ptx_eval = ptx_eval_grad

__all__ = [
    "PdgPreparedHandle",
    "PtxProblemHandle",
    "biot_savart_loop_array",
    "check_seq",
    "find_library",
    "library_path",
    "pdg_layout",
    "pdg_rf_vjp",
    "pdg_seq",
    "pdg_simulate",
    "pdg_vjp",
    "ptx_eval",
    "ptx_eval_grad",
    "ptx_excite",
    "signal_table",
    "trajectory_encode",
]
