"""PyTorch autograd interface to the vlab PDG solver (CPU and Apple Silicon MPS).

Supports first- and second-order derivatives (`create_graph=True`, HVP, and Hessians):
- `projection`: real part of `weights.H @ signal` (fixed cycles, automatic equilibrium, slice selection).
- `signal`: full complex readout vector (fixed cycles, automatic equilibrium `cycles=0`, and slice selection).
- `hvp`: direct Hessian-vector product of `projection` via central directional derivative of VJP.
- `image_pdg`: end-to-end differentiable 2D/3D multi-coil k-space synthesis across non-spoiled PDG
  coherence pathways for MRzero-style sequence + reconstruction co-optimization.
"""

from contextlib import nullcontext

import numpy as np
import torch

from ._errors import VlabFfiError
from .ffi import PdgPreparedHandle, _pdg_vjp, pdg_rf_vjp, pdg_vjp


def _check(controls, free, weights=None):
    for x in (controls, weights, free):
        if x is None:
            continue
        if x.device.type not in ("cpu", "mps") or x.layout != torch.strided:
            raise ValueError("PDG expects dense CPU or Apple Silicon MPS tensors")
        if x.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            raise ValueError("PDG expects floating point controls and real or complex weights")
    if controls.is_complex() or (free is not None and free.is_complex()):
        raise ValueError("PDG controls must be real")


def _to_cpu_numpy(tensor):
    return tensor.detach().resolve_conj().resolve_neg().to("cpu").numpy()


def _from_cpu_numpy(arr, device, dtype):
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if device.type == "mps":
        # Apple Silicon MPS uses float32/complex64 natively.
        if dtype == torch.float64:
            dtype = torch.float32
        elif dtype == torch.complex128:
            dtype = torch.complex64
    return t.to(device=device, dtype=dtype)


def _eval_vjp_np(text, rf_np, seed_np, free_np, settings):
    if isinstance(text, PdgPreparedHandle):
        if text._handle:
            if settings.get("field_t", text.field_t) != text.field_t:
                raise ValueError("field_t does not match prepared sequence")
            opts = {k: v for k, v in settings.items() if k != "field_t"}
            if free_np is None:
                s, g_rf = text.vjp(rf_np, seed_np, **opts)
                return s, g_rf, None
            return text.joint_vjp(rf_np, seed_np, free_np, **opts)
        # Handle was closed before a second-order backward pass: fall back to captured text.
        seq_str = getattr(text, "_seq_text", None)
        if seq_str is None:
            raise VlabFfiError("PdgPreparedHandle has been closed", "native_error")
        opts = {"field_t": text.field_t, **settings}
        if free_np is None:
            s, g_rf = pdg_rf_vjp(seq_str, rf_np, seed_np, **opts)
            return s, g_rf, None
        return pdg_vjp(seq_str, rf_np, seed_np, free_np, **opts)
    if free_np is None:
        s, g_rf = pdg_rf_vjp(text, rf_np, seed_np, **settings)
        return s, g_rf, None
    return pdg_vjp(text, rf_np, seed_np, free_np, **settings)


class _PdgVjpOp(torch.autograd.Function):
    """Differentiable VJP node enabling second-order derivatives (double-backward, HVP, Hessian)
    for both `projection` and `signal` via exact central directional derivative of the native VJP."""

    @staticmethod
    def forward(ctx, text, controls, weights, free, settings, eps):
        dev = controls.device
        rf = _to_cpu_numpy(controls).astype(np.float64, copy=False)
        seed = _to_cpu_numpy(weights).astype(np.complex128, copy=False)
        fr = None if free is None else _to_cpu_numpy(free).astype(np.float64, copy=False)
        sig_np, g_rf, g_fr = _eval_vjp_np(text, rf, seed, fr, settings)
        ctx.text = text
        ctx.settings = dict(settings)
        ctx.eps = float(eps)
        ctx.dev = dev
        ctx.rf_dtype = controls.dtype
        ctx.w_dtype = weights.dtype
        ctx.w_complex = weights.is_complex()
        ctx.free_dtype = None if free is None else free.dtype
        ctx.save_for_backward(
            controls.detach(),
            weights.detach(),
            torch.empty(0) if free is None else free.detach(),
        )
        ctx.has_free = free is not None
        g_rf_t = _from_cpu_numpy(g_rf, dev, controls.dtype)
        g_fr_t = (
            torch.zeros(0, device=dev, dtype=controls.dtype)
            if g_fr is None
            else _from_cpu_numpy(g_fr, dev, free.dtype)
        )
        sig_t = _from_cpu_numpy(
            sig_np, dev, torch.complex128 if dev.type == "cpu" else torch.complex64
        )
        return g_rf_t, g_fr_t, sig_t

    @staticmethod
    def backward(ctx, v_rf_t, v_fr_t, v_sig_t):
        controls, weights, free_saved = ctx.saved_tensors
        rf = _to_cpu_numpy(controls).astype(np.float64, copy=False)
        seed = _to_cpu_numpy(weights).astype(np.complex128, copy=False)
        fr = _to_cpu_numpy(free_saved).astype(np.float64, copy=False) if ctx.has_free else None

        v_rf = (
            np.zeros_like(rf)
            if v_rf_t is None
            else _to_cpu_numpy(v_rf_t).astype(np.float64, copy=False)
        )
        v_fr = (
            None
            if not ctx.has_free
            else (
                np.zeros_like(fr)
                if v_fr_t is None
                else _to_cpu_numpy(v_fr_t).astype(np.float64, copy=False)
            )
        )

        # 1. Hessian-vector product w.r.t. (rf, free) along (v_rf, v_fr) via central difference of VJP.
        norm_sq = float(np.sum(v_rf * v_rf)) + (0.0 if v_fr is None else float(np.sum(v_fr * v_fr)))
        h_rf = np.zeros_like(rf)
        h_fr = None if fr is None else np.zeros_like(fr)
        d_w = np.zeros_like(seed)
        if norm_sq > 0.0:
            step = ctx.eps / np.sqrt(norm_sq)
            sp, g_rf_p, g_fr_p = _eval_vjp_np(
                ctx.text,
                rf + step * v_rf,
                seed,
                None if fr is None else fr + step * v_fr,
                ctx.settings,
            )
            sm, g_rf_m, g_fr_m = _eval_vjp_np(
                ctx.text,
                rf - step * v_rf,
                seed,
                None if fr is None else fr - step * v_fr,
                ctx.settings,
            )
            inv = 0.5 / step
            h_rf += (g_rf_p - g_rf_m) * inv
            if h_fr is not None:
                h_fr += (g_fr_p - g_fr_m) * inv
            # Mixed derivative d/dw [ (d(Re(w^H s))/dx) . v ] = ds/dx . v
            d_w += (sp - sm) * inv

        # 2. Contribution from upstream gradient on `sig_t` (if used)
        if v_sig_t is not None and torch.any(v_sig_t != 0):
            vs = _to_cpu_numpy(v_sig_t).astype(np.complex128, copy=False)
            _, grf_s, gfr_s = _eval_vjp_np(ctx.text, rf, vs, fr, ctx.settings)
            h_rf += grf_s
            if h_fr is not None and gfr_s is not None:
                h_fr += gfr_s

        d_w_out = _from_cpu_numpy(d_w if ctx.w_complex else d_w.real, ctx.dev, ctx.w_dtype)
        return (
            None,
            _from_cpu_numpy(h_rf, ctx.dev, ctx.rf_dtype),
            d_w_out,
            None if h_fr is None else _from_cpu_numpy(h_fr, ctx.dev, ctx.free_dtype),
            None,
            None,
        )


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, text, controls, weights, free, settings, eps):
        _check(controls, free, weights)
        dev = controls.device
        rf = _to_cpu_numpy(controls).astype(np.float64, copy=False)
        seed = _to_cpu_numpy(weights).astype(np.complex128, copy=False)
        fr = None if free is None else _to_cpu_numpy(free).astype(np.float64, copy=False)
        sig_np, g_rf_np, g_fr_np = _eval_vjp_np(text, rf, seed, fr, settings)
        s = _from_cpu_numpy(
            sig_np, dev, torch.complex128 if dev.type == "cpu" else torch.complex64
        )
        dw = (s if weights.is_complex() else s.real).to(weights.dtype)
        g_rf_t = _from_cpu_numpy(g_rf_np, dev, controls.dtype)
        g_fr_t = (
            torch.empty(0, device=dev, dtype=controls.dtype)
            if g_fr_np is None
            else _from_cpu_numpy(g_fr_np, dev, free.dtype)
        )
        ctx.text = text
        ctx.settings = dict(settings)
        ctx.eps = float(eps)
        ctx.has_free = free is not None
        ctx.save_for_backward(
            controls,
            weights,
            torch.empty(0, device=dev, dtype=controls.dtype) if free is None else free,
            g_rf_t,
            dw,
            g_fr_t,
        )
        return torch.vdot(weights.to(s.dtype), s).real

    @staticmethod
    def backward(ctx, upstream):
        controls, weights, free_saved, g_rf_cached, dw_cached, g_fr_cached = ctx.saved_tensors
        free = free_saved if ctx.has_free else None
        if not torch.is_grad_enabled():
            return (
                None,
                upstream * g_rf_cached,
                upstream * dw_cached,
                None if free is None else upstream * g_fr_cached,
                None,
                None,
            )
        g_rf, g_fr, s = _PdgVjpOp.apply(
            ctx.text, controls, weights, free, ctx.settings, ctx.eps
        )
        dw = (s if weights.is_complex() else s.real).to(weights.dtype)
        return (
            None,
            upstream * g_rf,
            upstream * dw,
            None if free is None else upstream * g_fr,
            None,
            None,
        )


def projection(seq_text, controls, weights, free=None, *, eps=1e-5, **settings):
    """Real part of weights.H @ signal, supporting first- and second-order autograd (HVP/Hessian).

    Inputs may reside on CPU or Apple Silicon MPS. Controls and optional interval deltas have the
    same shapes and units as in vlab.ffi.pdg_vjp.
    """
    return _Projection.apply(seq_text, controls, weights, free, settings, eps)


class _Signal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, text, controls, free, settings, eps):
        _check(controls, free)
        dev = controls.device
        ctx.dev = dev
        ctx.text = text
        ctx.settings = dict(settings)
        ctx.eps = float(eps)
        ctx.has_free = free is not None
        ctx.rf_dtype = controls.dtype
        ctx.free_dtype = None if free is None else free.dtype
        ctx.save_for_backward(
            controls, torch.empty(0, device=dev, dtype=controls.dtype) if free is None else free
        )
        rf = _to_cpu_numpy(controls).astype(np.float64, copy=False)
        delta = None if free is None else _to_cpu_numpy(free).astype(np.float64, copy=False)

        needs_direct_vjp = (settings.get("cycles", 1) == 0) or (
            settings.get("slice_samples", 0) not in (0, None)
        )
        ctx.needs_direct_vjp = needs_direct_vjp
        ctx.tape = None
        source = (
            nullcontext(text)
            if isinstance(text, PdgPreparedHandle)
            else PdgPreparedHandle(text, field_t=settings.get("field_t", 7.0))
        )
        with source as h:
            if not h._handle:
                raise VlabFfiError("PdgPreparedHandle has been closed", "native_error")
            if settings.get("field_t", h.field_t) != h.field_t:
                raise ValueError("field_t does not match prepared sequence")
            if needs_direct_vjp:
                zero_w = np.zeros(h.readouts, dtype=np.complex128)
                values, _, _ = _eval_vjp_np(text, rf, zero_w, delta, settings)
            else:
                values, ctx.tape = _pdg_vjp(
                    "",
                    rf,
                    np.zeros(h.readouts, dtype=np.complex128),
                    free=delta,
                    prepared=h,
                    deferred=True,
                    **settings,
                )
        out_dtype = torch.complex128 if dev.type == "cpu" else torch.complex64
        return _from_cpu_numpy(values, dev, out_dtype)

    @staticmethod
    def backward(ctx, upstream):
        controls, free_saved = ctx.saved_tensors
        free = free_saved if ctx.has_free else None
        if not torch.is_grad_enabled() and ctx.tape is not None:
            seed = _to_cpu_numpy(upstream).astype(np.complex128, copy=False)
            rf_g, free_g = ctx.tape.backward(seed)
            return (
                None,
                _from_cpu_numpy(rf_g, ctx.dev, ctx.rf_dtype),
                None if free_g is None else _from_cpu_numpy(free_g, ctx.dev, ctx.free_dtype),
                None,
                None,
            )
        g_rf, g_fr, _ = _PdgVjpOp.apply(
            ctx.text, controls, upstream, free, ctx.settings, ctx.eps
        )
        return None, g_rf, None if free is None else g_fr, None, None


def signal(seq_text, controls, free=None, *, eps=1e-5, **settings):
    """Return complex readouts with first- and second-order autograd on CPU or Apple Silicon MPS.

    Supports fixed cycle counts, automatic equilibrium (`cycles=0`), slice-selective pulses,
    `create_graph=True`, Hessian-vector products, and Hessians.
    """
    return _Signal.apply(seq_text, controls, free, settings, eps)


def hvp(seq_text, controls, weights, v_controls, free=None, v_free=None, eps=1e-5, **settings):
    """Direct second-order Hessian-vector product of `projection(seq_text, controls, weights, free)`.

    Returns `(grad_rf, hvp_rf)` if `free is None`, else `(grad_rf, grad_free, hvp_rf, hvp_free)`.
    """
    rf = controls.detach().clone().requires_grad_(True)
    fr = None if free is None else free.detach().clone().requires_grad_(True)
    y = projection(seq_text, rf, weights, fr, eps=eps, **settings)
    if fr is None:
        (g_rf,) = torch.autograd.grad(y, (rf,), create_graph=True)
        (hv_rf,) = torch.autograd.grad(g_rf, (rf,), grad_outputs=v_controls)
        return g_rf.detach(), hv_rf.detach()
    g_rf, g_fr = torch.autograd.grad(y, (rf, fr), create_graph=True)
    hv_rf, hv_fr = torch.autograd.grad((g_rf, g_fr), (rf, fr), grad_outputs=(v_controls, v_free))
    return g_rf.detach(), g_fr.detach(), hv_rf.detach(), hv_fr.detach()


def image_pdg(
    seq_text,
    controls,
    free,
    positions_m,
    m0,
    t1_s,
    t2_s,
    k_per_m,
    coil_maps=None,
    b0_hz=None,
    b1_rel=None,
    **settings,
):
    """End-to-end differentiable 2D/3D multi-coil PDG k-space synthesis in PyTorch (CPU or Mac MPS).

    Combines exact non-spoiled PDG contrast dynamics (via `signal(...)`) per unique
    `(t1_s, t2_s, b1_rel, b0_hz)` tissue/field cell with differentiable spatial encoding
    `exp(-i 2 pi k_per_m . positions_m)` and multi-coil receive sensitivity maps `coil_maps`.

    Args:
        seq_text: Pulseq `.seq` string or open `PdgPreparedHandle`.
        controls: `[n_rf, 2]` tensor `[scale, phase_rad]` (may require grad).
        free: optional `[n_free, 4]` tensor `[dt_s, dkx, dky, dkz]` (may require grad).
        positions_m: `[n_voxels, 3]` tensor of voxel centres in metres.
        m0: `[n_voxels]` tensor of proton densities.
        t1_s, t2_s: `[n_voxels]` tensors of relaxation times in seconds.
        k_per_m: `[n_readouts, 3]` tensor of k-space coordinates in cycles/m (may require grad!).
        coil_maps: optional `[n_coils, n_voxels]` complex tensor of receive sensitivities.
        b0_hz, b1_rel: optional `[n_voxels]` tensors of off-resonance (Hz) and relative B1+.
    Returns:
        Complex k-space tensor of shape `[n_readouts, n_coils]`.
    """
    dev = controls.device
    cdtype = torch.complex128 if dev.type == "cpu" else torch.complex64
    rdtype = torch.float64 if dev.type == "cpu" else torch.float32
    pos = positions_m.to(device=dev, dtype=rdtype)
    m0_t = m0.to(device=dev, dtype=rdtype)
    k_t = k_per_m.to(device=dev, dtype=rdtype)
    n_vox = pos.shape[0]
    b0_np = np.zeros(n_vox) if b0_hz is None else _to_cpu_numpy(b0_hz).astype(np.float64)
    b1_np = np.ones(n_vox) if b1_rel is None else _to_cpu_numpy(b1_rel).astype(np.float64)
    t1_np = _to_cpu_numpy(t1_s).astype(np.float64)
    t2_np = _to_cpu_numpy(t2_s).astype(np.float64)

    # Group active voxels by unique (t1, t2, b1, b0) so identical cells share one PDG pass.
    groups: dict[tuple[float, float, float, float], list[int]] = {}
    for idx in range(n_vox):
        if float(m0_t[idx]) <= 0.0:
            continue
        key = (float(t1_np[idx]), float(t2_np[idx]), float(b1_np[idx]), float(b0_np[idx]))
        groups.setdefault(key, []).append(idx)

    # Spatial phase matrix E[r, v] = exp(-i 2 pi k_r . r_v)
    phase = (-2.0 * np.pi) * (k_t @ pos.T)
    enc = torch.polar(torch.ones_like(phase), phase).to(cdtype)
    coils_t = (
        torch.ones((1, n_vox), device=dev, dtype=cdtype)
        if coil_maps is None
        else coil_maps.to(device=dev, dtype=cdtype)
    )
    n_read = k_t.shape[0]
    n_coils = coils_t.shape[0]
    kspace = torch.zeros((n_read, n_coils), device=dev, dtype=cdtype)

    base_b1 = settings.get("b1", 1.0)
    base_b0 = settings.get("b0_hz", 0.0)
    for (t1_v, t2_v, b1_v, b0_v), idxs in groups.items():
        cell_set = dict(settings)
        cell_set["t1_s"] = t1_v
        cell_set["t2_s"] = t2_v
        cell_set["b1"] = base_b1 * b1_v
        cell_set["b0_hz"] = base_b0 + b0_v
        s_cell = signal(seq_text, controls, free, **cell_set).to(cdtype)  # [n_read]
        idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
        # Spatial weight A_cell[r, c] = sum_{v in cell} enc[r, v] * m0[v] * coils[c, v]
        w_vc = (coils_t[:, idx_t] * m0_t[idx_t].unsqueeze(0)).T  # [n_cell, n_coils]
        a_rc = enc[:, idx_t] @ w_vc  # [n_read, n_coils]
        kspace = kspace + a_rc * s_cell.unsqueeze(1)
    return kspace
