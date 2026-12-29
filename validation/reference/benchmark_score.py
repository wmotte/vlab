"""Agreement of complex ADC vectors in the single-pool solver comparisons.

An empty, malformed or non-finite answer is never a measured zero error.
The older adversarial search uses a different floor and a noise-weighted phase.
"""

from dataclasses import dataclass

import numpy as np

FLOOR = 1e-3  # M0, fixed in the two rounds.


def vector(value, name, *, real=False):
    x = np.asarray(value)
    kinds = "iuf" if real else "iufc"
    if x.ndim != 1 or not x.size or x.dtype.kind not in kinds or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a non-empty vector of finite {'real ' if real else ''}numbers")
    return x.astype(np.float64 if real else np.complex128, copy=False)


def spin_task(task):
    """Inputs common to the external single-water-pool comparisons (seconds, Hz)."""
    if type(task["cycles"]) is not int or task["cycles"] < 1:
        raise ValueError("expected a positive cycle count")
    for key in ("t1", "t2", "t2star", "b0", "b1"):
        v = np.asarray(task[key])
        if v.ndim or v.dtype.kind not in "iuf" or not np.isfinite(v):
            raise ValueError(f"{key} must be a finite real number")
    if min(task["t1"], task["t2"], task["t2star"]) <= 0 or task["t2star"] > task["t2"]:
        raise ValueError("invalid relaxation times")
    if task["b1"] < 0:
        raise ValueError("expected a nonnegative transmit scale")


def sized(want, *, floor=FLOOR):
    if (
        not np.isscalar(floor)
        or np.asarray(floor).dtype.kind not in "iuf"
        or not np.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError("the scale floor must be finite and positive")
    size = np.abs(vector(want, "reference"))
    if not np.isfinite(size).all():
        raise ValueError("non-finite reference magnitude")
    return np.maximum(size, max(0.1 * size.max(), floor))


def uncertainty(error, shape):
    se = np.asarray(error)
    if (
        se.shape not in ((), shape)
        or se.dtype.kind not in "iuf"
        or not np.isfinite(se).all()
        or np.any(se < 0)
    ):
        raise ValueError("expected finite nonnegative standard errors, one per sample or a scalar")
    return se.astype(np.float64, copy=False)


def times_match(times, expected):
    a, b = (vector(t, "sample times", real=True) for t in (times, expected))
    return (
        a.shape == b.shape
        and a[0] >= 0
        and b[0] >= 0
        and np.all(np.diff(a) > 0)
        and np.all(np.diff(b) > 0)
        and np.max(np.abs(a - b)) <= 1e-6
    )


@dataclass(frozen=True)
class Score:
    adjusted: float  # protocol primary measure
    scaled: float  # same denominator without the SE subtraction
    absolute: float  # M0
    rotation: complex


def compare(found, want, error=0.0, *, rotation=None, floor=FLOOR):
    """One unit phase for all samples in the design. Supply it to disable the least-squares fit."""
    a, b = vector(found, "answer"), vector(want, "reference")
    if a.shape != b.shape:
        raise ValueError("different numbers of ADC samples")
    scale = sized(b, floor=floor)
    se = uncertainty(error, b.shape)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if rotation is None:
            dot = np.vdot(a, b)
            rotation = dot / abs(dot) if dot else 1.0
        if not np.isscalar(rotation) or not np.isfinite(rotation) or abs(abs(rotation) - 1) > 1e-12:
            raise ValueError("expected a finite unit phase")
        difference = np.abs(rotation * a - b)
        adjusted = (difference - 3 * se) / scale
        raw = difference / scale
    if not np.isfinite(adjusted).all() or not np.isfinite(raw).all():
        raise ValueError("non-finite ADC error")
    return Score(
        max(0.0, float(adjusted.max())), float(raw.max()), float(difference.max()), complex(rotation)
    )


def off(found, want, error=0.0):
    """Largest scaled difference beyond three reference standard errors after one global rotation."""
    return compare(found, want, error).adjusted
