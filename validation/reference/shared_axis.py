"""Spatial quadrature for the shared RF axis in the post hoc follow-up.

Use the same longitudinal source, RF polynomial and signed gaps as the
original integral. Instead of interpolating the sinc, integrate both RF
gradients AND the current readout at the same Gauss--Legendre position.
Sum all time orders before averaging the one static Cauchy frequency.
"""

import numpy as np
import voxel_integral as exact
from scipy import fft
from scipy.special import roots_legendre


class Spatial:
    """One bounded cache per signal calculation. Coordinates are fractions of the box."""

    def __init__(self, degree):
        if type(degree) is not int or not 1 <= degree <= 256:
            raise ValueError("invalid spatial quadrature order")
        nodes, weights = roots_legendre(degree)
        self.phase = (1j * np.pi) * nodes
        self.weights = weights / 2
        self.tables = {}
        self.remaining = 96 * 1024**2

    def phase_table(self, length, cycles):
        key = (length, cycles)
        if key in self.tables:
            return self.tables[key]
        if length * len(self.weights) > 4_194_304:
            raise ValueError("spatial phase table too large")
        table = np.exp(np.outer(self.phase * cycles, exact.grid(length)))
        if table.nbytes <= self.remaining:
            self.tables[key] = table
            self.remaining -= table.nbytes
        return table

    def __call__(self, groups, delay, k, step, width, degree, basis):
        varying = [key for key in groups if key != exact.ZERO]
        if len(varying) < 2:
            return exact.average(groups, delay, k, step, width, degree, basis)
        if len(varying) != 2 or varying[0][0] != varying[1][0]:
            raise NotImplementedError("expected one common axis for two RF gradients")
        axis = varying[0][0]
        if axis not in range(3) or any(not np.isfinite(g) for _, g in varying):
            raise ValueError("invalid RF direction")
        weight = np.exp(np.outer(k[:, axis], self.phase)) * self.weights
        for j in range(3):
            if j != axis:
                weight *= np.sinc(k[:, j, None])
        # A long interval of fixed sign allows the characteristic function
        # of the frequency to be split into one factor per RF gradient.
        radius = (step / 2) * sum(len(a) - 1 for a in groups.values())
        if width * radius > 300:
            raise ValueError("frequency support too large")
        sign = 1 if delay.min() >= radius else -1 if delay.max() <= -radius else 0
        if width and sign:
            groups = {g: a * np.exp(-sign * width * step * exact.grid(len(a))) for g, a in groups.items()}
            weight *= np.exp(-width * np.abs(delay))[:, None]
            width = 0.0
        a, b = (groups[key] for key in varying)
        u, v = (self.phase_table(len(groups[key]), key[1] * step) for key in varying)
        static = groups.get(exact.ZERO)
        if not width:
            p = np.einsum("ni,i->n", u, a) * np.einsum("ni,i->n", v, b)
            if static is not None:
                p *= static.sum()
            return np.einsum("in,n->i", weight, p)
        # When the readout moment is constant on the shared axis,
        # integrate over this axis in Fourier space before transforming
        # back. Otherwise each position contributes its own ADC phase.
        n = len(a) + len(b) - 1
        size = fft.next_fast_len(n)
        shift = delay / step
        rate = width * step
        constant = np.ptp(k[:, axis]) < 1e-12
        if constant:
            spatial = self.weights * np.exp(k[0, axis] * self.phase)
            spectrum = np.zeros(size, complex)
        else:
            result = np.zeros(len(delay), complex)
        batch = max(1, min(16, 262144 // size))
        for i in range(0, len(self.weights), batch):
            rows = slice(i, i + batch)
            h = fft.fft(u[rows] * a, size)
            h *= fft.fft(v[rows] * b, size)
            if constant:
                spectrum += np.einsum("ik,i->k", h, spatial[rows])
            else:
                for pos, coefficients in enumerate(fft.ifft(h), i):
                    merged = coefficients[:n]
                    if static is not None:
                        merged = exact.combine([merged, static])
                    result += weight[:, pos] * exact.cauchy(merged, shift, rate)
        if not constant:
            return result
        merged = fft.ifft(spectrum)[:n]
        if static is not None:
            merged = exact.combine([merged, static])
        output = exact.cauchy(merged, shift, rate)
        for j in range(3):
            if j != axis:
                output *= np.sinc(k[:, j])
        return output


def signal(cycle, task, step, degree=96):
    return exact.signal(cycle, task, step, path_average=Spatial(degree))
