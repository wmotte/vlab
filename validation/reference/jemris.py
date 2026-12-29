"""The answer of JEMRIS to a design of `fair.py`, block by block from the Pulseq file.

JEMRIS writes Pulseq files but does not read them. Every block becomes an atomic sequence with the
same pulse, gradients and samples, as waveforms from files. JEMRIS adapts its time steps itself;
the user only chooses the spins. It turns spins clockwise and adds pulse phases anticlockwise, so
the main field changes sign here, as for KomaMRI and MRzero.

`JEMRIS` names the program, built from version 2.9.2 without changes to its calculation.
"""

import os
import subprocess
import tempfile
import warnings
from math import ceil
from pathlib import Path

import h5py
import numpy as np
import pypulseq as pp
from benchmark_score import spin_task, times_match, vector

TURN = 2 * np.pi * 1e-3  # from Hz to rad/ms


def ms(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid event timing")
    return repr(1e3 * float(seconds))


def polar(signal):
    """Size with a sign, and a phase without jumps of half a turn."""
    signal = vector(signal, "RF waveform")
    mag = np.abs(signal)
    if not np.isfinite(mag).all():
        raise ValueError("non-finite RF magnitude")
    full = mag > 1e-9 * mag.max()
    if not full.any():
        return np.zeros_like(mag), np.zeros_like(mag)
    # A zero sample has no phase. Fill from the closest nonzero sample,
    # choosing the earlier one at a tie. Avoid the quadratic distance table.
    i = np.arange(len(signal))
    left = np.maximum.accumulate(np.where(full, i, -len(i)))
    right = np.minimum.accumulate(np.where(full, i, 2 * len(i))[::-1])[::-1]
    near = np.where(i - left <= right - i, left, right)
    phase = np.unwrap(2 * np.angle(signal[near])) / 2
    return (signal * np.exp(-1j * phase)).real, phase


def stored(folder, name, *columns):
    data = np.asarray(columns, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] < 2
        or not np.isfinite(data).all()
        or data[0, 0] < 0
        or np.any(np.diff(data[0]) <= 0)
    ):
        raise ValueError("invalid external waveform or sample times")
    with h5py.File(folder / name, "w") as f:
        f["extpulse"] = data
    return name


def pulse(rf, b1, folder, name, shift=0.0):
    t, shape = np.asarray(rf.t), np.asarray(rf.signal) * np.exp(1j * rf.phase_offset)
    size, phase = polar(shape)
    # For the rotation check only the phase column may change.
    if shift:
        phase = phase + shift
    if t.shape != shape.shape or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("expected one increasing time per RF sample")
    # Extend centred samples to the event edges. Block pulses already
    # supply both endpoints, even when they have only two samples.
    if not np.isfinite(rf.shape_dur) or t[0] < 0 or t[-1] > rf.shape_dur + 1e-12:
        raise ValueError("RF samples outside the pulse")
    pad = (int(t[0] > 1e-12), int(t[-1] < rf.shape_dur - 1e-12))
    if any(pad):
        t = np.pad(t, pad, constant_values=(0, rf.shape_dur))
        size, phase = (np.pad(v, pad, mode="edge") for v in (size, phase))
    file = stored(folder, name + ".h5", 1e3 * t, b1 * TURN * size, phase)
    return f'<EXTERNALRFPULSE Name="{name}" Filename="{file}" Interpolate="1" InitialDelay="{ms(rf.delay)}"/>'


def gradient(g, axis, folder, name):
    if g.type == "trap":
        t = np.cumsum([0, g.rise_time, g.flat_time, g.fall_time])
        size = g.amplitude * np.array([0, 1, 1, 0])
        keep = [0, 1, 3] if g.flat_time == 0 else [0, 1, 2, 3]
        t, size = t[keep], size[keep]
    else:
        t, size = np.asarray(g.tt), np.asarray(g.waveform)
    file = stored(folder, name + ".h5", 1e3 * t, TURN * 1e-3 * size)  # rad/ms per mm
    return (
        f'<EXTERNALGRADPULSE Name="{name}" Axis="G{axis.upper()}" Filename="{file}" Interpolate="1" '
        f'InitialDelay="{ms(g.delay)}"/>'
    )


def translate(file, b1, cycles, folder, *, with_times=False, shift=0.0, stops=None, full_precision=False):
    """Write the sequence and optionally return the ADC times of every cycle, in seconds."""
    if type(cycles) is not int or cycles < 1 or not np.isfinite(b1) or b1 < 0:
        raise ValueError("invalid cycle count or transmit field")
    if not np.isfinite(shift):
        raise ValueError("expected a finite RF phase shift")
    if stops is not None:
        region, step_us = stops
        if region not in ("rf", "gr", "all") or type(step_us) is not int or step_us < 1:
            raise ValueError("invalid integration stops")
    seq = pp.Sequence()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Reproduce the standard PyPulseq read path of the archived comparisons.
        # The rotation diagnostic also uses files with 17-digit phase offsets.
        seq.read(str(file), remove_duplicates=not full_precision)
    size = np.asarray(seq.definitions.get("VoxelSize", []))
    span = np.asarray(seq.definitions.get("VoxelSpan", [1, 1, 1]))
    if (
        size.shape != (3,)
        or not np.allclose(size, 1e-3, atol=1e-12, rtol=0)
        or not np.array_equal(span, np.ones(3))
    ):
        raise ValueError("this benchmark expects one 1 mm isotropic voxel")
    atoms, windows, elapsed = [], [], 0.0
    for n in seq.block_events:
        block, parts = seq.get_block(n), []
        if block.rf is not None:
            if block.rf.freq_offset or getattr(block.rf, "freq_ppm", 0) or getattr(block.rf, "phase_ppm", 0):
                raise ValueError("RF carrier offsets are outside this comparison")
            parts.append(pulse(block.rf, b1, folder, f"R{n}", shift))
        for axis in "xyz":
            g = getattr(block, "g" + axis)
            if g is not None:
                parts.append(gradient(g, axis, folder, f"G{axis}{n}"))
        if block.adc is not None:
            a = block.adc
            if (
                a.freq_offset
                or a.phase_offset
                or getattr(a, "freq_ppm", 0)
                or getattr(a, "phase_ppm", 0)
                or np.any(getattr(a, "phase_modulation", 0))
            ):
                raise ValueError("receiver offsets or modulations are outside this comparison")
            windows.append(elapsed + a.delay + (np.arange(a.num_samples) + 0.5) * a.dwell)
            parts.append(
                f'<EMPTYPULSE Name="S{n}" Duration="{ms(a.num_samples * a.dwell)}" '
                f'InitialDelay="{ms(a.delay)}" ADCs="{a.num_samples}"/>'
            )
        parts.append(f'<EMPTYPULSE Name="T{n}" Duration="{ms(seq.block_durations[n])}"/>')
        # Optional diagnostic only. ADCFlag=0 requests solver stops without acquisition.
        if stops is not None and (
            region == "all"
            or (region == "rf" and block.rf is not None)
            or (region == "gr" and any(getattr(block, "g" + a) is not None for a in "xyz"))
        ):
            length = ms(seq.block_durations[n])
            count = ceil(float(length) * 1000 / step_us)
            parts.append(f'<EMPTYPULSE Name="Step{n}" Duration="{length}" ADCs="{count}" ADCFlag="0"/>')
        atoms.append(f'<ATOMICSEQUENCE Name="A{n}">{"".join(parts)}</ATOMICSEQUENCE>')
        elapsed += seq.block_durations[n]
    if not windows:
        raise ValueError("the comparison requires an ADC event")
    times = np.concatenate(windows)
    if not times_match(times, times) or times[-1] > elapsed:
        raise ValueError("invalid readout times")
    (folder / "seq.xml").write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n<Parameters Name="P"><ConcatSequence '
        f'Name="C" Repetitions="{cycles}">{"".join(atoms)}</ConcatSequence></Parameters>\n'
    )
    if with_times:
        return np.concatenate([times + k * elapsed for k in range(cycles)])
    return len(times)


def answer(
    task, places, keep=None, seconds=None, *, solver="CVODE", shift=0.0, stops=None, full_precision=False
):
    """Signal at every sample of the last cycle, with spins at `places`: four numbers from 0 to 1 per
    spin, for its position in the voxel and its place in the Lorentzian line."""
    spin_task(task)
    if solver not in ("CVODE", "BM_CVODE"):
        raise ValueError("unknown JEMRIS solver")
    places = np.asarray(places)
    if (
        places.ndim != 2
        or places.shape[1] != 4
        or not len(places)
        or places.dtype.kind not in "iuf"
        or not np.isfinite(places).all()
        or np.any((places < 0) | (places > 1))
        or np.any((places[:, 3] == 0) | (places[:, 3] == 1))
    ):
        raise ValueError("expected finite positions and interior frequency quantiles")
    voxel = np.full(3, 1.0)  # mm
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(keep or temporary)
        if (folder / "signals.h5").exists():
            raise ValueError("choose a folder without old JEMRIS output")
        expected = translate(
            task["file"],
            task["b1"],
            task["cycles"],
            folder,
            with_times=True,
            shift=shift,
            stops=stops,
            full_precision=full_precision,
        )
        samples = len(expected) // task["cycles"]
        line = np.tan(np.pi * (places[:, 3] - 0.5)) * (1 / task["t2star"] - 1 / task["t2"])
        # JEMRIS 2.9.2, single water pool. The polar model uses Sample::GetDeltaB(),
        # converting the DB column from rad/s to rad/ms. The Cartesian
        # Bloch_McConnell_CV_Model reads that column directly in rad/ms.
        offset = -2 * np.pi * task["b0"] + line
        if solver == "BM_CVODE":
            offset *= 1e-3
        ones = np.ones(len(places))
        spins = np.stack(
            [
                *((places[:, :3] - 0.5) * voxel).T,
                ones,
                ones / task["t1"] / 1e3,
                ones / task["t2"] / 1e3,
                ones / task["t2"] / 1e3,
                offset,
                np.arange(len(places)),
            ],
            axis=1,
        )
        if not np.isfinite(spins).all():
            raise ValueError("non-finite sample data")
        with h5py.File(folder / "sample.h5", "w") as f:
            f["sample/data"] = spins
        (folder / "coil.xml").write_text("<CoilArray><IdealCoil/></CoilArray>\n")
        (folder / "simu.xml").write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n<simulate name="JEMRIS"><sample name="s" uri="sample.h5"/>'
            '<RXcoilarray uri="coil.xml"/><TXcoilarray uri="coil.xml"/><parameter PositionRandomness="0"/>'
            f'<sequence name="s" uri="seq.xml"/><model name="Bloch" type="{solver}"/></simulate>\n'
        )
        done = subprocess.run(
            [os.environ["JEMRIS"], "simu.xml"],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
            timeout=seconds,
        )
        if done.returncode or not (folder / "signals.h5").is_file():
            # Keep the solver message even if HDF5 emits unrelated warnings about optional fields.
            raise RuntimeError(f"JEMRIS exit {done.returncode}: {done.stdout[-300:]} {done.stderr[-180:]}")
        with h5py.File(folder / "signals.h5") as f:
            raw = f["signal/channels/00"][()]
            if not times_match(f["signal/times"][()].ravel() * 1e-3, expected):
                raise ValueError("JEMRIS returned different ADC times")
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu":
        raise ValueError("expected real and imaginary channel data")
    signal = vector((raw[..., 0] + 1j * raw[..., 1]).ravel(), "JEMRIS output")
    if signal.size != samples * task["cycles"]:
        raise ValueError(f"{signal.size} samples instead of {samples * task['cycles']}")
    return signal[-samples:]  # JEMRIS divides by the number of spins itself
