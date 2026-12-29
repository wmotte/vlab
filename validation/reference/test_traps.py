"""`vlab` and the independent reference on every trap. An answer is wrong if it is more than 2% off,
relative to the larger of the echo itself and a tenth of the largest signal in the file (0.1 M0 if no
signal is expected). One phase per file is free."""

import json
import subprocess
from pathlib import Path

import hunter
import numpy as np
import pypulseq as pp
import pytest
from hunter import VLAB, ask_vlab, compare, judge, turn, two_pools, write
from reference import simulate
from test_reference import SYS, Builder, k_space
from traps import TRAPS, make
from vlab import run_json

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 0.02
FLAGS = {"t1": "t1-ms", "t2": "t2-ms", "t2star": "t2star-ms"}
REFUSED = {  # outside what vlab can do; it says so instead of giving a wrong answer
    "receiver_phases": "readouts with a frequency offset are not supported",
    "slice_over_two_voxels": "VoxelSpan must be larger",
    "span_without_slice_selection": "this excitation is not selective there",
}
WEIGHED = ["spin_echo", "spoiler_of_4096_cycles", "pulse_offset_wrong_side", "spin_lock", "two_pool_inversion"]


def nearest(expected, time_ms, k):
    """Of equally good places in one readout, the one that was reported."""
    return min([expected, *expected["also"]],
               key=lambda o: abs(o["time_ms"] - time_ms) * 1e3 + np.abs(np.subtract(o["k_per_m"], k)).sum() / 10)


def difference(found, want):
    found, want = np.array(found), np.array(want)
    if want.any() and found.any():
        found = found * np.exp(-1j * np.angle(np.vdot(want, found)))
    return np.abs(found - want) / np.maximum(np.abs(want), 0.1 * (np.abs(want).max() or 1))


@pytest.mark.parametrize("trap", TRAPS, ids=lambda t: t[0])
def test_vlab(trap, tmp_path):
    e = make(*trap, tmp_path)
    options = [f"--{FLAGS.get(k, k)}={v}" for k, v in e["options"].items()]
    run = subprocess.run([VLAB, "signal", e["file"], *options], cwd=ROOT,
                         capture_output=True, text=True, check=False)
    out = json.loads(run.stdout)
    if e["name"] in REFUSED:
        assert out["error"]["code"] == "refused"
        assert REFUSED[e["name"]] in out["error"]["message"]
        return
    assert "error" not in out, out["error"]["message"]
    assert len(out["readouts"]) == len(e["readouts"])
    want = []
    for expected, r in zip(e["readouts"], out["readouts"], strict=True):
        best = nearest(expected, r["time_ms"], r["k_per_m"])
        assert r["time_ms"] == pytest.approx(best["time_ms"], abs=2e-3)
        assert r["k_per_m"] == pytest.approx(best["k_per_m"], abs=2)
        want.append(complex(*best["signal"]))
    found = [complex(*s) for s in next(iter(out["tissues"].values()))["signal"]]
    assert difference(found, want).max() < LIMIT, e["formula"]


@pytest.mark.parametrize("trap", [t for t in TRAPS if t[0] in WEIGHED], ids=lambda t: t[0])
def test_reference(trap, tmp_path):
    e = make(*trap, tmp_path)
    o = e["options"]
    if "tissue" in o:
        tissue, m0 = two_pools(o["tissue"])
    else:
        tissue, m0 = {k: o[k] / 1e3 for k in ("t1", "t2", "t2star")}, 1
    out = simulate(e["file"], tissue, b1=o.get("b1", 1), b0=o.get("b0", 0), cycles=o.get("cycles"),
                   readouts=[(r["time_ms"] / 1e3, tuple(r["k_per_m"])) for r in e["readouts"]])
    want = [complex(*r["signal"]) / m0 for r in e["readouts"]]
    floor = 4 * out.se / max(0.1, np.abs(want).max())
    assert (difference(out.signal, want) < LIMIT / 2 + floor).all()


FOUND = json.loads((Path(__file__).parent / "found.json").read_text())


@pytest.mark.parametrize("line", [False, True], ids=["usual", "line"])
@pytest.mark.parametrize("found", FOUND,
                         ids=lambda f: f"was_off_by_{f['was_off_by']}")
def test_found_by_the_hunter(found, line, tmp_path, monkeypatch):
    """Each previously detected leak must give its checked outcome, also with --frequency-line."""
    monkeypatch.setattr(hunter, "LINE", line)
    assert judge(found["design"], tmp_path, seed=1)["outcome"] == found["now"]


@pytest.mark.parametrize("line", [False, True], ids=["usual", "line"])
def test_nearly_cancelling_blocks_match_the_reference(line, tmp_path, monkeypatch):
    """The grids can agree even when the step within a block pulse is too long.
    Check all four samples without subtracting the reference uncertainty."""
    monkeypatch.setattr(hunter, "LINE", line)
    design = next(f["design"] for f in FOUND if f["was_off_by"] == 0.054)
    path = tmp_path / "cancellation.seq"
    write(design, path)
    out = ask_vlab(design, path)
    # B1=1.351 selects 0.1325 ms. Retain the nominal 0.2075 ms and both primary samples.
    reads = out["readouts"]
    assert [r["time_ms"] for r in reads] == pytest.approx([0.1325, 0.1575, 0.2075, 3.07355])
    assert [r["primary"] for r in reads] == [False, True, False, True]
    assert out["tissues"]["custom"]["difference_between_runs"] <= 0.01
    assert compare(out, design, path, spins=2**18, seed=3)["off"] < 0.005


def test_a_noisy_echo_does_not_turn_a_precise_one():
    """A design of the hunt: a precise small echo and a larger one with 36% noise. Fitted on the
    plain overlap, the noise of the large echo turned the small one 0.1 rad away, which counted as
    a leak of 8.6%. Weighted by the noise, the small echo sets the phase."""
    right = np.array([0.00230 - 0.00368j, 0.00170 - 0.00460j])
    error = np.array([0.00003, 0.00178])
    scale = np.maximum(np.abs(right), 0.1 * np.abs(right).max())
    found = np.array([0.00432 * np.exp(1j * np.angle(right[0])), 0.00439 * np.exp(1j * (np.angle(right[0]) - 0.310))])
    off = np.abs(turn(found * np.exp(2.0j), right, error, scale) - right) / scale
    assert off[0] < 0.01 and off[1] < 3 * error[1] / scale[1]
    # Two precise echoes still test the phase between them.
    precise = np.array([0.00003, 0.00003])
    off = np.abs(turn(found, right, precise, scale) - right) / scale
    assert off.max() > LIMIT


def test_vlab_diffusion_under_rf(tmp_path):
    """Treating diffusion as one jump at each pulse end gave 0.437 instead of 0.571."""
    b = Builder()
    t0 = b.hard(90, length=1e-4)
    length = 1e-3
    lobes = []
    for sign in [1, -1]:
        g = pp.make_trapezoid("x", amplitude=sign * 1e8, rise_time=1e-5, flat_time=length,
                              fall_time=1e-5, system=SYS)
        rf = pp.make_block_pulse(1e-8, duration=length, delay=g.rise_time, system=SYS, use="preparation")
        lobes.append((b.t, g.rise_time, length, g.fall_time, g.amplitude))
        b.add(rf, g, length=length + 2e-5)
    b.hard(1e-6, length=1e-5)  # label the balanced readout without changing the existing echo
    t = b.adc(1)[0]
    grid = np.linspace(0, t, 50001)
    k = k_space(lobes, grid)
    expected = np.exp(-(t - t0) / 0.2 - 2e-9 * (2 * np.pi)**2 * np.trapezoid(k**2, grid))
    out = run_json(["signal", b.save(tmp_path), "--t1-ms", 2000, "--t2-ms", 200, "--t2star-ms", 200,
                    "--spins", 16384, "--cycles", 1, "--diffusion-um2-ms", 2])
    actual = complex(*out["tissues"]["custom"]["signal"][0])
    assert abs(actual - expected) < 0.02 * expected
