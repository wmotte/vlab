# Reference program and comparisons

`reference.py` computes the same signals as `vlab`, but more slowly. It was written without reading the Rust code, and the only common features are the tissue model and the list of echoes. Spins are placed at random, and a standard error is returned for each signal.

## Programs

| File | What it does |
|---|---|
| `reference.py` | The reference program |
| `traps.py`, `build.py` | 54 small sequences whose answer follows from a formula; five are ordinary sequences, as controls |
| `hunter.py` | Invents and changes sequences, looking for the largest difference between `vlab` and the reference |
| `found.json` | Sequences on which an earlier version of `vlab` was wrong, kept as tests |
| `fair.py`, `fair.jl` | 100 new sequences in `vlab`, KomaMRI.jl, MRzero and JEMRIS |
| `ordinary.py`, `ordinary.jl` | Seven common sequences in the same four programs |
| `new500.py`, `new500_run.py` | 500 further sequences, evaluated and run |
| `check_fair.py`, `check_voxel.py`, `check_refusals.py` | Recalculation of the 100 sequences: scores, integral over the whole voxel, and refusals |
| `compare_grid.py`, `compare_grid.jl` | All programs on identical grids of spins |
| `compare_koma.py`, `compare_mrzero.py`, `compare_pair.py`, `jemris.py`, `koma.jl` | Drivers for the other simulators |
| `voxel_integral.py`, `shared_axis.py`, `benchmark_score.py`, `kept.py` | Shared parts |

A signal is considered wrong if it is in error by more than 2 %, with no warning, after allowing for 3 standard errors in the reference.

## Run

Build `vlab` first, then work from the root of the repository:

```sh
uv run --locked pytest -q validation/reference
uv run --locked python validation/reference/new500.py             # tables of the 500 sequences, from stored signals
uv run --locked python validation/reference/new500.py --verify    # also makes the 500 sequences again and checks them
uv run --locked python validation/reference/check_fair.py         # the 100 sequences
uv run --locked python validation/reference/hunter.py --seconds 600 --seed 1 --log hunt.jsonl
```

To write one of the trap sequences to a Pulseq file:

```sh
uv run --locked python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "validation/reference")
from traps import TRAPS, make
Path("traps").mkdir(exist_ok=True)
for trap in TRAPS:
    make(*trap, Path("traps"))
PY
```

Julia, with the environment in `validation/`, MRzero (obtainable by `uv sync --group mrzero`) and a compiled version of JEMRIS (whose location should be specified in `JEMRIS`) are required to run the other simulators again. The `--compartment` option of `hunter.py` relates to a separate study, and does not work here.
