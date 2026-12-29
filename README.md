# vlab: a virtual MRI scanner for Pulseq files

`vlab` will read a sequence in any of the [Pulseq](https://pulseq.github.io) formats 1.3, 1.4 or 1.5, and predict the resulting MR signal for tissue properties which you specify. Two independent grids of spins are propagated through the sequence according to the Bloch equations, and the results compared. If the two disagree, a warning is issued or the result refused, together with the size of the difference.

The core is written in Rust. It may be run from the command line, called from Python, or used via a local web page which includes a sequence editor.

> **Not for clinical use.** `vlab check` merely compares a design with published limits for heating, nerve stimulation and hardware. Passing these checks is not sufficient to establish that a sequence is safe to run on people.

## Install

Rust 1.100 or later is required to build the program, and additionally [uv](https://docs.astral.sh/uv/) and Python 3.12 for the Python package.

```sh
git clone https://github.com/wmotte/vlab
cd vlab
cargo build --release --locked
uv sync --locked
```

Linux and macOS are supported. On Apple Silicon, some of the calculations may be performed on the GPU, if built with `--features vlab/metal,vlab-cdylib/metal`.

## Try it

```sh
target/release/vlab check tests/seq/cycle_alias.seq
target/release/vlab signal tests/seq/cycle_alias.seq --t1-ms 1000 --t2-ms 80
target/release/vlab ui
```

```python
import vlab

result = vlab.pdg("tests/seq/cycle_alias.seq", t1_ms=1000, t2_ms=80, cycles=50)
print(result["tissues"]["custom"]["signal"][0])
```

There are commands for calculating signals, images, exchange between compartments, diffusion, CEST, spectroscopy, elastography, parallel transmission and optimisation. These are all listed by `vlab --help`, and their options and conventions described further in the [guide](docs/vlab.md). Further information on assessing [confidence in a simulated contrast](docs/confidence.md), and on [displacement and flow](docs/mre-flow.md), is given on separate pages.

## Sequence editor

`target/release/vlab ui` opens a local web page at `http://127.0.0.1:8765/`, where you can draw a sequence and scan it straight away. All calculations run on your own computer.

![Sequence editor with a turbo spin echo for the rat brain](paper/data/img-gui-editor.png)

*Editor.* Blocks and loops are on the left, with the named parameters below them. The waveforms are in the middle, above the k-space positions and the limits of the chosen scanner. The properties of the selected block are on the right, and any number may be a formula such as `nx*dk`. Existing Pulseq files can be opened, and the result is saved as a Pulseq 1.5 file.

![Virtual scan of the same sequence](paper/data/img-gui-scan.png)

*Scan.* The same turbo spin echo, applied to a digital slice of the rat brain at 7T. The page shows the magnitude, phase and k-space, next to the water content of the object. This image is an illustration and has not been compared with a measurement. The slice comes from the [Waxholm Space atlas](https://doi.org/10.1016/j.neuroimage.2014.04.001) (CC BY 4.0).

The [guide](docs/vlab.md#sequence-editor) describes the editor in more detail.

## Check the results yourself

A second program, written in Python without reading the Rust code, is contained in [`validation/reference`](validation/reference/README.md), along with the test sequences and comparisons with KomaMRI.jl, MRzero and JEMRIS. The signals from these comparisons are saved in `results/`, allowing the various tables to be recalculated without having the other simulators installed.

```sh
cargo test --workspace --locked
uv run --locked pytest -q
```

## What is where

| Folder | Contents |
|---|---|
| `crates/`, `src/` | The simulator, split by subject |
| `python/vlab/` | Python package |
| `examples/` | Short programs in Rust and Python |
| `tests/` | Tests of the whole simulator, with small Pulseq files |
| `validation/reference/` | Reference program, test sequences and comparisons |
| `results/comparisons/` | Stored signals and scores of the comparisons |
| `data/` | Tissue values and example scanners, [with sources](data/README.md) |
| `paper/` | [Scripts and data of the figures](paper/README.md) |

## Literature

We used these 208 journal articles during the implementation (RAG), the oldest from 1958. They are [listed by year](docs/Notebook_journal_papers.md), each with its DOI.

## Citing and license

Please cite the paper given in [`CITATION.cff`](CITATION.cff). The source code is licensed under the [Apache License 2.0](LICENSE). Data and images from other sources are subject to their own licenses; see [`data/README.md`](data/README.md) and [`paper/README.md`](paper/README.md).
