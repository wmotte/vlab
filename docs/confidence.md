# Confidence in a simulated contrast

Run a paired field sweep with one reference tissue and one or more comparisons.

```sh
vlab signal tests/seq/cycle_alias.seq --cycles 2 --tissue GM,WM \
  --b1 0.8:1.2:0.2 --b0=-30,0,30 --fractions 0.25,0.5,1 --confidence
```

In Python use
`vlab.signal(path, tissues=["GM","WM"], b1="0.8:1.2:0.2", b0="-30,0,30", fractions=[0.25,0.5,1], cycles=2, confidence=True)`.
Further tables of tissue values can be supplied by repeating
`--confidence-input file.csv`, or with `confidence_inputs=[...]`. Any
parameters which are correlated should be kept in the same file. Each file has
the usual format for tissue, and must contain the same selected labels. The
first table has index 0, and signals from the others are given suffixes such
as `@1`. To choose which tissue is the reference, specify the order of the
tissues explicitly.

The first report gives the magnitude of the reference. Those which follow give
`abs((1-f)*reference + f*other) - abs(reference)`, calculated from complex
voxel signals for the same field and table, on the assumption that the two
tissues mix coherently with no exchange between them. The default
fraction is 1. The endpoints are the image centres or, if there are none, every readout.
Each range covers only the scenarios you have specified, so nothing is known
about uncertainties in the input, scanner errors or measurement noise beyond
these.

If you are proposing an improvement, look at the minimum, and the index
(starting from zero) of the scenario which gave it, and also at
`including_grid_repeat`. Changing the grid shows how sensitive the result is
to numerical sampling, but will not detect an error in the model common to
both. For a direction to be called stable, there must be at least two
scenarios, with complete results and grid checks. `includes_zero` also covers
a reversal of sign. If any observations are missing, the corresponding range
is invalid, and if the number of spins is fixed no grid checks are available.
A stable direction should never be interpreted as a probability, or as a
verdict on safety.

## Other solvers and independent calibration

Scalar endpoints, voxels, or matched scores (candidate minus baseline) can be
passed to `vlab confidence study.json` or `vlab.confidence(study)`, always in
the same order. The units, geometry and pairing must not change between
scenarios. Missing values are given as null. The array of repeats is optional,
and holds complete vectors obtained from numerical checks.

```json
{
  "unit": "Pa",
  "scenarios": [
    {"name":"low","values":[5,-2],"repeats":[[4,-1]]},
    {"name":"high","values":[6,1],"repeats":[[7,1]]}
  ]
}
```

To obtain a split conformal prediction interval, add a `calibration` object
with `source`, `coverage` and `max_errors`. The model, scenarios, endpoints
and method of selection must all be fixed before calibration. Then, for each
independent case held out, use the primary scenario ranges to find the maximum
of `max(lower-observed, observed-upper, 0)` over the complete set of
endpoints. Only one such score should be used per case, since repeated scans,
voxels and frequencies from the same case are not additional independent
cases. The program has no means of checking that cases are exchangeable, or
where the scores came from.

For coverage p and n cases, each range is extended on both sides by the score
of rank ceil((n+1)p) in increasing order, so at least 19 cases are needed for
95%. The coverage obtained is marginal, and applies to the full vector of
endpoints for a new, exchangeable case. It may no longer hold if the site,
protocol or population changes, or if the calibration data have been used for
optimization. If there are no calibration data, or too few, the interval is
null. None are supplied with the example.

## Bayesian contrast estimates

A prior should be used only if you can justify how its mass is distributed
over a finite set of scenarios. In the following example, two partial volumes
are assumed to have equal prior probability. The observation, and its Gaussian
noise level, are for illustration only.

```python
import vlab

evidence = {
    "source": "synthetic example",
    "prior_mass": [1, 1],
    "observations": [{"endpoint": 0, "observed": -0.02, "sigma": 0.01}],
    "credible_mass": 0.95,
    "threshold": 0
}
out = vlab.signal("tests/seq/cycle_alias.seq", tissues=["WM", "GM"],
                  cycles=2, fractions=[0.5, 1], bayes={"GM": evidence})
print(out["confidence"]["reports"][1]["bayes"])
```

On the command line, the dictionary of tissues is given by
`--confidence --bayes file.json`. For a generic study or an ensemble, use a
single `bayes` object containing the fields of `evidence`. It is best to run
without this first, to check the order of the scenarios, including field,
table and fraction, because the weights must follow the same order. They may
also be used to represent correlation. If you are discretizing a density,
include the widths of the quadrature cells. The evidence is separate for each
tissue report, so if tissues or protocols need to be coupled, put their
endpoints in one study with a common order of scenarios.

For every independent observation j, the prior mass of each scenario is
multiplied by exp(−0.5 × ((prediction[j] − observed[j]) / sigma[j])²), and the
result normalized in log space. For each endpoint you are given the prior and
posterior means, the probabilities of strictly exceeding the threshold, and a
central posterior credible interval for the prediction of the underlying
model, which does not include future measurement noise. If there are few data,
the prior may dominate. You should look at `effective_scenarios` (the inverse
of the sum of squared posterior masses), and at `closest_residual_sigma` for
each observation, since the fit may be poor even if the posterior is
concentrated on one scenario. Try other priors, and finer grids, to see how
much the result depends on them. Different data should be used for calibration
and for evaluation.

## Paired solver runs

`vlab ensemble input.json` or `vlab.ensemble(spec)` runs signal, pulse,
compartment, acquisition, mc-diffusion, flow or check within the same process.
Scalar endpoints are selected with JSON pointers, and the prefix `abs:` gives
the magnitude of a complex pair. Either every case should have a matched
baseline, or none. Each list of arguments starts with the name of a solver,
and paths are relative to the working directory. Before using any score, look
at the diagnostics, the warnings and the exit codes from screening (2
rejected, 3 unassessed), since the ensemble never replaces a screening
verdict. Repeats on a second grid are not passed on to the aggregate
automatically. For the paired grid check, use signal confidence.

```json
{
  "unit": "relative signal",
  "endpoints": ["abs:/total_signal/0"],
  "cases": [
    {"name": "weak field",
     "args": ["compartment","tests/seq/cycle_alias.seq","--preset","nexi_hetero_gm","--cycles","1","--b1","0.7"],
     "baseline": ["compartment","tests/seq/cycle_alias.seq","--preset","nexi_gm","--cycles","1","--b1","0.7"]},
    {"name": "nominal",
     "args": ["compartment","tests/seq/cycle_alias.seq","--preset","nexi_hetero_gm","--cycles","1"],
     "baseline": ["compartment","tests/seq/cycle_alias.seq","--preset","nexi_gm","--cycles","1"]}
  ]
}
```

To study diffusion you will need a sequence with diffusion weighting, as the
small file above is only intended to illustrate the interface. An
[executable example](../examples/python/04_confidence.py) shows the
sensitivity to assumptions about RF, tissue and gradients.

## Monte Carlo sampling error

`--mc-repeats 16` can be used with `vlab mc-diffusion` (including `--bloch`),
or with `vlab image` if the phantom has active Monte Carlo voxels. In Python,
both calls accept `mc_repeats=16`. The same setting can be put in `settings`
for a diffusion specification, or in `mc_settings` for an image phantom, but
the command line takes precedence over the file. By default there is only one
run. As the full number of walkers is used for each repeat, 16 repeats take
about as long as 16 runs.

```python
import vlab

spec = {
    "substrate": {"kind": "free", "diffusivity_m2_s": 2e-9},
    "schedule": {"kind": "pgse", "g_t_m": [0.18, 0, 0],
                 "delta_s": 0.003, "big_delta_s": 0.010},
}
result = vlab.mc_diffusion(spec, walkers=128, dt_us=100, seed=42, mc_repeats=128)["result"]
stats = result["mc_uncertainty"]["signal"]
print(stats["stderr"], stats["magnitude"]["stderr"])
print(stats["re"]["mean"], stats["re"]["mean_ci95"])
```

The primary result is always that for the seed requested. If there are at
least two runs, `result.mc_uncertainty` also gives the mean of each scalar
over the repeats, and its `stderr`, which is the sample standard deviation
across independent runs. This is an estimate of the standard error of **one**
run, so for the standard error of the mean it must be divided by the square
root of the number of repeats. `mean_ci95` is a pointwise 95% confidence
interval for the mean, assuming that the estimates from the repeats are
approximately normal, and uses Student's t with one fewer degree of freedom
than the number of repeats. If all the repeats agree, the observed spread is
zero and the interval is null. With only a few repeats, the estimate of
precision is itself noisy.

For complex signals, `stderr` is found by adding the standard errors of the
real and imaginary parts in quadrature, and `cov_re_im` is their sample
covariance. `magnitude` summarises the absolute values calculated **within**
each run. Magnitudes close to zero may be biased and skewed, so there it is
better to look at the intervals for the components. Reports for diffusion also
cover echoes, ADC, mean squared displacement and apparent kurtosis. Those for
Bloch simulations follow the order of the readouts, and include the
longitudinal magnetisation as `mz`. The ADC can be interpreted only if there
is some diffusion weighting and the reference signal is not zero.

In `vlab ensemble`, the mean over the repeats is selected with, for example,
`/result/mc_uncertainty/signal/re/mean`. The sampling report for each case is
kept in `diagnostics`, and a matched baseline has a report of its own. Only
the point estimates are subtracted by the ensemble. To estimate the error of a
paired difference, the covariance between the two runs would also be needed.

For images, which of `kspace[sample][coil]`, `complex_image[voxel]`,
`magnitude[voxel]` and `peak_magnitude` are reported depends on the output
requested. `--complex-image` includes the complex reconstruction, and
`--no-kspace` leaves out the raw arrays. In each repeat, trajectories of
walkers which are shared between voxels and readouts remain so, the coils are
combined and the image reconstructed in the same way, and the receiver noise
is held fixed. The intervals reported are marginal, so if errors in different
voxels are combined as though they were independent, the error obtained for a
region or a contrast may be wrong.

Even if there is only one run, results for diffusion and Bloch simulations
include an estimate of the complex error based on the walkers (`stderr`), and
the effective number of walkers `(sum w)^2 / sum(w^2)`. This assumes that the
walkers are independent, and may be too large if their positions in the voxel
are stratified. If fewer than two weights are positive, ignore the legacy zero
and refer to the warning. For each image, `mc_cells` lists the indices of
voxels which share a simulation, and its normalized errors for each ADC block
before spatial encoding.

These intervals represent only the effect of finite sampling, for the time
step, geometry and tissue parameters chosen. They do not include bias due to
discretisation, uncertainty in the parameters, or variation between scans. The
Bayesian contrast intervals described above answer a different question.
