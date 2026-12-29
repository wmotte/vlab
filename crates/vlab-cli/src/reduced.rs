//! Transport for a calling program: little-endian numbers of 8 bytes on standard input and
//! output. Text would take longer to read than the echoes take to calculate.
//!
//! Input: models, waveforms, steps; the waveforms; then per model its size, dt, dx, a, b, c and start.
//! Output: one echo per waveform, model after model.

use std::io::{self, Read};
use vlab::{
    error::{Error, Kind},
    reduced::{
        MembraneWalkSpec, Model, QMAX, SphereWalkSpec, membrane_box_walkers, sphere_lattice_walkers,
    },
};

fn read_f64_stdin(label: &str) -> Result<Vec<f64>, Error> {
    let bad = |what: &str| Kind::File.error(format!("{label}: {what}"));
    let mut bytes = Vec::new();
    io::stdin().lock().read_to_end(&mut bytes).map_err(|e| bad(&e.to_string()))?;
    let (words, []) = bytes.as_chunks::<8>() else { return Err(bad("incomplete number")) };
    let numbers: Vec<f64> = words.iter().map(|&w| f64::from_le_bytes(w)).collect();
    if !numbers.iter().all(|x| x.is_finite()) {
        return Err(bad("number is not finite"));
    }
    Ok(numbers)
}

pub(super) fn run_walkers() -> Result<Vec<f64>, Error> {
    let bad = |what: &str| Kind::File.error(format!("sphere walkers: {what}"));
    let numbers = read_f64_stdin("sphere walkers")?;
    let (header, waves) =
        numbers.split_at_checked(11).ok_or_else(|| bad("input ends too early"))?;
    let [waveforms, steps, dt, radius, fraction, d_in, d_out, permeability, count, seed, substeps] =
        header.try_into().expect("slice length 11");
    if ![waveforms, steps, count, seed, substeps].iter().all(|x| *x >= 0.0 && x.fract() == 0.0) {
        return Err(bad("count, steps, seed, or substeps is not whole"));
    }
    let (n_waves, n_steps) = (waveforms as usize, steps as usize);
    if waves.len() != n_waves.saturating_mul(n_steps) {
        return Err(bad("gradient length does not match waveforms * steps"));
    }
    let spec = SphereWalkSpec {
        dt,
        radius,
        fraction,
        d_in,
        d_out,
        permeability,
        count: count as usize,
        seed: seed as u64,
        substeps: substeps as usize,
    };
    let (mut mean, se) = sphere_lattice_walkers(&spec, waves, n_steps)?;
    mean.extend(se);
    Ok(mean)
}

pub(super) fn run_membrane_walkers() -> Result<Vec<f64>, Error> {
    let bad = |what: &str| Kind::File.error(format!("membrane walkers: {what}"));
    let numbers = read_f64_stdin("membrane walkers")?;
    let (header, weights) =
        numbers.split_at_checked(10).ok_or_else(|| bad("input ends too early"))?;
    let [
        radius,
        box_side,
        fraction,
        diffusivity,
        permeability,
        q,
        steps_per_ms,
        seed,
        count,
        shell,
    ] = header.try_into().expect("slice length 10");
    if ![steps_per_ms, seed, count, shell].iter().all(|x| *x >= 0.0 && x.fract() == 0.0) {
        return Err(bad("steps, seed, count, or shell flag is not whole"));
    }
    let spec = MembraneWalkSpec {
        radius,
        box_side,
        fraction,
        diffusivity,
        permeability,
        q,
        steps_per_ms: steps_per_ms as usize,
        seed: seed as u64,
        count: count as usize,
        shell_outer: shell != 0.0,
    };
    Ok(vec![membrane_box_walkers(&spec, weights)?])
}

pub(super) fn run() -> Result<Vec<f64>, Error> {
    let bad = |what: &str| Kind::File.error(format!("reduced model: {what}"));
    let numbers = read_f64_stdin("reduced model")?;
    let mut rest = numbers.as_slice();
    let mut take = |count: usize| {
        let (now, later) =
            rest.split_at_checked(count).ok_or_else(|| bad("input ends too early"))?;
        rest = later;
        Ok::<_, Error>(now)
    };
    let &[models, waveforms, steps] = take(3)? else { unreachable!() };
    if ![models, waveforms, steps].iter().all(|x| *x >= 0.0 && x.fract() == 0.0) {
        return Err(bad("a number of models, waveforms or steps is not whole"));
    }
    let (count, steps) = (waveforms as usize, steps as usize);
    let waves = take(count.saturating_mul(steps))?;
    if steps == 0 || waves.iter().any(|q| q.abs() > QMAX) {
        return Err(bad("no steps, or q outside the table"));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..models as usize {
        let &[n, dt, dx] = take(3)? else { unreachable!() };
        if n < 1.0 || n.fract() != 0.0 {
            return Err(bad("a model needs a whole number of states"));
        }
        let n = n as usize;
        let mut part = |size| take(size).map(<[f64]>::to_vec);
        let square = n.saturating_mul(n);
        let model =
            Model { dt, dx, a: part(square)?, b: part(square)?, c: part(square)?, start: part(n)? };
        out.extend(model.echoes(waves, steps)?);
    }
    if !out.iter().all(|x| x.is_finite()) {
        return Err(bad("an echo is not finite"));
    }
    if rest.is_empty() { Ok(out) } else { Err(bad("numbers left over")) }
}
