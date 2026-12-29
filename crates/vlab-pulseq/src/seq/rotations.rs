use super::{Waveform, extensions::Budget};
use std::collections::HashMap;

/// Physical gradients of a block by its logical gradients and the bits of its rotation matrix, so
/// that blocks that play the same share them.
pub(super) type Rotated = HashMap<([Option<usize>; 3], [[u64; 3]; 3]), [Option<usize>; 3]>;

/// Left and right limits of a piecewise-linear waveform at time `t`.
/// Outside `[wave[0].0, wave.last().0]` the gradient is zero; at duplicated knots (jumps) or
/// nonzero waveform endpoints, left and right limits differ and are both preserved.
fn waveform_limits(wave: &Waveform, t: f64) -> (f64, f64) {
    if wave.is_empty() {
        return (0.0, 0.0);
    }
    const EPS: f64 = 1e-12;
    let first = wave[0];
    let last = wave[wave.len() - 1];
    if t < first.0 - EPS || t > last.0 + EPS {
        return (0.0, 0.0);
    }
    let left = if t <= first.0 + EPS {
        0.0
    } else {
        // The first segment with t0 <= t - EPS and t1 >= t - EPS. Times never go back, so every
        // segment that ends earlier can be skipped at once.
        let mut val = 0.0;
        let end = wave.partition_point(|p| t > p.0 + EPS).max(1);
        for w in wave[end - 1..].windows(2) {
            let ((t0, v0), (t1, v1)) = (w[0], w[1]);
            if t0 > t - EPS {
                break;
            }
            if t1 > t0 + EPS && t0 <= t - EPS && t <= t1 + EPS {
                let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
                val = v0 + u * (v1 - v0);
                break;
            }
        }
        val
    };
    let right = if t >= last.0 - EPS {
        0.0
    } else {
        let mut val = 0.0;
        let end = wave.partition_point(|p| t >= p.0 - EPS).max(1);
        for w in wave[end - 1..].windows(2) {
            let ((t0, v0), (t1, v1)) = (w[0], w[1]);
            if t0 > t + EPS {
                break;
            }
            if t1 > t0 + EPS && t0 <= t + EPS && t < t1 - EPS {
                let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
                val = v0 + u * (v1 - v0);
                break;
            }
        }
        val
    };
    (left, right)
}

/// Parses a Pulseq 1.5.1 `ROTATIONS` entry: either a unit quaternion `[w, x, y, z]` (4 entries)
/// or a row-major proper orthogonal 3x3 rotation matrix `[r00, ..., r22]` (9 entries).
pub(super) fn parse_rotation_matrix(vals: &[f64], line: usize) -> Result<[[f64; 3]; 3], String> {
    let mat = match vals.len() {
        4 => {
            let [w, x, y, z] = [vals[0], vals[1], vals[2], vals[3]];
            let n2 = w * w + x * x + y * y + z * z;
            if (n2 - 1.0).abs() > 1e-3 {
                return Err(format!("line {line}: ROTATIONS quaternion is not unit length"));
            }
            let inv = 1.0 / n2.sqrt();
            let (w, x, y, z) = (w * inv, x * inv, y * inv, z * inv);
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ]
        }
        9 => {
            [[vals[0], vals[1], vals[2]], [vals[3], vals[4], vals[5]], [vals[6], vals[7], vals[8]]]
        }
        n => {
            return Err(format!(
                "line {line}: ROTATIONS entry must have 4 (quaternion) or 9 (3x3 matrix) numbers, got {n}"
            ));
        }
    };
    // Verify R^T R == I and det(R) == +1 (proper rotation, no reflection/scaling).
    for i in 0..3 {
        for j in 0..3 {
            let dot = mat[0][i] * mat[0][j] + mat[1][i] * mat[1][j] + mat[2][i] * mat[2][j];
            let target = if i == j { 1.0 } else { 0.0 };
            if (dot - target).abs() > 1e-3 {
                return Err(format!("line {line}: ROTATIONS matrix is not orthogonal"));
            }
        }
    }
    let det = mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
    if (det - 1.0).abs() > 1e-3 {
        return Err(format!(
            "line {line}: ROTATIONS matrix must have determinant +1 (got {det:.4})"
        ));
    }
    Ok(mat)
}

/// Rotates a block's logical gradient waveforms into the physical scanner frame (`g_phys = R * g_log`)
/// on the union of their piecewise-linear knots. New samples count against the budget of the file.
pub(super) fn rotate_block_gradients(
    gradients: &mut Vec<Waveform>,
    logical: [Option<usize>; 3],
    rot: [[f64; 3]; 3],
    budget: &Budget,
    known: &mut Rotated,
) -> Result<[Option<usize>; 3], String> {
    // Fast path for exact identity matrix.
    let is_identity =
        (0..3).all(|i| (0..3).all(|j| (rot[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12));
    if is_identity {
        return Ok(logical);
    }
    let key = (logical, rot.map(|row| row.map(f64::to_bits)));
    if let Some(&done) = known.get(&key) {
        return Ok(done);
    }
    let mut knots: Vec<f64> = Vec::new();
    for gi in logical.into_iter().flatten() {
        for &(t, _) in &gradients[gi] {
            knots.push(t);
        }
    }
    if knots.len() < 2 {
        return Ok(logical);
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);
    budget.take(3 * knots.len())?;
    let mut phys: [Waveform; 3] = [
        Vec::with_capacity(knots.len()),
        Vec::with_capacity(knots.len()),
        Vec::with_capacity(knots.len()),
    ];
    for &t in &knots {
        let lims =
            [0, 1, 2].map(|a| logical[a].map_or((0.0, 0.0), |i| waveform_limits(&gradients[i], t)));
        let g_left = [lims[0].0, lims[1].0, lims[2].0];
        let g_right = [lims[0].1, lims[1].1, lims[2].1];
        for p in 0..3 {
            let vl = rot[p][0] * g_left[0] + rot[p][1] * g_left[1] + rot[p][2] * g_left[2];
            let vr = rot[p][0] * g_right[0] + rot[p][1] * g_right[1] + rot[p][2] * g_right[2];
            if (vl - vr).abs() > 1e-15 {
                if !phys[p].is_empty() {
                    phys[p].push((t, vl));
                }
                phys[p].push((t, vr));
            } else {
                phys[p].push((t, vr));
            }
        }
    }
    let mut out = [None; 3];
    for p in 0..3 {
        if phys[p].iter().any(|&(_, v)| v.abs() > 1e-15) {
            let id = gradients.len();
            gradients.push(std::mem::take(&mut phys[p]));
            out[p] = Some(id);
        }
    }
    known.insert(key, out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The limits by definition: the first matching segment, looking at all of them.
    fn by_scan(wave: &Waveform, t: f64) -> (f64, f64) {
        const EPS: f64 = 1e-12;
        let (first, last) = (wave[0].0, wave[wave.len() - 1].0);
        let find = |inside: &dyn Fn(f64, f64) -> bool| {
            wave.windows(2).find(|w| w[1].0 > w[0].0 + EPS && inside(w[0].0, w[1].0)).map_or(
                0.0,
                |w| {
                    let ((t0, v0), (t1, v1)) = (w[0], w[1]);
                    v0 + ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) * (v1 - v0)
                },
            )
        };
        let left = if t <= first + EPS || t > last + EPS {
            0.0
        } else {
            find(&|a, b| a <= t - EPS && t <= b + EPS)
        };
        let right = if t >= last - EPS || t < first - EPS {
            0.0
        } else {
            find(&|a, b| a <= t + EPS && t < b - EPS)
        };
        (left, right)
    }

    #[test]
    fn limits_by_search_equal_the_scan_bit_for_bit() {
        // Raster points with jumps (two points at one time) and points a rounding error apart.
        let mut wave: Waveform = vec![(0.0, 0.3)];
        for k in 1..60 {
            let t = k as f64 * 5e-6;
            wave.push((t, (k as f64 * 1.3).sin()));
            match k % 7 {
                0 => wave.push((t, (k as f64 * 0.4).cos())),
                3 => wave.push((t + 4e-13, 0.1)),
                _ => {}
            }
        }
        for &(t, _) in &wave {
            for d in [0.0, 1e-13, -1e-13, 1.1e-12, -1.1e-12, 2e-6, -2e-6] {
                let (a, b) = (waveform_limits(&wave, t + d), by_scan(&wave, t + d));
                assert_eq!(
                    (a.0.to_bits(), a.1.to_bits()),
                    (b.0.to_bits(), b.1.to_bits()),
                    "{t} {d}"
                );
            }
        }
    }

    /// 200 blocks with one spiral and one angle used to make 400 waveforms, outside the budget.
    #[test]
    fn equal_rotations_share_their_gradients_and_new_ones_count() {
        let wave = |k: f64| (0..100).map(|i| (i as f64 * 1e-5, (i as f64 * k).sin())).collect();
        let mut gradients: Vec<Waveform> = vec![wave(0.1), wave(0.2)];
        let rot = |a: f64| [[a.cos(), -a.sin(), 0.0], [a.sin(), a.cos(), 0.0], [0.0, 0.0, 1.0]];
        let budget = Budget(std::cell::Cell::new(700));
        let mut known = Rotated::new();
        let mut run = |a: f64| {
            rotate_block_gradients(
                &mut gradients,
                [Some(0), Some(1), None],
                rot(a),
                &budget,
                &mut known,
            )
        };
        let first = run(0.5).unwrap();
        for _ in 0..200 {
            assert_eq!(run(0.5).unwrap(), first);
        }
        run(0.6).unwrap();
        assert!(run(0.7).unwrap_err().contains("more samples"));
        assert_eq!(gradients.len(), 6);
    }
}
