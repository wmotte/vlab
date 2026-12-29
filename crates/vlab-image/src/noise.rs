//! Noise that the receive coils share: Cholesky factor `L` of the covariance `psi = L L^H`.

use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::C64;

pub(super) struct Factor {
    n: usize,
    /// Lower triangle, row by row.
    l: Vec<C64>,
}

impl Factor {
    pub(super) fn new(psi: &[Vec<[f64; 2]>], coils: usize) -> Result<Self, Error> {
        let wrong = |what: &str| Err(Kind::Usage.error(format!("the noise covariance {what}")));
        if psi.len() != coils || psi.iter().any(|row| row.len() != coils) {
            return wrong(&format!("needs {coils} rows of {coils} numbers, one per coil"));
        }
        if !psi.iter().flatten().flatten().all(|v| v.is_finite()) {
            return wrong("must be finite");
        }
        let at = |i: usize, j: usize| C64::from(psi[i][j]);
        let largest = (0..coils).map(|i| psi[i][i][0]).fold(0.0, f64::max);
        for i in 0..coils {
            for j in 0..=i {
                if at(i, j).sub(at(j, i).conj()).norm() > 1e-9 * largest {
                    return wrong("must equal its own conjugate transpose");
                }
            }
        }
        let mut l = vec![C64::new(0.0, 0.0); coils * (coils + 1) / 2];
        for i in 0..coils {
            for j in 0..=i {
                let mut sum = at(i, j);
                for k in 0..j {
                    sum = sum.sub(l[row(i) + k].mul(l[row(j) + k].conj()));
                }
                l[row(i) + j] = if i == j {
                    if sum.re <= 1e-12 * largest {
                        return wrong("must be positive definite");
                    }
                    C64::new(sum.re.sqrt(), 0.0)
                } else {
                    sum.scale(1.0 / l[row(j) + j].re)
                };
            }
        }
        Ok(Self { n: coils, l })
    }

    /// Independent draws `v` become `L v`.
    pub(super) fn colour(&self, v: &mut [[f64; 2]]) {
        for i in (0..self.n).rev() {
            let mut sum = C64::new(0.0, 0.0);
            for (l, x) in self.l[row(i)..=row(i) + i].iter().zip(v.iter()) {
                sum = sum.add(l.mul(C64::from(*x)));
            }
            v[i] = sum.to_array();
        }
    }

    /// `v` becomes `L^-1 v`.
    pub(super) fn whiten(&self, v: &mut [[f64; 2]]) {
        for i in 0..self.n {
            let mut sum = C64::from(v[i]);
            for (l, x) in self.l[row(i)..row(i) + i].iter().zip(v.iter()) {
                sum = sum.sub(l.mul(C64::from(*x)));
            }
            v[i] = sum.scale(1.0 / self.l[row(i) + i].re).to_array();
        }
    }

    /// The same for coil maps `[coil][voxel]`.
    pub(super) fn whiten_maps(&self, maps: &mut [Vec<[f64; 2]>]) {
        let mut v = vec![[0.0; 2]; self.n];
        for i in 0..maps.first().map_or(0, Vec::len) {
            for (v, map) in v.iter_mut().zip(maps.iter()) {
                *v = map[i];
            }
            self.whiten(&mut v);
            for (v, map) in v.iter().zip(maps.iter_mut()) {
                map[i] = *v;
            }
        }
    }
}

fn row(i: usize) -> usize {
    i * (i + 1) / 2
}
