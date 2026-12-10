//! Linear decoding: can a quantity be read out of neural activity at all?
//!
//! Ridge regression on standardised features, solved in its dual form
//! (an `n × n` system), which is cheap when there are fewer samples than
//! features, as with ~1,300 descending neurons and a few hundred images.

/// A fitted linear readout: `y ≈ w · ((x − mean) * scale) + bias`.
#[derive(Clone, Debug)]
pub struct Ridge {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub w: Vec<f64>,
    pub bias: f64,
}

impl Ridge {
    /// Fit to rows `x` (all the same length) and targets `y`.
    pub fn fit(x: &[Vec<f32>], y: &[f64], lambda: f64) -> Ridge {
        let n = x.len();
        assert!(n > 0 && n == y.len());
        let d = x[0].len();
        let mut mean = vec![0.0; d];
        for row in x {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += v as f64;
            }
        }
        mean.iter_mut().for_each(|m| *m /= n as f64);
        let mut var = vec![0.0; d];
        for row in x {
            for ((s, &v), m) in var.iter_mut().zip(row).zip(&mean) {
                *s += (v as f64 - m).powi(2);
            }
        }
        // Constant features carry nothing; give them zero scale rather than dividing by zero.
        let scale: Vec<f64> =
            var.iter().map(|&s| if s / n as f64 > 1e-12 { (n as f64 / s).sqrt() } else { 0.0 }).collect();
        let z: Vec<Vec<f64>> = x
            .iter()
            .map(|row| row.iter().zip(&mean).zip(&scale).map(|((&v, m), s)| (v as f64 - m) * s).collect())
            .collect();
        let bias = y.iter().sum::<f64>() / n as f64;

        // Dual ridge: alpha = (Z Zᵀ + λI)⁻¹ (y − ȳ),  w = Zᵀ alpha.
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v: f64 = z[i].iter().zip(&z[j]).map(|(a, b)| a * b).sum();
                k[i * n + j] = v;
                k[j * n + i] = v;
            }
            k[i * n + i] += lambda;
        }
        let rhs: Vec<f64> = y.iter().map(|v| v - bias).collect();
        let alpha = cholesky_solve(&mut k, n, rhs);
        let mut w = vec![0.0; d];
        for (zi, a) in z.iter().zip(&alpha) {
            for (wj, zij) in w.iter_mut().zip(zi) {
                *wj += a * zij;
            }
        }
        Ridge { mean, scale, w, bias }
    }

    pub fn predict(&self, x: &[f32]) -> f64 {
        self.bias
            + x.iter()
                .zip(&self.mean)
                .zip(&self.scale)
                .zip(&self.w)
                .map(|(((&v, m), s), w)| (v as f64 - m) * s * w)
                .sum::<f64>()
    }
}

/// Solve `A x = b` for symmetric positive-definite `A` (overwritten).
fn cholesky_solve(a: &mut [f64], n: usize, mut b: Vec<f64>) -> Vec<f64> {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        let l = s.max(1e-12).sqrt();
        a[j * n + j] = l;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / l;
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    b
}

/// Share of samples where the sign of the prediction matches the sign of the label.
pub fn sign_accuracy(model: &Ridge, x: &[Vec<f32>], y: &[f64]) -> f64 {
    let hits = x.iter().zip(y).filter(|(row, &t)| (model.predict(row) > 0.0) == (t > 0.0)).count();
    hits as f64 / y.len().max(1) as f64
}

/// Result of [`fit_and_test`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeResult {
    pub lambda: f64,
    pub val_accuracy: f64,
    pub test_accuracy: f64,
}

/// Split 60/20/20 in the given order, pick λ on the validation part, report test accuracy.
/// Callers shuffle the samples first.
pub fn fit_and_test(x: &[Vec<f32>], y: &[f64]) -> DecodeResult {
    let n = x.len();
    let (a, b) = (n * 3 / 5, n * 4 / 5);
    let mut best: Option<(f64, Ridge, f64)> = None;
    for lambda in [1e-1, 1e0, 1e1, 1e2, 1e3, 1e4] {
        let m = Ridge::fit(&x[..a], &y[..a], lambda * a as f64 / 100.0);
        let acc = sign_accuracy(&m, &x[a..b], &y[a..b]);
        if best.as_ref().is_none_or(|(_, _, v)| acc > *v) {
            best = Some((lambda, m, acc));
        }
    }
    let (lambda, m, val_accuracy) = best.unwrap();
    DecodeResult { lambda, val_accuracy, test_accuracy: sign_accuracy(&m, &x[b..], &y[b..]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn solves_a_small_system() {
        let mut a = vec![4.0, 2.0, 2.0, 3.0];
        let x = cholesky_solve(&mut a, 2, vec![2.0, 1.0]);
        assert!((x[0] - 0.5).abs() < 1e-12 && x[1].abs() < 1e-12);
    }

    #[test]
    fn decodes_a_signal_hidden_among_noise_features() {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let (n, d) = (600, 200);
        let mut x = vec![];
        let mut y = vec![];
        for _ in 0..n {
            let label: f64 = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            let mut row: Vec<f32> = (0..d).map(|_| rng.random_range(-1.0..1.0)).collect();
            row[7] += 1.5 * label as f32; // one informative feature
            row[9] = 3.0; // a constant one
            x.push(row);
            y.push(label);
        }
        let r = fit_and_test(&x, &y);
        assert!(r.test_accuracy > 0.85, "{r:?}");
        // Pure noise decodes at chance.
        let noise: Vec<f64> = (0..n).map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 }).collect();
        assert!(fit_and_test(&x, &noise).test_accuracy < 0.7);
    }
}
