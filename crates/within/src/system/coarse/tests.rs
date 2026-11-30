//! The coarse matrix's factor on matrices with null modes, and its declines.

use super::factor::CoarseFactor;
use super::CoarseDecline;

/// Past its budget the factor declines (3 values).
#[test]
fn declines_past_the_budget() {
    let identity = || vec![(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)];
    assert!(CoarseFactor::new(3, identity(), 3).is_ok());
    let decline = CoarseFactor::new(3, identity(), 2).err();
    assert_eq!(decline, Some(CoarseDecline::OverBudget));
}

/// A coarse matrix holding a NaN, as an overflowed energy leaves it, factors to a decline.
#[test]
fn a_non_finite_coarse_matrix_declines() {
    let lower = vec![(0, 0, 1.0), (0, 1, f64::NAN), (1, 1, 1.0)];
    let decline = CoarseFactor::new(2, lower, 100).err();
    assert_eq!(decline, Some(CoarseDecline::NotFinite));
}

/// The factor alone, on matrices built to its shape.
mod matrix {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    use schwarz_precond::{MemBuffer, MemStack};

    use super::super::factor::CoarseFactor;

    /// A ring of `n` components with an intercept and a slope each, joined at one point `x_k` per
    /// link: `Σ_k w_k d_k d_kᵀ` with `d_k = (1, x_k)` on component `k` less the same on `k + 1`.
    /// Each component's rotation that is continuous at its links is null: `n` null modes. `clique`
    /// adds a dense block over the first `clique` components' columns, as a level touching them
    /// would.
    fn ring(n: usize, clique: usize, seed: u64) -> Vec<(u32, u32, f64)> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut dense = vec![0.0; 4 * n * n];
        let add = |a: usize, b: usize, v: f64, dense: &mut Vec<f64>| {
            dense[a.max(b) * 2 * n + a.min(b)] += v;
        };
        for k in 0..n {
            let (x, w) = (rng.random::<f64>() * 9.0, 0.5 + rng.random::<f64>());
            let next = (k + 1) % n;
            let d = [
                (2 * k, 1.0),
                (2 * k + 1, x),
                (2 * next, -1.0),
                (2 * next + 1, -x),
            ];
            for &(a, da) in &d {
                for &(b, db) in &d {
                    if a >= b {
                        add(a, b, w * da * db, &mut dense);
                    }
                }
            }
        }
        let v: Vec<f64> = (0..2 * clique).map(|_| rng.random::<f64>() - 0.5).collect();
        for a in 0..2 * clique {
            for b in 0..=a {
                add(a, b, v[a] * v[b], &mut dense);
            }
        }
        let mut lower = Vec::new();
        for c in 0..2 * n {
            for r in c..2 * n {
                if dense[r * 2 * n + c] != 0.0 {
                    lower.push((c as u32, r as u32, dense[r * 2 * n + c]));
                }
            }
        }
        lower
    }

    /// `S y` over lower triplets.
    fn mul(lower: &[(u32, u32, f64)], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        for &(c, r, v) in lower {
            out[r as usize] += v * y[c as usize];
            if r != c {
                out[c as usize] += v * y[r as usize];
            }
        }
        out
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// `‖S y − x‖ / (‖S‖_F ‖y‖)` for `x = S z`, `y = S⁺x` by the factor.
    fn backward(lower: &[(u32, u32, f64)], factor: &CoarseFactor, dim: usize) -> f64 {
        let z: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.7).sin()).collect();
        let x = mul(lower, &z);
        let mut y = x.clone();
        let mut buffer = MemBuffer::new(factor.scratch());
        factor.solve(&mut y, MemStack::new(&mut buffer));
        let r: Vec<f64> = mul(lower, &y).iter().zip(&x).map(|(a, b)| a - b).collect();
        let frobenius = lower.iter().map(|e| e.2 * e.2).sum::<f64>().sqrt();
        norm(&r) / (frobenius * norm(&y))
    }

    /// A long ring's null modes drop, and the factor solves `S₀` on its range: measured backward
    /// error 1.1e-16 at 1500 components.
    #[test]
    fn a_long_ring_with_null_modes_solves_on_its_range() {
        let lower = ring(1500, 0, 3);
        let factor = CoarseFactor::new(3000, lower.clone(), 30_000).unwrap();
        let error = backward(&lower, &factor, 3000);
        assert!(error <= 1e-13, "{error:e}");
    }

    /// The solve is a reflexive generalized inverse, `X S₀ X = X`.
    /// Measured on the 1500-component ring: 5.0e-9, the ring's conditioning on rounding; null
    /// pivots factored as 1 instead leave 0.52.
    #[test]
    fn a_long_ring_solve_is_a_reflexive_inverse() {
        let lower = ring(1500, 0, 3);
        let factor = CoarseFactor::new(3000, lower.clone(), 30_000).unwrap();
        let mut buffer = MemBuffer::new(factor.scratch());
        let mut y: Vec<f64> = (0..3000).map(|i| (i as f64 * 1.3).cos()).collect();
        factor.solve(&mut y, MemStack::new(&mut buffer));
        let mut w = mul(&lower, &y);
        factor.solve(&mut w, MemStack::new(&mut buffer));
        let gap: Vec<f64> = w.iter().zip(&y).map(|(a, b)| a - b).collect();
        let error = norm(&gap) / norm(&y);
        assert!(error <= 1e-7, "{error:e}");
    }
}
