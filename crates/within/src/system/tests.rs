//! Orthogonalization numerics per term: orthonormal level Grams, identification, float range
//! and thread-count independence.

use crate::design::Channel;
use crate::design::Effect;
use rstest::rstest;

use super::*;

const F0: [u32; 6] = [0, 0, 0, 1, 1, 1];
const Z0: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const Z1: [f64; 6] = [1.0, 4.0, 9.0, 16.0, 25.0, 36.0];
const G: [u32; 6] = [0, 1, 2, 0, 1, 2];
const F2: [u32; 6] = [0, 1, 0, 1, 0, 1];
const Z2: [f64; 6] = [2.0, 7.0, 1.0, 8.0, 3.0, 9.0];
const YEAR: [f64; 11] = [6.0, 8.0, 10.0, 7.0, 5.0, 3.0, 0.0, 4.0, 1.0, 9.0, 2.0];

/// Two slope-bearing terms around a plain one; term 0 is dominant and sorted
/// so the locality sort stays a no-op.
fn three_term_effects() -> Vec<Effect<'static>> {
    vec![
        Effect::new(&F0, true, [&Z0[..], &Z1[..]]).unwrap(),
        Effect::new(&G, true, []).unwrap(),
        Effect::new(&F2, true, [&Z2[..]]).unwrap(),
    ]
}

#[test]
fn orthogonalizes_each_slope_bearing_term() {
    let design = Design::new(three_term_effects())
        .unwrap()
        .reduce(None)
        .unwrap();
    assert!(design.unidentified().next().is_none());
    for term in [0, 2] {
        assert_level_grams_orthonormal(&design, term, 1e-12);
    }
}

#[test]
fn unidentified_directions_ascend_across_terms() {
    // Index-order term iteration keeps the list ascending without any sort.
    let f0 = [0u32, 0, 1, 1, 2, 2];
    let z0 = [1.0, 2.0, 5.0, 5.0, 3.0, 7.0];
    let f1 = [0u32, 1, 0, 1, 0, 1];
    let z1 = [4.0, 1.0, 4.0, 2.0, 4.0, 3.0];
    let effects = vec![
        Effect::new(&f0, true, [&z0[..]]).unwrap(),
        Effect::new(&f1, true, [&z1[..]]).unwrap(),
    ];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    assert_eq!(
        design.unidentified().collect::<Vec<_>>(),
        vec![
            CoefficientPosition {
                channel: Channel { term: 0, column: 1 },
                level: 1,
            },
            CoefficientPosition {
                channel: Channel { term: 1, column: 1 },
                level: 0,
            },
        ]
    );
}

/// Welford's mean of this order is `5 + 2⁻⁵⁰`, so plain centering leaves the mean year a noise load.
#[test]
fn an_observation_at_its_level_mean_loads_exactly_zero() {
    let level = [0u32; 11];
    let effects = vec![Effect::new(&level, true, [&YEAR[..]]).unwrap()];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    let mean_year = YEAR.iter().position(|&y| y == 5.0).unwrap();
    assert_eq!(design.split.slopes[0].columns()[0][mean_year], 0.0);
}

#[rstest]
#[case::level_sum(|_| 1e306)]
#[case::spread(|i| if i % 2 == 0 { 1e307 } else { -1e307 })]
fn a_sum_past_the_float_range_still_orthogonalizes_finitely(#[case] huge_at: fn(usize) -> f64) {
    let n = 200;
    let level = vec![0u32; n];
    let huge: Vec<f64> = (0..n).map(huge_at).collect();
    let year: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let effects = vec![Effect::new(&level, true, [&huge[..], &year[..]]).unwrap()];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    let columns = design.split.slopes[0].columns();
    assert!(columns.iter().flatten().all(|u| u.is_finite()));
}

/// Leaves of one level start from shifts `0` and `±1e308`; merging them must not overflow.
#[test]
fn merging_partial_means_across_the_float_range_stays_finite() {
    let leaf = 1 << 14;
    let z: Vec<f64> = [0.0, 0.0, -1e308, 9e307]
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, leaf))
        .collect();
    let level = vec![0u32; z.len()];
    // Light enough that `Σw·z²` stays finite, heavy enough that the level's `Σw` is normal.
    let weights = vec![4e-313; z.len()];
    let effects = vec![Effect::new(&level, true, [&z[..]]).unwrap()];
    let design = Design::new(effects)
        .unwrap()
        .reduce(Some(&weights))
        .unwrap();
    assert!(design.unidentified().next().is_none());
    let columns = design.split.slopes[0].columns();
    assert!(columns[0].iter().all(|u| u.is_finite()));
}

/// Per level, `z_j − c_j = a_j + Σ_k γ_jk·u_k` on every row, the levels' second slope a shifted
/// copy of the first (a stayer's tenure), a constant, a free slope, a multiple of the first, and a
/// shifted copy off by `δ = 1e-6`, which the rank tolerance drops though it is not exact.
#[rstest]
fn caller_slopes_reproduce_each_slope_on_its_level(#[values(true, false)] intercept: bool) {
    let d = 1e-6;
    let level = [
        0u32, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
    ];
    let experience = [
        1.0, 2.0, 3.0, 4.0, 2.0, 5.0, 3.0, 7.0, 1.0, 3.0, 2.0, 6.0, 1.0, 2.0, 3.0, 5.0, 1.0, 2.0,
        3.0, 4.0,
    ];
    let tenure = [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        4.0,
        4.0,
        4.0,
        2.0,
        1.0,
        5.0,
        3.0,
        2.0,
        4.0,
        6.0,
        10.0,
        0.0 + d,
        1.0 - d,
        2.0 - d,
        3.0 + d,
    ];
    let weights: Vec<f64> = (0..level.len()).map(|i| 0.5 + (i % 3) as f64).collect();
    let effects = vec![Effect::new(&level, intercept, [&experience[..], &tenure[..]]).unwrap()];
    let design = Design::new(effects)
        .unwrap()
        .reduce(Some(&weights))
        .unwrap();
    let slopes = &design.split.slopes[0];
    let dropped = (0..5)
        .filter(|&l| slopes.dropped(l).next().is_some())
        .count();
    assert_eq!(dropped, if intercept { 4 } else { 1 });

    let origin = [2.5, -1.0];
    let mut map = vec![0.0; 2 * 3];
    let (mut worst, mut near) = (0.0f64, 0.0f64);
    for l in 0..5 {
        slopes.caller_slopes(l, &origin, &mut map);
        for i in (0..level.len()).filter(|&i| level[i] as usize == l) {
            let u = [slopes.columns()[0][i], slopes.columns()[1][i]];
            for (j, z) in [experience[i], tenure[i]].into_iter().enumerate() {
                let row = &map[j * 3..][..3];
                let error = (row[0] + row[1] * u[0] + row[2] * u[1] - (z - origin[j])).abs();
                if l == 4 && slopes.dropped(4).any(|k| k == j) {
                    near = near.max(error);
                } else {
                    worst = worst.max(error);
                }
            }
        }
    }
    // Dropped below the rank tolerance, the slope misses its weighted residual, which spreads the
    // ±δ unevenly: measured 1.18δ.
    assert!(
        near <= 1.25 * d,
        "off by {near:e} on the near-collinear level"
    );
    assert_eq!(
        near > 0.0,
        intercept,
        "only with an intercept does level 4 drop a slope"
    );
    // Rounding of values up to 10: measured 8.9e-16, here bounded by 16 ulps of 10.
    assert!(worst <= 16.0 * f64::EPSILON * 10.0, "off by {worst:e}");
}

/// `diagonal_blocks` is each term's `Δ_q` as the rows sum it, through an erased level (rows 4–5
/// weigh 0) and a dropped slope (a constant on level 3 of term 0), and `G_ee⁻¹` inverts `e`'s:
/// `g·g⁻¹ = 1` where `g > 0`, `g⁻¹ = 0` where `g = 0`.
#[test]
fn diagonal_blocks_are_the_rows_and_invert_to_the_eliminated_inverse() {
    let f0 = [0u32, 0, 1, 1, 2, 2, 3, 3];
    let z0 = [1.0, 3.0, 2.0, 5.0, 4.0, 4.0, 6.0, 6.0];
    let f1 = [0u32, 1, 0, 1, 0, 1, 0, 1];
    let z1 = [2.0, 7.0, 1.0, 8.0, 3.0, 9.0, 5.0, 4.0];
    let weights = [1.0, 2.0, 0.5, 1.5, 0.0, 0.0, 3.0, 1.0];
    let effects = vec![
        Effect::new(&f0, true, [&z0[..]]).unwrap(),
        Effect::new(&f1, true, [&z1[..]]).unwrap(),
    ];
    let design = Design::new(effects)
        .unwrap()
        .reduce(Some(&weights))
        .unwrap();
    let split = &design.split;
    let blocks = |term| diagonal_blocks(&split.incidence, &split.slopes, &split.weights, term);
    for term in 0..2 {
        let width = split.term(term).layout().n_columns();
        let rows = row_grams(&design, term);
        for (k, &g) in blocks(term).iter().enumerate() {
            let (level, c) = (k / width, k % width);
            let r = rows[level * width * width + c * width + c];
            // Measured: at most 2ε relative (4.4e-16), the slopes' unit norm against their sum.
            assert!(
                (g - r).abs() <= 4.0 * f64::EPSILON * r.max(1.0),
                "term {term} entry {k}: {g} vs {r}"
            );
        }
    }
    let gram = blocks(split.incidence.sort_term());
    assert!(
        gram.contains(&0.0),
        "the fixture needs an erased level or a dropped slope on e"
    );
    for (&g, &inverse) in gram.iter().zip(&split.eliminated_inverse) {
        if g > 0.0 {
            assert!((g * inverse - 1.0).abs() <= f64::EPSILON, "{g} · {inverse}");
        } else {
            assert_eq!(inverse, 0.0);
        }
    }
}

/// Slopes spread over ~1e-9 of their size; a running mean's rounding would show in the Gram.
#[test]
fn a_large_offset_still_orthogonalizes_to_the_identity() {
    let z0: Vec<f64> = YEAR.iter().map(|t| 1e9 + 0.1 * t).collect();
    let z1: Vec<f64> = YEAR
        .iter()
        .map(|t| 1e9 + 0.1 * t + 0.03 * (t * t % 7.0))
        .collect();
    let level = [0u32; 11];
    let effects = vec![Effect::new(&level, true, [&z0[..], &z1[..]]).unwrap()];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    assert!(design.unidentified().next().is_none());
    assert_level_grams_orthonormal(&design, 0, 1e-12);
}

/// `D̃_tᵀ W D̃_t` per level of `term` as the rows sum it, a row-major `width × width` block each.
fn row_grams(design: &ReducedDesign<'_>, term: usize) -> Vec<f64> {
    let t = design.split.term(term);
    let width = t.layout().n_columns();
    let w = |i: usize| design.split.weights.weight(i);
    let a = |i: usize, c: usize| t.loading(c).map_or(1.0, |z| z[i]);
    let mut grams = vec![0.0; t.layout().n_levels() * width * width];
    for (i, &level) in t.levels().iter().enumerate() {
        let g = &mut grams[level as usize * width * width..][..width * width];
        for j in 0..width {
            for k in 0..width {
                g[j * width + k] += w(i) * a(i, j) * a(i, k);
            }
        }
    }
    grams
}

/// Per level of `term`: an identified slope has unit norm, a dropped one is zero, and columns,
/// intercept included, are orthogonal to `tol` relative to their norms.
fn assert_level_grams_orthonormal(design: &ReducedDesign<'_>, term: usize, tol: f64) {
    let t = design.split.term(term);
    let width = t.layout().n_columns();
    let first_slope = usize::from(t.layout().intercept());
    let grams = row_grams(design, term);
    for (level, g) in grams.chunks_exact(width * width).enumerate() {
        let dropped = design
            .unidentified()
            .filter(|p| {
                p.channel.term == term && p.level == level && p.channel.column >= first_slope
            })
            .count();
        let diag = |j: usize| g[j * width + j];
        for j in first_slope..width {
            let expected = if j < width - dropped { 1.0 } else { 0.0 };
            assert!(
                (diag(j) - expected).abs() <= tol,
                "term {term} level {level}: ‖u{j}‖² = {}",
                diag(j)
            );
        }
        for j in 0..width {
            for k in (0..width).filter(|&k| k != j && diag(j) > 0.0 && diag(k) > 0.0) {
                let cosine = g[j * width + k] / (diag(j) * diag(k)).sqrt();
                assert!(
                    cosine.abs() <= tol,
                    "term {term} level {level}: cos(u{j}, u{k}) = {cosine:e}"
                );
            }
        }
    }
}

#[test]
fn three_near_collinear_slopes_in_one_level_stay_orthonormal() {
    let d = 3e-5;
    let z0 = [1.0, 1.0, 1.0, 1.0];
    let z1 = [1.0 + d, 1.0 - d, 1.0, 1.0];
    let z2 = [1.0, 1.0, 1.0 + d, 1.0 - d];
    let effects = vec![Effect::new(&[0u32; 4], false, [&z0[..], &z1[..], &z2[..]]).unwrap()];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    assert!(design.unidentified().next().is_none());
    assert_level_grams_orthonormal(&design, 0, 1e-14);
}

/// Rounded to one `f64`, both means put the columns `1 ulp` apart; exactly centred, they coincide.
#[test]
fn a_spread_at_the_mean_rounding_is_centred_exactly() {
    let eps = f64::EPSILON;
    let z0 = [1.0, 1.0 + eps];
    let z1 = [1.0 + eps, 1.0 + 2.0 * eps];
    let effects = vec![Effect::new(&[0u32; 2], true, [&z0[..], &z1[..]]).unwrap()];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    let unidentified: Vec<_> = design.unidentified().collect();
    assert_eq!(unidentified.len(), 1, "{unidentified:?}");
    assert_ne!(unidentified[0].channel.column, 0);
    assert_level_grams_orthonormal(&design, 0, 1e-14);
}

/// Without an intercept a common mean is itself a slope direction, so only centred slopes get one.
#[rstest]
fn near_collinear_large_mean_slopes_stay_orthonormal(
    #[values(true, false)] intercept: bool,
    #[values("unweighted", "weighted", "zero weights")] weighting: &str,
) {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    let (n_levels, rows) = (40, 25);
    let n = n_levels * rows;
    let mean = if intercept { 1e6 } else { 0.0 };
    let mut rng = SmallRng::seed_from_u64(514);
    let levels: Vec<u32> = (0..n).map(|i| (i / rows) as u32).collect();
    let base: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
    let zs: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            (0..n)
                .map(|i| {
                    let noise = if j == 0 {
                        0.0
                    } else {
                        1e-4 * (rng.random::<f64>() - 0.5)
                    };
                    mean + 1.7 * base[i] + noise
                })
                .collect()
        })
        .collect();
    let weights: Option<Vec<f64>> = match weighting {
        "unweighted" => None,
        "weighted" => Some((0..n).map(|_| 0.2 + rng.random::<f64>()).collect()),
        _ => Some(
            (0..n)
                .map(|i| {
                    if i < rows || i % rows < 2 {
                        0.0
                    } else {
                        0.2 + rng.random::<f64>()
                    }
                })
                .collect(),
        ),
    };
    let effects = vec![Effect::new(&levels, intercept, zs.iter().map(Vec::as_slice)).unwrap()];
    let design = Design::new(effects)
        .unwrap()
        .reduce(weights.as_deref())
        .unwrap();
    let expected: Vec<CoefficientPosition> = if weighting == "zero weights" {
        (0..design.split.term(0).layout().n_columns())
            .map(|column| CoefficientPosition {
                channel: Channel { term: 0, column },
                level: 0,
            })
            .collect()
    } else {
        Vec::new()
    };
    assert_eq!(design.unidentified().collect::<Vec<_>>(), expected);
    assert_level_grams_orthonormal(&design, 0, 1e-14);
}

/// By-row terms, a level past one leaf, and several level and row chunks: every piece the
/// reduction fixes runs, so only scheduling varies with the thread count.
#[test]
fn orthogonalization_is_bitwise_identical_across_thread_counts() {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    let n: usize = 300_000;
    let mut rng = SmallRng::seed_from_u64(515);
    let big: Vec<u32> = (0..n)
        .map(|i| if i % 3 == 0 { 0 } else { 1 + (i % 5000) as u32 })
        .collect();
    let small: Vec<u32> = (0..n)
        .map(|i| {
            if i % 3 == 1 {
                0
            } else {
                1 + ((i * 7919) % 2000) as u32
            }
        })
        .collect();
    let few: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
    let mut column =
        |mean: f64| -> Vec<f64> { (0..n).map(|_| mean + rng.random::<f64>()).collect() };
    let (z0, z1, z2, z3, z4) = (
        column(1e6),
        column(0.0),
        column(3.0),
        column(-2.0),
        column(1e3),
    );
    let weights: Vec<f64> = (0..n)
        .map(|i| {
            if i % 17 == 0 {
                0.0
            } else {
                0.5 + (i % 11) as f64 / 11.0
            }
        })
        .collect();
    let prepare = || {
        let effects = vec![
            Effect::new(&big, true, [&z0[..]]).unwrap(),
            Effect::new(&small, true, [&z1[..], &z2[..]]).unwrap(),
            Effect::new(&few, false, [&z3[..], &z4[..]]).unwrap(),
        ];
        Design::new(effects)
            .unwrap()
            .reduce(Some(&weights))
            .unwrap()
    };
    let bits = || {
        let design = prepare();
        let mut x: Vec<f64> = (0..design.layout().n_dofs())
            .map(|i| (i as f64).sin())
            .collect();
        design.split.back_transform(&mut x);
        let slopes: Vec<u64> = (design.split.slopes.iter())
            .flat_map(|s| s.columns().iter().flatten().map(|u| u.to_bits()))
            .collect();
        let incidence = &design.split.incidence;
        let terms = || (0..design.layout().n_terms()).map(|t| incidence.term(t));
        let by_row = terms().filter(|t| t.by_row()).count();
        let largest_by_level = terms()
            .filter(|t| !t.by_row())
            .map(|t| {
                let mut rows = vec![0usize; t.layout().n_levels()];
                for &l in t.levels() {
                    rows[l as usize] += 1;
                }
                rows.into_iter().max().unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        assert!(by_row >= 1, "the fixture needs a by-row term");
        assert!(
            largest_by_level > crate::design::LEVEL_LEAF,
            "the fixture needs a by-level term with a level past one leaf"
        );
        (
            slopes,
            x.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
            design
                .diag_s
                .values()
                .iter()
                .map(|e| e.to_bits())
                .collect::<Vec<_>>(),
        )
    };
    inflight::parallel::testing::assert_pool_independent(bits);
}

/// A level whose rows all weigh zero leaves its intercept unidentified, with or without slopes.
#[rstest]
fn a_weightless_level_leaves_its_intercept_unidentified(#[values(0, 1)] n_slopes: usize) {
    let f = [0u32, 0, 1, 1, 2, 2];
    let z = [1.0, 2.0, 3.0, 5.0, 4.0, 7.0];
    let g = [0u32, 1, 0, 1, 0, 1];
    let weights = [1.0, 2.0, 0.0, 0.0, 3.0, 1.0];
    let slopes: Vec<&[f64]> = [&z[..]].into_iter().take(n_slopes).collect();
    let effects = vec![
        Effect::new(&f, true, slopes).unwrap(),
        Effect::new(&g, true, []).unwrap(),
    ];
    let design = Design::new(effects)
        .unwrap()
        .reduce(Some(&weights))
        .unwrap();
    let intercept = CoefficientPosition {
        channel: Channel { term: 0, column: 0 },
        level: 1,
    };
    let unidentified: Vec<_> = design.unidentified().collect();
    assert_eq!(unidentified.first(), Some(&intercept), "{unidentified:?}");
    assert_eq!(unidentified.len(), 1 + n_slopes, "{unidentified:?}");
}

/// Wide terms fold their means in groups of four and their Gram in chunks of six entries.
#[rstest]
fn wide_slope_terms_stay_orthonormal(
    #[values(4, 5, 7)] n_slopes: usize,
    #[values(true, false)] weighted: bool,
) {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    let (n_levels, rows) = (30, 40);
    let n = n_levels * rows;
    let mut rng = SmallRng::seed_from_u64(7);
    let levels: Vec<u32> = (0..n).map(|i| (i % n_levels) as u32).collect();
    let t: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
    let zs: Vec<Vec<f64>> = (1..=n_slopes)
        .map(|p| {
            t.iter()
                .map(|x| 1e3 * p as f64 + x.powi(p as i32))
                .collect()
        })
        .collect();
    let weights: Option<Vec<f64>> =
        weighted.then(|| (0..n).map(|_| 0.2 + rng.random::<f64>()).collect());
    let slopes: Vec<&[f64]> = zs.iter().map(|z| &z[..]).collect();
    let effects = vec![Effect::new(&levels, true, slopes).unwrap()];
    let design = Design::new(effects)
        .unwrap()
        .reduce(weights.as_deref())
        .unwrap();
    assert!(design.unidentified().next().is_none());
    assert_level_grams_orthonormal(&design, 0, 1e-12);
}
