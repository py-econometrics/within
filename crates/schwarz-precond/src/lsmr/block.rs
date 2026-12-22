//! Block LSMR of width `K` on one map `M`, with deflation. It is the crate's one LSMR:
//! [`mlsmr`] is its width 1.
//!
//! **Bidiagonalization.** Block Golub–Kahan in the `M⁻¹` metric, the blocks of shrinking rank:
//! `B = U₁C₀`, `AᵀU_k − P̃_{k−1}E_kᵀ = P̃_k D_kᵀ` with `V_k = M P̃_k`, `V_kᵀP̃_k = I`, and
//! `A V_k − U_k D_k = U_{k+1}E_{k+1}`. `U_k` has `r_k` columns and `V_k` has `s_k`, with
//! `r₁ ≥ s₁ ≥ r₂ ≥ s₂ ≥ …`: a direction that vanishes against the block's scale is dropped
//! (deflated), never divided by and never replaced. A replacement would have to be orthogonal to
//! every earlier block, which a short recurrence cannot give. Each block's basis comes from
//! [`ortho`]: pivoted Cholesky of its Gram matrix, trusted only where the Gram matrix still holds
//! digits, the rest re-measured after an explicit projection.
//!
//! **No singular solves.** `D_k` has full column rank `s_k` by construction, so in exact arithmetic
//! the projected matrix has too, and LSMR's two triangular factors `ρ_k`, `ρ̄_k` (`s_k × s_k`) are as
//! well conditioned as the problem itself. Rounding breaks this where `A` has a null space: what
//! a block carries along it grows by `E_{k+1}/D_{k+1}` a step, no earlier block holds it to project
//! against, and once it fills a direction the projected matrix is singular and `x` takes an
//! arbitrary multiple of a null vector. Two limits stop it: [`TAU`] drops a direction before
//! dividing by it lifts the rounding, and a step whose `ρ̄_k` falls to [`SINGULAR`] is not taken but
//! ends the pass, whose columns restart from the `x` before it. So does a solve that meets a zero
//! or non-finite pivot; nothing non-finite reaches `x`.
//!
//! **Stops.** Each column stops as `mlsmr` stops one: its own [`Trigger`] reads the block's
//! estimates of its `‖r‖` (LSMR's own, from the third QR of Fong & Saunders §3.5 on blocks) and
//! `‖Âᵀr‖`, an audit measures its `x`, and [`Tolerances::certify`] decides. A certified column
//! freezes. A stop an audit refutes restarts its column from its `x`, a pass's refuted columns
//! together as the next block, while the budget and [`MAX_RESTARTS`] allow; past them it ends
//! `FalseConvergence`, measured. A column that shows its block no gradient runs a pass of its
//! own, which names its stop as `mlsmr` names one. With an [`EscalationPolicy`] the block hands
//! its open columns off together, and a pass may start warm: the block climbs a ladder of maps
//! as one column does.
//!
//! **Cost per iteration.** One `K`-wide apply each of `A`, `Aᵀ` and `M`; one pass over the
//! `n_obs` side (subtract and Gram, fused; `U` is kept unnormalized and its small factor carried)
//! and three over the `n` side. Its working set is `2 K n_obs + 6 K n` doubles, a column's share
//! what `mlsmr` holds for one. A certified column's `r` takes the storage of its right-hand side,
//! which the column needs no more, so its result costs the pass its `x` alone. A window
//! ([`BlockOptions::local_size`]) adds two passes over the `n` side per block it holds.
//!
//! **Range.** A pass works in units that keep its Gram matrices' squares in range: each column
//! in those of its right-hand side (of its start's residual, where that is far from it), and
//! `Â` in those of its first bidiagonal block where that is far from 1. The units are powers of
//! two, which change no digit, and what a pass measures and returns is in the caller's. A Gram
//! matrix whose squares still leave the range has its columns rescaled and is taken again.

use std::borrow::Cow;

use inflight::parallel::{Blocks, Split, Threads};

use super::kernels::{
    adjoint_image, alpha_from_vp, normalize, AlphaError, LSMR_UPDATE_CHUNK as CHUNK,
};
use super::magnitude::{exponent, ldexp, Magnitude};
use super::tolerances::{backward_error, Tolerances, Verdict};
use super::trigger::{Asked, Next, Trigger};
use super::{
    finite, invalid_input, validate_lsmr_inputs, vec_norm, EscalationPolicy, LsmrResult,
    LsmrStopReason, Progress, MAX_RESTARTS,
};
#[cfg(doc)]
use super::{mlsmr, MlsmrOptions};
use crate::{MemBuffer, MemStack, Operator, SolveError};
use inflight::pack::Packing;

/// The most columns [`block_mlsmr`] solves in one Krylov space: a wider block takes fewer iterations
/// and more memory. A column's answer depends on it, within `tol`.
pub const BLOCK_WIDTH: usize = 8;

/// Optional behaviors for [`block_mlsmr`].
#[derive(Clone, Copy, Default)]
pub struct BlockOptions<'a> {
    /// Hands the block's open columns off together, as [`MlsmrOptions::escalation`] hands one
    /// off: the rule reads the largest normal-equation residual among them, each relative to the
    /// pass's start.
    pub escalation: Option<&'a dyn EscalationPolicy>,
    /// A start `x₀` per column; the block solves for the corrections, its tolerances relative to
    /// `‖b‖` as `mlsmr`'s are.
    pub start: Option<&'a [&'a [f64]]>,
    /// As [`MlsmrOptions::local_size`], counted in blocks: each new right block is made
    /// orthogonal to that many before it. Costs `2 · local_size · n` doubles per column.
    pub local_size: Option<usize>,
}

/// Block LSMR on the columns `bs`, in blocks of at most [`BLOCK_WIDTH`] as even as their count
/// allows (zero columns without a start are solved by zero first): each column's result is what
/// [`mlsmr`] promises for it alone, and one column is `mlsmr`.
///
/// A column the block certifies gives its right-hand side's storage to the result's residual:
/// that `bs[j]` is left empty. Every other one is left as it came.
pub fn block_mlsmr(
    a: &dyn Operator,
    bs: &mut [Vec<f64>],
    m: &dyn Operator,
    tol: f64,
    maxiter: usize,
    options: BlockOptions<'_>,
) -> Result<Vec<LsmrResult>, SolveError> {
    Ok(solve(a, bs, m, tol, maxiter, options)?.0)
}

/// What one block solve did.
#[derive(Debug, Default, Clone)]
pub(crate) struct Stats {
    /// Block iterations.
    pub(crate) iterations: usize,
    /// Right-hand-side directions dropped at the start.
    pub(crate) deflated_rhs: usize,
    /// `U` and `V` directions dropped later.
    pub(crate) deflated: usize,
    /// Columns a pass left to a later one: a refuted stop restarting from its iterate, or a
    /// column running alone where its block showed it no gradient.
    pub(crate) restarts: usize,
    /// The projected matrix was singular, or a small solve met a zero or non-finite pivot.
    pub(crate) breakdown: bool,
    /// Per audit: iteration, column, estimated `‖r‖`, measured `‖r‖`.
    pub(crate) audits: Vec<(usize, usize, f64, f64)>,
}

/// A column's right-hand side.
pub(super) enum Rhs<'a> {
    /// The caller's vector: a certified column's residual is written where it stood, and the
    /// vector left empty.
    Given(&'a mut Vec<f64>),
    /// A borrowed one, left as it is: a certified column's residual is a vector of its own.
    Lent(&'a [f64]),
}

impl std::ops::Deref for Rhs<'_> {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        match self {
            Rhs::Given(b) => b,
            Rhs::Lent(b) => b,
        }
    }
}

/// [`block_mlsmr`] with its [`Stats`].
pub(crate) fn solve(
    a: &dyn Operator,
    bs: &mut [Vec<f64>],
    m: &dyn Operator,
    tol: f64,
    maxiter: usize,
    options: BlockOptions<'_>,
) -> Result<(Vec<LsmrResult>, Stats), SolveError> {
    let mut bs: Vec<Rhs<'_>> = bs.iter_mut().map(Rhs::Given).collect();
    solve_columns(a, &mut bs, m, tol, maxiter, options)
}

/// The solve behind [`block_mlsmr`] and [`mlsmr`]: passes until every column has
/// ended.
pub(super) fn solve_columns(
    a: &dyn Operator,
    bs: &mut [Rhs<'_>],
    m: &dyn Operator,
    tol: f64,
    maxiter: usize,
    options: BlockOptions<'_>,
) -> Result<(Vec<LsmrResult>, Stats), SolveError> {
    let n = a.ncols();
    if m.nrows() != n || m.ncols() != n {
        return Err(invalid_input(format!(
            "preconditioner shape {}x{} must match operator column count {n}",
            m.nrows(),
            m.ncols(),
        )));
    }
    // Each column's scan on its own thread, as a spread batch has it; the first column's error.
    Threads::All.try_for_each_item(&*bs, |_, b| validate_lsmr_inputs(a, b, tol))?;
    if let Some(starts) = options.start {
        if starts.len() != bs.len() {
            return Err(invalid_input(format!(
                "{} starts for {} columns",
                starts.len(),
                bs.len()
            )));
        }
        for x0 in starts {
            if x0.len() != n {
                return Err(invalid_input(format!(
                    "warm-start length {} does not match operator column count {n}",
                    x0.len()
                )));
            }
            if let Some((index, value)) = x0.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(invalid_input(format!(
                    "warm-start entry {index} must be finite, got {value}"
                )));
            }
        }
    }
    let mut stats = Stats::default();
    let mut results: Vec<Option<LsmrResult>> = (0..bs.len()).map(|_| None).collect();
    // A zero column with no start is solved by zero; from a start it is a column like any other.
    let mut first = Vec::new();
    for (column, b) in bs.iter().enumerate() {
        let x = options.start.map(|s| Cow::Borrowed(s[column]));
        if x.is_some() || b.iter().any(|&v| v != 0.0) {
            first.push(Member {
                column,
                x,
                carried: Carried::default(),
            });
        } else {
            results[column] = Some(LsmrResult {
                x: vec![0.0; n],
                iterations: 0,
                residual_norm: 0.0,
                normal_eq_residual: 0.0,
                stop_reason: LsmrStopReason::ZeroRhs,
                true_residual: None,
            });
        }
    }
    let run = Run {
        a,
        m,
        tol,
        maxiter,
        escalation: options.escalation,
        window: options.local_size.unwrap_or(0).min(a.nrows().min(n)),
    };
    // Blocks of at most `BLOCK_WIDTH`, as even as the count allows; the queue pops the first
    // first.
    let mut first = first.into_iter();
    let mut queue: Vec<Group> = (Packing::even().up_to(BLOCK_WIDTH))
        .packs(first.len())
        .map(|(width, _)| Group {
            members: first.by_ref().take(width).collect(),
            spent: 0,
        })
        .collect();
    queue.reverse();
    // One pass for the block, one more per restart of its refuted stops, and one of its own for
    // a column the block could not carry.
    while let Some(Group { members, spent }) = queue.pop() {
        let k = members.len();
        let mut columns: Vec<&mut Rhs<'_>> = bs
            .iter_mut()
            .enumerate()
            .filter_map(|(j, b)| members.iter().any(|m| m.column == j).then_some(b))
            .collect();
        let starts: Option<Vec<&[f64]>> = members.iter().map(|m| m.x.as_deref()).collect();
        let carried: Vec<Carried> = members.iter().map(|m| m.carried).collect();
        let (outcomes, iterations) = inflight::with_width!(k, K => pass::<K>(&run, &mut columns, starts.as_deref(), &carried, spent, &mut stats)?);
        let mut again = Vec::new();
        for (member, outcome) in members.into_iter().zip(outcomes) {
            match outcome {
                Outcome::Ended(result) => results[member.column] = Some(result),
                Outcome::Restart { x, refuted } => again.push(Member {
                    column: member.column,
                    x: Some(Cow::Owned(x)),
                    carried: Carried {
                        restarts: member.carried.restarts + 1,
                        refuted: Some(refuted),
                    },
                }),
                Outcome::Alone { spent: here } => {
                    stats.restarts += 1;
                    queue.push(Group {
                        members: vec![member],
                        spent: spent + here,
                    });
                }
            }
        }
        stats.restarts += again.len();
        if !again.is_empty() {
            queue.push(Group {
                members: again,
                spent: spent + iterations,
            });
        }
    }
    Ok((
        results
            .into_iter()
            .map(|r| r.expect("every column ends"))
            .collect(),
        stats,
    ))
}

/// A column in a pass: where it starts and what it carries.
struct Member<'a> {
    /// Its index in the caller's `bs`; a group's members are in this order.
    column: usize,
    x: Option<Cow<'a, [f64]>>,
    carried: Carried,
}

/// Columns that run a pass together, `spent` iterations into the budget. Either all have a start
/// or none has.
struct Group<'a> {
    members: Vec<Member<'a>>,
    spent: usize,
}

/// `f(first row, rows)` over `input`, cut as the pool has threads.
fn each<P: Split>(input: P, f: impl Fn(usize, P) + Sync) {
    Threads::All.for_each_chunk(input, CHUNK, f);
}

/// `leaf(first row, rows)` of each [`CHUNK`] rows of `input`, combined in a tree fixed by the row
/// count, so the bits do not depend on the thread count.
fn reduce<P: Split, T: Send>(
    input: P,
    leaf: impl Fn(usize, P) -> T + Sync,
    combine: impl Fn(T, T) -> T + Sync,
) -> T {
    let blocks = Blocks::new(input, CHUNK);
    Threads::All.fold_tree(blocks, |(start, rows)| leaf(start, rows), combine)
}

/// The entrywise `f` of two columns' values.
fn zip_with<T: Copy, const K: usize>(a: [T; K], b: [T; K], f: impl Fn(T, T) -> T) -> [T; K] {
    std::array::from_fn(|j| f(a[j], b[j]))
}

/// Rows a fused pass works on at a time, between its loops: 4 KiB a block at `K = 8`.
const TILE: usize = 64;

/// A right-hand-side direction is dropped where what is left of its column, after the earlier
/// ones are projected out, is this small against the column: rounding, not data.
const TAU_RHS: f64 = 1e-14;

/// A later direction is dropped where it is this small against `‖Â‖`'s floor. What is dropped
/// perturbs `A` by no more; what is kept is divided by its size, and the recurrence's rounding,
/// `ε‖Â‖`, with it. The two errors are equal at `√ε`; this is below it, so that a problem of
/// condition `1e9` keeps its directions, and well above `ε`, so that the space's end in some
/// directions does not fill the others with rounding.
const TAU: f64 = 1e-10;

/// [`TAU`] of a column alone. Its space ends in all its directions at once, which is where it has
/// converged: there is no other one for the rounding to spoil.
const TAU_ALONE: f64 = 1e-12;

/// A step of several columns whose `ρ̄` has a diagonal entry this small against `‖Â‖` is not taken.
/// The entries follow the projected matrix's singular values (LSMR's own condition estimate), and
/// one that small is a null direction of `A` that rounding brought in, or cannot be told from it.
/// So past a condition of `1e9` a block may refuse at a tight `tol` what its columns alone reach.
const SINGULAR: f64 = 1e-9;

/// A pivot of the Gram matrix's Cholesky is trusted while it keeps this share of its column's
/// squared norm: the Gram matrix holds `ε` of the squared norm, so the pivot still has digits.
const TRUSTED: f64 = 1e-6;

/// A pivot below this share of its column's squared norm leaves the basis orthonormal only to
/// `ε / share`: one more Cholesky pass on the transformed block restores it.
const CLEAN: f64 = 1e-3;

/// A column whose `‖Âᵀb‖` is at most this against `‖Â‖‖b‖` shows the block no gradient beyond
/// rounding: it runs a pass of its own, which names the stop as `mlsmr` names one.
const NO_GRADIENT: f64 = 1e-13;

/// Rounds one block's orthonormalization may take; a direction still unmeasured then is dropped.
const MAX_ROUNDS: usize = 8;

type Mk<const K: usize> = [[f64; K]; K];

/// What every pass of a solve shares.
struct Run<'a> {
    a: &'a dyn Operator,
    m: &'a dyn Operator,
    tol: f64,
    maxiter: usize,
    escalation: Option<&'a dyn EscalationPolicy>,
    /// Right blocks a pass keeps to reorthogonalise against; 0 for none.
    window: usize,
}

/// The audit that refuted a column's stop, for the pass that restarts from it: the refuting
/// pass's `‖Â‖` estimate and the measured backward error.
#[derive(Clone, Copy)]
struct Refutal {
    /// The `‖σÂ‖` estimate, and its `σ`.
    metric_norm_estimate: f64,
    sigma: f64,
    backward_error: f64,
}

/// What a column brings to a pass from the ones before.
#[derive(Clone, Copy, Default)]
struct Carried {
    /// Passes that restarted it from a refuted stop.
    restarts: usize,
    refuted: Option<Refutal>,
}

/// How a column leaves a pass.
enum Outcome {
    Ended(LsmrResult),
    /// A refuted stop with budget left: the next pass starts from `x`.
    Restart {
        x: Vec<f64>,
        refuted: Refutal,
    },
    /// The column runs a pass of its own from this pass's start, having spent `spent` here: the
    /// block showed it no gradient, or left its iterate not finite.
    Alone {
        spent: usize,
    },
}

/// A column's state in the pass.
enum Column {
    Open,
    /// An audit certified `x`: the column's result. Where the column owns its `b`,
    /// `r = b − A x` has taken `b`'s place and the result's residual is still to be moved.
    Certified(LsmrResult),
    /// A trigger's audit refuted the stop at iteration `at`, measuring `‖r‖ = residual` and the
    /// backward error (none where `‖r‖` is not finite); the column rides on in the block.
    Refuted {
        at: usize,
        residual: f64,
        backward_error: Option<f64>,
    },
    /// The block's metric shows the column no gradient at the pass's start.
    Alone,
}

#[derive(PartialEq)]
enum End {
    Budget,
    Escalated,
    Exhausted,
    Breakdown,
}

/// One pass of `K` columns, `spent` iterations into the run's budget: how each column leaves it,
/// and the iterations it took.
fn pass<const K: usize>(
    run: &Run<'_>,
    bs: &mut [&mut Rhs<'_>],
    starts: Option<&[&[f64]]>,
    carried: &[Carried],
    spent: usize,
    stats: &mut Stats,
) -> Result<(Vec<Outcome>, usize), SolveError> {
    let &Run {
        a,
        m,
        tol,
        maxiter,
        escalation,
        window,
    } = run;
    let tau = if K == 1 { TAU_ALONE } else { TAU };
    // What is left of the budget is this pass's own.
    let maxiter = maxiter - spent;
    let (nobs, n) = (a.nrows(), a.ncols());
    // Each column's scale and norm on its own thread.
    let mut sized = [(0.0, 0.0); K];
    Threads::All.for_each_item((&mut sized[..], &*bs), |_, (sized, b)| {
        *sized = (pow2_scale(b), vec_norm(b));
    });
    // `b` is finite entrywise, but its norm sets the tolerance and an ∞ there certifies anything.
    for &(_, norm) in &sized {
        finite(norm, "rhs norm")?;
    }
    // The pass solves for `x̂ = (x − x₀) / scale` from `r̂ = (b − A x₀) / scale`, a power of two per
    // column that brings its right-hand side's largest entry to about 1; what it measures and
    // returns is in the caller's units, as its tolerances are.
    let mut scale: [f64; K] = std::array::from_fn(|j| sized[j].0);
    // Relative to `‖b‖`; a zero `b` from a start is measured against `‖b − A x₀‖`, set below.
    let mut tolerances: Vec<Tolerances> =
        (0..K).map(|j| Tolerances::new(sized[j].1, tol)).collect();
    // The pass applies one operator at a time, a block's or an audit's of one column: one buffer
    // holds the largest of them.
    let single = a.scratch(1).or(m.scratch(1));
    let mut buffer = MemBuffer::new(a.scratch(K).or(m.scratch(K)).or(single));
    let mut columns: Vec<Column> = (0..K).map(|_| Column::Open).collect();
    let mut floor: Option<f64> = None;
    let mut last = [(f64::INFINITY, f64::INFINITY); K];
    // `‖Âᵀb‖` per column, which a normal-equation residual is reported against.
    let mut reference = [Magnitude::from(0.0); K];
    let mut it = 0;
    let mut end = End::Budget;

    // U₁ C₀ = (B − A X₀) / scale.
    let inv: [f64; K] = scale.map(|s| 1.0 / s);
    let mut u = vec![[0.0; K]; nobs];
    let b: [&[f64]; K] = std::array::from_fn(|j| &**bs[j]);
    // Whether scaling flushed an entry of column `j` that its `b` holds.
    let flushed = reduce(
        &mut u[..],
        |start, rows| {
            let mut flushed = [false; K];
            for (i, r) in rows.iter_mut().enumerate() {
                for j in 0..K {
                    let entry = b[j][start + i];
                    r[j] = entry * inv[j];
                    flushed[j] |= r[j].abs() < f64::MIN_POSITIVE && entry != 0.0;
                }
            }
            flushed
        },
        |a, b| zip_with(a, b, |a, b| a | b),
    );
    let mut q = vec![[0.0; K]; nobs];
    let mut x = vec![[0.0; K]; n];
    let mut p = vec![[0.0; K]; n];
    let mut v = vec![[0.0; K]; n];
    if let Some(starts) = starts {
        // A warm pass still reports against `‖Âᵀb‖`, as `mlsmr`'s does.
        apply(&mut buffer, a, true, &u, &mut p)?;
        apply(&mut buffer, m, false, &p, &mut v)?;
        let metric = metric_norms(&v, &p)?;
        for j in 0..K {
            // `Âᵀ` may bring an entry far below `‖b‖` back into range: that `b` is read unscaled.
            reference[j] = if flushed[j] {
                metric_gradient(a, m, b[j], sized[j].1, &mut buffer)?
            } else {
                Magnitude::product(metric[j], scale[j])
            };
        }
        each(&mut x[..], |start, rows| {
            for (i, r) in rows.iter_mut().enumerate() {
                for j in 0..K {
                    r[j] = starts[j][start + i];
                }
            }
        });
        apply(&mut buffer, a, false, &x, &mut q)?;
        // The residual in the caller's units, where every term is a double if the answer is.
        let peaks = reduce(
            (&mut u[..], &q[..]),
            |start, (u, q)| {
                let mut peak = [0.0f64; K];
                for (i, (u, q)) in u.iter_mut().zip(q).enumerate() {
                    for j in 0..K {
                        let r = b[j][start + i] - q[j];
                        u[j] = r * inv[j];
                        peak[j] = peak[j].max(size(r));
                    }
                }
                peak
            },
            |a, b| zip_with(a, b, f64::max),
        );
        each(&mut x[..], |_, rows| rows.fill([0.0; K]));
        // A residual far from its `b`'s scale takes its own, so the pass's coefficients stay
        // near 1 as a cold pass's are; it is formed again, since the first scaling rounded it.
        let mut own = [None; K];
        for j in 0..K {
            finite(peaks[j], "warm-start residual norm")?;
            if peaks[j] > 0.0 {
                let e = exponent(peaks[j]);
                if (e - exponent(scale[j])).abs() > WARM_HEADROOM {
                    own[j] = Some(-e);
                    scale[j] = ldexp(1.0, e);
                }
            }
        }
        if own.iter().any(Option::is_some) {
            each((&mut u[..], &q[..]), |start, (u, q)| {
                for (i, (u, q)) in u.iter_mut().zip(q).enumerate() {
                    for (j, e) in own.iter().enumerate() {
                        if let Some(e) = *e {
                            u[j] = ldexp(b[j][start + i] - q[j], e);
                        }
                    }
                }
            });
        }
        if (0..K).any(|j| sized[j].1 == 0.0) {
            let residuals = column_norms(&u);
            for j in (0..K).filter(|&j| sized[j].1 == 0.0) {
                tolerances[j] = Tolerances::new(residuals[j] * scale[j], tol);
            }
        }
    }
    let (scale, tolerances) = (scale, tolerances);
    // Column `j`'s iterate in the caller's units: its start plus the block's correction, which
    // solves for `σA` and so is `σ·scale` times the block's `x`.
    let lift = |j: usize, sigma: f64| {
        let lift = Pow2::new(exponent(scale[j]) + exponent(sigma));
        move |i: usize, entry: f64| match starts {
            Some(starts) => starts[j][i] + lift.times(entry),
            None => lift.times(entry),
        }
    };
    let iterate = |x: &[[f64; K]], j: usize, sigma: f64| -> Vec<f64> {
        let lift = lift(j, sigma);
        x.iter().enumerate().map(|(i, r)| lift(i, r[j])).collect()
    };
    // The iterate a column ends the pass with. A block of one ends with its column, whose iterate
    // is then `x` itself, lifted where it lies.
    let ending = |x: &mut Vec<[f64; K]>, j: usize, sigma: f64| -> Vec<f64> {
        if K > 1 {
            return iterate(x, j, sigma);
        }
        let lift = lift(j, sigma);
        let mut x = std::mem::take(x).into_flattened();
        x.iter_mut().enumerate().for_each(|(i, x)| *x = lift(i, *x));
        x
    };
    // `‖Âᵀr‖ / ‖Âᵀb‖` for the pass's estimate `normar` of column `j`.
    let relative = |normar: f64, j: usize, sigma: f64, reference: &[Magnitude; K]| -> f64 {
        (Magnitude::product(normar, scale[j]) / Magnitude::from(sigma) / reference[j]).to_f64()
    };
    let mut norms0 = [0.0; K];
    // What the pass's end reads of its last step: the `‖σÂ‖` estimate, and `σ`.
    let mut metric_norm_estimate = 0.0;
    let mut sigma = 1.0;
    'run: {
        let Some(first) = ortho(&mut u, None, K, None, 0.0, TAU_RHS)? else {
            end = End::Breakdown;
            break 'run;
        };
        stats.deflated_rhs += K - first.rank;
        transform(&mut u, None, &pad(&first.t), false);
        let c0 = first.coeff;
        let mut tu = Mat::eye(first.rank);

        // P̃₁ D₁ᵀ = AᵀU₁, V₁ = M P̃₁.
        apply(&mut buffer, a, true, &u, &mut p)?;
        apply(&mut buffer, m, false, &p, &mut v)?;
        let Some(start) = ortho(&mut v, Some(&mut p), first.rank, None, 0.0, tau)? else {
            end = End::Breakdown;
            break 'run;
        };
        stats.deflated += first.rank - start.rank;
        transform(&mut v, Some(&mut p), &pad(&start.t), false);
        let mut pt = p;
        let mut window = Window::new(window);
        window.push(&v, &pt);
        let mut rec = Recurrence::start(start.coeff.t(), &c0);
        for j in 0..K {
            // A gradient at rounding's level against `‖Â‖‖b‖` is none the block can read.
            norms0[j] = rec.zetabar.col_norm(j);
            let readable = norms0[j] > NO_GRADIENT * rec.metric_norm_estimate * c0.col_norm(j);
            if !readable {
                columns[j] = Column::Alone;
            }
            // A cold pass's first step reads `‖Âᵀb‖`; so does a warm one whose own is unusable.
            if !reference[j].is_normal() {
                reference[j] = Magnitude::product(norms0[j], scale[j]);
            }
            last[j] = (c0.col_norm(j) * scale[j], norms0[j]);
        }
        metric_norm_estimate = rec.metric_norm_estimate;
        // A restarted column triggers at the tolerance times the ratio its refuting audit
        // measured: this pass's metric backward error of the same `r` over the measured one.
        let mut triggers: Vec<Trigger<'_>> = (0..K)
            .map(|j| {
                let ratio = carried[j].refuted.map(|refuted| {
                    let alpha = norms0[j] / c0.col_norm(j);
                    alpha / refuted.metric_norm_estimate * refuted.sigma / refuted.backward_error
                });
                Trigger::new(&tolerances[j], ratio)
            })
            .collect();
        let mut h = v.clone();
        let mut hbar = vec![[0.0; K]; n];
        let mut p = vec![[0.0; K]; n];
        let mut rule = escalation.map(EscalationPolicy::handler);

        while it < maxiter && columns.iter().any(|c| matches!(c, Column::Open)) {
            if rec.d.c == 0 {
                end = End::Exhausted;
                break;
            }
            it += 1;
            // U_{k+1} E_{k+1} = A V_k − U_k D_k, `U` left as `ũ·tu`.
            apply(&mut buffer, a, false, &v, &mut q)?;
            let gram = sub_gram(&mut q, sigma, &u, &pad(&tu.mul(&rec.d)));
            let Some(left) = ortho(
                &mut q,
                None,
                rec.d.c,
                Some(gram),
                rec.metric_norm_estimate,
                tau,
            )?
            else {
                end = End::Breakdown;
                it -= 1;
                break;
            };
            stats.deflated += rec.d.c - left.rank;
            std::mem::swap(&mut u, &mut q);
            tu = left.t;
            let mut e = left.coeff;
            if it == 1 {
                // The bidiagonal's first block column is the first `‖Â‖` estimate. Where that
                // is far from 1 its squares leave the range, and the pass goes on with `σÂ` for
                // the power of two `σ` that brings it to about 1: no digit of an iterate changes,
                // and `U₂`, orthonormal, is `σÂ`'s as it is `Â`'s.
                let first = Mat::stack(&rec.d, &e);
                sigma = operator_scale((0..first.c).map(|j| first.col_norm(j)).fold(0.0, f64::max));
                if sigma != 1.0 {
                    rec = Recurrence::start(rec.d.scaled(sigma), &c0);
                    e = e.scaled(sigma);
                    for j in 0..K {
                        norms0[j] *= sigma;
                        last[j].1 *= sigma;
                    }
                }
            }
            // P̃_{k+1} D_{k+1}ᵀ = AᵀU_{k+1} − P̃_k E_{k+1}ᵀ, V_{k+1} = M P̃_{k+1}.
            let right = if e.r == 0 {
                Basis {
                    rank: 0,
                    t: Mat::zeros(0, 0),
                    coeff: Mat::zeros(0, 0),
                }
            } else {
                apply(&mut buffer, a, true, &u, &mut p)?;
                lincomb(&mut p, &pad(&tu.scaled(sigma)), &pt, &pad(&e.t()));
                apply(&mut buffer, m, false, &p, &mut v)?;
                window.clean(&mut v, &mut p);
                let mut basis = ortho(
                    &mut v,
                    Some(&mut p),
                    e.r,
                    None,
                    rec.metric_norm_estimate,
                    tau,
                );
                // The window cleans `v` and `p̃` apart, so a column that is down to rounding
                // drifts from `M p̃`: `v` is taken from `p̃` again, and an indefinite `M` stays
                // negative.
                if matches!(basis, Err(AlphaError::NegativeMetric)) && !window.blocks.is_empty() {
                    apply(&mut buffer, m, false, &p, &mut v)?;
                    basis = ortho(
                        &mut v,
                        Some(&mut p),
                        e.r,
                        None,
                        rec.metric_norm_estimate,
                        tau,
                    );
                }
                let Some(right) = basis? else {
                    end = End::Breakdown;
                    it -= 1;
                    break;
                };
                stats.deflated += e.r - right.rank;
                right
            };
            let Some(step) = rec.step(&e, right.coeff.t()) else {
                end = End::Breakdown;
                it -= 1;
                break;
            };
            metric_norm_estimate = rec.metric_norm_estimate;
            advance(
                &mut v,
                &p,
                &mut pt,
                &mut h,
                &mut hbar,
                &mut x,
                // `x` of `A` is `σ` times that of `σA`.
                [&pad(&right.t), &pad(&step.s), &pad(&step.z), &pad(&step.t)],
            );
            if right.rank > 0 {
                window.push(&v, &pt);
            }
            let mut asks: Vec<(usize, Option<Asked>)> = Vec::new();
            for j in 0..K {
                if matches!(columns[j], Column::Certified(_) | Column::Alone) {
                    continue;
                }
                let (residual, normar) = (step.residual[j], step.normar[j]);
                last[j] = (residual * scale[j], normar);
                if !matches!(columns[j], Column::Open) {
                    continue;
                }
                let estimate =
                    backward_error(Magnitude::from(normar), rec.metric_norm_estimate, residual);
                match triggers[j].ask(last[j].0, estimate) {
                    Next::Continue => {}
                    Next::Audit(asked) => asks.push((j, Some(asked))),
                    Next::ExitAudit => asks.push((j, None)),
                }
            }
            // Each asking column is measured as a column alone is.
            for (j, asked) in asks {
                let xj = iterate(&x, j, sigma);
                let (r, verdict) = audit(a, &xj, bs[j], &tolerances[j], &mut floor, &mut buffer)?;
                let measured = vec_norm(&r);
                stats.audits.push((spent + it, j, last[j].0, measured));
                let ends = match asked {
                    Some(asked) => triggers[j].ends_pass(asked, verdict.as_ref()),
                    None => true,
                };
                if !ends {
                    continue;
                }
                columns[j] = match verdict {
                    Some(Verdict::Certified(reason)) => {
                        // A column that owns its `b` needs it no more: `r` takes its place. A
                        // lent `b` stays, and `r` is the result's own.
                        let r = match &mut *bs[j] {
                            Rhs::Given(b) => {
                                **b = r;
                                None
                            }
                            Rhs::Lent(_) => Some(r),
                        };
                        Column::Certified(LsmrResult {
                            x: ending(&mut x, j, sigma),
                            iterations: spent + it,
                            residual_norm: measured,
                            normal_eq_residual: relative(last[j].1, j, sigma, &reference),
                            stop_reason: reason,
                            true_residual: r,
                        })
                    }
                    verdict => Column::Refuted {
                        at: it,
                        residual: measured,
                        backward_error: refuting(verdict),
                    },
                };
            }
            // The block stalls as its slowest open column does.
            let slowest = (0..K)
                .filter(|&j| matches!(columns[j], Column::Open))
                .map(|j| last[j].1 / norms0[j])
                .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
            if let (Some(rule), Some(normal_eq_residual)) = (rule.as_deref_mut(), slowest) {
                let progress = Progress {
                    iteration: spent + it,
                    normal_eq_residual,
                };
                // A rule firing on the last permitted iteration leaves nothing to hand off.
                if rule.should_escalate(progress) && it < maxiter {
                    end = End::Escalated;
                    break;
                }
            }
        }
    }
    drop((u, q, v));
    stats.iterations += it;
    stats.breakdown |= end == End::Breakdown;

    // What the pass left open: an exit audit where the space ended; the budget's or the rule's
    // verdict, unmeasured as `mlsmr` leaves it, where they ended it. A refuted column rode on:
    // its `x` has moved, so it is measured once more. A stop still refuted restarts the column
    // from its iterate while the budget and [`MAX_RESTARTS`] allow.
    let ended = |x, residual_norm, normal_eq_residual, stop_reason, true_residual| {
        Outcome::Ended(LsmrResult {
            x,
            iterations: spent + it,
            residual_norm,
            normal_eq_residual,
            stop_reason,
            true_residual,
        })
    };
    let mut outcomes: Vec<Outcome> = Vec::with_capacity(K);
    for (j, column) in columns.into_iter().enumerate() {
        let bj: &[f64] = bs[j];
        let normal_eq = relative(last[j].1, j, sigma, &reference);
        let unmeasured = match (&column, &end) {
            (Column::Open, End::Budget) => Some(LsmrStopReason::MaxIterations),
            (Column::Open | Column::Refuted { .. }, End::Escalated) => {
                Some(LsmrStopReason::Escalated)
            }
            _ => None,
        };
        // The last measured `‖r‖` and backward error of a refuted stop, and whether `x` has
        // moved since.
        let (stored, measure) = match column {
            // The audit's own `‖r‖` and `r`: nothing is measured twice.
            Column::Certified(mut result) => {
                if let (None, Rhs::Given(b)) = (&result.true_residual, &mut *bs[j]) {
                    result.true_residual = Some(std::mem::take(*b));
                }
                outcomes.push(Outcome::Ended(result));
                continue;
            }
            // Among others the column may only be small against them: alone it reads its own.
            Column::Alone if K > 1 => {
                outcomes.push(Outcome::Alone { spent: 0 });
                continue;
            }
            // No step was taken: the column ends where it started.
            Column::Alone => {
                let start = starts.map(|s| s[j]);
                let (residual, stop, normal_eq) =
                    hidden_gradient(a, start, bj, &tolerances[j], &mut floor, &mut buffer)?;
                let x = start.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
                outcomes.push(ended(x, residual, normal_eq, stop, None));
                continue;
            }
            Column::Open => (None, true),
            Column::Refuted {
                at,
                residual,
                backward_error,
            } => (Some((residual, backward_error)), it > at),
        };
        let xj = ending(&mut x, j, sigma);
        if let Some(stop_reason) = unmeasured {
            outcomes.push(ended(xj, last[j].0, normal_eq, stop_reason, None));
            continue;
        }
        if !xj.iter().all(|v| v.is_finite()) {
            // Not finite among others, the column may still run alone; alone, it is `mlsmr`'s
            // error, which the check below raises.
            outcomes.push(match K {
                1 => ended(
                    xj,
                    last[j].0,
                    normal_eq,
                    LsmrStopReason::FalseConvergence,
                    None,
                ),
                _ => Outcome::Alone { spent: it },
            });
            continue;
        }
        // The verdict on `xj`: measured now, or the one the column rode out the pass with.
        let (residual, refuted, r) = match (stored, measure) {
            (Some((residual, backward_error)), false) => (residual, backward_error, None),
            _ => {
                let (r, verdict) = audit(a, &xj, bj, &tolerances[j], &mut floor, &mut buffer)?;
                let measured = vec_norm(&r);
                stats.audits.push((spent + it, j, last[j].0, measured));
                match verdict {
                    Some(Verdict::Certified(reason)) => {
                        if let Rhs::Given(b) = &mut *bs[j] {
                            **b = Vec::new();
                        }
                        outcomes.push(ended(xj, measured, normal_eq, reason, Some(r)));
                        continue;
                    }
                    verdict => (measured, refuting(verdict), Some(r)),
                }
            }
        };
        outcomes.push(match refuted {
            // A residual that is not finite has no verdict, nothing to restart from, and no
            // relative value to report.
            None => ended(
                xj,
                residual,
                f64::NAN,
                LsmrStopReason::FalseConvergence,
                None,
            ),
            Some(backward_error) if carried[j].restarts < MAX_RESTARTS && it < maxiter => {
                Outcome::Restart {
                    x: xj,
                    refuted: Refutal {
                        metric_norm_estimate,
                        sigma,
                        backward_error,
                    },
                }
            }
            // The estimate is the refuted claim: `‖Âᵀr‖` of the measured `r` reports `x`.
            Some(_) => {
                let r = match r {
                    Some(r) => r,
                    None => audit(a, &xj, bj, &tolerances[j], &mut floor, &mut buffer)?.0,
                };
                let gradient = metric_gradient(a, m, &r, residual, &mut buffer)?;
                let relative = (gradient / reference[j]).to_f64();
                ended(
                    xj,
                    residual,
                    relative,
                    LsmrStopReason::FalseConvergence,
                    None,
                )
            }
        });
    }
    drop(x);
    // Only an audit measures `x`, and an entry that is not finite never recovers.
    for outcome in &outcomes {
        if let Outcome::Ended(result) = outcome {
            super::finite_entries(&result.x)?;
        }
    }
    Ok((outcomes, it))
}

/// `Y = op X`, or `Y = opᵀ X`, on `K` columns.
fn apply<const K: usize>(
    buffer: &mut MemBuffer,
    op: &dyn Operator,
    adjoint: bool,
    x: &[[f64; K]],
    y: &mut [[f64; K]],
) -> Result<(), SolveError> {
    let stack = MemStack::new(buffer);
    match adjoint {
        true => op.apply_adjoint(x.into(), y.into(), stack),
        false => op.apply(x.into(), y.into(), stack),
    }
}

/// `mlsmr`'s stop where the metric reports no gradient at `x` (zero without one): it may be
/// hiding one outside itself, so `r = b − A x` and `Aᵀr` are measured. Returns `‖r‖`, the stop
/// and `‖Aᵀr‖ / ‖Aᵀb‖`. An `‖Aᵀr‖` measured exactly zero certifies without asking for `‖A‖₂`'s
/// floor, which a zero `A` would fail.
fn hidden_gradient(
    a: &dyn Operator,
    x: Option<&[f64]>,
    rhs: &[f64],
    tolerances: &Tolerances,
    floor: &mut Option<f64>,
    buffer: &mut MemBuffer,
) -> Result<(f64, LsmrStopReason, f64), SolveError> {
    let mut r = rhs.to_vec();
    if let Some(x) = x {
        let mut image = vec![0.0; a.nrows()];
        a.apply(x.into(), (&mut image).into(), MemStack::new(buffer))?;
        r.iter_mut().zip(&image).for_each(|(r, i)| *r -= i);
    }
    let residual = finite(vec_norm(&r), "warm-start residual norm")?;
    if residual == 0.0 {
        let exact = match x {
            Some(_) => LsmrStopReason::WarmStartExact,
            None => LsmrStopReason::ZeroRhs,
        };
        return Ok((residual, exact, 0.0));
    }
    let mut g = vec![0.0; a.ncols()];
    let image = adjoint_image(a, &r, residual, None, &mut g, MemStack::new(buffer))?;
    if image.g_norm == 0.0 {
        return Ok((
            residual,
            LsmrStopReason::InitialNormalEquationResidualZero,
            0.0,
        ));
    }
    let normar = image.norm();
    let certified = matches!(
        tolerances.certify(residual, || Ok((normar, norm_floor(a, floor)?)))?,
        Some(Verdict::Certified(_))
    );
    let reference = match x {
        Some(_) => {
            adjoint_image(a, rhs, vec_norm(rhs), None, &mut g, MemStack::new(buffer))?.norm()
        }
        None => normar,
    };
    // A zero `Aᵀb` (a warm start on `b = 0`) leaves no relative value.
    let relative = if reference.is_normal() {
        (normar / reference).to_f64()
    } else {
        f64::NAN
    };
    let stop = match certified {
        true => LsmrStopReason::InitialNormalEquationResidualZero,
        false => LsmrStopReason::FalseConvergence,
    };
    Ok((residual, stop, relative))
}

/// `‖Âᵀr‖` in the `M⁻¹` metric for a measured `r` of norm `r_norm`: what a first step from `r` reads.
/// `buffer` holds an apply of either operator.
fn metric_gradient(
    a: &dyn Operator,
    m: &dyn Operator,
    r: &[f64],
    r_norm: f64,
    buffer: &mut MemBuffer,
) -> Result<Magnitude, SolveError> {
    let mut g = vec![0.0; a.ncols()];
    let image = adjoint_image(a, r, r_norm, None, &mut g, MemStack::new(buffer))?;
    if image.g_norm == 0.0 || !image.g_norm.is_finite() {
        return Ok(Magnitude::from(image.g_norm));
    }
    // `⟨M g, g⟩` of a `g` far from 1 leaves the range, but `M` of a subnormal `g` made unit may too.
    let unit = if image.g_norm.is_normal() {
        image.g_norm
    } else {
        1.0
    };
    normalize(&mut g, unit);
    let mut v = vec![0.0; a.ncols()];
    m.apply((&g).into(), (&mut v).into(), MemStack::new(buffer))?;
    let alpha = alpha_from_vp(&v, &g)?;
    Ok(Magnitude::product(ldexp(1.0, image.k), unit) * Magnitude::from(alpha))
}

/// Each column's norm.
fn column_norms<const K: usize>(x: &[[f64; K]]) -> [f64; K] {
    let squares = |_, rows: &[[f64; K]]| {
        let mut sq = [0.0; K];
        rows.iter()
            .for_each(|r| (0..K).for_each(|j| sq[j] += r[j] * r[j]));
        sq
    };
    norms_from_squares(x, reduce(x, squares, |a, b| zip_with(a, b, |a, b| a + b)))
}

/// Each column's norm from its sum of squares `sq`; a sum outside [`SQUARES`] is taken again
/// against the column's largest entry, as [`vec_norm`] takes one.
fn norms_from_squares<const K: usize>(x: &[[f64; K]], sq: [f64; K]) -> [f64; K] {
    if sq.iter().all(|sq| SQUARES.contains(sq)) {
        return sq.map(f64::sqrt);
    }
    let mut column = vec![0.0; x.len()];
    std::array::from_fn(|j| {
        if SQUARES.contains(&sq[j]) {
            return sq[j].sqrt();
        }
        column.iter_mut().zip(x).for_each(|(c, row)| *c = row[j]);
        vec_norm(&column)
    })
}

/// `r = b − A x` measured, then [`Tolerances::certify`] on it, asking for `Aᵀr` and `‖A‖`'s floor
/// only where `‖r‖` alone misses.
fn audit(
    a: &dyn Operator,
    x: &[f64],
    b: &[f64],
    tolerances: &Tolerances,
    floor: &mut Option<f64>,
    buffer: &mut MemBuffer,
) -> Result<(Vec<f64>, Option<Verdict>), SolveError> {
    let mut r = vec![0.0; a.nrows()];
    a.apply(x.into(), (&mut r).into(), MemStack::new(buffer))?;
    each((&mut r[..], b), |_, (r, b)| {
        r.iter_mut().zip(b).for_each(|(r, b)| *r = b - *r);
    });
    let residual = vec_norm(&r);
    let verdict = tolerances.certify(residual, || {
        let mut g = vec![0.0; a.ncols()];
        let image = adjoint_image(a, &r, residual, None, &mut g, MemStack::new(buffer))?;
        Ok((image.norm(), norm_floor(a, floor)?))
    })?;
    Ok((r, verdict))
}

/// `‖A‖₂`'s floor, asked of `a` once a pass.
fn norm_floor(a: &dyn Operator, floor: &mut Option<f64>) -> Result<f64, SolveError> {
    Ok(match *floor {
        Some(f) => f,
        None => *floor.insert(a.norm_floor()?),
    })
}

/// The backward error a refuting audit measured; none where its `‖r‖` was not finite.
fn refuting(verdict: Option<Verdict>) -> Option<f64> {
    match verdict {
        Some(Verdict::Refuted { backward_error }) => Some(backward_error),
        _ => None,
    }
}

/// `|v|`, and ∞ for a `v` that is not finite, which `max` would pass by.
fn size(v: f64) -> f64 {
    if v.is_finite() {
        v.abs()
    } else {
        f64::INFINITY
    }
}

/// `2^e` with `2^e ≤ max |b| < 2^(e+1)`; 1 for a zero `b`.
fn pow2_scale(b: &[f64]) -> f64 {
    let peak = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if peak == 0.0 {
        return 1.0;
    }
    let e = (peak.log2().floor() as i32).clamp(-1020, 1020);
    2f64.powi(e)
}

/// `2^e` as a factor: one multiplication where it is a double, `ldexp` where it is not.
#[derive(Clone, Copy)]
struct Pow2 {
    e: i32,
    factor: Option<f64>,
}

impl Pow2 {
    fn new(e: i32) -> Self {
        let factor = (e.abs() <= 1000).then(|| ldexp(1.0, e));
        Self { e, factor }
    }

    #[inline]
    fn times(self, v: f64) -> f64 {
        match self.factor {
            Some(factor) => v * factor,
            None => ldexp(v, self.e),
        }
    }
}

/// Binades below its `b`'s scale past which a warm pass's residual takes a scale of its own.
const WARM_HEADROOM: i32 = 300;

/// `√⟨v_j, p_j⟩` per column, for `v = M p`; a product outside [`SQUARES`] is taken again as
/// `mlsmr` takes one, against the two columns' norms.
fn metric_norms<const K: usize>(v: &[[f64; K]], p: &[[f64; K]]) -> Result<[f64; K], SolveError> {
    let products = gram(v, Some(p));
    let mut norms = [0.0; K];
    for j in 0..K {
        norms[j] = if SQUARES.contains(&products[j][j]) {
            products[j][j].sqrt()
        } else {
            let column = |x: &[[f64; K]]| x.iter().map(|row| row[j]).collect::<Vec<f64>>();
            alpha_from_vp(&column(v), &column(p))?
        };
    }
    Ok(norms)
}

/// Binades from 1 within which `‖Â‖` is left alone: its squares and their products with a
/// tolerance stay normal there.
const OPERATOR_HEADROOM: i32 = 200;

/// The power of two a pass scales `Â` by: 1 for an `metric_norm_estimate` within [`OPERATOR_HEADROOM`] binades
/// of 1, else what brings it into `[1, 2)`, or as near as a double power of two does.
fn operator_scale(metric_norm_estimate: f64) -> f64 {
    if !(metric_norm_estimate.is_finite() && metric_norm_estimate > 0.0)
        || exponent(metric_norm_estimate).abs() <= OPERATOR_HEADROOM
    {
        return 1.0;
    }
    ldexp(
        1.0,
        (-exponent(metric_norm_estimate)).clamp(f64::MIN_EXP - 1, f64::MAX_EXP - 1),
    )
}

/// Squared norms a Gram matrix holds with every digit: `2^±700`.
const SQUARES: std::ops::RangeInclusive<f64> = 1.901e-211..=5.260e210;

/// Binades from 1 beyond which [`rescale`] moves a column.
const COLUMN_HEADROOM: i32 = 340;

/// Multiplies each of the first `width` columns whose largest entry is beyond
/// [`COLUMN_HEADROOM`] binades from 1 by the power of two that brings it to about 1 (a pair's
/// two columns by one power, for their product), and returns the powers' exponents; `None`
/// where an entry is not finite.
fn rescale<const K: usize>(
    x: &mut [[f64; K]],
    p: Option<&mut [[f64; K]]>,
    width: usize,
) -> Option<[i32; K]> {
    let peaks = |x: &[[f64; K]]| -> [f64; K] {
        let peak = |_, rows: &[[f64; K]]| {
            let mut peak = [0.0f64; K];
            for row in rows {
                for j in 0..K {
                    peak[j] = peak[j].max(size(row[j]));
                }
            }
            peak
        };
        reduce(x, peak, |a, b| zip_with(a, b, f64::max))
    };
    let of_x = peaks(x);
    let of_p = p.as_deref().map(peaks);
    let mut powers = [0; K];
    for j in 0..width {
        let (a, b) = (of_x[j], of_p.map_or(of_x[j], |of_p| of_p[j]));
        if !(a.is_finite() && b.is_finite()) {
            return None;
        }
        if a == 0.0 || b == 0.0 {
            continue;
        }
        let e = (exponent(a) + exponent(b)).div_euclid(2);
        if e.abs() > COLUMN_HEADROOM {
            powers[j] = -e;
        }
    }
    if powers != [0; K] {
        shift(x, &powers);
        if let Some(p) = p {
            shift(p, &powers);
        }
    }
    Some(powers)
}

/// Multiplies column `j` by `2^powers[j]`.
fn shift<const K: usize>(x: &mut [[f64; K]], powers: &[i32; K]) {
    each(x, |_, rows| {
        for row in rows {
            for j in 0..K {
                row[j] = ldexp(row[j], powers[j]);
            }
        }
    });
}

/// LSMR's recurrences on blocks of shrinking size: the QR of the block bidiagonal matrix (`ρ`,
/// `θ`, `φ̄`), the QR of its factor's transpose (`ρ̄`, `θ̄`, `ζ`, `ζ̄`), and the third QR that reads
/// each column's `‖r‖`. `K` right-hand sides throughout.
struct Recurrence {
    /// `D_k`, `r_k × s_k`.
    d: Mat,
    /// `D_k` after the earlier rotations, `r̄_k × s_k` with `r̄_k ≥ r_k`.
    abar: Mat,
    /// `r̄_k × K`: column `j`'s norm is LSQR's `‖r_j‖`.
    phibar: Mat,
    /// `s_k × K`: column `j`'s norm is `‖Âᵀr_j‖`.
    zetabar: Mat,
    prev: Option<Prev>,
    /// The largest column norm of the bidiagonal blocks seen: the `‖Â‖` estimate, a lower bound on `‖Â‖₂`.
    metric_norm_estimate: f64,
}

/// Step `k − 1`'s factors, which step `k` still reads.
struct Prev {
    rho: Mat,
    rhobar: Mat,
    gbar: Mat,
    rhodot: Mat,
    betadot: Mat,
    zeta: Mat,
    thetatilde: Option<Mat>,
    tautilde: Option<Mat>,
}

/// What a step hands the vector update, and each column's estimates after it.
struct Step {
    /// `h̄ ← h − h̄·s`.
    s: Mat,
    /// `x ← x + h̄·z`.
    z: Mat,
    /// `h ← v_{k+1} − h·t`.
    t: Mat,
    residual: Vec<f64>,
    normar: Vec<f64>,
}

impl Recurrence {
    /// From `D₁` (`r₁ × s₁`) and `C₀` (`r₁ × K`).
    fn start(d: Mat, c0: &Mat) -> Self {
        let zetabar = d.t().mul(c0);
        let metric_norm_estimate = (0..d.c).map(|j| d.col_norm(j)).fold(0.0f64, f64::max);
        Self {
            abar: d.clone(),
            phibar: c0.clone(),
            zetabar,
            d,
            prev: None,
            metric_norm_estimate,
        }
    }

    /// Step `k`, given `E_{k+1}` (`r_{k+1} × s_k`) and `D_{k+1}` (`r_{k+1} × s_{k+1}`); `None`
    /// where the projected matrix is singular: `ρ̄_k` is down to [`SINGULAR`], or a solve meets a zero
    /// or non-finite pivot.
    fn step(&mut self, e: &Mat, d_next: Mat) -> Option<Step> {
        let (s, sn, kc) = (self.d.c, d_next.c, self.phibar.c);
        let column = Mat::stack(&self.d, e);
        self.metric_norm_estimate = (0..s)
            .map(|j| column.col_norm(j))
            .chain((0..sn).map(|j| d_next.col_norm(j)))
            .fold(self.metric_norm_estimate, f64::max);

        // First QR: the block bidiagonal matrix.
        let stacked = Mat::stack(&self.abar, e);
        let g = stacked.qr();
        let rho = g.mul(&stacked).rows(0, s);
        let next = g.mul(&Mat::stack(&Mat::zeros(self.abar.r, sn), &d_next));
        let theta_next = next.rows(0, s);
        let abar_next = next.rows(s, next.r - s);
        let rotated = g.mul(&Mat::stack(&self.phibar, &Mat::zeros(e.r, kc)));
        let phi = rotated.rows(0, s);
        let phibar_next = rotated.rows(s, rotated.r - s);

        // Second QR: the transpose of the first's factor.
        let (thetabar, rhobar_start) = match &self.prev {
            None => (None, rho.t()),
            Some(prev) => {
                let sp = prev.rho.c;
                let m = prev.gbar.mul(&Mat::stack(&Mat::zeros(sp, s), &rho.t()));
                (Some(m.rows(0, sp)), m.rows(sp, s))
            }
        };
        let stacked = Mat::stack(&rhobar_start, &theta_next.t());
        let gbar = stacked.qr();
        let rhobar = gbar.mul(&stacked).rows(0, s);
        let floor = SINGULAR * self.metric_norm_estimate;
        if kc > 1 && (0..s).any(|i| rhobar.at(i, i).abs() <= floor) {
            return None;
        }
        let rotated = gbar.mul(&Mat::stack(&self.zetabar, &Mat::zeros(sn, kc)));
        let zeta = rotated.rows(0, s);
        let zetabar_next = rotated.rows(s, sn);

        // Third QR: `‖r‖² = ‖β̇ − τ̇‖² + ‖φ̄‖²`, column by column.
        let (rhodot, betadot, thetatilde, tautilde) = match (&self.prev, &thetabar) {
            (Some(prev), Some(thetabar)) => {
                let sp = prev.rho.c;
                let stacked = Mat::stack(&prev.rhodot, &thetabar.t());
                let gt = stacked.qr();
                let rhotilde = gt.mul(&stacked).rows(0, sp);
                let m = gt.mul(&Mat::stack(&Mat::zeros(sp, s), &rhobar.t()));
                let betadot = gt.mul(&Mat::stack(&prev.betadot, &phi)).rows(sp, s);
                let rhs = match (&prev.thetatilde, &prev.tautilde) {
                    (Some(theta), Some(tau)) => prev.zeta.sub(&theta.t().mul(tau)),
                    _ => prev.zeta.clone(),
                };
                let tautilde = rhotilde.solve_upper_t(&rhs)?;
                (m.rows(sp, s), betadot, Some(m.rows(0, sp)), Some(tautilde))
            }
            _ => (rhobar.t(), phi.clone(), None, None),
        };
        let rhs = match (&thetatilde, &tautilde) {
            (Some(theta), Some(tau)) => zeta.sub(&theta.t().mul(tau)),
            _ => zeta.clone(),
        };
        let taudot = rhodot.t().solve(&rhs)?;
        let gap = betadot.sub(&taudot);
        let residual = (0..kc)
            .map(|j| gap.col_norm(j).hypot(phibar_next.col_norm(j)))
            .collect();
        let normar = (0..kc).map(|j| zetabar_next.col_norm(j)).collect();

        // The vector update's small factors: `H̄_k = W̄_k ρ̄_k ρ_k`, as LSMR scales its `h̄`.
        let t = rho.solve_upper(&theta_next)?;
        let z = rho.solve_upper(&rhobar.solve_upper(&zeta)?)?;
        let lead = match (&self.prev, &thetabar) {
            (Some(prev), Some(thetabar)) => prev
                .rho
                .solve_upper(&prev.rhobar.solve_upper(&thetabar.mul(&rho))?)?,
            _ => Mat::zeros(0, s),
        };
        if !(t.finite() && z.finite() && lead.finite()) {
            return None;
        }
        self.d = d_next;
        self.abar = abar_next;
        self.phibar = phibar_next;
        self.zetabar = zetabar_next;
        self.prev = Some(Prev {
            rho,
            rhobar,
            gbar,
            rhodot,
            betadot,
            zeta,
            thetatilde,
            tautilde,
        });
        Some(Step {
            s: lead,
            z,
            t,
            residual,
            normar,
        })
    }
}

/// An orthonormal basis of a block's columns: `Q = X·t` for the block as stored, `rank` columns,
/// and `X₀ ≈ Q·coeff` for the block as given.
struct Basis {
    rank: usize,
    /// `width × rank`.
    t: Mat,
    /// `rank × c0`.
    coeff: Mat,
}

/// Orthonormalizes the `c0` leading columns of `x`, in the Euclidean inner product or, with `p`,
/// in `xᵀp` (`x = M p`, both transformed alike). Rank-revealing: a column whose remainder against
/// the accepted ones is at most `tau` times its reference (its own norm, or `floor` if larger) is
/// dropped.
///
/// Each round is a pivoted Cholesky of the block's Gram matrix that accepts a pivot only while it
/// holds [`TRUSTED`] of its column's squared norm; the columns left are projected against the
/// accepted ones in the tall block and measured again, on their own scale. A round whose pivots
/// all hold [`CLEAN`] needs no pass after it: its transform is returned, not applied. An entry
/// that is not finite is an error; `None` where the Gram matrix of finite columns is not. With
/// `p`, a column whose `⟨x, p⟩` is negative beyond rounding is [`AlphaError::NegativeMetric`],
/// and the block is left as it came.
fn ortho<const K: usize>(
    x: &mut [[f64; K]],
    mut p: Option<&mut [[f64; K]]>,
    c0: usize,
    gram0: Option<Mk<K>>,
    floor: f64,
    tau: f64,
) -> Result<Option<Basis>, AlphaError> {
    let mut coeff = Mat::eye(c0);
    let mut width = c0;
    let mut reference = vec![0.0; c0];
    let mut gram = match gram0 {
        Some(g) => g,
        None => self::gram(x, p.as_deref()),
    };
    // A column whose squares leave the range is rescaled by a power of two and the Gram matrix
    // taken again: column `j` was multiplied by `2^lift[j]`, and its coefficients undo it.
    let mut lift = [0; K];
    if (0..c0).any(|j| !SQUARES.contains(&gram[j][j].abs())) {
        let Some(powers) = rescale(x, p.as_deref_mut(), c0) else {
            return Err(invalid_input(
                "a block of the bidiagonalization is not finite: an image of the operator or of \
                 the preconditioner is not, or a step overflowed"
                    .to_string(),
            )
            .into());
        };
        if powers != lift {
            lift = powers;
            gram = self::gram(x, p.as_deref());
        }
    }
    for round in 0..MAX_ROUNDS {
        let g = Mat::symmetric(&gram, width);
        if !g.finite() {
            return Ok(None);
        }
        if round == 0 {
            for (j, reference) in reference.iter_mut().enumerate() {
                let own = g.at(j, j);
                // As `mlsmr` reads one column's `⟨v, p̃⟩`: negative within `√ε‖v‖‖p̃‖` is zero.
                let negative = p.as_deref().is_some_and(|p| {
                    own < 0.0 && {
                        let (nv, np) = (
                            self::gram(x, None)[j][j].sqrt(),
                            self::gram(p, None)[j][j].sqrt(),
                        );
                        own < -f64::EPSILON.sqrt() * nv * np
                    }
                });
                if negative {
                    // The caller may take `x` from `p` again and ask once more: the block goes
                    // back as it came.
                    if lift != [0; K] {
                        let back = lift.map(|e| -e);
                        shift(x, &back);
                        if let Some(p) = p.as_deref_mut() {
                            shift(p, &back);
                        }
                    }
                    return Err(AlphaError::NegativeMetric);
                }
                *reference = ldexp(floor, lift[j]).max(own.max(0.0).sqrt());
            }
        }
        let chol = Cholesky::partial(&g, &reference, tau, round + 1 == MAX_ROUNDS);
        let (accepted, deferred) = (chol.order.len(), chol.deferred.len());
        // `X_cur = [Q | rest]·back`, `[Q | rest] = X_cur·forward`.
        let mut r11 = Mat::zeros(accepted, accepted);
        for (i, row) in chol.rows.iter().enumerate().take(accepted) {
            for j in i..accepted {
                *r11.at_mut(i, j) = row[chol.order[j]];
            }
        }
        let Some(r11_inv) = r11.solve_upper(&Mat::eye(accepted)) else {
            return Ok(None);
        };
        let mut forward = Mat::zeros(width, accepted + deferred);
        let mut back = Mat::zeros(accepted + deferred, width);
        for l in 0..accepted {
            for j in l..accepted {
                *forward.at_mut(chol.order[l], j) = r11_inv.at(l, j);
            }
            for (slot, &entry) in chol.rows[l].iter().enumerate().take(width) {
                *back.at_mut(l, slot) = entry;
            }
        }
        for (j, &slot) in chol.deferred.iter().enumerate() {
            *forward.at_mut(slot, accepted + j) = 1.0;
            *back.at_mut(accepted + j, slot) = 1.0;
            for l in 0..accepted {
                let c: f64 = (l..accepted)
                    .map(|i| r11_inv.at(l, i) * chol.rows[i][slot])
                    .sum();
                *forward.at_mut(chol.order[l], accepted + j) = -c;
            }
        }
        coeff = back.mul(&coeff);
        if deferred == 0 && (!chol.dirty || round + 1 == MAX_ROUNDS) {
            for j in (0..c0).filter(|&j| lift[j] != 0) {
                (0..coeff.r).for_each(|i| *coeff.at_mut(i, j) = ldexp(coeff.at(i, j), -lift[j]));
            }
            return Ok(Some(Basis {
                rank: accepted,
                t: forward,
                coeff,
            }));
        }
        reference = (0..accepted)
            .map(|_| 0.0)
            .chain(chol.deferred.iter().map(|&s| reference[s]))
            .collect();
        gram = transform(x, p.as_deref_mut(), &pad(&forward), true);
        width = accepted + deferred;
    }
    unreachable!("the last round defers nothing and returns")
}

/// One round's pivoted Cholesky of a Gram matrix, stopped where the pivots lose their digits.
struct Cholesky {
    /// Accepted slots, in pivot order.
    order: Vec<usize>,
    /// Slots whose remainder is not measured yet.
    deferred: Vec<usize>,
    /// Row `i` of the factor, by slot: `X[:, slot] = Σ_i Q_i rows[i][slot] + remainder`.
    rows: Vec<Vec<f64>>,
    /// An accepted pivot kept less than [`CLEAN`] of its column.
    dirty: bool,
}

impl Cholesky {
    fn partial(g: &Mat, reference: &[f64], tau: f64, last: bool) -> Self {
        #[derive(Clone, Copy, PartialEq)]
        enum Slot {
            Free,
            Accepted,
            Dropped,
        }
        let w = g.r;
        let own: Vec<f64> = (0..w).map(|j| g.at(j, j)).collect();
        let mut s = g.clone();
        let mut slots = vec![Slot::Free; w];
        let mut out = Self {
            order: Vec::new(),
            deferred: Vec::new(),
            rows: Vec::new(),
            dirty: false,
        };
        loop {
            let mut best: Option<(usize, f64)> = None;
            for j in 0..w {
                if slots[j] != Slot::Free {
                    continue;
                }
                let threshold = (tau * reference[j]).powi(2);
                let d = s.at(j, j);
                let trusted = d >= TRUSTED * own[j];
                // Named so that a NaN reads as "not above".
                let (measurable, kept) = (own[j] > threshold, d > threshold);
                if !measurable || (trusted && !kept) || (!trusted && last) {
                    slots[j] = Slot::Dropped;
                } else if trusted && best.is_none_or(|(_, b)| d > b) {
                    best = Some((j, d));
                }
            }
            let Some((j, d)) = best else { break };
            slots[j] = Slot::Accepted;
            out.dirty |= d < CLEAN * own[j];
            let root = d.sqrt();
            let mut row = vec![0.0; w];
            row[j] = root;
            for l in 0..w {
                if slots[l] == Slot::Free {
                    row[l] = s.at(j, l) / root;
                }
            }
            for a in 0..w {
                for b in 0..w {
                    if slots[a] == Slot::Free && slots[b] == Slot::Free {
                        *s.at_mut(a, b) -= row[a] * row[b];
                    }
                }
            }
            out.order.push(j);
            out.rows.push(row);
        }
        out.deferred = (0..w).filter(|&j| slots[j] == Slot::Free).collect();
        out
    }
}

/// `x · m`, a row times `K × K`.
#[inline(always)]
fn row_mul<const K: usize>(x: &[f64; K], m: &Mk<K>) -> [f64; K] {
    let mut o = [0.0; K];
    for i in 0..K {
        let xi = x[i];
        for j in 0..K {
            o[j] += xi * m[i][j];
        }
    }
    o
}

#[inline(always)]
fn add_outer<const K: usize>(g: &mut Mk<K>, a: &[f64; K], b: &[f64; K]) {
    for i in 0..K {
        let ai = a[i];
        for j in 0..K {
            g[i][j] += ai * b[j];
        }
    }
}

/// `g += aᵀa`, the upper triangle only: 36 products at `K = 8` where the square takes 64, and its
/// sums fit the registers.
#[inline(always)]
fn add_square<const K: usize>(g: &mut Mk<K>, a: &[f64; K]) {
    for i in 0..K {
        let ai = a[i];
        for j in i..K {
            g[i][j] += ai * a[j];
        }
    }
}

/// The lower triangle of `g` from its upper one.
fn mirror<const K: usize>(mut g: Mk<K>) -> Mk<K> {
    for i in 0..K {
        let (above, row) = g.split_at_mut(i);
        for (lower, upper) in row[0].iter_mut().zip(above.iter()) {
            *lower = upper[i];
        }
    }
    g
}

/// Runs `$body` with `$L` the rows whose squares are summed side by side at width `$K`. One sum
/// per entry is a single add chain, bound by the adder's latency where the triangle has few
/// entries; `$L` chains per entry keep a narrow block's sum at the memory's pace, as `mlsmr`'s
/// eight are.
macro_rules! with_lanes {
    ($K:ident, $L:ident => $body:expr) => {
        match $K {
            1 => {
                const $L: usize = 8;
                $body
            }
            2 => {
                const $L: usize = 4;
                $body
            }
            3 | 4 => {
                const $L: usize = 2;
                $body
            }
            _ => {
                const $L: usize = 1;
                $body
            }
        }
    };
}

/// `acc[l] += rowᵀrow` (the upper triangle) for the rows `l` apart by `L`.
#[inline(always)]
fn add_squares<const K: usize, const L: usize>(acc: &mut [Mk<K>; L], rows: &[[f64; K]]) {
    let (groups, tail) = rows.as_chunks::<L>();
    for group in groups {
        for (g, row) in acc.iter_mut().zip(group) {
            add_square(g, row);
        }
    }
    tail.iter().for_each(|row| add_square(&mut acc[0], row));
}

/// `acc[l] += aᵀb` for the rows `l` apart by `L`.
#[inline(always)]
fn add_outers<const K: usize, const L: usize>(
    acc: &mut [Mk<K>; L],
    x: &[[f64; K]],
    p: &[[f64; K]],
) {
    let ((x, x_tail), (p, p_tail)) = (x.as_chunks::<L>(), p.as_chunks::<L>());
    for (x, p) in x.iter().zip(p) {
        for ((g, a), b) in acc.iter_mut().zip(x).zip(p) {
            add_outer(g, a, b);
        }
    }
    (x_tail.iter().zip(p_tail)).for_each(|(a, b)| add_outer(&mut acc[0], a, b));
}

/// Each [`CHUNK`] rows' `part`, summed as [`reduce`] combines.
fn sum<const K: usize, P: Split>(input: P, part: impl Fn(P) -> Mk<K> + Sync) -> Mk<K> {
    reduce(input, |_, rows| part(rows), |a, b| fold([a, b]))
}

/// The parts, summed in their order.
fn fold<const K: usize>(parts: impl IntoIterator<Item = Mk<K>>) -> Mk<K> {
    parts.into_iter().fold([[0.0; K]; K], |mut a, b| {
        for i in 0..K {
            for j in 0..K {
                a[i][j] += b[i][j];
            }
        }
        a
    })
}

/// `xᵀx`, or `xᵀp`.
fn gram<const K: usize>(x: &[[f64; K]], p: Option<&[[f64; K]]>) -> Mk<K> {
    fn part<const K: usize, const L: usize>(x: &[[f64; K]], p: &[[f64; K]]) -> Mk<K> {
        let mut acc = [[[0.0; K]; K]; L];
        add_outers(&mut acc, x, p);
        fold(acc)
    }
    fn square<const K: usize, const L: usize>(x: &[[f64; K]]) -> Mk<K> {
        let mut acc = [[[0.0; K]; K]; L];
        add_squares(&mut acc, x);
        fold(acc)
    }
    match p {
        Some(p) => sum((x, p), |(x, p)| with_lanes!(K, L => part::<K, L>(x, p))),
        None => mirror(sum(x, |x| with_lanes!(K, L => square::<K, L>(x)))),
    }
}

/// `q ← σq − u·c`; returns `qᵀq`.
fn sub_gram<const K: usize>(q: &mut [[f64; K]], sigma: f64, u: &[[f64; K]], c: &Mk<K>) -> Mk<K> {
    fn chunk<const K: usize, const L: usize>(
        q: &mut [[f64; K]],
        sigma: f64,
        u: &[[f64; K]],
        c: &Mk<K>,
    ) -> Mk<K> {
        let mut acc = [[[0.0; K]; K]; L];
        // Two loops over rows that stay in cache: each keeps its sums in registers, which one
        // loop doing both does not.
        for (q, u) in q.chunks_mut(TILE).zip(u.chunks(TILE)) {
            if sigma != 1.0 {
                q.as_flattened_mut().iter_mut().for_each(|v| *v *= sigma);
            }
            for (q, u) in q.iter_mut().zip(u) {
                let d = row_mul(u, c);
                for j in 0..K {
                    q[j] -= d[j];
                }
            }
            add_squares(&mut acc, q);
        }
        fold(acc)
    }
    mirror(sum(
        (q, u),
        |(q, u)| with_lanes!(K, L => chunk::<K, L>(q, sigma, u, c)),
    ))
}

/// The last right blocks `(V_j, P̃_j)` of a pass, `V_jᵀ P̃_j = I`: windowed reorthogonalisation
/// in the `M⁻¹` metric, as `mlsmr`'s `local_size` asks for.
struct Window<const K: usize> {
    blocks: std::collections::VecDeque<[Vec<[f64; K]>; 2]>,
    cap: usize,
}

impl<const K: usize> Window<K> {
    fn new(cap: usize) -> Self {
        Self {
            blocks: std::collections::VecDeque::with_capacity(cap),
            cap,
        }
    }

    /// `v ← v − V_j C`, `p ← p − P̃_j C` with `C = P̃_jᵀ v` for each block held, oldest first, for
    /// `v = M p`. `V_jᵀ p` is the same `C` but rounds at `‖p‖`, not at `‖M p‖`.
    fn clean(&self, v: &mut [[f64; K]], p: &mut [[f64; K]]) {
        let sub = |x: &mut [[f64; K]], y: &[[f64; K]], c: &Mk<K>| {
            each((x, y), |_, (x, y)| {
                for (x, y) in x.iter_mut().zip(y) {
                    let d = row_mul(y, c);
                    for j in 0..K {
                        x[j] -= d[j];
                    }
                }
            });
        };
        for [vj, pj] in &self.blocks {
            let c = gram(pj, Some(v));
            sub(v, vj, &c);
            sub(p, pj, &c);
        }
    }

    /// Keeps `(v, pt)`, in the oldest block's storage once `cap` are held.
    fn push(&mut self, v: &[[f64; K]], pt: &[[f64; K]]) {
        if self.cap == 0 {
            return;
        }
        let mut block = match self.blocks.len() < self.cap {
            true => [vec![[0.0; K]; v.len()], vec![[0.0; K]; v.len()]],
            false => self.blocks.pop_front().expect("cap > 0 blocks are held"),
        };
        block[0].copy_from_slice(v);
        block[1].copy_from_slice(pt);
        self.blocks.push_back(block);
    }
}

/// `p ← p·t − pt·e`.
fn lincomb<const K: usize>(p: &mut [[f64; K]], t: &Mk<K>, pt: &[[f64; K]], e: &Mk<K>) {
    each((p, pt), |_, (p, pt)| {
        for (p, pt) in p.iter_mut().zip(pt) {
            let (a, b) = (row_mul(p, t), row_mul(pt, e));
            for j in 0..K {
                p[j] = a[j] - b[j];
            }
        }
    });
}

/// `x ← x·t` (and `p ← p·t`); returns the result's Gram matrix if `gram`.
fn transform<const K: usize>(
    x: &mut [[f64; K]],
    p: Option<&mut [[f64; K]]>,
    t: &Mk<K>,
    gram: bool,
) -> Mk<K> {
    let body = |x: &mut [[f64; K]], mut p: Option<&mut [[f64; K]]>| {
        let mut g = [[0.0; K]; K];
        for i in 0..x.len() {
            x[i] = row_mul(&x[i], t);
            if let Some(p) = p.as_deref_mut() {
                p[i] = row_mul(&p[i], t);
            }
            if gram {
                match p.as_deref() {
                    Some(p) => add_outer(&mut g, &x[i], &p[i]),
                    None => add_square(&mut g, &x[i]),
                }
            }
        }
        g
    };
    match p {
        Some(p) => sum((x, p), |(x, p)| body(x, Some(p))),
        None => mirror(sum(x, |x| body(x, None))),
    }
}

/// One pass for a step's vector work, with `[tv, s, z, t]`: `h̄ ← h − h̄·s`, `x ← x + h̄·z`,
/// `v ← v·tv`, `pt ← p·tv`, `h ← v − h·t`.
fn advance<const K: usize>(
    v: &mut [[f64; K]],
    p: &[[f64; K]],
    pt: &mut [[f64; K]],
    h: &mut [[f64; K]],
    hbar: &mut [[f64; K]],
    x: &mut [[f64; K]],
    [tv, s, z, t]: [&Mk<K>; 4],
) {
    each(
        ((v, p, pt), (h, hbar, x)),
        |_, ((v, p, pt), (h, hbar, x))| {
            for i in 0..v.len() {
                let d = row_mul(&hbar[i], s);
                for j in 0..K {
                    hbar[i][j] = h[i][j] - d[j];
                }
                let d = row_mul(&hbar[i], z);
                for j in 0..K {
                    x[i][j] += d[j];
                }
                v[i] = row_mul(&v[i], tv);
                pt[i] = row_mul(&p[i], tv);
                let d = row_mul(&h[i], t);
                for j in 0..K {
                    h[i][j] = v[i][j] - d[j];
                }
            }
        },
    );
}

/// `m` in the top-left of a zero `K × K`.
fn pad<const K: usize>(m: &Mat) -> Mk<K> {
    let mut o = [[0.0; K]; K];
    for (i, row) in o.iter_mut().enumerate().take(m.r) {
        for (j, entry) in row.iter_mut().enumerate().take(m.c) {
            *entry = m.at(i, j);
        }
    }
    o
}

/// Row-major `r × c` small matrix; either dimension may be zero.
#[derive(Clone, Debug)]
struct Mat {
    r: usize,
    c: usize,
    a: Vec<f64>,
}

impl Mat {
    fn zeros(r: usize, c: usize) -> Self {
        Self {
            r,
            c,
            a: vec![0.0; r * c],
        }
    }
    fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        (0..n).for_each(|i| m.a[i * n + i] = 1.0);
        m
    }
    /// The leading `w × w` of `g`, symmetrized.
    fn symmetric<const K: usize>(g: &Mk<K>, w: usize) -> Self {
        let mut m = Self::zeros(w, w);
        for (i, row) in g.iter().enumerate().take(w) {
            for (j, &upper) in row.iter().enumerate().take(w) {
                *m.at_mut(i, j) = 0.5 * (upper + g[j][i]);
            }
        }
        m
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.c + j]
    }
    fn at_mut(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.a[i * self.c + j]
    }
    /// Every entry times `s`.
    fn scaled(&self, s: f64) -> Self {
        Self {
            r: self.r,
            c: self.c,
            a: self.a.iter().map(|v| v * s).collect(),
        }
    }

    fn finite(&self) -> bool {
        self.a.iter().all(|v| v.is_finite())
    }
    fn t(&self) -> Self {
        let mut m = Self::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                *m.at_mut(j, i) = self.at(i, j);
            }
        }
        m
    }
    fn mul(&self, o: &Mat) -> Self {
        debug_assert_eq!(self.c, o.r);
        let mut m = Self::zeros(self.r, o.c);
        for i in 0..self.r {
            for k in 0..self.c {
                let x = self.at(i, k);
                for j in 0..o.c {
                    m.a[i * o.c + j] += x * o.at(k, j);
                }
            }
        }
        m
    }
    fn sub(&self, o: &Mat) -> Self {
        debug_assert_eq!((self.r, self.c), (o.r, o.c));
        Self {
            r: self.r,
            c: self.c,
            a: self.a.iter().zip(&o.a).map(|(a, b)| a - b).collect(),
        }
    }
    fn stack(top: &Mat, bottom: &Mat) -> Self {
        debug_assert_eq!(top.c, bottom.c);
        let mut a = top.a.clone();
        a.extend_from_slice(&bottom.a);
        Self {
            r: top.r + bottom.r,
            c: top.c,
            a,
        }
    }
    fn rows(&self, from: usize, n: usize) -> Self {
        Self {
            r: n,
            c: self.c,
            a: self.a[from * self.c..(from + n) * self.c].to_vec(),
        }
    }
    fn col_norm(&self, j: usize) -> f64 {
        (0..self.r).map(|i| self.at(i, j)).fold(0.0f64, f64::hypot)
    }
    /// Orthogonal `G` (`r × r`) with `G·self = [R; 0]`, by Householder.
    fn qr(&self) -> Self {
        let (m, n) = (self.r, self.c);
        let mut h = self.clone();
        let mut g = Self::eye(m);
        for c in 0..n.min(m) {
            let norm = (c..m).map(|r| h.at(r, c)).fold(0.0f64, f64::hypot);
            if norm == 0.0 || !norm.is_finite() {
                continue;
            }
            let alpha = if h.at(c, c) > 0.0 { -norm } else { norm };
            let mut v: Vec<f64> = (c..m).map(|r| h.at(r, c) / norm).collect();
            v[0] -= alpha / norm;
            let vn: f64 = v.iter().map(|x| x * x).sum();
            if vn == 0.0 {
                continue;
            }
            for mat in [&mut h, &mut g] {
                for j in 0..mat.c {
                    let s = 2.0 * (c..m).zip(&v).map(|(r, vi)| mat.at(r, j) * vi).sum::<f64>() / vn;
                    (c..m)
                        .zip(&v)
                        .for_each(|(r, vi)| mat.a[r * mat.c + j] -= s * vi);
                }
            }
        }
        g
    }
    /// `R⁻¹ b` for `self`'s upper triangle `R`; `None` at a zero or non-finite pivot.
    fn solve_upper(&self, b: &Mat) -> Option<Self> {
        let n = self.c;
        debug_assert!(self.r >= n && b.r == n);
        let mut x = b.clone();
        for i in (0..n).rev() {
            let pivot = self.at(i, i);
            if pivot == 0.0 || !pivot.is_finite() {
                return None;
            }
            for j in 0..b.c {
                let s: f64 = (i + 1..n).map(|l| self.at(i, l) * x.at(l, j)).sum();
                *x.at_mut(i, j) = (x.at(i, j) - s) / pivot;
            }
        }
        Some(x)
    }
    /// `R⁻ᵀ b` for `self`'s upper triangle `R`.
    fn solve_upper_t(&self, b: &Mat) -> Option<Self> {
        let n = self.c;
        debug_assert!(self.r >= n && b.r == n);
        let mut x = b.clone();
        for i in 0..n {
            let pivot = self.at(i, i);
            if pivot == 0.0 || !pivot.is_finite() {
                return None;
            }
            for j in 0..b.c {
                let s: f64 = (0..i).map(|l| self.at(l, i) * x.at(l, j)).sum();
                *x.at_mut(i, j) = (x.at(i, j) - s) / pivot;
            }
        }
        Some(x)
    }
    /// `self⁻¹ b` for a square `self`, by QR.
    fn solve(&self, b: &Mat) -> Option<Self> {
        let g = self.qr();
        g.mul(self).solve_upper(&g.mul(b))
    }
}

#[cfg(test)]
mod tests;
