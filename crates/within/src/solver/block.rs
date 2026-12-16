//! A batch's hard columns are solved in blocks of at most 8 through [`block_mlsmr`].
//!
//! A rung that hands off on a stall is a probe, and each column runs it alone, as a spread batch
//! does: a column that ends there never meets a block, and costs what it costs today. The columns
//! that stall climb on together, in caller order and in blocks as even as their count allows, each
//! block from its columns' iterates on the rung above; a block climbs the rest of the ladder as
//! one column does. On a rung with no stall (the ladder's top, or a fixed preconditioner) there is
//! no probe and every column starts in a block.

use std::time::Instant;

use rayon::prelude::*;
use schwarz_precond::{
    block_mlsmr, BlockOptions, IdentityOp, LsmrResult, LsmrStopReason, Operator,
};

use super::{RhsSolution, Seconds, Solver};
use crate::config::LsmrOptions;
use crate::precond::Current;
use crate::system::{Response, SystemMatrix};
use crate::WithinError;

/// PROTOTYPE(#660): `PROBE_SPREAD` set, every column of a batch climbs alone, as before the
/// blocks: the baseline the harness measures against.
pub(super) fn spread() -> bool {
    std::env::var_os("PROBE_SPREAD").is_some()
}

/// The widest block: 8, the widest the K-wide applies are built for (PROTOTYPE(#660):
/// `PROBE_BLOCK_WIDTH` narrows it for the harness). A block holds its width in columns in flight, each with the working set `mlsmr` holds for
/// one, where a spread batch holds one column per thread: a block's peak is a spread batch's from
/// 8 threads up, and above it on fewer (measured 1.3x to 1.6x on 4 threads and on 1). A narrower
/// block trades speed for that: width 4 peaks where a spread batch on 4 threads does and is about
/// a third slower on hard batches. The width is fixed, not read off the thread count: the bits
/// must not depend on the threads.
fn width() -> usize {
    let width: usize =
        std::env::var("PROBE_BLOCK_WIDTH").map_or(8, |w| w.parse().expect("PROBE_BLOCK_WIDTH"));
    width.clamp(2, schwarz_precond::block::MAX_WIDTH)
}

/// `columns` in the fewest blocks of at most `width`, as even as the count allows: 9 columns at
/// width 8 are 5 and 4, not 8 and a column left to climb alone.
fn even_chunks(columns: &[usize], width: usize) -> impl Iterator<Item = &[usize]> {
    let blocks = columns.len().div_ceil(width).max(1);
    let (size, longer) = (columns.len() / blocks, columns.len() % blocks);
    let mut rest = columns;
    (0..blocks).map(move |b| {
        let (head, tail) = rest.split_at(size + usize::from(b < longer));
        rest = tail;
        head
    })
}

/// A column on its way up the ladder: where the rung below left it.
struct Climber {
    column: usize,
    /// Its iterate, once a rung has run it.
    x: Option<Vec<f64>>,
    /// Iterations spent so far.
    spent: usize,
    seconds: Seconds,
}

/// What a column's solve came to: `rhs`'s fit of `result`.
fn solution(
    rhs: Response<'_>,
    result: LsmrResult,
    iterations: usize,
    seconds: Seconds,
) -> RhsSolution {
    let converged = result.converged();
    let LsmrResult {
        x,
        true_residual,
        normal_eq_residual,
        ..
    } = result;
    RhsSolution {
        fit: rhs.fit(x, true_residual),
        converged,
        iterations,
        residual: normal_eq_residual,
        seconds,
    }
}

impl Solver<'_> {
    pub(super) fn solve_block(
        &self,
        start: Current<'_>,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        let trace = std::env::var_os("PROBE_TRACE").is_some();
        let mut out: Vec<Option<RhsSolution>> = (0..ys.len()).map(|_| None).collect();
        let mut build = 0.0;
        let mut climbers: Vec<Climber> = Vec::new();
        let mut rung = start;
        if start.options(lsmr).escalation.is_some() {
            // The probe, spread: every column alone on the rung the call starts on.
            let probed: Vec<Result<RhsSolution, Climber>> = ys
                .par_iter()
                .enumerate()
                .map(|(column, &y)| self.probe(start, column, y, lsmr))
                .collect::<Result<_, _>>()?;
            for (column, probed) in probed.into_iter().enumerate() {
                match probed {
                    Ok(solution) => out[column] = Some(solution),
                    Err(climber) => climbers.push(climber),
                }
            }
            if trace {
                eprintln!(
                    "[probe-block] probe rung={:?} columns={} stalled={}",
                    start.at(),
                    ys.len(),
                    climbers.len()
                );
            }
            if !climbers.is_empty() {
                let (above, built) = self.ladder.above(&self.design, &start)?;
                build += built.as_secs_f64();
                rung = above;
            }
        } else {
            climbers.extend((0..ys.len()).map(|column| Climber {
                column,
                x: None,
                spent: 0,
                seconds: Seconds::default(),
            }));
        }
        // Blocks in caller order, each one's right-hand sides prepared as its turn comes: no more
        // of them are held than one block's.
        let order: Vec<usize> = (0..climbers.len()).collect();
        let mut climbers: Vec<Option<Climber>> = climbers.into_iter().map(Some).collect();
        for members in even_chunks(&order, width()).filter(|members| !members.is_empty()) {
            let group: Vec<Climber> = members
                .iter()
                .map(|&c| climbers[c].take().expect("each climber is in one block"))
                .collect();
            build += self.climb_block(rung, group, ys, lsmr, &mut out, trace)?;
        }
        let mut solutions = Vec::with_capacity(ys.len());
        for (j, solution) in out.into_iter().enumerate() {
            solutions.push(match solution {
                Some(s) => s,
                // A column whose reduced right-hand side is zero: nothing for a block.
                None => self.climb(start, ys[j], lsmr)?,
            });
        }
        if let Some(first) = solutions.first_mut() {
            first.seconds.build += build;
        }
        Ok(solutions)
    }

    /// One column alone on `rung`, as [`Solver::climb`] runs its first rung: its solution, or
    /// where the rung's stall left it.
    fn probe(
        &self,
        rung: Current<'_>,
        column: usize,
        y: &[f64],
        lsmr: &LsmrOptions,
    ) -> Result<Result<RhsSolution, Climber>, WithinError> {
        let started = Instant::now();
        let rhs = self.design.response(y)?;
        let mut seconds = Seconds {
            prepare: started.elapsed().as_secs_f64(),
            ..Seconds::default()
        };
        let a = SystemMatrix::new(&self.design);
        let started = Instant::now();
        let result = rung.run(&a, rhs.rhs(), lsmr, 0, None)?;
        seconds.lsmr = started.elapsed().as_secs_f64();
        let spent = result.iterations;
        Ok(if result.stop_reason == LsmrStopReason::Escalated {
            Err(Climber {
                column,
                x: Some(result.x),
                spent,
                seconds,
            })
        } else {
            Ok(solution(rhs, result, spent, seconds))
        })
    }

    /// `group` up the ladder from `rung` as one block, each stall resuming its open columns from
    /// their iterates on the rung above; the solutions go to `out`. A column whose reduced
    /// right-hand side is zero is left for the caller. Returns the seconds spent building rungs.
    fn climb_block<'s>(
        &'s self,
        mut rung: Current<'s>,
        group: Vec<Climber>,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        out: &mut [Option<RhsSolution>],
        trace: bool,
    ) -> Result<f64, WithinError> {
        let a = SystemMatrix::new(&self.design);
        let identity = IdentityOp { n: a.ncols() };
        let mut build = 0.0;
        let started = Instant::now();
        // Prepared side by side, as the columns of a spread batch are.
        let prepared: Vec<Response<'_>> = group
            .par_iter()
            .map(|c| self.design.response(ys[c.column]))
            .collect::<Result<_, _>>()?;
        let prepare = started.elapsed().as_secs_f64() / group.len() as f64;
        let (mut group, mut rhs): (Vec<Climber>, Vec<Response<'_>>) = group
            .into_iter()
            .zip(prepared)
            .filter(|(_, response)| response.rhs().iter().any(|&v| v != 0.0))
            .unzip();
        group.iter_mut().for_each(|c| c.seconds.prepare += prepare);
        // Positions in the group still climbing.
        let mut open: Vec<usize> = (0..group.len()).collect();
        let mut ended: Vec<Option<LsmrResult>> = (0..group.len()).map(|_| None).collect();
        while !open.is_empty() {
            let m: &dyn Operator = match rung.map() {
                Some(map) => map,
                None => &identity,
            };
            // The block takes the right-hand sides: a certified column's residual is written
            // where its own stood.
            let mut bs: Vec<Vec<f64>> = open
                .iter()
                .map(|&g| std::mem::take(rhs[g].rhs_mut()))
                .collect();
            // A block's columns all come from a rung below, or none does.
            let warm: Option<Vec<&[f64]>> = open.iter().map(|&g| group[g].x.as_deref()).collect();
            debug_assert_eq!(warm.is_some(), group[open[0]].x.is_some());
            let options = BlockOptions {
                escalation: rung.options(lsmr).escalation,
                start: warm.as_deref(),
                local_size: lsmr.local_size,
            };
            let most = open.iter().map(|&g| group[g].spent).max().unwrap_or(0);
            let started = Instant::now();
            let results = block_mlsmr(&a, &mut bs, m, lsmr.tol, lsmr.maxiter - most, options)?;
            let secs = started.elapsed().as_secs_f64() / open.len() as f64;
            if trace {
                eprintln!(
                    "[probe-block] rung={:?} columns={} iterations={:?} stops={:?}",
                    rung.at(),
                    open.len(),
                    results.iter().map(|r| r.iterations).collect::<Vec<_>>(),
                    results.iter().map(|r| r.stop_reason).collect::<Vec<_>>()
                );
            }
            let mut still = Vec::new();
            for ((&g, result), b) in open.iter().zip(results).zip(bs) {
                group[g].seconds.lsmr += secs;
                group[g].spent += result.iterations;
                if result.stop_reason == LsmrStopReason::Escalated {
                    group[g].x = Some(result.x);
                    *rhs[g].rhs_mut() = b;
                    still.push(g);
                } else {
                    ended[g] = Some(result);
                }
            }
            open = still;
            if !open.is_empty() {
                let (above, built) = self.ladder.above(&self.design, &rung)?;
                build += built.as_secs_f64();
                rung = above;
            }
        }
        // Each column's fit is its own: read off side by side.
        let solved: Vec<(usize, RhsSolution)> = group
            .into_par_iter()
            .zip(rhs)
            .zip(ended)
            .map(|((climber, rhs), result)| {
                let result = result.expect("every column ends");
                (
                    climber.column,
                    solution(rhs, result, climber.spent, climber.seconds),
                )
            })
            .collect();
        for (column, solution) in solved {
            out[column] = Some(solution);
        }
        Ok(build)
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::even_chunks;
    use crate::config::{LsmrOptions, Schwarz};
    use crate::solver::RhsSolution;
    use crate::{Effect, PreconditionerConfig, Solver, Staleness};

    /// Workers moving between firms over the years, and `k` responses on them: fixed effects of
    /// both plus noise. The fourth response is zero and the fifth twice the first.
    struct Panel {
        worker: Vec<u32>,
        firm: Vec<u32>,
        ys: Vec<Vec<f64>>,
    }

    impl Panel {
        fn new(workers: usize, firms: usize, years: usize, mobility: f64, k: usize) -> Self {
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            let (mut worker, mut firm) = (Vec::new(), Vec::new());
            for w in 0..workers {
                let mut current = (next() * firms as f64) as usize % firms;
                for _ in 0..years {
                    if next() < mobility {
                        current = (next() * firms as f64) as usize % firms;
                    }
                    worker.push(w as u32);
                    firm.push(current as u32);
                }
            }
            let mut ys: Vec<Vec<f64>> = (0..k)
                .map(|_| {
                    let worker_fe: Vec<f64> = (0..workers).map(|_| next()).collect();
                    let firm_fe: Vec<f64> = (0..firms).map(|_| next()).collect();
                    (0..worker.len())
                        .map(|i| worker_fe[worker[i] as usize] + firm_fe[firm[i] as usize] + next())
                        .collect()
                })
                .collect();
            if k > 4 {
                ys[3].iter_mut().for_each(|v| *v = 0.0);
                ys[4] = ys[0].iter().map(|v| 2.0 * v).collect();
            }
            Panel { worker, firm, ys }
        }

        fn solver(&self, preconditioner: PreconditionerConfig) -> Solver<'_> {
            let effects = vec![
                Effect::new(&self.worker, true, []).expect("worker term"),
                Effect::new(&self.firm, true, []).expect("firm term"),
            ];
            Solver::new(effects, None, preconditioner).expect("solver")
        }

        fn refs(&self) -> Vec<&[f64]> {
            self.ys.iter().map(|y| &y[..]).collect()
        }

        /// The batch through the blocks, and spread on a solver of its own.
        fn both(
            &self,
            preconditioner: PreconditionerConfig,
            lsmr: &LsmrOptions,
        ) -> (Vec<RhsSolution>, Vec<RhsSolution>, bool) {
            let solver = self.solver(preconditioner.clone());
            let start = solver.ladder.current().expect("rung");
            let block = solver
                .solve_block(start, &self.refs(), lsmr)
                .expect("block");
            let spread_solver = self.solver(preconditioner);
            let start = spread_solver.ladder.current().expect("rung");
            let spread = self
                .refs()
                .par_iter()
                .map(|&y| spread_solver.climb(start, y, lsmr))
                .collect::<Result<_, _>>()
                .expect("spread");
            (block, spread, solver.has_escalated())
        }
    }

    fn tight() -> LsmrOptions {
        LsmrOptions {
            tol: 1e-10,
            maxiter: 20_000,
            ..Default::default()
        }
    }

    /// Every column converged, in caller order, its `y − D β` the spread solve's to `rel`.
    fn assert_same_fits(panel: &Panel, block: &[RhsSolution], spread: &[RhsSolution], rel: f64) {
        assert_eq!(block.len(), panel.ys.len());
        for (j, ((b, s), y)) in block.iter().zip(spread).zip(&panel.ys).enumerate() {
            assert!(b.converged && s.converged, "column {j}");
            let scale = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (got, want) in b.fit.demeaned.iter().zip(&s.fit.demeaned) {
                assert!(
                    (got - want).abs() <= rel * scale,
                    "column {j}: {got} vs {want}"
                );
            }
        }
    }

    /// Columns the probe hands off climb as blocks and come to the spread batch's fits: a zero
    /// column and a column twice another among them, and more columns than one block holds.
    #[test]
    fn stalled_columns_climb_as_blocks() {
        let panel = Panel::new(300, 40, 6, 0.1, 11);
        // Escalates after any single non-vanishing contraction: every nonzero column stalls.
        let adaptive = PreconditionerConfig::Adaptive {
            stall: Staleness::try_new(1, 0.0).expect("valid staleness"),
            schwarz: Schwarz::default(),
        };
        let (block, spread, escalated) = panel.both(adaptive, &tight());
        assert!(escalated);
        assert_same_fits(&panel, &block, &spread, 1e-7);
        assert!(block[3].fit.demeaned.iter().all(|&v| v == 0.0));
    }

    /// A column that ends on the probe never meets a block: the spread batch's bits.
    #[test]
    fn columns_ending_on_the_probe_are_the_spread_batchs() {
        // Every worker in a firm of its own draw each year: well connected, easy.
        let panel = Panel::new(200, 10, 8, 1.0, 6);
        let lsmr = LsmrOptions {
            tol: 1e-8,
            maxiter: 20_000,
            ..Default::default()
        };
        let (block, spread, escalated) = panel.both(PreconditionerConfig::default(), &lsmr);
        assert!(!escalated, "the panel is meant to end on the first rung");
        for (b, s) in block.iter().zip(&spread) {
            assert_eq!(b.iterations, s.iterations);
            assert!(b
                .fit
                .x
                .iter()
                .zip(&s.fit.x)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(b
                .fit
                .demeaned
                .iter()
                .zip(&s.fit.demeaned)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// A ladder with no stall has no probe: every column starts in a block.
    #[test]
    fn without_a_probe_every_column_starts_in_a_block() {
        let panel = Panel::new(300, 40, 6, 0.1, 6);
        let fixed = PreconditionerConfig::Schwarz(Schwarz::default());
        let (block, spread, _) = panel.both(fixed, &tight());
        assert_same_fits(&panel, &block, &spread, 1e-7);
        // Fewer iterations than the slowest column alone is what a block is for.
        let nonzero = [0, 1, 2, 4, 5];
        let most = |s: &[RhsSolution]| nonzero.iter().map(|&j| s[j].iterations).max().unwrap();
        assert!(
            most(&block) <= most(&spread),
            "{} vs {}",
            most(&block),
            most(&spread)
        );
    }

    #[test]
    fn blocks_are_as_even_as_the_count_allows() {
        let sizes = |n: usize, width: usize| -> Vec<usize> {
            let columns: Vec<usize> = (0..n).collect();
            let chunks: Vec<&[usize]> = even_chunks(&columns, width).collect();
            assert_eq!(chunks.concat(), columns, "every column once, in order");
            chunks.iter().map(|c| c.len()).collect()
        };
        assert_eq!(sizes(8, 8), [8]);
        assert_eq!(sizes(9, 8), [5, 4]);
        assert_eq!(sizes(13, 8), [7, 6]);
        assert_eq!(sizes(16, 8), [8, 8]);
        assert_eq!(sizes(17, 8), [6, 6, 5]);
        assert_eq!(sizes(8, 4), [4, 4]);
        assert_eq!(sizes(3, 2), [2, 1]);
    }
}
