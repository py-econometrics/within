//! Which blocks are linked, found from the rows they share with a level of `e`.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::{Interrupt, Interruption};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::blocks::{Blocks, Turn};
use super::rows::{axpy, dot_of, Entries, Rows, Term};
use super::{check, JOIN};
use crate::linalg::dot;
use crate::system::term::TermRow;

// Two limits bound the search's work: what they leave out could link levels, but little, or takes long to read.

/// A level of `e` with more levels on it than this couples each two of them little and is left out; but
/// from its levels of several channels it is read as long as these alone are no more.
pub(super) const CELLS: usize = 16;
/// A block that would read more rows than this looks for no link, only others for one with it: so no thread
/// reads for one block for long, nor meets more levels than are on these rows. A link of two such is missed,
/// and one with a level of one channel where [`CELLS`] leaves out the levels of `e` they share.
const LONG: usize = 1 << 16;

/// Two blocks `a, b` and the norm of `K = W_a S_ab W_bᵀ`.
pub(super) struct Link {
    pub(super) blocks: [usize; 2],
    pub(super) strength: f64,
}

/// From which of the levels on it a level of `e` is read.
#[derive(Clone, Copy, PartialEq)]
enum Readers {
    None,
    /// Those of several channels.
    Wide,
    All,
}

/// Where the search reads, which bounds its work.
pub(super) struct Reach<'d> {
    rows: &'d Rows<'d>,
    interrupt: &'d dyn Interrupt,
    /// Per level of `e`.
    readers: Vec<Readers>,
    /// Per kept level how many rows it reads: those of the levels of `e` read from it.
    reads: Vec<usize>,
    /// A block that would read more does not look.
    pub(super) most_rows: usize,
}

impl<'d> Reach<'d> {
    pub(super) fn new(
        rows: &'d Rows<'d>,
        interrupt: &'d dyn Interrupt,
    ) -> Result<Self, Interruption> {
        check(interrupt)?;
        let levels = rows.levels;
        // The levels on level `l` of `e`, of more than `narrow` channels, if they are few.
        let few = |l: usize, narrow: usize| {
            let mut cells = Vec::with_capacity(CELLS + 1);
            let few = rows.segments.rows(l).all(|i| {
                let mut counted = levels.terms.iter().filter(|t| t.block.width() > narrow);
                counted.all(|t| {
                    let g = t.level(i);
                    if !cells.contains(&g) {
                        cells.push(g);
                    }
                    cells.len() <= CELLS
                })
            });
            few.then_some(cells)
        };
        let reads: Vec<_> = (0..levels.len()).map(|_| AtomicUsize::new(0)).collect();
        let readers = |l: usize| {
            let (readers, levels) = match few(l, 0) {
                Some(all) => (Readers::All, all),
                None => few(l, 1).map_or((Readers::None, Vec::new()), |wide| (Readers::Wide, wide)),
            };
            for g in levels {
                reads[g].fetch_add(rows.segments.rows(l).len(), Relaxed);
            }
            readers
        };
        let of_e = (0..rows.segments.n_levels())
            .into_par_iter()
            .with_min_len(256);
        Ok(Self {
            readers: of_e.map(readers).collect(),
            reads: reads.into_iter().map(AtomicUsize::into_inner).collect(),
            rows,
            interrupt,
            most_rows: LONG,
        })
    }

    /// How many rows a block of `levels` reads.
    pub(super) fn reads(&self, levels: &[usize]) -> usize {
        levels.iter().map(|&g| self.reads[g]).sum()
    }

    /// Numbers the blocks as they look, each for later ones: first those of several channels, which more of
    /// `e`'s levels are read from, and then what reads least.
    pub(super) fn sort<V: Entries>(&self, blocks: &mut Blocks<V>) {
        let narrow = |&g: &usize| self.rows.levels.term(g).block.width() == 1;
        blocks.sort_by_key(|levels| (levels.iter().all(narrow), self.reads(levels)));
    }

    /// The links between `blocks` of a strength from [`JOIN`].
    pub(super) fn links<V: Entries>(&self, blocks: &Blocks<V>) -> Result<Vec<Link>, Interruption> {
        let long = self.long(blocks);
        let links = |b, met: Vec<Met>| met.iter().map(|h| h.link(b)).collect::<Vec<_>>();
        let found = self.look(blocks, &long, |b, h| h > b || long[h], links)?;
        Ok(found.into_iter().flatten().collect())
    }

    /// The same, and how to turn each block to all its links. A block can have hundreds, so their `K` go once it
    /// has its turn, but for those with a block that does not look, which has its turn from them.
    pub(super) fn links_and_turns<V: Entries>(
        &self,
        blocks: &Blocks<V>,
    ) -> Result<(Vec<Link>, Vec<Turn>), Interruption> {
        let long = self.long(blocks);
        let turn = |b, met: Vec<Met>| {
            let across: Vec<&[f64]> = met.iter().map(|h| &h.cross[..]).collect();
            let turn = Turn::to(&across.concat(), blocks.rank(b));
            let links = met.iter().filter(|h| h.block > b || long[h.block]);
            let links: Vec<Link> = links.map(|h| h.link(b)).collect();
            let kept = met.into_iter().filter(|h| long[h.block]);
            (b, turn, links, kept.collect::<Vec<_>>())
        };
        let found = self.look(blocks, &long, |b, h| h != b, turn)?;
        let (mut links, mut turns) = (Vec::new(), vec![Turn::default(); blocks.len()]);
        let mut across = vec![Vec::new(); blocks.len()];
        for (b, turn, of_b, kept) in found {
            links.extend(of_b);
            turns[b] = turn;
            for h in kept {
                let (r, q) = (blocks.rank(b), blocks.rank(h.block));
                across[h.block].extend((0..r * q).map(|pq| h.cross[pq % q * r + pq / q]));
            }
        }
        for (b, across) in across.iter().enumerate().filter(|(_, x)| !x.is_empty()) {
            turns[b] = Turn::to(across, blocks.rank(b));
        }
        Ok((links, turns))
    }

    /// Per block whether it is too long to look.
    fn long<V: Entries>(&self, blocks: &Blocks<V>) -> Vec<bool> {
        let long = |b| self.reads(blocks.levels(b)) > self.most_rows;
        (0..blocks.len()).map(long).collect()
    }

    /// `then` of each block `b` that looks and the blocks `h` it has links with, of those it `meets`.
    fn look<V: Entries, T: Send>(
        &self,
        blocks: &Blocks<V>,
        long: &[bool],
        meets: impl Fn(usize, usize) -> bool + Sync,
        then: impl Fn(usize, Vec<Met>) -> T + Sync,
    ) -> Result<Vec<T>, Interruption> {
        let looks = |&b: &usize| !long[b] && blocks.rank(b) > 0;
        let looking: Vec<usize> = (0..blocks.len()).filter(looks).collect();
        let each = (looking.par_iter()).with_min_len((looking.len() / 1024).clamp(1, 64));
        let found = each.map(|&b| {
            let coupling = self.coupling(blocks, b, |h| meets(b, h))?;
            Ok(then(b, coupling.linked(blocks)))
        });
        found.collect()
    }

    /// `W_b S` on the levels of the blocks block `b` `meets`.
    fn coupling<V: Entries>(
        &self,
        blocks: &Blocks<V>,
        b: usize,
        meets: impl Fn(usize) -> bool,
    ) -> Result<Coupling<V>, Interruption> {
        let (rows, terms) = (self.rows, &self.rows.levels.terms);
        let r = blocks.rank(b);
        let mut read = Vec::new();
        for &g in blocks.levels(b) {
            rows.of_level(g, |i| read.push(i));
        }
        if blocks.levels(b).len() > 1 {
            read.sort_unstable();
            read.dedup();
        }
        // `W_b A_bᵀ` on row `i`.
        let on_row = |i: usize, row: &mut Vec<f64>| {
            row.clear();
            row.resize(r, 0.0);
            for t in terms {
                let g = t.level(i);
                if blocks.of(g) == b {
                    let a = rows.entries(t, i);
                    (row.iter_mut().zip(blocks.map(g))).for_each(|(x, w)| *x += dot_of(w, &a));
                }
            }
        };
        let met = |t: &Term<'_>, i: usize| meets(blocks.of(t.level(i)));
        let meets_any = |i: usize| terms.iter().any(|t| met(t, i));
        let mut coupling = Coupling::new(r, rows.width);
        // Per coordinate its fit on one level of `e`, and its value on one row.
        let (mut fit, mut row) = (Vec::new(), Vec::new());
        let runs = read.chunk_by(|&i, &j| rows.eliminated(i) == rows.eliminated(j));
        for (at, run) in runs.enumerate() {
            // A level can have a large share of all rows.
            if at % 256 == 0 {
                check(self.interrupt)?;
            }
            let l = rows.eliminated(run[0]);
            let wide = |t: &Term<'_>| {
                t.block.width() > 1 && run.iter().any(|&i| blocks.of(t.level(i)) == b)
            };
            let read = match self.readers[l] {
                Readers::None => false,
                Readers::Wide => terms.iter().any(wide),
                Readers::All => true,
            };
            if !read || !rows.segments.rows(l).any(meets_any) {
                continue;
            }
            fit.clear();
            fit.resize(r, V::zero(rows.width));
            for &i in run {
                on_row(i, &mut row);
                let e = rows.eliminated_entries(i);
                (fit.iter_mut().zip(&row)).for_each(|(fit, &x)| axpy(fit, x, &e));
            }
            fit.iter_mut().for_each(|fit| rows.solve(l, fit));
            for i in rows.segments.rows(l) {
                if !meets_any(i) {
                    continue;
                }
                on_row(i, &mut row);
                let e = rows.eliminated_entries(i);
                (row.iter_mut().zip(&fit)).for_each(|(x, fit)| *x -= dot_of(fit, &e));
                for t in terms.iter().filter(|t| met(t, i)) {
                    coupling.add(t.level(i), &row, &rows.entries(t, i));
                }
            }
        }
        Ok(coupling)
    }
}

/// `W_b S` on the levels a block `b` of `r` coordinates meets.
struct Coupling<V> {
    r: usize,
    zero: V,
    /// The levels met, and the place of each there.
    levels: Vec<usize>,
    place: FxHashMap<usize, usize>,
    /// A row per coordinate of `b` for each level, at its place.
    cross: Vec<V>,
}

impl<V: Entries> Coupling<V> {
    fn new(r: usize, width: usize) -> Self {
        Self {
            r,
            zero: V::zero(width),
            levels: Vec::new(),
            place: FxHashMap::default(),
            cross: Vec::new(),
        }
    }

    /// Adds what a row has: the residuals `x` of `b`'s coordinates there, times the entries `a` of level `h`.
    #[inline(always)]
    fn add(&mut self, h: usize, x: &[f64], a: &V) {
        let at = *self.place.entry(h).or_insert_with(|| {
            self.levels.push(h);
            (self.cross).resize(self.levels.len() * self.r, self.zero.clone());
            self.levels.len() - 1
        });
        let s = &mut self.cross[at * self.r..][..self.r];
        s.iter_mut().zip(x).for_each(|(s, &x)| axpy(s, x, a));
    }

    /// The blocks met with a link, ascending.
    fn linked(mut self, blocks: &Blocks<V>) -> Vec<Met> {
        let r = self.r;
        self.levels.sort_unstable_by_key(|&h| (blocks.of(h), h));
        let (mut met, mut cross) = (Vec::new(), Vec::new());
        for levels in self.levels.chunk_by(|&g, &h| blocks.of(g) == blocks.of(h)) {
            let block = blocks.of(levels[0]);
            cross.clear();
            cross.resize(blocks.rank(block) * r, 0.0);
            for &h in levels {
                let s = &self.cross[self.place[&h] * r..][..r];
                for (k, w) in cross.chunks_exact_mut(r).zip(blocks.map(h)) {
                    (k.iter_mut().zip(s)).for_each(|(k, s)| *k += dot_of(s, w));
                }
            }
            let strength = dot(&cross, &cross).sqrt();
            if strength >= JOIN {
                met.push(Met {
                    block,
                    strength,
                    cross: cross.clone(),
                });
            }
        }
        met
    }
}

/// A block `h` another, `b`, has a link with, and `K_hb`, a row per coordinate of `h`.
struct Met {
    block: usize,
    strength: f64,
    cross: Vec<f64>,
}

impl Met {
    fn link(&self, b: usize) -> Link {
        Link {
            blocks: [b, self.block],
            strength: self.strength,
        }
    }
}
