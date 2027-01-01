//! Blocks of levels, each with coordinates of its own.

use inflight::{Interrupt, Interruption};
use rayon::prelude::*;

use super::rows::{axpy, dot_of, Entries, Levels, Rows};
use super::{check, JOIN};
use crate::linalg::{dot, GramBasisWorkspace, PivotOrder};
use crate::system::term::TermRow;

/// The rounding in `x S xᵀ`, relative to `‖A x‖²`, from which eliminating `e` subtracts.
const ROUNDING: f64 = 100.0 * f64::EPSILON;

/// Disjoint blocks `g` of levels, each with its `W_g`: `W_g S_gg W_gᵀ = I`, but for what rounding leaves out. Its
/// rows are the block's coordinates. Only this type changes them, so a level's block is always the one that has it.
pub(super) struct Blocks<V> {
    blocks: Vec<Block>,
    /// Per level its block.
    of: Vec<usize>,
    /// Per level its columns of the block's `W_g`, a row per coordinate.
    maps: Vec<Vec<V>>,
}

struct Block {
    levels: Vec<usize>,
    /// How many of its coordinates, the first, can be joined with others': all, until it is turned.
    linked: usize,
}

impl<V: Entries> Blocks<V> {
    /// Each level alone.
    pub(super) fn alone(
        levels: &Levels<'_>,
        interrupt: &dyn Interrupt,
    ) -> Result<Self, Interruption> {
        let (design, width) = (levels.design, levels.width());
        // `S`'s entries between two channels of a level.
        let (several, n_pairs) = design.split.level_terms();
        let mut own = vec![0.0; n_pairs];
        if !several.is_empty() {
            design.split.dynamic().level_cross(&several, &mut own);
        }
        let mut maps = Vec::<Vec<V>>::new();
        for term in &levels.terms {
            check(interrupt)?;
            let (n, channels) = (term.block.layout().n_levels(), term.block.width());
            let pairs = several.iter().find(|t| t.range.start == term.unknown(0, 0));
            let entry = |l: usize, c: usize, c2: usize| match pairs {
                Some(t) if c != c2 => own[t.pair(l, c.min(c2), c.max(c2))],
                _ => design.diagonal[term.unknown(l, c)],
            };
            let map = |workspace: &mut GramBasisWorkspace, l: usize| {
                let basis = workspace.orthonormalize(PivotOrder::Largest, |s| {
                    let s = s.iter_mut().enumerate();
                    s.for_each(|(at, s)| *s = entry(l, at / channels, at % channels));
                });
                let row = |row: &[f64]| {
                    let mut out = V::zero(width);
                    out.as_mut()[..channels].copy_from_slice(row);
                    out
                };
                basis.rows.chunks_exact(channels).map(row).collect()
            };
            let of_term = (0..n).into_par_iter().with_min_len(64);
            maps.par_extend(of_term.map_init(|| GramBasisWorkspace::new(channels), map));
        }
        check(interrupt)?;
        let alone = |(g, map): (usize, &Vec<V>)| Block {
            levels: vec![g],
            linked: map.len(),
        };
        Ok(Self {
            blocks: maps.iter().enumerate().map(alone).collect(),
            of: (0..maps.len()).collect(),
            maps,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn levels(&self, b: usize) -> &[usize] {
        &self.blocks[b].levels
    }

    /// How many of block `b`'s coordinates, the first, can be joined with others'.
    pub(super) fn linked(&self, b: usize) -> usize {
        self.blocks[b].linked
    }

    /// How many coordinates block `b` has.
    pub(super) fn rank(&self, b: usize) -> usize {
        self.maps[self.blocks[b].levels[0]].len()
    }

    /// The block level `g` is in.
    #[inline(always)]
    pub(super) fn of(&self, g: usize) -> usize {
        self.of[g]
    }

    /// Level `g`'s columns of its block's `W`, a row per coordinate.
    #[inline(always)]
    pub(super) fn map(&self, g: usize) -> &[V] {
        &self.maps[g]
    }

    /// Numbers the blocks by the `key` of their levels.
    pub(super) fn sort_by_key<K: Ord + Send + Sync>(&mut self, key: impl Fn(&[usize]) -> K + Sync) {
        self.blocks
            .par_sort_by_cached_key(|block| key(&block.levels));
        self.number();
    }

    fn number(&mut self) {
        for (b, block) in self.blocks.iter().enumerate() {
            block.levels.iter().for_each(|&g| self.of[g] = b);
        }
    }

    /// Makes each of `sets` one block, in the coordinates of its basis, and numbers the blocks anew.
    pub(super) fn join(&mut self, sets: &[Vec<usize>], bases: &[Vec<f64>]) {
        for (set, basis) in sets.iter().zip(bases) {
            let k = set.iter().map(|&b| self.linked(b)).sum();
            let (mut levels, mut first) = (Vec::new(), 0);
            for &b in set {
                let linked = self.linked(b);
                for g in std::mem::take(&mut self.blocks[b].levels) {
                    let map = (basis.chunks_exact(k))
                        .map(|w| combined(&w[first..first + linked], &self.maps[g]));
                    self.maps[g] = map.collect();
                    levels.push(g);
                }
                first += linked;
            }
            let linked = basis.len() / k;
            self.blocks.push(Block { levels, linked });
        }
        self.blocks.retain(|block| !block.levels.is_empty());
        self.number();
    }

    /// Turns each block's coordinates. Each turn is dropped once it is used: together they can be as large as the maps.
    pub(super) fn turn(&mut self, turns: Vec<Turn>) {
        let turned = |(turn, block): (Turn, &Block)| {
            if turn.linked == 0 {
                return (0, Vec::new());
            }
            let map = |map: &[V]| turn.basis.iter().map(|q| combined(q, map)).collect();
            let maps = block.levels.iter().map(|&g| map(self.map(g)));
            (turn.linked, maps.collect())
        };
        let turned = turns.into_par_iter().zip(&self.blocks).map(turned);
        let turned: Vec<(usize, Vec<Vec<V>>)> = turned.collect();
        for (block, (linked, maps)) in self.blocks.iter_mut().zip(turned) {
            block.linked = linked;
            (block.levels.iter().zip(maps)).for_each(|(&g, map)| self.maps[g] = map);
        }
    }

    /// Per set of blocks `B` with `B C Bᵀ = I`, row-major, `C` being `S` on the linked coordinates of each.
    /// Where `C` is singular, or rounding, `B` leaves coordinates out.
    pub(super) fn bases(
        &self,
        rows: &Rows<'_>,
        sets: &[Vec<usize>],
        interrupt: &dyn Interrupt,
    ) -> Result<Vec<Vec<f64>>, Interruption> {
        let basis = |set: &Vec<usize>| {
            let (s, squares) = self.gram(rows, set, interrupt)?;
            let mut workspace = GramBasisWorkspace::new(squares.len());
            workspace.noise = squares.iter().map(|a| ROUNDING * a).collect();
            let basis = workspace.orthonormalize(PivotOrder::Largest, |g| g.copy_from_slice(&s));
            Ok(basis.rows.to_vec())
        };
        sets.par_iter().map(basis).collect()
    }

    /// `S` on the linked coordinates of each of `set`, and the scale of its rounding on each: `‖A x‖²`, summed
    /// over its levels.
    pub(super) fn gram(
        &self,
        rows: &Rows<'_>,
        set: &[usize],
        interrupt: &dyn Interrupt,
    ) -> Result<(Vec<f64>, Vec<f64>), Interruption> {
        let (mut read, mut k) = (Vec::new(), 0);
        for &b in set {
            for &g in self.levels(b) {
                rows.of_level(g, |i| read.push((i, g, k)));
            }
            k += self.linked(b);
        }
        check(interrupt)?;
        // By row, and so by `e`'s level. Each level's are in order, which a stable sort makes use of.
        read.sort();
        let (mut s, mut squares, mut x) = (vec![0.0; k * k], vec![0.0; k], Vec::new());
        // `A_eᵀ a_p` on one of `e`'s levels, for the coordinates `on` it.
        let (mut cross, mut on) = (vec![V::zero(rows.width); k], Vec::new());
        let runs = read.chunk_by(|a, b| rows.eliminated(a.0) == rows.eliminated(b.0));
        for (at, run) in runs.enumerate() {
            if at % 256 == 0 {
                check(interrupt)?;
            }
            for row in run.chunk_by(|a, b| a.0 == b.0) {
                x.clear();
                for &(i, g, first) in row {
                    let a: V = rows.entries(rows.levels.term(g), i);
                    let map = &self.maps[g][..self.linked(self.of[g])];
                    x.extend((first..).zip(map.iter().map(|w| dot_of(w, &a))));
                }
                let e = rows.eliminated_entries(row[0].0);
                for &(p, a) in &x {
                    squares[p] += a * a;
                    x.iter().for_each(|&(q, b)| s[p * k + q] += a * b);
                    axpy(&mut cross[p], a, &e);
                    on.push(p);
                }
            }
            on.sort_unstable();
            on.dedup();
            for &p in &on {
                let mut fit = cross[p].clone();
                rows.solve(rows.eliminated(run[0].0), &mut fit);
                on.iter()
                    .for_each(|&q| s[p * k + q] -= dot_of(&fit, &cross[q]));
            }
            on.drain(..).for_each(|p| cross[p].as_mut().fill(0.0));
        }
        Ok((s, squares))
    }
}

/// `rows`, combined by `by`.
fn combined<V: Entries>(by: &[f64], rows: &[V]) -> V {
    let mut out = V::zero(rows[0].as_ref().len());
    (by.iter().zip(rows)).for_each(|(&by, row)| axpy(&mut out, by, row));
    out
}

/// An orthonormal basis of a block's coordinates, whose first `linked` vectors span the directions in which the
/// block is linked. Empty for one without a link.
#[derive(Clone, Default)]
pub(super) struct Turn {
    pub(super) linked: usize,
    pub(super) basis: Vec<Vec<f64>>,
}

impl Turn {
    /// The turn of a block of `r` coordinates to the directions `across` holds, a row each.
    pub(super) fn to(across: &[f64], r: usize) -> Self {
        let mut basis = Vec::new();
        if !across.is_empty() {
            extend(&mut basis, across, r, JOIN);
        }
        let linked = basis.len();
        if linked > 0 {
            let unit = (0..r * r).map(|ij| f64::from(u8::from(ij / r == ij % r)));
            extend(&mut basis, &unit.collect::<Vec<_>>(), r, 0.0);
        }
        Self { linked, basis }
    }
}

/// Extends the orthonormal `basis` by Gram–Schmidt on `vectors`, each `r` long, the longest first, until it is
/// complete or what is left of them all together is below `least`.
pub(super) fn extend(basis: &mut Vec<Vec<f64>>, vectors: &[f64], r: usize, least: f64) {
    let vectors = vectors.chunks_exact(r);
    let mut left: Vec<f64> = vectors.clone().map(|x| dot(x, x)).collect();
    let mut done = 0;
    loop {
        for q in &basis[done..] {
            let along = vectors.clone().map(|x| dot(x, q).powi(2));
            left.iter_mut().zip(along).for_each(|(left, a)| *left -= a);
        }
        done = basis.len();
        if done == r || left.iter().sum::<f64>() < least * least {
            return;
        }
        let longest = vectors.clone().zip(&left).max_by(|a, b| a.1.total_cmp(b.1));
        let mut x = longest.expect("something is left").0.to_vec();
        for q in &*basis {
            let along = dot(&x, q);
            x.iter_mut().zip(q).for_each(|(x, q)| *x -= along * q);
        }
        let norm = dot(&x, &x).sqrt();
        x.iter_mut().for_each(|x| *x /= norm);
        basis.push(x);
    }
}
