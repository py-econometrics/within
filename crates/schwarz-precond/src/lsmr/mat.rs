//! Matrices of at most `K × K`, either dimension zero included, and stacks of two.

use super::kernels::{row_mul, Square};
use super::magnitude::{exponent, ldexp};

/// `r × c` in the top left of zeros.
#[derive(Clone, Copy)]
pub(super) struct Mat<const K: usize> {
    pub(super) r: usize,
    pub(super) c: usize,
    pub(super) a: Square<K>,
}

/// One [`Mat`] over another.
#[derive(Clone, Copy)]
pub(super) struct Stack<const K: usize> {
    r: usize,
    c: usize,
    a: [Square<K>; 2],
}

/// The `G` of a [`Stack`]'s QR: a Givens rotation `(c, s)` per entry below the diagonal. A reflection
/// would lose the leading digits of a small cosine, which `ᾱ` carries on.
#[derive(Clone, Copy)]
pub(super) struct Rotation<const K: usize> {
    r: usize,
    c: usize,
    cs: [[[[f64; 2]; K]; K]; 2],
}

impl<const K: usize> Mat<K> {
    pub(super) fn new(r: usize, c: usize, entry: impl Fn(usize, usize) -> f64) -> Self {
        let mut m = Self::zeros(r, c);
        for (i, row) in m.a[..r].iter_mut().enumerate() {
            (0..c).for_each(|j| row[j] = entry(i, j));
        }
        m
    }

    pub(super) fn zeros(r: usize, c: usize) -> Self {
        let a = [[0.0; K]; K];
        Self { r, c, a }
    }

    /// `d` on the diagonal.
    pub(super) fn diagonal(n: usize, d: f64) -> Self {
        Self::new(n, n, |i, j| if i == j { d } else { 0.0 })
    }

    pub(super) fn t(&self) -> Self {
        Self::new(self.c, self.r, |i, j| self.a[j][i])
    }

    /// `(m, k)` with `self = m·2ᵏ` and `m`'s largest entry in `[1, 2)`, which costs digits of an entry
    /// `2^-1022` below it.
    pub(super) fn unit(&self) -> (Self, i32) {
        let entries = self.a.as_flattened().iter();
        let k = exponent(entries.fold(0.0, |max, a| a.abs().max(max)));
        (self.scaled(-k), k)
    }

    /// `self·2ᵏ`.
    pub(super) fn scaled(&self, k: i32) -> Self {
        let a = self.a.map(|row| row.map(|a| ldexp(a, k)));
        Self { a, ..*self }
    }

    pub(super) fn mul(&self, o: &Self) -> Self {
        debug_assert_eq!(self.c, o.r);
        let a = self.a.map(|row| row_mul(&row, &o.a));
        let (r, c) = (self.r, o.c);
        Self { r, c, a }
    }

    /// `[self; bottom]`.
    pub(super) fn over(&self, bottom: &Self) -> Stack<K> {
        debug_assert_eq!(self.c, bottom.c);
        let (r, c) = (self.r + bottom.r, self.c);
        let mut a = [self.a, bottom.a];
        // A copy at an offset known only here costs a small solve measurably.
        if self.r < K {
            a[1] = [[0.0; K]; K];
            a.as_flattened_mut()[self.r..][..K].copy_from_slice(&bottom.a);
        }
        Stack { r, c, a }
    }

    /// The norm of each column.
    pub(super) fn norms(&self) -> [f64; K] {
        norms(&self.a)
    }

    /// `R⁻¹ b` for `self`'s upper triangle `R`, or its first zero or non-finite pivot.
    pub(super) fn solve(&self, b: &Self) -> Result<Self, f64> {
        debug_assert_eq!((self.r, self.c), (b.r, b.r));
        let mut x = *b;
        for i in (0..self.r).rev() {
            let pivot = self.a[i][i];
            if pivot == 0.0 || !pivot.is_finite() {
                return Err(pivot);
            }
            for l in i + 1..self.r {
                let known = x.a[l];
                (0..K).for_each(|j| x.a[i][j] -= self.a[i][l] * known[j]);
            }
            x.a[i].iter_mut().for_each(|x| *x /= pivot);
        }
        Ok(x)
    }
}

impl<const K: usize> Stack<K> {
    /// The norm of each column.
    pub(super) fn norms(&self) -> [f64; K] {
        norms(self.a.as_flattened())
    }

    /// `G` with `G·self = [R; 0]`, and `R`.
    #[inline(always)]
    pub(super) fn qr(self) -> (Rotation<K>, Mat<K>) {
        let (r, c) = (self.r, self.c);
        let cs = [[[[1.0, 0.0]; K]; K]; 2];
        self.qr_after(Rotation { r, c, cs })
    }

    /// As [`Stack::qr`] of the stack whose first rows `first` has turned into the `R` they hold here.
    #[inline(always)]
    pub(super) fn qr_after(mut self, first: Rotation<K>) -> (Rotation<K>, Mat<K>) {
        debug_assert!(self.r >= self.c);
        let (Self { r, c, .. }, mut cs) = (self, first.cs);
        let m = self.a.as_flattened_mut();
        for j in (0..K).take_while(|&j| j < c) {
            let mut top = m[j];
            let below = m[j + 1..].iter_mut();
            for (row, cs) in below.zip(&mut cs.as_flattened_mut()[j + 1..]) {
                let (a, b) = (top[j], row[j]);
                if b != 0.0 {
                    let norm;
                    (cs[j], norm) = givens(a, b);
                    [top, *row] = rotate(top, *row, cs[j]);
                    (top[j], row[j]) = (norm, 0.0);
                }
            }
            m[j] = top;
        }
        (Rotation { r, c, cs }, self.split(c).0)
    }

    /// The first `top` rows and the rest.
    fn split(&self, top: usize) -> (Mat<K>, Mat<K>) {
        let rows = self.a.as_flattened();
        let mut rest = Mat {
            a: self.a[1],
            ..Mat::zeros(self.r - top, self.c)
        };
        if top < K {
            rest.a.copy_from_slice(&rows[top..][..K]);
        }
        (Mat::new(top, self.c, |i, j| rows[i][j]), rest)
    }
}

impl<const K: usize> Rotation<K> {
    /// `G·m`, split where `R` ends.
    #[inline(always)]
    pub(super) fn turn(&self, mut m: Stack<K>) -> (Mat<K>, Mat<K>) {
        debug_assert_eq!(self.r, m.r);
        let (rows, cs) = (m.a.as_flattened_mut(), self.cs.as_flattened());
        for j in (0..K).take_while(|&j| j < self.c) {
            let mut top = rows[j];
            for (row, cs) in rows[j + 1..].iter_mut().zip(&cs[j + 1..]) {
                if cs[j] != [1.0, 0.0] {
                    [top, *row] = rotate(top, *row, cs[j]);
                }
            }
            rows[j] = top;
        }
        m.split(self.c)
    }
}

/// The norm of each column of `rows`; squares that leave the range are avoided.
pub(super) fn norms<const K: usize>(rows: &[[f64; K]]) -> [f64; K] {
    let add = |sq: [f64; K], row: &[f64; K]| std::array::from_fn(|j| sq[j] + row[j] * row[j]);
    let sq = rows.iter().fold([0.0; K], add);
    std::array::from_fn(|j| match sq[j].is_normal() {
        true => sq[j].sqrt(),
        false => rows.iter().fold(0.0, |norm, row| row[j].hypot(norm)),
    })
}

/// `(c, s)` that turns `(a, b)` into `(r, 0)`, and `r`. A pair whose squares leave the range is first
/// brought near 1: over a rounded subnormal `r` it makes no rotation.
fn givens(a: f64, b: f64) -> ([f64; 2], f64) {
    let turn = |a: f64, b: f64, r: f64| ([a / r, b / r], r);
    let sq = a * a + b * b;
    if sq.is_normal() {
        return turn(a, b, sq.sqrt());
    }
    let k = exponent(a.abs().max(b.abs()));
    let (a, b) = (ldexp(a, -k), ldexp(b, -k));
    let (cs, r) = turn(a, b, a.hypot(b));
    (cs, ldexp(r, k))
}

/// Two rows turned by `(c, s)`.
fn rotate<const K: usize>(a: [f64; K], b: [f64; K], [c, s]: [f64; 2]) -> [[f64; K]; 2] {
    let top = std::array::from_fn(|l| c * a[l] + s * b[l]);
    [top, std::array::from_fn(|l| c * b[l] - s * a[l])]
}
