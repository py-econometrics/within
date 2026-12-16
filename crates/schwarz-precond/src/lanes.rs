//! Blocks of columns applied together, each column's bits as it would get them alone.
//!
//! [`Lanes`] and [`LanesMut`] view `width` columns interleaved in one slice: entry `i` of column
//! `c` sits at `i * width + c`, so row `i` is one `[T; width]`. A one-column view is the plain
//! slice. Kernels take the rows as `[[T; K]]` through [`with_width`](crate::with_width); a
//! kernel of one column runs on any width through [`Lanes::by_column`].

use std::fmt::Debug;

use dyn_stack::{MemBuffer, MemStack, StackReq};

/// The widest view: [`with_width`](crate::with_width) fuses every width up to it.
pub const MAX_WIDTH: usize = 8;

/// Runs `$body` with `const $K: usize` set to `$k`, a view's width in `1..=MAX_WIDTH`.
#[macro_export]
macro_rules! with_width {
    ($k:expr, $K:ident => $body:expr) => {
        match $k {
            1 => {
                const $K: usize = 1;
                $body
            }
            2 => {
                const $K: usize = 2;
                $body
            }
            3 => {
                const $K: usize = 3;
                $body
            }
            4 => {
                const $K: usize = 4;
                $body
            }
            5 => {
                const $K: usize = 5;
                $body
            }
            6 => {
                const $K: usize = 6;
                $body
            }
            7 => {
                const $K: usize = 7;
                $body
            }
            8 => {
                const $K: usize = 8;
                $body
            }
            k => panic!("width {k} outside 1..={}", $crate::lanes::MAX_WIDTH),
        }
    };
}

/// The widths of the fewest blocks of at most `width` that hold `count` columns, as even as the
/// count allows: 9 columns at width 8 are 5 and 4, not 8 and a column alone.
pub fn even_widths(count: usize, width: usize) -> impl Iterator<Item = usize> {
    let blocks = count.div_ceil(width);
    (0..blocks).map(move |b| count / blocks + usize::from(b < count % blocks))
}

/// `width` columns interleaved in one slice, read only.
#[derive(Clone, Copy, Debug)]
pub struct Lanes<'a, T = f64> {
    data: &'a [T],
    width: usize,
}

/// `width` columns interleaved in one slice, written.
#[derive(Debug)]
pub struct LanesMut<'a, T = f64> {
    data: &'a mut [T],
    width: usize,
}

fn check(len: usize, width: usize) {
    assert!(
        (1..=MAX_WIDTH).contains(&width) && len.is_multiple_of(width),
        "{len} entries are no rows of width {width} in 1..={MAX_WIDTH}"
    );
}

impl<'a, T: Copy> Lanes<'a, T> {
    /// The columns of `data`, `width` to a row.
    pub fn new(data: &'a [T], width: usize) -> Self {
        check(data.len(), width);
        Self { data, width }
    }
    /// Number of columns.
    pub fn width(&self) -> usize {
        self.width
    }
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.data.len() / self.width
    }
    /// The interleaved entries; one column's entries at width 1.
    pub fn as_flat(&self) -> &'a [T] {
        self.data
    }
    /// The rows; panics unless the width is `K`.
    pub fn as_rows<const K: usize>(&self) -> &'a [[T; K]] {
        assert_eq!(self.width, K, "rows of width {K}");
        self.data.as_chunks().0
    }
    /// `apply` on each column alone into `y`'s, staged through a copy unless the width is 1.
    pub fn by_column<E>(
        self,
        y: LanesMut<'_, T>,
        stack: &mut MemStack,
        mut apply: impl FnMut(&[T], &mut [T], &mut MemStack) -> Result<(), E>,
    ) -> Result<(), E> {
        assert_eq!(self.width, y.width, "one width on both sides");
        if self.width == 1 {
            return apply(self.data, y.data, stack);
        }
        let (mut x, mut out) = (Vec::new(), Vec::new());
        for c in 0..self.width {
            gather(self.data, self.width, c, &mut x);
            gather(y.data, y.width, c, &mut out);
            apply(&x, &mut out, stack)?;
            scatter(&out, y.data, y.width, c);
        }
        Ok(())
    }
}

impl<'a, T: Copy> LanesMut<'a, T> {
    /// The columns of `data`, `width` to a row.
    pub fn new(data: &'a mut [T], width: usize) -> Self {
        check(data.len(), width);
        Self { data, width }
    }
    /// Number of columns.
    pub fn width(&self) -> usize {
        self.width
    }
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.data.len() / self.width
    }
    /// The interleaved entries; one column's entries at width 1.
    pub fn into_flat(self) -> &'a mut [T] {
        self.data
    }
    /// The rows; panics unless the width is `K`.
    pub fn into_rows<const K: usize>(self) -> &'a mut [[T; K]] {
        assert_eq!(self.width, K, "rows of width {K}");
        self.data.as_chunks_mut().0
    }
    /// `apply` on each column alone in place, staged through a copy unless the width is 1.
    pub fn by_column<E>(
        self,
        stack: &mut MemStack,
        mut apply: impl FnMut(&mut [T], &mut MemStack) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.width == 1 {
            return apply(self.data, stack);
        }
        let mut x = Vec::new();
        for c in 0..self.width {
            gather(self.data, self.width, c, &mut x);
            apply(&mut x, stack)?;
            scatter(&x, self.data, self.width, c);
        }
        Ok(())
    }
}

fn gather<T: Copy>(data: &[T], width: usize, c: usize, column: &mut Vec<T>) {
    column.clear();
    column.extend(data.iter().skip(c).step_by(width));
}

fn scatter<T: Copy>(column: &[T], data: &mut [T], width: usize, c: usize) {
    let slots = data.iter_mut().skip(c).step_by(width);
    slots.zip(column).for_each(|(d, s)| *d = *s);
}

impl<'a, T: Copy> From<&'a [T]> for Lanes<'a, T> {
    fn from(data: &'a [T]) -> Self {
        Self::new(data, 1)
    }
}

impl<'a, T: Copy> From<&'a Vec<T>> for Lanes<'a, T> {
    fn from(data: &'a Vec<T>) -> Self {
        Self::new(data, 1)
    }
}

impl<'a, T: Copy, const K: usize> From<&'a [[T; K]]> for Lanes<'a, T> {
    fn from(rows: &'a [[T; K]]) -> Self {
        Self::new(rows.as_flattened(), K)
    }
}

impl<'a, T: Copy> From<&'a mut [T]> for LanesMut<'a, T> {
    fn from(data: &'a mut [T]) -> Self {
        Self::new(data, 1)
    }
}

impl<'a, T: Copy> From<&'a mut Vec<T>> for LanesMut<'a, T> {
    fn from(data: &'a mut Vec<T>) -> Self {
        Self::new(data, 1)
    }
}

impl<'a, T: Copy, const K: usize> From<&'a mut [[T; K]]> for LanesMut<'a, T> {
    fn from(rows: &'a mut [[T; K]]) -> Self {
        Self::new(rows.as_flattened_mut(), K)
    }
}

/// Test aid: panics unless `apply` from `n_in` rows to `n_out` on `k` columns gives each column
/// the bits it gets alone. The columns span 2⁻⁶⁰…2⁶⁰ in magnitude; one is zero.
pub fn assert_columns_alone<E: Debug>(
    k: usize,
    n_in: usize,
    n_out: usize,
    scratch: StackReq,
    apply: impl Fn(Lanes, LanesMut, &mut MemStack) -> Result<(), E>,
) {
    let value = |c: usize, i: usize| match c {
        1 => 0.0,
        _ => {
            let mut z = ((c * 1_000_003 + i) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let unit = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
            unit * 2f64.powi(((c as i32 * 37) % 121) - 60)
        }
    };
    let x: Vec<f64> = (0..n_in * k).map(|at| value(at % k, at / k)).collect();
    let (mut block, mut alone) = (vec![f64::NAN; n_out * k], vec![f64::NAN; n_out * k]);
    let mut buffer = MemBuffer::new(scratch);
    let stack = MemStack::new(&mut buffer);
    let (x, block_out) = (Lanes::new(&x, k), LanesMut::new(&mut block, k));
    apply(x, block_out, stack).expect("block apply");
    let alone_out = LanesMut::new(&mut alone, k);
    x.by_column(alone_out, stack, |x, y, s| apply(x.into(), y.into(), s))
        .expect("apply");
    for (at, (b, a)) in block.iter().zip(&alone).enumerate() {
        assert!(
            a.to_bits() == b.to_bits(),
            "k = {k}, column {}, entry {}: block {b:e} vs alone {a:e}",
            at % k,
            at / k
        );
    }
}

#[cfg(test)]
mod tests {
    use super::even_widths;

    #[test]
    fn blocks_are_as_even_as_the_count_allows() {
        let widths = |n: usize, width: usize| even_widths(n, width).collect::<Vec<_>>();
        assert!(widths(0, 8).is_empty());
        assert_eq!(widths(8, 8), [8]);
        assert_eq!(widths(9, 8), [5, 4]);
        assert_eq!(widths(13, 8), [7, 6]);
        assert_eq!(widths(17, 8), [6, 6, 5]);
        assert_eq!(widths(3, 2), [2, 1]);
    }
}
