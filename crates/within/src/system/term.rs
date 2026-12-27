//! One term's column block `D̃_t = E_t • X̃_t` of the orthogonal design, and the operations every
//! kernel reads it through.

use crate::design::{Column, Columns, TermIncidence, TermLayout};

/// Term `t`'s block `D̃_t`: row `i` holds `r(i) = [1?, u_1(i), …, u_v(i)]` in the columns of
/// level `level(i)`.
#[derive(Clone, Copy)]
pub(crate) struct TermBlock<'p> {
    incidence: TermIncidence<'p>,
    /// The layout's `n_slopes` columns, in order.
    slopes: &'p [Vec<f64>],
}

/// One channel's block of `D̃`, `n × n_levels`: row `i` holds `z_c(i)` at column `levels[i]`.
#[derive(Clone, Copy)]
pub(crate) struct ChannelBlock<'p> {
    pub(crate) n_levels: usize,
    /// The level of every row.
    pub(crate) levels: &'p [u32],
    /// `z_c`; `None` is the intercept, 1 on every row.
    pub(crate) loading: Option<&'p [f64]>,
}

// One column's arithmetic is written out: unoptimised, as the tests are built, an iterator or
// `array::map` makes several calls per row.

/// `y += a · x`.
#[inline(always)]
pub(crate) fn axpy<const K: usize>(y: &mut [f64; K], a: f64, x: &[f64; K]) {
    if K == 1 {
        y[0] += a * x[0];
        return;
    }
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// `a · x`.
#[inline(always)]
pub(crate) fn scaled<const K: usize>(a: f64, x: &[f64; K]) -> [f64; K] {
    if K == 1 {
        return [a * x[0]; K];
    }
    x.map(|x| a * x)
}

/// A row `r(i)` of a term's block: its value in each of the term's columns.
pub(crate) trait TermRow: Sync + Copy {
    /// The term's column count.
    fn width(&self) -> usize;

    /// `f(c, r_c(i))` for each column `c`, in order.
    fn row(&self, i: usize, f: impl FnMut(usize, f64));

    /// `fit = Σ_k scale(i) · v_k · r(i)`, `i = start + k`, in columns `at` of `fit`.
    #[inline(always)]
    fn moments<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        v: impl Iterator<Item = [f64; K]>,
        scale: impl Fn(usize) -> f64,
        fit: &mut [f64],
    ) {
        (0..self.width()).for_each(|c| *at.row_mut(fit, c) = [0.0; K]);
        for (k, v) in v.enumerate() {
            let i = start + k;
            let sv = scaled(scale(i), &v);
            self.row(i, |c, r| axpy(at.row_mut(fit, c), r, &sv));
        }
    }
}

/// The widest fused row.
const FUSED_WIDTH: usize = 4;

/// A row at a fused shape: `[1, z_1(i), …, z_S(i)]` with the intercept `I`, `[z_1(i), …]` without.
#[derive(Clone, Copy)]
pub(crate) struct Row<'p, const I: bool, const S: usize> {
    slopes: [&'p [f64]; S],
}

impl<const I: bool, const S: usize> TermRow for Row<'_, I, S> {
    #[inline(always)]
    fn width(&self) -> usize {
        I as usize + S
    }

    #[inline(always)]
    fn row(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        if I {
            f(0, 1.0);
        }
        for (j, z) in self.slopes.iter().enumerate() {
            f(I as usize + j, z[i]);
        }
    }

    /// The moments in registers: on the heap they cost 12%.
    #[inline(always)]
    fn moments<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        v: impl Iterator<Item = [f64; K]>,
        scale: impl Fn(usize) -> f64,
        fit: &mut [f64],
    ) {
        let mut sums = [[0.0; K]; FUSED_WIDTH];
        for (k, v) in v.enumerate() {
            let i = start + k;
            let sv = scaled(scale(i), &v);
            self.row(i, |c, r| axpy(&mut sums[c], r, &sv));
        }
        (0..self.width()).for_each(|c| *at.row_mut(fit, c) = sums[c]);
    }
}

/// Any shape, each column read through its loading.
impl TermRow for TermBlock<'_> {
    fn width(&self) -> usize {
        self.layout().n_columns()
    }

    /// `[1?, z_1(i), …]`, as [`Row`] reads it: the intercept is column 0 where present.
    #[inline(always)]
    fn row(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        let layout = self.layout();
        let intercept = layout.intercept() as usize;
        if intercept == 1 {
            f(0, 1.0);
        }
        for (j, z) in self.slopes[..layout.n_slopes()].iter().enumerate() {
            f(intercept + j, z[i]);
        }
    }
}

/// A block's rows as the type that fits its shape: `I` with the intercept, `S` slopes only, each
/// with its slope count; `Dynamic` at any other shape.
#[derive(Clone, Copy)]
pub(crate) enum Rows<'p> {
    I0(Row<'p, true, 0>),
    I1(Row<'p, true, 1>),
    I2(Row<'p, true, 2>),
    I3(Row<'p, true, 3>),
    S1(Row<'p, false, 1>),
    S2(Row<'p, false, 2>),
    S3(Row<'p, false, 3>),
    Dynamic(TermBlock<'p>),
}

impl<'p> TermBlock<'p> {
    pub(crate) fn new(incidence: TermIncidence<'p>, slopes: &'p [Vec<f64>]) -> Self {
        Self { incidence, slopes }
    }

    /// The block's shape: levels and columns.
    pub(crate) fn layout(&self) -> &'p TermLayout {
        self.incidence.layout()
    }

    /// The level of every row.
    pub(crate) fn levels(&self) -> &'p [u32] {
        self.incidence.levels()
    }

    /// Column `column`'s loading; `None` is the intercept.
    pub(crate) fn loading(&self, column: usize) -> Option<&'p [f64]> {
        match self.layout().column(column) {
            Column::Intercept => None,
            Column::Slope(j) => Some(&self.slopes[j][..]),
        }
    }

    /// Column `column`'s block, one channel of the term.
    pub(crate) fn channel(&self, column: usize) -> ChannelBlock<'p> {
        ChannelBlock {
            n_levels: self.layout().n_levels(),
            levels: self.levels(),
            loading: self.loading(column),
        }
    }

    /// The block's row as a `Row<I, S>`, the block's own shape.
    fn row<const I: bool, const S: usize>(&self) -> Row<'p, I, S> {
        debug_assert!(I as usize + S <= FUSED_WIDTH);
        Row {
            slopes: std::array::from_fn(|j| &self.slopes[j][..]),
        }
    }

    /// The block's rows as the type that fits its shape: a [`Row`] where fused, else the block.
    pub(crate) fn rows(&self) -> Rows<'p> {
        match (self.layout().intercept(), self.layout().n_slopes()) {
            (true, 0) => Rows::I0(self.row()),
            (true, 1) => Rows::I1(self.row()),
            (true, 2) => Rows::I2(self.row()),
            (true, 3) => Rows::I3(self.row()),
            (false, 1) => Rows::S1(self.row()),
            (false, 2) => Rows::S2(self.row()),
            (false, 3) => Rows::S3(self.row()),
            _ => Rows::Dynamic(*self),
        }
    }
}
