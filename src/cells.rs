//! Frequency axes cut into cells of equal width in `x = b log10(f)`.
//!
//! Both fast methods expand something smooth in `x` as a polynomial inside each
//! cell. The polynomial does not have to be in `x`: any coordinate that varies
//! smoothly across the cell will do. Inside a narrow cell the frequency itself
//! does, so no sample needs a logarithm. `x` as a function of that coordinate
//! is the same in every cell, because cell edges grow geometrically.

use crate::simd::{multiversion, Isa, Simd};
use crate::tables::{CELL_NODES, CHEBYSHEV_TO_POWERS, MOMENTS, NODES_TO_CHEBYSHEV};

/// Consecutive values that share a cell. Empty cells have no run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub cell: usize,
    pub start: usize,
    pub end: usize,
}

/// Widths of a cell, as a log frequency ratio, for which the frequency is the
/// polynomial coordinate. Other cells use `x` instead: wider ones, which take a
/// very low bandwidth, bend the logarithm too much, and in narrower ones the
/// frequencies share so many digits that their place in the cell is lost.
const LINEAR_WIDTHS: std::ops::RangeInclusive<f64> = 1e-4..=0.2;
/// Frequencies between which a cell's width and its inverse stay finite.
const LINEAR_FREQUENCIES: std::ops::Range<f64> = 1e-280..1e280;
/// Longest axis, as a log frequency ratio, whose ratio is a finite number.
const LONGEST_LINEAR_AXIS: f64 = 600.0;

/// `ln(f / reference)`, accurate for close frequencies and finite for distant
/// ones.
pub fn log_ratio(f: f64, reference: f64) -> f64 {
    let ratio = f / reference;
    if (0.5..=2.0).contains(&ratio) {
        // The difference of two values this close is exact.
        ((f - reference) / reference).ln_1p()
    } else if ratio.is_normal() {
        ratio.ln()
    } else {
        f.ln() - reference.ln()
    }
}

/// `freq_in` and `freq_out` sorted into common cells.
pub struct Cells {
    edges: Vec<f64>,
    /// `x` in cells instead of the frequency, outside [`LINEAR_WIDTHS`] and for
    /// extreme frequencies. The second vector is empty when the outputs are the
    /// inputs.
    coordinates: Option<[Vec<f64>; 2]>,
    same: bool,
    /// Log frequency ratio across one cell.
    width: f64,
    runs_in: Vec<Run>,
    runs_out: Vec<Run>,
}

/// One frequency axis in its cells.
#[derive(Clone, Copy)]
pub struct Axis<'a> {
    /// The polynomial coordinate of every value, before scaling to a cell.
    pub x: &'a [f64],
    pub runs: &'a [Run],
    pub edges: &'a [f64],
}

impl<'a> Axis<'a> {
    /// The runs `from..to` of this axis.
    pub fn slice(self, from: usize, to: usize) -> Axis<'a> {
        Axis {
            runs: &self.runs[from..to],
            ..self
        }
    }

    /// Panics unless every run lies inside `values` values and `cells` cells.
    /// Runs ascend, so the last one decides. Kernels call this before they
    /// index without bounds checks.
    pub fn check(&self, values: usize, cells: usize) {
        if let Some(last) = self.runs.last() {
            assert!(last.end <= values && last.end <= self.x.len());
            assert!(last.cell < cells && last.cell + 1 < self.edges.len());
        }
    }

    /// Middle of a run's cell and the scale that maps the cell to `[-1, 1]`.
    /// The run has to have passed [`Axis::check`].
    #[inline(always)]
    pub unsafe fn frame(&self, run: &Run) -> (f64, f64) {
        let low = *self.edges.get_unchecked(run.cell);
        let high = *self.edges.get_unchecked(run.cell + 1);
        (0.5 * (low + high), 2.0 / (high - low))
    }
}

/// How many cells of width `step` in `x` the two axes span.
pub fn cell_count(freq_in: &[f64], freq_out: &[f64], bandwidth: f64, step: f64) -> f64 {
    let (low, high) = ends(freq_in, freq_out);
    (log_ratio(high, low) / cell_width(bandwidth, step)).floor() + 1.0
}

/// Lowest and highest frequency of two axes.
pub fn ends(freq_in: &[f64], freq_out: &[f64]) -> (f64, f64) {
    (
        freq_in[0].min(freq_out[0]),
        freq_in[freq_in.len() - 1].max(freq_out[freq_out.len() - 1]),
    )
}

/// Log frequency ratio across a cell of width `step` in `x`.
fn cell_width(bandwidth: f64, step: f64) -> f64 {
    step * std::f64::consts::LN_10 / bandwidth
}

/// `first * exp(i * width)` for `i < count`, with few calls to `exp`.
fn geometric(first: f64, width: f64, count: usize) -> Vec<f64> {
    const SPAN: usize = 32;
    let fine: [f64; SPAN] = core::array::from_fn(|i| (i as f64 * width).exp());
    let mut values = Vec::with_capacity(count + SPAN);
    for start in (0..count).step_by(SPAN) {
        let coarse = first * (start as f64 * width).exp();
        values.extend(fine.iter().map(|f| coarse * f));
    }
    values.truncate(count);
    values
}

impl Cells {
    /// `count` is [`cell_count`] for the same arguments. `same` says that
    /// `freq_out` equals `freq_in`.
    pub fn new(
        isa: Isa,
        freq_in: &[f64],
        freq_out: &[f64],
        bandwidth: f64,
        step: f64,
        count: usize,
        same: bool,
    ) -> Self {
        let (low, high) = ends(freq_in, freq_out);
        let width = cell_width(bandwidth, step);
        let linear = LINEAR_WIDTHS.contains(&width)
            && LINEAR_FREQUENCIES.contains(&low)
            && LINEAR_FREQUENCIES.contains(&high)
            && log_ratio(high, low) < LONGEST_LINEAR_AXIS;
        let position = |f: &f64| log_ratio(*f, low) / width;
        let mut cells = Cells {
            edges: if linear {
                geometric(low, width, count + 1)
            } else {
                (0..=count).map(|i| i as f64).collect()
            },
            coordinates: (!linear).then(|| {
                let x_out = if same { &[] } else { freq_out };
                [
                    freq_in.iter().map(position).collect(),
                    x_out.iter().map(position).collect(),
                ]
            }),
            same,
            width,
            runs_in: Vec::new(),
            runs_out: Vec::new(),
        };
        let mut runs = Vec::new();
        find_runs(isa, cells.x_in(freq_in), &cells.edges, &mut runs);
        cells.runs_in = runs;
        if !same {
            let mut runs = Vec::new();
            find_runs(isa, cells.x_out(freq_out), &cells.edges, &mut runs);
            cells.runs_out = runs;
        }
        cells
    }

    fn x_in<'a>(&'a self, freq_in: &'a [f64]) -> &'a [f64] {
        self.coordinates.as_ref().map_or(freq_in, |x| &x[0])
    }

    fn x_out<'a>(&'a self, freq_out: &'a [f64]) -> &'a [f64] {
        match &self.coordinates {
            None => freq_out,
            Some(x) if self.same => &x[0],
            Some(x) => &x[1],
        }
    }

    pub fn count(&self) -> usize {
        self.edges.len() - 1
    }

    pub fn input<'a>(&'a self, freq_in: &'a [f64]) -> Axis<'a> {
        Axis {
            x: self.x_in(freq_in),
            runs: &self.runs_in,
            edges: &self.edges,
        }
    }

    pub fn output<'a>(&'a self, freq_out: &'a [f64]) -> Axis<'a> {
        Axis {
            x: self.x_out(freq_out),
            runs: if self.same {
                &self.runs_in
            } else {
                &self.runs_out
            },
            edges: &self.edges,
        }
    }

    /// Polynomials in the cell coordinate `v` that match functions of `x`.
    ///
    /// `values(u)` evaluates them at `x = middle + u * step / 2`, `u` in
    /// `[-1, 1]`. Row `p` of the result holds the coefficients of `v^p`, up to
    /// degree `TERMS - 1`.
    pub fn polynomials<const F: usize, const TERMS: usize>(
        &self,
        values: impl Fn(f64) -> [f64; F],
    ) -> [[f64; F]; TERMS] {
        let growth = self.width.exp_m1();
        // Values at the Chebyshev nodes, then Chebyshev coefficients, then
        // powers: each step is well conditioned.
        let mut chebyshev = [[0.0; F]; TERMS];
        for (i, &v) in CELL_NODES.iter().enumerate() {
            let u = if self.coordinates.is_none() {
                2.0 * (growth * 0.5 * (1.0 + v)).ln_1p() / self.width - 1.0
            } else {
                v
            };
            let row = values(u);
            for (target, transform) in chebyshev.iter_mut().zip(&NODES_TO_CHEBYSHEV) {
                for (c, value) in target.iter_mut().zip(row) {
                    *c += transform[i] * value;
                }
            }
        }
        let mut powers = [[0.0; F]; TERMS];
        for (row, conversion) in chebyshev.iter().zip(&CHEBYSHEV_TO_POWERS) {
            for (target, factor) in powers.iter_mut().zip(conversion) {
                for (c, value) in target.iter_mut().zip(row) {
                    *c += factor * value;
                }
            }
        }
        const { assert!(TERMS <= MOMENTS) };
        powers
    }
}

multiversion! {
    fn find_runs = find_runs_body(x: &[f64], edges: &[f64], runs: &mut Vec<Run>);
}

/// Groups ascending `x` by cell: cell `i` covers `edges[i]..edges[i + 1]`.
/// Rounding can put the first or last value just outside the edges; they join
/// the first and last cell.
#[inline(always)]
unsafe fn find_runs_body<S: Simd>(x: &[f64], edges: &[f64], runs: &mut Vec<Run>) {
    let n = x.len();
    let last = edges.len() - 2;
    runs.reserve(n.min(edges.len()));
    let mut cell = 0;
    let mut j = 0;
    while j < n {
        while cell < last && x[j] >= edges[cell + 1] {
            cell += 1;
        }
        let start = j;
        if cell == last {
            j = n;
        } else {
            let bound = edges[cell + 1];
            let bounds = S::splat(bound);
            loop {
                if j + S::N > n {
                    while j < n && x[j] < bound {
                        j += 1;
                    }
                    break;
                }
                // Advancing by a constant while the whole vector is below
                // lets the next load start before this comparison is done.
                let count = S::count_below(S::load(x.as_ptr().add(j)), bounds);
                if count < S::N {
                    j += count;
                    break;
                }
                j += S::N;
            }
        }
        // Ascending values always get here with `j > start`. Another thread that
        // writes to the array meanwhile must not make this loop forever.
        j = j.max(start + 1);
        runs.push(Run {
            cell,
            start,
            end: j,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_cover_every_value_once_and_stay_in_their_cells() {
        // A jump that leaves cells empty, cells with many values, single ones.
        let mut x: Vec<f64> = (0..100).map(|i| i as f64 * 0.013).collect();
        x.extend([7.0, 7.5, 9.0, 9.999]);
        let edges: Vec<f64> = (0..=10).map(f64::from).collect();
        for isa in Isa::all() {
            let mut runs = Vec::new();
            find_runs(isa, &x, &edges, &mut runs);
            let mut next = 0;
            for run in &runs {
                assert_eq!(run.start, next);
                assert!(run.end > run.start);
                for &value in &x[run.start..run.end] {
                    assert!(edges[run.cell] <= value && value < edges[run.cell + 1]);
                }
                next = run.end;
            }
            assert_eq!(next, x.len());
            assert_eq!(runs.len(), 4);
        }
    }

    #[test]
    fn values_outside_the_edges_join_the_end_cells() {
        for isa in Isa::all() {
            let mut runs = Vec::new();
            find_runs(
                isa,
                &[-1e-9, 0.5, 2.5, 3.0 + 1e-9],
                &[0.0, 1.0, 2.0, 3.0],
                &mut runs,
            );
            let found: Vec<_> = runs.iter().map(|r| (r.cell, r.start, r.end)).collect();
            assert_eq!(found, [(0, 0, 2), (2, 2, 4)]);
        }
    }

    #[test]
    fn polynomials_follow_functions_of_x() {
        // 2.6 gives a width near the linear limit, 1.0 one beyond it.
        for bandwidth in [40.0, 2.6, 1.0] {
            let (step, freq) = (0.2, [1.0, 2.0]);
            let count = cell_count(&freq, &freq, bandwidth, step) as usize;
            let isa = Isa::detect();
            let cells = Cells::new(isa, &freq, &freq, bandwidth, step, count, true);
            let rows = cells.polynomials::<1, MOMENTS>(|u| [(3.0 * u).cos()]);
            let edges = [cells.edges[0], cells.edges[1]];
            for i in 0..=20 {
                let v = f64::from(i) / 10.0 - 1.0;
                let value = 0.5 * (edges[0] + edges[1]) + 0.5 * v * (edges[1] - edges[0]);
                let position = if cells.coordinates.is_some() {
                    value
                } else {
                    (value / edges[0]).ln() / cells.width
                };
                let expected = (3.0 * (2.0 * position - 1.0)).cos();
                let found = rows.iter().rev().fold(0.0, |acc, row| acc * v + row[0]);
                // Degree 11 against a cosine that turns by 3 on each side.
                assert!((found - expected).abs() < 1e-6, "{bandwidth} {v}");
            }
        }
    }
}
