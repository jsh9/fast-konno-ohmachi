//! Band-limited gridding: exact smoothing in time linear in the number of
//! samples and outputs.
//!
//! With `x = b log10(f)`, smoothing is a sum of `w(x - y)` over samples, where
//! `w(x) = (sin(x) / x)^4`. That window is band-limited: its Fourier transform
//! is a cubic B-spline that vanishes beyond wavenumber 4. A band-limited sum
//! does not need every (sample, output) pair. It can go through a uniform grid
//! in `x`, as in a nonuniform FFT:
//!
//! 1. **Scatter.** Spread each sample over the [`STENCIL`] nearest grid nodes
//!    with a Kaiser-Bessel function.
//! 2. **Convolve** the grid with `K`, which is `w` with the two spreading steps
//!    divided out.
//! 3. **Gather.** Read each output from its [`STENCIL`] nearest nodes.
//!
//! The grid step is pi/8, twice as fine as the band limit needs, and the
//! stencil is 16 nodes wide. The kernel this produces differs from `w` by less
//! than 1e-15, which is below float64 rounding. That difference decays with
//! distance as fast as `w` does, so a loud part of the spectrum does not disturb
//! a quiet one far from it.
//!
//! Two things make it fast. Samples in the same grid cell share their stencil,
//! and the spreading function is a polynomial of degree 11 inside a cell, so a
//! cell only needs the sums of `signal * v^p` over its samples. And because the
//! polynomial can be written in any coordinate that is smooth across the cell,
//! `v` is the frequency itself, shifted and scaled. No sample needs a
//! logarithm, a sine or a square root.

// Kernels index several arrays with one counter, by constant bounds that the
// compiler unrolls.
#![allow(clippy::needless_range_loop)]

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

use crate::cells::{Axis, Cells, Run};
use crate::far::FarField;
use crate::parallel::{for_each, split_lengths};
use crate::simd::{multiversion, Isa, Simd};
use crate::tables::{KERNEL, KERNEL_FAR, KERNEL_NEAR, KERNEL_PERIOD, MOMENTS, SPREAD, STENCIL};

/// Grids of up to this many nodes are convolved directly, and longer ones with
/// the help of an FFT.
const DIRECT_NODES: usize = 200;
/// Nodes on each side that are still convolved directly when an FFT does the
/// rest. `K` is at most 2e-5 beyond them, so the rounding error of the FFT stays
/// near 1e-21 of the largest grid value instead of 1e-16.
pub const NEAR_REACH: usize = 32;
/// Zeros after the grid and around the near kernel, so vector loops can run
/// past the last node.
const PADDING: usize = 16;

/// `K(l)`: the grid kernel at a distance of `l` steps.
pub fn kernel_at(l: usize) -> f64 {
    if l < KERNEL_NEAR {
        return KERNEL[l];
    }
    let inverse = 1.0 / l as f64;
    let series = KERNEL_FAR[l % KERNEL_PERIOD]
        .iter()
        .rev()
        .fold(0.0, |acc, &c| acc * inverse + c);
    let square = inverse * inverse;
    series * (square * square)
}

/// `K(l)` for `-reach..=reach`, zero beyond `cut`.
fn centered_kernel(reach: usize, cut: usize) -> Vec<f64> {
    (0..=2 * reach)
        .map(|k| k.abs_diff(reach))
        .map(|l| if l < cut { kernel_at(l) } else { 0.0 })
        .collect()
}

/// The whole kernel, for grids small enough to convolve directly.
fn full_kernel() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| centered_kernel(DIRECT_NODES + PADDING, usize::MAX))
}

/// The kernel within `NEAR_REACH`; the far field covers the rest.
fn near_kernel() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| centered_kernel(NEAR_REACH + PADDING, NEAR_REACH))
}

/// The spreading functions of the 16 nodes a cell touches, as polynomials in
/// the cell's coordinate `v` in `[-1, 1]`.
struct Stencil {
    /// `by_power[p][m]`: coefficient of `v^p` for node `m`.
    by_power: [[f64; STENCIL]; MOMENTS],
    /// `by_node[m][p]`: the same, padded with zeros.
    by_node: [[f64; STENCIL]; STENCIL],
}

impl Stencil {
    fn new(cells: &Cells) -> Self {
        let by_power = cells.polynomials::<STENCIL, MOMENTS>(|u| {
            let mut values = [0.0; STENCIL];
            for (m, row) in SPREAD.iter().enumerate() {
                values[m] = row.iter().rev().fold(0.0, |acc, &c| acc * u + c);
                values[STENCIL - 1 - m] = row.iter().rev().fold(0.0, |acc, &c| acc * -u + c);
            }
            values
        });
        let mut by_node = [[0.0; STENCIL]; STENCIL];
        for (p, row) in by_power.iter().enumerate() {
            for (m, &c) in row.iter().enumerate() {
                by_node[m][p] = c;
            }
        }
        Stencil { by_power, by_node }
    }
}

/// Samples per task when scattering or gathering on several threads.
const GRAIN: usize = 1 << 16;

/// Ranges of runs that hold about `grain` values each.
fn tasks(runs: &[Run], grain: usize) -> Vec<(usize, usize)> {
    let mut tasks = Vec::new();
    let mut from = 0;
    for (i, run) in runs.iter().enumerate() {
        if i + 1 == runs.len() || run.end - runs[from].start >= grain {
            tasks.push((from, i + 1));
            from = i + 1;
        }
    }
    tasks
}

/// The grid between one pair of frequency axes.
pub struct Grid {
    cells: Cells,
    stencil: Box<Stencil>,
    /// Ranges of grid nodes that the outputs read.
    rows: Vec<(usize, usize)>,
    /// What is convolved directly: the kernel within `reach` nodes.
    kernel: Cow<'static, [f64]>,
    reach: usize,
    far: Option<Arc<FarField>>,
    /// Values per task.
    grain: usize,
    isa: Isa,
}

/// The nodes that `runs` read, as ranges that do not touch.
fn rows(runs: &[Run]) -> Vec<(usize, usize)> {
    let mut rows: Vec<(usize, usize)> = Vec::new();
    for run in runs {
        match rows.last_mut() {
            Some(last) if run.cell <= last.1 => last.1 = run.cell + STENCIL,
            _ => rows.push((run.cell, run.cell + STENCIL)),
        }
    }
    rows
}

impl Grid {
    /// `cells` has steps of [`crate::tables::STEP`]. Without `fft`, the time per
    /// node that an output reads grows with the length of the grid, but the
    /// smallest sums of weights stay accurate.
    pub fn new(isa: Isa, cells: Cells, fft: bool) -> Self {
        let nodes = cells.count() + STENCIL - 1;
        let long = nodes > DIRECT_NODES;
        let (kernel, reach) = match (long, fft) {
            (false, _) => (Cow::Borrowed(full_kernel()), usize::MAX),
            (true, true) => (Cow::Borrowed(near_kernel()), NEAR_REACH),
            (true, false) => (
                Cow::Owned(centered_kernel(nodes + PADDING, usize::MAX)),
                usize::MAX,
            ),
        };
        Grid {
            stencil: Box::new(Stencil::new(&cells)),
            rows: rows(cells.output(&[]).runs),
            kernel,
            reach,
            far: (long && fft).then(|| FarField::new(nodes)),
            // Every task scatters to a grid of its own. Together they must not
            // take more memory than the samples do.
            grain: GRAIN.max(nodes),
            isa,
            cells,
        }
    }

    /// Whether an FFT does part of the convolution.
    pub fn uses_fft(&self) -> bool {
        self.far.is_some()
    }

    /// Weighted mean of `signal` at every output, into `out`. Returns the
    /// smallest sum of weights, and the nodes that [`Grid::read_weights`] takes.
    pub fn smooth(
        &self,
        freq_in: &[f64],
        freq_out: &[f64],
        signal: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> (f64, Vec<f64>) {
        let [total, weight] = self.nodes(scatter_weighted, freq_in, [signal], workers);
        let least = Mutex::new(f64::INFINITY);
        self.gather(freq_out, out, workers, |axis, piece| {
            let found = gather_ratio(self.isa, axis, &self.stencil, [&total, &weight], piece);
            let mut least = least.lock().expect("smallest weight");
            *least = least.min(found);
        });
        (least.into_inner().expect("smallest weight"), weight)
    }

    /// Calls `read` for pieces of the output axis with their part of `out`.
    fn gather(
        &self,
        freq_out: &[f64],
        out: &mut [f64],
        workers: usize,
        read: impl Fn(Axis<'_>, &mut [f64]) + Sync,
    ) {
        let output = self.cells.output(freq_out);
        let ranges = tasks(output.runs, self.grain);
        let lengths = ranges
            .iter()
            .map(|&(a, b)| output.runs[b - 1].end - output.runs[a].start);
        let pieces = split_lengths(out, lengths);
        for_each(
            workers,
            ranges.into_iter().zip(pieces).collect(),
            |((from, to), piece)| read(output.slice(from, to), piece),
        );
    }

    /// The sum of weights at every output.
    pub fn weights(&self, freq_in: &[f64], freq_out: &[f64]) -> Vec<f64> {
        let [weight] = self.nodes(scatter_ones, freq_in, [], 1);
        self.read_weights(&weight, freq_out)
    }

    /// The sum of weights at every output, from the nodes that hold them.
    pub fn read_weights(&self, weight: &[f64], freq_out: &[f64]) -> Vec<f64> {
        let mut sums = vec![0.0; freq_out.len()];
        let ones = vec![1.0; freq_out.len()];
        let output = self.cells.output(freq_out);
        gather_scaled_1(
            self.isa,
            output,
            &self.stencil,
            [weight],
            &ones,
            [&mut sums],
        );
        sums
    }

    /// Window sums of one signal times `factor`, one factor per output.
    pub fn apply(
        &self,
        freq_in: &[f64],
        freq_out: &[f64],
        factor: &[f64],
        signal: &[f64],
        out: &mut [f64],
        workers: usize,
    ) {
        let [total] = self.nodes(scatter_1, freq_in, [signal], workers);
        self.gather(freq_out, out, workers, |axis, piece| {
            gather_scaled_1(self.isa, axis, &self.stencil, [&total], factor, [piece]);
        });
    }

    /// [`Grid::apply`] on two signals at once, with the same results.
    pub fn apply_pair(
        &self,
        freq_in: &[f64],
        freq_out: &[f64],
        factor: &[f64],
        signals: [&[f64]; 2],
        out: [&mut [f64]; 2],
    ) {
        let [a, b] = self.nodes(scatter_2, freq_in, signals, 1);
        let output = self.cells.output(freq_out);
        gather_scaled_2(self.isa, output, &self.stencil, [&a, &b], factor, out);
    }

    /// Scatters and convolves: the grids the outputs read from.
    fn nodes<const Q: usize, const R: usize>(
        &self,
        scatter: Scatter<Q, R>,
        freq_in: &[f64],
        signals: [&[f64]; Q],
        workers: usize,
    ) -> [Vec<f64>; R] {
        let width = self.cells.count() + STENCIL - 1 + PADDING;
        let input = self.cells.input(freq_in);
        let ranges = tasks(input.runs, self.grain);
        let mut parts: Vec<[Vec<f64>; R]> = ranges
            .iter()
            .map(|_| core::array::from_fn(|_| vec![0.0; width]))
            .collect();
        for_each(
            workers,
            ranges.into_iter().zip(&mut parts).collect(),
            |((from, to), grids)| {
                let grids = grids.each_mut().map(|g| &mut g[..]);
                scatter(
                    self.isa,
                    input.slice(from, to),
                    &self.stencil,
                    signals,
                    grids,
                );
            },
        );
        let mut parts = parts.into_iter();
        let mut sources = parts.next().expect("an axis has at least one run");
        for part in parts {
            for (sum, grid) in sources.iter_mut().zip(part) {
                for (a, b) in sum.iter_mut().zip(grid) {
                    *a += b;
                }
            }
        }
        sources.map(|source| self.convolve(&source))
    }

    fn convolve(&self, source: &[f64]) -> Vec<f64> {
        let mut target = vec![0.0; source.len()];
        if let Some(far) = &self.far {
            far.apply(source, &mut target);
        }
        for &rows in &self.rows {
            let (kernel, reach) = (&self.kernel[..], self.reach);
            convolve_rows(self.isa, kernel, reach, source, &mut target, rows);
        }
        target
    }
}

type Scatter<const Q: usize, const R: usize> =
    fn(Isa, Axis<'_>, &Stencil, [&[f64]; Q], [&mut [f64]; R]);

multiversion! {
    fn scatter_ones = scatter_body::<0, 1>(
        axis: Axis<'_>, stencil: &Stencil, signals: [&[f64]; 0], grids: [&mut [f64]; 1]
    );
    fn scatter_1 = scatter_body::<1, 1>(
        axis: Axis<'_>, stencil: &Stencil, signals: [&[f64]; 1], grids: [&mut [f64]; 1]
    );
    fn scatter_weighted = scatter_body::<1, 2>(
        axis: Axis<'_>, stencil: &Stencil, signals: [&[f64]; 1], grids: [&mut [f64]; 2]
    );
    fn scatter_2 = scatter_body::<2, 2>(
        axis: Axis<'_>, stencil: &Stencil, signals: [&[f64]; 2], grids: [&mut [f64]; 2]
    );
    fn convolve_rows = convolve_body(
        kernel: &[f64], reach: usize, source: &[f64], target: &mut [f64], rows: (usize, usize)
    );
    fn gather_ratio = gather_ratio_body(
        axis: Axis<'_>, stencil: &Stencil, grids: [&[f64]; 2], out: &mut [f64]
    ) -> f64;
    fn gather_scaled_1 = gather_scaled_body::<1>(
        axis: Axis<'_>, stencil: &Stencil, grids: [&[f64]; 1], factor: &[f64], out: [&mut [f64]; 1]
    );
    fn gather_scaled_2 = gather_scaled_body::<2>(
        axis: Axis<'_>, stencil: &Stencil, grids: [&[f64]; 2], factor: &[f64], out: [&mut [f64]; 2]
    );
}

/// Adds the samples of `axis` to one grid per signal, and with `R = Q + 1` the
/// constant signal 1 to one more grid.
#[inline(always)]
unsafe fn scatter_body<S: Simd, const Q: usize, const R: usize>(
    axis: Axis<'_>,
    stencil: &Stencil,
    signals: [&[f64]; Q],
    grids: [&mut [f64]; R],
) {
    for signal in &signals {
        axis.check(signal.len(), usize::MAX);
    }
    for grid in &grids {
        axis.check(usize::MAX, grid.len() + 1 - STENCIL);
    }
    let origins = grids.map(|grid| grid.as_mut_ptr());
    let vectors = STENCIL / S::N;
    let x = axis.x.as_ptr();
    let powers = &stencil.by_power;
    let one = S::splat(1.0);
    for run in axis.runs {
        let (middle, scale) = axis.frame(run);
        let nodes = origins.map(|grid| grid.add(run.cell));
        if run.end - run.start <= S::N / 2 + 1 {
            // Few samples: evaluate the 16 stencil weights of each.
            for j in run.start..run.end {
                let v = S::splat((*x.add(j) - middle) * scale);
                let weights = stencil_weights::<S>(stencil, v);
                for (r, &node) in nodes.iter().enumerate() {
                    for (k, &weight) in weights.iter().enumerate().take(vectors) {
                        let at = node.add(k * S::N);
                        let sum = if r < Q {
                            let s = S::splat(*signals[r].as_ptr().add(j));
                            S::mul_add(weight, s, S::load(at))
                        } else {
                            S::add(weight, S::load(at))
                        };
                        S::store(at, sum);
                    }
                }
            }
            continue;
        }
        let middle = S::splat(middle);
        let scale = S::splat(scale);
        let mut sums = [[S::zero(); MOMENTS]; R];
        let mut j = run.start;
        while j + S::N <= run.end {
            let v = S::mul(S::sub(S::load(x.add(j)), middle), scale);
            let mut s = [one; Q];
            for (value, signal) in s.iter_mut().zip(&signals) {
                *value = S::load(signal.as_ptr().add(j));
            }
            add_powers::<S, Q, R>(&mut sums, v, s, one);
            j += S::N;
        }
        let left = run.end - j;
        if left > 0 {
            let v = S::mul(S::sub(S::load_first(x.add(j), left), middle), scale);
            let ones = S::ones_first(left);
            let v = S::mul(v, ones);
            let mut s = [ones; Q];
            for (value, signal) in s.iter_mut().zip(&signals) {
                *value = S::load_first(signal.as_ptr().add(j), left);
            }
            add_powers::<S, Q, R>(&mut sums, v, s, ones);
        }
        for r in 0..R {
            let mut moments = [0.0; MOMENTS];
            S::sum_each(&sums[r], &mut moments);
            for k in 0..vectors {
                let at = nodes[r].add(k * S::N);
                let mut halves = [S::zero(); 2];
                for p in 0..MOMENTS {
                    let weights = S::load(powers[p].as_ptr().add(k * S::N));
                    halves[p % 2] = S::mul_add(S::splat(moments[p]), weights, halves[p % 2]);
                }
                S::store(at, S::add(S::load(at), S::add(halves[0], halves[1])));
            }
        }
    }
}

/// `sums[r][p] += s[r] * v^p`, with `s[Q] = ones` when `R = Q + 1`. In lanes
/// where `ones` is zero, `v` and `s` are zero.
#[inline(always)]
unsafe fn add_powers<S: Simd, const Q: usize, const R: usize>(
    sums: &mut [[S::V; MOMENTS]; R],
    v: S::V,
    s: [S::V; Q],
    ones: S::V,
) {
    for r in 0..R {
        sums[r][0] = S::add(sums[r][0], if r < Q { s[r] } else { ones });
    }
    // Odd and even powers in two chains, each stepping by v^2.
    let v2 = S::mul(v, v);
    let mut odd = v;
    let mut even = v2;
    let mut p = 1;
    while p < MOMENTS {
        for r in 0..R {
            sums[r][p] = add_term::<S, Q>(sums[r][p], odd, &s, r);
        }
        if p + 1 < MOMENTS {
            for r in 0..R {
                sums[r][p + 1] = add_term::<S, Q>(sums[r][p + 1], even, &s, r);
            }
            odd = S::mul(odd, v2);
            if p + 3 < MOMENTS {
                even = S::mul(even, v2);
            }
        }
        p += 2;
    }
}

#[inline(always)]
unsafe fn add_term<S: Simd, const Q: usize>(
    sum: S::V,
    power: S::V,
    s: &[S::V; Q],
    r: usize,
) -> S::V {
    if r < Q {
        S::mul_add(power, s[r], sum)
    } else {
        S::add(sum, power)
    }
}

/// `target[m] += sum over n of kernel(n - m) * source[n]` for `m` in `rows`,
/// over `|n - m| <= reach` at least. `kernel` is centered, and either covers
/// every distance the padded grid has or is zero from `reach` on.
#[inline(always)]
unsafe fn convolve_body<S: Simd>(
    kernel: &[f64],
    reach: usize,
    source: &[f64],
    target: &mut [f64],
    rows: (usize, usize),
) {
    // Rows computed together, so that their sums do not wait on each other.
    const BLOCK: usize = 8;
    let center = kernel.len() / 2;
    let nodes = source.len() - PADDING;
    assert!(rows.1 <= target.len());
    let mut m = rows.0;
    while m < rows.1 {
        let count = BLOCK.min(rows.1 - m);
        let from = m.saturating_sub(reach);
        let to = nodes.min(m.saturating_add(reach).saturating_add(BLOCK));
        let steps = (to - from).div_ceil(S::N);
        assert!(center + from >= m + BLOCK - 1);
        assert!(center + from + steps * S::N <= kernel.len() + m);
        assert!(from + steps * S::N <= source.len());
        let k0 = kernel.as_ptr().add(center + from - m);
        let mut sums = [S::zero(); BLOCK];
        for step in 0..steps {
            let at = step * S::N;
            let g = S::load(source.as_ptr().add(from + at));
            for (row, sum) in sums.iter_mut().enumerate() {
                *sum = S::mul_add(S::load(k0.add(at).sub(row)), g, *sum);
            }
        }
        let mut totals = [0.0; BLOCK];
        S::sum_each(&sums, &mut totals);
        for (value, total) in target[m..m + count].iter_mut().zip(totals) {
            *value += total;
        }
        m += count;
    }
}

/// The 16 stencil weights at `v`, in `STENCIL / N` vectors.
#[inline(always)]
unsafe fn stencil_weights<S: Simd>(stencil: &Stencil, v: S::V) -> [S::V; 8] {
    let powers = &stencil.by_power;
    let mut weights = [S::zero(); 8];
    for (k, target) in weights.iter_mut().enumerate().take(STENCIL / S::N) {
        let mut weight = S::load(powers[MOMENTS - 1].as_ptr().add(k * S::N));
        for row in powers[..MOMENTS - 1].iter().rev() {
            weight = S::mul_add(weight, v, S::load(row.as_ptr().add(k * S::N)));
        }
        *target = weight;
    }
    weights
}

/// The grid nodes of one cell as the power coefficients of a polynomial in the
/// cell's coordinate.
#[inline(always)]
unsafe fn local_polynomial<S: Simd>(stencil: &Stencil, nodes: *const f64) -> [f64; STENCIL] {
    let mut halves = [[S::zero(); 8]; 2];
    let used = MOMENTS.div_ceil(S::N);
    for (m, row) in stencil.by_node.iter().enumerate() {
        let node = S::splat(*nodes.add(m));
        for (k, target) in halves[m % 2].iter_mut().enumerate().take(used) {
            *target = S::mul_add(node, S::load(row.as_ptr().add(k * S::N)), *target);
        }
    }
    let mut coefficients = [0.0; STENCIL];
    for k in 0..used {
        let row = S::add(halves[0][k], halves[1][k]);
        S::store(coefficients.as_mut_ptr().add(k * S::N), row);
    }
    coefficients
}

/// Two interleaved Horner chains, so half as many steps wait on each other.
#[inline(always)]
unsafe fn polynomial<S: Simd>(c: &[f64; STENCIL], v: S::V, v2: S::V) -> S::V {
    let mut even = S::splat(c[MOMENTS - 2]);
    let mut odd = S::splat(c[MOMENTS - 1]);
    let mut p = MOMENTS - 2;
    while p > 0 {
        p -= 2;
        even = S::mul_add(even, v2, S::splat(c[p]));
        odd = S::mul_add(odd, v2, S::splat(c[p + 1]));
    }
    S::mul_add(odd, v, even)
}

/// Dot product of the stencil weights with the 16 nodes from `node` on.
#[inline(always)]
unsafe fn weigh<S: Simd>(weights: &[S::V; 8], node: *const f64) -> f64 {
    let mut sum = S::mul(weights[0], S::load(node));
    for (k, w) in weights.iter().enumerate().take(STENCIL / S::N).skip(1) {
        sum = S::mul_add(*w, S::load(node.add(k * S::N)), sum);
    }
    S::sum(sum)
}

/// Runs this short read each output from the 16 nodes; longer ones first turn
/// the nodes into a polynomial.
#[inline(always)]
fn is_short<S: Simd>(run: &Run) -> bool {
    run.end - run.start <= S::N / 4
}

/// `out[j - start] = total / weight` at every output `j` of `axis`, which
/// starts at `start`. Returns the smallest weight.
#[inline(always)]
unsafe fn gather_ratio_body<S: Simd>(
    axis: Axis<'_>,
    stencil: &Stencil,
    grids: [&[f64]; 2],
    out: &mut [f64],
) -> f64 {
    let start = axis.runs[0].start;
    axis.check(
        start + out.len(),
        grids[0].len().min(grids[1].len()) + 1 - STENCIL,
    );
    let x = axis.x.as_ptr();
    let out = out.as_mut_ptr().wrapping_sub(start);
    let mut least = S::splat(f64::INFINITY);
    for run in axis.runs {
        let (middle, scale) = axis.frame(run);
        let nodes = [
            grids[0].as_ptr().add(run.cell),
            grids[1].as_ptr().add(run.cell),
        ];
        if is_short::<S>(run) {
            for j in run.start..run.end {
                let v = S::splat((*x.add(j) - middle) * scale);
                let weights = stencil_weights::<S>(stencil, v);
                let weight = weigh::<S>(&weights, nodes[1]);
                least = S::min(least, S::splat(weight));
                *out.wrapping_add(j) = weigh::<S>(&weights, nodes[0]) / weight;
            }
            continue;
        }
        let middle = S::splat(middle);
        let scale = S::splat(scale);
        let totals = local_polynomial::<S>(stencil, nodes[0]);
        let weights = local_polynomial::<S>(stencil, nodes[1]);
        let mut j = run.start;
        while j + S::N <= run.end {
            let v = S::mul(S::sub(S::load(x.add(j)), middle), scale);
            let v2 = S::mul(v, v);
            let weight = polynomial::<S>(&weights, v, v2);
            least = S::min(least, weight);
            let total = polynomial::<S>(&totals, v, v2);
            S::store(out.wrapping_add(j), S::div(total, weight));
            j += S::N;
        }
        let left = run.end - j;
        if left > 0 {
            let v = S::mul(S::sub(S::load_first(x.add(j), left), middle), scale);
            let v2 = S::mul(v, v);
            let weight = polynomial::<S>(&weights, v, v2);
            // Unused lanes hold no output, so they must not count as smallest.
            let used = S::where_zero(S::ones_first(left), S::splat(f64::INFINITY), weight);
            least = S::min(least, used);
            let total = polynomial::<S>(&totals, v, v2);
            S::store_first(out.wrapping_add(j), S::div(total, weight), left);
        }
    }
    let mut lanes = [f64::INFINITY; 8];
    S::store(lanes.as_mut_ptr(), least);
    lanes.iter().fold(f64::INFINITY, |a, &b| a.min(b))
}

/// `out[r][j - start] = total * factor[j]` for the total each grid holds at every
/// output `j` of `axis`, which starts at `start`.
#[inline(always)]
unsafe fn gather_scaled_body<S: Simd, const R: usize>(
    axis: Axis<'_>,
    stencil: &Stencil,
    grids: [&[f64]; R],
    factor: &[f64],
    out: [&mut [f64]; R],
) {
    let start = axis.runs[0].start;
    for (grid, out) in grids.iter().zip(&out) {
        axis.check(
            (start + out.len()).min(factor.len()),
            grid.len() + 1 - STENCIL,
        );
    }
    let x = axis.x.as_ptr();
    let factor = factor.as_ptr();
    let out = out.map(|out| out.as_mut_ptr().wrapping_sub(start));
    for run in axis.runs {
        let (middle, scale) = axis.frame(run);
        if is_short::<S>(run) {
            for j in run.start..run.end {
                let v = S::splat((*x.add(j) - middle) * scale);
                let weights = stencil_weights::<S>(stencil, v);
                for r in 0..R {
                    let total = weigh::<S>(&weights, grids[r].as_ptr().add(run.cell));
                    *out[r].wrapping_add(j) = total * *factor.add(j);
                }
            }
            continue;
        }
        let middle = S::splat(middle);
        let scale = S::splat(scale);
        let mut totals = [[0.0; STENCIL]; R];
        for r in 0..R {
            totals[r] = local_polynomial::<S>(stencil, grids[r].as_ptr().add(run.cell));
        }
        let mut j = run.start;
        while j + S::N <= run.end {
            let v = S::mul(S::sub(S::load(x.add(j)), middle), scale);
            let v2 = S::mul(v, v);
            let scaled = S::load(factor.add(j));
            for r in 0..R {
                let total = polynomial::<S>(&totals[r], v, v2);
                S::store(out[r].wrapping_add(j), S::mul(total, scaled));
            }
            j += S::N;
        }
        let left = run.end - j;
        if left > 0 {
            let v = S::mul(S::sub(S::load_first(x.add(j), left), middle), scale);
            let v2 = S::mul(v, v);
            let scaled = S::load_first(factor.add(j), left);
            for r in 0..R {
                let total = polynomial::<S>(&totals[r], v, v2);
                S::store_first(out[r].wrapping_add(j), S::mul(total, scaled), left);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::cell_count;
    use crate::tables::STEP;

    pub fn window(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            (x.sin() / x).powi(4)
        }
    }

    fn grid(isa: Isa, freq_in: &[f64], freq_out: &[f64], bandwidth: f64, fft: bool) -> Grid {
        let count = cell_count(freq_in, freq_out, bandwidth, STEP) as usize;
        let same = freq_in == freq_out;
        let cells = Cells::new(isa, freq_in, freq_out, bandwidth, STEP, count, same);
        Grid::new(isa, cells, fft)
    }

    #[test]
    fn far_series_continues_the_table() {
        // Both sides of the seam follow the envelope of sinc^4.
        for l in KERNEL_NEAR - 4..KERNEL_NEAR {
            let series = {
                let inverse = 1.0 / l as f64;
                let row = &KERNEL_FAR[l % KERNEL_PERIOD];
                row.iter().rev().fold(0.0, |acc, &c| acc * inverse + c) * inverse.powi(4)
            };
            assert!(
                (series - KERNEL[l]).abs() < 1e-13 * inverse_fourth(l),
                "{l}"
            );
        }
    }

    fn inverse_fourth(l: usize) -> f64 {
        (l as f64 * STEP).powi(-4)
    }

    /// One sample at a time, the sum of weights is the window itself.
    #[test]
    fn a_single_sample_gives_the_window() {
        // Bandwidths on both sides of the linear-cell limit, and grids on both
        // sides of the FFT limit.
        for isa in Isa::all() {
            for bandwidth in [0.7, 4.0, 5.0, 40.0, 188.5] {
                let freq_out: Vec<f64> = (0..400).map(|i| 0.01 * 1.0233f64.powi(i)).collect();
                for freq in [0.01, 0.537, 93.7] {
                    let grid = grid(isa, &[freq], &freq_out, bandwidth, true);
                    let sums = grid.weights(&[freq], &freq_out);
                    for (&f, &sum) in freq_out.iter().zip(&sums) {
                        let x = bandwidth * (f / freq).log10();
                        let tolerance = 1e-15 + 4e-16 * bandwidth;
                        let error = (sum - window(x)).abs();
                        assert!(error < tolerance, "{isa:?} b={bandwidth} f={f}: {error:e}");
                    }
                }
            }
        }
    }

    /// Without an FFT, the error shrinks with distance like the window does.
    #[test]
    fn the_whole_kernel_is_accurate_far_away() {
        for isa in Isa::all() {
            for bandwidth in [40.0, 188.5, 2000.0] {
                let freq_out: Vec<f64> = (0..400).map(|i| 1.0233f64.powi(i)).collect();
                let grid = grid(isa, &[1.0], &freq_out, bandwidth, false);
                assert!(!grid.uses_fft() && grid.cells.count() > DIRECT_NODES);
                let sums = grid.weights(&[1.0], &freq_out);
                for (&f, &sum) in freq_out.iter().zip(&sums) {
                    let x = bandwidth * f.log10();
                    // The second part is the rounding of `x` itself.
                    let tolerance = (1e-13 + 1e-15 * bandwidth) * x.max(1.0).powi(-4);
                    let error = (sum - window(x)).abs();
                    assert!(error < tolerance, "{isa:?} b={bandwidth} f={f}: {error:e}");
                }
            }
        }
    }

    #[test]
    fn threads_and_pairs_do_not_change_a_bit() {
        let n = 3 * GRAIN;
        let freq: Vec<f64> = (1..=n).map(|i| i as f64 * 1e-3).collect();
        let a: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919) % 1009) as f64).collect();
        let b: Vec<f64> = a.iter().rev().map(|v| v.sqrt()).collect();
        for isa in Isa::all() {
            let grid = grid(isa, &freq, &freq, 40.0, true);
            assert!(tasks(grid.cells.input(&freq).runs, grid.grain).len() > 1);
            let mut one = vec![0.0; n];
            let mut four = vec![0.0; n];
            let least = grid.smooth(&freq, &freq, &a, &mut one, 1);
            assert_eq!(least, grid.smooth(&freq, &freq, &a, &mut four, 4));
            assert_eq!(one, four);

            let factor = vec![0.5; n];
            let mut single = [vec![0.0; n], vec![0.0; n]];
            grid.apply(&freq, &freq, &factor, &a, &mut single[0], 1);
            grid.apply(&freq, &freq, &factor, &b, &mut single[1], 2);
            let mut pair = [vec![0.0; n], vec![0.0; n]];
            let [c, d] = &mut pair;
            grid.apply_pair(&freq, &freq, &factor, [&a, &b], [c, d]);
            assert_eq!(single, pair);
        }
    }
}
