//! The cut window in time linear in the number of samples and outputs.
//!
//! `method="truncated"` keeps samples with `|x_j - y| <= 3`, where `x = b
//! log10(f)`. On that range the window is a sum of a few cosines with positive
//! weights,
//!
//! ```text
//! (sin(x) / x)^4 = sum over q of a_q cos(k_q x),    |x| <= 3,
//! ```
//!
//! to within 6e-13, by Gauss quadrature of its Fourier integral. A cosine of a
//! difference separates into sample and output factors, so every output only
//! needs the sums of `signal * cos(k_q x)` and `signal * sin(k_q x)` over the
//! samples in its window. The windows slide along the sorted samples. Outputs
//! are taken in groups that share a split sample inside all of their windows: a
//! sweep down from the split collects the lower parts, a sweep up the upper
//! parts. Samples are only ever added, never subtracted, so a sample outside a
//! window leaves no rounding error behind in it.
//!
//! `cos(k_q x)` and `sin(k_q x)` are polynomials in the frequency inside narrow
//! cells, as in `grid`, so no sample needs a logarithm or a sine either.

// Kernels index several arrays with one counter, by constant bounds that the
// compiler unrolls.
#![allow(clippy::needless_range_loop)]

use std::cell::Cell;

use crate::cells::{ends, log_ratio, Axis, Cells};
use crate::kernel::divisor;
use crate::parallel::{for_each, split_lengths};
use crate::simd::{multiversion, Isa, Simd};
use crate::tables::{COSINES, COSINE_FREQ, COSINE_WEIGHT};

/// Cell width in `x`. The phase `k_q x` turns by at most 0.2 from the middle of
/// a cell to its edge, so degree 7 leaves an error near 1e-13.
pub const CUT_STEP: f64 = 0.1;
const TERMS: usize = 8;

/// `cos(k_q x)` for every `q`, then `sin(k_q x)`, times `sqrt(a_q)`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Phase([f64; 2 * COSINES]);

impl Phase {
    fn at(x: f64) -> Phase {
        Phase(core::array::from_fn(|i| {
            let angle = COSINE_FREQ[i % COSINES] * x;
            if i < COSINES {
                angle.cos()
            } else {
                angle.sin()
            }
        }))
    }

    /// The phase at the sum of two positions.
    fn turn(&self, by: &Phase) -> Phase {
        let (c, s) = self.0.split_at(COSINES);
        let (u, v) = by.0.split_at(COSINES);
        Phase(core::array::from_fn(|i| {
            let q = i % COSINES;
            if i < COSINES {
                c[q] * u[q] - s[q] * v[q]
            } else {
                s[q] * u[q] + c[q] * v[q]
            }
        }))
    }
}

/// Outputs `first..end`, whose windows all start before sample `split` and end
/// at or after it. The next group's windows all start at or after `split`.
#[derive(Clone, Copy, Debug)]
struct Group {
    first: usize,
    end: usize,
    split: usize,
}

pub struct Sliding {
    cells: Cells,
    /// Samples `low[c]..high[c]` are inside the window of output `c`.
    low: Vec<usize>,
    high: Vec<usize>,
    groups: Vec<Group>,
    /// Phases inside a cell, relative to its middle: `powers[p]` times `v^p`.
    powers: [Phase; TERMS],
    /// Phases of cell middles: `coarse[i / 32]` turned by `fine[i % 32]`.
    fine: [Phase; 32],
    coarse: Vec<Phase>,
    isa: Isa,
}

/// Samples `low[c]..high[c]` are those with `|ln(f / fc)| <= reach` for output `c`.
pub fn windows(freq_in: &[f64], freq_out: &[f64], reach: f64) -> (Vec<usize>, Vec<usize>) {
    /// Relative error of a product that stands for the end of a window, at most.
    const ERROR: f64 = 1e-12;
    // Near the smallest float64 it is larger: there, only logarithms count.
    let (less, more) = if ends(freq_in, freq_out).0 < 1e-290 {
        (0.0, f64::INFINITY)
    } else {
        (1.0 - ERROR, 1.0 + ERROR)
    };
    // The factor itself overflows long before all frequencies are in reach. Its
    // square root nearly lasts until then.
    let up = (0.5 * reach).exp();
    let down = 1.0 / up;
    let mut low = Vec::with_capacity(freq_out.len());
    let mut high = Vec::with_capacity(freq_out.len());
    let (mut from, mut to) = (0, 0);
    for &fc in freq_out {
        // Zero and infinity would not stay what they are times `less` and `more`.
        let start = (fc * down * down).max(f64::MIN_POSITIVE);
        while from < freq_in.len() && freq_in[from] < start * less {
            from += 1;
        }
        if from < freq_in.len() && freq_in[from] < start * more {
            from = skip(freq_in, from, start * more, |f| log_ratio(f, fc) < -reach);
        }
        let end = (fc * up * up).min(f64::MAX);
        to = to.max(from);
        while to < freq_in.len() && freq_in[to] < end * less {
            to += 1;
        }
        if to < freq_in.len() && freq_in[to] < end * more {
            to = skip(freq_in, to, end * more, |f| log_ratio(f, fc) <= reach);
        }
        low.push(from);
        high.push(to);
    }
    (low, high)
}

/// The first value from `at` on that is not below `bound` or not `among` those
/// to skip.
#[cold]
fn skip(freq: &[f64], at: usize, bound: f64, among: impl Fn(f64) -> bool) -> usize {
    let rest = freq[at..].iter();
    at + rest.take_while(|&&f| f < bound && among(f)).count()
}

/// Splits outputs into groups. A new group starts where a window no longer
/// reaches back to the split, and splits at the end of its first window, so
/// each sample is swept at most once down and once up.
fn group(low: &[usize], high: &[usize]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for (c, (&from, &to)) in low.iter().zip(high).enumerate() {
        match groups.last_mut() {
            Some(group) if from < group.split => group.end = c + 1,
            _ => groups.push(Group {
                first: c,
                end: c + 1,
                split: to,
            }),
        }
    }
    groups
}

impl Sliding {
    /// `cells` has steps of [`CUT_STEP`]; `low` and `high` come from [`windows`].
    pub fn new(isa: Isa, cells: Cells, low: Vec<usize>, high: Vec<usize>) -> Self {
        let rows: [[f64; 2 * COSINES]; TERMS] = cells.polynomials(|u| {
            let mut phase = Phase::at(u * 0.5 * CUT_STEP).0;
            for (i, value) in phase.iter_mut().enumerate() {
                *value *= COSINE_WEIGHT[i % COSINES].sqrt();
            }
            phase
        });
        // Doubling keeps the number of turns behind any entry logarithmic.
        let mut fine = [Phase::at(0.0); 32];
        fine[1] = Phase::at(CUT_STEP);
        for i in 2..32 {
            fine[i] = fine[i / 2].turn(&fine[i - i / 2]);
        }
        let count = cells.count().div_ceil(32) + 1;
        let mut coarse = Vec::with_capacity(count);
        coarse.push(Phase::at(0.0));
        coarse.push(Phase::at(32.0 * CUT_STEP));
        for i in 2..count {
            coarse.push(coarse[i / 2].turn(&coarse[i - i / 2]));
        }
        let groups = group(&low, &high);
        Sliding {
            cells,
            low,
            high,
            groups,
            powers: rows.map(Phase),
            fine,
            coarse,
            isa,
        }
    }

    /// The window sum of every signal at every output. With `R = Q + 1` the
    /// last column holds the sum of the weights.
    fn sums<const Q: usize, const R: usize>(
        &self,
        sweep: Sweep<Q, R>,
        freq_in: &[f64],
        freq_out: &[f64],
        signals: [&[f64]; Q],
        workers: usize,
    ) -> Vec<[f64; R]> {
        assert!(signals.iter().all(|s| s.len() == freq_in.len()));
        let axes = [self.cells.input(freq_in), self.cells.output(freq_out)];
        let mut sums = vec![[0.0; R]; freq_out.len()];
        // One thread passes the samples between two splits from one group to
        // the next. Several take a group each and compute those phases twice.
        // The sums are the same bits either way.
        let grain = if workers > 1 { 1 } else { self.groups.len() };
        let chunks: Vec<&[Group]> = self.groups.chunks(grain).collect();
        let lengths = chunks.iter().map(|c| c[c.len() - 1].end - c[0].first);
        let pieces = split_lengths(&mut sums, lengths);
        for_each(
            workers,
            chunks.iter().zip(pieces).collect(),
            |(groups, sums)| self.sweep_groups(sweep, groups, axes, signals, sums),
        );
        sums
    }

    /// Consecutive groups; `sums` starts at the first output of the first one.
    fn sweep_groups<const Q: usize, const R: usize>(
        &self,
        sweep: Sweep<Q, R>,
        groups: &[Group],
        axes: [Axis<'_>; 2],
        signals: [&[f64]; Q],
        sums: &mut [[f64; R]],
    ) {
        let offset = groups[0].first;
        let mut scratch = SCRATCH.take();
        // What an earlier call left there belongs to other axes.
        scratch.iter_mut().for_each(Phases::forget);
        let [samples, outputs] = &mut scratch;
        for (i, &group) in groups.iter().enumerate() {
            for up in [false, true] {
                let mut state = [[0.0; 2 * COSINES]; R];
                let mut at = Leg::start(group, up);
                while let Some(leg) = self.leg(group, up, at) {
                    // The samples above the split are also those below the next
                    // one: get their phases once, unless they are too many.
                    let next = groups.get(i + 1).map_or(0, |next| next.split);
                    let keep = next.max(leg.samples.1);
                    let whole = up && keep - leg.samples.0 <= BLOCK;
                    let until = if whole { keep } else { leg.samples.1 };
                    samples.fill(self, axes[0], (leg.samples.0, until));
                    outputs.fill(self, axes[1], leg.outputs);
                    let sums = &mut sums[leg.outputs.0 - offset..leg.outputs.1 - offset];
                    let phases = [&*samples, &*outputs];
                    sweep(self.isa, self, leg, up, phases, signals, &mut state, sums);
                    at = leg;
                }
            }
        }
        SCRATCH.set(scratch);
    }

    /// The next leg of a sweep through `group`, after `last`. It ends with the
    /// last output that is less than a [`BLOCK`] of samples and outputs away, or
    /// with a block of samples if the next output is further.
    fn leg(&self, group: Group, up: bool, last: Leg) -> Option<Leg> {
        if up {
            let (from, first) = (last.samples.1, last.outputs.1);
            if first == group.end {
                return None;
            }
            let rest = &self.high[first..group.end.min(first + BLOCK)];
            let reached = rest.partition_point(|&high| high <= from + BLOCK);
            let to = match reached {
                0 => from + BLOCK,
                n => rest[n - 1],
            };
            Some(Leg {
                samples: (from, to),
                outputs: (first, first + reached),
            })
        } else {
            let (to, end) = (last.samples.0, last.outputs.0);
            if end == group.first {
                return None;
            }
            let start = group.first.max(end.saturating_sub(BLOCK));
            let rest = &self.low[start..end];
            let skipped = rest.partition_point(|&low| low + BLOCK < to);
            let from = match rest.get(skipped) {
                None => to - BLOCK,
                Some(&low) => low,
            };
            Some(Leg {
                samples: (from, to),
                outputs: (start + skipped, end),
            })
        }
    }

    /// Weighted mean of `signal` at every output, into `out`. Returns the
    /// [`Sliding::thin`] outputs.
    pub fn smooth(
        &self,
        freq_in: &[f64],
        freq_out: &[f64],
        signal: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> Vec<(usize, usize, usize)> {
        let sums = self.sums::<1, 2>(sweep_weighted, freq_in, freq_out, [signal], workers);
        for (value, &[total, weight]) in out.iter_mut().zip(&sums) {
            // An empty window has no weight.
            *value = total / divisor(weight);
        }
        self.thin(sums.iter().map(|&[_, weight]| weight))
    }

    /// The samples in the window of output `c`.
    pub fn window(&self, c: usize) -> (usize, usize) {
        (self.low[c], self.high[c])
    }

    /// Outputs `(c, low, high)` that only see samples near the ends of their
    /// window. The weights there are as small as 5e-6, and the error of the
    /// cosines, near 1e-12 for every sample, is no longer small beside them.
    /// Those outputs need direct sums. Empty windows are not among them.
    pub fn thin(&self, weights: impl Iterator<Item = f64>) -> Vec<(usize, usize, usize)> {
        /// Least sum of weights, and least mean of them.
        const THIN: f64 = 0.1;
        const THIN_MEAN: f64 = 0.002;
        let windows = self.low.iter().zip(&self.high);
        weights
            .zip(windows)
            .enumerate()
            .filter(|(_, (weight, (low, high)))| {
                *weight < f64::max(THIN, THIN_MEAN * (*high - *low) as f64) && low < high
            })
            .map(|(c, (_, (&low, &high)))| (c, low, high))
            .collect()
    }

    /// The sum of weights at every output.
    pub fn weights(&self, freq_in: &[f64], freq_out: &[f64]) -> Vec<f64> {
        let sums = self.sums::<0, 1>(sweep_ones, freq_in, freq_out, [], 1);
        sums.into_iter().map(|[weight]| weight).collect()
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
        let sums = self.sums::<1, 1>(sweep_1, freq_in, freq_out, [signal], workers);
        for ((value, [total]), factor) in out.iter_mut().zip(sums).zip(factor) {
            *value = total * factor;
        }
    }

    /// [`Sliding::apply`] on four signals at once, with the same results. The
    /// signals share the phases, which are most of the work.
    pub fn apply_four(
        &self,
        freq_in: &[f64],
        freq_out: &[f64],
        factor: &[f64],
        signals: [&[f64]; 4],
        out: [&mut [f64]; 4],
    ) {
        let sums = self.sums::<4, 4>(sweep_4, freq_in, freq_out, signals, 1);
        for (r, out) in out.into_iter().enumerate() {
            for ((value, totals), factor) in out.iter_mut().zip(&sums).zip(factor) {
                *value = totals[r] * factor;
            }
        }
    }
}

thread_local! {
    /// Phase buffers of the last call. Fresh ones would cost more in page
    /// faults than filling them does.
    static SCRATCH: Cell<[Phases; 2]> = Cell::default();
}

/// Samples or outputs whose phases are in memory at once: 1 MiB, which stays in
/// the cache of one core.
const BLOCK: usize = 1 << 13;

/// A part of a sweep: these outputs, and the samples between the last output of
/// the part before and the last one of this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Leg {
    samples: (usize, usize),
    outputs: (usize, usize),
}

impl Leg {
    /// The empty leg before the first one of a sweep.
    fn start(group: Group, up: bool) -> Leg {
        let output = if up { group.first } else { group.end };
        Leg {
            samples: (group.split, group.split),
            outputs: (output, output),
        }
    }
}

/// Phases of the values `start..end` of one axis, at the front of `values`.
#[derive(Default)]
struct Phases {
    start: usize,
    end: usize,
    values: Vec<Phase>,
}

impl Phases {
    /// Makes the phases of `from..to` available, if they are not already.
    fn fill(&mut self, plan: &Sliding, axis: Axis<'_>, (from, to): (usize, usize)) {
        if self.covers(from, to) {
            return;
        }
        (self.start, self.end) = (from, to);
        if self.values.len() < to - from {
            // The old values need not move to a larger buffer.
            self.values.clear();
            self.values.resize(to - from, Phase([0.0; 2 * COSINES]));
        }
        let first = axis.runs.partition_point(|run| run.end <= from);
        let end = axis.runs.partition_point(|run| run.start < to);
        let axis = axis.slice(first, end.max(first));
        fill_phases(
            plan.isa,
            plan,
            axis,
            (from, to),
            &mut self.values[..to - from],
        );
    }

    fn forget(&mut self) {
        (self.start, self.end) = (0, 0);
    }

    /// Where value `j` would be if the phases started at value 0.
    fn origin(&self) -> *const Phase {
        self.values.as_ptr().wrapping_sub(self.start)
    }

    fn covers(&self, from: usize, to: usize) -> bool {
        from >= to || (from >= self.start && to <= self.end)
    }
}

type Sweep<const Q: usize, const R: usize> =
    fn(Isa, &Sliding, Leg, bool, [&Phases; 2], [&[f64]; Q], &mut Running<R>, &mut [[f64; R]]);

/// Running sums of `signal * phase`, one row per signal.
type Running<const R: usize> = [[f64; 2 * COSINES]; R];

multiversion! {
    fn fill_phases = fill_body(plan: &Sliding, axis: Axis<'_>, range: (usize, usize), phases: &mut [Phase]);
    fn sweep_ones = sweep_body::<0, 1>(
        plan: &Sliding, leg: Leg, up: bool, phases: [&Phases; 2], signals: [&[f64]; 0],
        running: &mut Running<1>, sums: &mut [[f64; 1]]
    );
    fn sweep_1 = sweep_body::<1, 1>(
        plan: &Sliding, leg: Leg, up: bool, phases: [&Phases; 2], signals: [&[f64]; 1],
        running: &mut Running<1>, sums: &mut [[f64; 1]]
    );
    fn sweep_weighted = sweep_body::<1, 2>(
        plan: &Sliding, leg: Leg, up: bool, phases: [&Phases; 2], signals: [&[f64]; 1],
        running: &mut Running<2>, sums: &mut [[f64; 2]]
    );
    fn sweep_4 = sweep_body::<4, 4>(
        plan: &Sliding, leg: Leg, up: bool, phases: [&Phases; 2], signals: [&[f64]; 4],
        running: &mut Running<4>, sums: &mut [[f64; 4]]
    );
}

#[inline(always)]
unsafe fn fill_body<S: Simd>(
    plan: &Sliding,
    axis: Axis<'_>,
    range: (usize, usize),
    phases: &mut [Phase],
) {
    let half = COSINES / S::N;
    axis.check(axis.x.len(), plan.cells.count());
    assert!(phases.len() == range.1 - range.0 && range.1 <= axis.x.len());
    for run in axis.runs {
        let (middle, scale) = axis.frame(run);
        // The cell's polynomial: the middle's phase turned by `powers`.
        let c = plan.coarse[run.cell / 32].0.as_ptr();
        let f = plan.fine[run.cell % 32].0.as_ptr();
        let mut rows = [[S::zero(); 8]; TERMS];
        for k in 0..half {
            let (c0, s0) = (S::load(c.add(k * S::N)), S::load(c.add(COSINES + k * S::N)));
            let (c1, s1) = (S::load(f.add(k * S::N)), S::load(f.add(COSINES + k * S::N)));
            let cos = S::neg_mul_add(s0, s1, S::mul(c0, c1));
            let sin = S::mul_add(s0, c1, S::mul(c0, s1));
            for (row, power) in rows.iter_mut().zip(&plan.powers) {
                let u = S::load(power.0.as_ptr().add(k * S::N));
                let v = S::load(power.0.as_ptr().add(COSINES + k * S::N));
                row[k] = S::neg_mul_add(sin, v, S::mul(cos, u));
                row[half + k] = S::mul_add(sin, u, S::mul(cos, v));
            }
        }
        for j in run.start.max(range.0)..run.end.min(range.1) {
            let v = S::splat((*axis.x.as_ptr().add(j) - middle) * scale);
            let v2 = S::mul(v, v);
            let target = phases.as_mut_ptr().add(j - range.0).cast::<f64>();
            for k in 0..2 * half {
                let mut even = rows[TERMS - 2][k];
                let mut odd = rows[TERMS - 1][k];
                let mut p = TERMS - 2;
                while p > 0 {
                    p -= 2;
                    even = S::mul_add(even, v2, rows[p][k]);
                    odd = S::mul_add(odd, v2, rows[p + 1][k]);
                }
                S::store(target.add(k * S::N), S::mul_add(odd, v, even));
            }
        }
    }
}

/// [`Running`] in vectors.
type State<S, const R: usize> = [[<S as Simd>::V; 8]; R];

#[inline(always)]
unsafe fn add_sample<S: Simd, const Q: usize, const R: usize>(
    state: &mut State<S, R>,
    phase: *const f64,
    signals: &[&[f64]; Q],
    j: usize,
) {
    for k in 0..2 * COSINES / S::N {
        let value = S::load(phase.add(k * S::N));
        for r in 0..R {
            state[r][k] = if r < Q {
                S::mul_add(value, S::splat(*signals[r].as_ptr().add(j)), state[r][k])
            } else {
                S::add(value, state[r][k])
            };
        }
    }
}

/// `state` seen from an output, as a vector whose lanes add up to the sum.
#[inline(always)]
unsafe fn project<S: Simd>(state: &[S::V; 8], phase: *const f64) -> S::V {
    let mut sum = S::mul(state[0], S::load(phase));
    for (k, value) in state.iter().enumerate().take(2 * COSINES / S::N).skip(1) {
        sum = S::mul_add(*value, S::load(phase.add(k * S::N)), sum);
    }
    sum
}

/// One leg of a sweep. Down from the split sets `sums`, up from it adds.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sweep_body<S: Simd, const Q: usize, const R: usize>(
    plan: &Sliding,
    leg: Leg,
    up: bool,
    phases: [&Phases; 2],
    signals: [&[f64]; Q],
    running: &mut Running<R>,
    sums: &mut [[f64; R]],
) {
    let (first, end) = leg.outputs;
    let (from, to) = leg.samples;
    let low = &plan.low[first..end];
    let high = &plan.high[first..end];
    let [samples, outputs] = phases;
    assert!(sums.len() == low.len() && outputs.covers(first, end));
    assert!(from <= to && samples.covers(from, to));
    assert!(signals.iter().all(|s| to <= s.len()));
    let phase = samples.origin();
    let output = outputs.origin().wrapping_add(first);
    let mut state: State<S, R> = [[S::zero(); 8]; R];
    for (state, running) in state.iter_mut().zip(running.iter()) {
        for (k, value) in state.iter_mut().enumerate().take(2 * COSINES / S::N) {
            *value = S::load(running.as_ptr().add(k * S::N));
        }
    }
    if up {
        let mut j = from;
        for (c, (&stop, sums)) in high.iter().zip(sums).enumerate() {
            while j < stop.min(to) {
                add_sample::<S, Q, R>(&mut state, phase.wrapping_add(j).cast(), &signals, j);
                j += 1;
            }
            for r in 0..R {
                sums[r] += S::sum(project::<S>(&state[r], output.wrapping_add(c).cast()));
            }
        }
        while j < to {
            add_sample::<S, Q, R>(&mut state, phase.wrapping_add(j).cast(), &signals, j);
            j += 1;
        }
    } else {
        let mut j = to;
        for (c, (&stop, sums)) in low.iter().zip(sums).enumerate().rev() {
            while j > stop.max(from) {
                j -= 1;
                add_sample::<S, Q, R>(&mut state, phase.wrapping_add(j).cast(), &signals, j);
            }
            for r in 0..R {
                sums[r] = S::sum(project::<S>(&state[r], output.wrapping_add(c).cast()));
            }
        }
        while j > from {
            j -= 1;
            add_sample::<S, Q, R>(&mut state, phase.wrapping_add(j).cast(), &signals, j);
        }
    }
    for (state, running) in state.iter().zip(running) {
        for (k, value) in state.iter().enumerate().take(2 * COSINES / S::N) {
            S::store(running.as_mut_ptr().add(k * S::N), *value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::cell_count;
    use crate::direct::{Positions, Window};

    fn sliding(isa: Isa, freq_in: &[f64], freq_out: &[f64], bandwidth: f64) -> Sliding {
        let (low, high) = windows(freq_in, freq_out, 3.0 * std::f64::consts::LN_10 / bandwidth);
        let count = cell_count(freq_in, freq_out, bandwidth, CUT_STEP) as usize;
        let same = freq_in == freq_out;
        let cells = Cells::new(isa, freq_in, freq_out, bandwidth, CUT_STEP, count, same);
        Sliding::new(isa, cells, low, high)
    }

    #[test]
    fn cosines_add_up_to_the_window() {
        for i in 0..=300 {
            let x = f64::from(i) / 100.0;
            let sum: f64 = COSINE_FREQ
                .iter()
                .zip(&COSINE_WEIGHT)
                .map(|(k, a)| a * (k * x).cos())
                .sum();
            let window = if i == 0 { 1.0 } else { (x.sin() / x).powi(4) };
            assert!((sum - window).abs() < 1e-12, "{x}");
        }
    }

    #[test]
    fn windows_are_the_samples_within_the_ratio() {
        let freq_in = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let freq_out = [0.1, 1.0, 1.9, 4.0, 7.9, 100.0];
        let (low, high) = windows(&freq_in, &freq_out, 2.0001f64.ln());
        assert_eq!(low, [0, 0, 0, 1, 3, 8]);
        assert_eq!(high, [0, 2, 3, 8, 8, 8]);
    }

    #[test]
    fn groups_share_a_split_inside_every_window() {
        let freq: Vec<f64> = (1..=500).map(|i| f64::from(i) * 0.1).collect();
        let (low, high) = windows(&freq, &freq, 1.2f64.ln());
        let groups = group(&low, &high);
        assert!(groups.len() > 10);
        let mut next = 0;
        for (i, g) in groups.iter().enumerate() {
            assert_eq!(g.first, next);
            assert!((g.first..g.end).all(|c| low[c] < g.split && g.split <= high[c]));
            if let Some(following) = groups.get(i + 1) {
                assert!(low[following.first] >= g.split);
                assert!(high[g.end - 1] <= following.split);
            }
            next = g.end;
        }
        assert_eq!(next, freq.len());
    }

    /// Windows of more samples than fit in a [`BLOCK`], with outputs so far apart
    /// that some legs reach none.
    #[test]
    fn long_windows_match_direct_sums() {
        let n = 8 * BLOCK;
        let freq_in: Vec<f64> = (1..=n).map(|i| i as f64 * 1e-3).collect();
        let signal: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919) % 101) as f64).collect();
        for (outputs, ratio) in [(9, 1.6f64), (400, 1.01)] {
            let freq_out: Vec<f64> = (0..outputs).map(|i| 1.2 * ratio.powi(i)).collect();
            for isa in Isa::all() {
                let plan = sliding(isa, &freq_in, &freq_out, 8.0);
                let mut found = [vec![0.0; freq_out.len()], vec![0.0; freq_out.len()]];
                for (workers, out) in [1, 3].into_iter().zip(&mut found) {
                    plan.smooth(&freq_in, &freq_out, &signal, out, workers);
                }
                assert_eq!(found[0], found[1]);
                let positions = Positions::new(isa, &freq_in, &freq_out, 8.0, (0, n));
                for (c, &fc) in freq_out.iter().enumerate() {
                    let (from, to) = (plan.low[c], plan.high[c]);
                    let [total, weight] = positions.sum(Window::Cut, fc, &signal, from, to);
                    let error = (found[0][c] / (total / weight) - 1.0).abs();
                    assert!(error < 1e-11, "{isa:?} {outputs} {c}: {error:e}");
                }
            }
        }
    }

    /// Against direct sums, on grids with gaps, with every instruction set,
    /// thread count and batch width.
    #[test]
    fn matches_direct_sums() {
        let mut freq_in: Vec<f64> = (1..=900).map(|i| f64::from(i) * 0.05).collect();
        freq_in.drain(100..300);
        let other: Vec<f64> = (0..200).map(|i| 0.3 * 1.03f64.powi(i)).collect();
        let n = freq_in.len();
        let signals: [Vec<f64>; 4] =
            core::array::from_fn(|r| (0..n).map(|i| 1.0 + ((i * (r + 13)) % 17) as f64).collect());
        for isa in Isa::all() {
            for freq_out in [&freq_in, &other] {
                for bandwidth in [0.9, 10.0, 40.0] {
                    let plan = sliding(isa, &freq_in, freq_out, bandwidth);
                    let mut out = vec![0.0; freq_out.len()];
                    let thin = plan.smooth(&freq_in, freq_out, &signals[0], &mut out, 1);
                    let mut threaded = vec![0.0; freq_out.len()];
                    plan.smooth(&freq_in, freq_out, &signals[0], &mut threaded, 3);
                    let positions = Positions::new(isa, &freq_in, freq_out, bandwidth, (0, n));
                    for (c, &fc) in freq_out.iter().enumerate() {
                        let (from, to) = (plan.low[c], plan.high[c]);
                        if from == to {
                            assert_eq!(out[c], 0.0);
                            continue;
                        }
                        let [total, weight] = positions.sum(Window::Cut, fc, &signals[0], from, to);
                        let expected = total / weight;
                        let is_thin = thin.iter().any(|&(output, _, _)| output == c);
                        let mean = weight / (to - from) as f64;
                        assert_eq!(is_thin, weight < 0.1 || mean < 0.002);
                        let error = (out[c] / expected - 1.0).abs();
                        assert!(
                            is_thin || error < 1e-10,
                            "{isa:?} {bandwidth} {c} {error:e}"
                        );
                        assert_eq!(out[c], threaded[c]);
                    }

                    let factor = vec![0.25; freq_out.len()];
                    let mut four: [Vec<f64>; 4] =
                        core::array::from_fn(|_| vec![0.0; freq_out.len()]);
                    let inputs = signals.each_ref().map(|s| &s[..]);
                    let outputs = four.each_mut().map(|o| &mut o[..]);
                    plan.apply_four(&freq_in, freq_out, &factor, inputs, outputs);
                    for (signal, batch) in signals.iter().zip(&four) {
                        let mut one = vec![0.0; freq_out.len()];
                        plan.apply(&freq_in, freq_out, &factor, signal, &mut one, 2);
                        assert_eq!(&one, batch);
                    }
                }
            }
        }
    }
}
