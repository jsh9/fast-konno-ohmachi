//! Validation, the choice between methods, and precomputed plans.
//!
//! `method="exact"` sums the published window over every sample.
//! `method="truncated"` keeps samples with `|b log10(f / fc)| <= 3`. When that
//! range contains no sample, that output uses the exact window.
//!
//! Each has two implementations with the same results up to rounding: direct
//! sums (`direct`), and one whose cost grows with the number of samples plus
//! outputs instead of their product (`grid` for the exact window, `sliding` for
//! the cut one). The estimates in [`cost`] pick the cheaper.

use std::alloc::{alloc_zeroed, Layout};
use std::cell::OnceCell;
use std::mem::take;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::bounds::{settle, View};
use crate::cells::{cell_count, Cells};
use crate::direct::{dot, is_long, Positions, Window};
use crate::grid::Grid;
use crate::parallel::{for_each, split_lengths};
use crate::simd::{multiversion, Isa, Simd};
use crate::sliding::{windows, Sliding, CUT_STEP};
use crate::tables::{STENCIL, STEP};

/// Why a call could not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    /// Bad arguments. Python sees a `ValueError`.
    Invalid(String),
    /// The result does not fit in memory. Python sees a `MemoryError`.
    Memory(String),
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::Invalid(message) | KernelError::Memory(message) => f.write_str(message),
        }
    }
}

fn invalid(message: impl Into<String>) -> KernelError {
    KernelError::Invalid(message.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Truncated,
    Exact,
}

impl Method {
    /// The spelling the Python API uses.
    pub fn name(self) -> &'static str {
        match self {
            Method::Truncated => "truncated",
            Method::Exact => "exact",
        }
    }
}

pub fn parse_method(method: &str) -> Result<Method, KernelError> {
    match method {
        "truncated" => Ok(Method::Truncated),
        "exact" => Ok(Method::Exact),
        _ => Err(invalid("method must be \"exact\" or \"truncated\"")),
    }
}

/// Logical CPUs this process may use. CPU quotas and affinity masks count, so
/// this can be fewer than the machine has.
pub fn available_cores() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// [`available_cores`] as of at most a second ago. To count them takes a fifth as
/// long as smoothing a long record, because the CPU quota is in files.
fn recent_cores() -> usize {
    static RECENT: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    // A process that was forked while another thread held the lock would wait
    // for it forever.
    let Ok(mut recent) = RECENT.try_lock() else {
        return available_cores();
    };
    match *recent {
        Some((when, count)) if when.elapsed() < Duration::from_secs(1) => count,
        _ => {
            let count = available_cores();
            *recent = Some((Instant::now(), count));
            count
        }
    }
}

/// The error for an `n_cores` outside `1..=available_cores()`, quoting the value
/// as given. `positive` says which side of the range it fell off.
pub fn bad_core_count(n_cores: impl std::fmt::Display, positive: bool) -> KernelError {
    if positive {
        invalid(format!(
            "n_cores ({n_cores}) exceeds the {} logical CPUs available to this process",
            available_cores()
        ))
    } else {
        invalid(format!("n_cores must be >= 1 or None, got {n_cores}"))
    }
}

/// How many cores a call may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cores {
    /// Every core available to the process.
    All,
    AtMost(usize),
}

impl Cores {
    pub fn new(n_cores: Option<isize>) -> Result<Self, KernelError> {
        match n_cores {
            None => Ok(Cores::All),
            Some(n) if n < 1 => Err(bad_core_count(n, false)),
            Some(n) => {
                let count = n as usize;
                // There may be more cores now than a second ago.
                if count == 1 || count <= recent_cores() || count <= available_cores() {
                    Ok(Cores::AtMost(count))
                } else {
                    Err(bad_core_count(n, true))
                }
            }
        }
    }

    /// Threads worth using for about `nanoseconds` of work on one core.
    fn workers(self, nanoseconds: f64) -> usize {
        /// Work that clearly makes up for starting a thread and for the cold
        /// caches it begins with.
        const WORK_PER_THREAD: f64 = 1_000_000.0;
        let useful = (nanoseconds / WORK_PER_THREAD) as usize;
        if useful <= 1 {
            return 1;
        }
        match self {
            Cores::All => available_cores().min(useful),
            Cores::AtMost(n) => n.min(useful),
        }
    }
}

multiversion! {
    /// Whether every value is below the next. False if any is NaN.
    fn ascending = ascending_body(values: &[f64]) -> bool;
}

#[inline(always)]
unsafe fn ascending_body<S: Simd>(values: &[f64]) -> bool {
    let pairs = values.len().saturating_sub(1);
    let p = values.as_ptr();
    let mut j = 0;
    while j + S::N <= pairs {
        if S::count_below(S::load(p.add(j)), S::load(p.add(j + 1))) < S::N {
            return false;
        }
        j += S::N;
    }
    values[j..].windows(2).all(|pair| pair[0] < pair[1])
}

pub fn validate_freq(freq: &[f64], name: &str) -> Result<(), KernelError> {
    let (Some(&first), Some(&last)) = (freq.first(), freq.last()) else {
        return Err(invalid(format!("{name} must not be empty")));
    };
    if first > 0.0 && last < f64::INFINITY && ascending(Isa::detect(), freq) {
        return Ok(());
    }
    // Something is wrong; find the first thing.
    for (i, &value) in freq.iter().enumerate() {
        if !value.is_finite() {
            return Err(invalid(format!("{name}[{i}] must be finite")));
        }
        if value <= 0.0 {
            return Err(invalid(format!(
                "{name}[{i}] must be positive, got {value}"
            )));
        }
        if i > 0 && value <= freq[i - 1] {
            break;
        }
    }
    Err(invalid(format!("{name} must be strictly increasing")))
}

pub fn validate_bandwidth(bandwidth: f64) -> Result<(), KernelError> {
    if bandwidth.is_finite() && bandwidth > 0.0 {
        Ok(())
    } else {
        Err(invalid("bandwidth must be a positive finite number"))
    }
}

/// Time estimates, in nanoseconds on one core with AVX-512. Only their ratios
/// matter, and those hold up well on other CPUs.
mod cost {
    /// A sample or output of a direct sum: one logarithm.
    pub const DIRECT_VALUE: f64 = 15.0;
    /// A pair of a direct sum over the exact window, and over the cut one.
    pub const DIRECT_EXACT_PAIR: f64 = 1.0;
    pub const DIRECT_CUT_PAIR: f64 = 0.6;
    /// Either, where every pair takes a logarithm.
    pub const DIRECT_LONG_PAIR: f64 = 25.0;
    /// The grid: a fixed part, each cell, each cell in use, each value.
    pub const GRID: f64 = 6_000.0;
    pub const GRID_CELL: f64 = 25.0;
    pub const GRID_USED_CELL: f64 = 50.0;
    pub const GRID_VALUE: f64 = 1.5;
    /// A pair of grid nodes, when no FFT convolves the grid.
    pub const GRID_PAIR: f64 = 0.15;
    /// The same for the sliding window.
    pub const SLIDING: f64 = 8_000.0;
    pub const SLIDING_CELL: f64 = 1.0;
    pub const SLIDING_USED_CELL: f64 = 20.0;
    pub const SLIDING_VALUE: f64 = 13.0;
    /// A stored weight, and an output that sums stored weights.
    pub const STORED_WEIGHT: f64 = 0.15;
    pub const STORED_OUTPUT: f64 = 6.0;
    /// Part of the grid's and the sliding window's time that is left once a plan
    /// exists.
    pub const GRID_APPLY: f64 = 0.65;
    pub const SLIDING_APPLY: f64 = 0.8;
    /// A plan uses the grid or the sliding window if smoothing one signal with it
    /// from scratch takes less than this many times as long as summing over
    /// stored weights. Most of that favor is for what the plan saves. The rest
    /// is because signals of a batch share work, because such a plan is built
    /// more than ten times faster, and because weights that no longer fit in the
    /// cache take longer than estimated.
    pub const PLAN_FAVOR: f64 = 2.0;
}

/// Beyond this many cells the grid would take more than about 200 MB.
const MOST_CELLS: f64 = 4_194_304.0;

/// Plans store up to this many weights, 64 MiB of them, and beyond that compute
/// them for every signal.
const MOST_STORED: f64 = 8_388_608.0;

/// Ways to sum over the full window. A grid leaves the outputs that it is not
/// accurate enough for to one of the later routes, which take longer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    Fft,
    Grid,
    Pairs,
}

/// One smoothing problem: everything but the signal.
#[derive(Clone, Copy)]
struct Problem<'a> {
    freq_in: &'a [f64],
    freq_out: &'a [f64],
    bandwidth: f64,
    /// `freq_out` equals `freq_in`.
    same: bool,
    isa: Isa,
}

/// The samples `low[c]..high[c]` in the cut window of each output.
struct Windows {
    low: Vec<usize>,
    high: Vec<usize>,
    pairs: f64,
    /// Outputs with no sample in their window.
    empty: Vec<usize>,
    /// The samples from the first one that any output sees to the last one.
    range: (usize, usize),
}

/// The samples that an output with the window `low..high` sees: all `samples` of
/// them if it is empty.
fn seen(low: usize, high: usize, samples: usize) -> (usize, usize) {
    if low < high {
        (low, high)
    } else {
        (0, samples)
    }
}

impl<'a> Problem<'a> {
    fn new(freq_in: &'a [f64], freq_out: &'a [f64], bandwidth: f64) -> Self {
        Problem {
            freq_in,
            freq_out,
            bandwidth,
            same: std::ptr::eq(freq_in, freq_out) || freq_in == freq_out,
            isa: Isa::detect(),
        }
    }

    /// The same samples with other outputs.
    fn at(&self, freq_out: &'a [f64]) -> Self {
        Problem {
            freq_out,
            same: false,
            ..*self
        }
    }

    fn validate(&self) -> Result<(), KernelError> {
        validate_freq(self.freq_in, "freq_in")?;
        if !self.same {
            validate_freq(self.freq_out, "freq_out")?;
        }
        validate_bandwidth(self.bandwidth)
    }

    /// Samples plus outputs.
    fn values(&self) -> f64 {
        (self.freq_in.len() + self.freq_out.len()) as f64
    }

    /// Sample-output pairs.
    fn pairs(&self) -> f64 {
        self.freq_in.len() as f64 * self.freq_out.len() as f64
    }

    /// Time of `pairs` pairs of direct sums that take `pair` each.
    fn pair_time(&self, pairs: f64, pair: f64) -> f64 {
        let long = is_long(self.freq_in, self.freq_out, self.bandwidth);
        pairs * if long { cost::DIRECT_LONG_PAIR } else { pair }
    }

    /// Time of direct sums over `pairs` pairs.
    fn direct_time(&self, pairs: f64, pair: f64) -> f64 {
        cost::DIRECT_VALUE * self.values() + self.pair_time(pairs, pair)
    }

    /// Time to apply a plan of `pairs` pairs to one signal, if it may store
    /// `room` weights.
    fn planned_time(&self, pairs: f64, pair: f64, room: f64) -> f64 {
        if pairs <= room {
            cost::STORED_WEIGHT * pairs + cost::STORED_OUTPUT * self.freq_out.len() as f64
        } else {
            self.pair_time(pairs, pair)
        }
    }

    fn cells(&self, step: f64, count: f64) -> Cells {
        Cells::new(
            self.isa,
            self.freq_in,
            self.freq_out,
            self.bandwidth,
            step,
            count as usize,
            self.same,
        )
    }

    /// The grid and its time for one signal, if that is less than `rival`.
    fn grid(&self, route: Route, rival: f64) -> Option<(Grid, f64)> {
        let count = cell_count(self.freq_in, self.freq_out, self.bandwidth, STEP);
        let mut time = cost::GRID
            + cost::GRID_CELL * count
            + cost::GRID_USED_CELL * count.min(self.values())
            + cost::GRID_VALUE * self.values();
        if route == Route::Grid {
            let rows = count.min((STENCIL * self.freq_out.len()) as f64);
            time += cost::GRID_PAIR * rows * count;
        }
        (route != Route::Pairs && count <= MOST_CELLS && time < rival).then(|| {
            let cells = self.cells(STEP, count);
            (Grid::new(self.isa, cells, route == Route::Fft), time)
        })
    }

    /// The sliding window and its time for one signal, if that is less than
    /// `rival`.
    /// Takes `low` and `high` out of `windows` if so.
    fn sliding(&self, windows: &mut Windows, rival: f64) -> Option<(Sliding, f64)> {
        let count = cell_count(self.freq_in, self.freq_out, self.bandwidth, CUT_STEP);
        let time = cost::SLIDING
            + cost::SLIDING_CELL * count
            + cost::SLIDING_USED_CELL * count.min(self.values())
            + cost::SLIDING_VALUE * self.values();
        (count <= MOST_CELLS && time < rival).then(|| {
            let (low, high) = (take(&mut windows.low), take(&mut windows.high));
            let cells = self.cells(CUT_STEP, count);
            (Sliding::new(self.isa, cells, low, high), time)
        })
    }

    fn windows(&self) -> Windows {
        use std::f64::consts::LN_10;
        // The excess keeps a sample that lands on the cut in exact arithmetic,
        // but not in float64: it allows for some fifty rounding errors in the
        // ratio of two frequencies, and at most 1e-9 in `x`.
        let excess = f64::min(1e-14, 1e-9 * LN_10 / self.bandwidth);
        let reach = 3.0 * LN_10 / self.bandwidth + excess;
        let (low, high) = windows(self.freq_in, self.freq_out, reach);
        let empty: Vec<usize> = (0..low.len()).filter(|&c| low[c] == high[c]).collect();
        let range = if empty.is_empty() {
            (low[0], high[high.len() - 1])
        } else {
            (0, self.freq_in.len())
        };
        Windows {
            pairs: low.iter().zip(&high).map(|(a, b)| b - a).sum::<usize>() as f64,
            empty,
            range,
            low,
            high,
        }
    }

    fn positions(&self, samples: (usize, usize)) -> Positions {
        let (freq_in, freq_out) = (self.freq_in, self.freq_out);
        Positions::new(self.isa, freq_in, freq_out, self.bandwidth, samples)
    }

    /// Weighted means by direct sums, at the outputs `(c, from, to)` over the
    /// samples `from..to`.
    fn direct(
        &self,
        window: Window,
        outputs: Vec<(usize, usize, usize)>,
        signal: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> Result<(), KernelError> {
        Direct::new(self, window, outputs)
            .smooth(self.freq_out, signal, out, workers)
            .map_err(|c| self.zero_window(c))
    }

    fn zero_window(&self, c: usize) -> KernelError {
        invalid(format!(
            "the Konno-Ohmachi window at output frequency {} summed to zero",
            self.freq_out[c]
        ))
    }

    /// Returns whether [`settle`] is known to change nothing.
    fn smooth_exact(
        &self,
        signal: &[f64],
        out: &mut [f64],
        cores: Cores,
        route: Route,
    ) -> Result<bool, KernelError> {
        let direct_time = self.direct_time(self.pairs(), cost::DIRECT_EXACT_PAIR);
        let Some((grid, time)) = self.grid(route, direct_time) else {
            let samples = self.freq_in.len();
            let outputs = (0..out.len()).map(|c| (c, 0, samples)).collect();
            let workers = cores.workers(direct_time);
            self.direct(Window::Exact, outputs, signal, out, workers)?;
            return Ok(false);
        };
        let workers = cores.workers(time);
        let (doubtful, settled) = grid.smooth(self.freq_in, self.freq_out, signal, out, workers);
        let settled = settled && doubtful.faint.is_empty() && doubtful.canceled.is_empty();
        self.smooth_some(doubtful.faint, signal, out, cores, Route::Grid)?;
        self.smooth_some(doubtful.canceled, signal, out, cores, Route::Pairs)?;
        Ok(settled)
    }

    /// [`Problem::smooth_exact`] at some of the outputs.
    fn smooth_some(
        &self,
        outputs: Vec<usize>,
        signal: &[f64],
        out: &mut [f64],
        cores: Cores,
        route: Route,
    ) -> Result<(), KernelError> {
        if outputs.is_empty() {
            return Ok(());
        }
        let freq_out: Vec<f64> = outputs.iter().map(|&c| self.freq_out[c]).collect();
        let mut some = zeros(freq_out.len())?;
        self.at(&freq_out)
            .smooth_exact(signal, &mut some, cores, route)?;
        for (c, value) in outputs.into_iter().zip(some) {
            out[c] = value;
        }
        Ok(())
    }

    /// Returns the range of samples that the outputs see.
    fn smooth_cut(
        &self,
        signal: &[f64],
        out: &mut [f64],
        cores: Cores,
    ) -> Result<(usize, usize), KernelError> {
        let mut windows = self.windows();
        let direct_time = self.direct_time(windows.pairs, cost::DIRECT_CUT_PAIR);
        match self.sliding(&mut windows, direct_time) {
            Some((sliding, time)) => {
                let workers = cores.workers(time);
                let thin = sliding.smooth(self.freq_in, self.freq_out, signal, out, workers);
                if !thin.is_empty() {
                    self.direct(Window::Cut, thin, signal, out, 1)?;
                }
            }
            None => {
                let outputs = (0..out.len())
                    .map(|c| (c, windows.low[c], windows.high[c]))
                    .filter(|(_, from, to)| from < to)
                    .collect();
                let workers = cores.workers(direct_time);
                self.direct(Window::Cut, outputs, signal, out, workers)?;
            }
        }
        self.smooth_some(windows.empty, signal, out, cores, Route::Fft)?;
        Ok(windows.range)
    }
}

pub fn smooth_signal(
    freq_in: &[f64],
    freq_out: &[f64],
    signal: &[f64],
    bandwidth: f64,
    method: Method,
    cores: Cores,
) -> Result<Vec<f64>, KernelError> {
    let problem = Problem::new(freq_in, freq_out, bandwidth);
    problem.validate()?;
    if signal.len() != freq_in.len() {
        return Err(invalid(format!(
            "signal length ({}) must match freq_in ({})",
            signal.len(),
            freq_in.len()
        )));
    }
    let mut out = zeros(freq_out.len())?;
    let isa = problem.isa;
    match method {
        Method::Exact => {
            let smooth = |signal: &[f64], out: &mut [f64]| {
                problem.smooth_exact(signal, out, cores, Route::Fft)
            };
            if !smooth(signal, &mut out)? {
                let view = View {
                    range: (0, freq_in.len()),
                    window: None,
                };
                settle(isa, signal, &mut out, view, |signal, out| {
                    smooth(signal, out).map(drop)
                })?;
            }
        }
        Method::Truncated => {
            let range = problem.smooth_cut(signal, &mut out, cores)?;
            // Hardly any signal needs them again.
            let windows = OnceCell::new();
            let window = |c: usize| {
                let Windows { low, high, .. } = windows.get_or_init(|| problem.windows());
                seen(low[c], high[c], freq_in.len())
            };
            let view = View {
                range,
                window: Some(&window),
            };
            settle(isa, signal, &mut out, view, |signal, out| {
                problem.smooth_cut(signal, out, cores).map(drop)
            })?;
        }
    }
    Ok(out)
}

/// Direct sums at the outputs `(c, from, to)`, ascending in `c`, over the samples
/// `from..to`.
struct Direct {
    positions: Positions,
    window: Window,
    outputs: Vec<(usize, usize, usize)>,
}

impl Direct {
    fn new(problem: &Problem<'_>, window: Window, outputs: Vec<(usize, usize, usize)>) -> Self {
        // Often a few outputs that see few samples: do not visit the others.
        let first = outputs.iter().map(|&(_, from, _)| from).min().unwrap_or(0);
        let end = outputs.iter().map(|&(_, _, to)| to).max().unwrap_or(0);
        Direct {
            positions: problem.positions((first, end)),
            window,
            outputs,
        }
    }

    /// The first output whose weights sum to zero, if any.
    fn zero_window(&self, freq_in: &[f64], freq_out: &[f64]) -> Option<usize> {
        let is_zero = |&&(c, from, to): &&(usize, usize, usize)| {
            let fc = freq_out[c];
            // The weights do not depend on the signal, so any will do.
            let weigh = |from, to| self.positions.sum(self.window, fc, freq_in, from, to)[1];
            // Almost always the two nearest samples settle it.
            let above = freq_in.partition_point(|&f| f < fc).clamp(from, to);
            let near = (above.max(from + 1) - 1, to.min(above + 1));
            weigh(near.0, near.1) <= 0.0 && weigh(from, to) <= 0.0
        };
        self.outputs.iter().find(is_zero).map(|&(c, _, _)| c)
    }

    /// Weighted means of `signal`, into `out` at the outputs this holds. Fails
    /// with the first one whose weights sum to zero.
    fn smooth(
        &self,
        freq_out: &[f64],
        signal: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> Result<(), usize> {
        let grain = self.outputs.len().div_ceil(8 * workers).max(1);
        // Each piece of `out` ends with the last output of its chunk.
        let mut end = 0;
        let pieces = self.outputs.chunks(grain).map(|outputs| {
            let start = end;
            end = outputs[outputs.len() - 1].0 + 1;
            (start, outputs)
        });
        let pieces: Vec<_> = pieces.collect();
        let lengths = pieces
            .iter()
            .map(|(start, outputs)| outputs[outputs.len() - 1].0 + 1 - start);
        let means = split_lengths(out, lengths);
        let failed = AtomicUsize::new(usize::MAX);
        let tasks = pieces.iter().zip(means).collect();
        for_each(workers, tasks, |((start, outputs), means)| {
            for &(c, from, to) in *outputs {
                let fc = freq_out[c];
                let [total, weight] = self.positions.sum(self.window, fc, signal, from, to);
                if weight > 0.0 {
                    means[c - start] = total / weight;
                } else {
                    failed.fetch_min(c, Ordering::Relaxed);
                }
            }
        });
        match failed.into_inner() {
            usize::MAX => Ok(()),
            c => Err(c),
        }
    }
}

/// Stored, normalized weights: output `c` is the dot product of
/// `values[start[c]..start[c + 1]]` with the samples from `low[c]` on.
struct Rows {
    low: Vec<usize>,
    start: Vec<usize>,
    values: Vec<f64>,
}

impl Rows {
    fn new(
        problem: &Problem<'_>,
        window: Window,
        range: impl Fn(usize) -> (usize, usize),
    ) -> Result<Self, KernelError> {
        let positions = problem.positions((0, problem.freq_in.len()));
        let count: usize = (0..problem.freq_out.len())
            .map(|c| range(c).1 - range(c).0)
            .sum();
        let mut rows = Rows {
            low: Vec::new(),
            start: vec![0],
            values: Vec::new(),
        };
        rows.values.try_reserve_exact(count).map_err(|_| {
            KernelError::Memory(format!(
                "could not allocate {count} Konno-Ohmachi weights for {} input and {} output \
                 frequencies; use smooth(), which stores no weights, or pass fewer frequencies",
                problem.freq_in.len(),
                problem.freq_out.len()
            ))
        })?;
        for (c, &fc) in problem.freq_out.iter().enumerate() {
            let (from, to) = range(c);
            let start = rows.values.len();
            rows.values.resize(start + to - from, 0.0);
            let weights = &mut rows.values[start..];
            positions.weights(window, fc, from, to, weights);
            let sum: f64 = weights.iter().sum();
            if sum <= 0.0 && from < to {
                return Err(problem.zero_window(c));
            }
            weights.iter_mut().for_each(|weight| *weight /= sum);
            rows.low.push(from);
            rows.start.push(rows.values.len());
        }
        Ok(rows)
    }

    fn apply(&self, isa: Isa, signal: &[f64], out: &mut [f64]) {
        for (c, value) in out.iter_mut().enumerate() {
            let weights = &self.values[self.start[c]..self.start[c + 1]];
            let low = self.low[c];
            *value = dot(isa, weights, &signal[low..low + weights.len()]);
        }
    }
}

enum Kind {
    /// Small problems: the weights themselves.
    Stored(Rows),
    /// Large ones that no fast method can do: direct sums for every signal.
    Direct(Direct),
    /// The exact window, with one over the sum of weights at every output.
    Grid(Box<Grid>, Vec<f64>),
    /// The cut window, likewise.
    Sliding(Box<Sliding>, Vec<f64>),
}

/// Everything about a smoothing problem that does not depend on the signal.
pub struct Plan {
    pub freq_in: Arc<[f64]>,
    pub freq_out: Arc<[f64]>,
    pub bandwidth: f64,
    pub method: Method,
    kind: Kind,
    /// Outputs that `kind` cannot do, or not accurately, with plans for them.
    patches: Vec<(Vec<usize>, Plan)>,
    /// The samples from the first one that any output sees to the last one.
    range: (usize, usize),
    /// Estimated time per signal, in nanoseconds.
    time: f64,
    isa: Isa,
}

impl Kind {
    /// Sums over the samples `range(c)` of every output `c`, `pairs` in total.
    /// Takes the weights it stores off `room`.
    fn of_pairs(
        problem: &Problem<'_>,
        window: Window,
        pairs: f64,
        room: &mut f64,
        range: impl Fn(usize) -> (usize, usize),
    ) -> Result<Self, KernelError> {
        if pairs <= *room {
            *room -= pairs;
            return Ok(Kind::Stored(Rows::new(problem, window, range)?));
        }
        let outputs = (0..problem.freq_out.len())
            .map(|c| (c, range(c).0, range(c).1))
            .filter(|(_, from, to)| from < to)
            .collect();
        let direct = Direct::new(problem, window, outputs);
        match direct.zero_window(problem.freq_in, problem.freq_out) {
            Some(c) => Err(problem.zero_window(c)),
            None => Ok(Kind::Direct(direct)),
        }
    }
}

/// What to divide an output with this sum of weights by. One without weight is
/// left to another method, and gets zero. A division by zero would do no harm by
/// itself, but a process can ask to be stopped by one.
pub fn divisor(weight: f64) -> f64 {
    if weight > 0.0 {
        weight
    } else {
        f64::INFINITY
    }
}

/// One over the sum of weights of every output.
fn inverses(mut weights: Vec<f64>) -> Vec<f64> {
    // Two loops, because the compiler would divide first and choose later.
    weights.iter_mut().for_each(|w| *w = divisor(*w));
    weights.iter_mut().for_each(|w| *w = 1.0 / *w);
    weights
}

impl Plan {
    /// `freq_out` is a clone of `freq_in` when they are the same axis.
    pub fn new(
        freq_in: Arc<[f64]>,
        freq_out: Arc<[f64]>,
        bandwidth: f64,
        method: Method,
    ) -> Result<Self, KernelError> {
        Problem::new(&freq_in, &freq_out, bandwidth).validate()?;
        let mut room = MOST_STORED;
        Plan::build(freq_in, freq_out, bandwidth, method, Route::Fft, &mut room)
    }

    /// `route` is the first to consider. [`Route::Pairs`] rules the fast methods
    /// out. `room` is how many weights the plan and its patches may store.
    fn build(
        freq_in: Arc<[f64]>,
        freq_out: Arc<[f64]>,
        bandwidth: f64,
        method: Method,
        route: Route,
        room: &mut f64,
    ) -> Result<Self, KernelError> {
        let problem = Problem::new(&freq_in, &freq_out, bandwidth);
        // Outputs left to another plan: which, by what method and route.
        let mut left: Vec<(Vec<usize>, Method, Route)> = Vec::new();
        let mut range = (0, freq_in.len());
        // No estimate is below zero, so that rival is faster than anything.
        let favor = match route {
            Route::Pairs => 0.0,
            _ => cost::PLAN_FAVOR,
        };
        let (kind, time) = match method {
            Method::Exact => {
                let pairs = problem.pairs();
                let pair_time = problem.planned_time(pairs, cost::DIRECT_EXACT_PAIR, *room);
                match problem.grid(route, favor * pair_time) {
                    Some((grid, time)) => {
                        let (weights, doubtful) = grid.weights(&freq_in, &freq_out);
                        left.push((doubtful.faint, Method::Exact, Route::Grid));
                        left.push((doubtful.canceled, Method::Exact, Route::Pairs));
                        let kind = Kind::Grid(Box::new(grid), inverses(weights));
                        (kind, time * cost::GRID_APPLY)
                    }
                    None => {
                        let all = (0, freq_in.len());
                        let kind = Kind::of_pairs(&problem, Window::Exact, pairs, room, |_| all)?;
                        (kind, pair_time)
                    }
                }
            }
            Method::Truncated => {
                let mut windows = problem.windows();
                range = windows.range;
                let pairs = windows.pairs;
                let pair_time = problem.planned_time(pairs, cost::DIRECT_CUT_PAIR, *room);
                left.push((take(&mut windows.empty), Method::Exact, Route::Fft));
                match problem.sliding(&mut windows, favor * pair_time) {
                    Some((sliding, time)) => {
                        let weights = sliding.weights(&freq_in, &freq_out);
                        let thin = sliding.thin(weights.iter().copied());
                        let thin = thin.into_iter().map(|(c, _, _)| c).collect();
                        left.push((thin, Method::Truncated, Route::Pairs));
                        let kind = Kind::Sliding(Box::new(sliding), inverses(weights));
                        (kind, time * cost::SLIDING_APPLY)
                    }
                    None => {
                        let range = |c: usize| (windows.low[c], windows.high[c]);
                        let kind = Kind::of_pairs(&problem, Window::Cut, pairs, room, range)?;
                        (kind, pair_time)
                    }
                }
            }
        };
        let isa = problem.isa;
        let mut patches = Vec::new();
        for (outputs, by, route) in left {
            if outputs.is_empty() {
                continue;
            }
            let freq_in = Arc::clone(&freq_in);
            if outputs.len() == freq_out.len() {
                // Nothing of this plan would remain.
                let plan = Plan::build(freq_in, freq_out, bandwidth, by, route, room)?;
                return Ok(Plan { method, ..plan });
            }
            let rest = outputs.iter().map(|&c| freq_out[c]).collect();
            let plan = Plan::build(freq_in, rest, bandwidth, by, route, room)?;
            patches.push((outputs, plan));
        }
        let time = time + patches.iter().map(|(_, plan)| plan.time).sum::<f64>();
        Ok(Plan {
            freq_in,
            freq_out,
            bandwidth,
            method,
            kind,
            patches,
            range,
            time,
            isa,
        })
    }

    pub fn apply(&self, signal: &[f64], cores: Cores) -> Result<Vec<f64>, KernelError> {
        if signal.len() != self.freq_in.len() {
            return Err(invalid(format!(
                "signal length ({}) must match freq_in ({})",
                signal.len(),
                self.freq_in.len()
            )));
        }
        let mut out = zeros(self.freq_out.len())?;
        self.apply_rows(signal, &mut out, cores.workers(self.time))?;
        Ok(out)
    }

    /// Smooths each of the `n_rows` signals of `n_cols` samples in `signals`.
    /// Every row of the result is what [`Plan::apply`] gives for that signal.
    pub fn apply_many(
        &self,
        signals: &[f64],
        n_rows: usize,
        n_cols: usize,
        cores: Cores,
    ) -> Result<Vec<f64>, KernelError> {
        if n_cols != self.freq_in.len() {
            return Err(invalid(format!(
                "signals has {} columns but freq_in has length {}",
                n_cols,
                self.freq_in.len()
            )));
        }
        let n_out = self.freq_out.len();
        let mut flat = zeroed_output(n_rows, n_out)?;
        let workers = cores.workers(self.time * n_rows as f64);
        if n_rows <= 1 || workers == 1 {
            self.apply_rows(signals, &mut flat, workers)?;
            return Ok(flat);
        }
        // Up to four signals share work, but only if every core has a task.
        let rows = if n_rows >= 4 * workers { 4 } else { 1 };
        let tasks = signals
            .chunks(rows * n_cols)
            .zip(flat.chunks_mut(rows * n_out))
            .collect();
        let failed = OnceLock::new();
        for_each(workers, tasks, |(signals, out)| {
            if let Err(error) = self.apply_rows(signals, out, 1) {
                // One of them is enough.
                let _ = failed.set(error);
            }
        });
        failed.into_inner().map_or(Ok(flat), Err)
    }

    /// The samples that output `c` sees.
    fn window(&self, c: usize) -> (usize, usize) {
        let (low, high) = match &self.kind {
            Kind::Grid(..) => (0, 0),
            Kind::Sliding(sliding, _) => sliding.window(c),
            Kind::Stored(rows) => (rows.low[c], rows.low[c] + rows.start[c + 1] - rows.start[c]),
            Kind::Direct(direct) => match direct.outputs.binary_search_by_key(&c, |o| o.0) {
                Ok(at) => (direct.outputs[at].1, direct.outputs[at].2),
                Err(_) => (0, 0),
            },
        };
        seen(low, high, self.freq_in.len())
    }

    /// `out` gets one row of outputs for every row of samples in `signals`.
    fn apply_rows(
        &self,
        signals: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> Result<(), KernelError> {
        let (n_in, n_out) = (self.freq_in.len(), self.freq_out.len());
        // Up to four rows share work. More would only take memory.
        let fours = signals.chunks(4 * n_in).zip(out.chunks_mut(4 * n_out));
        for (signals, out) in fours {
            let settled = self.apply_few(signals, out, workers)?;
            let rows = signals.chunks(n_in).zip(out.chunks_mut(n_out));
            for ((signal, out), _) in rows.zip(settled).filter(|(_, settled)| !settled) {
                let window = |c| self.window(c);
                let view = View {
                    range: self.range,
                    window: match self.method {
                        Method::Exact => None,
                        Method::Truncated => Some(&window),
                    },
                };
                settle(self.isa, signal, out, view, |signal, out| {
                    self.apply_few(signal, out, workers).map(drop)
                })?;
            }
        }
        Ok(())
    }

    /// [`Plan::apply_rows`] for up to four rows. Returns for each whether
    /// [`settle`] is known to change nothing.
    fn apply_few(
        &self,
        signals: &[f64],
        out: &mut [f64],
        workers: usize,
    ) -> Result<[bool; 4], KernelError> {
        let (n_in, n_out) = (self.freq_in.len(), self.freq_out.len());
        let mut settled = [false; 4];
        let (freq_in, freq_out) = (&self.freq_in[..], &self.freq_out[..]);
        let row = |r: usize| &signals[r * n_in..(r + 1) * n_in];
        match &self.kind {
            Kind::Stored(rows) => {
                for (r, out) in out.chunks_mut(n_out).enumerate() {
                    rows.apply(self.isa, row(r), out);
                }
            }
            Kind::Direct(direct) => {
                for (r, out) in out.chunks_mut(n_out).enumerate() {
                    direct
                        .smooth(freq_out, row(r), out, workers)
                        .expect("checked when the plan was built");
                }
            }
            Kind::Grid(grid, factor) => {
                for (pair, out) in out.chunks_mut(2 * n_out).enumerate() {
                    let r = 2 * pair;
                    if out.len() == 2 * n_out {
                        let (a, b) = out.split_at_mut(n_out);
                        let signals = [row(r), row(r + 1)];
                        let pair = grid.apply_pair(freq_in, freq_out, factor, signals, [a, b]);
                        settled[r..r + 2].copy_from_slice(&pair);
                    } else {
                        settled[r] = grid.apply(freq_in, freq_out, factor, row(r), out, workers);
                    }
                }
            }
            Kind::Sliding(sliding, factor) => {
                let mut rows = out.chunks_mut(n_out);
                if let [Some(a), Some(b), Some(c), Some(d)] = [(); 4].map(|_| rows.next()) {
                    let signals = [row(0), row(1), row(2), row(3)];
                    let out = [a, b, c, d];
                    sliding.apply_four(freq_in, freq_out, factor, signals, out);
                } else {
                    for (r, out) in out.chunks_mut(n_out).enumerate() {
                        sliding.apply(freq_in, freq_out, factor, row(r), out, workers);
                    }
                }
            }
        }
        for (outputs, plan) in &self.patches {
            settled = [false; 4];
            let mut rest = zeroed_output(out.len() / n_out, outputs.len())?;
            plan.apply_few(signals, &mut rest, workers)?;
            for (out, rest) in out.chunks_mut(n_out).zip(rest.chunks(outputs.len())) {
                for (&c, value) in outputs.iter().zip(rest) {
                    out[c] = *value;
                }
            }
        }
        Ok(settled)
    }
}

/// `count` zeros, or `MemoryError` instead of an abort when they do not fit.
pub fn zeros(count: usize) -> Result<Vec<f64>, KernelError> {
    zeros_or(count, || {
        format!("could not allocate {count} numbers to smooth a spectrum")
    })
}

fn zeros_or(count: usize, message: impl Fn() -> String) -> Result<Vec<f64>, KernelError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<f64>(count).map_err(|_| KernelError::Memory(message()))?;
    // SAFETY: the layout is not empty. A `Vec` frees with the same layout, and
    // eight zero bytes are the number zero.
    unsafe {
        let start = alloc_zeroed(layout).cast::<f64>();
        if start.is_null() {
            return Err(KernelError::Memory(message()));
        }
        Ok(Vec::from_raw_parts(start, count, count))
    }
}

/// A zeroed `n_rows * n_out` result. `n_out` does not depend on the input width,
/// so this can be far larger than anything the caller passed in.
fn zeroed_output(n_rows: usize, n_out: usize) -> Result<Vec<f64>, KernelError> {
    let count = n_rows.saturating_mul(n_out);
    zeros_or(count, || {
        format!(
            "could not allocate {n_rows} rows of {n_out} output frequencies; pass fewer rows per \
             call or fewer output frequencies"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, with logarithms taken relative to the output, which
    /// loses less than differences of logarithms do.
    fn reference(
        freq_in: &[f64],
        freq_out: &[f64],
        signal: &[f64],
        bandwidth: f64,
        method: Method,
    ) -> Vec<f64> {
        let at = |fc: f64, reach: f64| {
            let (mut total, mut sum) = (0.0, 0.0);
            for (f, s) in freq_in.iter().zip(signal) {
                let x = bandwidth * (f / fc).log10();
                if x.abs() <= reach {
                    let weight = if x == 0.0 { 1.0 } else { (x.sin() / x).powi(4) };
                    total += weight * s;
                    sum += weight;
                }
            }
            total / sum
        };
        let reach = match method {
            Method::Exact => f64::INFINITY,
            Method::Truncated => 3.0 + 1e-12,
        };
        freq_out
            .iter()
            .map(|&fc| {
                Some(at(fc, reach))
                    .filter(|v| v.is_finite())
                    .unwrap_or_else(|| at(fc, f64::INFINITY))
            })
            .collect()
    }

    fn wave(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 1.0 + ((i * 7919) % 101) as f64 / 50.0)
            .collect()
    }

    fn assert_close(found: &[f64], expected: &[f64], tolerance: f64, label: &str) {
        assert_eq!(found.len(), expected.len());
        for (c, (a, b)) in found.iter().zip(expected).enumerate() {
            assert!(
                (a / b - 1.0).abs() < tolerance,
                "{label}: {a} != {b} at {c}"
            );
        }
    }

    type Axes = (&'static str, Vec<f64>, Vec<f64>);

    fn axes() -> Vec<Axes> {
        let linear: Vec<f64> = (1..=700).map(|i| f64::from(i) * 0.02).collect();
        let log: Vec<f64> = (0..300).map(|i| 0.05 * 1.02f64.powi(i)).collect();
        let mut gaps = linear.clone();
        gaps.drain(5..60);
        gaps.drain(300..310);
        vec![
            ("linear", linear.clone(), linear.clone()),
            ("log", log.clone(), log.clone()),
            ("linear to log", linear.clone(), log.clone()),
            ("gaps to linear", gaps, linear.clone()),
            ("one sample", vec![2.0], log.clone()),
            ("one output", linear.clone(), vec![3.3]),
            ("outputs outside", linear, vec![1e-4, 1e-3, 1.0, 500.0, 5e4]),
        ]
    }

    #[test]
    fn both_methods_match_the_definition() {
        for (name, freq_in, freq_out) in axes() {
            let signal = wave(freq_in.len());
            for method in [Method::Exact, Method::Truncated] {
                for bandwidth in [0.5, 6.0, 40.0, 188.5, 5000.0] {
                    let expected = reference(&freq_in, &freq_out, &signal, bandwidth, method);
                    let label = format!("{name} {method:?} b={bandwidth}");
                    let smooth = |cores| {
                        smooth_signal(
                            &freq_in,
                            &freq_out,
                            &signal,
                            bandwidth,
                            method,
                            Cores::AtMost(cores),
                        )
                        .unwrap()
                    };
                    let one = smooth(1);
                    assert_close(&one, &expected, 1e-9, &label);
                    assert_eq!(one, smooth(4), "{label}");
                    let plan =
                        Plan::new(freq_in[..].into(), freq_out[..].into(), bandwidth, method)
                            .unwrap();
                    assert_close(
                        &plan.apply(&signal, Cores::AtMost(1)).unwrap(),
                        &expected,
                        1e-9,
                        &label,
                    );
                }
            }
        }
    }

    /// The fast and the direct implementation, each forced, on every
    /// instruction set.
    #[test]
    fn implementations_agree() {
        for (name, freq_in, freq_out) in axes() {
            let signal = wave(freq_in.len());
            for isa in Isa::all() {
                for bandwidth in [3.0, 40.0, 188.5] {
                    let mut problem = Problem::new(&freq_in, &freq_out, bandwidth);
                    problem.isa = isa;
                    let all = (0..freq_out.len()).map(|c| (c, 0, freq_in.len())).collect();
                    let mut direct = vec![0.0; freq_out.len()];
                    problem
                        .direct(Window::Exact, all, &signal, &mut direct, 1)
                        .unwrap();
                    for route in [Route::Fft, Route::Grid] {
                        let (grid, _) = problem.grid(route, f64::INFINITY).unwrap();
                        let mut fast = vec![0.0; freq_out.len()];
                        let (doubtful, _) = grid.smooth(&freq_in, &freq_out, &signal, &mut fast, 1);
                        let left = [doubtful.faint, doubtful.canceled].concat();
                        for c in (0..freq_out.len()).filter(|c| !left.contains(c)) {
                            let error = (fast[c] / direct[c] - 1.0).abs();
                            let label = format!("{name} {isa:?} {route:?} b={bandwidth} {c}");
                            assert!(error < 1e-10, "{label}: {error:e}");
                        }
                    }
                }
            }
        }
    }

    /// Samples of a logarithmic axis that lie on the cut are inside the window,
    /// however their frequencies were rounded.
    #[test]
    fn samples_on_the_cut_are_inside() {
        for (per_decade, bandwidth, steps) in [(400, 40.0, 30), (200, 20.0, 30), (1000, 188.5, 15)]
        {
            let freq: Vec<f64> = (-3 * per_decade..3 * per_decade)
                .map(|i| 10f64.powf(f64::from(i) / f64::from(per_decade)))
                .collect();
            let windows = Problem::new(&freq, &freq, bandwidth).windows();
            for c in 0..freq.len() {
                assert_eq!(windows.low[c], c.saturating_sub(steps), "{bandwidth} {c}");
                assert_eq!(windows.high[c], freq.len().min(c + steps + 1));
            }
        }
        // The next sample beyond is outside, however close.
        for (excess, inside) in [(0.0, 1), (4e-15, 1), (3e-14, 0), (1e-12, 0), (1e-11, 0)] {
            for fc in [1.0, 0.037, 911.0] {
                let ratio = 10f64.powf(3.0 / 40.0) * (1.0 + excess);
                for sample in [fc * ratio, fc / ratio] {
                    let windows = Problem::new(&[sample], &[fc], 40.0).windows();
                    assert_eq!(windows.pairs, f64::from(inside), "{excess} {fc} {sample}");
                }
            }
        }
        // Frequencies with few digits: products with them round to the next one.
        let small = [10.0, 11.0, 12.0].map(|f| f * 5e-324);
        let windows = Problem::new(&small, &small, 40.0).windows();
        assert_eq!(windows.low, [0, 0, 1]);
        assert_eq!(windows.high, [2, 3, 3]);
        let small = [16.0, 19.0].map(|f| f * 5e-324);
        let windows = Problem::new(&small, &small, 40.0).windows();
        assert_eq!((windows.low, windows.high), (vec![0, 0], vec![2, 2]));
        // Windows that almost reach from the smallest float to the largest, and
        // some that reach further.
        for (freq_in, fc, decades, low, high) in [
            ([5e-324, 1e-300], 7.83e301, 625.0, 1, 2),
            ([1e-320, 1e-300], 1e308, 620.0, 1, 2),
            ([1e300, 1e308], 1e-320, 625.0, 0, 1),
            ([1e-300, 1e308], 1.0, 625.0, 0, 2),
            ([5e-324, 1.7e308], 1e308, 1e4, 0, 2),
            ([5e-324, 1.7e308], 5e-324, 1e300, 0, 2),
        ] {
            let windows = Problem::new(&freq_in, &[fc], 3.0 / decades).windows();
            assert_eq!((windows.low[0], windows.high[0]), (low, high), "{fc}");
        }
    }

    /// Outputs between the lowest samples of a linear axis see most samples from
    /// afar, but a grid with an FFT is accurate enough for them.
    #[test]
    fn ordinary_outputs_need_no_second_look() {
        let freq: Vec<f64> = (1..=15_000).map(|i| f64::from(i) / 300.0).collect();
        let signal = wave(freq.len());
        for outputs in [418, 4177] {
            let step = 15_000f64.ln() / f64::from(outputs - 1);
            let freq_out: Vec<f64> = (0..outputs)
                .map(|i| freq[0] * (f64::from(i) * step).exp())
                .collect();
            for bandwidth in [20.0, 40.0, 100.0, 188.5] {
                let problem = Problem::new(&freq, &freq_out, bandwidth);
                let (grid, _) = problem.grid(Route::Fft, f64::INFINITY).unwrap();
                assert!(grid.uses_fft());
                let mut out = vec![0.0; freq_out.len()];
                let (doubtful, settled) = grid.smooth(&freq, &freq_out, &signal, &mut out, 1);
                assert!(settled && doubtful.canceled.is_empty(), "{bandwidth}");
                assert!(
                    bandwidth > 188.0 || doubtful.faint.is_empty(),
                    "{bandwidth}"
                );
            }
        }
    }

    /// Outputs that see many samples near a zero of the window, or from far away.
    #[test]
    fn outputs_with_tiny_weights_match_the_definition() {
        let band: Vec<f64> = (0..20_000)
            .map(|i| 3.0 * (1.0 + 5e-9 * f64::from(i)))
            .collect();
        let zeros = |bandwidth: f64| -> Vec<f64> {
            (-40..=40)
                .map(|i| {
                    3.0 * 10f64.powf((3.0 * std::f64::consts::PI + f64::from(i) * 1e-2) / bandwidth)
                })
                .collect()
        };
        let wide: Vec<f64> = (0..3000).map(|i| 1.0 + f64::from(i) * 3e-3).collect();
        let far: Vec<f64> = (0..3000).map(|i| 300.0 * 1.001f64.powi(i)).collect();
        let cases = [
            (&band, zeros(40.0), 40.0),
            (&band, zeros(188.5), 188.5),
            (&wide, far, 1000.0),
        ];
        for (freq_in, freq_out, bandwidth) in cases {
            let signal = wave(freq_in.len());
            let expected = reference(freq_in, &freq_out, &signal, bandwidth, Method::Exact);
            let cores = Cores::AtMost(1);
            let method = Method::Exact;
            let found =
                smooth_signal(freq_in, &freq_out, &signal, bandwidth, method, cores).unwrap();
            assert_close(&found, &expected, 3e-10, "smooth");
            let plan =
                Plan::new(freq_in[..].into(), freq_out[..].into(), bandwidth, method).unwrap();
            assert_close(
                &plan.apply(&signal, cores).unwrap(),
                &expected,
                3e-10,
                "plan",
            );
        }
    }

    /// More weights than a plan may store, and no fast method for them.
    #[test]
    fn plans_too_large_to_store_sum_for_every_signal() {
        let samples = 100_000;
        let wide: Vec<f64> = (0..samples).map(|i| 0.01 + f64::from(i) * 1e-3).collect();
        let band: Vec<f64> = (0..samples).map(|i| 1.0 + f64::from(i) * 1e-9).collect();
        let at_zero = 10f64.powf(std::f64::consts::PI / 40.0);
        let signal = wave(wide.len());
        for (freq_in, factor, bandwidth) in [(&wide, 1.0, 1e6), (&band, at_zero, 40.0)] {
            let freq_out: Vec<f64> = freq_in.iter().step_by(900).map(|f| f * factor).collect();
            let plan = Plan::new(
                freq_in[..].into(),
                freq_out[..].into(),
                bandwidth,
                Method::Exact,
            )
            .unwrap();
            let kinds = [&plan.kind]
                .into_iter()
                .chain(plan.patches.iter().map(|p| &p.1.kind));
            assert!(kinds
                .into_iter()
                .any(|kind| matches!(kind, Kind::Direct(_))));
            let smooth = |cores| {
                let cores = Cores::AtMost(cores);
                smooth_signal(freq_in, &freq_out, &signal, bandwidth, Method::Exact, cores)
            };
            let one = plan.apply(&signal, Cores::AtMost(1)).unwrap();
            assert_close(&one, &smooth(1).unwrap(), 1e-11, "plan");
            assert_eq!(one, plan.apply(&signal, Cores::AtMost(3)).unwrap());
            let rows = [&signal[..], &signal[..]].concat();
            let many = plan
                .apply_many(&rows, 2, signal.len(), Cores::AtMost(2))
                .unwrap();
            assert_eq!(many, [&one[..], &one[..]].concat());
        }
        let far: Vec<f64> = (0..100).map(|i| 1e300 * (1.0 + f64::from(i))).collect();
        let plan = Plan::new(band[..].into(), far[..].into(), 1e306, Method::Exact);
        assert!(matches!(plan, Err(KernelError::Invalid(m)) if m.contains("summed to zero")));
    }

    /// Weights stored by a plan and the plans of its patches.
    fn stored(plan: &Plan) -> usize {
        let own = match &plan.kind {
            Kind::Stored(rows) => rows.values.len(),
            _ => 0,
        };
        own + plan.patches.iter().map(|p| stored(&p.1)).sum::<usize>()
    }

    #[test]
    fn a_plan_and_its_patches_share_the_room_for_weights() {
        // Half of the outputs have an empty window, and either half could store
        // nearly as many weights as a whole plan may.
        let freq_in: Vec<f64> = (0..2800).map(|i| 1.0 + f64::from(i) * 3e-10).collect();
        let far = freq_in.iter().map(|f| 1000.0 * f);
        let freq_out: Vec<f64> = freq_in.iter().copied().chain(far).collect();
        let plan = Plan::new(
            freq_in[..].into(),
            freq_out[..].into(),
            1e6,
            Method::Truncated,
        )
        .unwrap();
        assert_eq!(stored(&plan), 2800 * 2800);
        assert!(matches!(plan.patches[0].1.kind, Kind::Direct(_)));
        let signal = wave(freq_in.len());
        let out = plan.apply(&signal, Cores::AtMost(1)).unwrap();
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        assert!((mean(&out[..2800]) - mean(&signal)).abs() < 0.1);
        assert!((mean(&out[2800..]) - mean(&signal)).abs() < 0.1);
    }

    /// Where stored weights and a fast method take about as long for one signal,
    /// the fast method is better for a batch, and its plan is ready much sooner.
    #[test]
    fn plans_favor_the_fast_methods() {
        let log = |n: i32| (0..n).map(move |i| 0.01 * 1e4f64.powf(f64::from(i) / f64::from(n - 1)));
        let linear = |n: i32| (0..n).map(move |i| 0.05 + f64::from(i) * 49.95 / f64::from(n - 1));
        for (freq, bandwidth, method) in [
            (linear(316).collect::<Vec<f64>>(), 40.0, Method::Exact),
            (log(550).collect(), 100.0, Method::Exact),
            (log(700).collect(), 188.5, Method::Exact),
            (linear(1200).collect(), 40.0, Method::Truncated),
            (log(3500).collect(), 40.0, Method::Truncated),
        ] {
            let freq: Arc<[f64]> = freq.into();
            let plan = Plan::new(Arc::clone(&freq), freq, bandwidth, method).unwrap();
            assert_eq!(stored(&plan), 0, "{bandwidth} {method:?}");
        }
    }

    /// Outputs that a grid leaves to another plan can come out negative there.
    #[test]
    fn patched_outputs_do_not_turn_negative() {
        let freq_in: Vec<f64> = (0..20_000).map(|i| 1.0 + f64::from(i) * 4.5e-4).collect();
        let mut signal = vec![0.0; freq_in.len()];
        let mut patches = 0;
        for i in 0..60 {
            // One sample is not zero. Half of the outputs are next to it, and the
            // others are far away, around a zero of its window.
            let at = 7 + 331 * i;
            signal[at] = 1.0;
            let turns = (150 + i) as f64 * std::f64::consts::PI;
            let freq_out: Vec<f64> = [1.0, 10f64.powf(turns / 188.5)]
                .into_iter()
                .flat_map(|far| (-150..150).map(move |k| far * (1.0 + 1e-9 * f64::from(k))))
                .map(|ratio| freq_in[at] * ratio)
                .collect();
            let (axis, out): (Arc<[f64]>, Arc<[f64]>) = (freq_in[..].into(), freq_out[..].into());
            let plan = Plan::new(axis, out, 188.5, Method::Exact).unwrap();
            let on_a_grid = |p: &&(Vec<usize>, Plan)| matches!(p.1.kind, Kind::Grid(..));
            patches += plan.patches.iter().filter(on_a_grid).count();
            let cores = Cores::AtMost(1);
            let smooth =
                smooth_signal(&freq_in, &freq_out, &signal, 188.5, Method::Exact, cores).unwrap();
            for value in [smooth, plan.apply(&signal, cores).unwrap()].concat() {
                assert!(value >= 0.0, "{i} {value}");
            }
            signal[at] = 0.0;
        }
        assert!(patches >= 60);
    }

    #[test]
    fn a_patch_for_every_output_replaces_the_plan() {
        let freq_out: Arc<[f64]> = [5.0, 5.5, 6.0].into();
        for method in [Method::Truncated, Method::Exact] {
            let plan = Plan::new([1.0, 2.0].into(), Arc::clone(&freq_out), 40.0, method).unwrap();
            assert!(plan.patches.is_empty());
            assert_eq!((plan.method, stored(&plan)), (method, 6));
        }
    }

    #[test]
    fn cores_are_counted_again() {
        assert_eq!(recent_cores(), available_cores());
        let available = available_cores() as isize;
        assert!(Cores::new(Some(available)).is_ok());
        assert!(Cores::new(Some(available + 1)).is_err());
    }

    #[test]
    fn rows_of_a_batch_equal_single_signals() {
        let signals = wave(7 * 700);
        for (name, freq_in, freq_out) in axes() {
            let n = freq_in.len();
            for method in [Method::Exact, Method::Truncated] {
                for bandwidth in [5.0, 40.0, 188.5] {
                    let plan =
                        Plan::new(freq_in[..].into(), freq_out[..].into(), bandwidth, method)
                            .unwrap();
                    for rows in [0, 1, 2, 7] {
                        for cores in [1, 3] {
                            let flat = plan
                                .apply_many(&signals[..rows * n], rows, n, Cores::AtMost(cores))
                                .unwrap();
                            for r in 0..rows {
                                let one = plan
                                    .apply(&signals[r * n..(r + 1) * n], Cores::AtMost(cores))
                                    .unwrap();
                                let row = &flat[r * freq_out.len()..(r + 1) * freq_out.len()];
                                assert_eq!(row, one, "{name} {method:?} b={bandwidth} row {r}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_quiet_band_is_not_disturbed_by_a_loud_one() {
        // Twelve decades of amplitude across the axis.
        let freq: Vec<f64> = (1..=4000).map(|i| f64::from(i) * 0.01).collect();
        let signal: Vec<f64> = freq
            .iter()
            .map(|f| 1.0 / (1.0 + (f / 0.4).powi(6)))
            .collect();
        for bandwidth in [40.0, 188.5] {
            let expected = reference(&freq, &freq, &signal, bandwidth, Method::Exact);
            let found = smooth_signal(
                &freq,
                &freq,
                &signal,
                bandwidth,
                Method::Exact,
                Cores::AtMost(1),
            )
            .unwrap();
            assert_close(&found, &expected, 1e-10, "quiet band");
        }
    }

    #[test]
    fn a_window_of_zeros_is_an_error() {
        // So far away that the distance overflows.
        let error = smooth_signal(
            &[1.0],
            &[1e300],
            &[1.0],
            1e306,
            Method::Exact,
            Cores::AtMost(1),
        );
        assert!(matches!(error, Err(KernelError::Invalid(m)) if m.contains("summed to zero")));
    }

    #[test]
    fn bad_axes_name_the_first_problem() {
        let check = |freq: &[f64]| validate_freq(freq, "freq_in").unwrap_err().to_string();
        assert_eq!(check(&[]), "freq_in must not be empty");
        assert_eq!(check(&[1.0, f64::NAN]), "freq_in[1] must be finite");
        assert_eq!(check(&[1.0, f64::INFINITY]), "freq_in[1] must be finite");
        assert_eq!(check(&[-1.0, 2.0]), "freq_in[0] must be positive, got -1");
        assert_eq!(check(&[1.0, 1.0]), "freq_in must be strictly increasing");
        // Every position, so vector and scalar comparisons both see it.
        for at in 1..40 {
            let mut freq: Vec<f64> = (1..=40).map(f64::from).collect();
            assert!(validate_freq(&freq, "freq_in").is_ok());
            freq[at] = freq[at - 1];
            assert_eq!(check(&freq), "freq_in must be strictly increasing");
            freq[at] = f64::NAN;
            assert_eq!(check(&freq), format!("freq_in[{at}] must be finite"));
        }
    }

    /// Measures what each factor of the speed contributes, for the README:
    ///
    /// ```text
    /// cargo test --release -- --ignored --nocapture time_each_factor
    /// ```
    ///
    /// With `RUSTFLAGS="-C no-vectorize-loops -C no-vectorize-slp"` the
    /// portable kernels are compiled without any SIMD instructions.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn time_each_factor() {
        fn best(runs: usize, mut run: impl FnMut()) -> f64 {
            let time = |_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            };
            (0..runs).map(time).fold(f64::INFINITY, f64::min)
        }
        let freq: Vec<f64> = (1..=15_000).map(|i| f64::from(i) / 300.0).collect();
        let signal = wave(freq.len());
        let mut out = vec![0.0; freq.len()];
        // The operations of pykooh: a logarithm and a sine for every pair.
        let plain = best(2, || {
            for (fc, value) in freq.iter().zip(&mut out) {
                let (mut total, mut sum) = (0.0, 0.0);
                for (f, s) in freq.iter().zip(&signal) {
                    let x = 40.0 * (f / fc).log10();
                    let weight = if f == fc { 1.0 } else { (x.sin() / x).powi(4) };
                    total += weight * s;
                    sum += weight;
                }
                *value = total / sum;
            }
        });
        println!("every pair as pykooh does it: {plain:.0} ms");
        // The same with one logarithm per sample.
        for isa in Isa::all() {
            let mut problem = Problem::new(&freq, &freq, 40.0);
            problem.isa = isa;
            let direct = best(3, || {
                let all = (0..freq.len()).map(|c| (c, 0, freq.len())).collect();
                problem
                    .direct(Window::Exact, all, &signal, &mut out, 1)
                    .unwrap();
            });
            let grid = best(1000, || {
                let (grid, _) = problem.grid(Route::Fft, f64::INFINITY).unwrap();
                grid.smooth(&freq, &freq, &signal, &mut out, 1);
            });
            println!("{isa:?}: every pair {direct:.0} ms, grid {grid:.4} ms");
        }
    }
}
