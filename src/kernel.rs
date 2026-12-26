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

use std::mem::take;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::cells::{cell_count, log_ratio, Cells};
use crate::direct::{dot, Positions, Window};
use crate::grid::Grid;
use crate::parallel::for_each;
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
        // Counting the cores reads the process's CPU quota from the file
        // system, which takes a fifth as long as smoothing a long record. So
        // remember the count, and only ask again about a larger one.
        static KNOWN: AtomicUsize = AtomicUsize::new(1);
        match n_cores {
            None => Ok(Cores::All),
            Some(n) if n < 1 => Err(bad_core_count(n, false)),
            Some(n) if n as usize <= KNOWN.load(Ordering::Relaxed) => Ok(Cores::AtMost(n as usize)),
            Some(n) => {
                let available = available_cores();
                KNOWN.store(available, Ordering::Relaxed);
                if n as usize <= available {
                    Ok(Cores::AtMost(n as usize))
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
    /// Part of the estimates above that is left once a plan exists.
    pub const APPLY: f64 = 0.5;
}

/// Beyond this many cells the grid would take more than about 200 MB.
const MOST_CELLS: f64 = 4_194_304.0;

/// A grid with an FFT is trusted down to this sum of weights per sample. An
/// output with less is far from most samples, and its sum of tiny weights would
/// show the rounding error of the FFT.
const LEAST_WEIGHT: f64 = 1e-10;
/// Every grid is trusted down to this fraction of the envelope `1 / x^4` of the
/// window at the nearest sample. An output with less only sees samples that lie
/// near zeros of the window, and the error of a grid is relative to the envelope.
const LEAST_OF_ENVELOPE: f64 = 1e-3;

/// Ways to sum over the full window. Each copes with smaller sums of weights
/// than the one before, and takes longer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    Fft,
    Grid,
    Pairs,
}

impl Route {
    /// The route for outputs that `grid` cannot be trusted with.
    fn after(grid: &Grid) -> Route {
        if grid.uses_fft() {
            Route::Grid
        } else {
            Route::Pairs
        }
    }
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

    /// Time of direct sums over `pairs` pairs.
    fn direct_time(&self, pairs: f64, pair: f64) -> f64 {
        cost::DIRECT_VALUE * self.values() + pair * pairs
    }

    /// Time to apply `pairs` stored weights to one signal.
    fn stored_time(&self, pairs: f64) -> f64 {
        cost::STORED_WEIGHT * pairs + cost::STORED_OUTPUT * self.freq_out.len() as f64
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
        /// Half-width of the cut window in `x`. The excess keeps a sample that
        /// lands on the cut in exact arithmetic.
        const REACH: f64 = 3.0 + 1e-9;
        let (low, high) = windows(self.freq_in, self.freq_out, REACH / self.bandwidth);
        Windows {
            pairs: low.iter().zip(&high).map(|(a, b)| b - a).sum::<usize>() as f64,
            empty: (0..low.len()).filter(|&c| low[c] == high[c]).collect(),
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
        // Often a few outputs that see few samples: do not visit the others.
        let first = outputs.iter().map(|&(_, from, _)| from).min().unwrap_or(0);
        let end = outputs.iter().map(|&(_, _, to)| to).max().unwrap_or(0);
        let positions = self.positions((first, end));
        let mut means = vec![0.0; outputs.len()];
        let grain = outputs.len().div_ceil(8 * workers).max(1);
        let tasks = outputs.chunks(grain).zip(means.chunks_mut(grain)).collect();
        // The first output whose weights sum to zero.
        let failed = AtomicUsize::new(usize::MAX);
        for_each(workers, tasks, |(outputs, means)| {
            for (&(c, from, to), mean) in outputs.iter().zip(means) {
                let fc = self.freq_out[c];
                let [total, weight] = positions.sum(window, fc, signal, from, to);
                if weight <= 0.0 {
                    failed.fetch_min(c, Ordering::Relaxed);
                }
                *mean = total / weight;
            }
        });
        let failed = failed.into_inner();
        if failed < usize::MAX {
            return Err(self.zero_window(failed));
        }
        for ((c, _, _), mean) in outputs.into_iter().zip(means) {
            out[c] = mean;
        }
        Ok(())
    }

    fn zero_window(&self, c: usize) -> KernelError {
        invalid(format!(
            "the Konno-Ohmachi window at output frequency {} summed to zero",
            self.freq_out[c]
        ))
    }

    /// The sum of weights that the FFT of `grid`, if it has one, asks for.
    fn floor(&self, grid: &Grid) -> f64 {
        if grid.uses_fft() {
            LEAST_WEIGHT * self.freq_in.len() as f64
        } else {
            0.0
        }
    }

    /// Outputs whose sum of weights is too small for `grid`.
    fn faint(&self, grid: &Grid, weights: &[f64]) -> Vec<usize> {
        let floor = self.floor(grid);
        let enough = floor.max(LEAST_OF_ENVELOPE);
        // Almost always; without a branch per output, this is a vector loop.
        if weights.iter().fold(true, |all, &w| all & (w >= enough)) {
            return Vec::new();
        }
        let too_small = |&c: &usize| {
            let weight = weights[c];
            weight < floor
                || weight < LEAST_OF_ENVELOPE
                    && weight < LEAST_OF_ENVELOPE * self.envelope(self.freq_out[c])
        };
        (0..weights.len()).filter(too_small).collect()
    }

    /// `min(1, 1 / x^4)` at the sample nearest to `fc`.
    fn envelope(&self, fc: f64) -> f64 {
        let above = self.freq_in.partition_point(|&f| f < fc);
        let nearest = self.freq_in[above.saturating_sub(1)..]
            .iter()
            .take(2)
            .map(|&f| log_ratio(f, fc).abs())
            .fold(f64::INFINITY, f64::min);
        let x = nearest * self.bandwidth / std::f64::consts::LN_10;
        x.max(1.0).powi(-4)
    }

    fn smooth_exact(
        &self,
        signal: &[f64],
        out: &mut [f64],
        cores: Cores,
        route: Route,
    ) -> Result<(), KernelError> {
        let direct_time = self.direct_time(self.pairs(), cost::DIRECT_EXACT_PAIR);
        let Some((grid, time)) = self.grid(route, direct_time) else {
            let samples = self.freq_in.len();
            let outputs = (0..out.len()).map(|c| (c, 0, samples)).collect();
            let workers = cores.workers(direct_time);
            return self.direct(Window::Exact, outputs, signal, out, workers);
        };
        let workers = cores.workers(time);
        let (least, nodes) = grid.smooth(self.freq_in, self.freq_out, signal, out, workers);
        if least >= self.floor(&grid).max(LEAST_OF_ENVELOPE) {
            return Ok(());
        }
        let faint = self.faint(&grid, &grid.read_weights(&nodes, self.freq_out));
        self.smooth_some(faint, signal, out, cores, Route::after(&grid))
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
        let mut some = vec![0.0; freq_out.len()];
        self.at(&freq_out)
            .smooth_exact(signal, &mut some, cores, route)?;
        for (c, value) in outputs.into_iter().zip(some) {
            out[c] = value;
        }
        Ok(())
    }

    fn smooth_cut(&self, signal: &[f64], out: &mut [f64], cores: Cores) -> Result<(), KernelError> {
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
        self.smooth_some(windows.empty, signal, out, cores, Route::Fft)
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
    let mut out = vec![0.0; freq_out.len()];
    match method {
        Method::Exact => problem.smooth_exact(signal, &mut out, cores, Route::Fft)?,
        Method::Truncated => problem.smooth_cut(signal, &mut out, cores)?,
    }
    Ok(out)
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
    /// Estimated time per signal, in nanoseconds.
    time: f64,
    isa: Isa,
}

/// `1 / weight` for every output.
fn inverses(weights: Vec<f64>) -> Vec<f64> {
    weights.into_iter().map(|weight| 1.0 / weight).collect()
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
        Plan::build(freq_in, freq_out, bandwidth, method, Route::Fft)
    }

    /// `route` is the first to consider. [`Route::Pairs`] stores the weights,
    /// whatever that costs.
    fn build(
        freq_in: Arc<[f64]>,
        freq_out: Arc<[f64]>,
        bandwidth: f64,
        method: Method,
        route: Route,
    ) -> Result<Self, KernelError> {
        let problem = Problem::new(&freq_in, &freq_out, bandwidth);
        // Outputs left to another plan: which, by what method and route.
        let mut left: Vec<(Vec<usize>, Method, Route)> = Vec::new();
        // No estimate is below zero, so this rival rules the fast methods out.
        let rival = |stored_time: f64| {
            if route == Route::Pairs {
                0.0
            } else {
                stored_time / cost::APPLY
            }
        };
        let (kind, time) = match method {
            Method::Exact => {
                let stored_time = problem.stored_time(problem.pairs());
                match problem.grid(route, rival(stored_time)) {
                    Some((grid, time)) => {
                        let weights = grid.weights(&freq_in, &freq_out);
                        left.push((
                            problem.faint(&grid, &weights),
                            Method::Exact,
                            Route::after(&grid),
                        ));
                        let kind = Kind::Grid(Box::new(grid), inverses(weights));
                        (kind, time * cost::APPLY)
                    }
                    None => {
                        let all = (0, freq_in.len());
                        let rows = Rows::new(&problem, Window::Exact, |_| all)?;
                        (Kind::Stored(rows), stored_time)
                    }
                }
            }
            Method::Truncated => {
                let mut windows = problem.windows();
                let stored_time = problem.stored_time(windows.pairs);
                left.push((take(&mut windows.empty), Method::Exact, Route::Fft));
                match problem.sliding(&mut windows, rival(stored_time)) {
                    Some((sliding, time)) => {
                        let weights = sliding.weights(&freq_in, &freq_out);
                        let thin = sliding.thin(weights.iter().copied());
                        let thin = thin.into_iter().map(|(c, _, _)| c).collect();
                        left.push((thin, Method::Truncated, Route::Pairs));
                        let kind = Kind::Sliding(Box::new(sliding), inverses(weights));
                        (kind, time * cost::APPLY)
                    }
                    None => {
                        let range = |c: usize| (windows.low[c], windows.high[c]);
                        let rows = Rows::new(&problem, Window::Cut, range)?;
                        (Kind::Stored(rows), stored_time)
                    }
                }
            }
        };
        let isa = problem.isa;
        let mut patches = Vec::new();
        for (outputs, method, route) in left {
            if !outputs.is_empty() {
                let rest = outputs.iter().map(|&c| freq_out[c]).collect();
                let plan = Plan::build(Arc::clone(&freq_in), rest, bandwidth, method, route)?;
                patches.push((outputs, plan));
            }
        }
        let time = time + patches.iter().map(|(_, plan)| plan.time).sum::<f64>();
        Ok(Plan {
            freq_in,
            freq_out,
            bandwidth,
            method,
            kind,
            patches,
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
        let mut out = vec![0.0; self.freq_out.len()];
        self.apply_rows(signal, &mut out, cores.workers(self.time));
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
            self.apply_rows(signals, &mut flat, workers);
            return Ok(flat);
        }
        // Up to four signals share work, but only if every core has a task.
        let rows = if n_rows >= 4 * workers { 4 } else { 1 };
        let tasks = signals
            .chunks(rows * n_cols)
            .zip(flat.chunks_mut(rows * n_out))
            .collect();
        for_each(workers, tasks, |(signals, out)| {
            self.apply_rows(signals, out, 1)
        });
        Ok(flat)
    }

    /// `out` gets one row of outputs for every row of samples in `signals`.
    fn apply_rows(&self, signals: &[f64], out: &mut [f64], workers: usize) {
        let (n_in, n_out) = (self.freq_in.len(), self.freq_out.len());
        let (freq_in, freq_out) = (&self.freq_in[..], &self.freq_out[..]);
        let row = |r: usize| &signals[r * n_in..(r + 1) * n_in];
        match &self.kind {
            Kind::Stored(rows) => {
                for (r, out) in out.chunks_mut(n_out).enumerate() {
                    rows.apply(self.isa, row(r), out);
                }
            }
            Kind::Grid(grid, factor) => {
                for (pair, out) in out.chunks_mut(2 * n_out).enumerate() {
                    let r = 2 * pair;
                    if out.len() == 2 * n_out {
                        let (a, b) = out.split_at_mut(n_out);
                        grid.apply_pair(freq_in, freq_out, factor, [row(r), row(r + 1)], [a, b]);
                    } else {
                        grid.apply(freq_in, freq_out, factor, row(r), out, workers);
                    }
                }
            }
            Kind::Sliding(sliding, factor) => {
                for (four, out) in out.chunks_mut(4 * n_out).enumerate() {
                    let r = 4 * four;
                    let mut rows = out.chunks_mut(n_out);
                    if let [Some(a), Some(b), Some(c), Some(d)] = [(); 4].map(|_| rows.next()) {
                        let signals = [row(r), row(r + 1), row(r + 2), row(r + 3)];
                        sliding.apply_four(freq_in, freq_out, factor, signals, [a, b, c, d]);
                    } else {
                        for (k, out) in out.chunks_mut(n_out).enumerate() {
                            sliding.apply(freq_in, freq_out, factor, row(r + k), out, workers);
                        }
                    }
                }
            }
        }
        for (outputs, plan) in &self.patches {
            let mut rest = vec![0.0; out.len() / n_out * outputs.len()];
            plan.apply_rows(signals, &mut rest, workers);
            for (out, rest) in out.chunks_mut(n_out).zip(rest.chunks(outputs.len())) {
                for (&c, value) in outputs.iter().zip(rest) {
                    out[c] = *value;
                }
            }
        }
    }
}

/// A zeroed `n_rows * n_out` result, or `MemoryError` instead of an abort when
/// it does not fit. `n_out` does not depend on the input width, so this can be
/// far larger than anything the caller passed in.
fn zeroed_output(n_rows: usize, n_out: usize) -> Result<Vec<f64>, KernelError> {
    let too_large = |bytes: String| {
        KernelError::Memory(format!(
            "could not allocate {bytes} bytes for a result of {n_rows} rows and {n_out} output \
             frequencies; pass fewer rows per call or fewer output frequencies"
        ))
    };
    let len = n_rows
        .checked_mul(n_out)
        .ok_or_else(|| too_large("more than usize::MAX".to_string()))?;
    let mut flat = Vec::new();
    flat.try_reserve_exact(len)
        .map_err(|_| too_large(len.saturating_mul(std::mem::size_of::<f64>()).to_string()))?;
    flat.resize(len, 0.0);
    Ok(flat)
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
            Method::Truncated => 3.0 + 1e-9,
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
                        grid.smooth(&freq_in, &freq_out, &signal, &mut fast, 1);
                        let faint = problem.faint(&grid, &grid.weights(&freq_in, &freq_out));
                        for c in (0..freq_out.len()).filter(|c| !faint.contains(c)) {
                            let error = (fast[c] / direct[c] - 1.0).abs();
                            let label = format!("{name} {isa:?} {route:?} b={bandwidth} {c}");
                            assert!(error < 1e-10, "{label}: {error:e}");
                        }
                    }
                }
            }
        }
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
        // Not at a zero of the sine, where the weight comes out near 1e-60, but
        // so far away that it underflows.
        let error = smooth_signal(
            &[1.0],
            &[1e300],
            &[1.0],
            1e82,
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
