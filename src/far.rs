//! The part of the grid convolution beyond [`NEAR_REACH`] nodes, by FFT.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::grid::{kernel_at, NEAR_REACH};

/// Circular convolution with the far kernel at one transform length.
pub struct FarField {
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    /// Transform of the far kernel, over the length. Real, as the kernel is even.
    spectrum: Vec<f64>,
}

/// The smallest `2^k` or `3 * 2^k` that is at least `n`.
fn transform_length(n: usize) -> usize {
    let power = n.next_power_of_two();
    if power / 4 * 3 >= n {
        power / 4 * 3
    } else {
        power
    }
}

impl FarField {
    /// For grids of `nodes` nodes, long enough that nothing wraps around.
    /// Lengths up to 2^17 are kept for later calls; there are few of them.
    pub fn new(nodes: usize) -> Arc<Self> {
        const LONGEST_KEPT: usize = 1 << 17;
        static CACHE: OnceLock<Mutex<HashMap<usize, Arc<FarField>>>> = OnceLock::new();
        let length = transform_length(2 * nodes);
        if length > LONGEST_KEPT {
            return Arc::new(FarField::with_length(length));
        }
        let mut cache = CACHE
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = cache.entry(length);
        Arc::clone(entry.or_insert_with(|| Arc::new(FarField::with_length(length))))
    }

    fn with_length(length: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(length);
        let inverse = planner.plan_fft_inverse(length);
        let mut kernel: Vec<f64> = (0..length)
            .map(|k| k.min(length - k))
            .map(|l| if l < NEAR_REACH { 0.0 } else { kernel_at(l) })
            .collect();
        let mut transform = forward.make_output_vec();
        forward
            .process(&mut kernel, &mut transform)
            .expect("buffers have the planned lengths");
        let spectrum = transform.iter().map(|z| z.re / length as f64).collect();
        FarField {
            forward,
            inverse,
            spectrum,
        }
    }

    /// Adds the far convolution of `source` to `target`. Each grid gets its own
    /// transform, so its result does not depend on what else is smoothed.
    pub fn apply(&self, source: &[f64], target: &mut [f64]) {
        let mut values = self.forward.make_input_vec();
        let mut transform = self.forward.make_output_vec();
        let mut scratch = self.forward.make_scratch_vec();
        values[..source.len()].copy_from_slice(source);
        self.forward
            .process_with_scratch(&mut values, &mut transform, &mut scratch)
            .expect("buffers have the planned lengths");
        for (z, k) in transform.iter_mut().zip(&self.spectrum) {
            *z *= *k;
        }
        // The ends of a real signal's transform are real; rounding, or a NaN in
        // the source, can leave something else there.
        transform[0].im = 0.0;
        transform[self.spectrum.len() - 1].im = 0.0;
        scratch.resize(self.inverse.get_scratch_len(), Default::default());
        self.inverse
            .process_with_scratch(&mut transform, &mut values, &mut scratch)
            .expect("buffers have the planned lengths");
        for (sum, value) in target.iter_mut().zip(&values) {
            *sum += value;
        }
    }
}
