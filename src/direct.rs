//! Direct sums over (sample, output) pairs.
//!
//! These are the definition of both methods, evaluated pair by pair. They win
//! on small problems, where setting up the fast methods costs more than the
//! sums, and at extreme bandwidths, where the grid would hardly be used.

use std::f64::consts::LN_10;

use crate::cells::{ends, log_ratio};
use crate::simd::{multiversion, Isa, Simd};

/// `x = b log10(f / reference)` of every sample. Only differences of `x`
/// matter, and a reference near the middle of the axis keeps the values, and so
/// their rounding errors, small.
///
/// On an axis longer than [`LONGEST_AXIS`] in `x`, even those errors are too
/// large. Then `x` holds the frequencies, and every pair takes a logarithm.
pub struct Positions {
    x: Vec<f64>,
    /// The sample `x` starts at.
    first: usize,
    /// `x` per log frequency ratio.
    scale: f64,
    reference: f64,
    long: bool,
    isa: Isa,
}

/// Longer axes would lose more than nine digits of `x`. The grid never gets
/// that far, so this takes a bandwidth in the millions.
const LONGEST_AXIS: f64 = 1e7;

/// Which samples an output sums over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Window {
    /// Any range of samples.
    Exact,
    /// Samples within 3 of the output, where a polynomial gives the sine.
    Cut,
}

/// Whether direct sums take a logarithm for every pair, which costs far more.
pub fn is_long(freq_in: &[f64], freq_out: &[f64], bandwidth: f64) -> bool {
    let (low, high) = ends(freq_in, freq_out);
    bandwidth / LN_10 * log_ratio(high, low) > LONGEST_AXIS
}

impl Positions {
    /// Positions of the samples `first..end`, the only ones later calls may
    /// name.
    pub fn new(
        isa: Isa,
        freq_in: &[f64],
        freq_out: &[f64],
        bandwidth: f64,
        (first, end): (usize, usize),
    ) -> Self {
        let (low, high) = ends(freq_in, freq_out);
        let mut positions = Positions {
            x: Vec::new(),
            first,
            scale: bandwidth / LN_10,
            reference: low.sqrt() * high.sqrt(),
            long: is_long(freq_in, freq_out, bandwidth),
            isa,
        };
        let samples = freq_in[first..end].iter();
        positions.x = samples.map(|&f| positions.of(f)).collect();
        positions
    }

    fn of(&self, frequency: f64) -> f64 {
        if self.long {
            frequency
        } else {
            self.scale * log_ratio(frequency, self.reference)
        }
    }

    /// The weights at `fc` of the ascending frequencies `freq` on a long axis, up
    /// to a common factor. It keeps the largest weights near one: the fourth power
    /// of a distance can be too small for a float64.
    fn long_weights<'a>(&'a self, freq: &'a [f64], fc: f64) -> impl Iterator<Item = f64> + 'a {
        let distance = move |f: f64| self.scale * log_ratio(f, fc);
        let above = freq.partition_point(|&f| f < fc);
        let nearest = freq[above.max(1) - 1..freq.len().min(above + 1)].iter();
        let nearest = nearest.map(|&f| distance(f).abs());
        let nearest = nearest.fold(f64::INFINITY, f64::min).max(1.0);
        freq.iter().map(move |&f| {
            let t = distance(f);
            if t == 0.0 {
                1.0
            } else if t.is_finite() {
                (t.sin() * (nearest / t)).powi(4)
            } else {
                0.0
            }
        })
    }

    /// `(sum of weight * signal, sum of weight)` at output frequency `fc` over
    /// the samples `from..to`, both times the same number.
    pub fn sum(&self, window: Window, fc: f64, signal: &[f64], from: usize, to: usize) -> [f64; 2] {
        let x = &self.x[from - self.first..to - self.first];
        let signal = &signal[from..to];
        let y = self.of(fc);
        if self.long {
            let mut sums = [0.0; 2];
            for (weight, s) in self.long_weights(x, fc).zip(signal) {
                sums[0] += weight * s;
                sums[1] += weight;
            }
            return sums;
        }
        match window {
            Window::Exact => sum_exact(self.isa, x, signal, y),
            Window::Cut => sum_cut(self.isa, x, signal, y),
        }
    }

    /// The weights of the samples `from..to` at output frequency `fc`, times the
    /// same number.
    pub fn weights(&self, window: Window, fc: f64, from: usize, to: usize, weights: &mut [f64]) {
        let x = &self.x[from - self.first..to - self.first];
        let y = self.of(fc);
        if self.long {
            for (weight, value) in weights.iter_mut().zip(self.long_weights(x, fc)) {
                *weight = value;
            }
            return;
        }
        match window {
            Window::Exact => weights_exact(self.isa, x, y, weights),
            Window::Cut => weights_cut(self.isa, x, y, weights),
        }
    }
}

/// `sin(r) / r` as a polynomial in `r^2`: enough Taylor terms for `|r| <= 3`.
const SINC: [f64; 13] = {
    let mut terms = [1.0; 13];
    let mut k = 1;
    while k < 13 {
        terms[k] = -terms[k - 1] / ((2 * k) * (2 * k + 1)) as f64;
        k += 1;
    }
    terms
};
/// Terms of `SINC` needed for `|r| <= pi/2`.
const REDUCED_TERMS: usize = 11;

multiversion! {
    fn sum_exact = sum_body::<false>(x: &[f64], signal: &[f64], y: f64) -> [f64; 2];
    fn sum_cut = sum_body::<true>(x: &[f64], signal: &[f64], y: f64) -> [f64; 2];
    fn weights_exact = weights_body::<false>(x: &[f64], y: f64, weights: &mut [f64]);
    fn weights_cut = weights_body::<true>(x: &[f64], y: f64, weights: &mut [f64]);
    /// Dot product of stored weights with samples.
    pub fn dot = dot_body(weights: &[f64], signal: &[f64]) -> f64;
}

/// `(sin(t) / t)^4`.
#[inline(always)]
unsafe fn weight<S: Simd, const CUT: bool>(t: S::V) -> S::V {
    if CUT {
        let sinc = sinc::<S>(t, SINC.len());
        let square = S::mul(sinc, sinc);
        return S::mul(square, square);
    }
    // sin(t)^4 has period pi: reduce t to r in [-pi/2, pi/2], and
    // sin(t) / t = sin(r) / r * r / t up to the sign.
    let turns = S::round(S::mul(t, S::splat(std::f64::consts::FRAC_1_PI)));
    let r = S::neg_mul_add(turns, S::splat(std::f64::consts::PI), t);
    // The part of pi that float64 rounds off.
    let r = S::neg_mul_add(turns, S::splat(1.224_646_799_147_353_2e-16), r);
    // Without turns, r is t and the ratio is one, also where the squares are
    // zero. With turns, t is far too large for the nudge to change it.
    let nudge = S::splat(1e-300);
    let ratio = S::div(S::mul_add(r, r, nudge), S::mul_add(t, t, nudge));
    let sinc = sinc::<S>(r, REDUCED_TERMS);
    let square = S::mul(S::mul(sinc, sinc), ratio);
    S::mul(square, square)
}

#[inline(always)]
unsafe fn sinc<S: Simd>(r: S::V, terms: usize) -> S::V {
    let r2 = S::mul(r, r);
    let mut sum = S::splat(SINC[terms - 1]);
    for &term in SINC[..terms - 1].iter().rev() {
        sum = S::mul_add(sum, r2, S::splat(term));
    }
    sum
}

#[inline(always)]
unsafe fn sum_body<S: Simd, const CUT: bool>(x: &[f64], signal: &[f64], y: f64) -> [f64; 2] {
    let n = x.len();
    assert!(signal.len() == n);
    let center = S::splat(y);
    let mut total = S::zero();
    let mut weights = S::zero();
    let mut j = 0;
    while j + S::N <= n {
        let w = weight::<S, CUT>(S::sub(S::load(x.as_ptr().add(j)), center));
        total = S::mul_add(w, S::load(signal.as_ptr().add(j)), total);
        weights = S::add(weights, w);
        j += S::N;
    }
    let left = n - j;
    if left > 0 {
        // Lanes without a sample get t = 0: the polynomial of the cut window
        // could overflow on anything far from it.
        let ones = S::ones_first(left);
        let t = S::sub(S::load_first(x.as_ptr().add(j), left), center);
        let w = S::mul(weight::<S, CUT>(S::mul(t, ones)), ones);
        total = S::mul_add(w, S::load_first(signal.as_ptr().add(j), left), total);
        weights = S::add(weights, w);
    }
    [S::sum(total), S::sum(weights)]
}

#[inline(always)]
unsafe fn weights_body<S: Simd, const CUT: bool>(x: &[f64], y: f64, weights: &mut [f64]) {
    let n = x.len();
    assert!(weights.len() == n);
    let center = S::splat(y);
    let mut j = 0;
    while j + S::N <= n {
        let w = weight::<S, CUT>(S::sub(S::load(x.as_ptr().add(j)), center));
        S::store(weights.as_mut_ptr().add(j), w);
        j += S::N;
    }
    let left = n - j;
    if left > 0 {
        let w = weight::<S, CUT>(S::sub(S::load_first(x.as_ptr().add(j), left), center));
        S::store_first(weights.as_mut_ptr().add(j), w, left);
    }
}

#[inline(always)]
unsafe fn dot_body<S: Simd>(weights: &[f64], signal: &[f64]) -> f64 {
    let n = weights.len();
    assert!(signal.len() == n);
    let (w, s) = (weights.as_ptr(), signal.as_ptr());
    let mut sums = [S::zero(); 4];
    let mut j = 0;
    while j + 4 * S::N <= n {
        for (k, sum) in sums.iter_mut().enumerate() {
            let at = j + k * S::N;
            *sum = S::mul_add(S::load(w.add(at)), S::load(s.add(at)), *sum);
        }
        j += 4 * S::N;
    }
    while j + S::N <= n {
        sums[0] = S::mul_add(S::load(w.add(j)), S::load(s.add(j)), sums[0]);
        j += S::N;
    }
    if j < n {
        let (w, s) = (
            S::load_first(w.add(j), n - j),
            S::load_first(s.add(j), n - j),
        );
        sums[1] = S::mul_add(w, s, sums[1]);
    }
    S::sum(S::add(S::add(sums[0], sums[1]), S::add(sums[2], sums[3])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_match_the_plain_formula() {
        for isa in Isa::all() {
            for (window, reach) in [(Window::Exact, 400.0), (Window::Cut, 1.5)] {
                // 103 values end in a partial vector on every instruction set.
                let x: Vec<f64> = (0..103)
                    .map(|i| reach * (f64::from(i) / 51.0 - 1.0))
                    .collect();
                for y in [0.0, x[17], 1e-9, 1e-150, -1e-150, 1e-160, 1e-300, 5e-324] {
                    let mut weights = vec![0.0; x.len()];
                    let signal: Vec<f64> = (0..103).map(|i| f64::from(i % 7) - 2.0).collect();
                    let sums = match window {
                        Window::Exact => {
                            weights_exact(isa, &x, y, &mut weights);
                            sum_exact(isa, &x, &signal, y)
                        }
                        Window::Cut => {
                            weights_cut(isa, &x, y, &mut weights);
                            sum_cut(isa, &x, &signal, y)
                        }
                    };
                    let mut expected = [0.0; 2];
                    for ((x, s), w) in x.iter().zip(&signal).zip(&weights) {
                        let t = x - y;
                        let plain = if t == 0.0 { 1.0 } else { (t.sin() / t).powi(4) };
                        assert!((w - plain).abs() < 2e-15, "{isa:?} {window:?} {x} {y}");
                        expected[0] += plain * s;
                        expected[1] += plain;
                    }
                    assert!((sums[0] - expected[0]).abs() < 1e-13);
                    assert!((sums[1] - expected[1]).abs() < 1e-13);
                }
            }
        }
    }

    /// Samples near an output and far from the middle of a very long axis.
    #[test]
    fn long_axes_keep_every_digit() {
        let steps: Vec<f64> = (-50..=50).map(|i| f64::from(i) / 2f64.powi(26)).collect();
        let mut freq: Vec<f64> = steps.iter().map(|step| 1.0 + step).collect();
        freq.push(1e6);
        let signal: Vec<f64> = (0..freq.len()).map(|i| 1.0 + (i % 7) as f64).collect();
        for bandwidth in [3e6, 1e8] {
            assert!(is_long(&freq, &freq, bandwidth));
            let (mut total, mut sum) = (0.0, 0.0);
            for (step, s) in steps.iter().zip(&signal) {
                let t = bandwidth / LN_10 * step.ln_1p();
                let weight = if t == 0.0 { 1.0 } else { (t.sin() / t).powi(4) };
                total += weight * s;
                sum += weight;
            }
            for isa in Isa::all() {
                let positions = Positions::new(isa, &freq, &freq, bandwidth, (0, freq.len()));
                let [found, weight] = positions.sum(Window::Exact, 1.0, &signal, 0, freq.len());
                let error = (found / weight) / (total / sum) - 1.0;
                assert!(error.abs() < 1e-14, "{isa:?} {bandwidth} {error:e}");
                let mut weights = vec![0.0; freq.len()];
                positions.weights(Window::Exact, 1.0, 0, freq.len(), &mut weights);
                assert!((weights.iter().sum::<f64>() / sum - 1.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn empty_lanes_do_not_matter_far_from_zero() {
        for isa in Isa::all() {
            for n in 1..9 {
                let x: Vec<f64> = (0..n).map(|i| 1e6 + f64::from(i) * 0.1).collect();
                let signal = vec![2.0; x.len()];
                let [total, weight] = sum_cut(isa, &x, &signal, 1e6 + 0.3);
                assert!((total / weight - 2.0).abs() < 1e-15, "{isa:?} {n}");
            }
        }
    }

    #[test]
    fn dot_products_cover_every_length() {
        for isa in Isa::all() {
            for n in 0..80 {
                let w: Vec<f64> = (0..n).map(|i| f64::from(i) + 1.0).collect();
                let s: Vec<f64> = (0..n).map(|i| f64::from(i % 5) - 2.0).collect();
                let expected: f64 = w.iter().zip(&s).map(|(w, s)| w * s).sum();
                assert_eq!(dot(isa, &w, &s), expected);
            }
        }
    }
}
