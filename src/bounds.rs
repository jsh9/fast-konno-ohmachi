//! Results that rounding, overflow or underflow would spoil.
//!
//! A weighted mean lies between the smallest and the largest sample. Rounding
//! can put a computed one just outside, and then a spectrum that is nowhere
//! negative could have a negative smooth, which has no logarithm. Moving such a
//! value to the bound only brings it closer to the true one.
//!
//! The sums behind a mean overflow where samples are near the largest float64,
//! and the products in them lose digits where samples are near the smallest one.
//! And an infinite sample makes NaN out of every sum that the fast methods split
//! into parts of either sign.
//!
//! [`settle`] looks for all of these and corrects them. The kernel for which one
//! more pass over the results would matter, `grid`, reports when it is not
//! needed.

use crate::kernel::{zeros, KernelError};
use crate::simd::{multiversion, Isa, Simd};

/// 2^`exponent`, for exponents of normal numbers.
const fn power_of_two(exponent: i64) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// Products of weights with samples from this size on keep all of their digits.
const TINY: f64 = power_of_two(-600);
/// Sums of samples below this size do not overflow.
const HUGE: f64 = power_of_two(900);

/// Corrects `out`, the smooth of `signal`, where it needs that. `smooth` computes
/// the smooth of another signal at the same outputs. `everywhere` says that every
/// output sees every sample.
pub fn settle(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    everywhere: bool,
    smooth: impl Fn(&[f64], &mut [f64]) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    let seen = look(isa, out);
    // Where every output sees every sample, one that is not tiny is enough to
    // show that some sample is not.
    let tiny = seen.tiny && !(everywhere && are_not_tiny(out));
    // NaN needs no help to reach every output that sees it.
    if !seen.finite && has_huge(signal) || tiny && has_tiny(signal) {
        return smooth_by_size(isa, signal, out, everywhere, smooth);
    }
    if seen.negative && !has_negative(signal) {
        let low = signal.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        clamp(isa, out, low, f64::INFINITY);
    }
    Ok(())
}

/// A power of two that brings numbers of one size to about [`HUGE`]. There,
/// neither sums of samples overflow nor products with weights underflow. It has
/// two factors, because it can be too large for a float64.
struct Scale(f64, f64);

impl Scale {
    fn of(peak: f64) -> Self {
        let exponent = |v: f64| (v.to_bits() >> 52) as i64 - 1023;
        let shift = 900
            - if peak.is_normal() {
                exponent(peak)
            } else {
                exponent(peak * power_of_two(60)) - 60
            };
        Scale(power_of_two(shift / 2), power_of_two(shift - shift / 2))
    }

    fn apply(&self, value: f64) -> f64 {
        value * self.0 * self.1
    }

    fn undo(&self, value: f64) -> f64 {
        value / self.0 / self.1
    }
}

/// The smooth of a signal of any numbers, with several calls to `smooth`.
#[cold]
fn smooth_by_size(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    everywhere: bool,
    smooth: impl Fn(&[f64], &mut [f64]) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    let bad = signal.iter().filter(|v| !v.is_finite());
    if everywhere && bad.clone().next().is_some() {
        // Infinity, or NaN if there is one or if there are infinities of either
        // sign.
        out.fill(bad.sum());
        return Ok(());
    }
    let mut part = zeros(signal.len())?;
    let mut found = zeros(out.len())?;
    let mut smooth_part = |of: &dyn Fn(f64) -> f64, out: &mut [f64]| {
        for (value, &sample) in part.iter_mut().zip(signal) {
            *value = of(sample);
        }
        smooth(&part, out)
    };
    // The largest sample that is smaller than `limit`.
    let peak_below = |limit: f64| {
        let sizes = signal.iter().map(|v| v.abs()).filter(|&v| v < limit);
        sizes.fold(0.0, f64::max)
    };
    let below = |limit: f64, value: f64| if value.abs() < limit { value } else { 0.0 };

    // All finite samples, scaled by the largest one.
    let peak = peak_below(f64::INFINITY);
    let scale = Scale::of(peak.max(f64::from_bits(1)));
    smooth_part(&|v| scale.apply(below(f64::INFINITY, v)), out)?;
    out.iter_mut().for_each(|value| *value = scale.undo(*value));

    // Samples that are too small for that scale only matter to an output that
    // sees no larger one. No sample is too small for a scale of their own.
    let limit = peak * power_of_two(-750) * power_of_two(-750);
    let peak = peak_below(limit);
    if peak > 0.0 && !everywhere {
        smooth_part(&|v| f64::from(v.abs() >= limit), &mut found)?;
        for (value, &larger) in out.iter_mut().zip(&found) {
            if larger == 0.0 {
                *value = f64::NAN;
            }
        }
        let scale = Scale::of(peak);
        smooth_part(&|v| scale.apply(below(limit, v)), &mut found)?;
        for (value, &small) in out.iter_mut().zip(&found) {
            if value.is_nan() {
                *value = scale.undo(small);
            }
        }
    }

    let finite = signal.iter().filter(|v| v.is_finite());
    let low = finite.clone().fold(f64::INFINITY, |a, &b| a.min(b));
    let high = finite.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if low <= high {
        clamp(isa, out, low, high);
    }

    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let is_bad = |v: f64| v == bad || v.is_nan() && bad.is_nan();
        if signal.iter().any(|&v| is_bad(v)) {
            smooth_part(&|v| f64::from(is_bad(v)), &mut found)?;
            for (value, &weight) in out.iter_mut().zip(&found) {
                if weight != 0.0 {
                    *value += bad;
                }
            }
        }
    }
    Ok(())
}

/// Whether some value is not tiny. Quick, because almost always the first is not.
pub fn are_not_tiny(values: &[f64]) -> bool {
    values.iter().any(|v| v.abs() >= TINY)
}

/// Whether some value is huge or infinite.
fn has_huge(values: &[f64]) -> bool {
    values.iter().fold(false, |any, v| any | (v.abs() >= HUGE))
}

/// Whether some value is tiny, but not zero.
fn has_tiny(values: &[f64]) -> bool {
    let is_tiny = |v: &f64| (*v != 0.0) & (v.abs() < TINY);
    values.iter().fold(false, |any, v| any | is_tiny(v))
}

/// Whether any value is negative. Quick if one of the first is.
pub fn has_negative(values: &[f64]) -> bool {
    values
        .chunks(256)
        .any(|values| values.iter().fold(false, |any, &v| any | (v < 0.0)))
}

/// Whether sums of a few of these numbers cannot overflow. False if any is NaN.
pub fn are_moderate(values: &[f64]) -> bool {
    const LARGE: f64 = power_of_two(1000);
    values.iter().fold(true, |all, v| all & (v.abs() < LARGE))
}

/// What a pass over some values shows. NaN only counts for the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    /// All values are finite.
    finite: bool,
    /// Some value is below zero.
    negative: bool,
    /// Some value is smaller than [`TINY`], or zero.
    tiny: bool,
}

multiversion! {
    fn look = look_body(values: &[f64]) -> Seen;
    /// Moves values outside `low..=high` to the nearer end. NaN stays.
    fn clamp = clamp_body(values: &mut [f64], low: f64, high: f64);
}

#[inline(always)]
unsafe fn look_body<S: Simd>(values: &[f64]) -> Seen {
    // Several chains, so that one vector need not wait for the last.
    const CHAINS: usize = 4;
    let zero = S::zero();
    let mut low = [S::splat(f64::INFINITY); CHAINS];
    let mut size = low;
    // Zero times anything but a finite number is NaN, and stays in the sum.
    let mut nothing = [zero; CHAINS];
    let mut blocks = values.chunks_exact(CHAINS * S::N);
    for block in &mut blocks {
        for k in 0..CHAINS {
            let v = S::load(block.as_ptr().add(k * S::N));
            low[k] = S::min(v, low[k]);
            size[k] = S::min(S::max(v, S::sub(zero, v)), size[k]);
            nothing[k] = S::mul_add(v, zero, nothing[k]);
        }
    }
    let least = |v: [S::V; CHAINS]| S::min(S::min(v[0], v[1]), S::min(v[2], v[3]));
    let mut seen = Seen {
        finite: nothing.iter().all(|&v| S::sum(v) == 0.0),
        negative: S::any_below(least(low), zero),
        tiny: S::any_below(least(size), S::splat(TINY)),
    };
    for v in blocks.remainder() {
        seen.finite &= v.is_finite();
        seen.negative |= *v < 0.0;
        seen.tiny |= v.abs() < TINY;
    }
    seen
}

#[inline(always)]
unsafe fn clamp_body<S: Simd>(values: &mut [f64], low: f64, high: f64) {
    let (lows, highs) = (S::splat(low), S::splat(high));
    let mut vectors = values.chunks_exact_mut(S::N);
    for vector in &mut vectors {
        // With the value second, NaN comes out as it went in.
        let v = S::max(lows, S::load(vector.as_ptr()));
        S::store(vector.as_mut_ptr(), S::min(highs, v));
    }
    for value in vectors.into_remainder() {
        if *value < low {
            *value = low;
        } else if *value > high {
            *value = high;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_look_shows_every_value() {
        let plain = Seen {
            finite: true,
            negative: false,
            tiny: false,
        };
        for isa in Isa::all() {
            for n in [1, 7, 8, 31, 32, 33, 70] {
                for at in 0..n {
                    let mut values = vec![1e308; n];
                    assert_eq!(look(isa, &values), plain);
                    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        values[at] = bad;
                        assert!(!look(isa, &values).finite, "{isa:?} {n} {at}");
                    }
                    values[at] = f64::NAN;
                    let expected = Seen {
                        finite: false,
                        ..plain
                    };
                    assert_eq!(look(isa, &values), expected, "{isa:?} {n} {at}");
                    for (value, negative, tiny) in [
                        (0.0, false, true),
                        (-0.0, false, true),
                        (5e-324, false, true),
                        (-1e-300, true, true),
                        (-1.0, true, false),
                        (TINY, false, false),
                    ] {
                        values[at] = value;
                        let expected = Seen {
                            negative,
                            tiny,
                            ..plain
                        };
                        assert_eq!(look(isa, &values), expected, "{isa:?} {n} {at} {value}");
                    }
                }
            }
        }
    }

    #[test]
    fn clamp_skips_nan() {
        for isa in Isa::all() {
            for n in 1..40 {
                let mut values: Vec<f64> = (0..n).map(|i| f64::from((i * 71) % n)).collect();
                values[n as usize / 2] = f64::NAN;
                let mut clamped = values.clone();
                clamp(isa, &mut clamped, 5.0, 9.0);
                for (a, b) in clamped.iter().zip(&values) {
                    assert!(a.is_nan() && b.is_nan() || *a == b.clamp(5.0, 9.0));
                }
            }
        }
    }

    #[test]
    fn scales_reach_every_size() {
        for exponent in (-1074..=1023).step_by(7) {
            let peak = 2f64.powi(exponent.max(-1022)) * 2f64.powi(exponent.min(-1022) + 1022);
            for peak in [peak, peak * 1.75] {
                let scale = Scale::of(peak);
                let scaled = scale.apply(peak);
                assert!((power_of_two(900)..power_of_two(901)).contains(&scaled));
                assert_eq!(scale.undo(scaled), peak);
            }
        }
    }

    /// Means of the samples `c - 1..=c + 1` for output `c`, with a sum that
    /// overflows easily and weights that lose digits.
    fn mean_of_neighbors(signal: &[f64], out: &mut [f64]) -> Result<(), KernelError> {
        for (c, value) in out.iter_mut().enumerate() {
            let window = &signal[c.saturating_sub(1)..signal.len().min(c + 2)];
            let sum = window.iter().map(|v| 1e-5 * v * 1e13).sum::<f64>();
            *value = sum / 1e8 / window.len() as f64;
        }
        Ok(())
    }

    #[test]
    fn every_size_of_samples_has_a_mean() {
        const M: f64 = f64::MAX;
        const INF: f64 = f64::INFINITY;
        const NAN: f64 = f64::NAN;
        for (signal, expected) in [
            ([M, M, M, M, M], [M, M, M, M, M]),
            (
                [M, 0.0, 0.0, 9e-320, 0.0],
                [M / 2.0, M / 3.0, 3e-320, 3e-320, 4.5e-320],
            ),
            (
                [1.0, 0.0, 0.0, 9e-320, 0.0],
                [0.5, 1.0 / 3.0, 3e-320, 3e-320, 4.5e-320],
            ),
            (
                [-M, 0.0, 0.0, -9e-320, 0.0],
                [-M / 2.0, -M / 3.0, -3e-320, -3e-320, -4.5e-320],
            ),
            ([9e-320; 5], [9e-320; 5]),
            (
                [1e-310, 0.0, 0.0, 0.0, 0.0],
                [5e-311, 1e-310 / 3.0, 0.0, 0.0, 0.0],
            ),
            ([INF, 2.0, 2.0, 2.0, M], [INF, INF, 2.0, M / 3.0, M / 2.0]),
            ([INF, 2.0, -INF, 2.0, M], [INF, NAN, -INF, -INF, M / 2.0]),
            (
                [NAN, 1e-320, 0.0, 2.0, -INF],
                [NAN, NAN, 2.0 / 3.0, -INF, -INF],
            ),
            (
                [INF, 0.0, 0.0, 0.0, 3e-320],
                [INF, INF, 0.0, 1e-320, 1.5e-320],
            ),
            ([INF; 5], [INF; 5]),
            ([INF, INF, INF, -INF, NAN], [INF, INF, NAN, NAN, NAN]),
        ] {
            for sign in [1.0, -1.0] {
                let signal = signal.map(|v| sign * v);
                let mut out = [0.0; 5];
                mean_of_neighbors(&signal, &mut out).unwrap();
                settle(Isa::detect(), &signal, &mut out, false, mean_of_neighbors).unwrap();
                for (found, expected) in out.into_iter().zip(expected) {
                    let expected = sign * expected;
                    let close = (found / expected - 1.0).abs() < 1e-3;
                    let same = found == expected || found.is_nan() && expected.is_nan();
                    assert!(close || same, "{signal:?} {found:e} {expected:e}");
                }
            }
        }
    }

    #[test]
    fn a_bad_sample_that_every_output_sees() {
        let fail = |_: &[f64], _: &mut [f64]| panic!("not needed");
        for (signal, expected) in [
            ([1.0, f64::INFINITY, 1.0], f64::INFINITY),
            ([1.0, f64::NEG_INFINITY, 1.0], f64::NEG_INFINITY),
            ([f64::NEG_INFINITY, f64::INFINITY, 1.0], f64::NAN),
            ([1.0, f64::INFINITY, f64::NAN], f64::NAN),
        ] {
            let mut out = [f64::NAN, 1.0];
            settle(Isa::detect(), &signal, &mut out, true, fail).unwrap();
            assert!(out
                .iter()
                .all(|v| v.to_bits() == expected.to_bits() || v.is_nan() && expected.is_nan()));
        }
    }

    #[test]
    fn ordinary_results_are_not_computed_again() {
        let isa = Isa::detect();
        let fail = |_: &[f64], _: &mut [f64]| panic!("not needed");
        for (signal, out, expected) in [
            ([0.5, 2.0], [-1e-20, 1.0], [0.5, 1.0]),
            ([0.0, 2.0], [-1e-20, 1.0], [0.0, 1.0]),
            ([-1e-100, 2.0], [-1e-20, 1.0], [-1e-20, 1.0]),
            ([1e308, -1e308], [1e308, 0.0], [1e308, 0.0]),
            ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
            ([f64::NAN, 1.0], [-1e-20, 1.0], [1.0, 1.0]),
        ] {
            let mut out = out;
            settle(isa, &signal, &mut out, false, fail).unwrap();
            assert_eq!(out, expected);
        }
        let mut out = [f64::NAN, 3.0];
        settle(isa, &[f64::NAN, 3.0], &mut out, false, fail).unwrap();
        assert!(out[0].is_nan() && out[1] == 3.0);
        // Tiny samples next to a larger one do not matter to who sees both.
        settle(isa, &[1.0, 1e-300], &mut [0.5, 1e-200], true, fail).unwrap();
        assert!(are_moderate(&[0.0, -1e300]));
        for bad in [f64::NAN, f64::INFINITY, -1e302] {
            assert!(!are_moderate(&[0.0, bad, 1.0]));
        }
        for at in [0, 255, 256, 999] {
            let mut values = [0.0; 1000];
            values[(at + 1) % 1000] = f64::NAN;
            assert!(!has_negative(&values) && !has_tiny(&values));
            values[at] = -5e-324;
            assert!(has_negative(&values) && has_tiny(&values));
        }
    }
}
