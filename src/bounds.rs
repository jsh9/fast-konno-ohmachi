//! Results that rounding or overflow would spoil.
//!
//! A weighted mean lies between the smallest and the largest sample. Rounding
//! can put a computed one just outside, and then a spectrum that is nowhere
//! negative could have a negative smooth, which has no logarithm. Moving such a
//! value to the bound only brings it closer to the true one.
//!
//! The sums behind a mean are larger than the mean, so they can overflow where
//! samples are near the largest float64. A sample times its weight is smaller
//! than the sample, so digits get lost where all samples are near the smallest
//! float64. Those signals need another scale first.
//!
//! [`settle`] looks for both and corrects them. The kernel for which one more
//! pass over the results would matter, `grid`, reports when it is not needed.

use crate::simd::{multiversion, Isa, Simd};

/// 2^`exponent`. Factors like this change no digit of a number.
const fn power_of_two(exponent: i64) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// Larger samples than this could make a sum overflow.
const HUGE: f64 = power_of_two(960);
/// What brings those down.
const SHRINK: f64 = power_of_two(-100);
/// If no sample is larger than this, products with weights could underflow.
const TINY: f64 = power_of_two(-600);
/// What brings those up.
const GROW: f64 = power_of_two(500);

/// Corrects `out`, the smooth of `signal`, where a sum overflowed or lost digits
/// to underflow, and where it is negative although `signal` is not. `smooth`
/// computes the smooth again for a signal of another scale, if it has to.
pub fn settle<E>(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    smooth: impl FnOnce(&[f64], &mut [f64]) -> Result<(), E>,
) -> Result<(), E> {
    if are_not_tiny(out) && (are_plain(isa, out) || has_negative(signal) && are_finite(out)) {
        return Ok(());
    }
    let [low, high] = extremes(isa, signal);
    let peak = high.max(-low);
    let scale = if peak > HUGE && !are_finite(out) {
        SHRINK
    } else if peak < TINY && peak > 0.0 {
        GROW
    } else {
        1.0
    };
    if scale != 1.0 {
        let scaled: Vec<f64> = signal.iter().map(|value| value * scale).collect();
        let mut again = vec![0.0; out.len()];
        smooth(&scaled, &mut again)?;
        for (value, again) in out.iter_mut().zip(again) {
            // Where nothing overflowed, the samples behind a result may be too
            // small to shrink.
            if scale == GROW || !value.is_finite() {
                *value = again / scale;
            }
        }
    }
    clamp(isa, out, low, high);
    Ok(())
}

/// Whether some value is so large that the samples behind these are not all
/// tiny. Quick, because almost always the first one is.
pub fn are_not_tiny(values: &[f64]) -> bool {
    values.iter().any(|v| v.abs() >= TINY)
}

fn are_finite(values: &[f64]) -> bool {
    values
        .iter()
        .fold(true, |all, v| all & (v.abs() < f64::INFINITY))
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

multiversion! {
    /// The smallest and the largest value that is not NaN.
    fn extremes = extremes_body(values: &[f64]) -> [f64; 2];
    /// Whether no value is negative, infinite or NaN.
    fn are_plain = are_plain_body(values: &[f64]) -> bool;
    /// Moves values outside `low..=high` to the nearer end. NaN stays.
    fn clamp = clamp_body(values: &mut [f64], low: f64, high: f64);
}

#[inline(always)]
unsafe fn extremes_body<S: Simd>(values: &[f64]) -> [f64; 2] {
    // Several chains, so that a comparison need not wait for the last one.
    const CHAINS: usize = 4;
    let mut low = [S::splat(f64::INFINITY); CHAINS];
    let mut high = [S::splat(f64::NEG_INFINITY); CHAINS];
    let mut blocks = values.chunks_exact(CHAINS * S::N);
    for block in &mut blocks {
        for k in 0..CHAINS {
            let v = S::load(block.as_ptr().add(k * S::N));
            low[k] = S::min(v, low[k]);
            high[k] = S::max(v, high[k]);
        }
    }
    let mut lanes = [[0.0; 8]; 2];
    S::store(
        lanes[0].as_mut_ptr(),
        S::min(S::min(low[0], low[1]), S::min(low[2], low[3])),
    );
    S::store(
        lanes[1].as_mut_ptr(),
        S::max(S::max(high[0], high[1]), S::max(high[2], high[3])),
    );
    let rest = blocks.remainder().iter();
    [
        lanes[0][..S::N]
            .iter()
            .chain(rest.clone())
            .fold(f64::INFINITY, |a, &b| a.min(b)),
        lanes[1][..S::N]
            .iter()
            .chain(rest)
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
    ]
}

#[inline(always)]
unsafe fn are_plain_body<S: Simd>(values: &[f64]) -> bool {
    let mut low = [S::splat(f64::INFINITY); 4];
    // Zero times anything but a finite number is NaN, and stays in the sum.
    let mut nothing = [S::zero(); 4];
    let mut blocks = values.chunks_exact(4 * S::N);
    for block in &mut blocks {
        for k in 0..4 {
            let v = S::load(block.as_ptr().add(k * S::N));
            low[k] = S::min(v, low[k]);
            nothing[k] = S::mul_add(v, S::zero(), nothing[k]);
        }
    }
    let low = S::min(S::min(low[0], low[1]), S::min(low[2], low[3]));
    let nothing = S::add(
        S::add(nothing[0], nothing[1]),
        S::add(nothing[2], nothing[3]),
    );
    let rest = blocks.remainder().iter();
    !S::any_below(low, S::zero())
        && S::sum(nothing) == 0.0
        && rest.fold(true, |all, v| all & (*v >= 0.0) & (*v < f64::INFINITY))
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
    fn extremes_and_clamp_skip_nan() {
        for isa in Isa::all() {
            for n in 1..70 {
                let mut values: Vec<f64> = (0..n).map(|i| f64::from((i * 71) % n)).collect();
                assert_eq!(extremes(isa, &values), [0.0, f64::from(n - 1)]);
                for at in 0..values.len() {
                    let kept = std::mem::replace(&mut values[at], f64::NAN);
                    let rest = values.iter().filter(|v| !v.is_nan());
                    let expected = [
                        rest.clone().fold(f64::INFINITY, |a, &b| a.min(b)),
                        rest.fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
                    ];
                    assert_eq!(extremes(isa, &values), expected, "{isa:?} {n} {at}");
                    let mut clamped = values.clone();
                    clamp(isa, &mut clamped, 5.0, 9.0);
                    for (a, b) in clamped.iter().zip(&values) {
                        assert!(a.is_nan() && b.is_nan() || *a == b.clamp(5.0, 9.0));
                    }
                    values[at] = kept;
                }
            }
        }
    }

    #[test]
    fn sums_that_overflow_are_computed_again() {
        let isa = Isa::detect();
        let signal = [1e308, -1e-300, -1e308];
        let smooth = |signal: &[f64], out: &mut [f64]| {
            assert_eq!(signal[0], 1e308 * SHRINK);
            out.copy_from_slice(&[signal[0], 0.0, 1.1 * signal[2], f64::NAN]);
            Ok::<(), ()>(())
        };
        // The second value is right already, and would not survive the shrinking.
        let mut out = [f64::INFINITY, -1e-300, f64::NAN, f64::NAN];
        settle(isa, &signal, &mut out, smooth).unwrap();
        assert_eq!(out[..3], [1e308, -1e-300, -1e308]);
        assert!(out[3].is_nan());

        // Nothing overflowed, or nothing could have.
        let fail = |_: &[f64], _: &mut [f64]| Err(());
        settle(isa, &signal, &mut [1e308, -1e308], fail).unwrap();
        settle(isa, &[1.0, f64::NAN], &mut [1.0, f64::NAN], fail).unwrap();
        settle(isa, &[1.0, 1e-300], &mut [1e-300], fail).unwrap();
        settle(isa, &[0.0, 0.0], &mut [0.0], fail).unwrap();
    }

    #[test]
    fn products_that_underflow_are_computed_again() {
        let smooth = |signal: &[f64], out: &mut [f64]| {
            assert_eq!(signal, [1e-300 * GROW, -5e-324 * GROW]);
            out.copy_from_slice(&[signal[0] / 3.0, signal[1]]);
            Ok::<(), ()>(())
        };
        let mut out = [0.0, 0.0];
        settle(Isa::detect(), &[1e-300, -5e-324], &mut out, smooth).unwrap();
        assert_eq!(out, [1e-300 / 3.0, -5e-324]);
    }

    #[test]
    fn negative_results_of_other_signals_move_into_bounds() {
        let isa = Isa::detect();
        let fail = |_: &[f64], _: &mut [f64]| Err(());
        for (signal, expected) in [
            ([0.5, 2.0], 0.5),
            ([0.0, 2.0], 0.0),
            ([-1e-300, 2.0], -1e-20),
        ] {
            let mut out = [-1e-20, 1.0];
            settle(isa, &signal, &mut out, fail).unwrap();
            assert_eq!(out, [expected, 1.0]);
        }
        for at in [0, 255, 256, 999] {
            let mut values = [0.0; 1000];
            values[(at + 1) % 1000] = f64::NAN;
            assert!(!has_negative(&values));
            values[at] = -5e-324;
            assert!(has_negative(&values));
        }

        assert!(are_moderate(&[0.0, -1e300]));
        for bad in [f64::NAN, f64::INFINITY, -1e302] {
            assert!(!are_moderate(&[0.0, bad, 1.0]));
        }
        for isa in Isa::all() {
            for bad in [f64::NAN, f64::INFINITY, -1e-300] {
                for at in 0..70 {
                    let mut values = [1e308; 70];
                    values[at / 2] = 0.0;
                    assert!(are_plain(isa, &values));
                    values[at] = bad;
                    assert!(!are_plain(isa, &values), "{isa:?} {bad} {at}");
                }
            }
        }
    }
}
