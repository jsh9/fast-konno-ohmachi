//! Results that rounding or overflow would spoil.
//!
//! A weighted mean lies between the smallest and the largest sample. Rounding
//! can put a computed one just outside, and then a spectrum that is nowhere
//! negative could have a negative smooth, which has no logarithm. Moving such a
//! value to the bound only brings it closer to the true one.
//!
//! The sums behind a mean are larger than the mean, so samples near the largest
//! float64 need to shrink first.
//!
//! Neither happens to ordinary spectra. The kernels that are fast enough for it
//! to matter report when they saw no sign of either, and others leave it to
//! [`settle`].

use crate::simd::{multiversion, Isa, Simd};

/// Larger samples than this could make a sum overflow: 2^960.
const HUGE: f64 = f64::from_bits((960 + 1023) << 52);
/// What brings those down, 2^-100, so that only the exponents change.
const SHRINK: f64 = f64::from_bits((1023 - 100) << 52);

/// Corrects `out`, the smooth of `signal`. `smooth` computes it again for a
/// signal of smaller numbers, if it has to.
pub fn settle<E>(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    smooth: impl FnOnce(&[f64], &mut [f64]) -> Result<(), E>,
) -> Result<(), E> {
    let [low, high] = extremes(isa, signal);
    let peak = high.max(-low);
    if peak > HUGE && peak < f64::INFINITY {
        let smaller: Vec<f64> = signal.iter().map(|value| value * SHRINK).collect();
        smooth(&smaller, out)?;
        out.iter_mut().for_each(|value| *value /= SHRINK);
    }
    clamp(isa, out, low, high);
    Ok(())
}

/// Whether sums of a few of these numbers cannot overflow. False if any is NaN.
pub fn are_moderate(values: &[f64]) -> bool {
    const LARGE: f64 = f64::from_bits((1000 + 1023) << 52);
    values.iter().fold(true, |all, v| all & (v.abs() < LARGE))
}

multiversion! {
    /// The smallest and the largest value that is not NaN.
    fn extremes = extremes_body(values: &[f64]) -> [f64; 2];
    /// Whether no value is negative, infinite or NaN.
    pub fn are_plain = are_plain_body(values: &[f64]) -> bool;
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
    fn huge_samples_shrink_and_results_stay_in_bounds() {
        let isa = Isa::detect();
        let smooth = |signal: &[f64], out: &mut [f64]| {
            assert_eq!(signal, [1e308 * SHRINK, -1e308 * SHRINK]);
            out.copy_from_slice(&[signal[0], 1.1 * signal[1], f64::NAN]);
            Ok::<(), ()>(())
        };
        let mut out = [0.0; 3];
        settle(isa, &[1e308, -1e308], &mut out, smooth).unwrap();
        assert_eq!(out[..2], [1e308, -1e308]);
        assert!(out[2].is_nan());

        // Numbers of ordinary size are not computed again.
        let mut out = [0.9, 1.5, 2.1];
        settle(isa, &[1.0, 2.0], &mut out, |_, _| Err(())).unwrap();
        assert_eq!(out, [1.0, 1.5, 2.0]);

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
