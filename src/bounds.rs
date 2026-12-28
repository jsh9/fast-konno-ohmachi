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

/// Which samples the outputs see.
#[derive(Clone, Copy)]
pub struct View<'a> {
    /// The samples from the first one that any output sees to the last one.
    pub range: (usize, usize),
    /// The samples that an output sees, ascending from one output to the next
    /// except for outputs that see all samples. Without it, every output does.
    pub window: Option<&'a dyn Fn(usize) -> (usize, usize)>,
}

/// Corrects `out`, the smooth of `signal`, where it needs that. `smooth` computes
/// the smooth of another signal at the same outputs.
pub fn settle(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    view: View<'_>,
    smooth: impl Fn(&[f64], &mut [f64]) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    let seen = look(isa, out);
    // Where every output sees every sample, one that is not tiny is enough to
    // show that some sample is not.
    let tiny = seen.tiny && (view.window.is_some() || !are_not_tiny(out));
    let within = &signal[view.range.0..view.range.1];
    let sizes = if seen.finite {
        Sizes::default()
    } else {
        Sizes::of(within)
    };
    // NaN and infinity reach the outputs that see them, but infinity can become
    // NaN on the way.
    let everywhere_bad = view.window.is_none() && (sizes.nan || sizes.infinite);
    if (sizes.huge || tiny && has_tiny(within)) && !everywhere_bad {
        smooth_by_size(isa, signal, out, view, smooth)?;
        mark_bad(signal, out, view);
        return Ok(());
    }
    // Plain sums get infinities right. The fast methods turn them into NaN, or
    // maybe into the wrong one.
    let is_wrong = |v: &f64| v.is_nan() || *v == -sizes.infinity;
    if sizes.infinite && out.iter().any(is_wrong) {
        mark_bad(signal, out, view);
    }
    if seen.negative && !has_negative(within) {
        let low = within.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        clamp(isa, out, low, f64::INFINITY);
    }
    Ok(())
}

/// Calls `each` for every output with the number of samples of each class that it
/// sees. Takes time for every sample and every output, but not for every pair.
fn count_seen<const CLASSES: usize>(
    signal: &[f64],
    outputs: usize,
    view: View<'_>,
    class: impl Fn(f64) -> Option<usize>,
    mut each: impl FnMut(usize, [usize; CLASSES]),
) {
    let all = (0, signal.len());
    let mut total = [0; CLASSES];
    for class in signal.iter().filter_map(|&v| class(v)) {
        total[class] += 1;
    }
    let (mut from, mut to) = (0, 0);
    let mut counts = [0; CLASSES];
    for c in 0..outputs {
        let window = view.window.map_or(all, |window| window(c));
        if window == all {
            each(c, total);
            continue;
        }
        for class in signal[to..window.1].iter().filter_map(|&v| class(v)) {
            counts[class] += 1;
        }
        for class in signal[from..window.0].iter().filter_map(|&v| class(v)) {
            counts[class] -= 1;
        }
        (from, to) = window;
        each(c, counts);
    }
}

/// Sets the outputs that see samples that are not finite: to infinity, or to NaN
/// if one of them is or if there are infinities of either sign.
fn mark_bad(signal: &[f64], out: &mut [f64], view: View<'_>) {
    let class = |v: f64| match v {
        f64::INFINITY => Some(0),
        f64::NEG_INFINITY => Some(1),
        v => v.is_nan().then_some(2),
    };
    count_seen(signal, out.len(), view, class, |c, counts| match counts {
        [0, 0, 0] => {}
        [_, 0, 0] => out[c] = f64::INFINITY,
        [0, _, 0] => out[c] = f64::NEG_INFINITY,
        _ => out[c] = f64::NAN,
    });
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

/// The smooth of the finite samples of a signal, whatever their sizes. The others
/// count as zero.
#[cold]
fn smooth_by_size(
    isa: Isa,
    signal: &[f64],
    out: &mut [f64],
    view: View<'_>,
    smooth: impl Fn(&[f64], &mut [f64]) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    let mut scaled = zeros(signal.len())?;
    // Smooths the samples smaller than `limit`, and returns the largest of them.
    let mut smooth_below = |limit: f64, out: &mut [f64]| {
        let sizes = signal.iter().map(|v| v.abs()).filter(|&v| v < limit);
        let peak = sizes.fold(0.0, f64::max);
        if peak > 0.0 {
            let scale = Scale::of(peak);
            for (scaled, &v) in scaled.iter_mut().zip(signal) {
                *scaled = if v.abs() < limit { scale.apply(v) } else { 0.0 };
            }
            smooth(&scaled, out)?;
            out.iter_mut().for_each(|value| *value = scale.undo(*value));
        } else {
            out.fill(0.0);
        }
        Ok(peak)
    };
    let peak = smooth_below(f64::INFINITY, out)?;

    // Samples that are too small for that scale only matter to an output that
    // sees no larger one. No sample is too small for a scale of their own.
    let limit = peak * power_of_two(-750) * power_of_two(-750);
    let is_small = |v: &f64| *v != 0.0 && v.abs() < limit;
    if view.window.is_some() && signal.iter().any(is_small) {
        let mut small = zeros(out.len())?;
        smooth_below(limit, &mut small)?;
        let is_larger = |v: f64| (v.abs() >= limit && v.is_finite()).then_some(0);
        count_seen(signal, out.len(), view, is_larger, |c, [larger]| {
            if larger == 0 {
                out[c] = small[c];
            }
        });
    }

    let finite = signal.iter().filter(|v| v.is_finite());
    let low = finite.clone().fold(f64::INFINITY, |a, &b| a.min(b));
    let high = finite.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if low <= high {
        clamp(isa, out, low, high);
    }
    Ok(())
}

/// Whether some value is not tiny. Quick, because almost always the first is not.
pub fn are_not_tiny(values: &[f64]) -> bool {
    values.iter().any(|v| v.abs() >= TINY)
}

/// Samples that can spoil a sum, by kind.
#[derive(Clone, Copy, Debug, Default)]
struct Sizes {
    /// Some value is finite, but not below [`HUGE`].
    huge: bool,
    infinite: bool,
    nan: bool,
    /// Sum of the infinite values: NaN if there are some of either sign.
    infinity: f64,
}

impl Sizes {
    fn of(values: &[f64]) -> Self {
        let mut sizes = Sizes::default();
        for v in values {
            let size = v.abs();
            sizes.huge |= (HUGE..f64::INFINITY).contains(&size);
            sizes.infinite |= size == f64::INFINITY;
            sizes.nan |= v.is_nan();
        }
        if sizes.infinite {
            sizes.infinity = values.iter().filter(|v| v.is_infinite()).sum();
        }
        sizes
    }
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

    const NEIGHBORS: View<'static> = View {
        range: (0, 5),
        window: Some(&|c| (c.saturating_sub(1), 5.min(c + 2))),
    };
    const EVERYTHING: View<'static> = View {
        range: (0, 2),
        window: None,
    };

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
                let isa = Isa::detect();
                settle(isa, &signal, &mut out, NEIGHBORS, mean_of_neighbors).unwrap();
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
    fn bad_samples_reach_who_sees_them() {
        const INF: f64 = f64::INFINITY;
        const NAN: f64 = f64::NAN;
        let isa = Isa::detect();
        let fail = |_: &[f64], _: &mut [f64]| panic!("not needed");
        let same = |found: &[f64], expected: &[f64]| {
            let mut pairs = found.iter().zip(expected);
            assert!(
                pairs.all(|(a, b)| a == b || a.is_nan() && b.is_nan()),
                "{found:?} {expected:?}"
            );
        };
        for (signal, expected) in [
            ([1.0, INF], INF),
            ([-INF, 1.0], -INF),
            ([-INF, INF], NAN),
            ([INF, NAN], NAN),
            ([f64::MAX, INF], INF),
        ] {
            let mut out = [NAN; 3];
            settle(isa, &signal, &mut out, EVERYTHING, fail).unwrap();
            same(&out, &[expected; 3]);
        }
        // Windows with gaps between them, and in their midst outputs that see
        // everything.
        let windows = [
            (0, 1),
            (0, 2),
            (0, 6),
            (1, 2),
            (3, 5),
            (0, 6),
            (4, 6),
            (5, 6),
        ];
        let window = |c: usize| windows[c];
        let view = View {
            range: (0, 6),
            window: Some(&window),
        };
        for (signal, expected) in [
            (
                [1.0, INF, 1.0, 1.0, 1.0, 1.0],
                [2.0, INF, INF, INF, 2.0, INF, 2.0, 2.0],
            ),
            (
                [-INF, 1.0, INF, 1.0, 1.0, INF],
                [-INF, -INF, NAN, 2.0, 2.0, NAN, INF, INF],
            ),
            (
                [INF, INF, INF, INF, NAN, INF],
                [INF, INF, NAN, INF, NAN, NAN, NAN, INF],
            ),
        ] {
            let mut out = [2.0; 8];
            out[2] = NAN;
            settle(isa, &signal, &mut out, view, fail).unwrap();
            same(&out, &expected);
        }
        // An infinite sample next to a result that rounding made negative.
        let mut out = [NAN, NAN, -1e-20, 2.0, 2.0];
        settle(isa, &[INF, 2.0, 2.0, 2.0, 2.0], &mut out, NEIGHBORS, fail).unwrap();
        assert_eq!(out, [INF, INF, 2.0, 2.0, 2.0]);
        // An infinite sample next to one that needs another scale.
        let signal = [INF, 1.0, 1.0, f64::MAX, f64::MAX];
        let mut out = [NAN, NAN, INF, INF, INF];
        settle(isa, &signal, &mut out, NEIGHBORS, mean_of_neighbors).unwrap();
        assert_eq!(out[..2], [INF; 2]);
        assert!(out[2..].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn samples_that_nobody_sees_do_not_matter() {
        let isa = Isa::detect();
        let fail = |_: &[f64], _: &mut [f64]| panic!("not needed");
        let view = View {
            range: (1, 3),
            ..NEIGHBORS
        };
        let mut out = [0.0, -1e-20];
        settle(
            isa,
            &[-1e-300, 0.0, 2.0, 1e-300, -1.0],
            &mut out,
            view,
            fail,
        )
        .unwrap();
        assert_eq!(out, [0.0, 0.0]);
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
            let view = View {
                range: (0, 2),
                ..NEIGHBORS
            };
            settle(isa, &signal, &mut out, view, fail).unwrap();
            assert_eq!(out, expected);
        }
        let mut out = [f64::NAN, 3.0];
        settle(isa, &[f64::NAN, 3.0], &mut out, EVERYTHING, fail).unwrap();
        assert!(out[0].is_nan() && out[1] == 3.0);
        // Tiny samples next to a larger one do not matter to who sees both.
        settle(isa, &[1.0, 1e-300], &mut [0.5, 1e-200], EVERYTHING, fail).unwrap();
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
