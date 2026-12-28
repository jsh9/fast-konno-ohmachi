import copy
import ctypes
import importlib.metadata
import os
import pickle
import subprocess
import sys
import textwrap
import time
import weakref
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

import fast_konno_ohmachi as ko

SPECTRUM = Path(__file__).resolve().parents[1] / "demo" / "spectrum.mat"

# NumPy 2 renamed trapz to trapezoid; the wheel runs on NumPy 1.x as well.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# Pointwise error of method="truncated" against method="exact", as a fraction of
# the peak of the exact smooth, on the Tohoku record in demo/. The measured
# gap is 1.5e-3 to 1.9e-3 for bandwidths 20 to 80 and 4.0e-3 at 10; these are
# about 2.5 times that, so a change that doubles the truncation error fails.
NATIVE_THRESHOLDS = [
    (80, 0.004),
    (60, 0.004),
    (40, 0.004),
    (20, 0.005),
    (10, 0.01),
]

# The same gap on every 2nd, 5th and 10th sample of that record is at most
# 2.1e-3 for bandwidths 20 to 80 and 4.3e-3 at 10.
DOWNSAMPLED_THRESHOLDS = [
    (80, 0.005),
    (40, 0.005),
    (20, 0.005),
    (10, 0.01),
]


METHODS = ["exact", "truncated"]


def _accepts_n_cores(n_cores):
    try:
        ko.smooth([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_cores=n_cores)
    except ValueError:
        return False
    return True


# An explicit n_cores above the logical CPU count is an error, so two workers
# only run where the host has them. n_cores=None works everywhere.
TWO_CORES = pytest.param(
    2, marks=pytest.mark.skipif(not _accepts_n_cores(2), reason="needs two logical CPUs")
)


def _load_spectrum():
    data = sio.loadmat(SPECTRUM.as_posix())
    freq = np.ravel(data["freq"]).astype(np.float64)
    spec = np.ravel(data["spec"]).astype(np.float64)
    return spec, freq


def _assert_close(expected, actual, thres):
    expected = np.asarray(expected, dtype=np.float64).ravel()
    actual = np.asarray(actual, dtype=np.float64).ravel()
    assert expected.shape == actual.shape

    area_actual = _trapezoid(actual)
    area_expected = _trapezoid(expected)
    assert abs(area_actual - area_expected) / abs(area_expected) <= 0.005

    relative = np.abs(actual - expected) / np.max(expected)
    worst = int(np.argmax(relative))
    assert relative[worst] < thres, f"{relative[worst]} >= {thres} at i = {worst}"


def _reference(signal, freq_in, freq_out, bandwidth, method):
    """Published window, summed in NumPy.

    ``truncated`` keeps samples with ``|b log10(f / fc)| <= 3``, up to rounding.
    An output with no sample in that range uses the full window.
    """
    signal = np.asarray(signal, dtype=np.float64).ravel()
    freq_in = np.asarray(freq_in, dtype=np.float64).ravel()
    freq_out = np.asarray(freq_out, dtype=np.float64).ravel()
    log_in = np.log10(freq_in)
    out = np.empty(freq_out.shape, dtype=np.float64)
    for i, fc in enumerate(freq_out):
        x = bandwidth * (log_in - np.log10(fc))
        if method == "truncated":
            keep = np.abs(x) <= 3.0 + 1e-12
            if not np.any(keep):
                keep = np.ones(freq_in.shape, dtype=bool)
        else:
            keep = np.ones(freq_in.shape, dtype=bool)
        weights = np.zeros_like(x)
        weights[keep] = 1.0
        nonzero = keep & (np.abs(x) >= 1e-12)
        sinc = np.sin(x[nonzero]) / x[nonzero]
        weights[nonzero] = sinc ** 4
        out[i] = np.dot(weights, signal) / np.sum(weights)
    return out


@pytest.mark.parametrize("bandwidth, thres", NATIVE_THRESHOLDS)
def test_truncated_matches_exact_on_native_record(bandwidth, thres):
    spec, freq = _load_spectrum()
    exact = ko.smooth(spec, freq, bandwidth, method="exact", n_cores=None)
    truncated = ko.smooth(spec, freq, bandwidth=bandwidth, method="truncated", n_cores=1)
    _assert_close(expected=exact, actual=truncated, thres=thres)


@pytest.mark.parametrize("step", [2, 5, 10])
@pytest.mark.parametrize("bandwidth, thres", DOWNSAMPLED_THRESHOLDS)
def test_truncated_matches_exact_on_downsampled_record(step, bandwidth, thres):
    spec, freq = _load_spectrum()
    spec, freq = spec[::step], freq[::step]
    exact = ko.smooth(spec, freq, bandwidth, method="exact", n_cores=None)
    truncated = ko.smooth(spec, freq, bandwidth=bandwidth, method="truncated", n_cores=1)
    _assert_close(expected=exact, actual=truncated, thres=thres)


def test_precomputed_weights_match_smooth_for_two_spectra():
    spec, freq = _load_spectrum()
    other = np.sqrt(spec)
    weights = ko.PrecomputedWeights(freq, bandwidth=40, method="truncated")
    for signal in (spec, other):
        direct = ko.smooth(signal, freq, bandwidth=40, method="truncated", n_cores=None)
        cached = weights.apply(signal, n_cores=None)
        np.testing.assert_allclose(cached, direct, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_precomputed_weights_follow_freq_out(method):
    spec, freq = _load_spectrum()
    freq_out = freq[::50]
    direct = ko.smooth(spec, freq, bandwidth=25.5, freq_out=freq_out, method=method)
    weights = ko.PrecomputedWeights(freq, bandwidth=25.5, freq_out=freq_out, method=method)
    cached = weights.apply(spec)
    assert cached.shape == freq_out.shape
    assert cached.dtype == np.float64
    np.testing.assert_allclose(cached, direct, rtol=1e-9, atol=1e-12)


def test_empty_truncated_window_uses_the_exact_sum():
    freq = np.arange(1.0, 11.0)
    freq_out = np.array([1.5, 2.0, 5.5])
    constant = ko.smooth(
        np.ones(freq.size), freq, bandwidth=100, freq_out=freq_out, method="truncated"
    )
    assert np.isfinite(constant).all()
    np.testing.assert_allclose(constant, 1.0)

    signal = np.linspace(0.2, 1.7, freq.size)
    truncated = ko.smooth(signal, freq, bandwidth=100, freq_out=freq_out, method="truncated")
    exact = ko.smooth(signal, freq, bandwidth=100, freq_out=freq_out, method="exact")
    assert np.isfinite(truncated).all()
    np.testing.assert_allclose(truncated[[0, 2]], exact[[0, 2]], rtol=1e-12, atol=1e-12)
    reference = _reference(signal, freq, freq_out, 100, "truncated")
    np.testing.assert_allclose(truncated, reference, rtol=1e-8, atol=1e-10)
    weights = ko.PrecomputedWeights(freq, bandwidth=100, freq_out=freq_out, method="truncated")
    np.testing.assert_allclose(weights.apply(signal), truncated, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bandwidth", [20, 30, 60, 100])
def test_window_edge_is_consistent_on_integer_tap_grids(bandwidth):
    freq = np.logspace(0, 2, 201)
    signal = np.sin(np.log(freq)) ** 2 + 0.3
    direct = ko.smooth(signal, freq, bandwidth=bandwidth, method="truncated")
    weights = ko.PrecomputedWeights(
        freq, bandwidth=bandwidth, freq_out=freq[:-1], method="truncated"
    )
    cached = weights.apply(signal)
    np.testing.assert_allclose(direct[:-1], cached, rtol=1e-12, atol=1e-12)
    reference = _reference(signal, freq, freq, bandwidth, "truncated")
    np.testing.assert_allclose(direct, reference, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [3, 5000])
def test_tiny_bandwidth_averages_every_sample(n, method):
    freq = np.logspace(0, 2, n)
    signal = np.linspace(1.0, 3.0, n)
    direct = ko.smooth(signal, freq, bandwidth=1e-20, method=method)
    np.testing.assert_allclose(direct, 2.0, rtol=1e-12)

    weights = ko.PrecomputedWeights(freq, bandwidth=1e-20, method=method)
    np.testing.assert_allclose(weights.apply(signal), direct, rtol=1e-12)
    batch = weights.apply_many(np.vstack([signal, signal[::-1]]))
    np.testing.assert_allclose(batch, np.vstack([direct, direct]), rtol=1e-12)


@pytest.mark.parametrize("bandwidth", [1e-20, 0.05, 1.0, 5.0])
def test_window_wider_than_the_grid_matches_pointwise(bandwidth):
    freq = np.logspace(0, 1, 50)
    signal = np.sin(np.log(freq)) ** 2 + 0.3
    direct = ko.smooth(signal, freq, bandwidth=bandwidth, method="truncated")
    reference = _reference(signal, freq, freq, bandwidth, "truncated")
    np.testing.assert_allclose(direct, reference, rtol=1e-8, atol=1e-10)

    fewer = ko.PrecomputedWeights(
        freq, bandwidth=bandwidth, freq_out=freq[:-1], method="truncated"
    )
    np.testing.assert_allclose(direct[:-1], fewer.apply(signal), rtol=1e-12, atol=1e-12)
    cached = ko.PrecomputedWeights(freq, bandwidth=bandwidth, method="truncated")
    np.testing.assert_allclose(cached.apply(signal), direct, rtol=1e-12)


def _two_sample_window(bandwidth, method):
    x = bandwidth * np.log10(2.0)
    if method == "truncated" and abs(x) > 3.0:
        return 0.0
    return (np.sin(x) / x) ** 4


@pytest.mark.parametrize("scale", [1.0, 1e-20])
@pytest.mark.parametrize("bandwidth, method", [(40, "exact"), (2, "exact"), (2, "truncated")])
def test_two_close_small_frequencies_keep_their_window(scale, bandwidth, method):
    freq = np.array([1.0, 2.0]) * scale
    signal = np.array([0.0, 1.0])
    neighbor = _two_sample_window(bandwidth, method)
    expected = np.array([neighbor, 1.0]) / (1.0 + neighbor)

    direct = ko.smooth(signal, freq, bandwidth=bandwidth, method=method)
    np.testing.assert_allclose(direct, expected, rtol=1e-9, atol=1e-15)
    weights = ko.PrecomputedWeights(freq, bandwidth=bandwidth, method=method)
    np.testing.assert_allclose(weights.apply(signal), expected, rtol=1e-9, atol=1e-15)
    batch = weights.apply_many(np.vstack([signal, signal[::-1]]))
    np.testing.assert_allclose(
        batch, np.vstack([expected, expected[::-1]]), rtol=1e-9, atol=1e-15
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_in, n_out", [(60, 25), (3000, 1000)])
def test_smoothing_is_invariant_to_frequency_scale(n_in, n_out, method):
    rng = np.random.default_rng(7)
    freq = np.sort(rng.uniform(0.5, 20.0, n_in))
    freq_out = np.sort(rng.uniform(0.6, 19.0, n_out))
    signal = rng.uniform(0.1, 2.0, freq.size)
    base = ko.smooth(signal, freq, bandwidth=8, freq_out=freq_out, method=method)
    base_same = ko.smooth(signal, freq, bandwidth=8, method=method)
    for scale in [1e-20, 1e-6, 1e3, 1e20]:
        scaled = ko.smooth(signal, freq * scale, bandwidth=8, freq_out=freq_out * scale, method=method)
        np.testing.assert_allclose(scaled, base, rtol=1e-9, atol=1e-12)
        same = ko.smooth(signal, freq * scale, bandwidth=8, method=method)
        np.testing.assert_allclose(same, base_same, rtol=1e-9, atol=1e-12)
        weights = ko.PrecomputedWeights(
            freq * scale, bandwidth=8, freq_out=freq_out * scale, method=method
        )
        np.testing.assert_allclose(weights.apply(signal), base, rtol=1e-9)


@pytest.mark.parametrize("scale", [1.0, 1e-20])
def test_single_sample_and_constant_signal_survive_small_frequencies(scale):
    for method in ("truncated", "exact"):
        single = ko.smooth([5.0], [scale], method=method)
        np.testing.assert_array_equal(single, [5.0])
        freq = np.array([1.0, 1.5, 4.0, 9.0]) * scale
        constant = ko.smooth(np.full(freq.size, 2.5), freq, bandwidth=2, method=method)
        np.testing.assert_allclose(constant, 2.5, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_log_grid_smooth_matches_precomputed_weights(method):
    freq = np.logspace(-2, 2, 500)
    signal = np.sin(np.log(freq)) ** 2 + 0.3
    direct = ko.smooth(signal, freq, bandwidth=30, method=method)
    weights = ko.PrecomputedWeights(freq, bandwidth=30, method=method)
    cached = weights.apply(signal, n_cores=None)
    np.testing.assert_allclose(cached, direct, rtol=1e-11, atol=1e-12)

    reference = _reference(signal, freq, freq, 30, method)
    np.testing.assert_allclose(direct, reference, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bandwidth", [2.0, 20.0, 40.0, 188.5, 1000.0])
def test_long_record_matches_the_published_sum(bandwidth, method):
    # The record is long enough for the methods that never visit most pairs.
    spec, freq = _load_spectrum()
    pick = np.unique(np.geomspace(1, freq.size, 60).astype(int)) - 1
    reference = _reference(spec, freq, freq[pick], bandwidth, method)
    # "truncated" expands its window in cosines, to about 1e-12 of the largest
    # sample in the window, which here is up to 100 times the result.
    rtol = 1e-11 if method == "exact" else 1e-9
    for freq_out, chosen in ((None, pick), (freq[pick], slice(None))):
        direct = ko.smooth(spec, freq, bandwidth, freq_out=freq_out, method=method)
        np.testing.assert_allclose(direct[chosen], reference, rtol=rtol)
        weights = ko.PrecomputedWeights(freq, bandwidth, freq_out=freq_out, method=method)
        np.testing.assert_allclose(weights.apply(spec)[chosen], reference, rtol=rtol)


@pytest.mark.parametrize("bandwidth", [40.0, 188.5])
def test_exact_keeps_quiet_bands_apart_from_loud_ones(bandwidth):
    freq = np.arange(1, 8001) * 0.005
    signal = 1.0 / (1.0 + (freq / 0.4) ** 6)
    pick = np.arange(3, 8000, 401)
    reference = _reference(signal, freq, freq[pick], bandwidth, "exact")
    smoothed = ko.smooth(signal, freq, bandwidth, method="exact")
    np.testing.assert_allclose(smoothed[pick], reference, rtol=1e-9)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("lowest", [1e-307, 1e-250, 1e250, 1e303])
def test_extreme_frequencies(lowest, method):
    freq = np.linspace(1.0, 50.0, 3000)
    signal = np.cos(freq) + 1.5
    expected = ko.smooth(signal, freq, method=method)
    smoothed = ko.smooth(signal, freq * lowest, method=method)
    np.testing.assert_allclose(smoothed, expected, rtol=1e-9)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bandwidth", [0.004, 0.009, 1.0, 40.0])
@pytest.mark.parametrize("ends", [(1e-200, 1e200), (1e-290, 1e200), (1e-300, 1e300)])
@pytest.mark.parametrize("n", [10, 2000])
def test_axes_whose_frequency_ratio_overflows(n, ends, bandwidth, method):
    freq = np.geomspace(*ends, n)
    signal = np.random.default_rng(6).uniform(1, 2, n)
    pick = np.unique(np.linspace(0, n - 1, 25).astype(int))
    reference = _reference(signal, freq, freq[pick], bandwidth, method)
    smoothed = ko.smooth(signal, freq, bandwidth, method=method)
    np.testing.assert_allclose(smoothed[pick], reference, rtol=1e-9)
    weights = ko.PrecomputedWeights(freq, bandwidth, method=method)
    np.testing.assert_allclose(weights.apply(signal), smoothed, rtol=1e-11)


@pytest.mark.parametrize("method", METHODS)
def test_smallest_and_largest_float_as_frequencies(method):
    freq = [5e-324, 1.0, 1.7e308]
    np.testing.assert_allclose(ko.smooth([1.0, 2.0, 3.0], freq, 40, method=method), [1, 2, 3])
    lowest = ko.smooth([1.0, 2.0, 3.0], freq, 1e-9, method=method)
    np.testing.assert_allclose(lowest, [2, 2, 2])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("start", [1.0, 1.5e-7, 3e200])
@pytest.mark.parametrize("bandwidth, span", [(1e6, 1e-4), (1e8, 1e-6), (1e12, 1e-10)])
def test_close_frequencies_at_an_extreme_bandwidth(bandwidth, span, start, method):
    freq = start * np.linspace(1.0, 1.0 + span, 2000)
    signal = np.random.default_rng(7).uniform(1, 2, freq.size)
    smoothed = ko.smooth(signal, freq, bandwidth, method=method)
    for i in range(0, freq.size, 97):
        # Differences of these frequencies are exact, those of logarithms are not.
        x = bandwidth * np.log1p((freq - freq[i]) / freq[i]) / np.log(10)
        window = np.sinc(x / np.pi) ** 4
        if method == "truncated":
            window[np.abs(x) > 3 + 1e-9] = 0
        # Which samples lie on the cut depends on rounding; they weigh 5e-6.
        rtol = 1e-9 if method == "exact" or np.abs(np.abs(x) - 3).min() > 1e-3 else 1e-5
        np.testing.assert_allclose(smoothed[i], window @ signal / window.sum(), rtol=rtol)


@pytest.mark.parametrize("bandwidth", [1e7, 1e12, 1e300])
def test_a_window_narrower_than_the_spacing_returns_the_signal(bandwidth):
    freq = np.linspace(1.0, 50.0, 500)
    signal = np.random.default_rng(8).uniform(1, 2, freq.size)
    np.testing.assert_allclose(ko.smooth(signal, freq, bandwidth), signal, rtol=1e-12)
    weights = ko.PrecomputedWeights(freq, bandwidth)
    np.testing.assert_allclose(weights.apply(signal), signal, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_sparse_samples_at_a_high_bandwidth(method):
    # Windows here hold one sample or none.
    rng = np.random.default_rng(2)
    freq = np.exp(np.cumsum(rng.exponential(1, 2000)) * 0.027)
    signal = rng.uniform(0.1, 1.0, freq.size)
    freq_out = np.sort(np.exp(rng.uniform(0, np.log(freq[-1]), 40)))
    smoothed = ko.smooth(signal, freq, 1730, freq_out=freq_out, method=method)
    reference = _reference(signal, freq, freq_out, 1730, method)
    np.testing.assert_allclose(smoothed, reference, rtol=1e-7)


@pytest.mark.parametrize("bandwidth", [100.0, 200.0])
def test_outputs_between_the_lowest_samples_of_a_long_axis(bandwidth):
    # Their windows hold little more than the tails of 50,000 far samples, and
    # some samples next to them lie near zeros of the window.
    freq = np.linspace(0.001, 50.0, 50_000)
    signal = np.random.default_rng(9).uniform(1, 2, freq.size)
    freq_out = np.geomspace(freq[0], 40 * freq[0], 150)
    reference = _reference(signal, freq, freq_out, bandwidth, "exact")
    smoothed = ko.smooth(signal, freq, bandwidth, freq_out=freq_out)
    np.testing.assert_allclose(smoothed, reference, rtol=1e-9)
    weights = ko.PrecomputedWeights(freq, bandwidth, freq_out=freq_out)
    np.testing.assert_allclose(weights.apply(signal), smoothed, rtol=1e-9)


def test_outputs_outside_the_band():
    freq = np.linspace(1.0, 10.0, 5000)
    signal = np.random.default_rng(10).uniform(1, 2, freq.size)
    freq_out = np.linspace(300.0, 3000.0, 5000)
    pick = np.arange(0, freq_out.size, 200)
    reference = _reference(signal, freq, freq_out[pick], 200, "exact")
    smoothed = ko.smooth(signal, freq, 200, freq_out=freq_out)
    np.testing.assert_allclose(smoothed[pick], reference, rtol=1e-9)
    weights = ko.PrecomputedWeights(freq, 200, freq_out=freq_out)
    np.testing.assert_allclose(weights.apply(signal), smoothed, rtol=1e-9)


@pytest.mark.parametrize("bandwidth", [4.6, 40.0, 200.0])
def test_one_sample_is_every_output_even_at_zeros_of_the_window(bandwidth):
    freq_out = np.geomspace(0.2, 6.0, 100_000)
    assert bandwidth * np.log10(freq_out[-1]) > np.pi
    for smoothed in (
        ko.smooth([0.7], [1.0], bandwidth, freq_out=freq_out),
        ko.PrecomputedWeights([1.0], bandwidth, freq_out=freq_out).apply([0.7]),
    ):
        np.testing.assert_allclose(smoothed, 0.7, rtol=1e-10)


def test_a_narrow_band_near_a_zero_of_the_window():
    # The weights of 200,000 samples nearly vanish together. A grid cancels them
    # out of far larger numbers.
    freq = np.concatenate([[1.0], np.linspace(3.0, 3.0003, 200_000)])
    signal = np.random.default_rng(5).uniform(1, 2, freq.size)
    freq_out = 3.0 * 10 ** (-3 * np.pi / 40) * np.linspace(0.997, 1.003, 31)
    reference = _reference(signal, freq, freq_out, 40, "exact")
    smoothed = ko.smooth(signal, freq, freq_out=freq_out)
    np.testing.assert_allclose(smoothed, reference, rtol=1e-10)
    weights = ko.PrecomputedWeights(freq, freq_out=freq_out)
    np.testing.assert_allclose(weights.apply(signal), reference, rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [1000, 5000])
@pytest.mark.parametrize("bandwidth", [10.0, 40.0, 188.5])
@pytest.mark.parametrize("width", [1e-9, 1e-7, 1e-5])
def test_a_band_so_narrow_that_its_weights_vanish_together(width, bandwidth, n, method):
    # Rounding makes the sum of these weights negative on a grid.
    freq = np.linspace(3.0, 3.0 * (1 + width), n)
    signal = np.random.default_rng(13).uniform(1, 2, n)
    zeros = 3.0 * 10 ** (np.pi / bandwidth * np.array([-9, -4, -2, -1, 1, 2, 3, 8]))
    freq_out = np.sort(np.outer(zeros, 1 + width * np.linspace(-1, 1, 41)).ravel())
    for outputs in (freq_out, freq_out[:1], np.geomspace(0.3, 30.0, 3000)):
        weights = ko.PrecomputedWeights(freq, bandwidth, freq_out=outputs, method=method)
        smoothed = ko.smooth(signal, freq, bandwidth, freq_out=outputs, method=method)
        applied = weights.apply(signal)
        np.testing.assert_allclose(applied, smoothed, rtol=1e-8)
        # Rounding the frequencies has an effect of about 1e-16 / width.
        reference = _reference(signal, freq, outputs[::7], bandwidth, method)
        np.testing.assert_allclose(smoothed[::7], reference, rtol=1e-9 + 3e-15 / width)
        assert smoothed.min() >= signal.min() * (1 - 1e-9)
        assert smoothed.max() <= signal.max() * (1 + 1e-9)
        ones = ko.smooth(np.ones(n), freq, bandwidth, freq_out=outputs, method=method)
        np.testing.assert_allclose(ones, 1.0, rtol=1e-9)
        np.testing.assert_allclose(weights.apply(np.ones(n)), 1.0, rtol=1e-9)


@pytest.mark.parametrize("excess, inside", [(0.0, True), (1e-10, False), (9.2e-10, False)])
def test_a_sample_next_to_the_cut(excess, inside):
    # An empty window would use the full one instead, which sees both samples.
    freq = [10 ** ((3 + excess) / 40), 1.3]
    smoothed = ko.smooth([0.0, 1.0], freq, freq_out=[1.0], method="truncated")
    full = _reference([0.0, 1.0], freq, [1.0], 40, "exact")
    assert full[0] > 0.99
    np.testing.assert_allclose(smoothed, 0.0 if inside else full, rtol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_smallest_floats_smooth_like_their_multiples(method):
    # The first and the last are just outside of each other's truncated window.
    signal = [0.0, 1.0, 3.0]
    freq = np.array([10.0, 11.0, 12.0])
    expected = ko.smooth(signal, freq, method=method)
    np.testing.assert_allclose(ko.smooth(signal, freq * 5e-324, method=method), expected)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("freq", [np.arange(1.0, 201.0), np.arange(1.0, 5001.0)])
def test_spectra_without_negative_values_stay_that_way(freq, method):
    weights = ko.PrecomputedWeights(freq, method=method)
    signals = np.zeros((9, freq.size))
    signals[np.arange(9), np.linspace(0, freq.size - 1, 9).astype(int)] = 1.0
    signals[4] += 1e-25
    batch = weights.apply_many(signals)
    assert (batch >= 0).all()
    for signal, row in zip(signals, batch):
        np.testing.assert_array_equal(weights.apply(signal), row)
        assert (ko.smooth(signal, freq, method=method) >= 0).all()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 500, 15_000])
def test_samples_near_the_largest_float_do_not_overflow(n, method):
    freq = np.linspace(1.0, 50.0, n)
    signal = np.random.default_rng(11).uniform(-1, 1, n)
    largest = np.finfo(np.float64).max
    weights = ko.PrecomputedWeights(freq, method=method)
    expected = weights.apply(signal)
    # Rows that need care next to rows that do not.
    rows = np.vstack([signal, largest * signal, np.full(n, largest), signal, -largest * signal])
    batch = weights.apply_many(rows)
    for row, smoothed in zip(rows, batch):
        np.testing.assert_array_equal(weights.apply(row), smoothed)
    np.testing.assert_array_equal(batch[0], expected)
    np.testing.assert_allclose(batch[1] / largest, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(batch[2], largest, rtol=1e-15)
    np.testing.assert_array_equal(batch[4], -batch[1])
    smoothed = ko.smooth(rows[1], freq, method=method)
    np.testing.assert_allclose(smoothed / largest, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("exponent", [-1000, -650, -595, 955, 965, 1000, 1015, 1023])
def test_powers_of_two_only_change_the_exponent(exponent, method):
    freq = np.linspace(1.0, 50.0, 6000)
    signal = np.random.default_rng(14).uniform(0.5, 1, freq.size)
    factor = 2.0**exponent
    weights = ko.PrecomputedWeights(freq, method=method)
    np.testing.assert_array_equal(weights.apply(factor * signal), factor * weights.apply(signal))
    smoothed = ko.smooth(signal, freq, method=method)
    np.testing.assert_array_equal(ko.smooth(factor * signal, freq, method=method), factor * smoothed)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("freq", [np.array([2.0]), np.linspace(1.0, 10.0, 3000)])
def test_samples_near_the_smallest_float_keep_their_digits(freq, method):
    # The weights of a single sample get as small as 1e-60 here.
    signal = np.random.default_rng(15).uniform(1, 2, freq.size)
    freq_out = np.geomspace(1e-3, 1e4, 2000)
    weights = ko.PrecomputedWeights(freq, freq_out=freq_out, method=method)
    for smooth in (weights.apply, lambda s: ko.smooth(s, freq, freq_out=freq_out, method=method)):
        expected = smooth(signal)
        np.testing.assert_allclose(smooth(2.0**-1000 * signal), 2.0**-1000 * expected, rtol=1e-14)
        # Here the samples themselves only have about six digits.
        np.testing.assert_allclose(smooth(2.0**-1052 * signal), 2.0**-1052 * expected, rtol=1e-5)


def _formula_by_window(signal, freq, freq_out, bandwidth, method):
    """Means of any numbers: every window is scaled by its own largest sample."""
    means = []
    for fc in freq_out:
        x = bandwidth * np.log10(freq / fc)
        window = np.sinc(x / np.pi) ** 4
        inside = np.abs(x) <= 3
        if method == "truncated" and inside.any():
            window = np.where(inside, window, 0)
        seen = signal[window > 0]
        if not np.isfinite(seen).all():
            means.append(seen[~np.isfinite(seen)].sum())
            continue
        peak = np.abs(seen).max(initial=0) or 1.0
        means.append(peak * (window[window > 0] @ (seen / peak) / window.sum()))
    return np.array(means)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [3, 40, 316, 3500])
@pytest.mark.parametrize("sign", [1, -1])
def test_samples_of_any_size_next_to_each_other(sign, n, method):
    rng = np.random.default_rng(16)
    freq = np.geomspace(0.1, 100.0, n)
    freq_out = np.unique(np.concatenate([freq[:: max(1, n // 60)], np.geomspace(0.05, 200, 40)]))
    weights = ko.PrecomputedWeights(freq, freq_out=freq_out, method=method)
    ones = rng.uniform(1, 2, n)
    parts = np.arange(n) * 3 // n
    signals = []
    for sizes in [
        (1.0, 1e-320, 1.0),
        (8e307, 1e-300, 0.0),
        (1e-310, 1.0, 1e-300),
        (1e-300, 0.0, 1e-300),
        (0.0, 8e307, 5e-324),
    ]:
        signals.append(np.round(ones, 1) * np.array(sizes)[parts])
    for bad in [[np.inf], [np.nan], [-np.inf, np.inf], [np.inf, np.nan]]:
        signal = ones * np.array([8e307, 1.0, 1e-300])[parts]
        signal[np.linspace(0, n - 1, len(bad) + 2).astype(int)[1:-1]] = bad
        signals.append(signal)
    batch = weights.apply_many(sign * np.array(signals))
    for signal, row in zip(signals, batch):
        signal = sign * signal
        np.testing.assert_array_equal(weights.apply(signal), row)
        expected = _formula_by_window(signal, freq, freq_out, 40, method)
        smoothed = ko.smooth(signal, freq, freq_out=freq_out, method=method)
        for found in (row, smoothed):
            # A number like 1e-320 only has four digits.
            atol = 1e-323 if n == 3 else 2e-323
            np.testing.assert_allclose(found, expected, rtol=1e-9, atol=atol)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_an_infinite_sample_reaches_every_output_that_sees_it(bad):
    # The windows of these outputs are empty, so they use the full one. There, the
    # first sample is next to a zero, and weighs as little as 1e-16 of the others.
    freq = np.linspace(1.0, 1.2, 512)
    freq_out = np.unique(np.append(np.linspace(0.366, 0.83458, 101), 10 ** (-np.pi / 40)))
    signal = np.ones(freq.size)
    signal[0] = bad
    weights = ko.PrecomputedWeights(freq, freq_out=freq_out, method="truncated")
    np.testing.assert_array_equal(ko.smooth(signal, freq, freq_out=freq_out, method="truncated"), bad)
    np.testing.assert_array_equal(weights.apply(signal), bad)
    np.testing.assert_array_equal(weights.apply_many([signal] * 5), bad)


def test_many_samples_near_the_end_of_a_truncated_window():
    # Each of them weighs about 1e-5, and all together 0.1. The expected values
    # are sums with 50 digits.
    freq = np.linspace(1.185, 1.1885, 12_000)
    signal = np.repeat([1.0, -1.0], 6000)
    weights = ko.PrecomputedWeights(freq, freq_out=[1.0], method="truncated")
    smoothed = ko.smooth(signal, freq, freq_out=[1.0], method="truncated")
    np.testing.assert_allclose(smoothed, 0.30901168192567148, rtol=1e-11)
    np.testing.assert_allclose(weights.apply(signal), 0.30901168192567148, rtol=1e-11)


@pytest.mark.parametrize("method", METHODS)
def test_smallest_bandwidths(method):
    # The distance of the sample is a number like 1e-300 here.
    for bandwidth in [6.17283945e-301, 5e-301, 1e-160, 1e-155, 5e-324]:
        for freq_out in (100.0, 0.01):
            smoothed = ko.smooth([2.0], [1.0], bandwidth, freq_out=[freq_out], method=method)
            np.testing.assert_array_equal(smoothed, 2.0)
            weights = ko.PrecomputedWeights([1.0], bandwidth, freq_out=[freq_out], method=method)
            np.testing.assert_array_equal(weights.apply([2.0]), 2.0)


def test_tiny_samples_at_an_extreme_bandwidth():
    # Both are at the same distance, and weigh about 1e-200.
    for signal, mean in [([1e-300, 2e-300], 1.5e-300), ([1e-150, 2e-150], 1.5e-150), ([1, 2], 1.5)]:
        smoothed = ko.smooth(signal, [0.5, 2.0], 1e50, freq_out=[1.0])
        np.testing.assert_allclose(smoothed, mean, rtol=1e-14)
        weights = ko.PrecomputedWeights([0.5, 2.0], 1e50, freq_out=[1.0])
        np.testing.assert_allclose(weights.apply(signal), mean, rtol=1e-14)


@pytest.mark.skipif(sys.platform != "linux", reason="reads the flags of glibc")
@pytest.mark.parametrize("method", METHODS)
def test_nothing_is_divided_by_zero(method):
    # A process can ask to be stopped by a division by zero, or 0 / 0.
    libm = ctypes.CDLL(None)
    if not hasattr(libm, "fetestexcept"):
        pytest.skip("no glibc")
    is_x86 = os.uname().machine == "x86_64"
    invalid, division = (1, 4) if is_x86 else (1, 2)
    for n in (1, 7, 316, 1200, 5000):
        for freq in (np.linspace(0.05, 50, n), np.geomspace(0.01, 100, n)):
            signal = np.arange(n) % 5 * 1.0
            for freq_out in (freq, np.append(freq, 2 * freq[-1]), np.geomspace(1e-3, 1e3, 2000)):
                libm.feclearexcept(61 if is_x86 else 31)
                ko.smooth(signal, freq, freq_out=freq_out, method=method)
                weights = ko.PrecomputedWeights(freq, freq_out=freq_out, method=method)
                weights.apply(signal)
                weights.apply_many(np.tile(signal, (5, 1)), n_cores=1)
                assert libm.fetestexcept(invalid | division) == 0


@pytest.mark.parametrize("fraction, inside", [(1 - 1e-6, True), (1 + 1e-6, False)])
def test_truncated_windows_almost_as_long_as_the_range_of_floats(fraction, inside):
    freq = [5e-324, 1e-300]
    freq_out = [7.83e301]
    decades = np.log10(freq_out[0]) - np.log10(freq[0])
    bandwidth = 3 / decades * fraction
    # At this bandwidth, both samples weigh about the same.
    expected = _reference([0.0, 1.0], freq, freq_out, bandwidth, "exact") if inside else 1.0
    for smoothed in (
        ko.smooth([0.0, 1.0], freq, bandwidth, freq_out=freq_out, method="truncated"),
        ko.PrecomputedWeights(freq, bandwidth, freq_out=freq_out, method="truncated").apply([0, 1]),
    ):
        np.testing.assert_allclose(smoothed, expected, rtol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_nan_does_not_spread_to_other_rows(method):
    freq = np.linspace(1.0, 50.0, 3000)
    rows = np.random.default_rng(12).uniform(1, 2, (4, freq.size))
    rows[1, 1500] = np.nan
    weights = ko.PrecomputedWeights(freq, method=method)
    batch = weights.apply_many(rows)
    assert np.isnan(batch[1, 1500])
    for r in (0, 2, 3):
        np.testing.assert_array_equal(batch[r], weights.apply(rows[r]))
    np.testing.assert_array_equal(batch[1], weights.apply(rows[1]))


def test_outputs_far_from_every_sample():
    freq = np.linspace(1.0, 10.0, 3000)
    signal = np.cos(freq) + 2.0
    freq_out = np.geomspace(1e-5, 1e6, 300)
    for bandwidth in (40.0, 188.5):
        reference = _reference(signal, freq, freq_out, bandwidth, "exact")
        for method in METHODS:
            smoothed = ko.smooth(signal, freq, bandwidth, freq_out=freq_out, method=method)
            weights = ko.PrecomputedWeights(freq, bandwidth, freq_out=freq_out, method=method)
            assert np.isfinite(smoothed).all()
            np.testing.assert_allclose(weights.apply(signal), smoothed, rtol=1e-8)
        np.testing.assert_allclose(
            ko.smooth(signal, freq, bandwidth, freq_out=freq_out), reference, rtol=1e-8
        )


def test_exact_matches_published_sum_on_a_short_grid():
    freq = np.linspace(0.2, 12.0, 90)
    signal = np.cos(freq) ** 2 + 0.1
    for method in ("exact", "truncated"):
        direct = ko.smooth(signal, freq, bandwidth=15.5, method=method, n_cores=None)
        weights = ko.PrecomputedWeights(freq, bandwidth=15.5, method=method)
        cached = weights.apply(signal, n_cores=1)
        reference = _reference(signal, freq, freq, 15.5, method)
        np.testing.assert_allclose(direct, reference, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(cached, direct, rtol=1e-9, atol=1e-12)


def test_exact_with_freq_out_matches_published_sum():
    freq = np.linspace(0.2, 12.0, 90)
    freq_out = freq[::7]
    signal = np.cos(freq) ** 2 + 0.1
    reference = _reference(signal, freq, freq_out, 15.5, "exact")
    direct = ko.smooth(signal, freq, bandwidth=15.5, freq_out=freq_out, method="exact")
    np.testing.assert_allclose(direct, reference, rtol=1e-8, atol=1e-10)
    weights = ko.PrecomputedWeights(freq, bandwidth=15.5, freq_out=freq_out, method="exact")
    np.testing.assert_allclose(weights.apply(signal), reference, rtol=1e-8, atol=1e-10)
    batch = weights.apply_many(np.vstack([signal, 2 * signal]))
    np.testing.assert_allclose(batch[1], 2 * reference, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_cores", [TWO_CORES, None])
@pytest.mark.parametrize("repeat", [1, 100])
def test_n_cores_do_not_change_the_result(repeat, n_cores, method):
    # Only the longer spectrum is enough work for more than one thread.
    spec, freq = _load_spectrum()
    spec = np.tile(spec, repeat)
    freq = np.linspace(freq[0], freq[-1], spec.size)
    one = ko.smooth(spec, freq, bandwidth=40, n_cores=1, method=method)
    many = ko.smooth(spec, freq, bandwidth=40, n_cores=n_cores, method=method)
    np.testing.assert_array_equal(many, one)

    weights = ko.PrecomputedWeights(freq, bandwidth=40, method=method)
    np.testing.assert_array_equal(
        weights.apply(spec, n_cores=n_cores), weights.apply(spec, n_cores=1)
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_cores", [1, TWO_CORES, None])
def test_apply_many_matches_row_by_row(n_cores, method):
    spec, freq = _load_spectrum()
    rows = [spec, np.sqrt(spec), spec[::-1], np.full_like(spec, spec.mean()), 1e30 * spec]
    # 65 rows are enough work for several threads, and leave one over.
    rows = np.vstack(rows * 13)
    weights = ko.PrecomputedWeights(freq, bandwidth=40, method=method)
    batch = weights.apply_many(rows, n_cores=n_cores)
    assert batch.shape == rows.shape
    for row, smoothed in zip(rows, batch):
        np.testing.assert_array_equal(smoothed, weights.apply(row, n_cores=1))

    default_batch = weights.apply_many(rows)
    np.testing.assert_array_equal(default_batch, batch)


@pytest.mark.parametrize("n_cores", [TWO_CORES, None])
@pytest.mark.parametrize("n, bandwidth", [(2001, 0.5), (2001, 7.0), (2001, 40.0), (1_600_001, 40.0)])
def test_log_grid_is_identical_for_any_worker_count(n, bandwidth, n_cores):
    # Only the longest grid is enough work for several threads.
    freq = np.logspace(-1, 1, n)
    signal = np.sin(3 * np.log(freq)) + 1.5
    serial = ko.smooth(signal, freq, bandwidth, n_cores=1)
    np.testing.assert_array_equal(ko.smooth(signal, freq, bandwidth, n_cores=n_cores), serial)

    rows = np.vstack([signal, signal[::-1], 2 * signal])
    for method in METHODS:
        weights = ko.PrecomputedWeights(freq, bandwidth, method=method)
        cached = weights.apply(signal, n_cores=1)
        serial = ko.smooth(signal, freq, bandwidth, method=method)
        np.testing.assert_allclose(cached, serial, rtol=1e-11)
        np.testing.assert_array_equal(weights.apply(signal, n_cores=n_cores), cached)

        batch = weights.apply_many(rows, n_cores=n_cores)
        for row, smoothed in zip(rows, batch):
            np.testing.assert_array_equal(smoothed, weights.apply(row, n_cores=1))
        single = weights.apply_many(signal[None, :], n_cores=n_cores)
        np.testing.assert_array_equal(single[0], cached)
        empty = weights.apply_many(np.empty((0, freq.size)), n_cores=n_cores)
        assert empty.shape == (0, freq.size)


def test_endpoints_are_computed():
    freq = np.arange(1, 30, dtype=np.float64)
    signal = np.zeros_like(freq)
    signal[0] = 1.0
    smoothed = ko.smooth(signal, freq, bandwidth=40, method="exact")
    assert smoothed[0] > smoothed[1]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [40, 20_000])
def test_constant_signal_is_unchanged(n, method):
    freq = np.arange(1, n, dtype=np.float64)
    smoothed = ko.smooth(np.full(freq.shape, 3.5), freq, bandwidth=40, method=method)
    np.testing.assert_allclose(smoothed, 3.5, rtol=1e-12)


def test_column_vectors_are_accepted():
    spec, freq = _load_spectrum()
    column_spec = spec.reshape(-1, 1)
    column_freq = freq.reshape(-1, 1)
    flat = ko.smooth(spec, freq, bandwidth=40)
    column = ko.smooth(column_spec, column_freq, bandwidth=40)
    np.testing.assert_array_equal(column, flat)


def _unaligned(values):
    """Copy ``values`` into a C-contiguous float64 array that is not aligned."""
    values = np.asarray(values, dtype=np.float64)
    buffer = bytearray(values.nbytes + 8)
    base = np.frombuffer(buffer, dtype=np.uint8).ctypes.data
    offset = next(k for k in range(1, 8) if (base + k) % values.itemsize)
    out = np.ndarray(values.shape, dtype=np.float64, buffer=buffer, offset=offset)
    out[...] = values
    assert out.flags.c_contiguous
    assert not out.flags.aligned
    return out


def test_unaligned_inputs_match_aligned_copies():
    rng = np.random.default_rng(3)
    freq = np.sort(rng.uniform(0.5, 20.0, 40))
    freq_out = np.linspace(1.0, 18.0, 15)
    signal = rng.uniform(0.1, 2.0, freq.size)
    expected = ko.smooth(signal, freq, bandwidth=10, freq_out=freq_out)

    for name in ("signal", "freq_in", "freq_out"):
        args = {"signal": signal, "freq_in": freq, "freq_out": freq_out}
        args[name] = _unaligned(args[name])
        before = args[name].copy()
        result = ko.smooth(args["signal"], args["freq_in"], 10, freq_out=args["freq_out"])
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(args[name], before)

    weights = ko.PrecomputedWeights(_unaligned(freq), 10, freq_out=_unaligned(freq_out))
    reference = ko.PrecomputedWeights(freq, 10, freq_out=freq_out)
    np.testing.assert_array_equal(weights.apply(_unaligned(signal)), reference.apply(signal))

    rows = np.vstack([signal, signal[::-1], np.sqrt(signal)])
    unaligned_rows = _unaligned(rows)
    batch = weights.apply_many(unaligned_rows)
    assert batch.shape == (3, freq_out.size)
    np.testing.assert_array_equal(batch, reference.apply_many(rows))
    np.testing.assert_array_equal(unaligned_rows, rows)
    for row, smoothed in zip(rows, batch):
        np.testing.assert_array_equal(smoothed, reference.apply(row))


def test_unusual_array_layouts_match_plain_copies():
    rng = np.random.default_rng(5)
    freq = np.sort(rng.uniform(0.5, 20.0, 41))
    signal = rng.uniform(0.1, 2.0, freq.size)
    weights = ko.PrecomputedWeights(freq, bandwidth=12)
    expected = weights.apply(signal)

    strided = np.empty(2 * freq.size)
    strided[::2] = signal
    read_only = signal.copy()
    read_only.flags.writeable = False
    variants = (strided[::2], read_only, signal.astype(">f8"), signal[::-1], signal.astype(np.float32))
    for variant in variants:
        plain = np.array(variant, dtype=np.float64)
        assert plain.flags.c_contiguous and plain.flags.aligned
        np.testing.assert_array_equal(weights.apply(variant), weights.apply(plain))
        np.testing.assert_array_equal(ko.smooth(variant, freq, 12), ko.smooth(plain, freq, 12))
    np.testing.assert_array_equal(weights.apply(strided[::2]), expected)

    rows = np.vstack([signal, signal[::-1], signal * 2])
    fortran = np.asfortranarray(rows)
    assert not fortran.flags.c_contiguous
    np.testing.assert_array_equal(weights.apply_many(fortran), weights.apply_many(rows))

    empty = weights.apply_many(np.empty((0, freq.size)))
    assert empty.shape == (0, freq.size)
    single = weights.apply_many(signal[None, :])
    np.testing.assert_array_equal(single[0], expected)


def test_precomputed_weights_report_their_parameters():
    _, freq = _load_spectrum()
    weights = ko.PrecomputedWeights(freq, bandwidth=25.5, freq_out=freq[::50])
    assert ko.PrecomputedWeights.__module__ == "fast_konno_ohmachi"
    assert weights.bandwidth == 25.5
    assert weights.method == "exact"
    np.testing.assert_array_equal(weights.freq_in, freq)
    np.testing.assert_array_equal(weights.freq_out, freq[::50])
    assert ko.PrecomputedWeights(freq, method="truncated").method == "truncated"
    text = repr(weights)
    assert text.startswith("PrecomputedWeights(")
    assert "bandwidth=40.0," in repr(ko.PrecomputedWeights(freq))
    assert "bandwidth=1e-20," in repr(ko.PrecomputedWeights(freq, bandwidth=1e-20))
    assert "bandwidth=25.5" in text and "method='exact'" in text


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("grid", ["linear", "log"])
def test_precomputed_weights_survive_pickle_and_copy(method, grid):
    if grid == "linear":
        spec, freq = _load_spectrum()
        freq_out = freq[::7]
    else:
        freq = np.logspace(-2, 2, 300)
        freq_out = None
        spec = np.sin(np.log(freq)) ** 2 + 0.3
    weights = ko.PrecomputedWeights(freq, bandwidth=30, freq_out=freq_out, method=method)
    expected = weights.apply(spec)
    clones = [pickle.loads(pickle.dumps(weights)), copy.deepcopy(weights), copy.copy(weights)]
    clones += [
        pickle.loads(pickle.dumps(weights, protocol))
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ]
    for clone in clones:
        assert isinstance(clone, ko.PrecomputedWeights)
        assert clone.method == method and clone.bandwidth == 30
        np.testing.assert_array_equal(clone.freq_out, weights.freq_out)
        np.testing.assert_array_equal(clone.apply(spec), expected)


def test_integer_batches_match_float_batches():
    spec, freq = _load_spectrum()
    weights = ko.PrecomputedWeights(freq, bandwidth=40)
    rows = np.vstack([spec, spec[::-1]])
    counts = np.round(rows * 100.0).astype(np.int32)
    np.testing.assert_array_equal(weights.apply_many(counts), weights.apply_many(counts.astype(np.float64)))
    np.testing.assert_array_equal(weights.apply(counts[0]), weights.apply(counts[0].astype(np.float64)))


@pytest.mark.parametrize(
    "freq",
    [
        np.array([0.1, 0.0, 0.3]),
        np.array([0.2, -1.0, 0.4]),
        np.array([0.1, np.nan, 0.3]),
        np.array([0.1, np.inf, 0.3]),
        np.array([0.1, 0.4, 0.2]),
        np.array([0.1, 0.2, 0.2]),
        np.array([]),
    ],
)
def test_bad_frequencies_raise(freq):
    signal = np.ones_like(freq)
    with pytest.raises(ValueError):
        ko.smooth(signal, freq, bandwidth=40)
    with pytest.raises(ValueError):
        ko.PrecomputedWeights(freq, bandwidth=40)


@pytest.mark.parametrize("bandwidth", [0, -5, np.inf, np.nan])
def test_bad_bandwidth_raises(bandwidth):
    freq = np.arange(1, 6, dtype=np.float64)
    signal = np.ones_like(freq)
    with pytest.raises(ValueError):
        ko.smooth(signal, freq, bandwidth=bandwidth)


def _n_cores_calls():
    freq = np.arange(1, 8, dtype=np.float64)
    signal = np.ones_like(freq)
    weights = ko.PrecomputedWeights(freq, bandwidth=40)
    rows = np.vstack([signal, signal])
    return (
        lambda n_cores: ko.smooth(signal, freq, n_cores=n_cores),
        lambda n_cores: weights.apply(signal, n_cores=n_cores),
        lambda n_cores: weights.apply_many(rows, n_cores=n_cores),
    )


# Integers beyond 64 bits are out of range like any other count, so they raise
# ValueError as well, not OverflowError.
@pytest.mark.parametrize("n_cores", [0, -1, 10**6, np.int64(10**6), 2**70, -(2**70), 2**200])
def test_out_of_range_n_cores_raise_value_error(n_cores):
    for call in _n_cores_calls():
        with pytest.raises(ValueError, match="n_cores") as raised:
            call(n_cores)
        assert not isinstance(raised.value, OverflowError)
        assert str(n_cores) in str(raised.value)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs Linux")
@pytest.mark.skipif(not _accepts_n_cores(2), reason="needs two logical CPUs")
def test_n_cores_follow_the_cores_that_are_left():
    before = os.sched_getaffinity(0)
    try:
        assert _accepts_n_cores(2)
        os.sched_setaffinity(0, {min(before)})
        # The number of cores may be a second old.
        time.sleep(1.1)
        assert not _accepts_n_cores(2)
        assert _accepts_n_cores(1)
    finally:
        os.sched_setaffinity(0, before)
    # More cores count at once.
    assert _accepts_n_cores(2)


@pytest.mark.parametrize("n_cores", [2.5, "2", [2]])
def test_non_integer_n_cores_raise_type_error(n_cores):
    for call in _n_cores_calls():
        with pytest.raises(TypeError):
            call(n_cores)


def test_exact_weights_for_a_very_long_record():
    # 200000 frequencies have 2e10 pairs of weights, 160 GB of them. The
    # smoother must not store or visit them.
    freq = np.linspace(0.01, 100.0, 200_000)
    signal = np.cos(freq) + 1.5
    pick = np.array([0, 1, 57, 3_000, 77_777, 199_999])
    weights = ko.PrecomputedWeights(freq, bandwidth=40, method="exact")
    reference = _reference(signal, freq, freq[pick], 40, "exact")
    np.testing.assert_allclose(weights.apply(signal)[pick], reference, rtol=1e-10)
    np.testing.assert_allclose(ko.smooth(signal, freq)[pick], reference, rtol=1e-10)


@pytest.mark.skipif(sys.platform != "linux", reason="sets a limit on Linux")
def test_a_batch_needs_little_more_memory_than_its_result():
    # Every output uses the full window here, because the truncated one is empty.
    code = """
        import resource
        import numpy as np
        import fast_konno_ohmachi as ko

        freq_out = np.linspace(5, 6, 10_000)
        weights = ko.PrecomputedWeights([1.0, 2.0], freq_out=freq_out, method="truncated")
        rows = np.ones((2000, 2))
        with open("/proc/self/statm") as statm:
            used = int(statm.read().split()[0]) * resource.getpagesize()
        # The result takes 153 MiB.
        limit = used + 200 * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        result = weights.apply_many(rows, n_cores=1)
        assert result.shape == (2000, 10_000)
        assert abs(result.min() - 1) < 1e-14 and abs(result.max() - 1) < 1e-14
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=60)


@pytest.mark.skipif(sys.platform != "linux", reason="sets a limit on Linux")
@pytest.mark.parametrize(
    "samples, outputs, first, rows, scale, n_cores, spare, fits",
    [
        # Five million numbers take 38.2 MiB. The limit leaves room for some of
        # what a call needs, but not for the next large part.
        pytest.param(1, 5, 1.0, 1, 1.0, 1, 20, False, id="the result"),
        pytest.param(1, 5, 5.0, 1, 1.0, 1, 57, False, id="outputs with empty windows"),
        pytest.param(1, 5, 5.0, 4, 1.0, None, 172, False, id="the same in threads"),
        pytest.param(5e6, 0, 1.0, 1, 1e-200, 1, 20, False, id="a second try with another scale"),
        pytest.param(1, 5, 1.0, 4, 1.0, None, 153, True, id="only the threads"),
    ],
)
def test_too_little_memory(samples, outputs, first, rows, scale, n_cores, spare, fits):
    code = f"""
        import resource
        import numpy as np
        import fast_konno_ohmachi as ko

        # The first output has every sample in its window.
        freq_in = np.linspace(1.0, 1.001, {int(samples)})
        freq_out = np.linspace({first} + 0.01, {first} + 0.1, {outputs} * 10**6)
        freq_out = np.append(1.0, freq_out)
        weights = ko.PrecomputedWeights(freq_in, freq_out=freq_out, method="truncated")
        signals = np.full(({rows}, freq_in.size), {scale})
        with open("/proc/self/statm") as statm:
            used = int(statm.read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (used + {spare} * 2**20, resource.RLIM_INFINITY))
        smoothed = None
        try:
            smoothed = weights.apply_many(signals, n_cores={n_cores})
        except MemoryError as error:
            assert "could not allocate" in str(error)
        assert (smoothed is not None) == {fits}
        resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        smoothed = weights.apply_many(signals, n_cores={n_cores})
        assert abs(smoothed / {scale} - 1).max() < 1e-12
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=60)


@pytest.mark.parametrize("n", [1, 2, 3, 37, 400])
def test_exact_weights_on_one_grid_match_the_published_sum(n):
    rng = np.random.default_rng(n)
    freq = np.sort(rng.uniform(0.1, 30.0, n)) + np.arange(n) * 1e-9
    signals = rng.uniform(0.2, 3.0, (5, n))
    reference = np.vstack([_reference(s, freq, freq, 9.5, "exact") for s in signals])
    weights = ko.PrecomputedWeights(freq, bandwidth=9.5, method="exact")
    batch = weights.apply_many(signals)
    np.testing.assert_allclose(batch, reference, rtol=1e-11, atol=0)
    for row, smoothed in zip(signals, batch):
        np.testing.assert_array_equal(weights.apply(row), smoothed)
        np.testing.assert_allclose(
            ko.smooth(row, freq, 9.5, method="exact"), smoothed, rtol=1e-11, atol=0
        )


def test_bad_method_cores_and_shapes_raise():
    freq = np.arange(1, 8, dtype=np.float64)
    signal = np.ones_like(freq)
    with pytest.raises(ValueError):
        ko.smooth(signal, freq, method="standard")
    with pytest.raises(ValueError):
        ko.smooth(signal, freq, n_cores=0)
    with pytest.raises(ValueError):
        ko.smooth(signal[:-1], freq)
    weights = ko.PrecomputedWeights(freq, bandwidth=40)
    with pytest.raises(ValueError):
        weights.apply(signal[:-1])
    with pytest.raises(ValueError):
        weights.apply_many(signal)
    with pytest.raises(ValueError):
        weights.apply_many(np.ones((2, freq.size - 1)))
    with pytest.raises(TypeError):
        weights(signal)


# Proxies of different arrays have the same type.
_ARRAYS = [np.array(2.0), np.array(3.0 + 1.0j).view(type("Kept", (np.ndarray,), {}))]
REAL_PROXY, COMPLEX_PROXY = map(weakref.proxy, _ARRAYS)
_FLOAT = type("Float", (float,), {})(5.5)


def _objects(*items):
    """An array of exactly these objects, whatever NumPy could turn them into."""
    array = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        array[i] = item
    return array


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0 + 1.0j, 2.0, 3.0]),
        np.array(["1", "2", "3"]),
        np.array([1, 2, 3], dtype="datetime64[s]"),
        np.array([1.0 + 1.0j, 2.0, 3.0], dtype=object),
        np.array([1.0, np.complex128(2.0 + 1.0j), 3.0], dtype=object),
        np.array([1.0, 2.0, "3"], dtype=object),
        np.array([b"1", 2.0, 3.0], dtype=object),
        np.array([1.0, None, 3.0], dtype=object),
        np.array([1, 2, 3], dtype="timedelta64[s]"),
        _objects(1.0, np.array(2.0 + 1.0j), 3.0),
        _objects(np.array(1.0), np.array("2"), np.array(3.0)),
        _objects(1.0, np.datetime64(2, "s"), 3.0),
        _objects(np.int64(1), np.timedelta64(2, "s"), np.int64(3)),
        _objects(1.0, 2.0, [3.0]),
        _objects(1.0, REAL_PROXY, COMPLEX_PROXY),
    ],
)
def test_other_types_than_real_numbers_raise_type_error(values):
    freq = [1.0, 2.0, 3.0]
    weights = ko.PrecomputedWeights(freq)
    calls = (
        lambda: ko.smooth(values, freq),
        lambda: ko.smooth(freq, values),
        lambda: ko.PrecomputedWeights(values),
        lambda: weights.apply(values),
        lambda: weights.apply_many(values[None, :]),
    )
    for call in calls:
        with pytest.raises(TypeError, match="expected real numbers"):
            call()


def test_objects_that_are_real_numbers_are_accepted():
    numbers = [REAL_PROXY, 2.5, np.float32(3), np.uint8(4), Fraction(9, 2), Decimal("4.75")]
    numbers += [np.array(5), weakref.proxy(_FLOAT), np.array(6.0), 7]
    values = _objects(True, *numbers)
    plain = values.astype(np.float64)
    np.testing.assert_array_equal(ko.smooth(_objects(np.bool_(1), *numbers), plain), ko.smooth(plain, plain))
    np.testing.assert_array_equal(ko.smooth(values, values), ko.smooth(plain, plain))
    weights = ko.PrecomputedWeights(values)
    np.testing.assert_array_equal(weights.apply_many(values[None, :])[0], weights.apply(plain))


def test_version_matches_the_package():
    assert ko.__version__ == importlib.metadata.version("fast-konno-ohmachi")
