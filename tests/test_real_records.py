"""Smoothing recorded earthquakes, from the accelerogram to the smooth spectrum.

The expected values in tests/references/ were not computed by this library.
They come from the published formula summed with 30 significant digits, and from
four other libraries. See tools/generate_references.py.
"""

from pathlib import Path

import numpy as np
import pytest

import fast_konno_ohmachi as ko

from .records import INTERVAL, SPECTRA, el_centro, mexico_city, spectrum_of

BANDWIDTHS = [10, 20, 40, 100, 188.5]
METHODS = {"exact": "exact", "cut": "truncated"}
# Largest relative error at any output. The cut window is a sum of cosines that
# is good to about 1e-12 of the largest sample in the window, and a quiet output
# next to a loud peak magnifies that.
TOLERANCE = {"exact": 1e-11, "cut": 1e-9}


@pytest.fixture(scope="module", params=SPECTRA)
def record(request):
    """Frequency, amplitude, and the table of expected values of one record."""
    frequency, amplitude = SPECTRA[request.param]()
    path = Path(__file__).parent / "references" / f"{request.param}.csv"
    expected = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    np.testing.assert_allclose(frequency[_picked(expected)], expected["frequency"], rtol=1e-14)
    return frequency, amplitude, expected


def _picked(expected):
    return expected["index"].astype(int)


def _column(window, bandwidth):
    return f"{window}_b{bandwidth}".replace(".", "")


def _formula(amplitude, frequency, outputs, bandwidth, window):
    """The published formula in NumPy, all pairs at once."""
    x = bandwidth * np.log10(frequency[None, :] / outputs[:, None])
    weights = np.sinc(x / np.pi) ** 4
    if window == "cut":
        weights[np.abs(x) > 3 + 1e-12] = 0
    with np.errstate(invalid="ignore"):  # no sample in a cut window: NaN
        return weights @ amplitude / weights.sum(axis=1)


def test_accelerograms_match_their_catalog_entries():
    # Peak accelerations and their times, as printed in the original files.
    acceleration = el_centro()
    assert acceleration.size == 2688
    assert np.max(np.abs(acceleration)) == 341.7
    assert np.argmax(np.abs(acceleration)) * INTERVAL == pytest.approx(2.12)
    acceleration = mexico_city()
    assert acceleration.size == 9004
    assert (acceleration.max(), acceleration.min()) == (158.398, -167.918)
    assert np.argmin(acceleration) * INTERVAL == pytest.approx(58.07, abs=0.02)


@pytest.mark.parametrize("window", METHODS)
@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
def test_matches_the_formula_in_high_precision(record, bandwidth, window):
    frequency, amplitude, expected = record
    picked, target = _picked(expected), expected[_column(window, bandwidth)]
    options = {"bandwidth": bandwidth, "method": METHODS[window]}
    rtol = TOLERANCE[window]

    everywhere = ko.smooth(amplitude, frequency, **options)
    np.testing.assert_allclose(everywhere[picked], target, rtol=rtol)

    outputs = frequency[picked]
    chosen = ko.smooth(amplitude, frequency, freq_out=outputs, **options)
    np.testing.assert_allclose(chosen, target, rtol=rtol)

    weights = ko.PrecomputedWeights(frequency, **options)
    np.testing.assert_allclose(weights.apply(amplitude)[picked], target, rtol=rtol)
    weights = ko.PrecomputedWeights(frequency, freq_out=outputs, **options)
    batch = weights.apply_many(np.vstack([amplitude, 981 * amplitude, amplitude]))
    np.testing.assert_allclose(batch, target * np.array([[1], [981], [1]]), rtol=rtol)


@pytest.mark.parametrize("library", ["obspy", "pykooh", "konnoohmachi", "pykooh_cut", "hvsrpy_cut"])
def test_matches_other_libraries(record, library):
    frequency, amplitude, expected = record
    window = "cut" if library.endswith("_cut") else "exact"
    smoothed = ko.smooth(amplitude, frequency, bandwidth=40, method=METHODS[window])
    np.testing.assert_allclose(
        smoothed[_picked(expected)], expected[f"{library}_b40"], rtol=TOLERANCE[window]
    )


@pytest.mark.parametrize("window", METHODS)
@pytest.mark.parametrize("bandwidth", [20, 188.5])
@pytest.mark.parametrize("spacing", ["same", "log"])
def test_every_output_matches_the_formula(spacing, bandwidth, window):
    frequency, amplitude = SPECTRA["el_centro_1940"]()
    outputs = frequency if spacing == "same" else np.geomspace(0.05, 24.0, 500)
    smoothed = ko.smooth(
        amplitude, frequency, bandwidth, freq_out=outputs, method=METHODS[window]
    )
    target = _formula(amplitude, frequency, outputs, bandwidth, window)
    if window == "cut":
        # Where the cut window holds no sample, the library uses the full one.
        full = _formula(amplitude, frequency, outputs, bandwidth, "exact")
        target = np.where(np.isfinite(target), target, full)
    np.testing.assert_allclose(smoothed, target, rtol=TOLERANCE[window])


def test_overlapping_time_windows_in_one_batch():
    # Spectral ratios average many short windows of one record.
    acceleration = mexico_city()
    length = 1500
    starts = range(0, acceleration.size - length, 500)
    spectra = [spectrum_of(acceleration[start : start + length], INTERVAL) for start in starts]
    frequency = spectra[0][0]
    amplitudes = np.vstack([amplitude for _, amplitude in spectra])
    assert amplitudes.shape == (16, 750)
    smoothed = ko.PrecomputedWeights(frequency, bandwidth=40).apply_many(amplitudes)
    for row, amplitude in zip(smoothed, amplitudes):
        target = _formula(amplitude, frequency, frequency, 40, "exact")
        np.testing.assert_allclose(row, target, rtol=TOLERANCE["exact"])


def test_mexico_city_keeps_its_two_second_resonance():
    # The lake bed under this station amplifies ground motion at 0.5 Hz, which
    # is what the record is known for. Smoothing must not move or erase it.
    frequency, amplitude = SPECTRA["mexico_city_1985"]()
    smoothed = ko.smooth(amplitude, frequency, bandwidth=40)
    assert 0.45 < frequency[np.argmax(smoothed)] < 0.55
    assert smoothed.max() > 10 * smoothed[np.argmin(np.abs(frequency - 2.0))]


@pytest.mark.parametrize("window", METHODS)
def test_smoothing_real_spectra_behaves_like_an_average(record, window):
    frequency, amplitude, _ = record
    roughness = []
    for bandwidth in (188.5, 40, 10):
        smoothed = ko.smooth(amplitude, frequency, bandwidth, method=METHODS[window])
        assert amplitude.min() <= smoothed.min() and smoothed.max() <= amplitude.max()
        roughness.append(np.abs(np.diff(np.log(smoothed))).sum())
    # Each step to a lower bandwidth smooths more.
    assert np.abs(np.diff(np.log(amplitude))).sum() > roughness[0] > roughness[1] > roughness[2]
