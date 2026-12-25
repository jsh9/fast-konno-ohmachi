"""The recorded earthquakes that the tests and the README plots smooth."""

from pathlib import Path

import numpy as np
import scipy.io as sio

DEMO = Path(__file__).resolve().parents[1] / "demo"

# Sampling interval of both accelerograms, in seconds.
INTERVAL = 0.02


def spectrum_of(acceleration, interval):
    """Frequencies in Hz and the Fourier amplitude spectrum in cm/s, without
    the sample at 0 Hz, which has no place on a logarithmic axis."""
    acceleration = np.asarray(acceleration, dtype=np.float64)
    frequency = np.fft.rfftfreq(acceleration.size, interval)
    amplitude = np.abs(np.fft.rfft(acceleration - acceleration.mean())) * interval
    return frequency[1:], amplitude[1:]


def el_centro():
    """Imperial Valley 1940: the first strong accelerogram ever recorded close
    to a fault. 2688 samples."""
    return np.loadtxt(DEMO / "el_centro_1940.txt")


def mexico_city():
    """Michoacan 1985 on the lake bed of Mexico City, which rang at 0.5 Hz. 9004
    samples."""
    return np.loadtxt(DEMO / "mexico_city_1985.txt")


def tohoku_spectrum():
    """Tohoku-Oki 2011, of which this repository only has the spectrum."""
    data = sio.loadmat(DEMO / "spectrum.mat")
    frequency = np.ravel(data["freq"]).astype(np.float64)
    return frequency, np.ravel(data["spec"]).astype(np.float64)


SPECTRA = {
    "el_centro_1940": lambda: spectrum_of(el_centro(), INTERVAL),
    "mexico_city_1985": lambda: spectrum_of(mexico_city(), INTERVAL),
    "tohoku_2011": tohoku_spectrum,
}
