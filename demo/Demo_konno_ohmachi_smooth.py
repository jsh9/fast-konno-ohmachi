"""
Smooth the Fourier amplitude spectra of three well-known earthquakes.

    pip install fast-konno-ohmachi scipy matplotlib
    python demo/Demo_konno_ohmachi_smooth.py         # shows the figures
    python demo/Demo_konno_ohmachi_smooth.py --save  # writes demo/example-*.png

Two of the records are accelerograms, el_centro_1940.txt and
mexico_city_1985.txt. The third, spectrum.mat, is the spectrum of a ground
acceleration recorded at a KiK-net station during the 2011/3/11 Magnitude-9.0
Tohoku-Oki earthquake.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

import fast_konno_ohmachi as ko

HERE = Path(__file__).resolve().parent
BANDWIDTH = 40
INTERVAL = 0.02  # seconds between samples, in both accelerograms

INK, SECONDARY, GRID, RAW, SMOOTH = "#191919", "#666666", "#e4e4e4", "#b4b4b4", "#257de0"


def fourier_spectrum(acceleration, interval):
    """Frequencies and Fourier amplitudes, without the one at 0 Hz."""
    freq = np.fft.rfftfreq(acceleration.size, interval)
    spec = np.abs(np.fft.rfft(acceleration - acceleration.mean())) * interval
    return freq[1:], spec[1:]


def load_records():
    """Name, title, acceleration (if there is one), frequencies, spectrum."""
    for name, title in (
        ("el_centro_1940", "El Centro, California, 1940"),
        ("mexico_city_1985", "Mexico City (station SCT), 1985"),
    ):
        acceleration = np.loadtxt(HERE / f"{name}.txt")
        yield name, title, acceleration, *fourier_spectrum(acceleration, INTERVAL)
    data = sio.loadmat(HERE / "spectrum.mat")
    yield "tohoku_2011", "Tohoku-Oki, Japan, 2011", None, data["freq"].ravel(), data["spec"].ravel()


def tidy(axes, xlabel, ylabel):
    axes.set_xlabel(xlabel, color=SECONDARY)
    axes.set_ylabel(ylabel, color=SECONDARY)
    axes.tick_params(which="both", colors=SECONDARY, length=0)
    axes.grid(color=GRID, lw=0.7)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)


def draw(title, acceleration, freq, spec, smoothed):
    if acceleration is None:
        # That file does not say what its units are.
        figure, right = plt.subplots(figsize=(8, 3.2), layout="constrained")
        unit = ""
    else:
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(8, 3.2), layout="constrained", width_ratios=(2, 3)
        )
        seconds = np.arange(acceleration.size) * INTERVAL
        left.plot(seconds, acceleration, color=SECONDARY, lw=0.6)
        left.margins(x=0)
        tidy(left, "Time [s]", "Acceleration [cm/s²]")
        unit = " [cm/s]"
    right.loglog(freq, spec, color=RAW, lw=0.6, label="Raw spectrum")
    right.loglog(freq, smoothed, color=SMOOTH, lw=2, label=f"Konno-Ohmachi, b = {BANDWIDTH}")
    # Below 0.05 Hz these records hold little but noise and filter effects.
    shown = freq >= 0.05
    right.set_xlim(0.05, freq[-1])
    right.set_ylim(smoothed[shown].min() / 5, spec.max() * 1.6)
    right.xaxis.set_major_formatter("{x:g}")
    tidy(right, "Frequency [Hz]", f"Fourier amplitude{unit}")
    right.legend(loc="lower center", frameon=False, labelcolor=INK)
    figure.suptitle(title, color=INK, fontsize=12, fontweight="bold")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--save", action="store_true", help="write demo/example-*.png")
    arguments = parser.parse_args()

    for name, title, acceleration, freq, spec in load_records():
        started = time.perf_counter()
        smoothed = ko.smooth(spec, freq, bandwidth=BANDWIDTH)
        elapsed = time.perf_counter() - started
        print(f"{title}: smoothed {freq.size} points in {elapsed * 1e6:.0f} microseconds")
        figure = draw(title, acceleration, freq, spec, smoothed)
        if arguments.save:
            figure.savefig(HERE / f"example-{name.replace('_', '-')}.png", dpi=200)
    if not arguments.save:
        plt.show()


if __name__ == "__main__":
    main()
