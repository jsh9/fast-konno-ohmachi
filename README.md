# _Fast_ Konno-Ohmachi

Konno-Ohmachi spectral smoothing for Python, written in Rust.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="demo/benchmark-dark.svg">
    <img alt="Bar chart of the time to smooth a 15,000-point spectrum: fast-konno-ohmachi 0.00008 s, konnoohmachi 4.48 s, pykooh 6.63 s, obspy 19.65 s" src="demo/benchmark-light.svg">
  </picture>
</p>

<p align="center">
  <i>Smoothing a 15,000-point spectrum with the exact window, on one CPU core.</i>
</p>

- **More than 75,000 times faster than [pykooh](https://github.com/arkottke/pykooh)**, 50,000 times faster than [konnoohmachi](https://github.com/HerrMuellerluedenscheid/konnoohmachi), and 200,000 times faster than [obspy](https://github.com/obspy/obspy) on that spectrum. [hvsrpy](https://github.com/jpvantassel/hvsrpy) only has a cut window, for which this library is 6,700 times faster.
- **The gap depends on the length.** It is 270 times over pykooh at 500 points, and it keeps growing past 15,000. See [Benchmarks](#benchmarks).
- **Same results.** pykooh, konnoohmachi, and obspy agree with it to about 1e-14.

## Why it is so fast

Two things, which multiply. These are the times for the spectrum above:

| | Time | Faster than the row above |
|---|---|---|
| pykooh, compiled with Numba | 6.63 s | |
| **1. Rust**: the same sums in plain Rust | 2.8 s | 2.4x |
| **1. Rust**: with SIMD instructions | 0.22 s | 13x |
| **2. A different algorithm**: this library | 0.000084 s | 2,600x |

**1. Rust.** The code compiles to machine code for every CPU family, and uses the widest vector instructions the CPU has (AVX-512, AVX2, or NEON) to work on up to eight numbers at a time.

**2. The algorithm.** Konno-Ohmachi smoothing replaces every point of a spectrum by a weighted average of all points. The obvious way is to compute a weight for every pair of points: 225 million of them for 15,000 points, each with a sine. Twice the points take four times as long.

This library never looks at pairs. On a logarithmic frequency axis, the Konno-Ohmachi window has the same shape everywhere, and it is perfectly smooth: its Fourier transform is zero beyond a fixed limit. Such a window loses nothing if it is only known at evenly spaced positions, just as a band-limited sound loses nothing when it is sampled. So the library

1. collects the points of the spectrum on an evenly spaced grid with a few hundred positions,
2. smooths that small grid,
3. reads the result off the grid at each output frequency.

Every point is visited once on the way in and once on the way out, so twice the points take at most twice as long. This is not an approximation in practice: the error is smaller than the rounding error of double precision. See [How it works](#how-it-works) for more.

## Installation

```bash
pip install fast-konno-ohmachi
```

There are wheels for CPython 3.10 and newer on Linux, macOS, and Windows, for x86-64 and arm64. NumPy is the only dependency. Installing from source needs a Rust toolchain.

## Usage

Smooth the spectrum of an accelerogram:

```python
import numpy as np
import fast_konno_ohmachi as ko

acceleration = np.loadtxt("demo/el_centro_1940.txt")
interval = 0.02  # seconds between samples

freq = np.fft.rfftfreq(acceleration.size, interval)[1:]  # without 0 Hz
spectrum = np.abs(np.fft.rfft(acceleration))[1:] * interval

smoothed = ko.smooth(spectrum, freq, bandwidth=40)
```

`bandwidth` is the `b` of Konno and Ohmachi. Lower values smooth more, and 40 is the default. The frequencies have to be positive and increasing, which is why the sample at 0 Hz has to go. Their spacing can be anything.

Get the result at frequencies of your choice, for example 100 of them, evenly spaced on a logarithmic axis:

```python
freq_out = np.geomspace(0.1, 25, 100)
smoothed = ko.smooth(spectrum, freq, bandwidth=40, freq_out=freq_out)
```

Smooth many spectra that share their frequencies, such as the components of a record or the time windows of a spectral ratio:

```python
spectra = np.vstack([spectrum, 2 * spectrum, 3 * spectrum])  # one per row

weights = ko.PrecomputedWeights(freq, bandwidth=40)
smoothed = weights.apply_many(spectra)     # all rows, on all cores
smoothed_first = weights.apply(spectra[0])  # one spectrum
```

`PrecomputedWeights` needs memory in proportion to the length of the spectrum, not to its square. It can be pickled and copied.

Cut the window off at `|b log10(f / fc)| = 3`, as hvsrpy does, and pykooh with `simplified=True`:

```python
smoothed = ko.smooth(spectrum, freq, bandwidth=40, method="approx")
```

Use this to match results made that way, or to keep a very loud band from leaking into a quiet one far from it. It is slower than the default on all but short spectra. If an output frequency has no sample inside the cut, that one output uses the full window.

`n_cores` is how many cores a call may use. It is 1 by default for `smooth` and `apply`. `None` means all of them, and is the default for `apply_many`. A single spectrum shorter than about 50,000 points is done before a second thread would have started, so it always runs on one core. The result does not depend on `n_cores`, not even in the last bit.

## Examples

Each figure shows a raw Fourier amplitude spectrum in gray, and the same spectrum smoothed with a bandwidth of 40 in blue. `demo/Demo_konno_ohmachi_smooth.py` draws them.

**Imperial Valley, 1940.** The El Centro record, the best known accelerogram in earthquake engineering.

![Acceleration at El Centro in 1940, and its spectrum before and after smoothing](demo/example-el-centro-1940.png)

**Michoacan, 1985.** Recorded in Mexico City, 400 km from the earthquake. The soft lake bed under the station rang at 0.5 Hz, and the smooth spectrum shows it as a clear peak.

![Acceleration in Mexico City in 1985, and its spectrum before and after smoothing](demo/example-mexico-city-1985.png)

**Tohoku-Oki, 2011.** The 15,000-point spectrum behind the benchmarks.

![Spectrum of the 2011 Tohoku-Oki earthquake before and after smoothing](demo/example-tohoku-2011.png)

The first two records are in the public domain, from NOAA's [Strong Motion Earthquake Data Values of Digitized Strong-Motion Accelerograms, 1933-1994](https://doi.org/10.25921/4ac6-8z18).

## Benchmarks

Times for the spectrum in `demo/`, a ground acceleration recorded during the 2011 Tohoku-Oki earthquake: 15,000 linearly spaced frequencies from 0.0033 to 50 Hz, with a bandwidth of 40. Everything runs on one core of an x86-64 Linux VM (Intel Xeon, 2.8 GHz) with Python 3.13, pykooh 0.5.1, konnoohmachi 1.0.0, obspy 1.5.2, and hvsrpy 2.1.0. Each time is the best of at least three runs, or a single run if it takes more than ten seconds. The time numba takes to compile pykooh and hvsrpy is left out.

### One spectrum, exact window

The shorter spectra are every 30th, 10th, and 3rd sample of the record.

| Frequencies | fast-konno-ohmachi | konnoohmachi | pykooh | obspy | vs konnoohmachi | vs pykooh | vs obspy |
|---|---|---|---|---|---|---|---|
| 500 | 28.5 µs | 5.17 ms | 7.71 ms | 30.2 ms | 180x | 270x | 1,100x |
| 1,500 | 37.0 µs | 45.1 ms | 67.4 ms | 229 ms | 1,200x | 1,800x | 6,200x |
| 5,000 | 56.0 µs | 496 ms | 739 ms | 2.34 s | 8,800x | 13,000x | 42,000x |
| 15,000 | 83.6 µs | 4.48 s | 6.63 s | 19.7 s | 54,000x | 79,000x | 240,000x |

The other libraries visit every pair of input and output frequency, so ten times as many points take about a hundred times as long. For fast-konno-ohmachi they take 2.3 times as long.

With fewer outputs the gap is smaller. At 419 of them, 100 per decade, fast-konno-ohmachi takes 69 µs and pykooh 187 ms, which is 2,700 times as long.

That machine has AVX-512. The same spectrum of 15,000 points takes 106 µs with AVX2 only, and 233 µs with neither. The first call in a process takes about half a millisecond more, mostly to plan an FFT that later calls reuse.

### One spectrum, cut window

This is `method="approx"`, pykooh's `simplified=True`, and the only window hvsrpy has. "15,000 outputs" is one per input, and "419 outputs" is 100 per decade.

| Outputs | fast-konno-ohmachi | pykooh | hvsrpy | vs pykooh | vs hvsrpy |
|---|---|---|---|---|---|
| 15,000 | 465 µs | 1.20 s | 3.12 s | 2,600x | 6,700x |
| 419 | 235 µs | 13.3 ms | 23.3 ms | 57x | 99x |

Below 0.01 Hz, 18 of the 419 outputs have no sample in their window. There hvsrpy gives 0 and pykooh gives NaN, while fast-konno-ohmachi uses the full window. The other outputs of hvsrpy agree to 1e-13 of the peak.

### Many spectra, exact window

`PrecomputedWeights` against pykooh's `CachedSmoother`, which stores a dense matrix (1.8 GB for 15,000 outputs) and smooths one spectrum per call.

| Task | Outputs | fast-konno-ohmachi | pykooh | Speedup |
|---|---|---|---|---|
| Prepare the cache | 15,000 | 122 µs | 22.6 s | 180,000x |
| 1 spectrum | 15,000 | 45.8 µs | 124 ms | 2,700x |
| 64 spectra | 15,000 | 3.38 ms | 7.92 s | 2,300x |
| Prepare the cache | 419 | 53.3 µs | 655 ms | 12,000x |
| 1 spectrum | 419 | 30.7 µs | 3.27 ms | 110x |
| 64 spectra | 419 | 1.69 ms | 210 ms | 120x |

`demo/benchmark.py` reproduces the tables and the chart.

## How it works

With `x = b log10(f)`, every output is a sum of `w(x - y)` times the signal over all samples, where `w(x) = (sin(x) / x)^4`. The Fourier transform of `w` is a cubic B-spline, exactly zero beyond wavenumber 4. So the sum can go through a uniform grid in `x`, as in a [nonuniform FFT](https://doi.org/10.1137/18M120885X):

1. spread each sample over the 16 nearest nodes of a grid with a spacing of pi/8;
2. convolve the grid with a slightly modified window, by FFT if it is long;
3. read each output from its 16 nearest nodes.

Greengard, Lee, and Inati (2006) sum the kernels sinc and sinc^2 [in a related way](https://doi.org/10.2140/camcos.2006.1.121), for images from magnetic resonance. The Konno-Ohmachi window is sinc^4.

Samples in one grid cell share their work: a cell is reduced to twelve sums of powers, in a coordinate that is linear in frequency, so no sample needs a logarithm. `src/grid.rs` has the details.

The cut window is not band-limited. `src/sliding.rs` writes it as a sum of eight cosines instead, which slide along the spectrum with running sums.

## Tests

The test suite smooths the three earthquakes above, starting from the accelerogram for the first two. It compares the results with the published formula, summed with 30 significant digits, and with the output of obspy, pykooh, konnoohmachi, and hvsrpy. The exact window has to match to 1e-11 and the cut window to 1e-9. The errors we measure are below 3e-14 and 3e-12. `tools/generate_references.py` computes the expected values without using this library.

## Version 0.2

0.2 replaces the pure-Python implementation. `fast_konno_ohmachi`, `faster_konno_ohmachi`, and `slow_konno_ohmachi` are gone, along with `smooth_coeff`, `progress_bar`, and the even-integer limit on the bandwidth. The first two approximated the window; `ko.smooth` computes it exactly. A 15,000-point spectrum that took `fast_konno_ohmachi` 2.2 s takes 0.09 ms.

```python
# 0.1
smoothed = fast_konno_ohmachi(signal, freq, smooth_coeff=40, progress_bar=False)

# 0.2
smoothed = ko.smooth(signal, freq, bandwidth=40)
```
