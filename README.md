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

- **More than 75,000 times faster than [pykooh](https://github.com/arkottke/pykooh)** on that spectrum, 50,000 times faster than [konnoohmachi](https://github.com/HerrMuellerluedenscheid/konnoohmachi), and 200,000 times faster than [obspy](https://github.com/obspy/obspy). [hvsrpy](https://github.com/jpvantassel/hvsrpy) only has a cut window, for which we are 6,700 times faster.
- **The gap depends on the length.** It is 270 times over pykooh at 500 points, and it keeps growing past 15,000. See [Benchmarks](#benchmarks).
- **Same results.** pykooh, konnoohmachi, and obspy agree with it to about 1e-14 of the peak. The speed comes from [a different algorithm](#how-it-works), not from a rougher window.
- **Wheels** for Linux, macOS, and Windows, on x86-64 and arm64.

## Background

Konno-Ohmachi smoothing, from Konno & Ohmachi (1998) [[abstract](http://bssa.geoscienceworld.org/content/88/1/228.short), [PDF](http://www.eq.db.shibaura-it.ac.jp/papers/Konno&Ohmachi1998.pdf)], applies a window whose width is constant in log-frequency:

```text
w = (sin(b log10(f / fc)) / (b log10(f / fc)))^4
```

Low frequencies get a narrower window than high frequencies. Seismologists use that so the low-frequency part of a spectrum (below about 10 Hz) is not smeared out.

The plot below compares that window with a median filter on the Fourier amplitude spectrum of a ground acceleration recorded during the [2011 Tohoku-Oki earthquake](https://en.wikipedia.org/wiki/2011_T%C5%8Dhoku_earthquake_and_tsunami). Above about 5 Hz the two are similar. At lower frequencies the median filter flattens the spectrum.

![](demo.png)

## Installation

```bash
pip install fast-konno-ohmachi
```

Wheels are built for CPython 3.10 and newer (abi3), on Linux x86_64 and arm64, macOS arm64 and x86_64, and Windows x64 and arm64. Installing from a source checkout needs a Rust toolchain.

## Usage

```python
import numpy as np
import fast_konno_ohmachi as ko

freq = np.linspace(0.1, 20.0, 2000)
signal = np.sin(freq)

smoothed = ko.smooth(signal, freq, bandwidth=40)
```

`bandwidth` is the Konno-Ohmachi `b`. Lower values smooth more. The default is 40, and any positive finite number is allowed.

`freq` above is `freq_in`: the frequency of each input sample, in hertz. It has to be finite, positive, and strictly increasing, so drop the 0 Hz sample of an FFT first. The spacing can be anything: linear, logarithmic, or irregular. `freq_out` chooses where the smooth is written and defaults to `freq_in`.

```python
coarse = np.geomspace(freq[0], freq[-1], 400)
smoothed = ko.smooth(signal, freq, bandwidth=40, freq_out=coarse)
```

When many spectra share their frequencies, prepare once and reuse it:

```python
weights = ko.PrecomputedWeights(freq, bandwidth=40)
first = weights.apply(signal)

batch = np.vstack([signal, signal * 0.5])
many = weights.apply_many(batch)
```

Despite its name, `PrecomputedWeights` stores the weight of every (input, output) pair only for short spectra. For longer ones it stores a few numbers per frequency, so its memory grows with the length of the spectrum and not with the square of it. The attributes `freq_in`, `freq_out`, `bandwidth`, and `method` read back the constructor arguments, and the object can be pickled or copied.

### Methods

`method="exact"` (the default) sums the published window over every input frequency.

`method="approx"` cuts the window at `|b log10(f / fc)| = 3`, its main lobe, as pykooh does with `simplified=True`. Use it to match results made that way, or to keep a very loud band from leaking into a quiet one far from it. It is slower than `"exact"` on all but short spectra. If an output frequency has no input sample inside the cut, that one output uses the full window.

### Cores

`n_cores` is how many cores a call may use: 1 by default for `smooth` and `apply`, and every available one for `apply_many`. `None` means every logical CPU available to the process, and a larger number raises `ValueError`. A single spectrum shorter than about 50,000 points finishes before a second thread would have started, so it runs on one core whatever `n_cores` says. Results are the same, bit for bit, for any `n_cores`.

`demo/Demo_konno_ohmachi_smooth.py` smooths the spectrum plotted above. Running it needs `scipy` and `matplotlib`.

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

With `x = b log10(f)`, every output is a sum of `w(x - y)` times the signal over all samples, where `w(x) = (sin(x) / x)^4`. Computed as written, 15,000 points need 225 million windows, each with a sine. We tried that in Rust, C++, and Numba. With SIMD, and with trigonometric identities in place of the sines, the best version still takes 140 ms on one core. The language is not the bottleneck.

But `w` is band-limited: its Fourier transform is a cubic B-spline that is exactly zero beyond wavenumber 4. So the sum can go through a uniform grid in `x`, as in a [nonuniform FFT](https://en.wikipedia.org/wiki/Non-uniform_discrete_Fourier_transform):

1. spread each sample over the 16 nearest nodes of a grid with a spacing of pi/8;
2. convolve the grid, which has a few hundred nodes, with a slightly modified window;
3. read each output from its 16 nearest nodes.

Each sample and each output is visited once, which makes the cost linear. The error of the grid is below the rounding error of float64, so the result is as exact as the direct sum. `src/grid.rs` has the details, including how samples in the same grid cell share their work and why no sample needs a logarithm.

The cut window is not band-limited. `src/sliding.rs` writes it as a sum of eight cosines instead, which slide along the spectrum with running sums.

## Version 0.2

0.2 replaces the pure-Python implementation. `fast_konno_ohmachi`, `faster_konno_ohmachi`, and `slow_konno_ohmachi` are gone, along with `smooth_coeff`, `progress_bar`, and the even-integer limit on the bandwidth. The first two approximated the window; `ko.smooth` computes it exactly. A 15,000-point spectrum that took `fast_konno_ohmachi` 2.2 s takes 0.09 ms.

```python
# 0.1
smoothed = fast_konno_ohmachi(signal, freq, smooth_coeff=40, progress_bar=False)

# 0.2
smoothed = ko.smooth(signal, freq, bandwidth=40)
```
