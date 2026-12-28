# _Fast_ Konno-Ohmachi

A Python library for the spectral smoothing of [Konno and Ohmachi (1998)](https://doi.org/10.1785/BSSA0880010228), which is widely used in seismology and earthquake engineering. Its core is written in the programming language Rust.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/benchmark-dark.svg">
    <img alt="Bar chart of the time to smooth a 15,000-point spectrum. Linux: fast-konno-ohmachi 0.0000836 s, konnoohmachi 4.48 s, pykooh 6.63 s, obspy 19.7 s. Windows: fast-konno-ohmachi 0.000106 s, konnoohmachi 3.21 s, pykooh 5.25 s, obspy 8.52 s. macOS: fast-konno-ohmachi 0.000100 s, konnoohmachi 3.16 s, pykooh 2.42 s, obspy 3.72 s. With the truncated window, on another Linux computer: fast-konno-ohmachi 0.000422 s, ko-smooth 1.06 s, pykooh 1.08 s, hvsrpy 2.66 s." src="https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/benchmark-light.svg">
  </picture>
</p>

<p align="center">
  <i>Smoothing a 15,000-point spectrum on one CPU core. The last group uses the <a href="#34-truncate-the-window">truncated window</a>, the only one that ko-smooth and hvsrpy offer, and was measured on another Linux computer.</i>
</p>

- On this spectrum, the library is about 20,000 to 80,000 times faster than [pykooh](https://github.com/arkottke/pykooh), 30,000 to 50,000 times faster than [konnoohmachi](https://github.com/HerrMuellerluedenscheid/konnoohmachi), and 30,000 to 240,000 times faster than [obspy](https://github.com/obspy/obspy), depending on the computer. [ko-smooth](https://github.com/jpvantassel/ko-smooth), written in C++, and [hvsrpy](https://github.com/jpvantassel/hvsrpy) only offer a truncated window, for which this library is 2,500 and 6,300 times faster.
- The speedup also depends on the length of the spectrum. Over pykooh, it is less than 300 times at 500 points, and it continues to grow beyond 15,000 points. Over ko-smooth, it is about 30 times at 500 points. See [Benchmarks](#5-benchmarks).
- The results are the same. pykooh, konnoohmachi, and obspy agree with this library to about 1e-14. With the truncated window, ko-smooth agrees to 1e-13.

## 1. Why it is so fast

There are two independent factors that contribute to the speed: an efficient implementation (Rust, kernel optimization, and SIMD), and an efficient algorithm (band-limited gridding). Together they form _Fast_ Konno-Ohmachi. The figure below starts from the time of pykooh on the Linux computer and shows how much each part contributes. The axis is logarithmic, so the length of a bar represents a speedup factor. Each factor applies on top of the previous ones, so the total speedup is the product of all four: 1.2 × 4 × 8 × 2,100, which is 79,000 without the rounding.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/factors-dark.svg">
    <img alt="Contribution of each factor: pykooh takes 6,630 ms. Rust makes it 1.2 times faster, kernel optimization 4 times, SIMD 8 times, and band-limited gridding 2,100 times. Fast Konno-Ohmachi takes 0.0836 ms, 79,000 times faster in total." src="https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/factors-light.svg">
  </picture>
</p>

### 1.1. Factor 1: the implementation

The first three steps perform the same calculation as pykooh, with less time spent on each pair of points. Together they contribute a factor of 37.

- **Rust** is a programming language that, like C and C++, is compiled to machine code before it runs. pykooh is compiled as well, by Numba, so the language alone contributes little. Its main value is the control that the next two steps require.
- **Kernel optimization** reduces the cost of the kernel, which is the calculation repeated for every pair of points. Each logarithm is computed once per point instead of once per pair, and the sine is replaced by a short polynomial.
- **SIMD** stands for "Single Instruction, Multiple Data". Modern CPUs have instructions that perform the same operation on several numbers at once. The library detects at run time which ones are available, and processes up to eight numbers per instruction.

### 1.2. Factor 2: band-limited gridding

Band-limited gridding is the algorithm of this library. It contributes a further factor of 2,100, on top of the 37 from the implementation.

Konno-Ohmachi smoothing replaces every point of a spectrum by a weighted average of all points. The direct approach computes a weight for every pair of points, which is 225 million weights for 15,000 points. Doubling the number of points quadruples the work.

Band-limited gridding does not compute weights for pairs. On a logarithmic frequency axis, the Konno-Ohmachi window has the same shape at every frequency, and its Fourier transform is zero beyond a fixed limit: the window is band-limited. Such a window is fully described by its values on an evenly spaced grid, in the same way that a band-limited signal is fully described by its samples. The algorithm therefore

1. transfers the points of the spectrum to an evenly spaced grid of a few hundred nodes,
2. smooths the values on that grid, and
3. reads the result from the grid at each output frequency.

Every point is processed once on the way to the grid and once on the way back, so doubling the number of points at most doubles the work. The error of the gridding is smaller than the rounding error of double-precision arithmetic. [Section 6](#6-details-of-band-limited-gridding) gives the details.

## 2. Installation

```bash
pip install fast-konno-ohmachi
```

Pre-built packages are available for Python 3.10 and newer on Linux, macOS, and Windows, for x86-64 and arm64 processors. NumPy is the only dependency. Rust is not needed, except to build the library from source.

## 3. Usage

### 3.1. Smooth a spectrum

```python
import numpy as np
import fast_konno_ohmachi as ko

acceleration = np.loadtxt("demo/el_centro_1940.txt")
interval = 0.02  # seconds between samples

freq = np.fft.rfftfreq(acceleration.size, interval)[1:]  # without 0 Hz
spectrum = np.abs(np.fft.rfft(acceleration))[1:] * interval

smoothed = ko.smooth(spectrum, freq, bandwidth=40)
```

- `freq` has to be positive and strictly increasing, so the value at 0 Hz has to be removed. The spacing can be linear, logarithmic, or irregular.
- `bandwidth` is the coefficient `b` in Konno and Ohmachi (1998). A lower value smooths more. The default is 40.

### 3.2. Choose the output frequencies

By default, the result has the same frequencies as the input. `freq_out` selects others, which also have to be positive and strictly increasing:

```python
freq_out = np.geomspace(0.1, 25, 100)  # 100 values with logarithmic spacing
smoothed = ko.smooth(spectrum, freq, bandwidth=40, freq_out=freq_out)
```

### 3.3. Smooth many spectra

If many spectra share the same frequencies, `PrecomputedWeights` does the common part of the work only once:

```python
spectra = np.vstack([spectrum, 2 * spectrum, 3 * spectrum])  # one spectrum per row

weights = ko.PrecomputedWeights(freq, bandwidth=40)
smoothed = weights.apply_many(spectra)  # all of them
smoothed_first = weights.apply(spectra[0])  # only one
```

### 3.4. Truncate the window

The window of Konno and Ohmachi (1998) extends over all frequencies. Some programs truncate it to its central peak, where `|b log10(f / fc)| <= 3`. To reproduce their results:

```python
smoothed = ko.smooth(spectrum, freq, bandwidth=40, method="truncated")
```

hvsrpy, ko-smooth, and pykooh with `simplified=True` use this window as well. They differ where it contains few or no points of the spectrum, for example at low frequencies: pykooh returns NaN if the weights add up to 0.3 or less, and hvsrpy and ko-smooth return 0 if the window is empty. This library uses the full window if the truncated one is empty, so every output has a value. If a frequency lies on the edge of the window to within a relative difference of 1e-14, which can happen with logarithmic spacing, this library includes it. In the others, rounding decides, and the results can differ by about 1e-6. It is slower than the default, `method="exact"`, on all but short spectra.

### 3.5. Use several CPU cores

`apply_many` uses all available cores. `smooth` and `apply` use one, unless told otherwise:

```python
smoothed = ko.smooth(spectrum, freq, bandwidth=40, n_cores=None)  # None: all cores
```

A second core is only used where it saves time, which is above about 700,000 points, or 80,000 points with `method="truncated"`. The result does not depend on the number of cores. A value above the number of cores that are available raises a `ValueError`.

## 4. Examples

The figures show the raw Fourier amplitude spectrum in gray, and the smoothed spectrum, with a bandwidth of 40, in blue. `demo/Demo_konno_ohmachi_smooth.py` reproduces them.

### 4.1. Imperial Valley, 1940

The El Centro record.

![Acceleration at El Centro in 1940, and its spectrum before and after smoothing](https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/example-el-centro-1940.png)

### 4.2. Michoacan, 1985

Recorded in Mexico City.

![Acceleration in Mexico City in 1985, and its spectrum before and after smoothing](https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/example-mexico-city-1985.png)

### 4.3. Tohoku-Oki, 2011

Recorded at one of the KiK-net stations.

![Spectrum of the 2011 Tohoku-Oki earthquake before and after smoothing](https://raw.githubusercontent.com/jsh9/fast-konno-ohmachi/main/demo/example-tohoku-2011.png)

### 4.4. Data sources

- The first two records are in the public domain. They are from NOAA's [Strong Motion Earthquake Data Values of Digitized Strong-Motion Accelerograms, 1933-1994](https://doi.org/10.25921/4ac6-8z18).
- The third record is from the [KiK-net](https://www.kyoshin.bosai.go.jp/) database in Japan: National Research Institute for Earth Science and Disaster Resilience (2019), NIED K-NET, KiK-net, [doi:10.17598/NIED.0004](https://doi.org/10.17598/NIED.0004).

## 5. Benchmarks

The benchmarks use the spectrum of [Section 4.3](#43-tohoku-oki-2011), which has 15,000 linearly spaced frequencies from 0.0033 to 50 Hz, and a bandwidth of 40. All times in this section are in milliseconds.

| Computer | Processor | Python |
|---|---|---|
| Linux | Intel Xeon, 2.8 GHz, with AVX-512 (virtual machine) | 3.13 |
| Windows | Intel Core i5, 6 cores, 2.9 GHz | 3.10 |
| macOS | Apple M2, 8 cores | 3.10 |
| Linux, truncated window | Intel Xeon, 2.1 GHz, with AVX-512 (virtual machine) | 3.13 |

All libraries run on one core. Their versions are pykooh 0.5.1, konnoohmachi 1.0.0, obspy 1.5.2, hvsrpy 2.1.0, and ko-smooth at commit `d5c92ed`, compiled by g++ 13.3 with `-O3` as in its release build. Each time is the best of at least three runs, or a single run if it takes more than ten seconds. The time that Numba takes to compile pykooh and hvsrpy is excluded. `demo/benchmark.py` reproduces the tables.

### 5.1. One spectrum, full window

The shorter spectra consist of every 30th, 10th, and 3rd point of the record.

| Computer | Frequencies | fast-konno-ohmachi (ms) | konnoohmachi (ms) | pykooh (ms) | obspy (ms) | vs konnoohmachi | vs pykooh | vs obspy |
|---|---|---|---|---|---|---|---|---|
| Linux | 500 | 0.0285 | 5.17 | 7.71 | 30.2 | 180x | 270x | 1,100x |
| Linux | 1,500 | 0.0370 | 45.1 | 67.4 | 229 | 1,200x | 1,800x | 6,200x |
| Linux | 5,000 | 0.0560 | 496 | 739 | 2,340 | 8,800x | 13,000x | 42,000x |
| Linux | 15,000 | 0.0836 | 4,480 | 6,630 | 19,700 | 54,000x | 79,000x | 240,000x |
| Windows | 500 | 0.0326 | 3.63 | 5.66 | 22.1 | 110x | 170x | 680x |
| Windows | 1,500 | 0.0426 | 31.5 | 51.0 | 123 | 740x | 1,200x | 2,900x |
| Windows | 5,000 | 0.0619 | 346 | 573 | 1,070 | 5,600x | 9,200x | 17,000x |
| Windows | 15,000 | 0.106 | 3,210 | 5,250 | 8,520 | 30,000x | 50,000x | 81,000x |
| macOS | 500 | 0.0327 | 3.68 | 2.90 | 8.53 | 110x | 89x | 260x |
| macOS | 1,500 | 0.0421 | 32.0 | 24.9 | 50.0 | 760x | 590x | 1,200x |
| macOS | 5,000 | 0.0604 | 351 | 272 | 445 | 5,800x | 4,500x | 7,400x |
| macOS | 15,000 | 0.100 | 3,160 | 2,420 | 3,720 | 32,000x | 24,000x | 37,000x |

- The other libraries process every pair of input and output frequencies, so ten times as many points take about a hundred times as long. For fast-konno-ohmachi they take 2.3 to 2.5 times as long.
- For 15,000 points, the time of fast-konno-ohmachi differs by less than 30% between the three computers, while pykooh is 2.7 times and obspy 5.3 times faster on macOS than on Linux. The speedup is therefore smaller on macOS.
- With fewer outputs the speedup is smaller. For 419 output frequencies, which is 100 per decade, fast-konno-ohmachi takes 0.0693 ms and pykooh takes 187 ms on the Linux computer, a factor of 2,700.
- With AVX2 instead of AVX-512, fast-konno-ohmachi takes 0.106 ms for 15,000 points on the Linux computer, and with neither it takes 0.233 ms.
- The first call in a process takes about 0.5 ms more, mostly to plan a Fourier transform that later calls reuse. With the truncated window it takes one to three milliseconds more, mostly to obtain memory that later calls reuse.

### 5.2. One spectrum, truncated window

This is the window of [Section 3.4](#34-truncate-the-window). The spectra are those of [Section 5.1](#51-one-spectrum-full-window), with one output per input frequency. The last row has 419 outputs, which is 100 per decade. The times are from the 2.1 GHz Linux computer.

| Frequencies | Outputs | fast-konno-ohmachi (ms) | ko-smooth (ms) | pykooh (ms) | hvsrpy (ms) | vs ko-smooth | vs pykooh | vs hvsrpy |
|---|---|---|---|---|---|---|---|---|
| 500 | 500 | 0.0348 | 1.09 | 1.19 | 2.65 | 31x | 34x | 76x |
| 1,500 | 1,500 | 0.0558 | 9.59 | 10.3 | 25.3 | 170x | 190x | 450x |
| 5,000 | 5,000 | 0.142 | 117 | 120 | 293 | 820x | 850x | 2,100x |
| 15,000 | 15,000 | 0.422 | 1,060 | 1,080 | 2,660 | 2,500x | 2,600x | 6,300x |
| 15,000 | 419 | 0.204 | 13.4 | 13.1 | 22.4 | 66x | 64x | 110x |

- ko-smooth can use several cores, through OpenMP. With 4 cores it takes 304 ms for 15,000 outputs, which is 720 times as long as fast-konno-ohmachi takes on one.
- ko-smooth is a program that reads a CSV file and writes 512 fixed output frequencies. `demo/ko_smooth_wrapper.cpp` therefore calls its smoothing function directly.
- Below 0.01 Hz, 18 of the 419 outputs have no point of the spectrum inside the truncated window. There ko-smooth and hvsrpy return 0 and pykooh returns NaN, while fast-konno-ohmachi uses the full window. At all other outputs, the results of ko-smooth and hvsrpy agree to 1e-13 of the peak.

### 5.3. Many spectra, full window

This compares `PrecomputedWeights` with `CachedSmoother` of pykooh, which stores a matrix with one weight for every pair of frequencies (1.8 GB for 15,000 outputs). `CachedSmoother` has no batch method, so the table lists 64 times its time for one spectrum. A loop over 64 spectra takes slightly longer than that. The times are from the Linux computer.

| Task | Outputs | fast-konno-ohmachi (ms) | pykooh (ms) | Speedup |
|---|---|---|---|---|
| Prepare the cache | 15,000 | 0.122 | 22,600 | 180,000x |
| 1 spectrum | 15,000 | 0.0458 | 124 | 2,700x |
| 64 spectra | 15,000 | 3.38 | 7,920 | 2,300x |
| Prepare the cache | 419 | 0.0533 | 655 | 12,000x |
| 1 spectrum | 419 | 0.0307 | 3.27 | 110x |
| 64 spectra | 419 | 1.69 | 210 | 120x |

## 6. Details of band-limited gridding

With `x = b log10(f)`, every output is a sum of `w(x - y)` times the signal over all samples, where `w(x) = (sin(x) / x)^4`. The Fourier transform of `w` is a cubic B-spline, which is exactly zero beyond wavenumber 4. The sum can therefore be evaluated on a uniform grid in `x`, as in a [nonuniform fast Fourier transform](https://doi.org/10.1137/18M120885X):

1. Spread each sample over the 16 nearest nodes of a grid with a spacing of pi/8.
2. Convolve the grid with a slightly modified window, by FFT if the grid is long.
3. Interpolate each output from its 16 nearest nodes.

[Greengard, Lee, and Inati (2006)](https://doi.org/10.2140/camcos.2006.1.121) evaluate sums of sinc and sinc^2 in a related way, for magnetic resonance imaging. The Konno-Ohmachi window is sinc^4.

Samples in the same grid cell share their work: each cell is reduced to twelve sums of powers, in a coordinate that is linear in frequency, so no sample requires a logarithm. `src/grid.rs` contains the details.

The truncated window is not band-limited. `src/sliding.rs` represents it as a sum of eight cosines instead, and evaluates them with running sums along the spectrum.

## 7. Tests

The tests smooth the spectra of the three earthquakes in [Section 4](#4-examples), starting from the accelerogram for the first two. The results are compared with the formula of Konno and Ohmachi (1998), summed with 30 significant digits, and with the output of obspy, pykooh, konnoohmachi, and hvsrpy. The tolerance is 1e-11 for the full window and 1e-9 for the truncated one, and the measured errors are below 3e-14 and 4e-12. `tools/generate_references.py` computes the reference values without using this library.

The errors are larger in two situations:

- They are relative to the largest amplitude in the neighborhood of an output. Next to an isolated peak that is a million times higher than its surroundings, they are about 1e-11 for the full window and 1e-8 for the truncated one.
- With the full window, they reach about 3e-10 at outputs for which almost all samples lie near zeros of the window. This occurs between the lowest frequencies of a spectrum if the bandwidth is high. It also occurs next to a very narrow band that contains almost all samples. If such a band is also a peak, both effects multiply. If all samples lie even closer to a zero, so that `x = b log10(f / fc)` differs from it by a small fraction d of itself, the error is about 1e-15 / d, because double precision does not resolve that difference any better.
