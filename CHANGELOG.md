# Changelog

## 0.2.0 (2026-12-25)

This version is a complete rewrite in Rust with a new algorithm, band-limited gridding. It is not compatible with code written for 0.1.0.

### Upgrading from 0.1.0

| 0.1.0 | 0.2.0 |
|---|---|
| `fast_konno_ohmachi(signal, freq, smooth_coeff=40)` | `smooth(signal, freq, bandwidth=40)` |
| `faster_konno_ohmachi(signal, freq, smooth_coeff=40, n_cores=4)` | `smooth(signal, freq, bandwidth=40, n_cores=4)` |
| `slow_konno_ohmachi(signal, freq, smooth_coeff=40)` | `smooth(signal, freq, bandwidth=40)` |

- Frequencies have to be positive and strictly increasing. Remove the value at 0 Hz before smoothing, otherwise `smooth` raises a `ValueError`.
- The spectrum has to be real. Pass its amplitudes, `np.abs(spectrum)`, not the complex values, which raise a `TypeError`.
- The results differ from those of `fast_konno_ohmachi` and `faster_konno_ohmachi`, which contained an error. See "Fixed" below.

### Added

- `smooth`, which replaces the three functions of 0.1.0. For 15,000 points on one CPU core, it is about 30,000 times faster than `fast_konno_ohmachi`.
- `freq_out`, to choose the output frequencies.
- `method="truncated"`, which truncates the window like hvsrpy, and like pykooh with `simplified=True`. The default, `method="exact"`, uses the full window.
- `PrecomputedWeights`, to smooth many spectra with the same frequencies.
- Pre-built packages for Linux, macOS, and Windows, on x86-64 and arm64 processors. An installation from source requires Rust.
- Type hints, and `__version__`.
- Tests with recorded earthquakes, against reference values from obspy, pykooh, konnoohmachi, hvsrpy, and the published formula.

### Changed

- The bandwidth can be any positive number. In 0.1.0, `fast_konno_ohmachi` and `faster_konno_ohmachi` rounded it to an even integer between 2 and 100.
- `smooth` uses one CPU core unless `n_cores` says otherwise. In 0.1.0, `faster_konno_ohmachi` used all cores by default. Scripts no longer need the guard `if __name__ == "__main__"`, because the library uses threads instead of processes.
- Python 3.10 or newer is required. It was 3.7.

### Removed

- `fast_konno_ohmachi`, `faster_konno_ohmachi`, and `slow_konno_ohmachi`.
- The progress bar.

### Fixed

- `fast_konno_ohmachi` and `faster_konno_ohmachi` placed the smoothing window one sample away from its correct position. The effect is largest at low frequencies, where few samples lie inside the window. For the 15,000-point spectrum in `demo/`, their results differ from the correct ones by 0.1% at a typical frequency, and by up to 35% between 0.1 and 1 Hz.
- The first and last values of the result are now computed. In 0.1.0, they were copies of their neighbors.

## 0.1.0 (2022-10-15)

- First release as a Python library.
