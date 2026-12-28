"""
Generate tests/references/*.csv: smoothed spectra of real earthquakes, computed
without fast_konno_ohmachi.

    pip install mpmath gmpy2 numpy scipy pykooh obspy hvsrpy ipython
    pip install git+https://github.com/HerrMuellerluedenscheid/konnoohmachi
    python tools/generate_references.py  # about a minute on four cores

Two kinds of columns, at about 80 frequencies per record:

- exact_b* and cut_b*: the formula of Konno and Ohmachi (1998), summed over the
  samples as written, with 30 significant digits. "cut" keeps the samples with
  |b log10(f / fc)| <= 3.
- obspy_b40 and so on: what four other libraries give for a bandwidth of 40.
  hvsrpy and pykooh_cut use the cut window, the others the exact one.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from records import SPECTRA

BANDWIDTHS = (10, 20, 40, 100, 188.5)
OUTPUTS = 80


def smooth_at(job):
    """Exact and cut means at one frequency, for every bandwidth."""
    name, index = job
    mp.mp.dps = 30
    frequency, amplitude = SPECTRA[name]()
    center = mp.mpf(float(frequency[index]))
    logs = [mp.log10(mp.mpf(float(f)) / center) for f in frequency]
    amplitude = [mp.mpf(float(a)) for a in amplitude]
    exact, cut = [], []
    for bandwidth in BANDWIDTHS:
        sums = [mp.mpf(0)] * 4
        for log, value in zip(logs, amplitude):
            x = mp.mpf(bandwidth) * log
            weight = (mp.sin(x) / x) ** 4 if x else mp.mpf(1)
            sums[0] += weight * value
            sums[1] += weight
            if abs(x) <= 3:
                sums[2] += weight * value
                sums[3] += weight
        exact.append(sums[0] / sums[1])
        cut.append(sums[2] / sums[3])
    return [mp.nstr(value, 17) for value in exact + cut]


def libraries(frequency, amplitude):
    """Columns from other implementations, over the whole spectrum."""
    import konnoohmachi
    import pykooh
    from hvsrpy.smoothing import konno_and_ohmachi
    from obspy.signal.konnoohmachismoothing import konno_ohmachi_smoothing

    def in_pykooh(simplified):
        return pykooh.smooth(frequency, frequency, amplitude, 40.0, simplified=simplified)

    return {
        "obspy_b40": konno_ohmachi_smoothing(amplitude, frequency, 40.0, normalize=True),
        "pykooh_b40": in_pykooh(False),
        "konnoohmachi_b40": konnoohmachi.smooth(frequency, amplitude, 40.0),
        "pykooh_cut_b40": in_pykooh(True),
        "hvsrpy_cut_b40": konno_and_ohmachi(frequency, amplitude[None, :], frequency, 40.0)[0],
    }


def main():
    names = [f"{kind}_b{bandwidth}" for kind in ("exact", "cut") for bandwidth in BANDWIDTHS]
    with ProcessPoolExecutor() as pool:
        for record, load in SPECTRA.items():
            frequency, amplitude = load()
            picked = np.unique(np.geomspace(1, frequency.size, OUTPUTS).round().astype(int)) - 1
            jobs = [(record, int(index)) for index in picked]
            digits = list(pool.map(smooth_at, jobs, chunksize=2))
            others = libraries(frequency, amplitude)
            target = ROOT / "tests" / "references" / f"{record}.csv"
            with target.open("w", encoding="utf-8", newline="\n") as file:
                print("index", "frequency", *names, *others, sep=",", file=file)
                for index, row in zip(picked, digits):
                    values = [repr(float(column[index])) for column in others.values()]
                    print(index, repr(float(frequency[index])), *row, *values, sep=",", file=file)
            table = np.genfromtxt(target, delimiter=",", names=True, encoding="utf-8")
            for column, reference in (
                *((name, "exact_b40") for name in others if "cut" not in name),
                *((name, "cut_b40") for name in others if "cut" in name),
            ):
                gap = np.max(np.abs(table[column] / table[reference] - 1))
                print(f"{record}: {column} is within {gap:.0e} of {reference}")


if __name__ == "__main__":
    main()
