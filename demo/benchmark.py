"""
Time fast_konno_ohmachi against pykooh, konnoohmachi, obspy and hvsrpy.

    pip install fast-konno-ohmachi pykooh obspy hvsrpy ipython scipy
    pip install git+https://github.com/HerrMuellerluedenscheid/konnoohmachi
    python demo/benchmark.py          # the exact window, in about 90 seconds
    python demo/benchmark.py --chart  # the same, and redraws demo/benchmark-*.svg
    python demo/benchmark.py --tasks  # the other tables, in about a minute

Every library smooths the Tohoku record in this folder, or every k-th sample
of it, on one core. Each time is the best of several runs, except where one run
takes more than ten seconds. The numba kernels of pykooh and hvsrpy are compiled
before anything is timed. Every result is compared with fast_konno_ohmachi's.

pykooh's simplified=True cuts the window like method="approx", and
simplified=False sums over every frequency like method="exact". Its
CachedSmoother stores the exact window as a dense matrix, one weight per pair,
and has no batch method. konnoohmachi and obspy have the exact window only, and
write one output per input. obspy gets normalize=True, which divides by the sum
of weights as the others do. hvsrpy has the cut window only. It imports IPython
without installing it.
"""

import argparse
import time
from pathlib import Path

import konnoohmachi
import numpy as np
import pykooh
import scipy.io as sio
from hvsrpy.smoothing import konno_and_ohmachi as hvsrpy_smooth
from obspy.signal.konnoohmachismoothing import konno_ohmachi_smoothing as obspy_smooth

import fast_konno_ohmachi as ko

HERE = Path(__file__).resolve().parent
BANDWIDTH = 40.0


def best_time(function, seconds=1.0):
    """Best run, over at least three and at least `seconds`. One run is enough if
    it takes more than ten."""
    times = []
    while len(times) < 3 or sum(times) < seconds:
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
        if times[0] > 10.0:
            break
    return min(times), result


def check(ours, theirs):
    """Raises unless both agree to 1e-11 of the peak, wherever the other library
    has a result. pykooh gives NaN where the window holds less than 0.3 of total
    weight, and hvsrpy gives 0 where it holds no sample. The spectrum is positive,
    so no other result is 0."""
    known = np.isfinite(theirs) & (theirs != 0)
    gap = np.max(np.abs(ours[known] - theirs[known])) / np.max(np.abs(ours))
    if not gap < 1e-11:
        raise AssertionError(f"results differ by {gap:.1e} of the peak")


def duration(seconds):
    for unit, scale in (("s", 1.0), ("ms", 1e3), ("µs", 1e6)):
        if seconds * scale >= 1.0 or unit == "µs":
            return f"{seconds * scale:.3g} {unit}"


def in_seconds(seconds):
    """In the unit of the chart's axis, however small: 0.00009 s."""
    decimals = max(2, -int(np.floor(np.log10(seconds))))
    return f"{seconds:.{decimals}f} s"


def ratio(slow, fast):
    """`slow / fast`, to two digits."""
    value = float(f"{slow / fast:.2g}")
    return f"{value:,.0f}x" if value >= 10 else f"{value:.1f}x"


def table(header, rows):
    print("\n| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def compare(ours, others):
    """Times for `ours` and for each named function in `others`, whose results
    have to match."""
    seconds, result = best_time(ours)
    times = {"fast-konno-ohmachi": seconds}
    for name, function in others.items():
        times[name], theirs = best_time(function)
        check(result, theirs)
    return times


def comparison_table(label, rows):
    """Prints one row of times and factors for each `(label, times)`."""
    names = list(rows[0][1])
    lines = []
    for size, times in rows:
        ours, *others = times.values()
        factors = [ratio(other, ours) for other in others]
        lines.append([size, *map(duration, times.values()), *factors])
    table([label, *names, *(f"vs {name}" for name in names[1:])], lines)


def exact_window(freq, spec):
    """Times for the exact window, one output per input."""
    return compare(
        lambda: ko.smooth(spec, freq, BANDWIDTH),
        {
            "konnoohmachi": lambda: konnoohmachi.smooth(freq, spec, BANDWIDTH),
            "pykooh": lambda: pykooh.smooth(freq, freq, spec, BANDWIDTH),
            "obspy": lambda: obspy_smooth(spec, freq, BANDWIDTH, normalize=True),
        },
    )


def cut_window(freq, spec, outputs):
    """Times for the cut window at `outputs`."""
    return compare(
        lambda: ko.smooth(spec, freq, BANDWIDTH, freq_out=outputs, method="approx"),
        {
            "pykooh": lambda: pykooh.smooth(outputs, freq, spec, BANDWIDTH, simplified=True),
            "hvsrpy": lambda: hvsrpy_smooth(freq, spec[None, :], outputs, BANDWIDTH)[0],
        },
    )


def by_length(freq, spec):
    """Prints a table over record lengths, and returns the last row's times."""
    rows = []
    for step in (30, 10, 3, 1):
        times = exact_window(freq[::step].copy(), spec[::step].copy())
        rows.append((f"{freq[::step].size:,}", times))
    comparison_table("Frequencies", rows)
    return times


def cached(freq, spec, outputs):
    """Table rows for many spectra on the same frequencies."""
    rows = []

    def add(task, ours, theirs):
        row = (task, f"{outputs.size:,}", duration(ours), duration(theirs), ratio(theirs, ours))
        rows.append(row)

    ours, weights = best_time(lambda: ko.PrecomputedWeights(freq, BANDWIDTH, freq_out=outputs))
    theirs, smoother = best_time(lambda: pykooh.CachedSmoother(freq, outputs, BANDWIDTH))
    add("Prepare the cache", ours, theirs)
    ours, result = best_time(lambda: weights.apply(spec))
    theirs, reference = best_time(lambda: smoother(spec))
    check(result, reference)
    add("1 spectrum", ours, theirs)
    batch = spec * np.random.default_rng(0).uniform(0.5, 2.0, (64, 1))
    ours, _ = best_time(lambda: weights.apply_many(batch, n_cores=1))
    add("64 spectra", ours, 64 * theirs)
    return rows


def by_task(freq, spec):
    """Prints tables for the whole record, at all of its frequencies and at 100
    per decade."""
    decades = np.log10(freq[-1] / freq[0])
    log_spaced = np.geomspace(freq[0], freq[-1], int(np.rint(100 * decades)) + 1)
    grids = (freq, log_spaced)
    comparison_table("Outputs", [(f"{g.size:,}", cut_window(freq, spec, g)) for g in grids])
    times = compare(
        lambda: ko.smooth(spec, freq, BANDWIDTH, freq_out=log_spaced),
        {"pykooh": lambda: pykooh.smooth(log_spaced, freq, spec, BANDWIDTH)},
    )
    comparison_table("Outputs", [(f"{log_spaced.size:,}", times)])
    rows = cached(freq, spec, freq) + cached(freq, spec, log_spaced)
    table(("Task", "Outputs", "fast-konno-ohmachi", "pykooh", "Speedup"), rows)


def draw(times, dark):
    """A bar chart in the style of the uv and Ruff READMEs, as SVG text."""
    primary, secondary, gray, accent = (
        ("#efefef", "#9c9c9c", "#6b6b6b", "#338ced")
        if dark
        else ("#191919", "#666666", "#b4b4b4", "#257de0")
    )
    left, top, plot, slot, height = 168, 8, 440, 34, 18
    bottom = top + slot * len(times)
    longest = max(times.values())
    step = 5 if longest > 10 else 2 if longest > 4 else 1
    scale = plot / longest
    summary = ", ".join(f"{name}: {in_seconds(seconds)}" for name, seconds in times.items())
    # Short ticks and a baseline: full gridlines would run through the labels.
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {bottom + 28}" '
            'width="680" role="img" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
            'Helvetica, Arial, sans-serif" font-size="14">'
        ),
        f"<title>{summary}</title>",
        f'<path d="M{left} {top}V{bottom}H{left + plot}" fill="none" stroke="{gray}"/>',
    ]
    for tick in range(0, int(longest) + 1, step):
        x = left + tick * scale
        parts.append(
            f'<path d="M{x:.1f} {bottom}v5" stroke="{gray}"/>'
            f'<text x="{x:.1f}" y="{bottom + 19}" text-anchor="middle" font-size="12" '
            f'fill="{secondary}">{tick} s</text>'
        )
    for i, (name, seconds) in enumerate(times.items()):
        ours = i == 0
        y = top + slot * i + (slot - height) / 2
        # The true length of our bar is far below a pixel; two make it visible.
        length = max(seconds * scale, 2.0)
        r = min(4.0, length / 2)
        weight = ' font-weight="600"' if ours else ""
        middle = y + height / 2 + 5
        parts.append(
            f'<text x="{left - 12}" y="{middle}" text-anchor="end" fill="{primary}"{weight}>'
            f"{name}</text>"
            f'<path d="M{left} {y}h{length - r:.2f}a{r} {r} 0 0 1 {r} {r}v{height - 2 * r}'
            f'a{r} {r} 0 0 1 -{r} {r}h-{length - r:.2f}z" fill="{accent if ours else gray}"/>'
            f'<text x="{left + length + 8:.1f}" y="{middle}" fill="{primary}"{weight}>'
            f"{in_seconds(seconds)}</text>"
        )
    parts.append("</svg>\n")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--chart", action="store_true", help="redraw demo/benchmark-*.svg")
    parser.add_argument("--tasks", action="store_true", help="compare other tasks instead")
    arguments = parser.parse_args()

    data = sio.loadmat(HERE / "spectrum.mat")
    freq = np.ravel(data["freq"]).astype(np.float64)
    spec = np.ravel(data["spec"]).astype(np.float64)
    for simplified in (False, True):
        pykooh.smooth(freq[:10], freq[:10], spec[:10], BANDWIDTH, simplified=simplified)
    hvsrpy_smooth(freq[:10], spec[None, :10], freq[:10], BANDWIDTH)

    if arguments.tasks:
        by_task(freq, spec)
        return
    times = by_length(freq, spec)
    if arguments.chart:
        for theme in ("light", "dark"):
            chart = draw(times, theme == "dark")
            (HERE / f"benchmark-{theme}.svg").write_text(chart, encoding="utf-8")


if __name__ == "__main__":
    main()
