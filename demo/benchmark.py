"""
Time fast_konno_ohmachi against pykooh and konnoohmachi.

    pip install fast-konno-ohmachi pykooh scipy
    pip install git+https://github.com/HerrMuellerluedenscheid/konnoohmachi
    python demo/benchmark.py          # the first README table, in under a minute
    python demo/benchmark.py --chart  # the same, and redraws demo/benchmark-*.svg
    python demo/benchmark.py --tasks  # the second table, in about a minute

Every library smooths the Tohoku record in this folder, or every k-th sample
of it, on one core. Each time is the best of several runs, except where one run
takes more than ten seconds. pykooh's numba kernel is compiled before anything
is timed. Every result is compared with fast_konno_ohmachi's.

pykooh's simplified=True cuts the window like method="approx", and
simplified=False sums over every frequency like method="exact". Its
CachedSmoother stores the exact window as a dense matrix, one weight per pair,
and has no batch method. konnoohmachi has the exact window only, and writes
one output per input.
"""

import argparse
import time
from pathlib import Path

import konnoohmachi
import numpy as np
import pykooh
import scipy.io as sio

import fast_konno_ohmachi as ko

HERE = Path(__file__).resolve().parent
BANDWIDTH = 40.0


def best_time(function, seconds=1.0):
    """Best run, over at least three and at least `seconds`, but stopping after
    ten seconds."""
    times = []
    while len(times) < 3 or sum(times) < seconds:
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
        if sum(times) > 10.0:
            break
    return min(times), result


def check(ours, theirs):
    """Raises unless both agree to 1e-11 of the peak. pykooh gives NaN where the
    window holds less than 0.3 of total weight."""
    known = np.isfinite(theirs)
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


def one_length(freq, spec):
    """Times for the exact window, one output per input."""
    ours, result = best_time(lambda: ko.smooth(spec, freq, BANDWIDTH))
    other, theirs = best_time(lambda: konnoohmachi.smooth(freq, spec, BANDWIDTH))
    check(result, theirs)
    slowest, theirs = best_time(lambda: pykooh.smooth(freq, freq, spec, BANDWIDTH))
    check(result, theirs)
    return {"fast-konno-ohmachi": ours, "konnoohmachi": other, "pykooh": slowest}


def by_length(freq, spec):
    """Prints a table over record lengths, and returns the last row's times."""
    rows = []
    for step in (30, 10, 3, 1):
        times = one_length(freq[::step].copy(), spec[::step].copy())
        ours, *others = times.values()
        row = [f"{freq[::step].size:,}", *map(duration, times.values())]
        rows.append(row + [ratio(other, ours) for other in others])
    names = list(times)
    table(["Frequencies", *names, *(f"vs {name}" for name in names[1:])], rows)
    return times


def one_output_grid(freq, spec, outputs):
    """Table rows for everything pykooh can do with these outputs."""
    rows = []

    def add(task, ours, theirs):
        row = (task, f"{outputs.size:,}", duration(ours), duration(theirs), ratio(theirs, ours))
        rows.append(row)

    def smooth(method):
        ours, result = best_time(
            lambda: ko.smooth(spec, freq, BANDWIDTH, freq_out=outputs, method=method)
        )
        cut = method == "approx"
        theirs, reference = best_time(
            lambda: pykooh.smooth(outputs, freq, spec, BANDWIDTH, simplified=cut)
        )
        check(result, reference)
        add(f"One spectrum, {'cut' if cut else 'exact'} window", ours, theirs)

    if outputs is not freq:  # otherwise in the other table
        smooth("exact")
    smooth("approx")
    ours, weights = best_time(lambda: ko.PrecomputedWeights(freq, BANDWIDTH, freq_out=outputs))
    theirs, smoother = best_time(lambda: pykooh.CachedSmoother(freq, outputs, BANDWIDTH))
    add("Prepare a cache, exact window", ours, theirs)
    ours, result = best_time(lambda: weights.apply(spec))
    theirs, reference = best_time(lambda: smoother(spec))
    check(result, reference)
    add("Cached, 1 spectrum", ours, theirs)
    batch = spec * np.random.default_rng(0).uniform(0.5, 2.0, (64, 1))
    ours, _ = best_time(lambda: weights.apply_many(batch, n_cores=1))
    add("Cached, 64 spectra", ours, 64 * theirs)
    return rows


def by_task(freq, spec):
    """Prints a table for the whole record, at all of its frequencies and at 100
    per decade."""
    decades = np.log10(freq[-1] / freq[0])
    log_spaced = np.geomspace(freq[0], freq[-1], int(np.rint(100 * decades)) + 1)
    rows = one_output_grid(freq, spec, freq) + one_output_grid(freq, spec, log_spaced)
    table(("Task", "Outputs", "fast-konno-ohmachi", "pykooh", "Speedup"), rows)


def draw(times, dark):
    """A bar chart in the style of the uv and Ruff READMEs, as SVG text."""
    primary, secondary, grid, gray, accent = (
        ("#efefef", "#9c9c9c", "#383838", "#6b6b6b", "#338ced")
        if dark
        else ("#191919", "#666666", "#e4e4e4", "#b4b4b4", "#257de0")
    )
    left, top, plot, slot, height = 168, 8, 440, 34, 18
    bottom = top + slot * len(times)
    longest = max(times.values())
    step = 2 if longest > 4 else 1
    scale = plot / longest
    summary = ", ".join(f"{name}: {in_seconds(seconds)}" for name, seconds in times.items())
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {bottom + 28}" '
            'width="680" role="img" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
            'Helvetica, Arial, sans-serif" font-size="14">'
        ),
        f"<title>{summary}</title>",
    ]
    for tick in range(0, int(longest) + 1, step):
        x = left + tick * scale
        parts.append(
            f'<path d="M{x:.1f} {top}V{bottom}" stroke="{grid}"/>'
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
    parser.add_argument("--tasks", action="store_true", help="compare more tasks with pykooh")
    arguments = parser.parse_args()

    data = sio.loadmat(HERE / "spectrum.mat")
    freq = np.ravel(data["freq"]).astype(np.float64)
    spec = np.ravel(data["spec"]).astype(np.float64)
    for simplified in (False, True):
        pykooh.smooth(freq[:10], freq[:10], spec[:10], BANDWIDTH, simplified=simplified)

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
