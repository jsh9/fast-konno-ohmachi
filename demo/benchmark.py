"""
Time fast_konno_ohmachi against pykooh, konnoohmachi, obspy and hvsrpy.

    pip install fast-konno-ohmachi pykooh obspy hvsrpy ipython scipy
    pip install git+https://github.com/HerrMuellerluedenscheid/konnoohmachi
    python demo/benchmark.py          # the exact window, in about 90 seconds
    python demo/benchmark.py --tasks  # the other tables, in about two minutes
    python demo/benchmark.py --chart  # redraws the SVG figures from RESULTS and FACTORS

Every library smooths the Tohoku record in this folder, or every k-th sample
of it, on one core. Each time is the best of several runs, except where one run
takes more than ten seconds. The numba kernels of pykooh and hvsrpy are compiled
before anything is timed. Every result is compared with fast_konno_ohmachi's.

pykooh's simplified=True cuts the window like method="truncated", and
simplified=False sums over every frequency like method="exact". Its
CachedSmoother stores the exact window as a dense matrix, one weight per pair,
and has no batch method, so it smooths 64 spectra one after another.
konnoohmachi and obspy have the exact window only, and write one output per
input. obspy gets normalize=True, which divides by the sum of weights as the
others do. hvsrpy has the cut window only. It imports IPython without
installing it.
"""

import argparse
import os
import time
from pathlib import Path

# One core for every library. pykooh's CachedSmoother multiplies matrices with
# BLAS, which would use all of them, and reads these when NumPy is imported.
for library in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{library}_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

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


def three_digits(value):
    """`value` with three significant digits."""
    exponent = int(np.floor(np.log10(value)))
    return f"{round(value, 2 - exponent):,.{max(0, 2 - exponent)}f}"


def milliseconds(seconds):
    """Milliseconds with three significant digits, without the unit."""
    return three_digits(seconds * 1e3)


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
        lines.append([size, *map(milliseconds, times.values()), *factors])
    header = [f"{name} (ms)" for name in names] + [f"vs {name}" for name in names[1:]]
    table([label, *header], lines)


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
        lambda: ko.smooth(spec, freq, BANDWIDTH, freq_out=outputs, method="truncated"),
        {
            "pykooh": lambda: pykooh.smooth(outputs, freq, spec, BANDWIDTH, simplified=True),
            "hvsrpy": lambda: hvsrpy_smooth(freq, spec[None, :], outputs, BANDWIDTH)[0],
        },
    )


def by_length(freq, spec):
    """Prints a table over record lengths."""
    rows = []
    for step in (30, 10, 3, 1):
        times = exact_window(freq[::step].copy(), spec[::step].copy())
        rows.append((f"{freq[::step].size:,}", times))
    comparison_table("Frequencies", rows)


def cached(freq, spec, outputs):
    """Table rows for many spectra on the same frequencies."""
    rows = []

    def add(task, ours, theirs):
        times = (milliseconds(ours), milliseconds(theirs))
        row = (task, f"{outputs.size:,}", *times, ratio(theirs, ours))
        rows.append(row)

    ours, weights = best_time(lambda: ko.PrecomputedWeights(freq, BANDWIDTH, freq_out=outputs))
    theirs, smoother = best_time(lambda: pykooh.CachedSmoother(freq, outputs, BANDWIDTH))
    add("Prepare the cache", ours, theirs)
    ours, result = best_time(lambda: weights.apply(spec))
    theirs, reference = best_time(lambda: smoother(spec))
    check(result, reference)
    add("1 spectrum", ours, theirs)
    batch = spec * np.random.default_rng(0).uniform(0.5, 2.0, (64, 1))
    ours, results = best_time(lambda: weights.apply_many(batch, n_cores=1))
    theirs, references = best_time(lambda: [smoother(row) for row in batch])
    for result, reference in zip(results, references, strict=True):
        check(result, reference)
    add("64 spectra", ours, theirs)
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
    table(("Task", "Outputs", "fast-konno-ohmachi (ms)", "pykooh (ms)", "Speedup"), rows)


LIBRARIES = (
    ("fast-konno-ohmachi", "(This library)"),
    ("konnoohmachi", "https://github.com/HerrMuellerluedenscheid/konnoohmachi"),
    ("pykooh", "https://github.com/arkottke/pykooh"),
    ("obspy", "https://github.com/obspy/obspy"),
)

# The last row that this script printed on each computer: seconds for all 15,000
# frequencies, and the factors, which come from times with more digits.
RESULTS = (
    (
        "Linux",
        "Intel Xeon, 2.8 GHz",
        (83.6e-6, 4.48, 6.63, 19.7),
        (1, 54_000, 79_000, 240_000),
    ),
    (
        "Windows",
        "Intel Core i5, 6 cores, 2.9 GHz",
        (106e-6, 3.21, 5.25, 8.52),
        (1, 30_000, 50_000, 81_000),
    ),
    (
        "macOS",
        "Apple M2, 8 cores",
        (100e-6, 3.16, 2.42, 3.72),
        (1, 32_000, 24_000, 37_000),
    ),
)

# What each factor leaves of pykooh's time on the Linux computer, in seconds. The
# first three are measured by `cargo test --release -- --ignored --nocapture time_each_factor`,
# the second one without SIMD instructions: see that test in src/kernel.rs.
FACTORS = (
    ("Rust", "compiled to machine code", 5.58),
    ("Kernel optimization", "fewer logarithms, faster sine", 1.41),
    ("SIMD", "8 numbers per instruction", 0.177),
    ("Band-limited gridding", "no pairs of points", None),
)

FONT = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"


def colors(dark):
    """Primary text, secondary text, gray marks, accent."""
    if dark:
        return "#efefef", "#9c9c9c", "#6b6b6b", "#338ced"
    return "#191919", "#666666", "#b4b4b4", "#257de0"


def svg(height, title, parts):
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {height}" width="680" '
        f'role="img" font-family="{FONT}" font-size="14">'
    )
    return "\n".join([head, f"<title>{title}</title>", *parts, "</svg>\n"])


def text(x, y, words, fill, anchor="start", size=14, weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{words}</text>'
    )


def two_tone(x, y, words, note, primary, secondary, weight):
    """`words`, and a smaller `note` after them."""
    note = f'<tspan dx="8" font-size="12" font-weight="400" fill="{secondary}">{note}</tspan>'
    return text(x, y, words + note, primary, weight=weight)


def draw_times(dark):
    """A bar chart in the style of the uv and Ruff READMEs, as SVG text. There is
    one group of bars for each computer, and all share the axis."""
    primary, secondary, gray, accent = colors(dark)
    left, plot, slot, height, heading, gap = 168, 330, 22, 15, 26, 34
    scale = plot / max(max(times) for _, _, times, _ in RESULTS)
    parts, summary = [], []
    bottom = 4 - gap
    for system, processor, times, factors in RESULTS:
        top = bottom + gap + heading
        bottom = top + slot * len(times)
        parts.append(two_tone(left, top - 11, system, processor, primary, secondary, 600))
        parts.append(f'<path d="M{left} {top}V{bottom}" stroke="{gray}"/>')
        for i, (seconds, factor) in enumerate(zip(times, factors, strict=True)):
            ours = i == 0
            y = top + slot * i + (slot - height) / 2
            # The true length of our bar is far below a pixel; two make it visible.
            length = max(seconds * scale, 2.0)
            r = min(4.0, length / 2)
            weight = 600 if ours else 400
            middle = y + height / 2 + 5
            value = f"{three_digits(seconds)} s"
            note = "" if ours else f"{factor:,}× slower"
            parts += [
                text(left - 12, middle, LIBRARIES[i][0], primary, "end", weight=weight),
                (
                    f'<path d="M{left} {y}h{length - r:.2f}a{r} {r} 0 0 1 {r} {r}v{height - 2 * r}'
                    f'a{r} {r} 0 0 1 -{r} {r}h-{length - r:.2f}z" fill="{accent if ours else gray}"/>'
                ),
                two_tone(left + length + 8, middle, value, note, primary, secondary, weight),
            ]
            summary.append(f"{system}, {LIBRARIES[i][0]}: {value}")
    # Short ticks and a baseline: full gridlines would run through the labels.
    parts.append(f'<path d="M{left} {bottom}h{plot}" stroke="{gray}"/>')
    for tick in range(0, int(plot / scale) + 1, 5):
        x = left + tick * scale
        parts.append(f'<path d="M{x:.1f} {bottom}v5" stroke="{gray}"/>')
        parts.append(text(x, bottom + 19, f"{tick} s", secondary, "middle", 12))
    bottom += 32
    for name, address in LIBRARIES:
        bottom += 18
        parts.append(text(left - 12, bottom, name, primary, "end", 12))
        parts.append(text(left, bottom, address, secondary, size=12))
    return svg(bottom + 8, "; ".join(summary), parts)


def draw_factors(dark):
    """How each factor shortens pykooh's time to ours on the Linux computer, on a
    logarithmic axis: the length of a bar is the factor."""
    primary, secondary, gray, accent = colors(dark)
    left, top, slot, height, decade = 190, 8, 44, 20, 66
    ours, _, pykoohs, _ = RESULTS[0][2]
    steps = [(name, note, value or ours) for name, note, value in FACTORS]
    bottom = top + slot * (len(steps) + 2)

    def at(seconds):
        """The axis runs from 0.01 ms to 10,000 ms."""
        return left + decade * (np.log10(seconds) + 5)

    parts = [f'<path d="M{left} {bottom}H{at(10):.1f}" stroke="{gray}"/>']
    for exponent in range(-5, 2):
        x = at(10.0**exponent)
        parts.append(f'<path d="M{x:.1f} {bottom}v5" stroke="{gray}"/>')
        label = f"{10.0 ** (exponent + 3):,g}" if exponent < 1 else "10,000"
        parts.append(text(x, bottom + 19, f"{label} ms", secondary, "middle", 12))

    def end(row, name, seconds, weight, note=""):
        """A dot for a total, with its time."""
        x, y = at(seconds), top + slot * (row + 0.5)
        parts.extend(
            [
                f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{primary}"/>',
                text(left - 12, y + 5, name, primary, "end", weight=weight),
                text(x + 12, y + 5, f"{milliseconds(seconds)} ms{note}", primary, weight=weight),
            ]
        )

    end(0, "pykooh", pykoohs, 400)

    def carry(seconds, start, stop):
        """The time that one row hands to the next."""
        parts.append(
            f'<path d="M{at(seconds):.1f} {start}V{stop}" stroke="{gray}" stroke-dasharray="2 3"/>'
        )

    before = pykoohs
    summary = [f"pykooh: {milliseconds(before)} ms"]
    half = height / 2
    for row, (name, note, after) in enumerate(steps, start=1):
        y = top + slot * (row + 0.5)
        x, width = at(after), at(before) - at(after)
        faster = f"{ratio(before, after)[:-1].removesuffix('.0')}× faster"
        carry(before, y - slot + (5 if row == 1 else half), y - half)
        parts.append(
            f'<rect x="{x:.1f}" y="{y - half}" width="{width:.1f}" height="{height}" '
            f'rx="{min(4, width / 3):.1f}" fill="{accent}"/>'
        )
        parts.append(text(left - 12, y - 2, name, primary, "end"))
        parts.append(text(left - 12, y + 13, note, secondary, "end", 11))
        if width > 110:
            parts.append(text(x + width / 2, y + 5, faster, "#ffffff", "middle", weight=600))
        else:
            parts.append(text(x - 8, y + 5, faster, primary, "end", weight=600))
        summary.append(f"{name}: {faster}")
        before = after
    last = top + slot * (len(steps) + 1.5)
    carry(before, last - slot + half, last - 5)
    total = f", {ratio(pykoohs, before)[:-1]}× faster in total"
    end(len(steps) + 1, "Fast Konno-Ohmachi", before, 600, total)
    summary.append(f"Fast Konno-Ohmachi: {milliseconds(before)} ms{total}")
    return svg(bottom + 28, ", ".join(summary), parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--chart", action="store_true", help="only redraw the SVG figures")
    parser.add_argument("--tasks", action="store_true", help="compare other tasks instead")
    arguments = parser.parse_args()

    if arguments.chart:
        for theme in ("light", "dark"):
            for name, draw in (("benchmark", draw_times), ("factors", draw_factors)):
                chart = draw(theme == "dark")
                (HERE / f"{name}-{theme}.svg").write_text(chart, encoding="utf-8")
        return

    data = sio.loadmat(HERE / "spectrum.mat")
    freq = np.ravel(data["freq"]).astype(np.float64)
    spec = np.ravel(data["spec"]).astype(np.float64)
    for simplified in (False, True):
        pykooh.smooth(freq[:10], freq[:10], spec[:10], BANDWIDTH, simplified=simplified)
    hvsrpy_smooth(freq[:10], spec[None, :10], freq[:10], BANDWIDTH)

    if arguments.tasks:
        by_task(freq, spec)
        return
    by_length(freq, spec)


if __name__ == "__main__":
    main()
