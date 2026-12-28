"""
Generate src/tables.rs: the constants behind src/grid.rs and src/sliding.rs.

    pip install mpmath
    python tools/generate_tables.py  # about 15 seconds
    cargo fmt

Everything is computed with 50 significant digits and rounded to float64 once,
so the tables do not depend on the machine that runs this script. The names
below follow the module documentation of src/grid.rs.
"""

from pathlib import Path

import mpmath as mp

mp.mp.dps = 50

# Grid step in x = b * log10(f), as pi / STEP_DIVISOR.
STEP_DIVISOR = 8
# Grid nodes touched by one cell, and moments kept per cell.
STENCIL = 16
MOMENTS = 12
# Tabulated grid kernel, and the terms and period of the series beyond it.
KERNEL_NEAR = 128
KERNEL_TERMS = 16
# Cosines that represent sinc^4 on the cut window of method="truncated".
COSINES = 8


def gauss_legendre(count):
    """Nodes and weights on [-1, 1]."""
    pairs = []
    for i in range(count):
        x = mp.cos(mp.pi * (i + mp.mpf(3) / 4) / (count + mp.mpf(1) / 2))
        while True:
            p0, p1 = mp.mpf(1), x
            for j in range(2, count + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            slope = count * (x * p1 - p0) / (x * x - 1)
            step = p1 / slope
            x -= step
            if abs(step) < mp.mpf(10) ** -45:
                break
        pairs.append((x, 2 / ((1 - x * x) * slope * slope)))
    return pairs


def density(k):
    """Fourier density of sinc^4: sinc(x)^4 = int density(k) cos(k x) dk."""
    a = abs(k) / 2
    if a < 1:
        return (4 - 6 * a**2 + 3 * a**3) / 12
    if a < 2:
        return (2 - a) ** 3 / 12
    return mp.mpf(0)


STEP = mp.pi / STEP_DIVISOR
BETA = mp.pi * STENCIL * (1 - mp.mpf(2) / STEP_DIVISOR)


def spread(z):
    """Kaiser-Bessel spreading function on [-1, 1]."""
    if abs(z) >= 1:
        return mp.mpf(0)
    return mp.besseli(0, BETA * mp.sqrt(1 - z * z)) / mp.besseli(0, BETA)


def deconvolution(k):
    """One over the squared Fourier transform of `spread` sampled on the grid."""
    r = mp.sqrt(mp.mpc(BETA**2 - (k * STENCIL * STEP / 2) ** 2))
    return (mp.besseli(0, BETA) * r / (STENCIL * mp.sinh(r))) ** 2


def stencil_polynomials():
    """`spread` at node m of a cell, as a degree MOMENTS-1 polynomial in the
    position u in [-1, 1] inside the cell, for the first half of the nodes."""
    nodes = [mp.cos(mp.pi * (i + mp.mpf(1) / 2) / MOMENTS) for i in range(MOMENTS)]
    powers = mp.matrix(MOMENTS, MOMENTS)
    for i, node in enumerate(nodes):
        for p in range(MOMENTS):
            powers[i, p] = node**p
    rows = []
    for m in range(STENCIL // 2):
        values = [spread((m - mp.mpf(STENCIL - 1) / 2 - u / 2) * 2 / STENCIL) for u in nodes]
        rows.append(list(mp.lu_solve(powers, mp.matrix(values))))
    return nodes, rows


def grid_kernel():
    """The grid kernel K(l): quadrature for small l, and a series in 1/l whose
    coefficients repeat with period STEP_DIVISOR in l."""
    rule = [(start + 1 + x, w) for start in (0, 2) for x, w in gauss_legendre(120)]
    weights = [(k, 2 * w * density(k) * mp.re(deconvolution(k))) for k, w in rule]
    near = [sum(w * mp.cos(l * STEP * k) for k, w in weights) for l in range(KERNEL_NEAR + 8)]
    # density''' jumps at the knots 0, +-2, +-4; each jump leaves an
    # exp(i knot x) / x^(s+4) tail.
    jumps = {0: mp.mpf(6) / 16, 2: mp.mpf(-4) / 16, 4: mp.mpf(1) / 16}
    taylor = {knot: mp.taylor(deconvolution, knot, KERNEL_TERMS) for knot in jumps}
    far = []
    for residue in range(STEP_DIVISOR):
        row = []
        for s in range(KERNEL_TERMS):
            total = mp.mpf(0)
            for knot, jump in jumps.items():
                derivative = mp.re(taylor[knot][s]) * mp.factorial(s)
                wave = mp.re(mp.expj(knot * residue * STEP) * mp.mpc(0, 1) ** s)
                total += jump * derivative * wave * (1 if knot == 0 else 2)
            row.append(total * mp.binomial(s + 3, 3) / STEP ** (s + 4))
        far.append(row)
    for l in range(KERNEL_NEAR, KERNEL_NEAR + 8):
        series = sum(c / mp.mpf(l) ** (s + 4) for s, c in enumerate(far[l % STEP_DIVISOR]))
        assert abs(series - near[l]) < mp.mpf(10) ** -13 * abs(near[KERNEL_NEAR + 1]), l
    return near[:KERNEL_NEAR], far


def cosine_rule():
    """Gauss rule for `density`: sinc(x)^4 = sum weight * cos(frequency * x).

    With 2 * COSINES nodes, symmetric about zero, the sum is exact for the
    first 4 * COSINES Taylor terms.
    """
    size = 2 * COSINES
    rule = [(start + 1 + x, w) for start in (-4, -2, 0, 2) for x, w in gauss_legendre(40)]
    rule = [(k, w * density(k)) for k, w in rule]
    # Stieltjes recurrence for the orthogonal polynomials of an even weight.
    previous = [mp.mpf(0)] * len(rule)
    current = [mp.mpf(1)] * len(rule)
    norm = sum(w for _, w in rule)
    offdiagonal = []
    for _ in range(size - 1):
        beta = offdiagonal[-1] ** 2 if offdiagonal else mp.mpf(0)
        following = [k * c - beta * p for (k, _), c, p in zip(rule, current, previous)]
        new_norm = sum(w * v * v for (_, w), v in zip(rule, following))
        offdiagonal.append(mp.sqrt(new_norm / norm))
        previous, current, norm = current, following, new_norm
    jacobi = mp.zeros(size, size)
    for i, value in enumerate(offdiagonal):
        jacobi[i, i + 1] = jacobi[i + 1, i] = value
    eigenvalues, eigenvectors = mp.eigsy(jacobi)
    pairs = [
        (eigenvalues[i], 2 * eigenvectors[0, i] ** 2) for i in range(size) if eigenvalues[i] > 0
    ]
    assert len(pairs) == COSINES
    return sorted(pairs)


def number(value):
    return repr(float(value))


def flat(values):
    return "[" + ", ".join(number(v) for v in values) + "]"


def nested(rows):
    return "[\n" + "".join(f"    {flat(row)},\n" for row in rows) + "]"


def main():
    nodes, polynomials = stencil_polynomials()
    near, far = grid_kernel()
    cosines = cosine_rule()
    # Chebyshev coefficients from values at `nodes`, then powers from those.
    transform = [
        [
            (1 if k == 0 else 2) * mp.cos(k * mp.pi * (i + mp.mpf(1) / 2) / MOMENTS) / MOMENTS
            for i in range(MOMENTS)
        ]
        for k in range(MOMENTS)
    ]
    chebyshev = [[0] * MOMENTS for _ in range(MOMENTS)]
    chebyshev[0][0] = 1
    chebyshev[1][1] = 1
    for k in range(2, MOMENTS):
        for p in range(MOMENTS):
            shifted = 2 * chebyshev[k - 1][p - 1] if p else 0
            chebyshev[k][p] = shifted - chebyshev[k - 2][p]
    parts = [
        "//! Constants for `grid` and `sliding`. Generated by tools/generate_tables.py;",
        "//! edit that script, not this file.",
        "",
        "// Some constants happen to look like fractions of pi.",
        "#![allow(clippy::approx_constant)]",
        "",
        "/// Grid step in `x = b log10(f)`: pi over `KERNEL_PERIOD`.",
        f"pub const STEP: f64 = {number(STEP)};",
        "/// Grid nodes one cell reads and writes.",
        f"pub const STENCIL: usize = {STENCIL};",
        "/// Moments kept per cell.",
        f"pub const MOMENTS: usize = {MOMENTS};",
        "/// Period, in grid steps, of the far series of the grid kernel.",
        f"pub const KERNEL_PERIOD: usize = {STEP_DIVISOR};",
        f"pub const KERNEL_NEAR: usize = {KERNEL_NEAR};",
        f"pub const KERNEL_TERMS: usize = {KERNEL_TERMS};",
        "/// Cosines that represent the window on its cut range.",
        f"pub const COSINES: usize = {COSINES};",
        "",
        "/// Chebyshev nodes of a cell.",
        f"pub static CELL_NODES: [f64; MOMENTS] = {flat(nodes)};",
        "",
        "/// Chebyshev coefficients from values at `CELL_NODES`.",
        f"pub static NODES_TO_CHEBYSHEV: [[f64; MOMENTS]; MOMENTS] = {nested(transform)};",
        "",
        "/// Power-basis coefficients of the Chebyshev polynomials.",
        f"pub static CHEBYSHEV_TO_POWERS: [[f64; MOMENTS]; MOMENTS] = {nested(chebyshev)};",
        "",
        "/// Spreading weight of stencil node `m` as a polynomial in the position",
        "/// `u` inside the cell. Node `STENCIL - 1 - m` has the same polynomial in `-u`.",
        f"pub static SPREAD: [[f64; MOMENTS]; STENCIL / 2] = {nested(polynomials)};",
        "",
        "/// Grid kernel `K(l)` for `l < KERNEL_NEAR`.",
        f"pub static KERNEL: [f64; KERNEL_NEAR] = {flat(near)};",
        "",
        "/// `K(l)` is the sum of `KERNEL_FAR[l % KERNEL_PERIOD][s] / l^(s + 4)` from",
        "/// `l = KERNEL_NEAR` on.",
        f"pub static KERNEL_FAR: [[f64; KERNEL_TERMS]; KERNEL_PERIOD] = {nested(far)};",
        "",
        "/// `sinc(x)^4 = sum(COSINE_WEIGHT[q] * cos(COSINE_FREQ[q] * x))` for `|x| <= 3`.",
        f"pub static COSINE_FREQ: [f64; COSINES] = {flat(k for k, _ in cosines)};",
        f"pub static COSINE_WEIGHT: [f64; COSINES] = {flat(w for _, w in cosines)};",
        "",
    ]
    target = Path(__file__).resolve().parents[1] / "src" / "tables.rs"
    target.write_text("\n".join(parts))

    def window(x):
        return mp.mpf(1) if x == 0 else (mp.sin(x) / x) ** 4

    worst = max(
        abs(sum(w * mp.cos(k * x) for k, w in cosines) - window(x))
        for x in (mp.mpf(i) / 40 for i in range(121))
    )
    print(f"wrote {target}; cosine rule error on |x| <= 3: {mp.nstr(worst, 3)}")


if __name__ == "__main__":
    main()
