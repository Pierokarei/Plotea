"""Functions written into the Python scripts Plotea exports.

Plotea never calls them: `script.py` copies into a script the ones that
script uses, as they are written here. They stand on numpy, pandas, SciPy
and matplotlib alone, and are written apart from Plotea's own engine, on
purpose - a script that finds the same p-values then says something about
both.
"""
from __future__ import annotations

import math

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import integrate, special, stats
from scipy.cluster import hierarchy
from scipy.optimize import brentq, curve_fit, least_squares


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def numbers(column):
    """The numbers of a column; anything else counts as missing."""
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)


def finite(column):
    """The numbers of a column, without the missing ones."""
    values = numbers(column)
    return values[np.isfinite(values)]


def values_by(data, factors, value):
    """{level: its values}, or {(level, level): values} for two factors, in
    the order of the table."""
    found = {name: finite(part[value])
             for name, part in data.groupby(factors, sort=False)}
    return {name: values for name, values in found.items() if values.size}


def per_subject(subjects, column):
    """{subject: value}; several values of one subject give their mean."""
    table = pd.DataFrame({"s": subjects, "v": numbers(column)})
    table = table.dropna(subset=["s"])
    return table.groupby("s", sort=False)["v"].mean().to_dict()


def measures_of(subjects, column):
    """{subject: all its measures}; one that names no subject is left out."""
    table = pd.DataFrame({"s": subjects, "v": numbers(column)}).dropna()
    return {name: values.to_numpy()
            for name, values in table.groupby("s", sort=False)["v"]}


def matched(paired, a, b):
    """The subjects measured in both conditions: two aligned arrays."""
    both = [(paired[a][s], paired[b][s]) for s in paired[a] if s in paired[b]]
    both = np.array(both, dtype=float).reshape(-1, 2)
    return both[np.isfinite(both).all(axis=1)].T


def complete(paired):
    """Subjects x conditions, only the subjects measured everywhere."""
    grid = pd.DataFrame(paired).dropna()
    return grid.to_numpy(dtype=float)


def sample_like(mean, sd, n):
    """n values with exactly this mean and this SD: all that a t test or an
    ANOVA sees of a sample."""
    shape = np.linspace(-1, 1, int(n))
    return mean + sd * shape / shape.std(ddof=1)


# --------------------------------------------------------------------------
# Descriptive
# --------------------------------------------------------------------------
def error(values, kind):
    """What the error bar shows, below and above the mean."""
    n, mean = values.size, values.mean()
    sd = values.std(ddof=1) if n > 1 else 0.0
    if kind == "minmax":
        return mean - values.min(), values.max() - mean
    if kind == "sem":
        sd = sd / np.sqrt(n)
    if kind == "ci95" and n > 1:
        sd = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return sd, sd


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def adjust(p, method):
    """P-values corrected for the number of comparisons made: one that
    could not be computed stays without a p-value, and does not count."""
    p = np.asarray(p, dtype=float)
    known = np.isfinite(p)
    if not known.all():
        out = np.full(p.size, np.nan)
        out[known] = adjust(p[known], method)
        return out
    n = p.size
    if method == "bonferroni":
        return np.minimum(p * n, 1)
    if method == "sidak":
        return -np.expm1(n * np.log1p(-p))
    if method == "fdr_bh":
        return stats.false_discovery_control(p) if n else p
    order = np.argsort(p)
    left = n - np.arange(n)                # comparisons still to be made
    steps = (np.minimum(p[order] * left, 1) if method == "holm"
             else -np.expm1(left * np.log1p(-p[order])))
    out = np.empty(n)
    out[order] = np.maximum.accumulate(steps)
    return out


def welch_anova(samples):
    """Welch's one-way ANOVA (1951): F, its degrees of freedom, p."""
    k = len(samples)
    n = np.array([v.size for v in samples])
    mean = np.array([v.mean() for v in samples])
    weight = n / np.array([v.var(ddof=1) for v in samples])
    centre = np.average(mean, weights=weight)
    lack = ((1 - weight / weight.sum()) ** 2 / (n - 1)).sum()
    between = (weight * (mean - centre) ** 2).sum() / (k - 1)
    f = between / (1 + 2 * (k - 2) * lack / (k ** 2 - 1))
    df = (k ** 2 - 1) / (3 * lack)
    return f, k - 1, df, stats.f.sf(f, k - 1, df)


def brown_forsythe(samples):
    """Brown and Forsythe's one-way ANOVA (1974): F*, its degrees of
    freedom, p."""
    n = np.array([v.size for v in samples])
    mean = np.array([v.mean() for v in samples])
    expected = (1 - n / n.sum()) * [v.var(ddof=1) for v in samples]
    centre = np.average(mean, weights=n)
    f = (n * (mean - centre) ** 2).sum() / expected.sum()
    df = expected.sum() ** 2 / (expected ** 2 / (n - 1)).sum()
    return f, len(n) - 1, df, stats.f.sf(f, len(n) - 1, df)


def games_howell(x, y, count):
    """Welch's t, referred to the studentized range of `count` groups."""
    found = stats.ttest_ind(x, y, equal_var=False)
    return found.statistic, stats.studentized_range.sf(
        abs(found.statistic) * np.sqrt(2), count, found.df)


def dunnett_t3(x, y, comparisons):
    """Welch's t, referred to the largest of `comparisons` such t: the
    studentized maximum modulus."""
    found = stats.ttest_ind(x, y, equal_var=False)
    t, df = abs(found.statistic), found.df
    log_scale = (math.log(2) * (1 - df / 2) - special.gammaln(df / 2)
                 + df / 2 * math.log(df))

    def beyond(s):              # P(one of them > t) if the SD ratio is s
        some = -math.expm1(comparisons
                           * math.log1p(-2 * special.ndtr(-t * s)))
        return some * math.exp(log_scale + (df - 1) * math.log(s)
                               - df * s * s / 2) if s > 0 else 0.0

    p = integrate.quad(beyond, 0, np.inf, limit=200, epsabs=0,
                       epsrel=1e-10)[0]
    return found.statistic, min(p, 1.0)


def dunn(groups, pairs):
    """Dunn's test: {(a, b): (z, p)} on the ranks of all the values."""
    ranks = stats.rankdata(np.concatenate(list(groups.values())))
    n = ranks.size
    _, ties = np.unique(ranks, return_counts=True)
    spread = (n * (n + 1) - (ties ** 3 - ties).sum() / (n - 1)) / 12
    ends = np.cumsum([v.size for v in groups.values()])
    mean = {name: part.mean() for name, part
            in zip(groups, np.split(ranks, ends[:-1]))}
    found = {}
    for a, b in pairs:
        se = np.sqrt(spread * (1 / groups[a].size + 1 / groups[b].size))
        z = (mean[a] - mean[b]) / se
        found[a, b] = z, 2 * stats.norm.sf(abs(z))
    return found


def two_way_anova(cells):
    """Two factors and their interaction, type III sums of squares.

    `cells` maps (level, level) to its values. Each effect is what the
    model loses without it. Returns three (F, df, p) and the residual df.
    """
    first = list(dict.fromkeys(a for a, _ in cells))
    second = list(dict.fromkeys(b for _, b in cells))
    y = np.concatenate(list(cells.values()))
    sizes = [v.size for v in cells.values()]

    def coded(levels, of):          # columns that add up to zero
        table = np.vstack([np.eye(len(levels) - 1),
                           -np.ones(len(levels) - 1)])
        return np.repeat(table[[levels.index(v) for v in of]], sizes, axis=0)

    a = coded(first, [key[0] for key in cells])
    b = coded(second, [key[1] for key in cells])
    ab = (a[:, :, None] * b[:, None, :]).reshape(len(y), -1)
    effects = [a, b, ab]

    def residual(columns):
        x = np.column_stack([np.ones(len(y)), *columns])
        return ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum()

    full = residual(effects)
    df = len(y) - len(first) * len(second)
    found = []
    for i, effect in enumerate(effects):
        lost = residual(effects[:i] + effects[i + 1:]) - full
        own = effect.shape[1]
        f = (lost / own) / (full / df)
        found.append((f, own, stats.f.sf(f, own, df)))
    return found, df


def repeated_measures(grid):
    """ANOVA on subjects x conditions: F, both df, p, then Greenhouse and
    Geisser's epsilon and the p-value it gives."""
    n, k = grid.shape
    condition = grid.mean(axis=0) - grid.mean()
    left = grid - grid.mean(axis=1, keepdims=True) - condition
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (n * (condition ** 2).sum() / df1) / ((left ** 2).sum() / df2)
    centre = np.eye(k) - 1 / k
    cov = centre @ np.cov(grid, rowvar=False) @ centre
    epsilon = np.trace(cov) ** 2 / ((k - 1) * (cov ** 2).sum())
    return (f, df1, df2, stats.f.sf(f, df1, df2), epsilon,
            stats.f.sf(f, df1 * epsilon, df2 * epsilon))


# --------------------------------------------------------------------------
# Survival, tables of counts
# --------------------------------------------------------------------------
def follow_up(times, events=None):
    """Follow-up times in order, and whether each ended in the event."""
    t = numbers(times)
    e = np.ones(t.size) if events is None else numbers(events)
    keep = np.isfinite(t) & np.isfinite(e) & (t >= 0)
    order = np.argsort(t[keep], kind="stable")
    return t[keep][order], e[keep][order] > 0


def kaplan_meier(t, event):
    """Survival after each event time, with the 95 % interval built from
    Greenwood's variance on the log(-log) scale."""
    rows, survival, greenwood = [(0.0, 1.0, 1.0, 1.0)], 1.0, 0.0
    for time in np.unique(t[event]):
        at_risk, deaths = (t >= time).sum(), (event & (t == time)).sum()
        survival *= 1 - deaths / at_risk
        low = high = survival
        if at_risk > deaths:
            greenwood += deaths / (at_risk * (at_risk - deaths))
            half = (stats.norm.ppf(0.975) * np.sqrt(greenwood)
                    / abs(np.log(survival)))
            low, high = survival ** np.exp(half), survival ** np.exp(-half)
        rows.append((time, survival, low, high))
    if t.max() > rows[-1][0]:             # flat to the end of follow-up
        rows.append((t.max(), *rows[-1][1:]))
    return np.array(rows).T


def logrank(curves):
    """Mantel-Cox test between groups of (times, events): chi2, p."""
    names = list(curves)
    gap, cov = np.zeros(len(names)), np.zeros((len(names), len(names)))
    for time in np.unique(np.concatenate([t[e] for t, e in curves.values()])):
        risk = np.array([(t >= time).sum() for t, _ in curves.values()])
        dead = np.array([(e & (t == time)).sum() for t, e in curves.values()])
        n, d = risk.sum(), dead.sum()
        if n < 2:
            continue
        share = risk / n
        gap += dead - d * share
        cov += (d * (n - d) / (n - 1)
                * (np.diag(share) - np.outer(share, share)))
    chi2 = gap[:-1] @ np.linalg.pinv(cov[:-1, :-1]) @ gap[:-1]
    return chi2, stats.chi2.sf(chi2, len(names) - 1)


def independence(counts, test):
    """Rows and columns of a table of counts: (statistic, p). Fisher's
    exact test has no statistic."""
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts.sum(axis=1) > 0][:, counts.sum(axis=0) > 0]
    small = counts.shape == (2, 2)
    if small and test in ("auto", "fisher"):
        return np.nan, stats.fisher_exact(counts.astype(int)).pvalue
    found = stats.chi2_contingency(
        counts, correction=small and test == "chi2_yates")
    return found.statistic, found.pvalue


def ratios(counts):
    """Odds ratio and relative risk of a 2 x 2 table, each with its 95 %
    interval; an empty cell adds 0.5 to every cell."""
    a, b, c, d = np.ravel(counts) + (0.5 if np.min(counts) == 0 else 0)
    z = stats.norm.ppf(0.975)
    found = []
    for ratio, variance in (
            (a * d / (b * c), 1 / a + 1 / b + 1 / c + 1 / d),
            (a / (a + b) / (c / (c + d)),
             1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))):
        half = np.exp(z * np.sqrt(variance))
        found.append((ratio, ratio / half, ratio * half))
    return found


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------
def points(data, x, y):
    """Every measured (X, Y), sorted by X."""
    if x in data.columns:
        xs = numbers(data[x])
    else:
        xs = np.arange(len(data), dtype=float)
    ys = numbers(data[y])
    keep = np.isfinite(xs) & np.isfinite(ys)
    order = np.lexsort((ys[keep], xs[keep]))
    return xs[keep][order], ys[keep][order]


def means_at_x(x, y, kind):
    """One point per X: the mean of its replicates, and its error."""
    where = np.unique(x)
    replicates = [y[x == value] for value in where]
    low, high = np.array([error(v, kind) for v in replicates]).T
    return where, np.array([v.mean() for v in replicates]), low, high


def slopes(curve, x, params, scale):
    """How the curve moves with each parameter, at each x."""
    out = np.empty((np.size(x), len(params)))
    for i, value in enumerate(params):
        step = 1e-6 * max(abs(value), 1e-3 * scale[i])
        moved = np.array(params, dtype=float)
        moved[i] += step
        out[:, i] = (curve(x, *moved) - curve(x, *params)) / step
    return out


def fit(curve, x, y, start, scale, bounds=(-np.inf, np.inf), power=0):
    """Least squares, each point weighted by 1 / |curve|^power.

    `scale` is the usual size of each parameter: the search is made on
    numbers near 1, whatever the units of the table.

    The weights come from the curve and the curve from the weights: the fit
    is repeated until it no longer moves.
    """
    scale = np.asarray(scale, dtype=float)
    params, seen = np.array(start, dtype=float), None
    for turn in range(200 if power else 1):
        height = np.abs(curve(x, *params))
        sigma = (np.maximum(height, 1e-6 * height.max()) ** (power / 2)
                 * height.max() ** (1 - power / 2))
        params, cov = curve_fit(
            lambda x, *near_one: curve(x, *(near_one * scale)), x, y,
            p0=params / scale, sigma=sigma,
            bounds=[np.asarray(b) / scale for b in bounds],
            x_scale="jac", method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12,
            max_nfev=5000)
        params, cov = params * scale, cov * np.outer(scale, scale)
        drawn = curve(x, *params)
        still = 1e-9 if turn < 20 else 1e-5
        if seen is not None and np.allclose(drawn, seen, rtol=still, atol=0):
            break
        seen = drawn
    weight = 1 / np.abs(curve(x, *params)) ** power
    residual = float((weight * (y - curve(x, *params)) ** 2).sum())
    total = (weight * (y - np.average(y, weights=weight)) ** 2).sum()
    df = max(x.size - len(params), 1)
    return {"params": params, "cov": cov, "se": np.sqrt(np.diag(cov)),
            "r2": 1 - residual / total, "ss": residual, "df": df,
            "rmse": np.sqrt(residual / df), "weight": weight, "scale": scale}


def confidence_band(curve, x, found):
    """Half-width of the 95 % band of a fitted curve."""
    move = slopes(curve, x, found["params"], found["scale"])
    variance = np.einsum("ij,jk,ik->i", move, found["cov"], move)
    return (stats.t.ppf(0.975, found["df"])
            * np.sqrt(np.maximum(variance, 0)))


def shared_fit(curve, series, fits, shared, start, bounds, ordered):
    """Extra sum-of-squares F test: must these parameters differ?

    `shared` lists the positions of the parameters made common to every
    series; the others stay free. Returns F, both df, p.
    """
    count = len(start[0])
    own = [i for i in range(count) if i not in shared]
    names = list(series)
    n = sum(x.size for x, _ in series.values())
    free = sum(f["ss"] for f in fits.values())
    unit = np.sqrt(free / n) or 1.0
    scale = np.max([f["scale"] for f in fits.values()], axis=0)
    sizes = np.concatenate([scale[shared], np.tile(scale[own], len(names))])
    root = {name: np.sqrt(fits[name]["weight"]) for name in names}

    def unpack(theta):
        theta = theta * sizes
        for i in range(len(names)):
            params = np.empty(count)
            params[shared] = theta[:len(shared)]
            params[own] = theta[len(shared) + i * len(own):][:len(own)]
            yield params

    def gaps(theta):
        return np.concatenate([
            root[name] * (series[name][1] - curve(series[name][0], *params))
            for name, params in zip(names, unpack(theta))])

    steep = 100 * np.sqrt(n) * max(r.max() for r in root.values())

    def constrained(theta):         # the lower plateau stays the lower one
        if not ordered:
            return gaps(theta) / unit
        crossed = [max(p[0] - p[1], 0) for p in unpack(theta)]
        return np.append(gaps(theta), steep * np.array(crossed)) / unit

    low, high = (np.broadcast_to(b, count) for b in bounds)
    limits = [np.concatenate([b[shared], np.tile(b[own], len(names))]) / sizes
              for b in (low, high)]
    theta = np.concatenate([np.asarray(start[0])[shared],
                            np.array(start)[:, own].ravel()]) / sizes
    found = least_squares(constrained, np.clip(theta, *limits),
                          bounds=limits, x_scale="jac", max_nfev=20000)
    df1 = (len(names) - 1) * len(shared)
    df2 = n - len(names) * count
    f = max((gaps(found.x) ** 2).sum() - free, 0) / df1 / (free / df2)
    return f, df1, df2, stats.f.sf(f, df1, df2)


def crossings(xs, height, function):
    """Where a function sampled on `xs` crosses zero."""
    found = list(xs[height == 0])
    close = 1e-12 * min(np.ptp(xs), 1.0)
    for i in np.flatnonzero(height[:-1] * height[1:] < 0):
        found.append(brentq(function, xs[i], xs[i + 1], xtol=close))
    return sorted(found)


def read_back(curve, found, x, y, replicates, power=0):
    """The X at which the curve reaches y, the mean of `replicates`
    measurements, and its 95 % interval; NaN outside the standards."""
    low, high = x.min(), x.max()
    xs = np.linspace(low, high, 2001)
    if low > 0 and high / low > 20:
        xs = np.union1d(xs, np.geomspace(low, high, 2001))
    t = stats.t.ppf(0.975, found["df"])

    def height(at):
        return curve(np.atleast_1d(np.asarray(at, dtype=float)),
                     *found["params"])

    def reach(at):      # the curve's own error, and that of a measurement
        at = np.atleast_1d(np.asarray(at, dtype=float))
        scatter = (found["rmse"] ** 2 / replicates
                   * np.abs(height(at)) ** power)
        return np.sqrt(confidence_band(curve, at, found) ** 2
                       + t ** 2 * scatter)

    where = crossings(xs, height(xs) - y, lambda v: height(v)[0] - y)
    if not where or np.ptp(where) > 1e-9 * max(abs(low), abs(high)):
        return np.nan, np.nan, np.nan
    ends = []
    for sign in (1, -1):
        ends += crossings(xs, height(xs) + sign * reach(xs) - y,
                          lambda v, s=sign: (height(v) + s * reach(v))[0] - y)
    return (where[0],
            max([v for v in ends if v < where[0]], default=np.nan),
            min([v for v in ends if v > where[0]], default=np.nan))


# --------------------------------------------------------------------------
# Heat maps
# --------------------------------------------------------------------------
def z_scores(matrix, axis):
    """Centred and scaled along an axis; a constant line gives 0."""
    centred = matrix - np.nanmean(matrix, axis=axis, keepdims=True)
    sd = np.nanstd(matrix, axis=axis, ddof=1, keepdims=True)
    return centred / np.where(sd > 0, sd, 1)


def cluster(matrix):
    """The rows clustered (Euclidean distance, average linkage): the tree
    as SciPy lays it out, whose "leaves" are the order of the rows."""
    filled = np.where(np.isfinite(matrix), matrix,
                      np.nanmean(matrix, axis=0, keepdims=True))
    tree = hierarchy.linkage(np.nan_to_num(filled), method="average",
                             optimal_ordering=True)
    return hierarchy.dendrogram(tree, no_plot=True)


def draw_tree(ax, tree, rows, columns, side, width):
    """A clustering tree beside the matrix: "rows" at its right, "columns"
    above it."""
    along = columns if side == "rows" else rows
    top = max(max(d) for d in tree["dcoord"]) or 1.0
    for places, heights in zip(tree["icoord"], tree["dcoord"]):
        leaves = [(v - 5) / 10 for v in places]
        away = [along * (0.04 + 0.22 * d / top) for d in heights]
        if side == "rows":
            line = [columns - 0.5 + d for d in away], leaves
        else:
            line = leaves, [-0.5 - d for d in away]
        ax.plot(*line, color="#55595F", lw=width, solid_capstyle="butt",
                zorder=2, clip_on=False)
    if side == "rows":
        ax.set_xlim(-0.5, columns - 0.5 + 0.26 * along)
    else:
        ax.set_ylim(rows - 0.5, -0.5 - 0.26 * along)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def p_label(p, style):
    """A p-value as stars, as a number, or both."""
    stars = next((mark for limit, mark in (
        (1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*"))
        if p < limit), "ns")
    text = ("p < 0.0001" if p < 1e-4 else "p < 0.001" if p < 1e-3
            else f"p = {p:.3f}")
    if style == "stars":
        return stars
    return text if style == "pvalue" or stars == "ns" else f"{stars} ({text})"


def brackets(ax, pairs, positions, tops, style, gap, size, width, hide_ns,
             flat=False):
    """Significance brackets, the narrowest first, stacked above the data -
    or, for bars lying flat, to their right.

    `pairs` lists (a, b, corrected p).
    """
    shown = [row for row in pairs if row[2] < 0.05 or not hide_ns]
    shown.sort(key=lambda row: abs(positions[row[0]] - positions[row[1]]))
    if not shown:
        return
    bottom, top = ax.get_xlim() if flat else ax.get_ylim()
    gap = gap * (top - bottom)
    frame = ax.get_window_extent()
    inches = (frame.width if flat else frame.height) / ax.figure.dpi
    text = (top - bottom) * size / 72 / inches * (1.4 if flat else 1.25)
    placed = []
    for a, b, p in shown:
        left, right = sorted((positions[a], positions[b]))
        level = max(tops.values()) + gap
        for x0, x1, above in placed:
            if right >= x0 - 1e-9 and left <= x1 + 1e-9:
                level = max(level, above)
        tip = level + 0.28 * gap
        path = [left, left, right, right], [level, tip, tip, level]
        where = (left + right) / 2, level + 0.294 * gap
        turned = {"ha": "center", "va": "bottom"}
        if flat:
            path, where = path[::-1], where[::-1]
            turned = {"ha": "left", "va": "center", "rotation": 270}
        ax.plot(*path, color="black", lw=width, solid_joinstyle="miter",
                clip_on=False, zorder=20)
        ax.text(*where, p_label(p, style), **turned, fontsize=size,
                clip_on=False, zorder=21)
        placed.append((left, right, tip + text))
    needed = max(above for _, _, above in placed) + 0.4 * gap
    if needed > top:
        (ax.set_xlim if flat else ax.set_ylim)(bottom, needed)


def lighter(color, amount):
    """A colour mixed with white."""
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)
