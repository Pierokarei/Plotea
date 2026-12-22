"""Tests on ranks whose p-value is counted rather than approximated.

With three subjects, the chi-square that stands for Friedman's statistic
gives p = 0.0498 where counting every arrangement gives 0.028; with five
points in perfect order, the t that stands for Spearman's coefficient gives
p = 0, where one arrangement in sixty does as well by chance. Biology works
with such numbers, so the arrangements are counted while they can be, ties
included, and the usual approximation takes over beyond.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats as sps

#: Work allowed to count Friedman's arrangements exactly: rank sums held at
#: a step, times the orders of one subject.
FRIEDMAN_WORK = 300_000
#: Most points for which every order of Spearman's ranks is counted.
SPEARMAN_EXACT = 12
#: Fewest points for the interval of a coefficient: below, Spearman's
#: rests on nothing (Zar), and Pearson's needs n - 3 > 0.
SPEARMAN_CI = 11
PEARSON_CI = 4


def _double_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks times two: whole numbers even with ties, compared exactly."""
    return np.rint(2 * sps.rankdata(values)).astype(np.int64)


# --------------------------------------------------------------------------
# Friedman
# --------------------------------------------------------------------------
def _friedman_exact(ranks: np.ndarray) -> float:
    """P(rank sums at least as unequal), over every order of every row.

    NaN when there are too many to count. Within a row every order of its
    ranks is equally likely, so only the sorted sums matter: that is what
    keeps the count small.
    """
    n, k = ranks.shape
    base = int(ranks.sum(axis=1).max()) * n + 1
    if k > 7 or base ** k >= 2 ** 62:
        return float("nan")
    weights = base ** np.arange(k, dtype=np.int64)
    sums, share = np.zeros((1, k), dtype=np.int64), np.ones(1)
    orders: dict = {}
    for row in ranks:
        key = tuple(sorted(row.tolist()))
        if key not in orders:
            orders[key] = np.array(sorted(set(itertools.permutations(key))),
                                   dtype=np.int64)
        moves = orders[key]
        if len(sums) * len(moves) > FRIEDMAN_WORK:
            return float("nan")
        reached = np.sort((sums[:, None, :] + moves[None]).reshape(-1, k),
                          axis=1)
        codes, first, where = np.unique(reached @ weights, return_index=True,
                                        return_inverse=True)
        share = np.bincount(where.ravel(), np.repeat(share / len(moves),
                                                     len(moves)),
                            minlength=len(codes))
        sums = reached[first]
    seen = int((ranks.sum(axis=0) ** 2).sum())
    return float(min(share[(sums ** 2).sum(axis=1) >= seen].sum(), 1.0))


def friedman(grid: np.ndarray) -> dict:
    """Friedman's test on subjects x conditions, corrected for ties.

    Gives the statistic, its p-value and whether it was counted ("exact"),
    the mean rank of each condition, and the variance of the difference of
    two mean ranks, for the pairs.
    """
    grid = np.asarray(grid, dtype=float)
    nothing = {"stat": float("nan"), "p": float("nan"), "exact": False,
               "n": int(grid.shape[0]) if grid.ndim == 2 else 0,
               "k": int(grid.shape[1]) if grid.ndim == 2 else 0,
               "mean_ranks": [], "variance": float("nan")}
    if nothing["n"] < 2 or nothing["k"] < 2:
        return nothing
    n, k = grid.shape
    doubled = np.array([_double_ranks(row) for row in grid])
    ranks = doubled / 2
    # spread of the ranks within the subjects: k(k²-1)/12 a row, ties less
    spread = float(((ranks - (k + 1) / 2) ** 2).sum())
    mean = ranks.mean(axis=0)
    found = {**nothing, "mean_ranks": [float(m) for m in mean]}
    if spread == 0:                 # every subject equal in all conditions
        return {**found, "stat": 0.0, "p": 1.0, "exact": True}
    stat = n * n * (k - 1) * float(((mean - (k + 1) / 2) ** 2).sum()) / spread
    p = _friedman_exact(doubled)
    exact = not math.isnan(p)
    if not exact:
        p = float(sps.chi2.sf(stat, k - 1))
    return {**found, "stat": float(stat), "p": p, "exact": exact,
            "variance": 2 * spread / (n * n * (k - 1))}


# --------------------------------------------------------------------------
# Correlation
# --------------------------------------------------------------------------
def _spearman_exact(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided P over every way of matching the ranks of y with those of
    x: subsets of y already used, one point of x at a time."""
    n = x.size
    low, high = x - x.min(), y - y.min()
    top = int((np.sort(low) * np.sort(high)).sum())
    layer = {0: np.ones(1)}
    for a in low:
        following: dict = {}
        for used, ways in layer.items():
            for j in range(n):
                if used >> j & 1:
                    continue
                shift = int(a * high[j])
                into = following.setdefault(used | 1 << j,
                                            np.zeros(top + 1))
                into[shift:shift + ways.size] += ways[:top + 1 - shift]
        layer = {used: np.trim_zeros(ways, "b")
                 for used, ways in following.items()}
    ways = layer[(1 << n) - 1]
    centre = int(low.sum() * high.sum())       # n times the expected sum
    off = np.abs(n * np.arange(ways.size, dtype=np.int64) - centre)
    seen = abs(n * int((low * high).sum()) - centre)
    return float(ways[off >= seen].sum() / ways.sum())


def _interval(r: float, n: int, variance: float) -> tuple[float, float]:
    """95 % interval on Fisher's z scale."""
    if abs(r) >= 1:
        return r, r
    half = float(sps.norm.ppf(0.975)) * math.sqrt(variance / (n - 3))
    z = math.atanh(r)
    return math.tanh(z - half), math.tanh(z + half)


def correlation(x, y, method: str = "pearson") -> dict:
    """Pearson's r or Spearman's coefficient, with its interval and p.

    Empty when there is nothing to say: fewer than three points, or a
    variable that does not vary.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = int(x.size)
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {}
    low = high = float("nan")
    exact = False
    if method == "spearman":
        a, b = _double_ranks(x), _double_ranks(y)
        r = float(np.clip(np.corrcoef(a, b)[0, 1], -1, 1))
        exact = n <= SPEARMAN_EXACT
        if exact:
            p = _spearman_exact(a, b)
        else:
            t = r * math.sqrt((n - 2) / max(1 - r * r, 1e-300))
            p = float(2 * sps.t.sf(abs(t), n - 2))
        if n >= SPEARMAN_CI:
            # Bonett and Wright (2000)
            low, high = _interval(r, n, 1 + r * r / 2)
    else:
        found = sps.pearsonr(x, y)
        r, p = float(found.statistic), float(found.pvalue)
        if n >= PEARSON_CI:
            low, high = _interval(r, n, 1.0)
    return {"method": method, "r": r, "p": p, "n": n, "low": low,
            "high": high, "exact": exact}
