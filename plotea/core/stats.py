"""Statistical tests, multiplicity correction and p-value formatting.

Kept independent from matplotlib and Qt so it can be unit-tested or reused in
a script. Only numpy/scipy are required.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    HAVE_SCIPY = False

from ..i18n import tr
from . import mixed, ranks
from .enums import CORRECTION, ERROR_TYPE, STATS_FORMAT, STATS_MODE, STATS_TEST

TESTS = STATS_TEST.keys()
CORRECTIONS = CORRECTION.keys()

#: Tests that compare the same subjects twice; they need a pairing key.
PAIRED_TESTS = {"paired_t", "wilcoxon", "rm_anova", "mixed", "friedman"}

#: Tests that only mean something against a designated control group.
CONTROL_TESTS = {"dunnett"}


@dataclass
class Comparison:
    """Result of one pairwise comparison."""
    a: str
    b: str
    stat: float
    p: float
    p_adj: float
    test: str
    n_a: int = 0
    n_b: int = 0
    effect: float = float("nan")      # Cohen's d or rank-biserial r
    difference: float | None = None   # the model's, when there is one
    df: float | None = None           # its degrees of freedom

    @property
    def stars(self) -> str:
        return p_to_stars(self.p_adj)


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def p_to_stars(p: float) -> str:
    if p is None or np.isnan(p):
        return "n.d."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def p_to_text(p: float, decimals: int = 3) -> str:
    if p is None or np.isnan(p):
        return "n.d."
    if p < 1e-4:
        return "p < 0.0001"
    if p < 10 ** (-decimals):
        return f"p < {10 ** (-decimals):g}"
    return f"p = {p:.{decimals}f}"


def format_p(p: float, style: str) -> str:
    style = STATS_FORMAT.normalise(style)
    if style == "stars":
        return p_to_stars(p)
    if style == "pvalue":
        return p_to_text(p)
    stars = p_to_stars(p)
    return f"{stars} ({p_to_text(p)})" if stars != "ns" else p_to_text(p)


# --------------------------------------------------------------------------
# Assumptions
# --------------------------------------------------------------------------
#: Shapiro-Wilk is only trustworthy up to a few thousand observations, and
#: scipy says so; beyond that a fixed sample answers the same question.
SHAPIRO_MAX = 5000


def normality_p(x: np.ndarray) -> float:
    """Shapiro-Wilk p-value, computed on a sample when the group is large."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not HAVE_SCIPY or x.size < 3:
        return float("nan")
    if x.size > SHAPIRO_MAX:
        x = np.random.default_rng(0).choice(x, SHAPIRO_MAX, replace=False)
    try:
        return float(sps.shapiro(x).pvalue)
    except Exception:
        return float("nan")


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    s = np.sqrt(((a.size - 1) * a.var(ddof=1) +
                 (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / s) if s else float("nan")


# --------------------------------------------------------------------------
# Multiplicity correction
# --------------------------------------------------------------------------
def _sidak(p: np.ndarray, count) -> np.ndarray:
    """1 - (1 - p)^count, without losing the digits of a small p."""
    with np.errstate(divide="ignore"):
        return -np.expm1(count * np.log1p(-np.minimum(p, 1.0)))


def adjust(pvals: list[float], method: str) -> list[float]:
    """P-values corrected for the number of comparisons.

    A comparison that could not be computed - two groups without any
    scatter - has no p-value: it stays without one, and does not count
    among the tests made, as in R's p.adjust.
    """
    p = np.asarray(pvals, dtype=float)
    known = np.isfinite(p)
    if not known.all():
        out = np.full(p.size, np.nan)
        out[known] = adjust(list(p[known]), method)
        return list(out)
    method = CORRECTION.normalise(method)
    n = p.size
    if n == 0 or method == "none":
        return list(p)
    if method == "bonferroni":
        return list(np.minimum(p * n, 1.0))
    if method == "sidak":
        return list(_sidak(p, n))
    order = np.argsort(p)
    out = np.empty(n, dtype=float)
    if method == "holm":
        running = 0.0
        for rank, idx in enumerate(order):
            val = (n - rank) * p[idx]
            running = max(running, val)
            out[idx] = min(running, 1.0)
        return list(out)
    if method == "holm_sidak":
        steps = _sidak(p[order], n - np.arange(n))
        out[order] = np.maximum.accumulate(steps)
        return list(out)
    # Benjamini-Hochberg
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out[order] = np.minimum(adj, 1.0)
    return list(out)


# --------------------------------------------------------------------------
# Omnibus + pairwise
# --------------------------------------------------------------------------
def omnibus(groups: dict[str, np.ndarray], test: str = "auto"
            ) -> tuple[str, float, float]:
    """Global test across >2 groups. Returns (name, statistic, p).

    A test chosen by name brings its own global test - "ANOVA + Tukey" an
    ANOVA, "Kruskal-Wallis + Dunn" a Kruskal-Wallis - whatever normality
    says; the recommended one, for independent groups, is Welch's ANOVA.
    """
    data = [np.asarray(v, float)[~np.isnan(np.asarray(v, float))]
            for v in groups.values()]
    data = [d for d in data if d.size > 1]
    if not HAVE_SCIPY or len(data) < 2:
        return ("", float("nan"), float("nan"))
    if test in ("auto", "welch_anova"):
        f, _df1, _df2, p = welch_anova(data)
        return ("ANOVA de Welch", f, p)
    if test == "brown_forsythe":
        f, _df1, _df2, p = brown_forsythe(data)
        return ("ANOVA de Brown-Forsythe", f, p)
    # each test brings its own global test: rank-based tests a
    # Kruskal-Wallis, the others an ANOVA - never chosen on a normality test
    parametric = test not in ("kruskal_dunn", "mannwhitney", "wilcoxon")
    try:
        if parametric:
            res = sps.f_oneway(*data)
            return ("ANOVA à un facteur", float(res.statistic),
                    float(res.pvalue))
        res = sps.kruskal(*data)
        return ("Kruskal-Wallis", float(res.statistic), float(res.pvalue))
    except Exception:
        return ("", float("nan"), float("nan"))


# --------------------------------------------------------------------------
# Means compared without assuming equal variances
# --------------------------------------------------------------------------
def welch_anova(groups: list) -> tuple[float, float, float, float]:
    """Welch's one-way ANOVA (Welch 1951): (F, df1, df2, p).

    Group means weighted by n / s², so that a group measured precisely
    counts more, and the denominator degrees of freedom shrink as the
    variances differ. With two groups F is the square of Welch's t.
    """
    data = [np.asarray(g, float) for g in groups]
    k = len(data)
    n = np.array([g.size for g in data], float)
    means = np.array([g.mean() for g in data])
    variances = np.array([g.var(ddof=1) for g in data])
    if k < 2 or np.any(n < 2) or np.any(variances <= 0):
        return (float("nan"),) * 4
    w = n / variances
    centre = (w * means).sum() / w.sum()
    a = (w * (means - centre) ** 2).sum() / (k - 1)
    spread = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k * k - 1) * spread
    f = a / b
    df2 = (k * k - 1) / (3 * spread)
    return (float(f), float(k - 1), float(df2),
            float(sps.f.sf(f, k - 1, df2)))


def brown_forsythe(groups: list) -> tuple[float, float, float, float]:
    """Brown and Forsythe's one-way ANOVA (1974): (F*, df1, df2, p).

    The sum of squares between groups is that of the ordinary ANOVA; it is
    divided by what it would be on average if the means were equal, each
    group having its own variance. A group measured precisely does not count
    more than another, unlike Welch's. With two groups, both are Welch's t
    squared. Not to be mistaken for the test of variances of the same name.
    """
    data = [np.asarray(g, float) for g in groups]
    k = len(data)
    n = np.array([g.size for g in data], float)
    if k < 2 or np.any(n < 2):
        return (float("nan"),) * 4
    means = np.array([g.mean() for g in data])
    variances = np.array([g.var(ddof=1) for g in data])
    expected = (1 - n / n.sum()) * variances
    if expected.sum() <= 0:
        return (float("nan"),) * 4
    centre = (n * means).sum() / n.sum()
    f = (n * (means - centre) ** 2).sum() / expected.sum()
    share = expected / expected.sum()
    df2 = 1 / (share ** 2 / (n - 1)).sum()
    return (float(f), float(k - 1), float(df2),
            float(sps.f.sf(f, k - 1, df2)))


def _welch_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch's t of two groups and its Satterthwaite degrees of freedom."""
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    return float(t), float(df)


#: Below this, scipy's studentized range is rounding noise: 0 on some
#: processors, 3e-16 on others. It is shown as "<1e-10" on all of them.
RANGE_FLOOR = 1e-10


def _above_noise(p: float) -> float:
    return 0.0 if p < RANGE_FLOOR else float(p)


@lru_cache(maxsize=4096)
def _range_sf(q: float, k: int, df: float) -> float:
    """P(studentized range of k means > q): scipy integrates it, some
    tens of milliseconds a call - cached, a plot re-drawn for a colour
    does not compute it again."""
    return _above_noise(sps.studentized_range.sf(q, k, df))


@lru_cache(maxsize=4096)
def max_modulus_sf(t: float, c: int, df: float) -> float:
    """P(studentized maximum modulus of c comparisons > t), with df degrees
    of freedom: the largest of c independent |Z| over sqrt(chi2_df / df).

    Integrated as such over the chi distribution - not as 1 - its
    probability, which loses every digit of a small p-value.
    """
    from scipy import integrate, special

    if t <= 0:
        return 1.0

    # scalar special functions, not distribution objects: quad calls the
    # integrand a few hundred times, and scipy.stats costs ~50 µs a call
    def tail(z):
        # 1 - (1 - 2 Q(z))^c, exact even when Q(z) is tiny
        return -math.expm1(c * math.log1p(-2 * special.ndtr(-z)))

    if not np.isfinite(df) or df > 1e5:
        return float(tail(t))
    # density of s = chi_df / sqrt(df), on the log scale
    const = (math.log(2.0) * (1 - df / 2) - special.gammaln(df / 2)
             + 0.5 * df * math.log(df))

    def integrand(s):
        if s <= 0:
            return 0.0
        return tail(t * s) * math.exp(const + (df - 1) * math.log(s)
                                      - df * s * s / 2)

    value, _ = integrate.quad(integrand, 0, np.inf, limit=200,
                              epsabs=0.0, epsrel=1e-10)
    return float(min(max(value, 0.0), 1.0))


def games_howell(clean: dict, pairs: list) -> list[Comparison]:
    """Games-Howell: every pair, Welch's t referred to the studentized range
    of all the groups with that pair's degrees of freedom. It holds the
    error rate of the whole family without assuming equal variances."""
    k = len(clean)
    out = []
    for a, b in pairs:
        t, df = _welch_pair(clean[a], clean[b])
        p = _range_sf(round(abs(t) * np.sqrt(2), 12), k, round(df, 9))
        out.append(Comparison(a, b, t, p, p, "Games-Howell", clean[a].size,
                              clean[b].size, cohens_d(clean[a], clean[b])))
    return out


def dunnett_t3(clean: dict, pairs: list) -> list[Comparison]:
    """Dunnett's T3: Welch's t referred to the studentized maximum modulus
    of the number of comparisons actually made - a smaller family than
    every pair when only the control is compared."""
    c = len(pairs)
    out = []
    for a, b in pairs:
        t, df = _welch_pair(clean[a], clean[b])
        p = max_modulus_sf(round(abs(t), 12), c, round(df, 9))
        out.append(Comparison(a, b, t, p, p, "Dunnett T3", clean[a].size,
                              clean[b].size, cohens_d(clean[a], clean[b])))
    return out


def assumption_checks(groups: dict) -> dict:
    """What can be looked at, never what decides: Shapiro-Wilk per group,
    Levene across them, and the smallest group - with few values, not
    finding a departure from normality proves nothing."""
    clean = [np.asarray(g, float)[~np.isnan(np.asarray(g, float))]
             for g in groups.values()]
    clean = [g for g in clean if g.size > 0]
    smallest = min((g.size for g in clean), default=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            levene = float(sps.levene(*[g for g in clean if g.size > 1],
                                      center="median").pvalue)
        except Exception:
            levene = float("nan")
    return {"normality": {str(k): normality_p(v)
                          for k, v in groups.items()},
            "levene": levene, "smallest": int(smallest)}


def _run_pair(a: np.ndarray, b: np.ndarray, test: str):
    """Run one test. Paired tests receive arrays already matched element-wise."""
    if test == "auto":
        test = "welch"
    if test == "student":
        r = sps.ttest_ind(a, b, equal_var=True)
    elif test == "welch":
        r = sps.ttest_ind(a, b, equal_var=False)
    elif test == "paired_t":
        r = sps.ttest_rel(a, b)
    elif test == "wilcoxon":
        r = sps.wilcoxon(a, b)
    elif test in ("mannwhitney", "kruskal_dunn"):
        r = sps.mannwhitneyu(a, b, alternative="two-sided")
        test = "mannwhitney"
    elif test == "anova_tukey":
        r = sps.ttest_ind(a, b, equal_var=True)
        test = "tukey"
    else:
        r = sps.ttest_ind(a, b, equal_var=False)
        test = "welch"
    return TEST_LABELS.get(test, test), float(r.statistic), float(r.pvalue)


def matched(paired: dict, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """Values of two groups aligned on their subject key.

    Only subjects present in both groups with a finite value on both sides are
    kept, so a missing measurement never shifts the pairing.
    """
    left, right = paired.get(a, {}), paired.get(b, {})
    va, vb = [], []
    for subject, value in left.items():
        if subject not in right:
            continue
        x, y = float(value), float(right[subject])
        if np.isfinite(x) and np.isfinite(y):
            va.append(x)
            vb.append(y)
    return np.asarray(va, dtype=float), np.asarray(vb, dtype=float)


def pairwise(groups: dict[str, np.ndarray], test: str = "auto",
             correction: str = "holm", mode: str = "all_pairs",
             control: str = "", pairs: list | None = None,
             paired: dict | None = None,
             posthoc: str = "games_howell") -> list[Comparison]:
    """Every requested pairwise comparison, corrected for multiplicity.

    `pairs` restricts which comparisons are made (used by two-factor plots).
    `paired` maps each group to {subject: value} and is required by the paired
    tests: without it they would compare unrelated observations.
    """
    if not HAVE_SCIPY:
        return []
    test = STATS_TEST.normalise(test)
    mode = STATS_MODE.normalise(mode)
    if test in ("mixed", "nested") or (test in PAIRED_TESTS and not paired):
        return []                    # these models have mixed_pairs()
    clean = {}
    for k, v in groups.items():
        arr = np.asarray(v, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size >= 2:
            clean[k] = arr
    keys = list(clean)
    if len(keys) < 2:
        return []

    if test == "auto":
        # the recommendation is made from the design, before this call;
        # called directly, "auto" compares means without assuming equal
        # variances
        test = "welch" if len(keys) == 2 else "welch_anova"

    if pairs is not None:
        pairs = [(a, b) for a, b in pairs if a in clean and b in clean]
    elif mode == "vs_control" and control in clean:
        pairs = [(control, k) for k in keys if k != control]
    else:
        pairs = list(itertools.combinations(keys, 2))

    # Dunnett compares every group with one control and controls the
    # family-wise error rate itself, which is why it beats "all pairs then
    # Bonferroni" when the control is the only comparison of interest.
    if test == "dunnett":
        if control not in clean:
            return []
        others = [k for k in keys if k != control]
        if not others:
            return []
        try:
            # SciPy integrates the multivariate t by Monte Carlo, so the
            # p-values wobble from one call to the next. A fixed seed keeps
            # the same data giving the same stars on every render.
            res = sps.dunnett(*[clean[k] for k in others],
                              control=clean[control],
                              random_state=np.random.default_rng(12345))
        except Exception:
            return []
        out = []
        for name, stat, p in zip(others, np.atleast_1d(res.statistic),
                                 np.atleast_1d(res.pvalue)):
            out.append(Comparison(control, name, float(stat), float(p),
                                  float(p), "Dunnett", clean[control].size,
                                  clean[name].size,
                                  cohens_d(clean[control], clean[name])))
        return out

    if test in ("welch_anova", "brown_forsythe"):
        # all pairs: Games-Howell; against the control, Dunnett's T3, whose
        # family is the comparisons made
        against_control = mode == "vs_control" and control in clean
        if posthoc == "dunnett_t3" or against_control:
            return dunnett_t3(clean, pairs)
        return games_howell(clean, pairs)

    if test == "kruskal_dunn":
        out = dunn(clean, pairs)
        for comp, adjusted in zip(out, adjust([c.p for c in out],
                                              correction)):
            comp.p_adj = adjusted
        return out

    # Tukey HSD handles its own family-wise error rate
    if test == "anova_tukey" and len(keys) > 2:
        try:
            res = sps.tukey_hsd(*[clean[k] for k in keys])
            out = []
            for a, b in pairs:
                i, j = keys.index(a), keys.index(b)
                p = _above_noise(res.pvalue[i, j])
                out.append(Comparison(a, b, float(res.statistic[i, j]), p, p,
                                      "Tukey HSD", clean[a].size, clean[b].size,
                                      cohens_d(clean[a], clean[b])))
            return out
        except Exception:
            pass

    if test == "friedman":
        out = dunn_paired(paired, pairs)
        for comp, adjusted in zip(out, adjust([c.p for c in out],
                                              correction)):
            comp.p_adj = adjusted
        return out

    if test == "rm_anova":
        test = "paired_t"        # the omnibus is elsewhere; pairs are paired t

    raw = []
    for a, b in pairs:
        if test in PAIRED_TESTS:
            va, vb = matched(paired, a, b)
            if va.size < 2:          # no usable subject measured on both sides
                continue
        else:
            va, vb = clean[a], clean[b]
        try:
            name, stat, p = _run_pair(va, vb, test)
        except Exception:
            continue
        raw.append(Comparison(a, b, stat, p, p, name, va.size, vb.size,
                              cohens_d(va, vb)))
    adjusted = adjust([c.p for c in raw], correction)
    for c, pa in zip(raw, adjusted):
        c.p_adj = pa
    return raw


def dunn(groups: dict[str, np.ndarray], pairs: list) -> list[Comparison]:
    """Dunn's test: pairs compared on the mean ranks of the pooled data.

    The follow-up of a Kruskal-Wallis test. Every value is ranked once,
    across all the groups - not pair by pair as Mann-Whitney would - and
    the difference of two mean ranks is a z with a correction for ties.
    Raw p-values: the caller corrects them for multiplicity.
    """
    keys = list(groups)
    values = np.concatenate([groups[k] for k in keys])
    ranks = sps.rankdata(values)
    n_total = values.size
    _, ties = np.unique(values, return_counts=True)
    tie_term = float(np.sum(ties ** 3 - ties)) / (12.0 * (n_total - 1))
    spread = n_total * (n_total + 1) / 12.0 - tie_term
    mean_rank, size, start = {}, {}, 0
    for k in keys:
        size[k] = groups[k].size
        mean_rank[k] = float(ranks[start:start + size[k]].mean())
        start += size[k]
    out = []
    for a, b in pairs:
        se = np.sqrt(spread * (1.0 / size[a] + 1.0 / size[b]))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
        p = float(2 * sps.norm.sf(abs(z)))
        out.append(Comparison(a, b, float(z), p, p, "Dunn", size[a], size[b],
                              cohens_d(groups[a], groups[b])))
    return out


def friedman(paired: dict) -> dict:
    """Friedman's test on the subjects measured in every condition."""
    _conditions, _subjects, grid = complete_cases(paired)
    return ranks.friedman(grid)


def dunn_paired(paired: dict, pairs: list) -> list[Comparison]:
    """Dunn's test after Friedman's: the values are ranked within each
    subject, and the difference of two mean ranks is a z whose variance
    allows for ties. Raw p-values: the caller corrects them.
    """
    conditions, _subjects, grid = complete_cases(paired)
    found = ranks.friedman(grid)
    if not found["mean_ranks"]:
        return []
    mean = dict(zip(conditions, found["mean_ranks"]))
    column = {c: grid[:, i] for i, c in enumerate(conditions)}
    n, variance = found["n"], found["variance"]
    out = []
    for a, b in pairs:
        if a not in mean or b not in mean:
            continue
        z = (mean[a] - mean[b]) / np.sqrt(variance) if variance > 0 else 0.0
        p = float(2 * sps.norm.sf(abs(z)))
        out.append(Comparison(a, b, float(z), p, p, "Dunn", n, n,
                              cohens_d(column[a], column[b])))
    return out


def mixed_pairs(result: dict, named: dict, groups: dict, pairs: list,
                correction: str, test: str = "mixed") -> list[Comparison]:
    """Pairs of conditions after a mixed model, from the model itself.

    `named` maps the label of a group to the condition of the model. Every
    subject weighs in every comparison, so that one measured only once still
    counts; the degrees of freedom are those of each difference.
    """
    out = []
    for a, b in pairs:
        if named.get(a) not in result["names"] \
                or named.get(b) not in result["names"]:
            continue
        found = mixed.compare(result, named[a], named[b])
        if not np.isfinite(found["p"]):
            continue
        out.append(Comparison(
            a, b, found["t"], found["p"], found["p"], TEST_LABELS[test],
            groups[a].size, groups[b].size, cohens_d(groups[a], groups[b]),
            found["estimate"], found["ddf"]))
    for comp, adjusted in zip(out, adjust([c.p for c in out], correction)):
        comp.p_adj = adjusted
    return out


def _effect_coding(levels: list[str], observed: list[str]) -> np.ndarray:
    """Sum-to-zero contrasts: k-1 columns for k levels."""
    last = levels[-1]
    cols = []
    for lev in levels[:-1]:
        cols.append([1.0 if o == lev else (-1.0 if o == last else 0.0)
                     for o in observed])
    return np.asarray(cols, dtype=float).T if cols else np.zeros((len(observed),
                                                                  0))


def two_way_anova(cells: dict, factor_a: str = "Facteur A",
                  factor_b: str = "Facteur B") -> tuple[list[dict], str]:
    """Two-way ANOVA with interaction on cells keyed by (level_a, level_b).

    Sums of squares are type III: each effect is measured by how much residual
    variance it removes from the full model, which is what an unbalanced design
    needs. Returns (table, message); the table is empty when it cannot be run.
    """
    if not HAVE_SCIPY:
        return [], tr("SciPy est requis.")
    levels_a, levels_b = [], []
    for key in cells:
        a, b = str(key[0]), str(key[1])
        if a not in levels_a:
            levels_a.append(a)
        if b not in levels_b:
            levels_b.append(b)
    if len(levels_a) < 2 or len(levels_b) < 2:
        return [], tr("Deux niveaux au minimum sont nécessaires par facteur.")

    y, obs_a, obs_b = [], [], []
    filled = set()
    for key, values in cells.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            filled.add((str(key[0]), str(key[1])))
        for v in arr:
            y.append(v)
            obs_a.append(str(key[0]))
            obs_b.append(str(key[1]))
    # a type III effect compares means of every combination: with one
    # missing, the sums of squares would answer another question
    empty = [f"{a} / {b}" for a in levels_a for b in levels_b
             if (a, b) not in filled]
    if empty:
        return [], tr("ANOVA à deux facteurs impossible : aucune donnée pour "
                      "{names}.").format(names=", ".join(empty))
    y = np.asarray(y, dtype=float)

    ca = _effect_coding(levels_a, obs_a)
    cb = _effect_coding(levels_b, obs_b)
    cab = np.column_stack([ca[:, i] * cb[:, j]
                           for i in range(ca.shape[1])
                           for j in range(cb.shape[1])]) if ca.size and cb.size \
        else np.zeros((y.size, 0))
    ones = np.ones((y.size, 1))

    blocks = {factor_a: ca, factor_b: cb,
              f"{factor_a} x {factor_b}": cab}
    full = np.column_stack([ones, ca, cb, cab])
    df_error = y.size - np.linalg.matrix_rank(full)
    if df_error < 1:
        return [], tr("Pas assez d'observations pour estimer le modèle.")

    def rss(matrix: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        resid = y - matrix @ beta
        return float(resid @ resid)

    rss_full = rss(full)
    mse = rss_full / df_error
    rows = []
    for name, block in blocks.items():
        if block.shape[1] == 0:
            continue
        others = [ones] + [b for key, b in blocks.items()
                           if key != name and b.shape[1]]
        ss = rss(np.column_stack(others)) - rss_full
        ss = max(ss, 0.0)
        df = block.shape[1]
        f = (ss / df) / mse if mse > 0 else float("nan")
        p = float(sps.f.sf(f, df, df_error)) if np.isfinite(f) else float("nan")
        rows.append({"Source": name, "SS": ss, "ddl": df, "MS": ss / df,
                     "F": f, "p": p,
                     "eta2 partiel": ss / (ss + rss_full) if ss + rss_full
                     else float("nan")})
    rows.append({"Source": "Résidus", "SS": rss_full, "ddl": df_error,
                 "MS": mse, "F": float("nan"), "p": float("nan"),
                 "eta2 partiel": float("nan")})
    return rows, ""


def complete_cases(paired: dict) -> tuple[list[str], list[str], np.ndarray]:
    """Subjects measured in every condition, as a subjects x conditions grid.

    A within-subject design has nothing to say about a subject seen in only
    half the conditions, and averaging over the ones it did attend would
    silently turn it into a between-subject comparison.
    """
    conditions = list(paired)
    if len(conditions) < 2:
        return conditions, [], np.zeros((0, 0))
    subjects = [s for s in paired[conditions[0]]
                if all(s in paired[c] for c in conditions)]
    kept, rows = [], []
    for subject in subjects:
        values = [float(paired[c][subject]) for c in conditions]
        if all(np.isfinite(v) for v in values):
            kept.append(str(subject))
            rows.append(values)
    grid = np.asarray(rows, dtype=float) if rows else np.zeros((0,
                                                                len(conditions)))
    return conditions, kept, grid


def greenhouse_geisser(grid: np.ndarray) -> float:
    """Sphericity correction factor, in [1/(k-1), 1].

    A repeated-measures ANOVA assumes every pair of conditions differs with
    the same variance. When that fails, the F test is too generous; epsilon
    shrinks the degrees of freedom by how far the data depart from it.
    """
    n, k = grid.shape
    if k < 3 or n < 2:
        return 1.0                      # with two conditions there is nothing
    cov = np.cov(grid, rowvar=False)     # k x k
    mean_all = float(cov.mean())
    mean_diag = float(np.mean(np.diag(cov)))
    row_means = cov.mean(axis=1)
    numerator = (k ** 2) * (mean_diag - mean_all) ** 2
    denominator = (k - 1) * (float(np.sum(cov ** 2))
                             - 2 * k * float(np.sum(row_means ** 2))
                             + (k ** 2) * mean_all ** 2)
    if denominator <= 0:
        return 1.0
    return float(min(1.0, max(1.0 / (k - 1), numerator / denominator)))


def repeated_measures_anova(paired: dict) -> tuple[list[dict], str]:
    """One-way ANOVA for a within-subject design.

    Each subject is its own control, so the variability between subjects is
    taken out of the error term instead of hiding the effect. Returns
    (table, message); the table is empty when the design cannot support it.
    """
    if not HAVE_SCIPY:
        return [], tr("SciPy est requis.")
    conditions, subjects, grid = complete_cases(paired)
    if len(conditions) < 2:
        return [], tr("Deux conditions au minimum sont nécessaires.")
    n, k = grid.shape
    if n < 2:
        return [], (tr("Aucun sujet mesuré dans toutes les conditions : "
                    "une ANOVA à mesures répétées est impossible."))

    grand = float(grid.mean())
    ss_cond = n * float(np.sum((grid.mean(axis=0) - grand) ** 2))
    ss_subj = k * float(np.sum((grid.mean(axis=1) - grand) ** 2))
    ss_total = float(np.sum((grid - grand) ** 2))
    ss_error = max(ss_total - ss_cond - ss_subj, 0.0)
    df_cond, df_subj = k - 1, n - 1
    df_error = df_cond * df_subj
    if df_error < 1 or ss_error <= 0:
        return [], tr("Pas assez de sujets pour estimer l'erreur.")

    ms_cond, ms_error = ss_cond / df_cond, ss_error / df_error
    f = ms_cond / ms_error
    p = float(sps.f.sf(f, df_cond, df_error))
    epsilon = greenhouse_geisser(grid)
    p_gg = float(sps.f.sf(f, df_cond * epsilon, df_error * epsilon))

    rows = [
        {"Source": "Conditions", "SS": ss_cond, "ddl": df_cond, "MS": ms_cond,
         "F": f, "p": p, "eta2 partiel": ss_cond / (ss_cond + ss_error)},
        {"Source": "Sujets", "SS": ss_subj, "ddl": df_subj,
         "MS": ss_subj / df_subj, "F": float("nan"), "p": float("nan"),
         "eta2 partiel": float("nan")},
        {"Source": "Résidus", "SS": ss_error, "ddl": df_error, "MS": ms_error,
         "F": float("nan"), "p": float("nan"), "eta2 partiel": float("nan")},
    ]
    message = tr("{subjects} sujets complets sur {conditions} conditions - "
                 "Greenhouse-Geisser epsilon = {epsilon:.3f}, "
                 "p corrigé = {p}").format(subjects=n, conditions=k,
                                           epsilon=epsilon, p=p_to_text(p_gg))
    return rows, message


# --------------------------------------------------------------------------
# Survival
# --------------------------------------------------------------------------
def _survival_input(times, events):
    """Clean (time, event) pairs, sorted by time. event: 1 seen, 0 censored."""
    t = np.asarray(times, dtype=float)
    if events is None:
        e = np.ones_like(t)
    else:
        e = np.asarray(events, dtype=float)
        if e.size != t.size:
            e = np.ones_like(t)
    ok = np.isfinite(t) & np.isfinite(e) & (t >= 0)
    t, e = t[ok], e[ok]
    order = np.argsort(t, kind="stable")
    return t[order], (e[order] > 0).astype(int)


def kaplan_meier(times, events=None, alpha: float = 0.05) -> dict:
    """Survival curve for right-censored data.

    A censored subject - lost to follow-up, or still alive when the study
    ended - is not a survivor and not a death: it leaves the population at
    risk without an event, which is exactly what this estimator does with it
    and what a simple proportion cannot.

    The confidence band uses Greenwood's variance on the log(-log) scale, so
    it never escapes [0, 1] near the ends of the curve.
    """
    t, e = _survival_input(times, events)
    out = {"time": [0.0], "survival": [1.0], "lower": [1.0], "upper": [1.0],
           "censored_time": [], "censored_survival": [],
           "n": int(t.size), "events": int(e.sum()),
           "censored": int(t.size - e.sum()), "median": float("nan")}
    if t.size == 0:
        return out

    at_risk = t.size
    surv = 1.0
    cumulative = 0.0           # sum of d / (n (n - d)) for Greenwood
    z = float(sps.norm.ppf(1 - alpha / 2)) if HAVE_SCIPY else 1.959964
    for moment in np.unique(t):
        here = t == moment
        deaths = int(e[here].sum())
        censored_here = int(here.sum() - deaths)
        if deaths:
            surv *= 1.0 - deaths / at_risk
            if at_risk > deaths:
                cumulative += deaths / (at_risk * (at_risk - deaths))
            out["time"].append(float(moment))
            out["survival"].append(float(surv))
            if 0.0 < surv < 1.0 and cumulative > 0:
                spread = z * np.sqrt(cumulative) / abs(np.log(surv))
                out["lower"].append(float(surv ** np.exp(spread)))
                out["upper"].append(float(surv ** np.exp(-spread)))
            else:
                out["lower"].append(float(surv))
                out["upper"].append(float(surv))
        if censored_here:
            out["censored_time"].append(float(moment))
            out["censored_survival"].append(float(surv))
        at_risk -= int(here.sum())
        if at_risk <= 0:
            break

    # Carry the curve to the end of follow-up: after the last event it is
    # flat, and stopping earlier leaves the censoring marks hanging in the
    # air beyond the line they belong to.
    last = float(t[-1])
    if last > out["time"][-1]:
        out["time"].append(last)
        for key in ("survival", "lower", "upper"):
            out[key].append(out[key][-1])

    survival = np.asarray(out["survival"])
    reached = np.nonzero(survival <= 0.5)[0]
    if reached.size:
        out["median"] = float(out["time"][int(reached[0])])
    return out


def logrank(curves: dict) -> tuple[float, float, int]:
    """Mantel-Cox test across k groups: (chi2, p, degrees of freedom).

    At every time where something happens, each group is credited with the
    deaths it would have had if survival were the same everywhere; the test
    asks whether the gap between observed and expected is more than chance.
    """
    if not HAVE_SCIPY:
        return (float("nan"), float("nan"), 0)
    groups = {}
    for name, (times, events) in curves.items():
        t, e = _survival_input(times, events)
        if t.size:
            groups[name] = (t, e)
    k = len(groups)
    if k < 2:
        return (float("nan"), float("nan"), 0)

    moments = np.unique(np.concatenate([t for t, _ in groups.values()]))
    names = list(groups)
    observed = np.zeros(k)
    expected = np.zeros(k)
    variance = np.zeros((k, k))
    for moment in moments:
        at_risk = np.array([float(np.sum(t >= moment))
                            for t, _ in groups.values()])
        deaths = np.array([float(np.sum((t == moment) & (e == 1)))
                           for t, e in groups.values()])
        total_risk = at_risk.sum()
        total_deaths = deaths.sum()
        if total_deaths == 0 or total_risk <= 1:
            continue
        share = at_risk / total_risk
        observed += deaths
        expected += total_deaths * share
        factor = (total_deaths * (total_risk - total_deaths)
                  / (total_risk - 1))
        variance += factor * (np.diag(share) - np.outer(share, share))

    difference = (observed - expected)[:-1]        # one group is redundant
    reduced = variance[:-1, :-1]
    try:
        chi2 = float(difference @ np.linalg.pinv(reduced) @ difference)
    except Exception:
        return (float("nan"), float("nan"), 0)
    df = k - 1
    p = float(sps.chi2.sf(chi2, df)) if np.isfinite(chi2) else float("nan")
    del names
    return (chi2, p, df)


def logrank_pairs(curves: dict, correction: str = "holm") -> list[Comparison]:
    """Log-rank on every pair of groups, corrected for multiplicity."""
    names = list(curves)
    raw = []
    for a, b in itertools.combinations(names, 2):
        chi2, p, _ = logrank({a: curves[a], b: curves[b]})
        if not np.isfinite(p):
            continue
        n_a = len(_survival_input(*curves[a])[0])
        n_b = len(_survival_input(*curves[b])[0])
        raw.append(Comparison(a, b, chi2, p, p, "Log-rank", n_a, n_b))
    for comp, adjusted in zip(raw, adjust([c.p for c in raw], correction)):
        comp.p_adj = adjusted
    return raw


def describe_survival(curves: dict) -> list[dict]:
    """One row per group: numbers at risk, events, censored, median survival."""
    rows = []
    for name, (times, events) in curves.items():
        km = kaplan_meier(times, events)
        rows.append({"Groupe": name, "n": km["n"], "Événements": km["events"],
                     "Censurés": km["censored"],
                     "Survie médiane": km["median"],
                     "Survie finale": km["survival"][-1] if km["survival"]
                     else float("nan")})
    return rows


# --------------------------------------------------------------------------
# Contingency tables
# --------------------------------------------------------------------------
CONTINGENCY_LABELS = {
    "fisher": "Test exact de Fisher",
    "chi2": "Khi² de Pearson",
    "chi2_yates": "Khi² avec correction de Yates",
}


def _trimmed(table) -> np.ndarray:
    """Counts as floats, without the rows and columns that hold nothing.

    An empty row or column has no expected count and would make the
    chi-square divide by zero; it carries no information either.
    """
    table = np.asarray(table, dtype=float)
    table = np.where(np.isfinite(table), table, 0.0)
    return table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]


def contingency(table, test: str = "auto") -> dict:
    """Test of independence between the rows and the columns of a table.

    "auto" follows Prism: Fisher's exact test on a 2 x 2 table, Pearson's
    chi-square on anything larger. Fisher is offered on 2 x 2 tables only;
    asked of a larger one, the chi-square is run and the result says so.
    Returns the test's name, its statistic (NaN for Fisher, which has none),
    degrees of freedom, p, the total and a warning to show, if any.
    """
    counts = _trimmed(table)
    result = {"test": "", "stat": float("nan"), "df": float("nan"),
              "p": float("nan"), "n": int(counts.sum()), "warning": ""}
    if counts.ndim != 2 or min(counts.shape) < 2:
        result["warning"] = tr(
            "Contingence : il faut au moins deux groupes et deux issues "
            "non vides.")
        return result
    if np.any(counts < 0) or np.any(counts != np.round(counts)):
        result["warning"] = tr(
            "Contingence : les effectifs doivent être des nombres entiers "
            "positifs.")
        return result
    two_by_two = counts.shape == (2, 2)
    if test == "auto":
        test = "fisher" if two_by_two else "chi2"
    if test == "fisher" and not two_by_two:
        result["warning"] = tr(
            "Le test exact de Fisher ne s'applique ici qu'à un tableau "
            "2 x 2 : khi² de Pearson utilisé.")
        test = "chi2"
    if test == "chi2_yates" and not two_by_two:
        test = "chi2"                 # Yates only exists for one ddl

    if test == "fisher":
        _odds, p = sps.fisher_exact(counts.astype(int))
        result.update(test=CONTINGENCY_LABELS["fisher"], p=float(p))
        return result

    stat, p, dof, expected = sps.chi2_contingency(
        counts, correction=(test == "chi2_yates"))
    result.update(test=CONTINGENCY_LABELS[test], stat=float(stat),
                  df=int(dof), p=float(p))
    # Cochran's rule: the chi-square is an approximation that fails on
    # small expected counts, which is exactly when Fisher is needed
    if (expected < 1).any() or (expected < 5).mean() > 0.2:
        result["warning"] = result["warning"] or tr(
            "Effectifs attendus faibles : le khi² n'est qu'approximatif ici"
            "{advice}.").format(advice=tr(" ; préférez le test exact de "
                                          "Fisher") if two_by_two else "")
    return result


def contingency_effects(table) -> list[dict]:
    """Effect sizes: odds ratio and relative risk on 2 x 2, Cramér's V always.

    On a 2 x 2 table, the first row is compared with the second for the
    outcome in the first column: an odds ratio of 2 means the odds of that
    outcome are twice as high in the first group. The intervals are Woolf's
    (log odds ratio) and Katz's (log relative risk), the textbook ones; a
    table with an empty cell gets 0.5 added to every cell (Haldane), without
    which neither ratio exists.
    """
    counts = _trimmed(table)
    rows = []
    if counts.ndim != 2 or min(counts.shape) < 2 \
            or np.any(counts < 0) or np.any(counts != np.round(counts)):
        return rows                      # not counts: contingency() says so
    if counts.shape == (2, 2):
        a, b, c, d = counts.ravel()
        # the difference of proportions needs no correction: from raw counts
        difference = a / (a + b) - c / (c + d)
        note = ""
        if 0 in (a, b, c, d):
            a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
            note = "Haldane"
        z = sps.norm.ppf(0.975)
        odds = (a * d) / (b * c)
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        rows.append({"Mesure": "Odds ratio", "Valeur": float(odds),
                     "IC95 bas": float(odds * np.exp(-z * se)),
                     "IC95 haut": float(odds * np.exp(z * se)),
                     "Correction": note})
        risk_1, risk_2 = a / (a + b), c / (c + d)
        ratio = risk_1 / risk_2
        se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
        rows.append({"Mesure": "Risque relatif", "Valeur": float(ratio),
                     "IC95 bas": float(ratio * np.exp(-z * se)),
                     "IC95 haut": float(ratio * np.exp(z * se)),
                     "Correction": note})
        rows.append({"Mesure": "Différence de proportions",
                     "Valeur": float(difference),
                     "IC95 bas": float("nan"), "IC95 haut": float("nan"),
                     "Correction": ""})
    chi2 = sps.chi2_contingency(counts, correction=False)[0]
    v = np.sqrt(chi2 / (counts.sum() * (min(counts.shape) - 1)))
    rows.append({"Mesure": "V de Cramér", "Valeur": float(v),
                 "IC95 bas": float("nan"), "IC95 haut": float("nan"),
                 "Correction": ""})
    return rows


def contingency_pairs(table, labels: list[str], test: str = "auto",
                      correction: str = "holm", mode: str = "all_pairs",
                      control: str = "") -> list[Comparison]:
    """Every pair of groups (rows) tested on its own 2-row sub-table."""
    counts = np.asarray(table, dtype=float)
    if mode == "vs_control" and control in labels:
        pairs = [(control, other) for other in labels if other != control]
    else:
        pairs = list(itertools.combinations(labels, 2))
    raw = []
    for a, b in pairs:
        sub = counts[[labels.index(a), labels.index(b)]]
        result = contingency(sub, test)
        if not np.isfinite(result["p"]):
            continue
        raw.append(Comparison(a, b, result["stat"], result["p"], result["p"],
                              result["test"],
                              int(np.nansum(sub[0])), int(np.nansum(sub[1]))))
    for comp, adjusted in zip(raw, adjust([c.p for c in raw], correction)):
        comp.p_adj = adjusted
    return raw


def describe_contingency(table, labels: list[str],
                         outcomes: list[str]) -> list[dict]:
    """The table itself: counts and shares of each outcome, group by group."""
    counts = np.asarray(table, dtype=float)
    rows = []
    for label, line in zip(labels, counts):
        total = float(np.nansum(line))
        row = {"Groupe": label, "n": int(total)}
        for outcome, count in zip(outcomes, line):
            row[outcome] = int(count) if np.isfinite(count) else count
            row[f"{outcome} (%)"] = (100.0 * count / total if total
                                     else float("nan"))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Agreement between two methods (Bland-Altman)
# --------------------------------------------------------------------------
def bland_altman(a, b, percent: bool = False, z: float = 1.96) -> dict:
    """Bias and limits of agreement of method `a` against method `b`.

    Bland & Altman (Lancet 1986): each subject measured by both methods
    gives a mean and a difference (a - b, or a percentage of the mean); the
    bias is the mean difference and the limits of agreement bias +/- z SD,
    within which 95 % of the differences fall for z = 1.96 (the 1986 paper
    rounded it to 2). Confidence intervals follow their 1999 paper: the
    bias's from its standard error s/sqrt(n), each limit's from
    sqrt(3 s^2 / n), both with Student's t on n - 1 degrees of freedom.
    The p-value tests the bias against zero (a paired t test).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    mean = (a + b) / 2.0
    diff = a - b
    if percent:
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = 100.0 * diff / mean
        usable = np.isfinite(diff)
        mean, diff = mean[usable], diff[usable]
    n = int(diff.size)
    out = {"n": n, "mean": mean, "diff": diff, "bias": float("nan"),
           "sd": float("nan"), "low": float("nan"), "high": float("nan"),
           "bias_ci": (float("nan"),) * 2, "low_ci": (float("nan"),) * 2,
           "high_ci": (float("nan"),) * 2, "p": float("nan"), "z": z}
    if n < 3:
        return out
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    t = float(sps.t.ppf(0.975, n - 1))
    se_bias = sd / np.sqrt(n)
    se_limit = np.sqrt(3.0 * sd ** 2 / n)
    low, high = bias - z * sd, bias + z * sd
    out.update(
        bias=bias, sd=sd, low=low, high=high,
        bias_ci=(bias - t * se_bias, bias + t * se_bias),
        low_ci=(low - t * se_limit, low + t * se_limit),
        high_ci=(high - t * se_limit, high + t * se_limit),
        p=float(sps.ttest_1samp(diff, 0.0).pvalue) if sd > 0 else
        float("nan"))
    return out


def agreement_rows(result: dict) -> list[dict]:
    """The Effects tab's account of a Bland-Altman analysis."""
    rows = [
        {"Mesure": "Biais (moyenne des différences)",
         "Valeur": result["bias"], "IC95 bas": result["bias_ci"][0],
         "IC95 haut": result["bias_ci"][1]},
        {"Mesure": "Écart-type des différences", "Valeur": result["sd"],
         "IC95 bas": float("nan"), "IC95 haut": float("nan")},
        {"Mesure": "Limite d'agrément basse", "Valeur": result["low"],
         "IC95 bas": result["low_ci"][0], "IC95 haut": result["low_ci"][1]},
        {"Mesure": "Limite d'agrément haute", "Valeur": result["high"],
         "IC95 bas": result["high_ci"][0],
         "IC95 haut": result["high_ci"][1]},
        {"Mesure": "p (biais différent de 0)", "Valeur": result["p"],
         "IC95 bas": float("nan"), "IC95 haut": float("nan")},
        {"Mesure": "n", "Valeur": float(result["n"]),
         "IC95 bas": float("nan"), "IC95 haut": float("nan")},
    ]
    return rows


# --------------------------------------------------------------------------
# Outliers
# --------------------------------------------------------------------------
def grubbs(values, alpha: float = 0.05) -> list[dict]:
    """Points Grubbs' test flags, one at a time until none is left.

    The test assumes the rest of the sample is normal and looks for a single
    outlier, so it is applied again after each removal. Flagging is all it
    does: dropping a measurement is a decision for whoever took it.
    """
    arr = np.asarray(values, dtype=float)
    keep = np.arange(arr.size)[np.isfinite(arr)]
    flagged = []
    if not HAVE_SCIPY:
        return flagged
    # Repeating the test on what is left can run away: each removal shrinks
    # the spread and makes the next point look extreme in turn. A tenth of
    # the sample is as far as it goes.
    budget = max(1, int(0.1 * keep.size))
    while keep.size >= 3 and len(flagged) < budget:
        sample = arr[keep]
        sd = float(sample.std(ddof=1))
        if sd <= 0:
            break
        deviations = np.abs(sample - sample.mean())
        worst = int(np.argmax(deviations))
        n = sample.size
        g = float(deviations[worst] / sd)
        critical = float(sps.t.ppf(1 - alpha / (2 * n), n - 2))
        limit = ((n - 1) / np.sqrt(n)
                 * np.sqrt(critical ** 2 / (n - 2 + critical ** 2)))
        if g <= limit:
            break
        denominator = (n - 1) ** 2 - n * g ** 2
        if denominator <= 0:
            p = 0.0
        else:
            t_obs = np.sqrt(n * (n - 2) * g ** 2 / denominator)
            p = float(min(1.0, n * 2 * sps.t.sf(t_obs, n - 2)))
        flagged.append({"index": int(keep[worst]),
                        "value": float(sample[worst]),
                        "G": g, "seuil": float(limit), "p": p})
        keep = np.delete(keep, worst)
    return flagged


def robust_mean(values) -> tuple[float, float]:
    """Centre and robust standard deviation of a sample, outliers or not.

    Motulsky and Brown's robust fit (BMC Bioinformatics 2006) of a constant:
    the scatter is taken as Lorentzian, so that a far point pulls hardly at
    all, on the scale of the RSDR - the 68.27th percentile of the distances
    to the centre, times n / (n - 1) - measured anew at every step.
    """
    x = np.asarray(values, dtype=float)
    centre = float(np.median(x))

    def spread(at):
        return (float(np.percentile(np.abs(x - at), 68.27))
                * x.size / (x.size - 1))

    for step in range(500):
        scale = spread(centre)
        if scale <= 0:
            break
        weight = 1 / (1 + ((x - centre) / scale) ** 2)
        move = float((weight * x).sum() / weight.sum()) - centre
        # the scale changes with the centre: half steps settle what full
        # ones could keep going back and forth
        centre += move if step < 100 else move / 2
        if abs(move) <= 1e-12 * scale:
            break
    return centre, spread(centre)


def far_residuals(residuals, scale: float, parameters: int = 1,
                  q: float = 0.01) -> list[dict]:
    """The residuals ROUT calls outliers, the furthest first: their p-values
    against their scatter, held to Benjamini and Hochberg's thresholds from
    the 70 % closest on. `q` is the share of false alarms accepted."""
    size = np.abs(np.asarray(residuals, dtype=float))
    n = size.size
    if n <= parameters or not scale > 0:
        return []
    order = np.argsort(size, kind="stable")
    t = size[order] / scale
    p = 2 * sps.t.sf(t, n - parameters)
    for i in range(max(int(0.70 * n), 1), n + 1):
        if p[i - 1] < q * (n - (i - 1)) / n:
            return [{"index": int(order[j]), "t": float(t[j]),
                     "p": float(p[j]), "seuil": float(q * (n - j) / n)}
                    for j in range(n - 1, i - 2, -1)]
    return []


def rout(values, q: float = 0.01) -> list[dict]:
    """Points the ROUT method flags: any number of them, together.

    Grubbs' test looks for one outlier, and two of them side by side can
    hide each other. Where two thirds of the values are the same there is no
    scatter to judge by, and nothing is flagged.
    """
    arr = np.asarray(values, dtype=float)
    keep = np.flatnonzero(np.isfinite(arr))
    if not HAVE_SCIPY or keep.size < 3:
        return []
    centre, scale = robust_mean(arr[keep])
    if scale <= 1e-12 * float(np.abs(arr[keep]).max()):
        return []
    return [{**hit, "index": int(keep[hit["index"]]),
             "value": float(arr[keep[hit["index"]]])}
            for hit in far_residuals(arr[keep] - centre, scale, 1, q)]


def outliers(groups: dict, alpha: float = 0.05, method: str = "grubbs",
             q: float = 0.01) -> list[dict]:
    """The outliers of each group, as a table for the Analyses panel."""
    rows = []
    if method == "rout":
        return [{"Groupe": name, "Valeur": hit["value"],
                 "Rang dans le groupe": hit["index"] + 1, "t": hit["t"],
                 "Seuil de p": hit["seuil"], "p": hit["p"]}
                for name, values in groups.items()
                for hit in rout(values, q)]
    for name, values in groups.items():
        for hit in grubbs(values, alpha):
            rows.append({"Groupe": name, "Valeur": hit["value"],
                         "Rang dans le groupe": hit["index"] + 1,
                         "G": hit["G"], "Seuil": hit["seuil"], "p": hit["p"]})
    return rows


def t975(n: int) -> float:
    """Half-width of a 95 % interval of a mean, in SEMs: Student's t on
    n - 1 degrees of freedom - 2.20 for twelve values, not 1.96, which
    holds only for large samples."""
    if HAVE_SCIPY and n > 1:
        return float(sps.t.ppf(0.975, n - 1))
    return 1.96


def describe(groups: dict[str, np.ndarray]) -> list[dict]:
    """Descriptive table used by the Stats panel."""
    rows = []
    for name, v in groups.items():
        arr = np.asarray(v, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            continue
        sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        sem = sd / np.sqrt(arr.size) if arr.size > 1 else 0.0
        rows.append({
            "Groupe": name, "n": int(arr.size), "Moyenne": float(arr.mean()),
            "SD": sd, "SEM": sem, "Médiane": float(np.median(arr)),
            "Q1": float(np.percentile(arr, 25)),
            "Q3": float(np.percentile(arr, 75)),
            "Min": float(arr.min()), "Max": float(arr.max()),
            "IC95 bas": float(arr.mean() - t975(arr.size) * sem),
            "IC95 haut": float(arr.mean() + t975(arr.size) * sem),
            "Normalité (p)": normality_p(arr),
        })
    return rows


#: Test key -> the wording that belongs in a figure legend or a table.
TEST_LABELS = {
    "student": "t de Student", "welch": "t de Welch",
    "paired_t": "t apparié", "mannwhitney": "Mann-Whitney",
    "wilcoxon": "Wilcoxon apparié", "tukey": "Tukey HSD",
    "dunnett": "Dunnett", "rm_anova": "ANOVA à mesures répétées",
    "mixed": "Modèle mixte", "nested": "Modèle imbriqué",
    "welch_anova": "ANOVA de Welch",
    "brown_forsythe": "ANOVA de Brown-Forsythe", "games_howell": "Games-Howell",
    "dunnett_t3": "Dunnett T3",
}


def error_value(arr: np.ndarray, kind: str) -> tuple[float, float]:
    """Lower/upper error magnitudes for a group, given the error type."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (0.0, 0.0)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    sem = sd / np.sqrt(arr.size) if arr.size > 1 else 0.0
    kind = ERROR_TYPE.normalise(kind)
    if kind == "sd":
        return (sd, sd)
    if kind == "sem":
        return (sem, sem)
    if kind == "ci95":
        t = t975(arr.size)
        return (t * sem, t * sem)
    if kind == "minmax":
        return (mean - float(arr.min()), float(arr.max()) - mean)
    return (0.0, 0.0)
