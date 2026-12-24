"""How many subjects, decided before the experiment.

The power is that of the test Plotea recommends for the design, not of a
textbook neighbour: Welch's t, Games-Howell or Dunnett's T3 among several
groups, Fisher's exact test. For normal values of equal spread and groups of
equal size it is computed exactly, up to numerical integration; for large
samples of proportions a classical approximation takes over, and says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy import interpolate, optimize, special
from scipy import stats as sps

from . import stats as st

#: What the experiment compares.
DESIGNS = ("two", "several", "paired", "nested", "shares")
#: What is asked: how many subjects, the power, or the smallest difference.
SEEKS = ("n", "power", "difference")
#: Among several groups: every pair, each with a control, or a global test.
FAMILIES = ("pairs", "control", "global")

#: Beyond, no experiment is described: the difference is out of reach.
MOST = 100_000
#: Subjects per group up to which every outcome of Fisher's test is counted.
COUNTED = 200


@dataclass
class Question:
    """An experiment to come. Sizes are per group (pairs when paired)."""

    design: str = "two"
    seek: str = "n"
    difference: float | None = None
    sd: float | None = None          # of the differences when paired;
    #                                  between subjects when nested
    sd_within: float | None = None   # nested: between measures of a subject
    measures: int = 5                # nested: measures of each subject
    groups: int = 3
    family: str = "pairs"
    share_a: float | None = None     # proportions, 0 to 1
    share_b: float | None = None
    n: int | None = None
    alpha: float = 0.05
    power: float = 0.80
    lost: float = 0.0                # share of subjects expected to be lost


@dataclass
class Answer:
    problem: str = ""                # a key, worded by the window
    n: int = 0
    power: float = float("nan")
    difference: float = float("nan")
    other: float = float("nan")      # proportions: the one below
    total: int = 0
    included: int = 0                # per group, the lost ones added
    counted: bool = True             # False: from the approximation
    curve: list = field(default_factory=list)       # (n, power)


# --------------------------------------------------------------------------
# Critical values
# --------------------------------------------------------------------------
def _tail(kind: str, count: int, t: float, df: float) -> float:
    """The p-value of |t|, among `count` groups or comparisons."""
    if kind == "pairs":
        return st._range_sf(t * math.sqrt(2), count, df)
    return st.max_modulus_sf(t, count, df)


@lru_cache(maxsize=64)
def _table(kind: str, count: int, alpha: float):
    """Critical values by degrees of freedom: log t over 1/df is smooth,
    and a few points of it are enough."""
    inverse = np.linspace(0, 1, 15) ** 1.5
    logs = []
    for x in inverse:
        df = 1 / x if x > 0 else 1e6
        low = sps.t.isf(alpha / 2, df)
        high = 1.01 * sps.t.isf(alpha / (count * (count - 1) if kind ==
                                         "pairs" else 2 * count), df)
        logs.append(math.log(optimize.brentq(
            lambda t, v=df: _tail(kind, count, t, v) - alpha,
            low * 0.99, high, xtol=1e-7)))
    return interpolate.CubicSpline(inverse, logs)


def _critical(df, alpha: float, kind: str = "", count: int = 1):
    """The |t| from which a difference is significant."""
    if not kind or count < 2:
        return sps.t.isf(alpha / 2, df)
    return np.exp(_table(kind, count, alpha)(1 / np.asarray(df, float)))


# --------------------------------------------------------------------------
# Power, by design
# --------------------------------------------------------------------------
def _beyond(t, df: float, shift: float):
    """P(|T| > t), T being a noncentral t."""
    return sps.ncf.sf(np.asarray(t, float) ** 2, 1, df, shift ** 2)


def t_power(shift: float, df: float, alpha: float) -> float:
    """A t test whose statistic is centred on `shift`."""
    return float(_beyond(_critical(df, alpha), df, shift))


#: Where the share of one variance in the two is looked at, by probability.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


def welch_power(effect: float, n: int, alpha: float, kind: str = "",
                count: int = 1) -> float:
    """Welch's t between two groups of n, `effect` in standard deviations.

    With equal sizes its statistic is Student's; only its degrees of freedom
    move, with the share u of one sample variance in their sum - and u, a
    beta, is independent of the sum. One integral over u is exact.
    """
    share = sps.beta.ppf((_NODES + 1) / 4, (n - 1) / 2, (n - 1) / 2)
    df = np.clip((n - 1) / (share ** 2 + (1 - share) ** 2), n - 1, 2 * n - 2)
    found = _beyond(_critical(df, alpha, kind, count), 2 * n - 2,
                    effect * math.sqrt(n / 2))
    return float(found @ _WEIGHTS / 2)


def anova_power(effect: float, groups: int, n: int, alpha: float) -> float:
    """One-way ANOVA: two groups `effect` apart, the others half-way, which
    is the hardest case to see."""
    d1, d2 = groups - 1, groups * (n - 1)
    return float(sps.ncf.sf(sps.f.isf(alpha, d1, d2), d1, d2,
                            n * effect ** 2 / 2))


@lru_cache(maxsize=512)
def _rejected(n: int, alpha: float) -> np.ndarray:
    """[events in one group, in the other]: is Fisher's p below alpha?"""
    out = np.zeros((n + 1, n + 1), dtype=bool)
    log = special.gammaln(np.arange(2 * n + 2) + 1)
    choose = log[n] - log[:n + 1] - log[n::-1][:n + 1]
    for total in range(2 * n + 1):
        a = np.arange(max(0, total - n), min(n, total) + 1)
        weight = choose[a] + choose[total - a]
        chance = np.exp(weight - special.logsumexp(weight))
        order = np.argsort(chance, kind="stable")
        ranked = chance[order]
        # as likely, up to rounding, counts as well: SciPy's own rule
        upto = np.searchsorted(ranked, ranked * (1 + 1e-10), side="right")
        p = np.empty(len(a))
        p[order] = np.cumsum(ranked)[upto - 1]
        out[a, total - a] = p <= alpha
    return out


def fisher_power(first: float, second: float, n: int, alpha: float) -> float:
    """Fisher's exact test, over every outcome the two groups may have."""
    k = np.arange(n + 1)
    return float(sps.binom.pmf(k, n, first) @ _rejected(n, alpha)
                 @ sps.binom.pmf(k, n, second))


def _fleiss_n(first: float, second: float, alpha: float,
              power: float) -> float:
    """Subjects per group, normal approximation with its continuity
    correction (Casagrande, Pike and Smith; Fleiss)."""
    mean, gap = (first + second) / 2, abs(first - second)
    plain = (sps.norm.isf(alpha / 2) * math.sqrt(2 * mean * (1 - mean))
             + sps.norm.ppf(power) * math.sqrt(
                 first * (1 - first) + second * (1 - second))) ** 2 / gap ** 2
    return plain / 4 * (1 + math.sqrt(1 + 4 / (plain * gap))) ** 2


def _shares_power(first: float, second: float, n: int, alpha: float) -> float:
    if first == second:
        return alpha
    if n <= COUNTED:
        return fisher_power(first, second, n, alpha)
    # the formula of _fleiss_n, solved for the power
    mean, gap = (first + second) / 2, abs(first - second)
    root = max(n - 1 / gap, 0) / math.sqrt(n)
    noise = math.sqrt(first * (1 - first) + second * (1 - second))
    z = root * gap - sps.norm.isf(alpha / 2) * math.sqrt(
        2 * mean * (1 - mean))
    return float(sps.norm.cdf(z / noise)) if noise > 0 else float(z > 0)


def spread(q: Question) -> float:
    """The standard deviation of what is compared: with several measures,
    that of the mean of each subject."""
    if q.design == "nested":
        return math.sqrt(q.sd ** 2 + q.sd_within ** 2 / q.measures)
    return q.sd


def power_at(q: Question, n: int, difference: float | None = None) -> float:
    """The power of this experiment with n subjects per group."""
    if q.design == "shares":
        other = q.share_b if difference is None else difference
        return _shares_power(q.share_a, other, n, q.alpha)
    effect = abs(q.difference if difference is None else difference) \
        / spread(q)
    if q.design == "paired":
        return t_power(effect * math.sqrt(n), n - 1, q.alpha)
    if q.design == "nested":
        return t_power(effect * math.sqrt(n / 2), 2 * n - 2, q.alpha)
    if q.design == "two" or q.groups < 3:
        return welch_power(effect, n, q.alpha)
    if q.family == "global":
        return anova_power(effect, q.groups, n, q.alpha)
    return welch_power(effect, n, q.alpha, q.family, q.groups
                       if q.family == "pairs" else q.groups - 1)


# --------------------------------------------------------------------------
# Answers
# --------------------------------------------------------------------------
def _missing(q: Question) -> str:
    """What the question lacks, or states wrongly: a key, or nothing."""
    def positive(value):
        return value is not None and math.isfinite(value) and value > 0
    if q.design == "shares":
        for share in (q.share_a, *([q.share_b] if q.seek != "difference"
                                   else [])):
            if share is None or not 0 <= share <= 1:
                return "shares"
        if q.seek != "difference" and q.share_a == q.share_b:
            return "same"
    else:
        if not positive(q.sd) and not (q.design == "nested" and q.sd == 0):
            return "sd"
        if q.design == "nested" and not positive(q.sd_within):
            return "within"
        if q.seek != "difference" and (q.difference is None
                                       or not math.isfinite(q.difference)
                                       or q.difference == 0):
            return "difference"
    if q.seek != "n" and (q.n is None or q.n < 2):
        return "n"
    return ""


def _fewest(q: Question) -> int:
    """The fewest subjects reaching the power, or 0 beyond MOST."""
    if q.design == "shares":
        guess = _fleiss_n(q.share_a, q.share_b, q.alpha, q.power)
        if guess > MOST:
            return 0
        if guess > COUNTED:
            return math.ceil(guess)
        # Fisher's power goes up in saw teeth: the answer is the size from
        # which it no longer falls below what is asked
        n = min(math.ceil(guess * 1.15) + 8, COUNTED)
        while n > 2 and power_at(q, n - 1) >= q.power:
            n -= 1
        return n
    if power_at(q, 2) >= q.power:
        return 2
    low, high = 2, 4
    while power_at(q, high) < q.power:
        low, high = high, high * 2
        if low > MOST:
            return 0
    while high - low > 1:
        middle = (low + high) // 2
        if power_at(q, middle) >= q.power:
            high = middle
        else:
            low = middle
    return high


def _smallest(q: Question) -> tuple[float, float]:
    """The smallest difference seen with that power; for proportions, the
    nearest ones above and below the first (nan: none is far enough)."""
    if q.design != "shares":
        high = spread(q)
        while power_at(q, q.n, high) < q.power:
            high *= 2
        return optimize.brentq(
            lambda d: power_at(q, q.n, d) - q.power, high * 1e-6, high,
            xtol=high * 1e-10), float("nan")
    ends = []
    for end in (1.0, 0.0):
        if end == q.share_a or power_at(q, q.n, end) < q.power:
            ends.append(float("nan"))
        else:
            ends.append(optimize.brentq(
                lambda p: power_at(q, q.n, p) - q.power, q.share_a, end,
                xtol=1e-7))
    return ends[0], ends[1]


def _curve(q: Question, n: int) -> list:
    """The power around n, for the eye."""
    top = max(int(n * 2), 8)
    sizes = np.unique(np.linspace(2, top, 28).round().astype(int))
    return [(int(size), power_at(q, int(size))) for size in sizes]


def arms(q: Question) -> int:
    return 1 if q.design == "paired" else (
        max(q.groups, 2) if q.design == "several" else 2)


def answer(q: Question) -> Answer:
    """What is asked, or why there is no answer."""
    problem = _missing(q)
    if problem:
        return Answer(problem)
    found = Answer(difference=q.difference if q.difference is not None
                   else float("nan"))
    if q.seek == "n":
        found.n = _fewest(q)
        if not found.n:
            return Answer("many")
    else:
        found.n = int(q.n)
        if found.n > MOST:
            return Answer("many")
    if q.seek == "difference":
        found.difference, found.other = _smallest(q)
        if q.design == "shares" and math.isnan(found.difference) \
                and math.isnan(found.other):
            return Answer("few", n=found.n)
        found.power = q.power
        shown = found.other if math.isnan(found.difference) \
            else found.difference
        q = replace(q, share_b=shown) if q.design == "shares" \
            else replace(q, difference=shown)
    else:
        found.power = power_at(q, found.n)
    found.total = found.n * arms(q)
    found.included = math.ceil(round(found.n / (1 - q.lost), 9))
    found.counted = q.design != "shares" or found.n <= COUNTED
    found.curve = _curve(q, found.n)
    return found


def test_name(q: Question) -> str:
    """The test whose power this is, as Plotea names it."""
    if q.design == "shares":
        return "Test exact de Fisher"
    if q.design == "several" and q.groups > 2:
        return {"pairs": "Games-Howell", "control": "Dunnett T3",
                "global": "ANOVA"}[q.family]
    return {"paired": "t apparié", "nested": "Modèle imbriqué"}.get(
        q.design, "t de Welch")


@dataclass
class Pilot:
    """What a plot already measured can say of an experiment to come: how
    much subjects vary, never the difference to look for."""

    design: str
    sd: float
    df: float                        # how well it is known
    sd_within: float | None = None
    measures: int = 0
    groups: int = 2


def pilot(info, spec, df) -> Pilot | None:
    """The spread of the plot on screen, or None where it has none."""
    from . import plotting

    if info is None or spec is None or spec.uses_summary:
        return None
    if info.nesting:
        between, within = (row["SD"] for row in info.anova[1:3])
        count = info.nesting["subjects"]
        return Pilot("nested", between, count - len(info.nested), within,
                     max(round(info.nesting["observations"] / count), 1),
                     len(info.nested))
    paired = plotting.extract_paired(df, spec) \
        if spec.design == "paired" or spec.plot_type == "paired" else None
    if paired:
        if len(paired) != 2:
            return None
        first, second = st.matched(paired, *paired)
        gaps = np.asarray(second) - np.asarray(first)
        if gaps.size < 2 or not np.std(gaps) > 0:
            return None
        return Pilot("paired", float(np.std(gaps, ddof=1)), gaps.size - 1)
    if spec.plot_type not in ("bar", "box", "violin"):
        return None
    groups = [np.asarray(v, float) for v in info.stat_groups.values()]
    groups = [v[np.isfinite(v)] for v in groups]
    groups = [v for v in groups if v.size > 1]
    free = sum(v.size - 1 for v in groups)
    if len(groups) < 2:
        return None
    sd = math.sqrt(sum(float(np.sum((v - v.mean()) ** 2))
                       for v in groups) / free)
    return Pilot("two" if len(groups) == 2 else "several", sd, free,
                 groups=len(groups)) if sd > 0 else None


def upper_sd(sd: float, df: float, confidence: float = 0.8) -> float:
    """A standard deviation the true one is unlikely to exceed: measured on
    a few subjects, it is too small one time in two (Browne, 1995)."""
    return sd * math.sqrt(df / sps.chi2.ppf(1 - confidence, df))
