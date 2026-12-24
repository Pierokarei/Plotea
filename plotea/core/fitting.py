"""Curve fitting: linear, polynomial and the usual non-linear biology models.

Each model exposes a callable, parameter names, an initial-guess heuristic and
a pretty equation. Fits return R2, parameter standard errors and an optional
95 % confidence band computed by the delta method.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..i18n import tr
from .enums import FIT_MODEL, FIT_WEIGHT

try:
    from scipy import stats as sps
    from scipy.optimize import curve_fit
    HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    HAVE_SCIPY = False


# --------------------------------------------------------------------------
# Model definitions
# --------------------------------------------------------------------------
def _lin(x, a, b):
    return a * x + b


def _poly2(x, a, b, c):
    return a * x ** 2 + b * x + c


def _poly3(x, a, b, c, d):
    return a * x ** 3 + b * x ** 2 + c * x + d


def _exp_growth(x, a, k, c):
    return a * np.exp(np.clip(k * x, -700, 700)) + c


def _exp_decay(x, a, k, plateau):
    return (a - plateau) * np.exp(-np.clip(k * x, -700, 700)) + plateau


def _log(x, a, b):
    return a * np.log(x) + b


def _power(x, a, b):
    return a * np.power(x, b)


def _mm(x, vmax, km):
    return vmax * x / (km + x)


def _hill4(x, bottom, top, ec50, hill):
    """4-parameter logistic on a linear X (concentration)."""
    return _hill4_log(np.log10(np.clip(x, 1e-300, None)), bottom, top,
                      np.log10(np.clip(ec50, 1e-300, None)), hill)


def _hill4_log(x, bottom, top, logec50, hill):
    """4PL on log10(concentration) X, the dose-response classic."""
    exponent = np.clip((logec50 - x) * hill, -300, 300)
    return bottom + (top - bottom) / (1.0 + 10 ** exponent)


def _hill5_log(x, bottom, top, logec50, hill, s):
    """Asymmetric logistic (Richards) on log10(concentration), written as
    Prism does: logEC50 stays the X of the half-way response, whatever S."""
    s = np.clip(s, 1e-6, None)
    log_xb = logec50 + np.log10(np.expm1(np.log(2.0) / s)) / hill \
        if hill else logec50
    exponent = np.clip((log_xb - x) * hill, -300, 300)
    # (1 + 10^e)^-s through its logarithm: 10^300 to a power overflows
    return bottom + (top - bottom) * np.exp(
        -s * np.logaddexp(0.0, exponent * np.log(10.0)))


def _hill5(x, bottom, top, ec50, hill, s):
    """The same on a linear X (concentration)."""
    return _hill5_log(np.log10(np.clip(x, 1e-300, None)), bottom, top,
                      np.log10(np.clip(ec50, 1e-300, None)), hill, s)


def _gauss(x, amp, mu, sigma, offset):
    sigma = np.clip(np.abs(sigma), 1e-150, None)
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + offset


def _sigmoid(x, top, x0, k):
    return top / (1.0 + np.exp(-np.clip(k * (x - x0), -700, 700)))


def _swap_plateaus(popt) -> tuple[list, list]:
    """A 4PL has two writings: exchange the plateaus and turn the slope over,
    the curve is the same to the last digit. "Bas" must be the lower one."""
    if popt[0] <= popt[1]:
        return [0, 1, 2, 3], [1, 1, 1, 1]
    return [1, 0, 2, 3], [1, 1, 1, -1]


def _positive_width(popt) -> tuple[list, list]:
    """A Gaussian is the same with -sigma: a width is positive."""
    return [0, 1, 2, 3], [1, 1, -1 if popt[2] < 0 else 1, 1]


@dataclass
class Model:
    key: str
    label: str
    func: object
    params: list[str]
    guess: object
    equation: str
    bounds: tuple = field(default=(-np.inf, np.inf))
    # some curves have two sets of parameters: from the one the optimiser
    # happened to reach, the order and the signs of the one the names mean
    writing: object = None
    #: "Bas" and "Haut" are plateaus: the first may not pass the second
    ordered: bool = False
    # several starting points, for the curves one guess does not find
    starts: object = None
    #: what each parameter is measured in: (power of the X unit, of the Y
    #: unit). An EC50 is an X (1, 0), a plateau a Y (0, 1), a rate 1/X.
    units: tuple = ()
    #: a logarithm, or a power that may be negative, has no value at X <= 0
    positive_x: bool = False

    @property
    def bounded(self) -> bool:
        return bool(np.any(np.isfinite(self.bounds[0]))
                    or np.any(np.isfinite(self.bounds[1])))

    def sizes(self, x_unit: float, y_unit: float) -> np.ndarray:
        """One of each parameter's units, in the units of the table."""
        return np.array([x_unit ** i * y_unit ** j for i, j in self.units])

    def named(self, popt, pcov=None):
        """The parameters, and their covariance, as their names mean them."""
        popt = np.asarray(popt, dtype=float)
        if self.writing is None:
            return popt, pcov
        order, signs = self.writing(popt)
        signs = np.array(signs, dtype=float)
        if pcov is not None:
            pcov = np.asarray(pcov)[np.ix_(order, order)]
            pcov = pcov * np.outer(signs, signs)
        return popt[order] * signs, pcov


def _g_lin(x, y):
    a = (y[-1] - y[0]) / (x[-1] - x[0]) if x[-1] != x[0] else 1.0
    return [a, float(np.mean(y) - a * np.mean(x))]


def _rates(x) -> np.ndarray:
    """The rates worth trying on these X: from a curve hardly bent over the
    whole range to one that is over by the second point."""
    steps = np.diff(np.unique(x))
    if not steps.size:
        return np.array([])
    slow, fast = 0.05 / np.ptp(x), 10.0 / steps.min()
    count = min(int(8 * np.log10(fast / slow)) + 2, 80)
    rates = np.geomspace(slow, fast, count)
    return np.concatenate([rates, -rates])


def _best_shape(y, shapes) -> tuple:
    """(what gave it, its coefficients) of the shape that, stretched and
    moved, comes nearest to the points. `shapes` yields (key, columns)."""
    best = (np.inf, None, None)
    for key, columns in shapes:
        matrix = np.column_stack(columns)
        found = np.linalg.lstsq(matrix, y, rcond=None)[0]
        cost = float(np.sum((y - matrix @ found) ** 2))
        if cost < best[0]:
            best = (cost, key, found)
    return best[1], best[2]


def _exponential(x, y):
    """(amplitude at X = 0, rate, plateau) of the A·e^(-rate·x) + plateau
    nearest to the points, or None."""
    def shapes():
        for rate in _rates(x):           # 1 at the end where it is highest
            origin = x.min() if rate > 0 else x.max()
            yield (rate, origin), (np.exp(-rate * (x - origin)),
                                   np.ones_like(x))
    key, found = _best_shape(y, shapes())
    if key is None:
        return None
    rate, origin = key
    return found[0] * np.exp(np.clip(rate * origin, -600, 600)), rate, \
        found[1]


def _starts_growth(x, y, sigma):
    found, starts = _exponential(x, y), [MODELS["exp_growth"].guess(x, y)]
    if found:
        starts.append([found[0], -found[1], found[2]])
    return starts


def _starts_decay(x, y, sigma):
    found, starts = _exponential(x, y), [MODELS["exp_decay"].guess(x, y)]
    if found:
        starts.append([found[0] + found[2], found[1], found[2]])
    return starts


def _starts_sigmoid(x, y, sigma):
    def shapes():
        for middle in np.unique(np.quantile(x, np.linspace(0, 1, 13))):
            for rate in _rates(x):
                yield (middle, rate), (_sigmoid(x, 1.0, middle, rate),)
    key, found = _best_shape(y, shapes())
    starts = [MODELS["sigmoid"].guess(x, y)]
    return starts + ([[found[0], *key]] if key else [])


def _starts_gaussian(x, y, sigma):
    """A peak or a hollow, wide or narrow."""
    wide = float(np.std(x) or 1.0)
    reach = float(np.ptp(y) or 1.0)
    return [[sign * reach, float(x[at]), width, float(base)]
            for width in (wide, wide / 5)
            for sign, at, base in ((1, np.argmax(y), np.min(y)),
                                   (-1, np.argmin(y), np.max(y)))]


#: Asymmetries searched. Beyond, the curve no longer changes: S and the
#: slope trade against each other, and any value would do.
S_LOW, S_HIGH = 0.05, 20.0


def _starts4(linear: bool):
    """The usual guess, then the half-way dose and the slope that come
    nearest to the points: a guess at the median dose may wander off to an
    EC50 below zero, which no dose is."""
    key = "hill4" if linear else "hill4_log"

    def starts(x, y, sigma):
        logs = np.log10(np.clip(x, 1e-300, None)) if linear else x
        doses = logs[x > 0] if linear else logs

        def shapes():
            for middle in np.linspace(doses.min(), doses.max(), 15):
                for hill in (-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8):
                    yield (middle, hill), (
                        np.ones_like(y),
                        _hill4_log(logs, 0.0, 1.0, middle, hill))
        found = [MODELS[key].guess(x, y)]
        if doses.size:
            (middle, hill), (base, reach) = _best_shape(y, shapes())
            found.append([base, base + reach,
                          10.0 ** middle if linear else middle, hill])
        return found
    return starts


def _starts5(symmetric: str):
    """An asymmetric curve starts from the symmetric one - S = 1 is that
    very curve, so it cannot fit worse - and from either side of it."""
    def starts(x, y, sigma):
        model = MODELS[symmetric]
        try:
            popt, _ = _best(model, x, y, sigma)
        except Exception:
            popt = np.array(model.guess(x, y), dtype=float)
        popt, _ = model.named(popt)
        found = [[*popt, s] for s in (1.0, 0.3, 3.0, 12.0)]
        rising = np.polyfit(np.argsort(np.argsort(x)), y, 1)[0] >= 0
        guess = model.guess(x, y)
        return found + [[*guess[:3], 1.0 if rising else -1.0, 1.0]]
    return starts


MODELS: dict[str, Model] = {
    "none": Model("none", "Aucun", None, [], None, ""),
    "linear": Model(
        "linear", "Linéaire (y = ax + b)", _lin, ["a", "b"], _g_lin,
        "y = {a:.4g}x + {b:.4g}", units=((-1, 1), (0, 1))),
    "poly2": Model(
        "poly2", "Polynôme degré 2", _poly2, ["a", "b", "c"],
        lambda x, y: [1.0, 1.0, float(np.mean(y))],
        "y = {a:.4g}x2 + {b:.4g}x + {c:.4g}", units=((-2, 1), (-1, 1), (0, 1))),
    "poly3": Model(
        "poly3", "Polynôme degré 3", _poly3, ["a", "b", "c", "d"],
        lambda x, y: [1.0, 1.0, 1.0, float(np.mean(y))],
        "y = {a:.4g}x3 + {b:.4g}x2 + {c:.4g}x + {d:.4g}", units=((-3, 1), (-2, 1), (-1, 1), (0, 1))),
    "exp_growth": Model(
        "exp_growth", "Croissance exponentielle", _exp_growth,
        ["a", "k", "c"],
        lambda x, y: [float(np.ptp(y) or 1.0), 0.1, float(np.min(y))],
        "y = {a:.4g}e^({k:.4g}x) + {c:.4g}", starts=_starts_growth,
        units=((0, 1), (-1, 0), (0, 1))),
    "exp_decay": Model(
        "exp_decay", "Décroissance exponentielle (1 phase)", _exp_decay,
        ["Y0", "k", "Plateau"],
        lambda x, y: [float(np.max(y)), 0.5, float(np.min(y))],
        "y = ({Y0:.4g} - {Plateau:.4g})e^(-{k:.4g}x) + {Plateau:.4g}",
        starts=_starts_decay, units=((0, 1), (-1, 0), (0, 1))),
    "log": Model(
        "log", "Logarithmique (y = a ln x + b)", _log, ["a", "b"],
        lambda x, y: [1.0, float(np.mean(y))],
        "y = {a:.4g} ln(x) + {b:.4g}", units=((0, 1), (0, 1)),
        positive_x=True),
    "power": Model(
        "power", "Puissance (y = a x^b)", _power, ["a", "b"],
        lambda x, y: [float(np.mean(np.abs(y)) or 1.0), 1.0],
        "y = {a:.4g} x^{b:.4g}", units=((0, 1), (0, 0)),
        positive_x=True),
    "michaelis": Model(
        "michaelis", "Michaelis-Menten", _mm, ["Vmax", "Km"],
        lambda x, y: [float(np.max(y)), float(np.median(x) or 1.0)],
        "y = {Vmax:.4g}x / ({Km:.4g} + x)",
        bounds=(0, np.inf), units=((0, 1), (1, 0))),
    "hill4": Model(
        "hill4", "Dose-réponse 4PL (X linéaire)", _hill4,
        ["Bas", "Haut", "EC50", "Hill"],
        lambda x, y: [float(np.min(y)), float(np.max(y)),
                      float(np.median(x[x > 0]) if np.any(x > 0) else 1.0), 1.0],
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) / (1 + (EC50/x)^{Hill:.3g}),"
        " EC50 = {EC50:.4g}", writing=_swap_plateaus, ordered=True,
        starts=_starts4(linear=True),
        units=((0, 1), (0, 1), (1, 0), (0, 0))),
    "hill4_log": Model(
        "hill4_log", "Dose-réponse 4PL (X = log concentration)",
        _hill4_log, ["Bas", "Haut", "logEC50", "Hill"],
        lambda x, y: [float(np.min(y)), float(np.max(y)),
                      float(np.median(x)), 1.0],
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) /"
        " (1 + 10^(({logEC50:.4g} - x) x {Hill:.3g}))",
        writing=_swap_plateaus, ordered=True,
        starts=_starts4(linear=False),
        units=((0, 1), (0, 1), (0, 0), (0, 0))),
    "hill5": Model(
        "hill5", "Dose-réponse 5PL asymétrique (X linéaire)", _hill5,
        ["Bas", "Haut", "EC50", "Hill", "S"], None,
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) /"
        " (1 + (Xb/x)^{Hill:.3g})^{S:.3g}, EC50 = {EC50:.4g}",
        bounds=([-np.inf, -np.inf, 0.0, -np.inf, S_LOW],
                [np.inf, np.inf, np.inf, np.inf, S_HIGH]),
        ordered=True, starts=_starts5("hill4"),
        units=((0, 1), (0, 1), (1, 0), (0, 0), (0, 0))),
    "hill5_log": Model(
        "hill5_log", "Dose-réponse 5PL asymétrique (X = log concentration)",
        _hill5_log, ["Bas", "Haut", "logEC50", "Hill", "S"], None,
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) /"
        " (1 + 10^((logXb - x) x {Hill:.3g}))^{S:.3g},"
        " logEC50 = {logEC50:.4g}",
        bounds=([-np.inf, -np.inf, -np.inf, -np.inf, S_LOW],
                [np.inf, np.inf, np.inf, np.inf, S_HIGH]),
        ordered=True, starts=_starts5("hill4_log"),
        units=((0, 1), (0, 1), (0, 0), (0, 0), (0, 0))),
    "gaussian": Model(
        "gaussian", "Gaussienne", _gauss, ["Amplitude", "Mu", "Sigma",
                                             "Offset"],
        lambda x, y: [float(np.ptp(y) or 1.0), float(x[np.argmax(y)]),
                      float(np.std(x) or 1.0), float(np.min(y))],
        "y = {Amplitude:.4g} exp(-0.5((x-{Mu:.4g})/{Sigma:.4g})^2)"
        " + {Offset:.4g}", writing=_positive_width, starts=_starts_gaussian,
        units=((0, 1), (1, 0), (1, 0), (0, 1))),
    "sigmoid": Model(
        "sigmoid", "Sigmoïde logistique", _sigmoid, ["Top", "x0", "k"],
        lambda x, y: [float(np.max(y)), float(np.median(x)), 1.0],
        "y = {Top:.4g} / (1 + e^(-{k:.4g}(x - {x0:.4g})))",
        starts=_starts_sigmoid, units=((0, 1), (1, 0), (-1, 0))),
}

MODEL_NAMES = list(MODELS)
MODEL_LABELS = {key: model.label for key, model in MODELS.items()}


@dataclass
class FitResult:
    model: str
    params: dict
    stderr: dict
    r2: float
    r2_adj: float
    rmse: float
    n: int
    equation: str
    x_fit: np.ndarray
    y_fit: np.ndarray
    ci_low: np.ndarray | None = None
    ci_high: np.ndarray | None = None
    extra: dict = field(default_factory=dict)
    ok: bool = True
    message: str = ""
    # what reading the curve backwards needs: the parameters in model order,
    # their covariance, the residual degrees of freedom, and the X range of
    # the points fitted - the standards, for a standard curve
    popt: tuple = ()
    pcov: object = None
    dof: int = 0
    x_range: tuple = ()
    #: how the points were weighted; rmse is then on the weighted scale
    weight: str = "none"
    note: str = ""               # a fit that ran, but is to be read with care
    #: the usual size of each parameter, in the units of the table
    sizes: tuple = ()
    #: the parameters the points do not settle
    loose: list = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        lines = [self.equation] if self.equation else []
        lines.append(f"R2 = {self.r2:.4f}   n = {self.n}")
        for k in self.params:
            se = self.stderr.get(k, float("nan"))
            if np.isfinite(se):
                lines.append(f"{tr(k)} = {self.params[k]:.4g} +/- {se:.3g}")
            else:
                lines.append(f"{tr(k)} = {self.params[k]:.4g}")
        return lines


def _jacobian(func, x, popt, sizes, eps=1e-6):
    """How the curve moves with each parameter. The step is a fraction of
    the parameter, or of its usual size when it is next to nothing: a step
    of 1e-6 is small for a plateau of 100, not for an EC50 of 1e-9 mol/L."""
    base = func(x, *popt)
    J = np.zeros((x.size, len(popt)))
    for i, (p, size) in enumerate(zip(popt, sizes)):
        step = eps * max(abs(p), 1e-3 * size)
        up = list(popt)
        up[i] = p + step
        J[:, i] = (func(x, *up) - base) / step
    return J


def _unit(values: np.ndarray) -> float:
    """The power of ten that brings these numbers to the order of 1."""
    top = float(np.max(np.abs(values))) if values.size else 0.0
    return 10.0 ** np.floor(np.log10(top)) if top > 0 else 1.0


def _own_units(model: Model, x, y) -> tuple[float, float]:
    """The units a curve is fitted in, whatever those of the table.

    The optimisers measure steps and stop on thresholds that suppose
    numbers near 1: in seconds rather than hours, or in mol/L rather than
    µmol/L, the same points gave another curve - or none.
    """
    by_x = any(i for i, _ in model.units)
    return (_unit(x) if by_x else 1.0), _unit(y)


def _canonical(x: np.ndarray, y: np.ndarray):
    """The points in one order whatever the table's: by X, then by Y.

    Sorted by X alone, replicates of one X kept the table's order; the
    optimiser, fed the same points in another order, stopped a hair away -
    the 4PL parameters moved at the seventh digit when the rows were
    shuffled. One order, the same fit to the last digit.
    """
    order = np.lexsort((y, x))
    return x[order], y[order]


def model_label(name: str) -> str:
    """The readable name of a model given by key or by label."""
    model = MODELS.get(FIT_MODEL.normalise(name))
    return model.label if model is not None else name


#: 1/Y and 1/Y²: the variance of a point goes as this power of the curve.
POWERS = {"none": 0, "y": 1, "y2": 2}


class _CrossesZero(ValueError):
    """The curve reaches zero, where a weight in 1/Y has no meaning."""


def _optimise(model: Model, x, y, p0, sigma=None, full: bool = False):
    """One least-squares fit from one start: the parameters, and with
    `full` their covariance."""
    if not model.bounded:
        popt, pcov = curve_fit(model.func, x, y, p0=p0, maxfev=20000,
                               sigma=sigma)
    else:
        low, high = (np.asarray(b, dtype=float) for b in model.bounds)
        popt, pcov = curve_fit(model.func, x, y, p0=np.clip(p0, low, high),
                               max_nfev=2000, bounds=model.bounds,
                               sigma=sigma, x_scale="jac", ftol=1e-12,
                               xtol=1e-12, gtol=1e-12)
    return (popt, pcov) if full else popt


def _best(model: Model, x, y, sigma=None, near=None):
    """The best fit for these weights: (parameters, covariance)."""
    if model.starts is None:
        start = model.guess(x, y) if near is None else near
        return _optimise(model, x, y, start, sigma, full=True)
    best = None
    failure = RuntimeError(tr("aucune courbe de ce modèle ne suit ces points"))
    for start in ([near] if near is not None else model.starts(x, y, sigma)):
        try:
            popt, pcov = _optimise(model, x, y, start, sigma, full=True)
        except Exception as exc:
            failure = exc
            continue
        # an asymmetric curve turned over is another curve, whose plateaus
        # would carry the wrong names
        if model.ordered and model.writing is None and popt[0] > popt[1]:
            continue
        if "EC50" in model.params and not popt[2] > 0:
            continue
        r = (y - model.func(x, *popt)) / (1.0 if sigma is None else sigma)
        cost = float(np.sum(r ** 2))
        # the first start wins a tie: a hair of rounding decides nothing
        if np.isfinite(cost) and (best is None
                                  or cost < best[0] * (1 - 1e-9)):
            best = (cost, popt, pcov)
    if best is None:
        raise failure
    return best[1], best[2]


def _solve(model: Model, x, y, weight: str = "none"):
    """Fit, weighted if asked: (parameters, covariance, weights).

    The weights come from the curve, which comes from the weights: the fit
    is repeated, each time with the weights of the curve before, until the
    curve no longer moves (iteratively reweighted least squares). The first
    one has no weights, as in Prism.
    """
    x_unit, y_unit = _own_units(model, x, y)
    popt, pcov = _solve_near_one(model, x / x_unit, y / y_unit, weight)
    sizes = model.sizes(x_unit, y_unit)
    popt, pcov = popt * sizes, pcov * np.outer(sizes, sizes)
    power = POWERS[weight]
    return popt, pcov, (np.abs(model.func(x, *popt)) ** -float(power)
                        if power else np.ones_like(y))


def _solve_near_one(model: Model, x, y, weight: str):
    """The parameters and their covariance, for points of the order of 1."""
    popt, pcov = _best(model, x, y)
    power = POWERS[weight]
    if not power:
        return model.named(popt, pcov)

    def sigma_of(params, floor):
        curve = np.abs(model.func(x, *params))
        return np.clip(curve, floor * curve.max(), None) ** (power / 2)

    # the unweighted curve may cross zero where the weighted one will not
    sigma = sigma_of(popt, 1e-2)
    popt, pcov = _best(model, x, y, sigma)
    for turn in range(200):
        before = model.func(x, *popt)
        sigma = sigma_of(popt, 1e-6)
        popt, pcov = _best(model, x, y, sigma, near=popt)
        after = model.func(x, *popt)
        # rounding may keep a settled curve trembling at the seventh digit
        still = 1e-9 if turn < 20 else 1e-5
        if np.max(np.abs(after - before)) <= still * np.max(np.abs(after)):
            break
    else:
        raise RuntimeError(tr("la pondération ne se stabilise pas"))
    curve = model.func(x, *popt)
    if curve.min() <= 1e-6 * np.abs(curve).max() \
            and curve.max() >= -1e-6 * np.abs(curve).max():
        raise _CrossesZero(tr(
            "la courbe atteint zéro ou change de signe : une pondération "
            "par 1/Y n'a pas de sens"))
    return model.named(popt, pcov)


#: Beyond this many times its value, the error of a parameter says that the
#: points do not determine it.
LOOSE = 10.0


def _undetermined(model: Model, x, y, popt, sizes, w, rmse) -> np.ndarray:
    """Which parameters the points do not settle: their error, worked out on
    the curve itself, is many times their value and their usual size. The
    curve goes from one plateau to the other between two doses, or never
    reaches one, and quite other values draw it as well."""
    scale = np.maximum(np.abs(popt), sizes)
    root = np.sqrt(w)[:, None]
    slopes = root * _jacobian(model.func, x, popt, sizes) * scale
    if not np.isfinite(slopes).all():
        return np.zeros(len(popt), dtype=bool)
    # each on its own footing: an EC50 next to nothing moves the curve so
    # much that the others would pass for rounding errors
    pull = np.maximum(np.linalg.norm(slopes, axis=0), 1e-300)
    _, strength, ways = np.linalg.svd(slopes / pull, full_matrices=False)
    strength = np.maximum(strength, 1e-9)
    # points without any scatter do not settle what does not move the curve
    noise = max(rmse, 1e-6 * float(np.sqrt(np.mean(w * y ** 2))))
    error = noise * np.sqrt(((ways.T / strength) ** 2).sum(axis=1)) / pull
    return error > LOOSE


def fit(x, y, model_name: str, n_points: int = 200,
        extrapolate: bool = False, weight: str = "none"
        ) -> FitResult | None:
    """Fit `model_name` to (x, y). Returns None when the model is 'Aucun'."""
    weight = FIT_WEIGHT.normalise(weight)
    model = MODELS.get(FIT_MODEL.normalise(model_name))
    if model is None or model.func is None:
        return None
    x, y, left_out = _points(x, y, model)
    n_par = len(model.params)
    if x.size <= n_par:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False,
                         message=" ".join(filter(None, (
                             tr("Pas assez de points pour ce modèle."),
                             _said(left_out)))))
    if not HAVE_SCIPY:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False, message=tr("scipy requis."))

    try:
        popt, pcov, w = _solve(model, x, y, weight)
    except Exception as exc:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False,
                         message=tr("Convergence impossible ({error})."
                                    ).format(error=exc))

    if not (np.isfinite(w).all() and w.sum() > 0):
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False,
                         message=tr("Pondération impossible : la courbe "
                                    "touche zéro."))
    sizes = model.sizes(*_own_units(model, x, y))
    resid = y - model.func(x, *popt)
    # weighted, the horizontal line R2 compares with is weighted too
    ss_res = float(np.sum(w * resid ** 2))
    ss_tot = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    dof = max(x.size - n_par, 1)
    r2_adj = 1.0 - (1.0 - r2) * (x.size - 1) / dof if np.isfinite(r2) else r2
    rmse = float(np.sqrt(ss_res / dof))

    perr = np.sqrt(np.abs(np.diag(pcov))) if pcov is not None else \
        np.full(n_par, np.nan)
    params = {k: float(v) for k, v in zip(model.params, popt)}
    stderr = {k: float(v) for k, v in zip(model.params, perr)}

    span = x.max() - x.min()
    pad = 0.08 * span if extrapolate else 0.0
    start = x.min() - pad
    if model.positive_x and start <= 0:
        start = x.min()
    xf = np.linspace(start, x.max() + pad, n_points)
    yf = model.func(xf, *popt)

    ci_low = ci_high = None
    try:
        J = _jacobian(model.func, xf, popt, sizes)
        var = np.einsum("ij,jk,ik->i", J, pcov, J)
        se = np.sqrt(np.clip(var, 0, None))
        tval = float(sps.t.ppf(0.975, dof))
        ci_low, ci_high = yf - tval * se, yf + tval * se
    except Exception:
        pass

    try:
        equation = model.equation.format(**params)
    except Exception:
        equation = model.equation

    extra = {}
    if "logEC50" in params:
        # doses given as they are, not as logarithms, can go past 10^308
        with np.errstate(over="ignore"):
            extra["EC50"] = float(np.power(10.0, params["logEC50"]))
    if "S" in params and params["Hill"]:
        # named in the equation, and not the EC50 unless S = 1
        shift = float(np.log10(np.expm1(np.log(2.0) / params["S"]))
                      / params["Hill"])
        if "logEC50" in params:
            extra["logXb"] = params["logEC50"] + shift
        else:
            extra["Xb"] = params["EC50"] * 10 ** shift
    if model.key == "exp_decay" and params.get("k"):
        extra["Demi-vie"] = float(np.log(2) / params["k"])
    if model.key == "linear" and HAVE_SCIPY:
        if weight == "none":
            lr = sps.linregress(x, y)
            extra["p (pente)"] = float(lr.pvalue)
            extra["r Pearson"] = float(lr.rvalue)
        elif perr[0] > 0:
            extra["p (pente)"] = float(2 * sps.t.sf(abs(popt[0] / perr[0]),
                                                    dof))
    note = _said(left_out)
    adrift = _undetermined(model, x, y, popt, sizes, w, rmse)
    loose = [name for name, lost in zip(model.params, adrift) if lost]
    if loose:
        # the optimiser gives no error at all to what changes nothing
        stderr = {name: float("inf") if name in loose
                  and error <= LOOSE * abs(params[name]) else error
                  for name, error in stderr.items()}
        note = " ".join(filter(None, (note, tr(
            "Ajustement ambigu : ces points ne déterminent pas {names}. "
            "D'autres valeurs donneraient presque la même courbe ; celles "
            "affichées ne sont pas à publier.").format(
                names=", ".join(tr(name) for name in loose)))))
    if "S" in params and not 1.01 * S_LOW < params["S"] < 0.99 * S_HIGH:
        note = tr("Asymétrie S en limite de recherche : ces points ne la "
                  "déterminent pas. Un modèle 4PL suffit sans doute, et les "
                  "erreurs types ci-dessus ne sont pas fiables.")

    return FitResult(model_name, params, stderr, r2, r2_adj, rmse,
                     int(x.size), equation, xf, yf, ci_low, ci_high, extra,
                     popt=tuple(float(v) for v in popt), pcov=pcov, dof=dof,
                     x_range=(float(x.min()), float(x.max())), weight=weight,
                     note=note, sizes=tuple(float(v) for v in sizes),
                     loose=loose)


# --------------------------------------------------------------------------
# Reading a standard curve backwards: the X of an unknown from its Y
# --------------------------------------------------------------------------
@dataclass
class Inverse:
    """The X a fitted curve gives for one Y, within the standards' range.

    `status` is "ok", or why there is no value: "below" / "above" when the
    Y lies beyond the curve over the standards (the X would be below the
    lowest standard or above the highest), "ambiguous" when the curve
    reaches that Y more than once, "none" when there is no curve. Nothing
    is extrapolated: a value outside the standards is not measured.

    `low` and `high` bound the 95 % interval of the concentration: the X
    where the sample's mean Y is within t·sqrt(Var f(x) + s²/m) of the
    curve - the uncertainty of the curve itself, and the scatter of a
    measurement, s² the residual variance of the fit, averaged over the m
    replicates of the sample. For a straight line this is the textbook
    calibration interval (Draper & Smith; ISO 11843-2). They are NaN where
    that band does not meet the Y within the standards - the interval is
    open on that side.

    `budget` says where the uncertainty comes from at X: the standard
    deviation each part gives on the X scale (through the slope of the
    curve) and its share of the variance. Kept for whoever wants to look,
    not shown as a second interval.
    """
    x: float = float("nan")
    low: float = float("nan")
    high: float = float("nan")
    status: str = "none"
    budget: dict = field(default_factory=dict)


def _crossings(xs: np.ndarray, gap: np.ndarray, func) -> list[float]:
    """Where a function sampled on `xs` crosses zero, refined."""
    from scipy.optimize import brentq

    roots = [float(x) for x, g in zip(xs, gap) if g == 0]
    # closer than any two X of the table, in whatever unit they are
    close = 1e-12 * min(float(np.ptp(xs)), 1.0) or 1e-300
    for i in np.nonzero(np.sign(gap[:-1]) * np.sign(gap[1:]) < 0)[0]:
        try:
            roots.append(float(brentq(func, xs[i], xs[i + 1], xtol=close,
                                      rtol=1e-12)))
        except ValueError:
            continue
    return sorted(roots)


def inverse(result: FitResult, y: float, replicates: float = 1,
            grid: int = 2001) -> Inverse:
    """X of the curve at `y`, the mean of `replicates` measurements, with
    the 95 % interval of that X (see Inverse)."""
    if result is None or not result.ok or not result.x_range \
            or not np.isfinite(y):
        return Inverse()
    model = MODELS.get(FIT_MODEL.normalise(result.model))
    if model is None or model.func is None:
        return Inverse()
    lo, hi = result.x_range
    xs = np.linspace(lo, hi, grid)
    if lo > 0 and hi / lo > 20:          # decades of concentration
        xs = np.union1d(xs, np.geomspace(lo, hi, grid))
    popt = result.popt

    def curve(x):
        return model.func(np.asarray(x, dtype=float), *popt)

    fx = curve(xs)
    roots = _crossings(xs, fx - y, lambda x: float(curve(x)) - y)
    if not roots:
        # beyond the end of the standards whose response is nearer
        nearer_low = abs(fx[0] - y) <= abs(fx[-1] - y)
        return Inverse(status="below" if nearer_low else "above")
    if len(roots) > 1 and np.ptp(roots) > 1e-9 * max(abs(lo), abs(hi)):
        return Inverse(status="ambiguous")
    x = roots[0]

    found = Inverse(x=x, status="ok")
    if result.pcov is None or result.dof < 1:
        return found
    t = float(sps.t.ppf(0.975, result.dof))
    # a measurement scatters as the standards did about the curve: the
    # residual variance of the fit, divided over the sample's replicates -
    # and, weighted, in proportion to the height of the curve there
    unit = float(result.rmse) ** 2 / max(float(replicates), 1e-300)
    power = POWERS[result.weight]

    def measured(fx):
        return unit * np.abs(fx) ** power if power else unit

    def curve_var(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        J = _jacobian(model.func, x, popt, result.sizes)
        return np.clip(np.einsum("ij,jk,ik->i", J, result.pcov, J), 0, None)

    def half(x):
        return t * np.sqrt(curve_var(x) + measured(curve(x)))

    step = max(1e-6 * abs(x), 1e-9 * (hi - lo))
    slope = abs(float(curve(x + step) - curve(x - step))) / (2 * step)
    if slope > 0:
        own = float(curve_var(x)[0])
        measure = float(measured(float(curve(x))))
        total = own + measure
        found.budget = {
            "sd_curve": np.sqrt(own) / slope,
            "sd_measurement": np.sqrt(measure) / slope,
            "sd_total": np.sqrt(total) / slope,
            "share_curve": own / total if total else float("nan"),
            "share_measurement": measure / total if total else float("nan"),
            "replicates": float(replicates)}

    width = half(xs)
    bounds = []
    for sign in (1.0, -1.0):
        bounds += _crossings(
            xs, fx + sign * width - y,
            lambda v, s=sign: float(curve(v) + s * half(v)[0]) - y)
    below = [b for b in bounds if b < x]
    above = [b for b in bounds if b > x]
    found.low = max(below) if below else float("nan")
    found.high = min(above) if above else float("nan")
    return found


# --------------------------------------------------------------------------
# Comparing curves: does a parameter differ between the series?
# --------------------------------------------------------------------------
#: fit_compare value asking whether one curve fits every series at once
ONE_CURVE = "all"


@dataclass
class FitComparison:
    """Extra sum-of-squares F test, as Prism runs it.

    The free fit gives every series its own parameters; the constrained one
    makes `shared` common to all of them (or every parameter, for
    ONE_CURVE). If sharing costs more residual error than chance explains,
    the parameter differs between the series.
    """
    shared: str
    model: str
    F: float = float("nan")
    df_num: int = 0
    df_den: int = 0
    p: float = float("nan")
    ss_free: float = float("nan")
    ss_shared: float = float("nan")
    free: dict = field(default_factory=dict)    # series -> {param: value}
    common: dict = field(default_factory=dict)  # shared param -> value
    n: dict = field(default_factory=dict)       # series -> points
    ok: bool = False
    message: str = ""

    @property
    def differs(self) -> bool:
        return self.ok and self.p < 0.05


def _points(x, y, model: Model):
    """The points this model can be fitted to, and how many it cannot: X at
    zero or below, where a logarithm has no value. Replaced by 1e-12, they
    used to bend the whole curve without a word."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    measured = int(keep.sum())
    if model.positive_x:
        keep &= x > 0
    return *_canonical(x[keep], y[keep]), measured - int(keep.sum())


def _said(left_out: int) -> str:
    if not left_out:
        return ""
    return tr("{count} point(s) où X n'est pas positif, laissé(s) hors de "
              "l'ajustement : ce modèle n'y a pas de valeur.").format(
                  count=left_out)


def _free_fit(model: Model, x, y, weight: str = "none"):
    """One series on its own: (parameters, residual sum of squares, weights),
    the weights being those of the points in that sum."""
    popt, _, w = _solve(model, x, y, weight)
    resid = y - model.func(x, *popt)
    return popt, float(np.sum(w * resid ** 2)), w


def compare_fits(series: dict, model_name: str, shared: str,
                 weight: str = "none") -> FitComparison:
    """Test whether `shared` (a parameter name, or ONE_CURVE) differs.

    `series` maps a label to its (x, y) points - every replicate as its own
    point, as Prism fits them by default. Each series needs more points than
    the model has parameters.
    """
    from scipy.optimize import least_squares

    key = FIT_MODEL.normalise(model_name)
    model = MODELS.get(key)
    result = FitComparison(shared=shared, model=key)
    if model is None or model.func is None:
        result.message = tr("Choisissez d'abord un modèle d'ajustement.")
        return result
    names = list(model.params)
    if shared != ONE_CURVE and shared not in names:
        result.message = tr("Paramètre « {name} » inconnu pour ce modèle."
                            ).format(name=shared)
        return result
    data = {label: _points(*xy, model)[:2] for label, xy in series.items()}
    data = {label: xy for label, xy in data.items() if xy[0].size}
    if len(data) < 2:
        result.message = tr("Comparer des courbes demande au moins deux "
                            "séries.")
        return result
    k = len(names)
    small = [label for label, (x, _y) in data.items() if x.size <= k]
    if small:
        result.message = tr("Pas assez de points pour comparer : {names}."
                            ).format(names=", ".join(map(str, small)))
        return result

    labels = list(data)
    m = len(labels)
    # as one curve is fitted: in units that bring every series near 1
    x_unit, y_unit = _own_units(
        model, *(np.concatenate([xy[i] for xy in data.values()])
                 for i in (0, 1)))
    data = {label: (x / x_unit, y / y_unit) for label, (x, y) in data.items()}
    sizes = model.sizes(x_unit, y_unit)
    try:
        free = {label: _free_fit(model, *data[label],
                                 FIT_WEIGHT.normalise(weight))
                for label in labels}
    except Exception as exc:
        result.message = tr("Convergence impossible ({error})."
                            ).format(error=exc)
        return result
    ss_free = sum(ss for _p, ss, _w in free.values())
    # the same weights in both fits - those of the free curves: the two sums
    # of squares are then measured alike, and the F test compares them
    roots = {label: np.sqrt(free[label][2]) for label in labels}
    n_total = sum(data[label][0].size for label in labels)
    df_free = n_total - m * k

    common_idx = list(range(k)) if shared == ONE_CURVE else \
        [names.index(shared)]
    own_idx = [i for i in range(k) if i not in common_idx]

    def unpack(theta):
        """theta = common values, then each series' own values."""
        common = theta[:len(common_idx)]
        rest = theta[len(common_idx):].reshape(m, len(own_idx))
        for j in range(m):
            params = np.empty(k)
            params[common_idx] = common
            params[own_idx] = rest[j]
            yield params

    def residuals(theta):
        return np.concatenate([
            roots[label] * (data[label][1]
                            - model.func(data[label][0], *params))
            for label, params in zip(labels, unpack(theta))])

    # The shared value must be the same thing in every series. Free to swap
    # its plateaus, a falling curve would "share" the slope of a rising one,
    # and the lower plateau of one series the upper one of another.
    steep = 100.0 * np.sqrt(n_total) * max(r.max() for r in roots.values())

    def written_as_named(theta):
        if not model.ordered:
            return residuals(theta)
        crossed = [max(p[0] - p[1], 0.0) for p in unpack(theta)]
        return np.append(residuals(theta),
                         steep * np.array(crossed))

    # start from the free fits: the others where each series left them, the
    # common value at their mean - and again at each series' own value. The
    # constrained error can have several hollows (one per series, when the
    # curves are far apart); a single start may settle in the wrong one.
    starts = np.array([free[label][0] for label in labels])
    candidates = [starts[:, common_idx].mean(axis=0)] + \
        [starts[j, common_idx] for j in range(m)]
    low, high = model.bounds
    lower = np.broadcast_to(low, (k,)) if np.ndim(low) == 0 else \
        np.asarray(low, dtype=float)
    upper = np.broadcast_to(high, (k,)) if np.ndim(high) == 0 else \
        np.asarray(high, dtype=float)
    lower = np.concatenate([lower[common_idx], np.tile(lower[own_idx], m)])
    upper = np.concatenate([upper[common_idx], np.tile(upper[own_idx], m)])
    solution, failure = None, None
    for common_start in candidates:
        theta0 = np.clip(np.concatenate([common_start,
                                         starts[:, own_idx].ravel()]),
                         lower, upper)
        try:
            attempt = least_squares(written_as_named, theta0, bounds=(lower, upper),
                                    max_nfev=20000, x_scale="jac")
        except Exception as exc:
            failure = exc
            continue
        if solution is None or attempt.cost < solution.cost:
            solution = attempt
    if solution is None:
        result.message = tr("Convergence impossible ({error})."
                            ).format(error=failure)
        return result
    ss_shared = float(np.sum(residuals(solution.x) ** 2))
    df_shared = n_total - (len(common_idx) + m * len(own_idx))
    df_num = df_shared - df_free
    if df_free <= 0 or df_num <= 0:
        result.message = tr("Pas assez de points pour comparer.")
        return result

    # the constrained fit can never truly beat the free one; a hair below
    # it is the optimiser's rounding, not evidence
    gain = max(ss_shared - ss_free, 0.0)
    if ss_free > 0:
        F = (gain / df_num) / (ss_free / df_free)
        p = float(sps.f.sf(F, df_num, df_free))
    else:                              # every series fitted exactly
        F, p = (float("inf"), 0.0) if gain > 0 else (0.0, 1.0)
    result.F, result.p = float(F), p
    result.df_num, result.df_den = int(df_num), int(df_free)
    squares = y_unit ** (2 - POWERS[FIT_WEIGHT.normalise(weight)])
    result.ss_free, result.ss_shared = ss_free * squares, ss_shared * squares
    result.free = {label: dict(zip(names, map(float, free[label][0] * sizes)))
                   for label in labels}
    result.common = dict(zip(
        [names[i] for i in common_idx],
        map(float, solution.x[:len(common_idx)] * sizes[common_idx])))
    result.n = {label: int(data[label][0].size) for label in labels}
    result.ok = True
    return result
