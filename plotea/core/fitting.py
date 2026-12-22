"""Curve fitting: linear, polynomial and the usual non-linear biology models.

Each model exposes a callable, parameter names, an initial-guess heuristic and
a pretty equation. Fits return R2, parameter standard errors and an optional
95 % confidence band computed by the delta method.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..i18n import tr
from .enums import FIT_MODEL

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
    return a * np.log(np.clip(x, 1e-12, None)) + b


def _power(x, a, b):
    return a * np.power(np.clip(x, 1e-12, None), b)


def _mm(x, vmax, km):
    return vmax * x / (km + x)


def _hill4(x, bottom, top, ec50, hill):
    """4-parameter logistic on a linear X (concentration)."""
    ec50 = np.clip(ec50, 1e-12, None)
    return bottom + (top - bottom) / (1.0 + (ec50 / np.clip(x, 1e-12, None))
                                      ** hill)


def _hill4_log(x, bottom, top, logec50, hill):
    """4PL on log10(concentration) X, the dose-response classic."""
    exponent = np.clip((logec50 - x) * hill, -300, 300)
    return bottom + (top - bottom) / (1.0 + 10 ** exponent)


def _gauss(x, amp, mu, sigma, offset):
    sigma = np.clip(np.abs(sigma), 1e-12, None)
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


MODELS: dict[str, Model] = {
    "none": Model("none", "Aucun", None, [], None, ""),
    "linear": Model(
        "linear", "Linéaire (y = ax + b)", _lin, ["a", "b"], _g_lin,
        "y = {a:.4g}x + {b:.4g}"),
    "poly2": Model(
        "poly2", "Polynôme degré 2", _poly2, ["a", "b", "c"],
        lambda x, y: [1.0, 1.0, float(np.mean(y))],
        "y = {a:.4g}x2 + {b:.4g}x + {c:.4g}"),
    "poly3": Model(
        "poly3", "Polynôme degré 3", _poly3, ["a", "b", "c", "d"],
        lambda x, y: [1.0, 1.0, 1.0, float(np.mean(y))],
        "y = {a:.4g}x3 + {b:.4g}x2 + {c:.4g}x + {d:.4g}"),
    "exp_growth": Model(
        "exp_growth", "Croissance exponentielle", _exp_growth,
        ["a", "k", "c"],
        lambda x, y: [float(np.ptp(y) or 1.0), 0.1, float(np.min(y))],
        "y = {a:.4g}e^({k:.4g}x) + {c:.4g}"),
    "exp_decay": Model(
        "exp_decay", "Décroissance exponentielle (1 phase)", _exp_decay,
        ["Y0", "k", "Plateau"],
        lambda x, y: [float(np.max(y)), 0.5, float(np.min(y))],
        "y = ({Y0:.4g} - {Plateau:.4g})e^(-{k:.4g}x) + {Plateau:.4g}"),
    "log": Model(
        "log", "Logarithmique (y = a ln x + b)", _log, ["a", "b"],
        lambda x, y: [1.0, float(np.mean(y))],
        "y = {a:.4g} ln(x) + {b:.4g}"),
    "power": Model(
        "power", "Puissance (y = a x^b)", _power, ["a", "b"],
        lambda x, y: [float(np.mean(np.abs(y)) or 1.0), 1.0],
        "y = {a:.4g} x^{b:.4g}"),
    "michaelis": Model(
        "michaelis", "Michaelis-Menten", _mm, ["Vmax", "Km"],
        lambda x, y: [float(np.max(y)), float(np.median(x) or 1.0)],
        "y = {Vmax:.4g}x / ({Km:.4g} + x)",
        bounds=(0, np.inf)),
    "hill4": Model(
        "hill4", "Dose-réponse 4PL (X linéaire)", _hill4,
        ["Bas", "Haut", "EC50", "Hill"],
        lambda x, y: [float(np.min(y)), float(np.max(y)),
                      float(np.median(x[x > 0]) if np.any(x > 0) else 1.0), 1.0],
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) / (1 + (EC50/x)^{Hill:.3g}),"
        " EC50 = {EC50:.4g}", writing=_swap_plateaus),
    "hill4_log": Model(
        "hill4_log", "Dose-réponse 4PL (X = log concentration)",
        _hill4_log, ["Bas", "Haut", "logEC50", "Hill"],
        lambda x, y: [float(np.min(y)), float(np.max(y)),
                      float(np.median(x)), 1.0],
        "y = {Bas:.4g} + ({Haut:.4g} - {Bas:.4g}) /"
        " (1 + 10^(({logEC50:.4g} - x) x {Hill:.3g}))",
        writing=_swap_plateaus),
    "gaussian": Model(
        "gaussian", "Gaussienne", _gauss, ["Amplitude", "Mu", "Sigma",
                                             "Offset"],
        lambda x, y: [float(np.ptp(y) or 1.0), float(x[np.argmax(y)]),
                      float(np.std(x) or 1.0), float(np.min(y))],
        "y = {Amplitude:.4g} exp(-0.5((x-{Mu:.4g})/{Sigma:.4g})^2)"
        " + {Offset:.4g}", writing=_positive_width),
    "sigmoid": Model(
        "sigmoid", "Sigmoïde logistique", _sigmoid, ["Top", "x0", "k"],
        lambda x, y: [float(np.max(y)), float(np.median(x)), 1.0],
        "y = {Top:.4g} / (1 + e^(-{k:.4g}(x - {x0:.4g})))"),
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


def _jacobian(func, x, popt, eps=1e-6):
    base = func(x, *popt)
    J = np.zeros((x.size, len(popt)))
    for i, p in enumerate(popt):
        step = eps * max(abs(p), 1.0)
        up = list(popt)
        up[i] = p + step
        J[:, i] = (func(x, *up) - base) / step
    return J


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


def fit(x, y, model_name: str, n_points: int = 200,
        extrapolate: bool = False) -> FitResult | None:
    """Fit `model_name` to (x, y). Returns None when the model is 'Aucun'."""
    model = MODELS.get(FIT_MODEL.normalise(model_name))
    if model is None or model.func is None:
        return None
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = _canonical(x[mask], y[mask])
    n_par = len(model.params)
    if x.size <= n_par:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False,
                         message=tr("Pas assez de points pour ce modèle."))
    if not HAVE_SCIPY:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False, message=tr("scipy requis."))

    try:
        p0 = model.guess(x, y)
        popt, pcov = curve_fit(model.func, x, y, p0=p0, maxfev=20000,
                               bounds=model.bounds)
        popt, pcov = model.named(popt, pcov)
    except Exception as exc:
        return FitResult(model_name, {}, {}, float("nan"), float("nan"),
                         float("nan"), int(x.size), "", np.array([]),
                         np.array([]), ok=False,
                         message=tr("Convergence impossible ({error})."
                                    ).format(error=exc))

    resid = y - model.func(x, *popt)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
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
    xf = np.linspace(x.min() - pad, x.max() + pad, n_points)
    yf = model.func(xf, *popt)

    ci_low = ci_high = None
    try:
        J = _jacobian(model.func, xf, popt)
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
    if model.key == "hill4_log" and "logEC50" in params:
        extra["EC50"] = float(10 ** params["logEC50"])
    if model.key == "exp_decay" and params.get("k"):
        extra["Demi-vie"] = float(np.log(2) / params["k"])
    if model.key == "linear" and HAVE_SCIPY:
        lr = sps.linregress(x, y)
        extra["p (pente)"] = float(lr.pvalue)
        extra["r Pearson"] = float(lr.rvalue)

    return FitResult(model_name, params, stderr, r2, r2_adj, rmse,
                     int(x.size), equation, xf, yf, ci_low, ci_high, extra,
                     popt=tuple(float(v) for v in popt), pcov=pcov, dof=dof,
                     x_range=(float(x.min()), float(x.max())))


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
    for i in np.nonzero(np.sign(gap[:-1]) * np.sign(gap[1:]) < 0)[0]:
        try:
            roots.append(float(brentq(func, xs[i], xs[i + 1], xtol=1e-12,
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
    if len(roots) > 1 and np.ptp(roots) > 1e-9 * max(abs(hi), 1.0):
        return Inverse(status="ambiguous")
    x = roots[0]

    found = Inverse(x=x, status="ok")
    if result.pcov is None or result.dof < 1:
        return found
    t = float(sps.t.ppf(0.975, result.dof))
    # a measurement scatters as the standards did about the curve: the
    # residual variance of the fit, divided over the sample's replicates
    measure = float(result.rmse) ** 2 / max(float(replicates), 1e-300)

    def curve_var(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        J = _jacobian(model.func, x, popt)
        return np.clip(np.einsum("ij,jk,ik->i", J, result.pcov, J), 0, None)

    def half(x):
        return t * np.sqrt(curve_var(x) + measure)

    step = 1e-6 * max(abs(x), 1.0)
    slope = abs(float(curve(x + step) - curve(x - step))) / (2 * step)
    if slope > 0:
        own = float(curve_var(x)[0])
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


def _points(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    return _canonical(x[keep], y[keep])


def _free_fit(model: Model, x, y):
    """One series on its own: (parameters, residual sum of squares)."""
    p0 = model.guess(x[np.argsort(x)], y[np.argsort(x)])
    popt, _ = curve_fit(model.func, x, y, p0=p0, maxfev=20000,
                        bounds=model.bounds)
    popt, _ = model.named(popt)
    resid = y - model.func(x, *popt)
    return popt, float(np.sum(resid ** 2))


def compare_fits(series: dict, model_name: str, shared: str
                 ) -> FitComparison:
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
    data = {label: _points(*xy) for label, xy in series.items()}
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
    try:
        free = {label: _free_fit(model, *data[label]) for label in labels}
    except Exception as exc:
        result.message = tr("Convergence impossible ({error})."
                            ).format(error=exc)
        return result
    ss_free = sum(ss for _p, ss in free.values())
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
            data[label][1] - model.func(data[label][0], *params)
            for label, params in zip(labels, unpack(theta))])

    # The shared value must be the same thing in every series. Free to swap
    # its plateaus, a falling curve would "share" the slope of a rising one,
    # and the lower plateau of one series the upper one of another.
    plateaus = model.writing is _swap_plateaus

    def written_as_named(theta):
        if not plateaus:
            return residuals(theta)
        crossed = [max(p[0] - p[1], 0.0) for p in unpack(theta)]
        return np.append(residuals(theta),
                         100.0 * np.sqrt(n_total) * np.array(crossed))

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
    result.ss_free, result.ss_shared = ss_free, ss_shared
    result.free = {label: dict(zip(names, map(float, free[label][0])))
                   for label in labels}
    result.common = dict(zip([names[i] for i in common_idx],
                             map(float, solution.x[:len(common_idx)])))
    result.n = {label: int(data[label][0].size) for label in labels}
    result.ok = True
    return result


def correlation(x, y, method: str = "pearson") -> dict:
    """Pearson/Spearman correlation, shown next to scatter plots."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if not HAVE_SCIPY or x.size < 3:
        return {}
    if method == "spearman":
        r, p = sps.spearmanr(x, y)
        return {"rho": float(r), "p": float(p), "n": int(x.size)}
    r, p = sps.pearsonr(x, y)
    return {"r": float(r), "p": float(p), "n": int(x.size),
            "r2": float(r) ** 2}
