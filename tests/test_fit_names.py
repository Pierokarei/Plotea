"""A fitted parameter is what its name says.

A 4PL has two writings for one curve - the plateaus exchanged, the slope
turned over - and the optimiser stops on either. On a falling curve "Bas"
was then the upper plateau, one time in two; worse, asking whether "Bas"
differs between two inhibitors compared their tops, and found nothing where
the bottoms were 5 and 25. The names must hold, and nothing else may move.
"""
import numpy as np
import pytest
from scipy.optimize import curve_fit

from plotea.core import demo
from plotea.core import fitting as ft
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import render

LOG_X = np.repeat(np.linspace(-9, -4, 11), 3)
X = np.repeat(np.geomspace(0.1, 300, 11), 3)


def points(model, *params, seed=5, noise=2.0):
    x = LOG_X if model == "hill4_log" else X
    rng = np.random.default_rng(seed)
    return x, ft.MODELS[model].func(x, *params) + rng.normal(0, noise, x.size)


MODELS = [("hill4_log", -6.5), ("hill4", 8.0)]


@pytest.mark.parametrize("hill", [-1.2, 1.2])
@pytest.mark.parametrize("model, middle", MODELS)
def test_the_lower_plateau_is_called_bas(model, middle, hill):
    """And the slope is negative when the curve falls."""
    for seed in range(12):
        got = ft.fit(*points(model, 10.0, 90.0, middle, hill, seed=seed),
                     model)
        assert got.params["Bas"] == pytest.approx(10, abs=5)
        assert got.params["Haut"] == pytest.approx(90, abs=5)
        assert np.sign(got.params["Hill"]) == np.sign(hill)


@pytest.mark.parametrize("model, middle", MODELS)
def test_each_error_goes_with_its_own_parameter(model, middle):
    """Few points on the lower plateau: its error is the larger one. SciPy
    started from the right writing gives the values to find."""
    x, y = points(model, 10.0, 90.0, middle, -1.2)
    kept = x < np.quantile(x, 0.75)
    x, y = x[kept], y[kept]
    got = ft.fit(x, y, model)
    popt, pcov = curve_fit(ft.MODELS[model].func, x, y,
                           p0=[10, 90, middle, -1.2], maxfev=20000)
    assert list(got.params.values()) == pytest.approx(list(popt), rel=1e-4)
    assert list(got.stderr.values()) == pytest.approx(
        list(np.sqrt(np.diag(pcov))), rel=1e-3)
    assert got.stderr["Bas"] > 1.5 * got.stderr["Haut"]
    # the curve, its band and the assays read these: the same writing there
    assert got.popt == tuple(got.params.values())
    assert np.allclose(np.sqrt(np.diag(got.pcov)),
                       list(got.stderr.values()))


@pytest.mark.parametrize("model, middle", MODELS)
def test_both_writings_are_the_same_curve(model, middle):
    popt = np.array([90.0, 10.0, middle, 1.2])
    root = np.random.default_rng(3).normal(size=(4, 4))
    pcov = root @ root.T                      # a covariance, not any matrix
    named, cov = ft.MODELS[model].named(popt, pcov)
    assert list(named) == [10.0, 90.0, middle, -1.2]
    func, x = ft.MODELS[model].func, (LOG_X if model == "hill4_log" else X)
    assert np.allclose(func(x, *named), func(x, *popt), rtol=1e-13)
    before = ft._jacobian(func, x, popt, np.ones(4))
    after = ft._jacobian(func, x, named, np.ones(4))
    assert np.allclose(np.einsum("ij,jk,ik->i", before, pcov, before),
                       np.einsum("ij,jk,ik->i", after, cov, after), rtol=1e-4)


def test_an_unknown_error_stays_unknown():
    """Infinite covariance times zero is not a number: it must not spread."""
    _named, cov = ft.MODELS["hill4"].named(
        [90.0, 10.0, 8.0, 1.0], np.full((4, 4), np.inf))
    assert np.isinf(cov).all()


def test_a_width_is_positive():
    popt, _ = ft.MODELS["gaussian"].named([3.0, 0.4, -0.8, 0.0])
    assert popt[2] == 0.8


# --------------------------------------------------------------------------
# Comparing the parameter that was named
# --------------------------------------------------------------------------
def pair(first, second):
    return {"I1": points("hill4_log", *first, seed=1),
            "I2": points("hill4_log", *second, seed=2)}


def p_of(series, name):
    result = ft.compare_fits(series, "hill4_log", name)
    assert result.ok, result.message
    return result.p


@pytest.mark.parametrize("hill", [-1.0, 1.0])
@pytest.mark.parametrize("differs, second", [
    ("Bas", (25.0, 100.0)), ("Haut", (5.0, 80.0))])
def test_the_plateau_asked_about_is_the_one_compared(hill, differs, second):
    same = {"Bas": "Haut", "Haut": "Bas"}[differs]
    series = pair((5.0, 100.0, -6.5, hill), (*second, -6.5, hill))
    assert p_of(series, differs) < 1e-6
    assert p_of(series, same) > 0.01
    assert p_of(series, "logEC50") > 0.01


def test_a_rising_and_a_falling_curve_do_not_share_their_slope():
    series = pair((5.0, 100.0, -6.5, 1.0), (5.0, 100.0, -6.5, -1.0))
    result = ft.compare_fits(series, "hill4_log", "Hill")
    assert result.p < 1e-10
    assert result.free["I1"]["Hill"] > 0 > result.free["I2"]["Hill"]
    # their plateaus and their middle are the same, and still found so
    for name in ("Bas", "Haut", "logEC50"):
        assert p_of(series, name) > 0.01, name


def test_the_example_reads_as_it_should():
    ds = demo.dose_response()
    spec = PlotSpec(**{**ds.meta["plot"], "fit_compare": "Bas"})
    from matplotlib.figure import Figure
    info = render(Figure(), spec, ds.df)
    for result in info.fits.values():
        assert result.params["Bas"] < 20 < 80 < result.params["Haut"]
        assert result.params["Hill"] < 0
    assert info.fit_comparison.common["Bas"] < 20
