"""The asymmetric dose-response, and the weights of a standard curve.

A 5PL must be the 4PL when S = 1, keep the EC50 at mid-height whatever S,
and never fit worse than the 4PL it contains. Weights must be those of the
curve; and they must do what they are asked for: when the scatter grows
with the signal, give a low concentration an interval that is both true and
narrow.
"""
import numpy as np
import pytest
import scipy.stats as sps
from matplotlib.figure import Figure

from plotea.core import demo, methods, results
from plotea.core import fitting as ft
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import render

LOG_X = np.repeat(np.linspace(-9, -4, 11), 3)
STANDARDS = np.repeat([1, 3, 10, 30, 100, 300.0], 3)
CURVE = (0.05, 2.5, 40, 1.1)


def asymmetric(hill, s, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    return ft.MODELS["hill5_log"].func(LOG_X, 10, 90, -6.5, hill, s) \
        + rng.normal(0, noise, LOG_X.size)


def elisa(rng, cv=0.08):
    return ft.MODELS["hill4"].func(STANDARDS, *CURVE) * (
        1 + rng.normal(0, cv, STANDARDS.size))


# --------------------------------------------------------------------------
# 5PL
# --------------------------------------------------------------------------
@pytest.mark.parametrize("hill, s", [(1.2, 0.4), (-1.2, 0.4), (0.8, 3.0),
                                     (-2.0, 1.0)])
def test_the_equation_is_the_one_prism_writes(hill, s):
    log_xb = -6.5 + np.log10(2 ** (1 / s) - 1) / hill
    by_hand = 10 + 80 / (1 + 10 ** ((log_xb - LOG_X) * hill)) ** s
    ours = ft.MODELS["hill5_log"].func(LOG_X, 10, 90, -6.5, hill, s)
    assert np.allclose(ours, by_hand, rtol=1e-12)
    # the EC50 is at mid-height, whatever the asymmetry
    assert ft.MODELS["hill5_log"].func(
        np.array([-6.5]), 10, 90, -6.5, hill, s)[0] == pytest.approx(50)
    # and the same curve on a linear concentration
    assert np.allclose(ft.MODELS["hill5"].func(
        10 ** LOG_X * 1e6, 10, 90, 10 ** -0.5, hill, s), by_hand, rtol=1e-9)


def test_without_asymmetry_it_is_the_4pl():
    assert np.allclose(
        ft.MODELS["hill5_log"].func(LOG_X, 10, 90, -6.5, 1.3, 1.0),
        ft.MODELS["hill4_log"].func(LOG_X, 10, 90, -6.5, 1.3), rtol=1e-12)


@pytest.mark.parametrize("hill", [1.2, -1.2])
@pytest.mark.parametrize("s", [0.4, 1.0, 2.5])
def test_it_finds_the_curve_and_never_fits_worse_than_the_4pl(hill, s):
    for seed in range(6):
        y = asymmetric(hill, s, seed)
        five, four = ft.fit(LOG_X, y, "hill5_log"), ft.fit(LOG_X, y,
                                                           "hill4_log")
        assert five.rmse ** 2 * five.dof <= four.rmse ** 2 * four.dof \
            * (1 + 1e-9)
        assert five.params["logEC50"] == pytest.approx(-6.5, abs=0.08)
        assert five.params["Bas"] == pytest.approx(10, abs=4)
        assert five.params["Haut"] == pytest.approx(90, abs=4)
        assert np.sign(five.params["Hill"]) == np.sign(hill)
        linear = ft.fit(10 ** LOG_X * 1e6, y, "hill5")
        assert linear.rmse == pytest.approx(five.rmse, rel=1e-5)


def test_exact_points_give_back_their_parameters():
    y = ft.MODELS["hill5_log"].func(LOG_X, 10, 90, -6.5, -1.2, 0.4)
    found = ft.fit(LOG_X, y, "hill5_log")
    assert list(found.params.values()) == pytest.approx(
        [10, 90, -6.5, -1.2, 0.4], rel=1e-4)
    assert found.extra["logXb"] == pytest.approx(
        -6.5 + np.log10(2 ** 2.5 - 1) / -1.2, rel=1e-4)


def test_an_asymmetry_the_points_do_not_determine_is_said():
    """No lower plateau: S and the slope trade against each other."""
    y = 10 + 80 * np.exp(-10 ** (-(LOG_X + 6.5) * 0.8))   # Gompertz: S -> inf
    found = ft.fit(LOG_X, y, "hill5_log")
    assert found.ok and "4PL" in found.note
    assert found.note in results.fit_blocks(
        type("Info", (), {"fits": {"a": found}, "fit_comparison": None}))[0]


def test_two_asymmetric_curves_are_compared():
    same = {"a": (LOG_X, asymmetric(-1.2, 0.5, 1)),
            "b": (LOG_X, asymmetric(-1.2, 0.5, 2))}
    assert ft.compare_fits(same, "hill5_log", "logEC50").p > 0.01
    apart = {**same, "b": (LOG_X + 0.5, same["b"][1])}
    assert ft.compare_fits(apart, "hill5_log", "logEC50").p < 1e-6


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------
@pytest.mark.parametrize("weight, power", [("y", 1), ("y2", 2)])
def test_a_weighted_line_is_weighted_least_squares(weight, power):
    """Solved by hand, the weights being those of the line itself."""
    rng = np.random.default_rng(3)
    x = np.repeat(np.linspace(1, 20, 8), 3)
    y = (3 * x + 2) * (1 + rng.normal(0, 0.1, x.size))
    found = ft.fit(x, y, "linear", weight=weight)
    design = np.column_stack([x, np.ones_like(x)])
    w = 1 / (design @ list(found.params.values())) ** power
    normal = design.T @ (w[:, None] * design)
    beta = np.linalg.solve(normal, design.T @ (w * y))
    assert list(found.params.values()) == pytest.approx(list(beta), rel=1e-7)
    s2 = (w * (y - design @ beta) ** 2).sum() / (x.size - 2)
    assert found.rmse == pytest.approx(np.sqrt(s2), rel=1e-6)
    errors = np.sqrt(np.diag(np.linalg.inv(normal)) * s2)
    assert list(found.stderr.values()) == pytest.approx(list(errors),
                                                        rel=1e-4)
    assert found.extra["p (pente)"] == pytest.approx(
        2 * sps.t.sf(beta[0] / errors[0], x.size - 2), rel=1e-3)
    level = np.average(y, weights=w)
    assert found.r2 == pytest.approx(
        1 - s2 * (x.size - 2) / (w * (y - level) ** 2).sum())


def test_without_weights_nothing_changes():
    y = elisa(np.random.default_rng(4))
    one = ft.fit(STANDARDS, y, "hill4")
    two = ft.fit(STANDARDS, y, "hill4", weight="none")
    assert one.popt == two.popt and one.rmse == two.rmse


def test_the_relative_scatter_is_found():
    found = [ft.fit(STANDARDS, elisa(np.random.default_rng(seed)), "hill4",
                    weight="y2").rmse for seed in range(60)]
    assert np.sqrt(np.mean(np.square(found))) == pytest.approx(0.08, rel=0.1)


def test_a_low_sample_gets_a_true_and_narrow_interval():
    """Scatter of 8 % at every height. Unweighted, the bottom of the curve
    is drowned in the scatter of its top."""
    rng = np.random.default_rng(11)
    truth, widths = 5.0, {"none": [], "y2": []}
    covered = 0
    draws = 600
    for _ in range(draws):
        y = elisa(rng)
        sample = ft.MODELS["hill4"].func(np.array([truth] * 2), *CURVE) * (
            1 + rng.normal(0, 0.08, 2))
        for weight, kept in widths.items():
            found = ft.inverse(ft.fit(STANDARDS, y, "hill4", weight=weight),
                               float(sample.mean()), 2)
            low = found.low if np.isfinite(found.low) else 0.0
            high = found.high if np.isfinite(found.high) else 300.0
            kept.append(high - low)
            if weight == "y2":
                covered += low <= truth <= high
    assert 0.92 < covered / draws < 0.97, covered / draws
    assert np.median(widths["none"]) > 3 * np.median(widths["y2"])


def test_a_curve_through_zero_cannot_be_weighted():
    x = np.repeat(np.linspace(0, 10, 11), 2)
    y = 2 * x - 8 + np.random.default_rng(5).normal(0, 0.1, x.size)
    found = ft.fit(x, y, "linear", weight="y2")
    assert not found.ok and "zéro" in found.message
    assert ft.fit(x, y, "linear").ok
    # wholly below zero is no trouble: the distance is relative all the same
    below = ft.fit(x, -(2 * x + 8), "linear", weight="y2")
    assert below.ok and below.params["a"] == pytest.approx(-2)


def test_weighted_curves_are_compared_at_the_right_rate():
    """The same curve twice: 5 % of false alarms, scatter in proportion."""
    rng = np.random.default_rng(6)
    x = np.repeat(np.linspace(1, 20, 6), 3)
    draws, alarms = 800, 0
    for _ in range(draws):
        series = {n: (x, (3 * x + 2) * (1 + rng.normal(0, 0.1, x.size)))
                  for n in "ab"}
        alarms += ft.compare_fits(series, "linear", "a", "y2").p < 0.05
    assert 0.033 < alarms / draws < 0.07, alarms / draws


def test_the_plot_the_report_and_the_methods_say_so():
    ds = demo.standard_curve()
    spec = PlotSpec(**{**ds.meta["plot"], "fit_model": "hill5",
                       "fit_weight": "y2", "fit_compare": ""})
    info = render(Figure(), spec, ds.df)
    (label, found), = info.fits.items()
    keep = ds.df[spec.x].notna()
    alone = ft.fit(ds.df[spec.x][keep], ds.df[spec.y[0]][keep], "hill5",
                   weight="y2")
    assert found.popt == alone.popt
    block = results.fit_blocks(info)[0]
    assert "1/Y²" in block and "écart relatif" in block and "S = " in block
    assert any(np.isfinite(r["IC 95 % bas"]) for r in info.interpolations)
    for language, words in (("fr", ("1/Y²", "cinq paramètres",
                                    "proportionnel au signal")),
                            ("en", ("1/Y²", "five-parameter",
                                    "proportional to the signal"))):
        text = methods.methods_text(spec, info, language)
        assert all(word in text for word in words), text
