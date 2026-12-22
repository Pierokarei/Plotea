"""Results that were wrong without a word: curves that depended on the unit
of the table, censoring read from other codes than 0/1, an ANOVA with an
empty combination, corrections counting comparisons never made."""
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from plotea.core import demo, fitting, plotting, script, script_parts
from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec

LINE = np.repeat(np.linspace(0, 10, 12), 2)
DOSES = np.repeat([0.1, 0.3, 1, 3, 10, 30, 100, 300], 3)
CURVES = [
    ("linear", LINE, (2, 3)), ("poly2", LINE, (0.5, -3, 4)),
    ("poly3", LINE, (0.1, -1, 2, 5)),
    ("exp_growth", LINE, (5, 0.3, 2)), ("exp_growth", LINE, (-60, -0.4, 80)),
    ("exp_decay", LINE, (90, 0.4, 10)), ("exp_decay", LINE, (10, 0.4, 90)),
    ("michaelis", DOSES, (50, 12)), ("hill4", DOSES, (5, 95, 8, 1.1)),
    ("hill4", DOSES, (5, 95, 8, -1.1)), ("hill5", DOSES, (5, 95, 8, 1.1, 1)),
    ("gaussian", LINE, (40, 4, 1.5, 3)), ("gaussian", LINE, (-40, 4, 1.5, 90)),
    ("sigmoid", LINE, (50, 5, 1.2)), ("sigmoid", LINE, (50, 5, -1.2)),
    ("hill4_log", np.log10(DOSES), (5, 95, 0.9, -1.1))]
IDS = [f"{model}-{i}" for i, (model, *_rest) in enumerate(CURVES)]


def draw(spec, df):
    return plotting.render(Figure(figsize=(4, 3)), spec, df)


def noisy(model, x, params, seed=5):
    y = fitting.MODELS[model].func(x, *params)
    return y + np.random.default_rng(seed).normal(0, 1.2, x.size)


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model, x, params", CURVES, ids=IDS)
def test_the_fit_is_at_least_as_good_as_the_truth(model, x, params):
    """Least squares cannot do worse than the curve the points come from:
    if it does, the search stopped somewhere else."""
    y = noisy(model, x, params)
    truth = np.sum((y - fitting.MODELS[model].func(x, *params)) ** 2)
    found = fitting.fit(x, y, model)
    assert found.ok
    assert found.rmse ** 2 * found.dof <= truth * (1 + 1e-9)


@pytest.mark.parametrize("weight", ["none", "y2"])
@pytest.mark.parametrize("model, x, params", CURVES, ids=IDS)
def test_the_fit_does_not_depend_on_the_units(model, x, params, weight):
    """Hours or seconds, mol/L or µmol/L: the same curve, the same errors,
    the same band and the same concentrations read back."""
    y = noisy(model, x, params)
    ref = fitting.fit(x, y, model, weight=weight)
    middle = float(np.median(ref.y_fit)) if ref.ok else 0.0
    read = fitting.inverse(ref, middle, 2)
    logs = model.endswith("_log")
    for u, v in ((1e-12, 1), (1e-9, 1), (1e-3, 1), (1e3, 1), (86400, 1),
                 (1, 1e-9), (1, 1e6), (1e-9, 1e6)):
        if logs and u != 1:
            continue
        got = fitting.fit(x * u, y * v, model, weight=weight)
        assert got.ok == ref.ok and got.message == ref.message, (u, v)
        if not ref.ok:                 # a curve that crosses zero, weighted
            continue
        units = fitting.MODELS[model].sizes(u, v)
        errors = np.array(list(ref.stderr.values()))
        assert np.all(np.abs(np.array(got.popt) / units - ref.popt)
                      <= 2e-3 * errors), (u, v)
        assert np.array(list(got.stderr.values())) / units == pytest.approx(
            errors, rel=2e-3), (u, v)
        assert (got.ci_high - got.ci_low) / v == pytest.approx(
            ref.ci_high - ref.ci_low, rel=2e-3), (u, v)
        back = fitting.inverse(got, middle * v, 2)
        assert back.status == read.status, (u, v)
        assert np.array([back.x, back.low, back.high]) / u == pytest.approx(
            np.array([read.x, read.low, read.high]), rel=2e-3, nan_ok=True)
        if read.budget:
            assert back.budget["sd_total"] / u == pytest.approx(
                read.budget["sd_total"], rel=2e-3)


def test_a_half_life_over_a_thousand_minutes():
    """It came out as 1.39 instead of 231, with nothing said."""
    x = np.repeat(np.linspace(0, 1000, 9), 3)
    y = 80 * np.exp(-3 * x / 1000) + 10
    y = y + np.random.default_rng(3).normal(0, 1.5, x.size)
    found = fitting.fit(x, y, "exp_decay")
    assert found.extra["Demi-vie"] == pytest.approx(231, rel=0.1)
    assert found.r2 > 0.99


def test_an_ec50_is_never_below_zero():
    """No dose is. The search used to walk there and report it."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = np.repeat(np.geomspace(0.5, 50, 7), 2)
        y = fitting.MODELS["hill4"].func(x, 1, 10, 9, -0.7)
        found = fitting.fit(x, y + rng.normal(0, 1.5, x.size), "hill4")
        assert not found.ok or found.params["EC50"] > 0


def test_an_ec50_below_zero_is_no_solution():
    with pytest.raises(RuntimeError):
        fitting._best(fitting.MODELS["hill4"], DOSES,
                      noisy("hill4", DOSES, (5, 95, 8, 1.1)),
                      near=[5, 95, -3, 1])


def test_curves_of_any_steepness_are_found():
    """One guess is not enough: a decay over by the second point, a step
    in the middle of the range."""
    rng = np.random.default_rng(1)
    x = np.repeat(np.linspace(0, 10, 10), 2)
    for rate in (0.05, 0.2, 1, 4):
        for start in (0, 40, 300):
            params = (start, rate, 100)
            y = fitting.MODELS["exp_decay"].func(x, *params)
            y = y + rng.normal(0, 1.5, x.size)
            truth = np.sum((y - fitting.MODELS["exp_decay"].func(
                x, *params)) ** 2)
            found = fitting.fit(x, y, "exp_decay")
            assert found.rmse ** 2 * found.dof <= truth * (1 + 1e-9), params
    for low, span in ((0.0, 9.0), (20.0, 3.0), (-5.0, 1.0)):
        for middle in (0.2, 0.5, 0.8):
            for rate in (-50, -15, -5, 5, 15, 50):
                x = np.repeat(np.linspace(low, low + span, 10), 2)
                y = fitting.MODELS["sigmoid"].func(
                    x, 100, low + middle * span, rate / span)
                found = fitting.fit(x, y + rng.normal(0, 2, x.size),
                                    "sigmoid")
                assert found.ok and found.r2 > 0.95, (low, middle, rate)


def test_a_settled_weighted_curve_is_accepted():
    """Rounding kept some trembling at the seventh digit: they were refused
    as if they did not settle."""
    for seed in (0, 15, 18, 19, 20):
        rng = np.random.default_rng(seed)
        x = np.repeat(np.geomspace(1, 3000, 10), 3)
        y = fitting.MODELS["hill5"].func(x, 50, 260, 300, 1.2, 1.5)
        found = fitting.fit(x, y + rng.normal(0, 30, x.size), "hill5",
                            weight="y2")
        assert found.ok, (seed, found.message)


def test_reading_back_is_exact_in_any_unit():
    curve = fitting.MODELS["michaelis"].func
    for unit in (1e-12, 1e-6, 1.0, 1e6):
        x = DOSES[DOSES > 1] * unit
        found = fitting.fit(x, noisy("michaelis", x / unit, (50, 12)),
                            "michaelis")
        top, half = found.popt
        exact = half * 31.0 / (top - 31.0)
        # as ratios: approx also allows 1e-12, a lot for a picomole
        assert fitting.inverse(found, 31.0).x / exact == pytest.approx(
            1, rel=1e-9)
        copy = {"params": found.popt, "cov": found.pcov, "df": found.dof,
                "rmse": found.rmse, "scale": found.sizes}
        assert script_parts.read_back(curve, copy, x, 31.0, 1)[0] \
            / exact == pytest.approx(1, rel=1e-9)


def test_a_dose_can_be_as_small_as_it_likes():
    for name, more in (("hill4", ()), ("hill5", (1.0,))):
        curve = fitting.MODELS[name].func
        assert curve(np.array([1e-14]), 0, 100, 1e-14, 1.0, *more)[0] == \
            pytest.approx(50)


def test_a_zero_dose_gives_the_plateau():
    curve = fitting.MODELS["hill4"].func
    assert curve(np.array([0.0]), 5, 95, 1e-9, 1.0)[0] == pytest.approx(5)
    assert curve(np.array([0.0]), 5, 95, 1e-9, -1.0)[0] == pytest.approx(95)


@pytest.mark.parametrize("weight", ["none", "y", "y2"])
def test_comparing_curves_does_not_depend_on_the_units(weight):
    pair = {name: (DOSES, noisy("hill4", DOSES, (5, 95, ec50, 1.1), seed))
            for name, ec50, seed in (("A", 8, 1), ("B", 14, 2))}
    ref = fitting.compare_fits(pair, "hill4", "EC50", weight)
    for u, v in ((1e-9, 1), (1e6, 1), (1e-6, 1e-6)):
        moved = {name: (x * u, y * v) for name, (x, y) in pair.items()}
        got = fitting.compare_fits(moved, "hill4", "EC50", weight)
        assert got.F == pytest.approx(ref.F, rel=1e-4)
        assert got.p == pytest.approx(ref.p, rel=1e-3)
        assert got.common["EC50"] / u == pytest.approx(ref.common["EC50"],
                                                       rel=1e-4)
        assert got.free["B"]["Haut"] / v == pytest.approx(
            ref.free["B"]["Haut"], rel=1e-4)
        power = fitting.POWERS[weight]
        assert got.ss_free / v ** (2 - power) == pytest.approx(ref.ss_free,
                                                               rel=1e-4)


@pytest.mark.parametrize("weight", ["none", "y2"])
@pytest.mark.parametrize("unit", [1e-9, 1e5])
@pytest.mark.parametrize("model", ["hill4", "hill5", "michaelis"])
def test_the_exported_script_agrees_in_any_unit(model, unit, weight):
    params = {"hill4": (5, 95, 8, 1.1), "hill5": (5, 95, 8, 1.1, 1.5),
              "michaelis": (50, 12)}[model]
    df = pd.DataFrame({
        "X": DOSES * unit, "A": noisy(model, DOSES, params, 1),
        "B": noisy(model, DOSES, (*params[:-1], params[-1] * 1.2), 2)})
    df.loc[len(df)] = [np.nan, 30.0, 30.0]
    spec = PlotSpec(plot_type="scatter", x="X", y=["A", "B"], fit_ci=True,
                    fit_model=model, fit_weight=weight, interpolate=True,
                    fit_compare="all")
    made = script.build(spec, df, "essai")
    outcome = script.check(made, "essai")
    assert outcome.ok, (outcome.error, outcome.different)


# --------------------------------------------------------------------------
# Survival
# --------------------------------------------------------------------------
def follow_up(change):
    ds = demo.survival()
    spec = PlotSpec(**ds.meta["plot"])
    df = ds.df.copy()
    df[spec.event_col] = change(df[spec.event_col])
    return spec, df


def told(info):
    return ([(r["n"], r["Événements"], r["Censurés"])
             for r in info.descriptives], info.omnibus)


@pytest.mark.parametrize("change, said", [
    (lambda e: e.astype(float), False), (lambda e: e.astype(bool), False),
    (lambda e: e.astype(str), False), (lambda e: e + 1, True),
    (lambda e: (e + 1).astype(str), True),
    (lambda e: e.map({0: "non", 1: " Oui"}), True),
    (lambda e: e.map({0: "Censuré", 1: "Décès"}), True),
    (lambda e: e.map({0: "alive", 1: "DEAD"}), True)],
    ids=["float", "bool", "text", "1/2", "text 1/2", "oui", "deces", "dead"])
def test_every_known_code_gives_the_same_curve(change, said):
    ref = draw(*follow_up(lambda e: e))
    spec, df = follow_up(change)
    info = draw(spec, df)
    assert told(info) == told(ref)
    assert bool(info.warnings) == said       # what was understood is told
    made = script.build(spec, df, "essai")
    outcome = script.check(made, "essai")
    assert outcome.ok, (outcome.error, outcome.different)


@pytest.mark.parametrize("change, named", [
    (lambda e: e * 2, "2"), (lambda e: e.map({0: "a", 1: "b"}), "b"),
    (lambda e: e * 0 + 2, "2"), (lambda e: e - 1, "-1")])
def test_an_unknown_code_is_refused(change, named):
    """Better no curve than one that may be upside down."""
    info = draw(*follow_up(change))
    assert not info.descriptives and not info.omnibus
    assert any(named in w for w in info.warnings)


def test_a_missing_event_is_left_out_and_said():
    def forget(events):
        events = events.astype(float)
        events.iloc[:5] = np.nan
        return events
    info = draw(*follow_up(forget))
    assert sum(r["n"] for r in info.descriptives) == 75
    assert any(w.startswith("5 ") for w in info.warnings)


def test_each_event_stays_with_its_row():
    """Pasted or joined tables may repeat their row numbers."""
    spec, df = follow_up(lambda e: e.map({0: "non", 1: "oui"}))
    twice = df.copy()
    twice.index = [0] * len(df)
    assert told(draw(spec, twice)) == told(draw(spec, df))


# --------------------------------------------------------------------------
# Two factors, one combination never measured
# --------------------------------------------------------------------------
def two_factors(**settings):
    ds = demo.two_factor()
    return PlotSpec(**{**ds.meta["plot"], **settings}), ds.df


@pytest.mark.parametrize("how", ["no row", "no value"])
def test_no_anova_with_an_empty_combination(how):
    spec, df = two_factors(stats_enabled=True, stats_test="welch")
    a, b = df[spec.group].iloc[0], df[spec.subgroup].iloc[-1]
    gone = (df[spec.group] == a) & (df[spec.subgroup] == b)
    if how == "no row":
        df = df[~gone]
    else:
        df = df.assign(**{spec.y[0]: df[spec.y[0]].mask(gone)})
    info = draw(spec, df)
    assert info.anova == []
    assert any(f"{a} / {b}" in w for w in info.warnings)
    assert info.comparisons              # the pairs measured still compare


def test_a_complete_design_keeps_its_anova():
    info = draw(*two_factors(stats_enabled=True, stats_test="welch"))
    assert len(info.anova) == 4 and not info.warnings


# --------------------------------------------------------------------------
# Corrections
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", [
    "none", "bonferroni", "sidak", "holm", "holm_sidak", "fdr_bh"])
def test_a_comparison_never_made_has_no_p(method):
    """[0.001, undefined] used to give the undefined one p = 0.002, and
    its stars; Benjamini-Hochberg lost every p-value of the family."""
    known = [0.001, 0.2, 0.03]
    alone = st.adjust(known, method)
    got = st.adjust([0.001, np.nan, 0.2, 0.03], method)
    assert np.isnan(got[1])
    assert [got[0], got[2], got[3]] == pytest.approx(alone)
    if method != "none":
        assert script_parts.adjust(
            [0.001, np.nan, 0.2, 0.03], method) == pytest.approx(
                np.array(got), nan_ok=True)
    assert all(np.isnan(st.adjust([np.nan, np.nan], method)))
