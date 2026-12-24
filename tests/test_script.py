"""The exported Python script finds Plotea's results, and draws its figure.

Every type of plot, test, model and correction is exported and run, as a
reader of the article would run it; what it computes is set against what
Plotea computed, and its figure against Plotea's. A project from elsewhere
must not be able to slip code of its own into the script.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
from scipy import stats as sps
from scipy.spatial import cKDTree

from plotea import i18n
from plotea.core import demo, fitting, plotting, script, script_parts
from plotea.core import stats as st
from plotea.core.enums import CORRECTION, FIT_MODEL, HEAT_VALUES, STATS_TEST
from plotea.core.plotspec import PlotSpec
from plotea.core.themes import get_theme


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def example(name: str, **settings):
    ds = getattr(demo, name)()
    return PlotSpec(name=name, **{**ds.meta["plot"], **settings}), ds.df


def subjects(n=9, seed=4, holes=0) -> pd.DataFrame:
    """Three visits of the same subjects, numbered; some visits missed."""
    rng = np.random.default_rng(seed)
    who = rng.normal(0, 3, n)
    df = pd.DataFrame([
        {"Visite": f"V{v}", "Sujet": i + 1,
         "Score": round(20 + 2 * v + who[i] + rng.normal(0, 1.5), 1)}
        for v in range(3) for i in range(n)])
    return df.drop(index=[4 + 7 * h for h in range(holes)])


def visits(test, holes=0, **settings):
    return PlotSpec(name="visits", group="Visite", y=["Score"],
                    stats_pair_by="Sujet", stats_enabled=True,
                    stats_test=test, **settings), subjects(holes=holes)


def curve(model: str, series=2, seed=3) -> pd.DataFrame:
    """Points scattered about a curve of this model, in two series."""
    rng = np.random.default_rng(seed)
    x = np.repeat(np.linspace(0.5, 10, 12), 2)
    shapes = {
        "linear": lambda x, k: 2 * k * x + 1,
        "poly2": lambda x, k: k * x ** 2 - 3 * x + 4,
        "poly3": lambda x, k: 0.2 * k * x ** 3 - x ** 2 + 3,
        "exp_growth": lambda x, k: 2 * np.exp(0.3 * k * x) + 1,
        "exp_decay": lambda x, k: 20 * np.exp(-0.5 * k * x) + 5,
        "log": lambda x, k: 3 * k * np.log(x) + 9,
        "power": lambda x, k: 2 * x ** (0.8 * k),
        "michaelis": lambda x, k: 30 * k * x / (3 + x),
        "gaussian": lambda x, k: 20 * k * np.exp(-(x - 5) ** 2 / 4) + 2,
        "sigmoid": lambda x, k: 20 / (1 + np.exp(-1.5 * k * (x - 5))),
        "hill4": lambda x, k: 2 + 30 / (1 + (4 * k / x) ** 3),
        "hill5": lambda x, k: 2 + 30 / (1 + (4 * k / x) ** 3) ** 0.6,
        "hill4_log": lambda x, k: 2 + 30 / (1 + 10 ** ((4 * k - x) * 0.6)),
        "hill5_log": lambda x, k: 2 + 30 / (
            1 + 10 ** ((4 * k - x) * 0.7)) ** 0.6,
    }
    parts = []
    for i in range(series):
        y = shapes[model](x, 1 + 0.25 * i)
        y = y * (1 + rng.normal(0, 0.02, x.size)) + rng.normal(
            0, 0.05, x.size)
        parts.append(pd.DataFrame({"Série": f"s{i}", "X": x, "Y": y}))
    return pd.concat(parts, ignore_index=True)


def fitted(model: str, plot_type="scatter", **settings):
    return PlotSpec(name=model, plot_type=plot_type, group="Série", x="X",
                    y=["Y"], fit_model=model, **settings), curve(model)


def counts(rows=3) -> pd.DataFrame:
    return pd.DataFrame({"Bras": ["A", "B", "C"][:rows],
                         "Oui": [14, 5, 9][:rows], "Non": [6, 15, 12][:rows]})


def table_of_counts(rows=3, **settings):
    return PlotSpec(name="counts", plot_type="contingency", group="Bras",
                    y=["Oui", "Non"], stats_enabled=True, **settings), \
        counts(rows)


# --------------------------------------------------------------------------
# Comparing
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def quick(request, monkeypatch):
    """Lay the figure out without writing it: two tests write the files."""
    if "writes" not in request.keywords:
        monkeypatch.setattr(Figure, "savefig",
                            lambda self, *a, **k:
                            self.draw_without_rendering())


def draw(spec, df):
    """Plotea's own figure, as large as the script's."""
    figure = Figure(figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4))
    info = plotting.render(figure, spec, df)
    with mpl.rc_context(get_theme(spec.theme).rc()):
        figure.draw_without_rendering()
    return figure, info


def bars(ax) -> list:
    return [(round(p.get_x() + p.get_width() / 2, 6), p.get_height(),
             round(p.get_width(), 6), to_hex(p.get_facecolor()))
            for box in ax.containers for p in getattr(box, "patches", [])]


def shapes(ax, spec) -> dict:
    """Every point of the curves, error bars, bands and dots, as shares of
    the frame. Dots spread at random beside a group are left out."""
    lines = [np.column_stack([np.asarray(v, dtype=float)
                              for v in line.get_data()])
             for line in ax.lines
             if line.get_transform().contains_branch(ax.transData)]
    bands, dots = [], []
    for item in ax.collections:
        if isinstance(item, LineCollection):
            lines += [np.asarray(s).reshape(-1, 2)
                      for s in item.get_segments()]
        elif isinstance(item, PolyCollection):
            bands += [p.vertices for p in item.get_paths()]
        elif spec.plot_type in ("scatter", "bland_altman", "roc"):
            dots.append(np.asarray(item.get_offsets(), dtype=float))
    frame = ax.transScale + ax.transLimits
    found = {}
    for kind, parts in (("lines", lines), ("bands", bands), ("dots", dots)):
        points = np.concatenate([np.empty((0, 2)), *parts])
        with np.errstate(all="ignore"):
            points = frame.transform(points)
        found[kind] = points[np.isfinite(points).all(axis=1)]
    return found


def fills(ax) -> list:
    """The colours the boxes, bars and violins are filled with."""
    faces = [patch.get_facecolor() for patch in ax.patches]
    for item in ax.collections:
        if isinstance(item, PolyCollection):
            faces += [tuple(face) for face in item.get_facecolor()]
    return sorted({tuple(np.round(face, 2)) for face in faces})


def farthest(some, others) -> float:
    """How far a point of `some` can be from the nearest of `others`."""
    if not len(some):
        return 0.0
    return float(cKDTree(others).query(some)[0].max())


def same_picture(ours: Figure, theirs: Figure, spec, texts=True):
    a, b = ours.axes[0], theirs.axes[0]
    for what in ("get_xlabel", "get_ylabel", "get_title", "get_xscale",
                 "get_yscale"):
        assert getattr(a, what)() == getattr(b, what)(), what
    if not spec.is_round:            # those of a pie follow the room left
        span = np.ptp(a.get_ylim())
        np.testing.assert_allclose(b.get_ylim(), a.get_ylim(),
                                   atol=0.04 * abs(span))
        np.testing.assert_allclose(b.get_xlim(), a.get_xlim(),
                                   atol=0.02 * abs(np.ptp(a.get_xlim())))
    if spec.plot_type in plotting.CATEGORY_AXES:
        axis = "yaxis" if spec.lies_flat else "xaxis"
        assert [t.get_text() for t in getattr(b, axis).get_ticklabels()] == \
            [t.get_text() for t in getattr(a, axis).get_ticklabels()]
    legends = [ax.get_legend() for ax in (a, b)]
    assert (legends[0] is None) == (legends[1] is None)
    if legends[0]:
        assert [t.get_text() for t in legends[1].get_texts()] == \
            [t.get_text() for t in legends[0].get_texts()]
    if texts:
        assert sorted(t.get_text() for t in b.texts) == \
            sorted(t.get_text() for t in a.texts)
    np.testing.assert_allclose(fills(b), fills(a), atol=0.011)
    first, second = shapes(a, spec), shapes(b, spec)
    for kind, points in first.items():
        others = second[kind]
        assert bool(len(points)) == bool(len(others)), kind
        assert farthest(points, others) < 0.03, kind
        assert farthest(others, points) < 0.03, kind
    if spec.plot_type == "bar":
        first, second = bars(a), bars(b)
        drawn = [bar for bar in second if np.isfinite(bar[1])]
        first = [bar for bar in first if np.isfinite(bar[1])]
        assert [bar[3] for bar in drawn] == [bar[3] for bar in first]
        np.testing.assert_allclose([bar[:3] for bar in drawn],
                                   [bar[:3] for bar in first], atol=1e-5)


def run(spec, df, texts=True, needs=()):
    """Export, run, compare; returns (script, outcome, info)."""
    figure, info = draw(spec, df)
    made = script.build(spec, df, "essai")
    assert not made.problem, made.problem
    outcome = script.check(made, "essai")
    assert not outcome.error, outcome.error
    assert outcome.different == []
    assert outcome.expected
    # nothing Plotea shows may be left unchecked
    names = {key[0] for key in outcome.expected}
    for c in info.comparisons:
        if np.isfinite(c.p_adj):
            assert ("p_adj", c.a, c.b) in outcome.expected
    if info.omnibus and np.isfinite(info.omnibus[2]):
        assert ("p", "global") in outcome.expected or info.mixed \
            or info.nesting and {"p", "F"} <= names
    for name in needs:
        assert name in names, name
    same_picture(figure, outcome.figure, spec, texts)
    return made, outcome, info


# --------------------------------------------------------------------------
# The examples
# --------------------------------------------------------------------------
@pytest.mark.parametrize("language", ["fr", "en"])
@pytest.mark.parametrize("label", list(demo.EXAMPLES))
def test_every_example(label, language):
    before = i18n.language()
    i18n.set_language(language)
    try:
        ds = demo.EXAMPLES[label]()
        spec = PlotSpec(name=ds.name, **ds.meta["plot"])
        run(spec, ds.df, texts=spec.plot_type != "volcano")
    finally:
        i18n.set_language(before)


# --------------------------------------------------------------------------
# Tests between groups
# --------------------------------------------------------------------------
UNPAIRED = ["auto", "student", "welch", "mannwhitney", "welch_anova",
            "brown_forsythe", "anova_tukey", "kruskal_dunn"]
PAIRED = ["paired_t", "wilcoxon", "rm_anova", "friedman", "mixed"]


def test_every_test_is_covered():
    assert {*UNPAIRED, *PAIRED, "dunnett"} \
        == set(STATS_TEST.keys()) - {"nested"}       # see test_nested.py


@pytest.mark.parametrize("mode", ["all_pairs", "vs_control"])
@pytest.mark.parametrize("test", UNPAIRED)
def test_unpaired_tests(test, mode):
    spec, df = example("viability", stats_test=test, stats_mode=mode)
    spec.stats_control = df[spec.group].iloc[0]
    _, outcome, info = run(spec, df)
    assert len(info.comparisons) == (6 if mode == "all_pairs" else 3)


@pytest.mark.parametrize("test", UNPAIRED)
def test_two_groups(test):
    spec, df = example("viability", stats_test=test)
    run(spec, df[df[spec.group].isin(df[spec.group].unique()[:2])],
        needs=["p"])


def test_dunnett():
    spec, df = example("viability", stats_test="dunnett",
                       stats_mode="vs_control")
    spec.stats_control = df[spec.group].iloc[0]
    run(spec, df, needs=["p_adj"])


@pytest.mark.parametrize("posthoc", ["games_howell", "dunnett_t3"])
def test_after_welch(posthoc):
    spec, df = example("viability", stats_test="welch_anova",
                       posthoc=posthoc)
    made, _, _ = run(spec, df)
    assert ("dunnett_t3(" in made.code) == (posthoc == "dunnett_t3")


@pytest.mark.parametrize("holes", [0, 2])
@pytest.mark.parametrize("test", PAIRED)
def test_paired_tests(test, holes):
    _, outcome, info = run(*visits(test, holes))
    assert len(info.comparisons) == 3


@pytest.mark.parametrize("test", PAIRED)
def test_paired_plot_and_columns(test):
    wide = subjects(holes=1).pivot(index="Sujet", columns="Visite",
                                   values="Score").reset_index()
    spec = PlotSpec(name="wide", plot_type="paired", y=["V0", "V1", "V2"],
                    stats_pair_by="Sujet", stats_enabled=True,
                    stats_test=test)
    run(spec, wide)
    spec.stats_pair_by = ""                 # the row is the subject
    run(spec, wide)


def test_several_values_of_one_subject():
    spec, df = visits("paired_t")
    run(spec, pd.concat([df, df.iloc[:5].assign(Score=30.0)]))


@pytest.mark.parametrize("correction", CORRECTION.keys())
@pytest.mark.parametrize("test", ["student", "kruskal_dunn", "mixed"])
def test_corrections(test, correction):
    made, _, _ = run(*visits(test, stats_correction=correction))
    assert ("def adjust(" in made.code) == (correction != "none")


@pytest.mark.parametrize("method", [k for k in CORRECTION.keys()
                                    if k != "none"])
def test_corrections_on_any_p_values(method):
    """Close p-values, ties, 0 and 1: where the steps must not go down."""
    rng = np.random.default_rng(1)
    for p in ([0.01, 0.011, 0.012, 0.5], [0.0, 1.0, 1.0, 0.03], [0.2],
              *rng.uniform(0, 0.1, (20, 7))):
        np.testing.assert_allclose(script_parts.adjust(p, method),
                                   st.adjust(list(p), method), rtol=1e-9)


def test_welch_with_two_groups_is_the_t_test():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 6), rng.normal(1, 4, 11)
    f, _, df, p = script_parts.welch_anova([a, b])
    found = sps.ttest_ind(a, b, equal_var=False)
    np.testing.assert_allclose([f, df, p], [found.statistic ** 2, found.df,
                                            found.pvalue])


@pytest.mark.parametrize("test", ["student", "welch", "mannwhitney",
                                  "none"])
def test_two_factors(test):
    spec, df = example("two_factor", stats_enabled=test != "none")
    if test != "none":
        spec.stats_test = test
    run(spec, df, needs=["F"])
    # unbalanced, and one cell missing: type III needs care
    uneven = df.drop(index=df.index[[0, 1, 9, 20]])
    run(spec, uneven, needs=["F"])


@pytest.mark.parametrize("repeated", ["auto", "first", "second", "both"])
def test_mixed_model_on_two_factors(repeated):
    spec, df = example("follow_up", repeated_factor=repeated)
    made = script.build(spec, df, "essai")
    if not made.problem:
        run(spec, df)


@pytest.mark.parametrize("kind", ["sd", "sem", "ci95"])
@pytest.mark.parametrize("shown", ["sd", "sem", "ci95", "none"])
def test_means_already_computed(kind, shown):
    spec, df = example("reported", summary_kind=kind, error_type=shown)
    run(spec, df)


@pytest.mark.parametrize("two", [False, True])
@pytest.mark.parametrize("way", ["up", "both"])
def test_limits_already_computed(two, way):
    df = pd.DataFrame({"G": list("abab"), "S": list("uuvv"),
                       "M": [5., 7, 6, 9], "H": [6., 9, 8, 9.5],
                       "B": [4.5, 3, 5, 10]})
    spec = PlotSpec(name="l", plot_type="bar", group="G", y=["M"],
                    subgroup="S" if two else "", summary=True,
                    summary_err="H", summary_low="B", summary_kind="limits",
                    error_direction=way, stats_enabled=True)
    run(spec, df if two else df[:2])


@pytest.mark.parametrize("way", ["up", "both"])
def test_two_factors_with_their_extremes(way):
    spec, df = example("two_factor", error_type="minmax", error_direction=way)
    run(spec, df)


@pytest.mark.parametrize("test", ["student", "welch", "welch_anova",
                                  "anova_tukey"])
def test_tests_from_means(test):
    run(*example("reported", stats_test=test), needs=["p_adj"])


# --------------------------------------------------------------------------
# Looks of the plots with categories
# --------------------------------------------------------------------------
LOOKS = [
    dict(error_type="sd"), dict(error_type="ci95", error_direction="up"),
    dict(error_type="minmax"), dict(error_type="none"),
    dict(horizontal=True, stats_enabled=False), dict(horizontal=True),
    dict(horizontal=True, stats_format="both", stats_hide_ns=False),
    dict(show_points=False, connect_means=True),
    dict(point_style="swarm"), dict(point_style="aligned"),
    dict(point_style="none"), dict(monochrome_hatch=True, bar_edge=False),
    dict(stats_format="pvalue", stats_hide_ns=False),
    dict(stats_format="both"), dict(ymin=0, ymax=250, tick_rotation=30),
    dict(title="Un « titre » d'essai", theme="Science", despine=False,
         grid_y=True, minor_ticks=True, transparent_bg=True),
    dict(y_from_zero=False, log_y=True, stats_enabled=False),
]


@pytest.mark.parametrize("look", LOOKS, ids=str)
@pytest.mark.parametrize("plot_type", ["bar", "box", "violin", "paired"])
def test_looks(plot_type, look):
    run(*example("viability", plot_type=plot_type, **look))


@pytest.mark.parametrize("look", LOOKS[:4] + LOOKS[7:14], ids=str)
def test_looks_of_grouped_bars(look):
    run(*example("two_factor", **look))


@pytest.mark.parametrize("inner", ["box", "quartiles", "points", "none"])
def test_violins(inner):
    for more in ({}, {"violin_side": "left", "violin_bw": 0.4},
                 {"show_points": False}):
        run(*example("expression", violin_inner=inner, **more))


@pytest.mark.parametrize("stat", ["count", "density", "probability",
                                  "percent"])
def test_histograms(stat):
    for more in ({}, {"hist_kde": True}, {"bins_auto": False, "bins": 12},
                 {"hist_step": True, "hist_cumulative": True}):
        run(*example("expression", plot_type="histogram", hist_stat=stat,
                     **more))


def test_a_histogram_in_percent_is_drawn():
    """It failed with automatic classes, the default; and the density
    curve kept the scale of the counts."""
    heights = {}
    for stat, whole in (("count", 220), ("percent", 100),
                        ("probability", 1)):
        spec, df = example("expression", plot_type="histogram",
                           hist_stat=stat, hist_kde=True)
        figure, info = draw(spec, df)
        assert not info.warnings
        ax = figure.axes[0]
        heights[stat] = (max(p.get_height() for p in ax.containers[0]),
                         ax.lines[0].get_ydata().max())
        np.testing.assert_allclose(
            sum(p.get_height() for p in ax.containers[0]), whole)
    for stat, whole in (("percent", 100), ("probability", 1)):
        np.testing.assert_allclose(np.array(heights[stat]) / whole,
                                   np.array(heights["count"]) / 220)


def test_long_names_are_wrapped_or_slanted_as_in_the_figure():
    spec, df = example("viability")
    for name in ("un nom bien long", "anticonstitutionnellement"):
        renamed = df.assign(**{spec.group: df[spec.group] + " " + name})
        run(spec, renamed)


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------
MODELS = [key for key in FIT_MODEL.keys() if key != "none"]


@pytest.mark.parametrize("model", MODELS)
def test_models(model):
    _, outcome, _ = run(*fitted(model, fit_ci=True), needs=["R2"])
    run(*fitted(model, plot_type="line", fit_extrapolate=True,
                fit_equation_loc="bottom right"))


@pytest.mark.parametrize("model", ["linear", "hill4", "exp_decay"])
def test_the_band_of_a_fit(model):
    """Too narrow on a figure for the eye to judge its width."""
    df = curve(model, series=1)
    ours = fitting.fit(df["X"], df["Y"], model)
    half = script_parts.confidence_band(
        fitting.MODELS[model].func, ours.x_fit,
        {"params": ours.popt, "cov": ours.pcov, "df": ours.dof,
         "scale": ours.sizes})
    np.testing.assert_allclose(half, ours.ci_high - ours.y_fit, rtol=1e-6)


@pytest.mark.parametrize("weight", ["y", "y2"])
@pytest.mark.parametrize("model", ["linear", "hill4", "michaelis"])
def test_weights(model, weight):
    run(*fitted(model, fit_weight=weight), needs=["R2"])


@pytest.mark.parametrize("model, shared", [
    ("linear", "a"), ("linear", "all"), ("exp_decay", "k"),
    ("hill4", "EC50"), ("hill4_log", "Bas"), ("michaelis", "Km"),
    ("hill5", "EC50"), ("hill4", "all")])
def test_comparing_curves(model, shared):
    _, _, info = run(*fitted(model, fit_compare=shared))
    assert info.fit_comparison.ok
    run(*fitted(model, fit_compare=shared, fit_show_equation=False))


@pytest.mark.parametrize("settings", [
    {}, {"fit_model": "hill5"}, {"fit_weight": "y2"},
    {"interp_label": ""}, {"interp_factor": ""}])
def test_unknowns(settings):
    run(*example("standard_curve", **settings),
        needs=["concentration", "95 % low"])


@pytest.mark.parametrize("kind", ["pearson", "spearman"])
def test_correlation(kind):
    run(*example("correlation", correlation=kind), needs=["p"])
    run(*example("correlation", correlation=kind, fit_model="none"))


@pytest.mark.parametrize("baseline", ["zero", "first", "value"])
def test_areas(baseline):
    for more in ({}, {"auc_subject": ""}):
        run(*example("glucose_tolerance", auc=True, auc_baseline=baseline,
                     auc_baseline_value=95.0, auc_shade=True, **more),
            needs=["area"])


@pytest.mark.parametrize("look", [
    dict(error_band=True), dict(show_line=False), dict(show_markers=False),
    dict(error_type="none"), dict(error_type="ci95", line_width=2.0),
    dict(legend_loc="outside top", legend_title="Lot", legend_ncol=2),
    dict(show_legend=False, log_x=True, xmin=3)], ids=str)
def test_looks_of_curves(look):
    run(*example("growth", **look))
    run(*example("glucose_tolerance", **look))


# --------------------------------------------------------------------------
# The other types
# --------------------------------------------------------------------------
def test_survival():
    run(*example("survival", survival_ci=True), needs=["median"])
    run(*example("survival", event_col="", show_censors=False))
    spec, df = example("survival")
    run(PlotSpec(**{**spec.to_dict(), "group": ""}), df)
    third = df.iloc[::3].assign(**{spec.group: "Autre"})
    _, _, info = run(spec, pd.concat([df, third]))
    if spec.stats_enabled:
        assert len(info.comparisons) == 3


@pytest.mark.parametrize("test", ["auto", "fisher", "chi2", "chi2_yates"])
@pytest.mark.parametrize("rows", [2, 3])
def test_contingency(rows, test):
    run(*table_of_counts(rows, contingency_test=test))
    if rows == 3:
        run(*table_of_counts(stats_mode="vs_control", stats_control="B",
                             contingency_test=test))


@pytest.mark.parametrize("view", ["percent", "stacked", "grouped"])
def test_contingency_views(view):
    run(*table_of_counts(contingency_view=view))
    long = pd.DataFrame({"Bras": list("AABBBAB"), "Issue": list("onoonon")})
    run(PlotSpec(name="long", plot_type="contingency", group="Bras",
                 subgroup="Issue", stats_enabled=True,
                 contingency_view=view), long)


def test_a_table_with_an_empty_cell():
    df = counts(2)
    df.loc[0, "Non"] = 0
    run(PlotSpec(name="zero", plot_type="contingency", group="Bras",
                 y=["Oui", "Non"], stats_enabled=True), df,
        needs=["odds ratio", "relative risk high"])


@pytest.mark.parametrize("view", ["difference", "percent"])
@pytest.mark.parametrize("ci", [False, True])
def test_bland_altman(view, ci):
    run(*example("agreement", ba_view=view, ba_ci=ci), needs=["bias"])


@pytest.mark.parametrize("cluster", ["none", "rows", "both"])
@pytest.mark.parametrize("values", HEAT_VALUES.keys())
def test_heat_maps(values, cluster):
    run(*example("heatmap", heat_values=values, heat_cluster=cluster,
                 heat_annotate=True), needs=["cell"])


def test_a_heat_map_from_a_long_table():
    df = pd.DataFrame([{"Gène": g, "Temps": t, "V": i * j - 2.0}
                       for i, g in enumerate("abcd")
                       for j, t in enumerate(["t0", "t1", "t2"])])
    run(PlotSpec(name="long", plot_type="heatmap", group="Gène",
                 subgroup="Temps", y=["V"], heat_cmap="magma"), df)


def test_roc():
    run(*example("diagnostic", roc_youden=False, stats_correction="none"))
    spec, df = example("diagnostic")
    one = PlotSpec(**{**spec.to_dict(), "y": spec.y[:1]})
    run(one, df, needs=["AUC", "cutoff"])


@pytest.mark.parametrize("view", ["curves", "forest"])
@pytest.mark.parametrize("settings", [
    {}, {"cox_covariates": []}, {"cox_strata": "Stade", "title": "T"},
    {"group": "", "xmax": 30.0}], ids=str)
def test_cox_regression(view, settings):
    run(*example("cohort", survival_view=view, **settings))


def test_cox_with_words_gaps_and_ties():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "t": rng.integers(1, 9, 80).astype(float),
        "e": rng.choice(["oui", "non"], 80), "g": rng.choice([1, 2, 3], 80),
        "s": rng.choice(["a b", "c'd", None], 80), "z": rng.normal(size=80)})
    df.loc[[3, 9], "z"] = np.nan
    df.loc[5, "t"] = np.nan
    run(PlotSpec(name="p", plot_type="survival", x="t", event_col="e",
                 group="g", cox=True, cox_covariates=["s", "z"],
                 cox_reference="2"), df)


@pytest.mark.parametrize("view", ["pie", "donut", "bar"])
@pytest.mark.parametrize("settings", [
    {}, {"parts_labels": "both", "parts_expected": "", "title": "Pois"},
    {"parts_counts": False, "parts_test": False, "parts_labels": "none"},
    {"y": ["Nombre de pois", "Attendu"], "parts_test": False,
     "parts_labels": "value", "xlabel": "x"}, {"y": []}], ids=str)
def test_parts_of_a_whole(view, settings):
    run(*example("peas", parts_view=view, **settings))


def test_two_parts_and_rows_that_add_up():
    df = pd.DataFrame({"s": ["m", "f", "m", None, "f"],
                       "n": [3, 9, 4, 5, np.nan], "t": [1, 2, 1, 1, 0]})
    run(PlotSpec(name="p", plot_type="parts", group="s", y=["n"],
                 parts_counts=True, parts_test=True, parts_expected="t"), df)


@pytest.mark.parametrize("settings", [
    {}, {"volcano_test": "student", "volcano_correction": "none"},
    {"volcano_effect": "log2"}, {"volcano_correction": "holm_sidak"},
    {"volcano_labels": 0, "volcano_min": 1.0}], ids=str)
def test_volcano(settings):
    made, _, _ = run(*example("proteome", **settings), texts=False,
                     needs=["p_adj"])
    assert len(made.notes) == (settings.get("volcano_labels") != 0)


@pytest.mark.parametrize("test", ["paired_t", "mannwhitney"])
@pytest.mark.parametrize("long", [False, True])
def test_volcano_of_pairs_and_ranks(test, long):
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"Gène": [f"g{i}" for i in range(30)]})
    own = rng.normal(0, 2, (30, 6))
    for name, shift in (("Av", 0), ("Ap", 2)):
        for i in range(6):
            df[f"{name}_{i + 1}"] = (9 + own[:, i] + rng.normal(0, .4, 30)
                                     + shift * (np.arange(30) < 9))
    df.loc[2, "Av_3"] = np.nan
    df.loc[4, df.columns[1:]] = 5.0
    df.loc[6:9, df.columns[1:]] = df.loc[6:9, df.columns[1:]].round()
    df.loc[11, ["Av_1", "Av_2", "Av_3", "Ap_4", "Ap_5"]] = np.nan
    spec = PlotSpec(name="v", plot_type="volcano", group="Gène",
                    y=list(df.columns[1:]), volcano_test=test)
    if long:
        df = df.melt("Gène", var_name="Temps", value_name="V")
        df["Patient"] = df["Temps"].str[-1]
        df["Temps"] = df["Temps"].str[:2]
        spec.y, spec.subgroup, spec.volcano_subject = ["V"], "Temps", "Patient"
    run(spec, df, texts=False, needs=["p_adj"])


# --------------------------------------------------------------------------
# The table as people keep it
# --------------------------------------------------------------------------
def test_names_that_are_numbers():
    spec, df = visits("welch_anova")
    for levels in ([1, 2, 10], [0.5, 1.0, 2.0]):
        renamed = df.assign(Visite=np.repeat(levels, 9))
        run(spec, renamed)


def test_awkward_names():
    spec, df = visits("student")
    names = ["NA", 'dit "x", l\'autre', "é\\n {0} %s"]
    odd = df.assign(Visite=np.repeat(names, 9)).rename(
        columns={"Score": "Score d'\"essai\" {x}"})
    spec.y = list(odd.columns[-1:])
    run(spec, odd)


def test_missing_values_and_text_among_the_numbers():
    spec, df = visits("welch")
    df = df.astype({"Score": object}).reset_index(drop=True)
    df.loc[2, "Score"], df.loc[12, "Score"] = "perdu", np.nan
    df.loc[20, "Visite"] = np.nan
    run(spec, df)


def test_only_the_columns_used_leave():
    spec, df = visits("student")
    made = script.build(spec, df.assign(Nom="secret"), "essai")
    assert b"secret" not in made.data and "secret" not in made.code


# --------------------------------------------------------------------------
# The script itself
# --------------------------------------------------------------------------
@pytest.mark.writes
def test_it_runs_alone(tmp_path):
    """In a process of its own, away from Plotea, as its reader runs it."""
    spec, df = example("viability")
    made = script.build(spec, df, "ma figure")
    (tmp_path / "ma figure.py").write_text(made.code, encoding="utf-8")
    (tmp_path / script.data_name("ma figure")).write_bytes(made.data)
    done = subprocess.run(
        # not PYTHONUTF8: -I ignores it, and Windows then writes cp1252
        [sys.executable, "-I", "-X", "utf8", "ma figure.py"], cwd=tmp_path,
        timeout=50, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path)})
    assert done.returncode == 0, done.stderr
    assert "tous retrouvés" in done.stdout
    assert (tmp_path / "ma figure.pdf").stat().st_size > 1000
    assert (tmp_path / "ma figure.png").stat().st_size > 1000
    assert "import plotea" not in made.code
    assert "from plotea" not in made.code


def test_the_row_tests_are_given_arrays(monkeypatch):
    """SciPy 1.17 fails on the columns of a table."""
    from scipy import stats

    real, given = stats.ttest_ind_from_stats, []

    def strict(*values, **settings):
        given.extend(type(v) for v in values)
        return real(*values, **settings)
    spec, df = example("proteome")
    made = script.build(spec, df, "essai")
    monkeypatch.setattr(stats, "ttest_ind_from_stats", strict)
    assert script.check(made, "essai").ok
    assert given == [np.ndarray] * 6


def test_changed_data_are_noticed():
    spec, df = example("viability")
    made = script.build(spec, df, "essai")
    other = df.copy()
    other.iloc[0, list(df.columns).index(spec.y[0])] += 3
    made.data = script.build(spec, other, "essai").data
    outcome = script.check(made, "essai")
    assert not outcome.ok and outcome.different
    assert "ne sont plus celles" in outcome.printed
    assert "DIFFÉRENT" in outcome.printed


@pytest.mark.writes
def test_plotea_is_left_as_it_was():
    before = dict(mpl.rcParams)
    run(*example("growth"))
    assert dict(mpl.rcParams) == before


def test_a_plot_without_data_has_no_script():
    spec, df = example("viability")
    assert script.build(spec, df.iloc[:0], "essai").problem
    spec.y = ["Absente"]
    assert script.build(spec, df, "essai").problem


def test_what_is_left_out_is_said():
    spec, df = example("viability", y_break=True, y_break_from=20,
                       y_break_to=30)
    made = script.build(spec, df, "essai")
    assert made.notes and made.notes[0] in " ".join(made.code.split())


# --------------------------------------------------------------------------
# From the menu
# --------------------------------------------------------------------------
@pytest.fixture
def saving(window, tmp_path, monkeypatch):
    """Answer the dialogs; returns what each one said."""
    said = []

    def run(name, yes=True):
        said.clear()
        button = QMessageBox.StandardButton
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(
            lambda *a, **k: (str(tmp_path / name) if name else "", "")))
        for kind in ("information", "warning", "critical", "question"):
            monkeypatch.setattr(QMessageBox, kind, staticmethod(
                lambda *a, kind=kind, **k: said.append((kind, a[2]))
                or (button.Yes if yes else button.No)))
        window.a_script.trigger()
        assert QApplication.overrideCursor() is None
        return sorted(p.name for p in tmp_path.iterdir())
    run.said = said
    return run


@pytest.mark.gui
def test_from_the_menu(window, saving, tmp_path):
    window.load_example("Viabilité cellulaire (barres, stats)")
    window.project.dirty = False
    files = saving("essai")
    assert files == ["essai.py", "essai_donnees.csv"]
    ((kind, text),) = saving.said
    assert kind == "information" and "32 résultats" in text
    assert "essai_donnees.csv" in (tmp_path / "essai.py").read_text("utf-8")
    assert window.project.dirty is False
    # the same data again: nothing is lost, nothing is asked
    saving("essai.py")
    assert [kind for kind, _ in saving.said] == ["information"]


@pytest.mark.gui
def test_another_file_is_not_overwritten_unasked(window, saving, tmp_path):
    window.load_example("Viabilité cellulaire (barres, stats)")
    (tmp_path / "essai_donnees.csv").write_text("précieux", "utf-8")
    assert saving("essai.py", yes=False) == ["essai_donnees.csv"]
    assert [kind for kind, _ in saving.said] == ["question"]
    assert (tmp_path / "essai_donnees.csv").read_text("utf-8") == "précieux"
    (tmp_path / "essai.py").write_text("ancien", "utf-8")
    saving("essai", yes=False)               # ".py" added after the dialog
    assert (tmp_path / "essai.py").read_text("utf-8") == "ancien"
    assert saving("essai.py") == ["essai.py", "essai_donnees.csv"]
    assert (tmp_path / "essai_donnees.csv").read_text("utf-8") != "précieux"


@pytest.mark.gui
def test_a_script_that_disagrees_says_so(window, saving, monkeypatch):
    window.load_example("Viabilité cellulaire (barres, stats)")
    honest = script.check

    def wrong(made, stem):
        outcome = honest(made, stem)
        outcome.different = [(("p", "A", "B"), 0.01, 0.2)] * 7
        return outcome
    monkeypatch.setattr(script, "check", wrong)
    assert saving("essai.py", yes=False) == []
    ((kind, text),) = saving.said
    assert kind == "warning" and "p / A / B : 0.2 au lieu de 0.01" in text
    assert "2 autres" in text
    assert len(saving("essai.py")) == 2          # the user insists
    assert "il retrouve" not in saving.said[-1][1]


@pytest.mark.gui
def test_no_script_says_why(window, saving, monkeypatch):
    window.load_example("Viabilité cellulaire (barres, stats)")
    assert saving("") == [] and not saving.said
    window.current_spec().y = ["Absente"]
    assert saving("essai.py") == []
    assert saving.said[0][0] == "warning" and "Absente" in saving.said[0][1]
    monkeypatch.setattr(script, "build", lambda *a: 1 / 0)
    assert saving("essai.py") == [] and saving.said[0][0] == "critical"
    window.new_panel()
    assert saving("essai.py") == []
    assert "composite" in saving.said[0][1]


def test_the_packaged_application_checks_it():
    from plotea.app import _script_selftest

    assert _script_selftest() == "ok"


def test_the_build_carries_the_sources():
    """Every module functions are copied from is listed, and exists."""
    used = {module for module in script.COPIED
            if f'"{module}"' in Path(script.__file__).read_text("utf-8")}
    assert used == set(script.COPIED)
    spec = Path(script.__file__).parents[2] / "plotea.spec"
    assert "COPIED" in spec.read_text("utf-8")
    for module in script.COPIED:
        assert script._library(module)[0]


# --------------------------------------------------------------------------
# Nothing of a project's becomes code
# --------------------------------------------------------------------------
TRAP = "1\n'\"\"\"); trapped() #\\"


@pytest.mark.parametrize("name", ["viability", "two_factor", "reported",
                                  "expression", "correlation", "survival",
                                  "response", "paired", "agreement",
                                  "heatmap", "diagnostic", "proteome", "peas",
                                  "cohort",
                                  "glucose_tolerance", "standard_curve"])
def test_a_project_cannot_slip_code_in(name):
    """A setting holding code stays a text, or stops the export."""
    if not hasattr(demo, name):
        name = "contingency"
    spec, df = example(name)
    for field in PlotSpec.__dataclass_fields__:
        settings = spec.to_dict()
        if isinstance(settings[field], (list, dict)):
            continue
        settings[field] = TRAP
        hostile = PlotSpec.from_dict(settings)
        if getattr(hostile, field) != TRAP:       # one of a fixed list
            continue
        try:
            made = script.build(hostile, df, "essai")
        except ValueError:                # matplotlib knows no such marker
            continue
        if made.code:
            assert not calls_the_trap(made.code), field


def calls_the_trap(code: str) -> bool:
    return any(isinstance(node, ast.Name) and node.id == "trapped"
               for node in ast.walk(ast.parse(code)))


def test_names_and_annotations_cannot_slip_code_in():
    spec, df = example("viability")
    column, value = spec.group, spec.y[0]
    df = df.rename(columns={column: TRAP, value: TRAP + "y"})
    df[TRAP] = df[TRAP] + TRAP
    spec.group, spec.y = TRAP, [TRAP + "y"]
    spec.annotations = [{"text": TRAP}]
    spec.custom_colors = {"Contrôle": TRAP}
    made = script.build(spec, df, TRAP)
    assert made.code and not calls_the_trap(made.code)
    spec.annotations = [{"text": "a", "x": TRAP}]
    assert script.build(spec, df, "essai").problem
