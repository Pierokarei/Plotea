"""Bars and tests from means already computed: mean, SD (or SEM) and n.

A test that compares means uses nothing else of a sample than these three
numbers. So the check is the strongest there is: take real values, analyse
them, reduce them to their summaries, analyse those - every statistic and
p-value must be the same. What needs the values themselves must be refused,
with nothing computed that could be taken for a result.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from conftest import app
from matplotlib.figure import Figure

from plotea.core import demo, plotting, summary
from plotea.core.dataset import Dataset
from plotea.core.methods import methods_text
from plotea.core.plotspec import PlotSpec
from plotea.core.project import Project
from plotea.core.stats import t975
from plotea.core.summary import Summary

RNG = np.random.default_rng(31)
#: Unequal sizes, unequal spreads, groups close enough for middling p-values.
VALUES = {"Témoin": RNG.normal(10.0, 1.0, 9),
          "Dose 1": RNG.normal(10.9, 2.2, 14),
          "Dose 2": RNG.normal(12.0, 1.6, 6)}
LONG = pd.DataFrame([(name, v) for name, values in VALUES.items()
                     for v in values], columns=["Groupe", "Valeur"])


def reduced(values: dict, error="SD") -> pd.DataFrame:
    rows = []
    for name, v in values.items():
        sd = v.std(ddof=1)
        rows.append((name, v.mean(), {
            "SD": sd, "SEM": sd / np.sqrt(v.size),
            "IC": sps.t.ppf(0.975, v.size - 1) * sd / np.sqrt(v.size)
        }[error], v.size))
    return pd.DataFrame(rows, columns=["Groupe", "Moyenne", error, "n"])


TABLE = reduced(VALUES)


def bars(df, **fields):
    fields = {"plot_type": "bar", "group": "Groupe", "y": ["Moyenne"],
              "summary": True, "summary_err": "SD", "summary_n": "n",
              "stats_enabled": True, "design": "independent", **fields}
    fig = Figure()
    return plotting.render(fig, PlotSpec(**fields), df), fig


def drawn_errors(fig) -> list:
    """Half-lengths of the error bars on the figure."""
    segments = [s for c in fig.axes[0].collections
                if hasattr(c, "get_segments") for s in c.get_segments()]
    return [float(s[:, 1].max() - s[:, 1].min()) / 2 for s in segments]


# --------------------------------------------------------------------------
# The same results as from the values
# --------------------------------------------------------------------------
@pytest.mark.parametrize("error, kind", [("SD", "sd"), ("SEM", "sem"),
                                         ("IC", "ci95")])
@pytest.mark.parametrize("test, mode", [
    ("auto", "all_pairs"), ("auto", "vs_control"), ("student", "all_pairs"),
    ("welch", "all_pairs"), ("welch_anova", "all_pairs"),
    ("brown_forsythe", "all_pairs"),
    ("anova_tukey", "all_pairs"), ("dunnett", "vs_control")])
def test_the_results_are_those_of_the_values(test, mode, error, kind):
    choice = dict(stats_test=test, stats_mode=mode, stats_control="Témoin",
                  stats_enabled=True, design="independent")
    raw = plotting.render(Figure(), PlotSpec(
        plot_type="bar", group="Groupe", y=["Valeur"], **choice), LONG)
    mine, _ = bars(reduced(VALUES, error), summary_err=error,
                   summary_kind=kind, **choice)
    assert not mine.warnings
    assert mine.test_used == raw.test_used
    assert mine.omnibus[0] == raw.omnibus[0]
    assert mine.omnibus[1:] == pytest.approx(raw.omnibus[1:], rel=1e-9)
    assert len(mine.comparisons) == len(raw.comparisons) > 0
    # Dunnett is integrated by SciPy at random points, the same ones here
    rel = 1e-4 if test == "dunnett" else 1e-8
    for a, b in zip(mine.comparisons, raw.comparisons):
        assert (a.a, a.b, a.test, a.n_a, a.n_b) == \
            (b.a, b.b, b.test, b.n_a, b.n_b)
        assert (a.stat, a.effect) == pytest.approx((b.stat, b.effect),
                                                   rel=1e-8)
        assert (a.p, a.p_adj) == pytest.approx((b.p, b.p_adj), rel=rel)


def test_t_tests_agree_with_scipy_from_the_same_numbers():
    """Published figures only: no value of our own on either side."""
    df = pd.DataFrame({"Groupe": ["A", "B"], "Moyenne": [27.4, 34.9],
                       "SD": [1.9, 3.8], "n": [10, 9]})
    for test, equal in (("student", True), ("welch", False)):
        info, _ = bars(df, stats_test=test)
        known = sps.ttest_ind_from_stats(27.4, 1.9, 10, 34.9, 3.8, 9,
                                         equal_var=equal)
        (comp,) = info.comparisons
        assert comp.stat == pytest.approx(known.statistic, rel=1e-10)
        assert comp.p == pytest.approx(known.pvalue, rel=1e-10)


def test_two_factors_give_the_same_anova():
    rng = np.random.default_rng(8)
    raw, short = [], []
    sizes = itertools.cycle((4, 7, 5))
    for a, b in itertools.product(("0 h", "6 h", "24 h"), ("WT", "KO")):
        v = rng.normal(10 + 2 * (b == "KO") + (a == "24 h"), 1.5, next(sizes))
        raw += [(a, b, x) for x in v]
        short.append((a, b, v.mean(), v.std(ddof=1), v.size))
    raw = pd.DataFrame(raw, columns=["Temps", "Lignée", "Valeur"])
    short = pd.DataFrame(short, columns=["Temps", "Lignée", "Moyenne", "SD",
                                         "n"])
    choice = dict(group="Temps", subgroup="Lignée", stats_test="welch")
    want = plotting.render(Figure(), PlotSpec(
        plot_type="bar", y=["Valeur"], stats_enabled=True, **choice), raw)
    got, _ = bars(short, **choice)
    assert not got.warnings and len(got.anova) == 4
    for a, b in zip(got.anova, want.anova):
        assert a["Source"] == b["Source"] and a["ddl"] == b["ddl"]
        assert (a["SS"], a["F"], a["p"]) == pytest.approx(
            (b["SS"], b["F"], b["p"]), rel=1e-8, nan_ok=True)
    assert [c.p for c in got.comparisons] == pytest.approx(
        [c.p for c in want.comparisons], rel=1e-8)


def test_each_error_gives_the_two_others():
    sd, n = 3.0, 9
    sem, half = 1.0, sps.t.ppf(0.975, 8)
    for kind, given in (("sd", sd), ("sem", sem), ("ci95", half)):
        s = Summary.given(5.0, given, kind, n)
        assert (s.sd, s.sem, s.ci95) == pytest.approx((sd, sem, half))
    assert half == pytest.approx(t975(9))


@pytest.mark.parametrize("n", [2, 3, 10, 5000])
def test_the_stand_in_has_the_mean_sd_and_size_asked_for(n):
    values = Summary.given(1234.5, 0.02, "sd", n).stand_in()
    assert values.size == n
    assert values.mean() == pytest.approx(1234.5, rel=1e-13)
    assert values.std(ddof=1) == pytest.approx(0.02, rel=1e-9)


# --------------------------------------------------------------------------
# What is drawn, and shown
# --------------------------------------------------------------------------
@pytest.mark.parametrize("wanted", ["sd", "sem", "ci95"])
def test_the_bars_show_the_means_and_the_error_asked_for(wanted):
    info, fig = bars(TABLE, error_type=wanted, stats_enabled=False)
    heights = [p.get_height() for p in fig.axes[0].patches]
    assert heights == pytest.approx(list(TABLE["Moyenne"]))
    expected = [getattr(Summary.given(m, s, "sd", n), wanted)
                for m, s, n in zip(TABLE["Moyenne"], TABLE["SD"], TABLE["n"])]
    assert drawn_errors(fig) == pytest.approx(expected)
    assert not info.error_shown
    # no value is known: none is drawn as a point
    assert not [c for c in fig.axes[0].collections
                if not hasattr(c, "get_segments")]


def test_the_table_makes_up_nothing():
    info, _ = bars(TABLE)
    assert set(info.descriptives[0]) == {
        "Groupe", "n", "Moyenne", "SD", "SEM", "IC95 bas", "IC95 haut"}
    assert not info.outliers and not info.diagnostics
    assert "normalité" in info.recommendation["footer"]
    assert not info.stat_groups            # the stand-ins go nowhere else


def test_without_sizes_the_error_given_is_shown_and_said():
    info, fig = bars(TABLE.drop(columns="n"), summary_n="", error_type="sem",
                     stats_enabled=False)
    assert drawn_errors(fig) == pytest.approx(list(TABLE["SD"]))
    assert info.error_shown == "sd"
    assert any("SEM" in w and "SD" in w for w in info.warnings)
    spec = PlotSpec(plot_type="bar", summary=True, error_type="sem")
    assert "mean ± SD" in methods_text(spec, info, "en")


def test_every_bar_shows_the_same_error():
    """One size missing: SEMs beside an SD would read as one another."""
    df = TABLE.astype({"n": float})
    df.loc[1, "n"] = np.nan
    info, fig = bars(df, error_type="sem", stats_enabled=False)
    assert drawn_errors(fig) == pytest.approx(list(TABLE["SD"]))
    assert info.error_shown == "sd"


def test_methods_say_where_the_numbers_come_from():
    spec = PlotSpec(plot_type="bar", group="Groupe", y=["Moyenne"],
                    summary=True, summary_err="SD", summary_n="n",
                    stats_enabled=True, design="independent")
    info = plotting.render(Figure(), spec, TABLE)
    english, french = (methods_text(spec, info, x) for x in ("en", "fr"))
    assert "taken as reported" in english and "tels que rapportés" in french
    assert "individual values are overlaid" not in english
    assert "Games-Howell" in english


# --------------------------------------------------------------------------
# What cannot be had from a summary
# --------------------------------------------------------------------------
@pytest.mark.parametrize("test", ["mannwhitney", "kruskal_dunn", "wilcoxon",
                                  "paired_t", "rm_anova"])
def test_what_needs_the_values_is_refused(test):
    info, _ = bars(TABLE, stats_test=test)
    assert not info.comparisons and not info.omnibus and not info.test_used
    assert any("demande les mesures" in w for w in info.warnings)


def test_paired_designs_are_not_recommended_a_test():
    info, _ = bars(TABLE.iloc[:2], design="paired")
    assert info.recommendation["test"] is None and not info.comparisons
    assert "différence" in info.recommendation["body"]


@pytest.mark.parametrize("plot_type", ["box", "violin", "paired",
                                       "histogram"])
def test_plots_of_values_do_not_draw_means(plot_type):
    info, fig = bars(TABLE, plot_type=plot_type)
    assert any("moyennes déjà calculées" in w for w in info.warnings)
    assert not fig.axes[0].patches and not info.descriptives


def test_a_group_on_two_rows_is_not_settled():
    df = pd.concat([TABLE, TABLE.iloc[:1]])
    info, fig = bars(df)
    assert any("« Témoin » est sur plusieurs lignes" in w
               for w in info.warnings)
    assert not fig.axes[0].patches and not info.comparisons


@pytest.mark.parametrize("column, value", [
    ("n", np.nan), ("n", 1), ("n", 4.5), ("n", 0), ("n", -3), ("n", 1e9),
    ("SD", np.nan), ("SD", -1.0)])
def test_a_group_without_a_usable_sd_or_size_is_left_out_and_said(column,
                                                                  value):
    df = TABLE.astype({"n": float})
    df.loc[2, column] = value
    info, fig = bars(df)
    assert len(fig.axes[0].patches) == 3                    # still drawn
    assert {c.a for c in info.comparisons} | {
        c.b for c in info.comparisons} == {"Témoin", "Dose 1"}
    assert any("non comparé : Dose 2" in w for w in info.warnings)


def test_an_anova_with_a_cell_missing_its_sd_is_not_run():
    df = pd.DataFrame({"T": ["a", "a", "b", "b"], "L": ["x", "y"] * 2,
                       "Moyenne": [1.0, 2, 3, 4], "SD": [1, 1, np.nan, 1],
                       "n": [5, 5, 5, 5]})
    info, _ = bars(df, group="T", subgroup="L", stats_test="welch")
    assert info.anova == [] and "manque un SD" in info.anova_message


def test_a_missing_column_is_said():
    info, _ = bars(TABLE.rename(columns={"SD": "ET"}))
    assert any("« SD »" in w for w in info.warnings)
    assert not info.comparisons


# --------------------------------------------------------------------------
# Recognised by its names
# --------------------------------------------------------------------------
@pytest.mark.parametrize("names, kind", [
    (("Traitement", "Moyenne", "Écart-type", "Effectif"), "sd"),
    (("Group", "Mean", "SEM", "N"), "sem"),
    (("Group", "Viability (%)", "SD", "n"), "sd")])
def test_a_table_of_summaries_is_recognised(names, kind):
    df = TABLE.set_axis(names, axis=1)
    found = summary.guess(df)
    assert found["group"] == names[0] and found["y"] == [names[1]]
    assert (found["summary_err"], found["summary_kind"],
            found["summary_n"]) == (names[2], kind, names[3])


def test_measurements_are_not_taken_for_summaries():
    assert summary.guess(demo.viability().df) == {}
    # one SD column beside replicates: the groups are on several rows
    assert summary.guess(LONG.assign(SD=1.0)) == {}
    # two columns could be the mean, and neither is called so
    assert summary.guess(pd.DataFrame({
        "G": ["a", "b"], "Poids": [1.0, 2], "Taille": [3.0, 4],
        "SD": [1.0, 1]})) == {}
    for ds in demo.all_examples():
        assert bool(summary.guess(ds.df)) == bool(
            ds.meta["plot"].get("summary")), ds.name


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
def settle(window):
    app.processEvents()
    window._render_now()
    app.processEvents()


def test_from_the_file_to_the_reopened_project(window, tmp_path, monkeypatch):
    """A CSV of published figures: bars, tests, saved and opened again."""
    from PyQt6.QtWidgets import QFileDialog

    from plotea.ui.dialogs import ImportDialog

    path = tmp_path / "article.csv"
    TABLE.to_csv(path, index=False)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    monkeypatch.setattr(ImportDialog, "exec",
                        lambda self: ImportDialog.DialogCode.Accepted)
    window.current_spec().plot_type = "bar"
    window.import_data()
    settle(window)
    spec = window.current_spec()
    assert spec.uses_summary and spec.summary_n == "n"
    assert window.inspector.chk_summary.isChecked()
    assert not window.inspector.cmb_sum_err.isHidden()
    spec.stats_enabled, spec.design = True, "independent"
    settle(window)
    want, _ = bars(TABLE)
    p = [c.p_adj for c in window.canvas.last_info.comparisons]
    assert p == [c.p_adj for c in want.comparisons] and len(p) == 3
    assert "mesures elles-mêmes" in window.stats_panel.advice.text()

    saved = window.project.save(str(tmp_path / "p.plotea"))
    window.load_project(saved)
    window.tabbar.setCurrentIndex(window.project.plots.index(next(
        s for s in window.project.plots if s.uses_summary)))
    settle(window)
    assert [c.p_adj for c in window.canvas.last_info.comparisons] == p


def test_ticking_the_box_finds_the_columns(window):
    window.load_example("Résumés publiés (moyenne, SD, n)")
    box = window.inspector.chk_summary
    box.click()
    settle(window)
    spec = window.current_spec()
    assert not spec.summary
    assert window.inspector.cmb_sum_err.isHidden()
    spec.summary_err = spec.summary_n = ""
    window._sync_inspector()
    box.click()
    settle(window)
    assert (spec.summary, spec.summary_err, spec.summary_n) == \
        (True, "SD", "n")
    assert window.inspector.cmb_sum_err.currentText() == "SD"
    assert len(window.canvas.last_info.comparisons) == 3


def test_limits_are_found_and_forgotten_with_their_table(window):
    """The upper and lower limits come from the names; another table takes
    neither, and the type of error bar stays one that can be computed."""
    limits = pd.DataFrame({"G": ["a", "b"], "Moyenne": [5.0, 7.0],
                           "Limite haute": [6.0, 9.0],
                           "Limite basse": [4.5, 6.0]})
    plain = pd.DataFrame({"H": list("aabb"), "v": [1.0, 2, 3, 4]})
    for name, df in (("L", limits), ("P", plain)):
        window.project.add_dataset(Dataset(name, df))
    spec = window.project.add_plot(PlotSpec(name="G", dataset="L",
                                            error_type="sd"))
    window._sync_tabs(window.project.plots.index(spec))
    window._auto_map(spec, window.project.get_dataset("L"))
    assert (spec.summary_err, spec.summary_low) == ("Limite haute",
                                                    "Limite basse")
    assert spec.uses_limits and spec.error_type == "sd"
    assert window._mapping_fits(spec, window.project.get_dataset("L"), "bar")
    assert not window._mapping_fits(
        spec, Dataset("X", limits.drop(columns="Limite basse")), "bar")
    window._auto_map(spec, window.project.get_dataset("P"))
    assert (spec.summary, spec.summary_err, spec.summary_low) == (
        False, "", "")


def test_the_box_is_only_shown_where_it_matters(window):
    window.load_example("Viabilité cellulaire (barres, stats)")
    box = window.inspector.chk_summary
    assert not box.isHidden() and not box.isChecked()

    def switch(kind):
        next(b for b in window.inspector.type_buttons.buttons()
             if b.property("plot_type") == kind).click()
        settle(window)
    switch("box")
    assert box.isHidden()
    window.load_example("Résumés publiés (moyenne, SD, n)")
    switch("box")
    assert not box.isHidden()          # what keeps it from drawing
    switch("line")
    assert box.isHidden()
    switch("bar")                      # and back: means again, not values
    assert window.current_spec().uses_summary
    assert len(window.canvas.last_info.descriptives) == 3


def test_no_label_is_left_beside_a_hidden_menu(window):
    inspector = window.inspector
    for example in demo.EXAMPLES:
        window.load_example(example)
        for section in (inspector.sec_data, inspector.sec_specific):
            form = section.form
            for row in range(form.rowCount()):
                label = form.itemAt(row, form.ItemRole.LabelRole)
                field = form.itemAt(row, form.ItemRole.FieldRole)
                if label and field and label.widget() and field.widget():
                    assert label.widget().isHidden() == \
                        field.widget().isHidden(), label.widget().text()


def test_renaming_the_columns_is_followed():
    project = Project()
    ds = project.add_dataset(demo.reported())
    spec = PlotSpec(dataset=ds.name, **ds.meta["plot"])
    spec.rename_column(ds.name, "SD", "Écart")
    spec.rename_column(ds.name, "n", "Souris")
    assert (spec.summary_err, spec.summary_n) == ("Écart", "Souris")


# --------------------------------------------------------------------------
# An upper and a lower limit instead of an SD
# --------------------------------------------------------------------------
LIMITS = pd.DataFrame({"Groupe": ["A", "B", "C"], "Moyenne": [10., 14., 9.],
                       "Limite haute": [12., 19., 10.],
                       "Limite basse": [9.5, 11., 6.], "n": [5, 5, 6]})


def ends(fig) -> list:
    return [(round(float(s[:, 1].min()), 6), round(float(s[:, 1].max()), 6))
            for c in fig.axes[0].collections if hasattr(c, "get_segments")
            for s in c.get_segments() if len(s)]


def with_limits(df=LIMITS, **fields):
    return bars(df, summary_err="Limite haute", summary_low="Limite basse",
                summary_kind="limits", **fields)


def test_limits_are_drawn_as_they_are():
    info, fig = with_limits(error_direction="both")
    assert ends(fig) == [(9.5, 12), (11, 19), (6, 10)]
    assert not info.comparisons and not info.omnibus
    assert any("pas comparés" in w for w in info.warnings)
    text = methods_text(PlotSpec(
        plot_type="bar", group="Groupe", y=["Moyenne"], summary=True,
        summary_kind="limits"), info, "en")
    assert "the limits entered" in text and "SEM" not in text
    info, fig = with_limits(error_direction="up", stats_enabled=False)
    assert ends(fig) == [(10, 12), (14, 19), (9, 10)] and not info.warnings
    _, fig = with_limits(error_type="none", stats_enabled=False)
    assert ends(fig) == []


def test_limits_of_two_factors_keep_their_two_sides():
    df = pd.concat([LIMITS.assign(Sexe=s) for s in "FM"])
    info, fig = with_limits(df, subgroup="Sexe", error_direction="both",
                            stats_enabled=False)
    assert sorted(set(ends(fig))) == [(6, 10), (9.5, 12), (11, 19)]
    assert not info.warnings


def test_limits_that_do_not_surround_the_mean_draw_nothing():
    df = LIMITS.copy()
    df.loc[0, "Limite haute"], df.loc[1, "Limite basse"] = 9.8, np.nan
    info, fig = with_limits(df, error_direction="both", stats_enabled=False)
    assert [e for e in ends(fig) if np.isfinite(e).all()] == [(6, 10)]
    assert any(w.startswith("2 groupe(s) sans barre") for w in info.warnings)


def test_a_table_of_limits_is_recognised():
    found = summary.guess(LIMITS)
    assert found["summary_kind"] == "limits"
    assert (found["summary_err"], found["summary_low"], found["y"]) == \
        ("Limite haute", "Limite basse", ["Moyenne"])
    assert not summary.guess(LIMITS.drop(columns="Limite basse"))


def test_the_minimum_is_reached_with_two_factors_too():
    """The lower half of a min-max bar once copied the upper one."""
    df = pd.DataFrame({"G": ["a"] * 4 + ["b"] * 4, "S": ["x", "x", "y", "y"]
                       * 2, "V": [1.0, 9, 2, 4, 5, 6, 0, 10]})
    df = pd.concat([df, df.assign(V=df["V"] + 1)])
    fig = Figure()
    plotting.render(fig, PlotSpec(
        plot_type="bar", group="G", subgroup="S", y=["V"], show_points=False,
        error_type="minmax", error_direction="both"), df)
    assert sorted(ends(fig)) == [(0, 11), (1, 10), (2, 5), (5, 7)]
