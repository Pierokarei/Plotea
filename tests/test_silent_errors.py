"""What went wrong without a word: found by drawing thousands of tables made
at random, and by setting the exported script against the application."""
import time

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from plotea.core import (
    demo,
    diagnostics,
    fitting,
    guards,
    plotting,
    project,
    script,
    transforms,
)
from plotea.core.plotspec import PlotSpec


def drawn(df, **fields):
    diagnostics.LOG.clear()
    figure = Figure()
    spec = PlotSpec(name="G", **fields)
    info = plotting.render(figure, spec, df)
    assert not diagnostics.LOG.entries
    return info, figure, spec


COUNTS = pd.DataFrame({"Bras": ["A", "B"], "Oui": [30, 12], "Non": [6, 25]})
TABLE = dict(plot_type="contingency", group="Bras", y=["Oui", "Non"],
             stats_enabled=True)


# --------------------------------------------------------------------------
# A count that is missing is not a count of zero
# --------------------------------------------------------------------------
def test_an_empty_count_is_said():
    assert not drawn(COUNTS, **TABLE)[0].warnings
    holed = COUNTS.astype({"Oui": float})
    holed.loc[1, "Oui"] = np.nan
    info, _, _ = drawn(holed, **TABLE)
    assert "« Oui » de B" in info.warnings[0]
    assert "zéro" in info.warnings[0]


def test_a_group_without_any_count_is_said():
    more = pd.concat([COUNTS, pd.DataFrame({"Bras": ["C"]})])
    info, _, _ = drawn(more, **TABLE)
    assert info.groups == ["A", "B"]
    assert info.warnings == ["Sans aucune valeur, laissé(s) de côté : C"]


def test_the_rows_of_a_group_may_complete_each_other():
    info, _, _ = drawn(pd.DataFrame({
        "Bras": ["A", "A", "B", "B"], "Oui": [30, None, 12, None],
        "Non": [None, 6, None, 25]}), **TABLE)
    assert not info.warnings
    assert info.omnibus[2] == drawn(COUNTS, **TABLE)[0].omnibus[2]


def test_a_part_without_a_value_is_said():
    df = pd.DataFrame({"Type": list("ABC"), "n": [5, 3, None],
                       "m": [1, None, 4]})
    parts = dict(plot_type="parts", group="Type")
    assert "« n » de C" in drawn(df, **parts, y=["n", "m"])[0].warnings[0]
    info, _, _ = drawn(df, **parts, y=["n"])
    assert info.warnings == ["Sans aucune valeur, laissé(s) de côté : C"]


# --------------------------------------------------------------------------
# What is no count is not hidden by the row it is added to
# --------------------------------------------------------------------------
@pytest.mark.parametrize("first, second", [(-1, 31), (14.5, 15.5)])
def test_no_test_on_what_only_adds_up_to_counts(first, second):
    df = pd.DataFrame({"Bras": ["A", "A", "B"], "Oui": [first, second, 12],
                       "Non": [3, 3, 25]})
    info, _, spec = drawn(df, **TABLE)
    assert "entiers positifs" in info.warnings[0]
    assert not info.omnibus and not info.comparisons
    assert not info.contingency
    assert not script.check(script.build(spec, df, "essai"), "essai").error


def test_parts_that_only_add_up_to_counts_get_no_interval():
    df = pd.DataFrame({"Type": list("AAB"), "n": [1.5, 2.5, 3]})
    info, _, _ = drawn(df, plot_type="parts", group="Type", y=["n"],
                       parts_counts=True)
    assert "entiers" in info.warnings[0]


def test_the_column_naming_the_groups_is_not_counted():
    whole = drawn(COUNTS, **TABLE)[0]
    info, _, spec = drawn(COUNTS, **{**TABLE, "y": ["Bras", "Oui", "Non"]})
    assert info.series == ["Oui", "Non"]
    assert info.omnibus[2] == whole.omnibus[2]
    outcome = script.check(script.build(spec, COUNTS, "essai"), "essai")
    assert not outcome.error and not outcome.different


# --------------------------------------------------------------------------
# A curve the points do not determine
# --------------------------------------------------------------------------
def all_or_none():
    x = np.repeat([1.0, 2, 3, 4, 5, 6], 2)
    noise = np.tile([-0.5, 0.5], 6)
    return x, np.where(x < 3.5, 10.0, 90.0) + noise


def test_an_undetermined_curve_is_said_and_exported():
    x, y = all_or_none()
    found = fitting.fit(x, y, "hill4_log")
    assert found.ok and "Hill" in found.loose
    assert "ambigu" in found.note and "Hill" in found.note
    assert not np.isfinite(found.stderr["Hill"]) \
        or found.stderr["Hill"] > 10 * abs(found.params["Hill"])
    df = pd.DataFrame({"dose": x, "effet": y})
    info, _, spec = drawn(df, plot_type="scatter", x="dose", y=["effet"],
                          fit_model="hill4_log")
    assert "ambigu" in " ".join(info.warnings)
    outcome = script.check(script.build(spec, df, "essai"), "essai")
    assert not outcome.error and not outcome.different


def test_a_plateau_never_reached_is_said():
    """Its best value may be minus thirty thousand, give or take millions."""
    rng = np.random.default_rng(5)
    x = np.repeat(np.arange(1.0, 7), 2)
    seen = 0
    for _ in range(60):
        y = 60 * x / (2 + x) + rng.normal(0, 2, x.size)
        found = fitting.fit(x, y, "hill4")
        if found.ok and found.stderr["Bas"] > 1000 * max(
                abs(found.params["Bas"]), 10):
            seen += 1
            assert "Bas" in found.loose
    assert seen


def test_a_determined_curve_is_not_called_ambiguous():
    rng = np.random.default_rng(8)
    x = np.repeat(np.linspace(0, 6, 9), 3)
    y = 5 + 90 / (1 + 10 ** ((3 - x) * 1.1)) + rng.normal(0, 4, x.size)
    found = fitting.fit(x, y, "hill4_log")
    assert found.ok and not found.loose and not found.note
    # nor a slope that is not different from zero
    flat = fitting.fit(x, 50 + rng.normal(0, 4, x.size), "linear")
    assert not flat.loose


# --------------------------------------------------------------------------
# The rest
# --------------------------------------------------------------------------
def test_a_single_value_has_no_sd():
    out, _ = transforms.aggregate_replicates(
        pd.DataFrame({"g": ["A", "A", "B"], "v": [1.0, 3.0, 5.0]}),
        transforms.Params(columns=["v"], group="g"))
    assert np.isnan(out["v SD"][1]) and np.isnan(out["v SEM"][1])
    assert out["v SD"][0] == pytest.approx(np.sqrt(2))


def test_infinite_values_are_left_out_whatever_another_plot_chose():
    df = pd.DataFrame({"g": list("AABB"), "v": [1.0, np.inf, 2.0, 3.0]})
    for field in ("auc_subject", "volcano_subject", "interp_label"):
        spec, clean = guards.usable(
            PlotSpec(group="g", y=["v"], **{field: "v"}), df, said := [])
        assert np.isnan(clean["v"][1]) and "« v »" in said[0]


@pytest.mark.parametrize("fields", [{}, {"horizontal": True}])
def test_small_ticks_between_groups_do_not_freeze_the_drawing(fields):
    df = pd.DataFrame({"g": list("AABB"), "v": [1.0, 2.0, 2.0, 3.0]})
    limit = "ymax" if fields else "xmax"
    start = time.perf_counter()
    info, figure, spec = drawn(df, plot_type="box", group="g", y=["v"],
                               minor_ticks=True, **{limit: 1e6}, **fields)
    figure.canvas.draw()
    assert time.perf_counter() - start < 5
    names, values = figure.axes[0].xaxis, figure.axes[0].yaxis
    if fields:
        names, values = values, names
    assert not len(names.get_minorticklocs())
    assert len(values.get_minorticklocs())
    outcome = script.check(script.build(spec, df, "essai"), "essai")
    assert not outcome.error


@pytest.mark.parametrize("label", list(demo.EXAMPLES))
def test_every_type_chosen_on_every_example_can_be_saved(
        label, shared_window, tmp_path):
    """The settings the window finds by itself must fit in the file: one of
    numpy's own booleans made the project impossible to save."""
    window = shared_window
    window.load_example(label)
    path = str(tmp_path / "essai.plotea")
    for button in window.inspector.type_buttons.buttons():
        button.click()
        kinds = {type(v) for v in window.current_spec().to_dict().values()}
        assert not [k for k in kinds if k.__module__ == "numpy"], kinds
        window.project.write_to(path)


def test_a_number_of_numpys_does_not_stop_the_saving(tmp_path):
    window_free = project.Project()
    window_free.add_plot(PlotSpec(name="G", show_legend=np.bool_(False),
                                  ymax=np.float64(3)))
    path = window_free.write_to(str(tmp_path / "essai.plotea"))
    again = project.Project.load(path)
    assert again.plots[0].show_legend is False and again.plots[0].ymax == 3


# --------------------------------------------------------------------------
# Tables of thousands of rows
# --------------------------------------------------------------------------
def many(count, each=3):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "g": np.repeat([f"gene{i}" for i in range(count)], each),
        "v": rng.normal(10, 2, each * count),
        "e": rng.integers(0, 2, each * count)})


@pytest.mark.parametrize("kind", ["bar", "box", "violin", "line", "scatter",
                                  "histogram", "survival", "contingency",
                                  "parts", "paired"])
def test_ten_thousand_genes_do_not_freeze_the_window(kind):
    start = time.perf_counter()
    info, _, _ = drawn(many(10_000), plot_type=kind, group="g", x="v",
                       y=[] if kind == "survival" else ["v"], event_col="e",
                       stats_enabled=True)
    assert time.perf_counter() - start < 5
    assert "10000 groupes" in info.warnings[-1]
    assert "Volcan" in info.warnings[-1]


@pytest.mark.parametrize("kind", ["bar", "survival", "contingency"])
def test_too_many_pairs_are_refused_not_the_control(kind):
    fields = dict(plot_type=kind, group="g", x="v", event_col="e",
                  y=[] if kind != "bar" else ["v"], stats_enabled=True,
                  design="independent")
    if kind == "contingency":
        fields["subgroup"] = "e"
    df = many(80, 4)
    info, _, _ = drawn(df, **fields)
    assert not info.comparisons
    assert "3160 comparaisons" in " ".join(info.warnings)
    if kind == "survival":                # always two by two
        assert info.omnibus and "contrôle" not in " ".join(info.warnings)
        return
    info, _, _ = drawn(df, **fields, stats_mode="vs_control",
                       stats_control="gene0")
    assert "comparaisons deux" not in " ".join(info.warnings)
    assert info.comparisons


def test_a_heat_map_still_takes_thousands_of_rows():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(2000, 4)),
                      columns=list("abcd"))
    df["g"] = [f"gene{i}" for i in range(2000)]
    info, _, _ = drawn(df, plot_type="heatmap", group="g", y=list("abcd"))
    assert not [w for w in info.warnings if "groupes" in w]
