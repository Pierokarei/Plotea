"""Bars, boxes and violins lying flat.

The brackets used to be drawn as for upright bars, across the figure, and
the titles and limits stayed on the axis they had left.
"""
import matplotlib

matplotlib.use("Agg")

import itertools

import numpy as np
import pytest
from matplotlib.figure import Figure

from plotea.core import demo, design, plotting
from plotea.core.plotspec import PlotSpec
from plotea.core.themes import get_theme

TYPES = ["bar", "box", "violin"]


def viability(**settings) -> PlotSpec:
    return PlotSpec(**{**demo.viability().meta["plot"], "horizontal": True,
                       **settings})


def drawn(spec, df=None):
    figure = Figure(figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4))
    info = plotting.render(figure, spec,
                           demo.viability().df if df is None else df)
    figure.draw_without_rendering()
    return figure.axes[0], info


def brackets(ax) -> list:
    """The four points of each bracket, narrowest groups first."""
    return [np.column_stack(line.get_data()) for line in ax.lines
            if line.get_zorder() == 20]


# --------------------------------------------------------------------------
# Brackets
# --------------------------------------------------------------------------
@pytest.mark.parametrize("plot_type", TYPES)
def test_brackets_stand_to_the_right_of_the_values(plot_type):
    ax, info = drawn(viability(plot_type=plot_type))
    found = brackets(ax)
    assert len(found) == len(info.comparisons) == 6
    highest = max(v.max() for v in info.stat_groups.values())
    for points in found:
        assert points[:, 0].min() > highest             # beyond the values
        # its two feet stand level with two groups
        assert set(points[:, 1]) <= {0.0, 1.0, 2.0, 3.0}
        assert points[0, 1] != points[-1, 1]
    assert ax.get_xlim()[1] >= max(p[:, 0].max() for p in found)
    # the axis of the groups keeps their scale
    low, high = ax.get_ylim()
    assert low > -1.5 and high < 4.5


@pytest.mark.parametrize("style", ["stars", "pvalue", "both"])
def test_brackets_and_their_texts_do_not_meet(style):
    ax, _ = drawn(viability(stats_format=style, stats_hide_ns=False))
    renderer = ax.figure._get_renderer()
    texts = [t.get_window_extent(renderer) for t in ax.texts]
    assert len(texts) == 6
    for a, b in itertools.combinations(texts, 2):
        assert not a.overlaps(b)
    frame = ax.figure.bbox
    assert all(t.x1 <= frame.x1 + 1 for t in texts)


def test_a_text_stops_short_of_the_next_bracket():
    spec = viability(xlabel="Viabilité (%)", ylabel="Traitement")
    figure = Figure(figsize=get_theme("Nature").figsize("single"))
    plotting.render(figure, spec, demo.viability().df)
    figure.draw_without_rendering()
    ax = figure.axes[0]
    checked = 0
    for text, own in zip(ax.texts, brackets(ax)):
        box = text.get_window_extent()
        for other in brackets(ax):
            points = ax.transData.transform(other)
            if other[0, 0] > own[0, 0] and points[:, 1].min() < box.y1 \
                    and points[:, 1].max() > box.y0:
                checked += 1
                assert box.x1 < points[:, 0].min()
    assert checked >= 4


def test_the_same_brackets_as_upright():
    flat, _ = drawn(viability())
    up, _ = drawn(viability(horizontal=False))
    pairs = [sorted((p[0, 1], p[-1, 1])) for p in brackets(flat)]
    assert pairs == [sorted((p[0, 0], p[-1, 0])) for p in brackets(up)]
    assert [t.get_text() for t in flat.texts] == \
        [t.get_text() for t in up.texts]


@pytest.mark.parametrize("name", ["two_factor", "paired", "contingency"])
def test_what_stays_upright_keeps_upright_brackets(name):
    """The setting may be left over from another type of plot."""
    ds = getattr(demo, name)()
    settings = {**ds.meta["plot"], "stats_enabled": True,
                "stats_hide_ns": False}
    if name == "two_factor":
        settings["stats_test"] = "student"
    shapes = []
    for horizontal in (False, True):
        spec = PlotSpec(**{**settings, "horizontal": horizontal})
        assert not spec.lies_flat
        ax, _ = drawn(spec, ds.df)
        shapes.append(brackets(ax))
        names = [t.get_text() for t in ax.get_xticklabels()]
        shapes[-1].append(names)
    assert shapes[0][-1] == shapes[1][-1]
    assert len(shapes[0]) > 1
    for a, b in zip(shapes[0][:-1], shapes[1][:-1]):
        np.testing.assert_allclose(a, b)


def test_a_flat_axis_is_not_cut():
    _, info = drawn(viability(y_break=True, y_break_from=0.5,
                              y_break_to=1.5))
    assert not info.broken and "indisponible" in " ".join(info.warnings)


# --------------------------------------------------------------------------
# Titles and limits follow the values
# --------------------------------------------------------------------------
def test_turning_twice_changes_nothing():
    spec = viability(xmin=1.0, ymax=5.0, log_x=True)
    before = spec.to_dict()
    spec.turn_axes()
    assert (spec.xlabel, spec.ymin, spec.xmax, spec.log_y) == \
        ("Viabilité (%)", 1.0, 5.0, True)
    spec.turn_axes()
    assert spec.to_dict() == before


def test_the_guided_choice_titles_a_flat_plot_right():
    ds = demo.viability()
    plan = design.Plan(settings={
        "group": "Lignée", "subgroup": "", "y": ["Viabilité"],
        "xlabel": "Lignée", "ylabel": "Viabilité"})
    spec = viability(xlabel="Viabilité (%)", ylabel="Traitement")
    design.apply(spec, plan)
    assert (spec.xlabel, spec.ylabel) == ("Viabilité", "Lignée")
    assert ds.df is not None


@pytest.fixture
def bars(window):
    window.load_example("Viabilité cellulaire (barres, stats)")
    return window


@pytest.mark.gui
def test_the_checkbox_turns_titles_and_limits(bars):
    spec, panel = bars.current_spec(), bars.inspector
    spec.ymax = 250.0
    bars._sync_inspector()
    panel.chk_horiz.setChecked(True)
    assert (spec.xlabel, spec.ylabel) == ("Viabilité (%)", "Traitement")
    assert (spec.xmax, spec.ymax) == (250.0, None)
    assert panel.txt_xlabel.text() == "Viabilité (%)"
    assert panel.f_xmax.value() == 250.0
    # another setting then leaves them where they are
    panel.chk_baredge.toggle()
    assert spec.xlabel == "Viabilité (%)"
    panel.chk_horiz.setChecked(False)
    assert (spec.xlabel, spec.ylabel) == ("Traitement", "Viabilité (%)")
    assert spec.ymax == 250.0 and spec.xmax is None


def choose(window, plot_type):
    for button in window.inspector.type_buttons.buttons():
        if button.property("plot_type") == plot_type:
            button.click()


@pytest.mark.gui
def test_titles_follow_from_one_type_to_another(bars):
    spec, panel = bars.current_spec(), bars.inspector
    panel.chk_horiz.setChecked(True)
    choose(bars, "box")
    assert spec.lies_flat and spec.xlabel == "Viabilité (%)"
    # the box can be put upright again: its checkbox was greyed out
    assert panel.chk_horiz.isEnabled() and not panel.chk_horiz.isHidden()
    choose(bars, "paired")
    assert not spec.lies_flat and panel.chk_horiz.isHidden()
    assert spec.xlabel == "Traitement"
    choose(bars, "violin")
    assert spec.lies_flat and spec.ylabel == "Traitement"
    panel.chk_horiz.setChecked(False)
    assert not spec.lies_flat and spec.xlabel == "Traitement"


@pytest.mark.gui
def test_two_factors_stay_upright_and_say_so(bars):
    spec, panel = bars.current_spec(), bars.inspector
    panel.chk_horiz.setChecked(True)
    panel.cmb_subgroup.setCurrentText("Lignée")
    assert not spec.lies_flat and spec.xlabel == "Traitement"
    assert not panel.chk_horiz.isEnabled() and panel.chk_horiz.toolTip()
    panel.cmb_subgroup.setCurrentIndex(0)
    assert spec.lies_flat and spec.xlabel == "Viabilité (%)"
    assert panel.chk_horiz.isEnabled() and not panel.chk_horiz.toolTip()


@pytest.mark.gui
def test_columns_chosen_for_another_table_are_titled_right(bars):
    bars.inspector.chk_horiz.setChecked(True)
    spec = bars.current_spec()
    ds = demo.expression()
    bars._auto_map(spec, ds)
    assert spec.lies_flat
    assert (spec.xlabel, spec.ylabel) == (spec.y[0], spec.group)
