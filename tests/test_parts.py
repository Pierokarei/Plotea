"""Parts of a whole: the shares, how sure one is of them, and whether they
are those a theory foretells."""
import os

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Wedge

from plotea.core import (
    analysis_report,
    demo,
    methods,
    parts,
    plotting,
    results,
)
from plotea.core.dataset import Dataset
from plotea.core.plotspec import PlotSpec
from plotea.core.pzfx import read_pzfx

DATA = os.path.join(os.path.dirname(__file__), "data", "prism")
CELLS = pd.DataFrame({"Type": ["T", "B", "NK", "Mono"],
                      "Sang": [50.5, 20.0, 9.5, 20.0],
                      "Rate": [30.0, 60.0, 1.0, 9.0]})


def drawn(df, **fields):
    fields = {"plot_type": "parts", "group": "Type", "y": ["Sang"], **fields}
    spec = PlotSpec(**fields)
    figure = Figure(figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4))
    info = plotting.render(figure, spec, df)
    return info, figure.axes[0], spec


def written(ax) -> list:
    """What is written on the figure: matplotlib adds empty texts."""
    return [t for t in ax.texts if t.get_text()]


def peas(**fields):
    table = demo.peas()
    return drawn(table.df, **{**table.meta["plot"], **fields})


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------
def test_mendels_peas_follow_his_law():
    """Mendel 1866: 315, 108, 101 and 32 peas against 9 : 3 : 3 : 1, the
    textbook example, chi-square 0.470 on 3 degrees of freedom, P = 0.925."""
    info, _, _ = peas()
    name, stat, p = info.omnibus
    assert name == "Khi² d'ajustement"
    assert (round(stat, 3), round(p, 3)) == (0.470, 0.925)
    assert [r["Attendu"] for r in info.parts] == [312.75, 104.25, 104.25,
                                                  34.75]
    assert not info.warnings


def test_the_test_is_scipys():
    rng = np.random.default_rng(3)
    for k in (3, 5):
        counts = rng.integers(5, 60, k)
        shares = rng.uniform(1, 4, k)
        stat, p = parts.goodness(counts, shares)
        alone = sps.chisquare(counts, shares / shares.sum() * counts.sum())
        assert (stat, p) == pytest.approx((alone.statistic, alone.pvalue))
    stat, p = parts.goodness([3, 17], [1, 1])
    assert np.isnan(stat)
    assert p == pytest.approx(2 * sps.binom.cdf(3, 20, .5))
    # three quarters against one: 9 of 20 is far too few
    assert parts.goodness([9, 11], [3, 1])[1] == pytest.approx(
        sps.binomtest(9, 20, .75).pvalue)


def test_wilsons_interval_is_scipys():
    for count, total in ((0, 12), (3, 12), (12, 12), (315, 556)):
        low, high = parts.share_interval(count, total)
        alone = sps.binomtest(count, total).proportion_ci(method="wilson")
        assert (low, high) == pytest.approx((alone.low, alone.high),
                                            abs=1e-12)


def test_equal_shares_when_nothing_says_otherwise():
    info, _, spec = peas(parts_expected="")
    assert [r["Attendu"] for r in info.parts] == [139] * 4
    assert info.omnibus[2] < 1e-50
    assert "equal shares" in methods.methods_text(spec, info, "en")


def test_two_parts_take_the_binomial_test():
    df = pd.DataFrame({"Type": ["mâle", "femelle"], "n": [3, 17]})
    info, _, spec = drawn(df, y=["n"], parts_counts=True, parts_test=True)
    assert info.omnibus[0] == "Test binomial exact"
    assert info.omnibus[2] == pytest.approx(.002577, abs=1e-6)
    assert "binomial" in methods.methods_text(spec, info, "en")
    assert any("Test binomial exact: p = " in line
               for line in results.headline(info, spec))


def test_subjects_are_counted_without_a_value():
    df = pd.DataFrame({"Type": list("abacab") + [None], "x": [1.0] * 7})
    info, _, _ = drawn(df, y=[], parts_test=True)
    assert [(r["Partie"], r["Effectif"]) for r in info.parts] == [
        ("a", 3), ("b", 2), ("c", 1)]
    assert any("inférieur à 5" in w for w in info.warnings)


def test_a_theory_beside_each_subject():
    df = pd.DataFrame({"Type": list("aab") + ["c"] * 5,
                       "t": [2, 2, 1] + [1] * 5})
    info, _, _ = drawn(df, y=[], parts_test=True, parts_expected="t")
    assert [r["Attendu"] for r in info.parts] == [4, 2, 2]


def test_expected_values_of_the_same_name_add_up_too():
    df = pd.DataFrame({"Type": ["a", "b", "a", "c"], "n": [10, 20, 10, 20],
                       "t": [1, 2, 3, 4]})
    info, _, _ = drawn(df, y=["n"], parts_counts=True, parts_test=True,
                       parts_expected="t")
    assert [r["Attendu"] for r in info.parts] == [24, 12, 24]


def test_rows_of_the_same_name_add_up():
    df = pd.concat([CELLS, CELLS]).sample(frac=1, random_state=2)
    twice = {r["Partie"]: r["Part (%)"] for r in drawn(df)[0].parts}
    once = {r["Partie"]: r["Part (%)"] for r in drawn(CELLS)[0].parts}
    assert twice == pytest.approx(once)


# --------------------------------------------------------------------------
# What is not known is not made up
# --------------------------------------------------------------------------
def test_percentages_get_neither_interval_nor_test():
    info, _, _ = drawn(CELLS, parts_test=True)
    assert "IC95 bas" not in info.parts[0] and not info.omnibus
    assert any("Ce sont des effectifs" in w for w in info.warnings)
    info, _, _ = drawn(CELLS, parts_counts=True)          # 50.5 is no count
    assert "IC95 bas" not in info.parts[0]
    assert any("nombres entiers" in w for w in info.warnings)


@pytest.mark.parametrize("values, words", [
    ([5, -1, 2, 2], "négative"), ([0, 0, 0, 0], "nul"),
    ([None] * 4, "nul")])
def test_what_cannot_be_a_share_is_refused(values, words):
    info, _, _ = drawn(CELLS.assign(Sang=pd.array(values, dtype="Float64")
                                    .to_numpy(float, na_value=np.nan)))
    assert not info.parts and words in info.warnings[0]


@pytest.mark.parametrize("theory", [[9, 3, 3, 0], [9, 3, 3, np.nan]])
def test_every_part_needs_an_expected_value(theory):
    df = demo.peas().df.copy()
    df["Attendu"] = theory
    settings = demo.peas().meta["plot"]
    info, _, _ = drawn(df, **settings)
    assert info.parts and not info.omnibus
    assert any("supérieure à zéro" in w for w in info.warnings)


def test_one_whole_at_a_time_is_compared():
    df = demo.peas().df
    info, _, _ = peas(y=list(df.columns[1:]))
    assert not info.omnibus and any("une seule colonne" in w
                                    for w in info.warnings)


@pytest.mark.parametrize("values, counted", [
    ([315, 108, 32], True), ([40, 35, 25], False), ([1.5, 2, 3], False),
    ([3, -1, 4], False), ([5], False)])
def test_counts_are_told_from_percentages(values, counted):
    assert parts.looks_counted(pd.Series(values)) == counted


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def test_a_pie_starts_at_noon_and_goes_clockwise():
    info, ax, _ = drawn(CELLS, custom_colors={"B": "#123456"})
    wedges = [p for p in ax.patches if isinstance(p, Wedge)]
    ends = [(w.theta2 - 90) % 360 for w in wedges]
    assert ends == pytest.approx([0, 360 - 181.8, 360 - 253.8, 360 - 288])
    assert plotting.mpl.colors.to_hex(wedges[1].get_facecolor()) == "#123456"
    assert [t.get_text() for t in written(ax)] == ["50.5 %", "20.0 %", "9.5 %",
                                                   "20.0 %"]
    assert info.series == ["T", "B", "NK", "Mono"]


def test_a_label_sits_on_its_part():
    _, ax, _ = drawn(CELLS, y=["Rate"])
    wedges = [p for p in ax.patches if isinstance(p, Wedge)]
    for i, (wedge, text) in enumerate(zip(wedges, written(ax))):
        x, y = text.get_position()
        angle = np.degrees(np.arctan2(y, x)) % 360
        low, high = wedge.theta1 % 360, wedge.theta1 % 360 + \
            wedge.theta2 - wedge.theta1
        assert low <= angle <= high or low <= angle + 360 <= high
        assert (np.hypot(x, y) > 1) == (i == 2)      # 1 % has no room inside


@pytest.mark.parametrize("fields", [
    {}, {"width_mm": 180.0}, {"height_mm": 150.0},
    {"y": ["Sang", "Rate"], "width_mm": 120.0}], ids=str)
def test_the_legend_stays_in_the_figure_and_the_pie_round(fields):
    """The disc's frame used to shrink after the layout, and pushed the
    legend out of the page."""
    ax = drawn(CELLS.assign(Type=["Lymphocytes T CD4", "B", "NK", "M"]),
               **fields)[1]
    figure = ax.figure
    FigureCanvasAgg(figure).draw()
    box = ax.get_legend().get_window_extent()
    assert 0 <= box.x0 and box.x1 <= figure.bbox.x1
    # the discs take the room there is, one way or the other
    discs = [p.get_window_extent() for p in ax.patches]
    wide = max(d.x1 for d in discs) - min(d.x0 for d in discs)
    high = max(d.y1 for d in discs) - min(d.y0 for d in discs)
    assert wide > .6 * (box.x0 - ax.bbox.x0) or high > .7 * figure.bbox.y1
    across = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
    assert across[1][0] - across[0][0] == pytest.approx(
        across[2][1] - across[0][1])
    for text in ax.texts:
        there = text.get_window_extent()
        assert there.y0 >= 0 and there.y1 <= figure.bbox.y1


def test_several_columns_make_several_pies():
    info, ax, _ = drawn(CELLS, y=["Sang", "Rate"], parts_labels="none")
    wedges = [p for p in ax.patches if isinstance(p, Wedge)]
    assert sorted({w.center[0] for w in wedges}) == [0, plotting.PIE_STEP]
    assert [t.get_text() for t in written(ax)] == ["Sang", "Rate"]
    assert len(ax.get_legend().get_texts()) == 4
    assert [r["Colonne"] for r in info.parts] == ["Sang"] * 4 + ["Rate"] * 4


def test_stacked_bars_reach_a_hundred():
    _, ax, _ = drawn(CELLS, y=["Sang", "Rate"], parts_view="bar",
                     parts_labels="both", log_y=True)
    tops = {}
    for bar in ax.patches:
        x = round(bar.get_x() + bar.get_width() / 2)
        tops[x] = max(tops.get(x, 0), bar.get_y() + bar.get_height())
    assert tops == pytest.approx({0: 100, 1: 100})
    assert ax.get_yscale() == "linear"
    assert ax.texts[0].get_text() == "50.5 (50.5 %)"
    assert len(ax.texts) == 7                   # 1 % has no room for its own


def test_the_report_says_what_was_expected():
    info, _, spec = peas()
    assert ("Répartition attendue", "Attendu") in \
        analysis_report.settings(spec, info)
    assert "Parties" in [title for title, _, _ in results.tables(info)]
    text = methods.methods_text(spec, info, "en")
    assert "chi-square = 0.47, 3 degrees of freedom, P = 0.925" in text
    assert "56.25 % : 18.75 %" in text and "(n = 556)" in text


# --------------------------------------------------------------------------
# From the file to the window
# --------------------------------------------------------------------------
def test_prisms_table_is_drawn():
    """GraphPad's own example: the same peas."""
    result = read_pzfx(os.path.join(DATA, "parts_of_whole.pzfx"))
    table = result.tables[0]
    assert result.notes == []
    assert table.plot["plot_type"] == "parts" and table.plot["parts_counts"]
    info = plotting.render(Figure(), PlotSpec(**table.plot),
                           table.dataset.df)
    assert [r["Effectif"] for r in info.parts] == [315, 108, 101, 32]
    assert not info.warnings


def test_choosing_the_type_finds_the_columns(window):
    ds = window.project.add_dataset(Dataset("Pois", demo.peas().df))
    window.data_panel.set_datasets(window.project.datasets,
                                   window.project.datasets.index(ds))
    spec = window.project.add_plot(PlotSpec(name="P", dataset="Pois"))
    window._sync_tabs(window.project.plots.index(spec))
    button = next(b for b in window.inspector.type_buttons.buttons()
                  if b.property("plot_type") == "parts")
    button.click()
    window._render_now()
    assert (spec.group, spec.y, spec.parts_counts) == \
        ("Pois", ["Nombre de pois"], True)
    panel, table = window.inspector, window.stats_panel
    assert panel.cmb_parts_expected.isHidden()
    panel.chk_parts_test.setChecked(True)
    assert not panel.cmb_parts_expected.isHidden()
    panel.cmb_parts_expected.setCurrentText("Attendu")
    window._render_now()
    assert window.canvas.last_info.omnibus[1] == pytest.approx(.470, abs=1e-3)
    assert table.tabs.isTabVisible(table.tabs.indexOf(table.parts))
    assert table.parts.rowCount() == 4
