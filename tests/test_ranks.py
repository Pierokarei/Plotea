"""Friedman and Spearman: small numbers, where p is counted.

With the numbers biology works with, the usual approximations are far off -
Spearman's gives p = 0 for five points in order. Here every arrangement is
enumerated independently and the p-values must agree, ties included.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from matplotlib.figure import Figure

from plotea.core import demo, methods, ranks, results
from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import render


# --------------------------------------------------------------------------
# Friedman
# --------------------------------------------------------------------------
def test_friedman_gives_the_tabulated_p_values():
    """Friedman's own tables (JASA 1937): three subjects who all rank three
    conditions alike, p = 0.028; four subjects, 6.5 is p = 0.042."""
    found = ranks.friedman(np.array([[1, 2, 3]] * 3))
    assert found["stat"] == pytest.approx(6.0) and found["exact"]
    assert found["p"] == pytest.approx(1 / 36)
    four = ranks.friedman(np.array([[1, 2, 3]] * 3 + [[1, 3, 2]]))
    assert four["stat"] == pytest.approx(6.5)
    assert four["p"] == pytest.approx(0.042, abs=5e-4)


@pytest.mark.parametrize("shape", [(4, 3), (5, 3), (3, 4), (2, 5)])
@pytest.mark.parametrize("ties", [False, True])
def test_friedman_counts_every_arrangement(shape, ties):
    grid = np.random.default_rng(sum(shape)).normal(size=shape)
    if ties:
        grid = np.round(grid)
    rows = np.array([sps.rankdata(r) for r in grid])
    seen = (rows.sum(axis=0) ** 2).sum()
    orders = [list(itertools.permutations(r)) for r in rows]
    beyond = [(np.sum(c, axis=0) ** 2).sum() >= seen - 1e-9
              for c in itertools.product(*orders)]
    found = ranks.friedman(grid)
    assert found["exact"] and found["p"] == pytest.approx(np.mean(beyond))
    assert found["stat"] == pytest.approx(
        sps.friedmanchisquare(*grid.T).statistic)


def test_friedman_approximates_what_cannot_be_counted():
    grid = np.random.default_rng(1).normal(size=(30, 6))
    found, expected = ranks.friedman(grid), sps.friedmanchisquare(*grid.T)
    assert not found["exact"]
    assert found["p"] == pytest.approx(expected.pvalue)


def test_friedman_is_exact_wherever_prism_is():
    """(conditions!)^subjects up to 10^9."""
    rng = np.random.default_rng(2)
    for n, k in ((11, 3), (6, 4), (4, 5), (3, 6), (2, 7)):
        assert ranks.friedman(rng.normal(size=(n, k)))["exact"], (n, k)


def test_dunn_after_friedman_is_its_textbook_z():
    """Without ties: difference of mean ranks over sqrt(k(k+1)/6n)."""
    grid = np.random.default_rng(4).normal(size=(7, 4))
    paired = {c: dict(enumerate(grid[:, i])) for i, c in enumerate("abcd")}
    mean = np.array([sps.rankdata(r) for r in grid]).mean(axis=0)
    comps = st.pairwise({c: grid[:, i] for i, c in enumerate("abcd")},
                        "friedman", "bonferroni", paired=paired)
    assert len(comps) == 6 and {c.test for c in comps} == {"Dunn"}
    for comp in comps:
        i, j = "abcd".index(comp.a), "abcd".index(comp.b)
        z = (mean[i] - mean[j]) / np.sqrt(4 * 5 / (6 * 7))
        assert comp.stat == pytest.approx(z)
        assert comp.p == pytest.approx(2 * sps.norm.sf(abs(z)))
        assert comp.p_adj == pytest.approx(min(6 * comp.p, 1))


def friedman_plot(df, **fields):
    spec = PlotSpec(**{"plot_type": "paired", "y": list(df.columns),
                       "stats_enabled": True, "stats_test": "friedman",
                       **fields})
    return spec, render(Figure(), spec, df)


def test_a_subject_missing_once_is_left_out_whole():
    df = pd.DataFrame(np.random.default_rng(5).normal(size=(8, 3)),
                      columns=["J0", "J7", "J14"])
    df.loc[2, "J7"] = np.nan
    spec, info = friedman_plot(df)
    alone = ranks.friedman(df.dropna().to_numpy())
    assert info.omnibus == ("Friedman", alone["stat"], alone["p"])
    assert {c.n_a for c in info.comparisons} == {7}
    head = " ".join(results.headline(info, spec))
    assert "7 sujets complets, p exact" in head
    text = methods.methods_text(spec, info, "en")
    assert "Friedman test followed by Dunn's test" in text
    assert "exact" in text and "7 subjects" in text


def test_two_conditions_are_sent_to_wilcoxon():
    df = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 3, 5, 4]})
    _spec, info = friedman_plot(df)
    assert not info.comparisons and "Wilcoxon" in " ".join(info.warnings)


# --------------------------------------------------------------------------
# Correlation
# --------------------------------------------------------------------------
@pytest.mark.parametrize("ties", [False, True])
def test_spearman_counts_every_permutation(ties):
    rng = np.random.default_rng(6)
    for n in (4, 6, 7):
        x, y = rng.normal(size=n), rng.normal(size=n)
        if ties:
            x, y = np.round(x), np.round(y)
            x[0], y[0] = 5, 5                      # never all equal
        a, b = sps.rankdata(x), sps.rankdata(y)
        seen = abs(np.corrcoef(a, b)[0, 1])
        beyond = [abs(np.corrcoef(a, q)[0, 1]) >= seen - 1e-12
                  for q in itertools.permutations(b)]
        found = ranks.correlation(x, y, "spearman")
        assert found["exact"]
        assert found["p"] == pytest.approx(np.mean(beyond))
        assert found["r"] == pytest.approx(sps.spearmanr(x, y).statistic)


def test_five_points_in_order_are_not_p_zero():
    found = ranks.correlation(range(5), range(5), "spearman")
    assert found["r"] == pytest.approx(1) and found["p"] == \
        pytest.approx(2 / 120)


def test_more_points_follow_scipy():
    rng = np.random.default_rng(7)
    x = rng.normal(size=40)
    y = x + rng.normal(size=40)
    pearson, spearman = (ranks.correlation(x, y, m)
                         for m in ("pearson", "spearman"))
    assert spearman["p"] == pytest.approx(sps.spearmanr(x, y).pvalue)
    expected = sps.pearsonr(x, y)
    assert (pearson["r"], pearson["p"]) == pytest.approx(expected)
    assert (pearson["low"], pearson["high"]) == pytest.approx(
        expected.confidence_interval())


def test_spearmans_interval_covers_and_is_not_given_below_eleven():
    rng = np.random.default_rng(8)
    rho = 0.6
    true = 6 / np.pi * np.arcsin(rho / 2)
    hits, draws = 0, 3000
    for _ in range(draws):
        x = rng.normal(size=25)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=25)
        found = ranks.correlation(x, y, "spearman")
        hits += found["low"] <= true <= found["high"]
    assert 0.93 < hits / draws < 0.965, hits / draws
    assert np.isnan(ranks.correlation(range(10), range(10),
                                      "spearman")["low"])


def test_nothing_is_said_of_a_constant():
    assert ranks.correlation([1, 2, 3], [4, 4, 4], "spearman") == {}


def test_it_stands_beside_the_points_without_a_curve():
    ds = demo.correlation()
    spec = PlotSpec(**{**ds.meta["plot"], "fit_model": "none",
                       "correlation": "spearman"})
    figure = Figure()
    info = render(figure, spec, ds.df)
    assert not info.fits and len(info.correlations) == 2
    row = info.correlations[0]
    part = ds.df[ds.df[spec.group] == row["Série"]]
    assert row["Valeur"] == pytest.approx(sps.spearmanr(
        part[spec.x], part[spec.y[0]]).statistic)
    drawn = " ".join(t.get_text() for t in figure.axes[0].texts)
    assert f"ρ = {row['Valeur']:.3f}" in drawn
    assert "Spearman" in methods.methods_text(spec, info, "fr")


def test_a_heat_map_of_spearman_coefficients():
    ds = demo.heatmap()
    spec = PlotSpec(**{**ds.meta["plot"], "heat_values": "spearman",
                       "heat_cluster": "none"})
    figure = Figure()
    render(figure, spec, ds.df)
    drawn = np.asarray(figure.axes[0].images[0].get_array())
    assert np.allclose(drawn, sps.spearmanr(ds.df[spec.y]).statistic)


# --------------------------------------------------------------------------
# Šidák
# --------------------------------------------------------------------------
def test_sidak_and_holm_sidak_follow_their_definitions():
    p = [0.04, 0.001, 0.02, 0.01]
    assert st.adjust(p, "sidak") == pytest.approx(
        [1 - (1 - v) ** 4 for v in p])
    # smallest first, over 4, 3, 2, 1 tests, never decreasing
    steps = np.maximum.accumulate([1 - (1 - v) ** m for v, m in
                                   zip(sorted(p), (4, 3, 2, 1))])
    assert st.adjust(p, "holm_sidak") == pytest.approx(
        [steps[3], steps[0], steps[2], steps[1]])
    # the second, over one test, may not fall below the first over two
    assert st.adjust([0.01, 0.011], "holm_sidak") == pytest.approx(
        [1 - 0.99 ** 2] * 2)
    # a tiny p keeps its digits
    assert st.adjust([1e-20, 1.0], "sidak") == pytest.approx([2e-20, 1.0],
                                                             rel=1e-9)


def test_sidak_holds_the_family_error_rate():
    p = np.random.default_rng(9).uniform(size=(20000, 5))
    wrong = np.mean([min(st.adjust(list(row), "sidak")) < 0.05
                     for row in p])
    assert 0.045 < wrong < 0.055, wrong
