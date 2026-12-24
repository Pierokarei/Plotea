"""Several measures of each subject: cells of a mouse, wells of a culture.

The subject is what was treated. The model is checked against a published
table, against the t test and the ANOVA it becomes when every subject gave
as many measures, against the general mixed model, and by the rate of its
false alarms; then what is drawn, said, asked, imported and exported.
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from scipy import stats as sps
from scipy.linalg import block_diag

from plotea.core import (
    analysis_report,
    demo,
    design,
    methods,
    mixed,
    plotting,
    pzfx,
    script,
)
from plotea.core.design import Answers, advise
from plotea.core.plotspec import PlotSpec

#: Wing length of mosquitoes: three cages, four females of each, both wings
#: (Sokal and Rohlf, Biometry, box 10.1).
CAGES = {"1": [(58.5, 59.5), (77.8, 80.9), (84.0, 83.6), (70.1, 68.3)],
         "2": [(69.8, 69.8), (56.0, 54.5), (50.7, 49.3), (63.8, 65.8)],
         "3": [(56.6, 57.5), (77.8, 79.2), (69.9, 69.2), (62.1, 64.5)]}


def cells(groups=3, mice=4, seed=1, same=0, between=2.0, step=2.0):
    """Cells of several mice; `same` measures of each, or 3 to 12."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(groups):
        for m in range(mice):
            own = 20 + step * g + rng.normal(0, between)
            for v in rng.normal(own, 2, same or rng.integers(3, 13)):
                rows.append((f"g{g}", f"g{g}m{m}", round(float(v), 2)))
    return pd.DataFrame(rows, columns=["Dose", "Souris", "Aire"])


def spec_of(plot_type="bar", **settings):
    return PlotSpec(**{"name": "n", "plot_type": plot_type, "group": "Dose",
                       "y": ["Aire"], "stats_enabled": True,
                       "stats_pair_by": "Souris", "design": "nested",
                       "stats_hide_ns": False, **settings})


def drawn(df, plot_type="bar", **settings):
    figure = Figure()
    return figure, plotting.render(figure, spec_of(plot_type, **settings), df)


def dots(figure, flat=False):
    """(the measures of each subject, the mean of each)."""
    drawn = [c for c in figure.axes[0].collections
             if isinstance(c, PathCollection)]
    small = min(c.get_sizes()[0] for c in drawn)

    def places(c):
        return np.asarray(c.get_offsets())[:, ::-1 if flat else 1]
    return ([places(c) for c in drawn if c.get_sizes()[0] == small],
            np.concatenate([places(c) for c in drawn
                            if c.get_sizes()[0] > small]))


def by_subject(df) -> dict:
    return {g: {m: v["Aire"].to_numpy() for m, v in part.groupby("Souris")}
            for g, part in df.groupby("Dose")}


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
def test_the_published_example_of_sokal_and_rohlf():
    found = mixed.nested({c: dict(enumerate(v)) for c, v in CAGES.items()})
    test = found["effects"][0][1]
    assert test["F"] == pytest.approx(1.741, abs=5e-4)
    assert (test["df"], round(test["ddf"], 6)) == (2, 9)
    between, within = (v for _, v in found["variances"])
    assert found["share"] == pytest.approx(between / (between + within))
    assert within == pytest.approx(1.3017, abs=5e-5)
    assert (within + 2 * between) / within == pytest.approx(146.88, abs=5e-3)


@pytest.mark.parametrize("groups", [2, 4])
def test_as_many_measures_each_gives_the_test_of_the_means(groups):
    for seed in range(8):
        df = cells(groups, 5, seed, same=6, between=3)
        found = mixed.nested(by_subject(df))
        assert found["variances"][0][1] > 0
        means = [[v.mean() for v in part.values()]
                 for part in by_subject(df).values()]
        F, p = sps.f_oneway(*means)
        test = found["effects"][0][1]
        assert test["F"] == pytest.approx(F, rel=1e-6)
        assert test["p"] == pytest.approx(p, rel=1e-6)
        if groups == 2:
            pair = mixed.compare(found, "g0", "g1")
            assert pair["p"] == pytest.approx(
                sps.ttest_ind(*means).pvalue, rel=1e-6)


def test_it_is_the_general_mixed_model():
    """Same variances, likelihood and p as the engine that keeps every
    matrix, whatever the number of measures."""
    compared = 0
    for seed in range(16):
        df = cells(2 + seed % 3, 3 + seed % 4, seed, between=seed % 4)
        levels = pd.factorize(df["Dose"])[0]
        k = levels.max() + 1
        x = np.column_stack([np.ones(k), mixed._sum_coding(k)])[levels]
        model = mixed.fit(df["Aire"].to_numpy(), x, df["Souris"].to_numpy())
        test = mixed.kenward_roger(model, np.eye(k)[1:])
        found = mixed.nested(by_subject(df))
        if model["variances"][0] < 0:
            assert found["variances"][0][1] == 0 == found["share"]
            continue
        compared += 1
        mine = found["effects"][0][1]
        for key in ("F", "ddf", "p"):
            assert mine[key] == pytest.approx(test[key], rel=1e-5), key
        assert found["model"]["loglik"] == pytest.approx(model["loglik"])
        assert [v for _, v in found["variances"]] == pytest.approx(
            list(model["variances"]), rel=1e-4, abs=1e-5)
    assert 8 < compared < 16


def likelihood(groups, between, noise):
    """The restricted likelihood, written as in the textbooks."""
    blocks, x, y = [], [], []
    for i, subjects in enumerate(groups.values()):
        for values in subjects.values():
            m = len(values)
            blocks.append(noise * np.eye(m) + between)
            x += [np.eye(len(groups))[i]] * m
            y += list(values)
    x, y = np.array(x), np.array(y)
    with np.errstate(all="ignore"):       # raised for nothing on some Macs
        v = np.linalg.inv(block_diag(*blocks))
        a = x.T @ v @ x
        left = y - x @ np.linalg.solve(a, x.T @ v @ y)
        return 0.5 * (np.linalg.slogdet(v)[1] - np.linalg.slogdet(a)[1]
                      - left @ v @ left)


def test_subjects_that_do_not_differ():
    """The likeliest variance is then zero, never below; the noise is that
    of all the measures, and no subject weighs alone for its group."""
    seen = 0
    for seed in range(12):
        groups = by_subject(cells(2, 4, seed, between=0))
        found = mixed.nested(groups)
        between, noise = (v for _, v in found["variances"])
        assert between >= 0
        if between > 0:
            continue
        seen += 1
        best = likelihood(groups, 0, noise)
        for a, e in ((0.05, 1), (0.05, .97), (0, 1.002), (0, .998), (1, 1)):
            assert likelihood(groups, a * noise, e * noise) < best
        whole = [np.concatenate(list(v.values())) for v in groups.values()]
        pair = mixed.compare(found, "g0", "g1")
        assert pair["estimate"] == pytest.approx(
            whole[0].mean() - whole[1].mean())
    assert seen > 3


def test_measures_a_thousand_times_closer_than_the_subjects():
    """Duplicates of a weighing: very different variances are no obstacle."""
    df = cells(2, 5, 3, same=3)
    centre = df.groupby("Souris")["Aire"].transform("mean")
    df["Aire"] = centre + (df["Aire"] - centre) * 1e-4
    means = [[v.mean() for v in part.values()]
             for part in by_subject(df).values()]
    assert mixed.nested(by_subject(df))["effects"][0][1]["p"] == \
        pytest.approx(sps.ttest_ind(*means).pvalue, rel=1e-6)


def test_false_alarms_are_as_rare_as_promised():
    """No effect at all: 5 % of alarms, when cells taken for mice give
    many times as many."""
    rng, alarms, naive, runs = np.random.default_rng(8), 0, 0, 2000
    for _ in range(runs):
        groups = {g: {m: rng.normal(rng.normal(0, 1), 1, rng.integers(2, 20))
                      for m in range(4)} for g in "ab"}
        alarms += mixed.nested(groups)["effects"][0][1]["p"] < 0.05
        naive += sps.ttest_ind(*(np.concatenate(list(v.values()))
                                 for v in groups.values())).pvalue < 0.05
    assert 0.035 < alarms / runs < 0.065
    assert naive / runs > 0.3


def test_the_unit_of_the_measures_changes_nothing():
    df = cells()
    first = mixed.nested(by_subject(df))["effects"][0][1]
    for scale in (1e-9, 1e9):
        other = mixed.nested(by_subject(df.assign(Aire=df["Aire"] * scale)))
        assert other["effects"][0][1]["p"] == pytest.approx(first["p"],
                                                            rel=1e-5)


@pytest.mark.parametrize("groups, problem", [
    ({"a": {1: [1, 2], 2: [2, 3]}}, "groups"),
    ({"a": {1: [1, 2], 2: [2, 3]}, "b": {}}, "groups"),
    ({"a": {1: [1, 2], 2: [2, 3]}, "b": {3: [1, 2, 3, 4]}}, "alone"),
    ({"a": {1: [1], 2: [2]}, "b": {3: [1], 4: [5]}}, "single"),
    ({"a": {1: [1, 1], 2: [2, 2]}, "b": {3: [3, 3], 4: [5, 5]}}, "copies"),
    ({"a": {1: [1, np.nan], 2: [2]}, "b": {3: [1], 4: [5]}}, "single"),
])
def test_what_cannot_be_modelled_is_named(groups, problem):
    assert mixed.nested(groups)["problem"] == problem


# --------------------------------------------------------------------------
# What is drawn and compared
# --------------------------------------------------------------------------
@pytest.mark.parametrize("plot_type", ["bar", "box", "violin"])
def test_n_counts_the_subjects(plot_type):
    df = cells()
    _, info = drawn(df, plot_type)
    assert info.test_used == "nested" and len(info.comparisons) == 3
    assert {c.n_a for c in info.comparisons} == {4}
    assert not info.warnings
    row = info.descriptives[0]
    first = df[df["Dose"] == "g0"]
    assert (row["n"], row["Mesures"]) == (4, len(first))
    means = first.groupby("Souris")["Aire"].mean()
    assert row["Moyenne"] == pytest.approx(means.mean())
    assert row["SD"] == pytest.approx(means.std())
    assert info.estimates[0]["Mesures"] == len(first)


def test_asking_for_the_model_says_the_design():
    _, info = drawn(cells(), design="independent", stats_test="nested")
    assert info.test_used == "nested" and len(info.comparisons) == 3


def test_bars_stand_at_the_mean_of_the_subjects():
    df = cells()
    figure, _ = drawn(df, stats_enabled=False)
    ax = figure.axes[0]
    means = df.groupby(["Dose", "Souris"])["Aire"].mean().groupby("Dose")
    heights = [p.get_height() for p in ax.containers[0].patches]
    assert heights == pytest.approx(list(means.mean()))


@pytest.mark.parametrize("flat", [False, True])
def test_every_measure_is_beside_the_mean_of_its_subject(flat):
    df = cells(mice=3)
    figure, _ = drawn(df, horizontal=flat, jitter_width=0.4)
    small, large = dots(figure, flat)
    wanted = [v for part in by_subject(df).values() for v in part.values()]
    assert len(small) == len(large) == 9
    step = 0.7 * 0.86 / 3
    for own, mean, values in zip(small, large, wanted):
        np.testing.assert_allclose(own[:, 1], values)
        assert mean[1] == pytest.approx(values.mean())
        assert np.abs(own[:, 0] - mean[0]).max() < step / 2


def test_other_tests_compare_the_means_of_the_subjects():
    df = cells(2)
    means = [[v.mean() for v in part.values()]
             for part in by_subject(df).values()]
    _, info = drawn(df, stats_test="welch")
    assert info.comparisons[0].p == pytest.approx(
        sps.ttest_ind(*means, equal_var=False).pvalue)
    _, info = drawn(df, stats_test="mannwhitney")
    assert info.comparisons[0].p == pytest.approx(
        sps.mannwhitneyu(*means, method="exact").pvalue)


def test_two_factors_compare_the_means_of_the_subjects():
    df = cells(4, 4)
    df["Sexe"] = df["Dose"].isin(["g1", "g3"]).map({True: "F", False: "M"})
    df["Dose"] = df["Dose"].isin(["g2", "g3"]).map({True: "x", False: "y"})
    means = df.groupby(["Dose", "Sexe", "Souris"], sort=False,
                       as_index=False)["Aire"].mean()
    _, info = drawn(df, subgroup="Sexe", stats_test="student")
    figure = Figure()
    plain = plotting.render(figure, spec_of(
        subgroup="Sexe", stats_test="student", design="independent",
        stats_pair_by=""), means)
    assert [r["p"] for r in info.anova] == pytest.approx(
        [r["p"] for r in plain.anova], nan_ok=True)
    assert [c.p for c in info.comparisons] == pytest.approx(
        [c.p for c in plain.comparisons])
    _, info = drawn(df, subgroup="Sexe", stats_test="nested")
    assert not info.comparisons and "un seul facteur" in info.warnings[0]


def test_one_column_per_group():
    """Wide table: the subject's column beside those of the groups."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"Souris": np.repeat(["a", "b", "c"], 5),
                       "Ctl": rng.normal(5, 1, 15),
                       "Trt": rng.normal(7, 1, 15)})
    _, info = drawn(df, group="", y=["Ctl", "Trt"])
    assert info.test_used == "nested"
    assert [r["n"] for r in info.descriptives] == [3, 3]


def test_against_a_control():
    _, info = drawn(cells(), stats_mode="vs_control", stats_control="g1")
    assert [(c.a, c.b) for c in info.comparisons] == [("g1", "g0"),
                                                      ("g1", "g2")]


# --------------------------------------------------------------------------
# What is said
# --------------------------------------------------------------------------
def said(info, words):
    return [w for w in info.warnings if words in w]


def test_cells_counted_as_mice_are_pointed_out():
    """With the column chosen or only recognised by its name."""
    df = cells()
    for column in ("Souris", ""):
        _, info = drawn(df, design="independent", stats_pair_by=column)
        most = df.groupby(["Dose", "Souris"]).size().max()
        (told,) = said(info, "comptées ici comme autant de sujets")
        assert str(most) in told and "Souris" in told
    one = df.groupby(["Dose", "Souris"], as_index=False)["Aire"].mean()
    _, info = drawn(one, design="independent")
    assert not said(info, "comptées ici")


def test_subjects_must_be_named():
    _, info = drawn(cells(), stats_pair_by="")
    assert not info.comparisons
    assert said(info, "choisissez la colonne qui nomme")


def test_a_name_in_two_groups_is_two_subjects():
    df = cells()
    df["Souris"] = df["Souris"].str[2:]
    _, info = drawn(df)
    assert said(info, "comptés comme des sujets différents")
    _, apart = drawn(cells())
    assert [c.p for c in info.comparisons] == [c.p for c in apart.comparisons]


def test_measures_of_nobody_are_counted_out():
    df = cells()
    df.loc[[0, 1], "Souris"] = None
    _, info = drawn(df)
    assert said(info, "2 mesure(s) sans nom de sujet")
    assert info.nesting["observations"] == len(df) - 2


@pytest.mark.parametrize("make, words", [
    (lambda df: df[df["Souris"].isin(["g0m0", "g1m0", "g1m1"])],
     "deux sujets par groupe"),
    (lambda df: df.groupby(["Dose", "Souris"], as_index=False).mean(),
     "qu'une mesure"),
])
def test_why_there_is_no_result(make, words):
    _, info = drawn(make(cells(2)), stats_test="nested")
    assert not info.comparisons and said(info, words)


@pytest.mark.parametrize("language, words", [
    ("fr", ["3 à 4 par groupe", "sujets (Souris)", "gros points", "imbriqué dans "
            "son groupe", "Kenward et Roger"]),
    ("en", ["3-4 per group", "subjects (Souris)", "large dots", "nested within "
            "its group", "Kenward-Roger"])])
def test_methods_say_what_was_counted(language, words):
    df = cells().query("Souris != 'g0m0'")
    _, info = drawn(df)
    text = methods.methods_text(spec_of(), info, language)
    for word in [*words, str(len(df)), " 11 "]:
        assert word in text, word
    _, info = drawn(df, stats_test="welch")
    text = methods.methods_text(spec_of(stats_test="welch"), info, language)
    assert methods.PHRASES[language]["nested_other"] in text


# --------------------------------------------------------------------------
# Guided questions
# --------------------------------------------------------------------------
def test_the_questions_lead_to_the_nested_model():
    df = cells()
    plan = advise(df, Answers(value="Aire", factor_a="Dose",
                              subject="Souris", same_a=False))
    assert plan.ready and plan.table is None
    assert plan.settings["design"] == "nested" and "n = 4" in plan.counts
    info = plotting.render(Figure(), PlotSpec(**plan.settings), df)
    assert info.test_used == "nested" and len(info.comparisons) == 3


def test_scores_are_compared_by_ranks_of_the_means():
    df = cells()
    plan = advise(df, Answers(value="Aire", factor_a="Dose", scores=True,
                              subject="Souris", same_a=False))
    info = plotting.render(Figure(), PlotSpec(**plan.settings), df)
    assert info.test_used == "kruskal_dunn"
    assert {c.n_a for c in info.comparisons} == {4}


def test_a_single_mouse_is_no_group():
    df = cells(2).query("Dose == 'g0' or Souris == 'g1m0'")
    plan = advise(df, Answers(value="Aire", factor_a="Dose",
                              subject="Souris", same_a=False))
    assert any("un seul sujet" in problem for problem in plan.problems)


def test_repeats_needs_a_subject():
    df = cells()
    assert design.repeats(df.drop(columns="Souris"),
                          spec_of(stats_pair_by="")) == ("", 0)


# --------------------------------------------------------------------------
# Script, report, Prism, window
# --------------------------------------------------------------------------
@pytest.mark.parametrize("settings", [
    {}, {"plot_type": "box"}, {"plot_type": "violin"},
    {"horizontal": True, "point_style": "swarm"},
    {"plot_type": "box", "horizontal": True, "point_style": "aligned"},
    {"stats_test": "welch_anova"}, {"stats_test": "kruskal_dunn"},
    {"stats_mode": "vs_control", "stats_control": "g1"},
    {"show_points": False}, {"group": "", "y": ["g0", "g1"]},
    {"subgroup": "Sexe", "stats_test": "student"}], ids=str)
def test_the_script_finds_the_same(settings):
    df = cells()
    if settings.get("y"):
        df = pd.DataFrame({"Souris": np.repeat(list("abcd"), 4),
                           **{g: df[df["Dose"] == g]["Aire"].to_numpy()[:16]
                              for g in ("g0", "g1")}})
    if settings.get("subgroup"):
        df["Sexe"] = df["Souris"].str[-1].isin(["0", "1"]).map(
            {True: "F", False: "M"})
    spec = spec_of(**settings)
    figure = Figure(figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4))
    info = plotting.render(figure, spec, df)
    assert info.comparisons, info.warnings
    made = script.build(spec, df, "essai")
    assert not made.problem, made.problem
    outcome = script.check(made, "essai")
    assert not outcome.error, outcome.error
    assert outcome.different == []
    for c in info.comparisons:
        assert ("p_adj", c.a, c.b) in outcome.expected
    if spec.show_points:
        ours, theirs = dots(figure), dots(outcome.figure)
        np.testing.assert_allclose(theirs[1], ours[1], atol=1e-6)
        beside = 1 if spec.horizontal else 0
        for a, b in zip(ours[0], theirs[0], strict=True):
            np.testing.assert_allclose(b[:, 1 - beside], a[:, 1 - beside])
            assert np.ptp(b[:, beside]) == pytest.approx(
                np.ptp(a[:, beside]), abs=0.15)
    np.testing.assert_allclose(outcome.figure.axes[0].get_ylim(),
                               figure.axes[0].get_ylim(), rtol=0.05)


def nested_file(folder, body):
    path = folder / "n.pzfx"
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><GraphPadPrismFile '
        'xmlns="http://graphpad.com/prism/Prism.htm" PrismXMLVersion="5.00">'
        '<TableSequence><Ref ID="Table0"/></TableSequence>'
        '<Table ID="Table0" XFormat="none" YFormat="replicates" '
        'Replicates="2" TableType="Nested"><Title>Aires</Title>'
        f'{body}</Table></GraphPadPrismFile>', encoding="utf-8")
    return str(path)


def test_a_nested_table_of_prism(tmp_path):
    def column(name, *subs):
        return (f"<YColumn Subcolumns='2'><Title>{name}</Title>" + "".join(
            "<Subcolumn>" + "".join(f"<d>{v}</d>" for v in sub)
            + "</Subcolumn>" for sub in subs) + "</YColumn>")
    result = pzfx.read_pzfx(nested_file(
        tmp_path, column("Ctl", (1, 2, 3), (2, 4, ""))
        + column("Trt", (5, 6, 8), (7, 9, 8))))
    (table,) = result.tables
    df = table.dataset.df
    assert len(df) == 11
    sizes = df.groupby(["Groupe", "Sujet"]).size()
    assert sizes["Ctl"].tolist() == [3, 2] and "Ctl 2" in sizes["Ctl"]
    info = plotting.render(Figure(), PlotSpec(
        **table.plot, stats_enabled=True), df)
    assert info.test_used == "nested" and not info.warnings


def test_the_example_shows_what_it_is_made_for():
    """Cells taken for mice would be significant; the mice are not."""
    ds = demo.load_example("Cellules par souris (données imbriquées)")
    plot = ds.meta["plot"]
    info = plotting.render(Figure(), PlotSpec(name="n", **plot), ds.df)
    naive = plotting.render(Figure(), PlotSpec(
        name="n", **{**plot, "design": "independent"}), ds.df)
    assert info.test_used == "nested" and info.comparisons[0].p > 0.05
    assert naive.comparisons[0].p < 0.001 and naive.warnings


def test_the_window_proposes_the_column_in_one_step(window):
    from plotea.core.dataset import Dataset
    ds = window.project.add_dataset(Dataset("Cellules", cells()))
    window.data_panel.set_datasets(window.project.datasets,
                                   window.project.datasets.index(ds))
    spec = window.project.add_plot(spec_of(
        dataset="Cellules", design="unknown", stats_pair_by=""))
    window._sync_tabs(window.project.plots.index(spec))
    window._render_now()
    panel = window.inspector
    panel.cmb_design.setCurrentIndex(panel.cmb_design.findData("nested"))
    window._render_now()
    assert (spec.design, spec.stats_pair_by) == ("nested", "Souris")
    assert window.canvas.last_info.test_used == "nested"
    assert "sujets" in panel.hint_pair.text()
    assert panel.cmb_posthoc.isHidden()           # nothing follows a Welch
    window.undo()
    spec = window.current_spec()
    assert (spec.design, spec.stats_pair_by) == ("unknown", "")


def test_the_report_names_the_column_of_the_subjects():
    for kind, label in (("nested", "Sujets"), ("paired", "Appariement")):
        _, info = drawn(cells(), design=kind)
        assert (label, "Souris") in analysis_report.settings(
            spec_of(design=kind), info)
