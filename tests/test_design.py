"""The guided choice of an analysis: from the design to the test.

Each design must lead to the test that statistics textbooks give it, the
settings proposed must run exactly that test, and what the table hides -
wells counted as animals, incomplete subjects, names shared by two groups -
must be seen and said.
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from scipy import stats as sps

from plotea.core import demo, design, plotting
from plotea.core.dataset import Dataset
from plotea.core.design import Answers, advise
from plotea.core.plotspec import PlotSpec
from plotea.ui.design_dialog import DesignDialog


def one_factor(levels=3, n=8, seed=1, drop=0) -> pd.DataFrame:
    """The same n names at each level; the first `drop` rows are lost."""
    rng = np.random.default_rng(seed)
    who = rng.normal(0, 2, n)
    return pd.DataFrame([
        {"Dose": f"d{level}", "Souris": f"s{i}",
         "V": 10 + level + who[i] + rng.normal()}
        for level in range(levels) for i in range(n)]).iloc[drop:]


def two_factors(seed=1, drop=0) -> pd.DataFrame:
    """Two groups of six numbered 1 to 6, three weeks, as numbers."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"Groupe": group, "Semaine": week, "Souris": i,
         "V": 10 + week + rng.normal()}
        for group in ("Ctl", "Trt") for i in range(1, 7)
        for week in (1, 2, 3)]).iloc[drop:]


def ran(df, plan):
    """Draw the plot the plan describes: what does it really compute?"""
    assert plan.ready, plan.problems
    table = df if plan.table is None else plan.table
    return plotting.render(Figure(), PlotSpec(**plan.settings), table)


ONE = [
    # levels, same subjects, scores, lost rows -> the test, its pairs
    (2, False, False, 0, "welch", "t de Welch"),
    (3, False, False, 0, "welch_anova", "Games-Howell"),
    (3, False, False, 2, "welch_anova", "Games-Howell"),
    (2, False, True, 0, "mannwhitney", "Mann-Whitney"),
    (3, False, True, 0, "kruskal_dunn", "Dunn"),
    (2, True, False, 0, "paired_t", "t apparié"),
    (3, True, False, 0, "rm_anova", "t apparié"),
    (2, True, False, 1, "mixed", "Modèle mixte"),
    (3, True, False, 1, "mixed", "Modèle mixte"),
    (2, True, True, 0, "wilcoxon", "Wilcoxon apparié"),
    (3, True, True, 0, "friedman", "Dunn"),
]


@pytest.mark.parametrize("levels,same,scores,drop,test,pairs", ONE)
@pytest.mark.parametrize("shown", ["", "bar", "box", "violin"])
def test_one_factor_leads_to_the_textbook_test(levels, same, scores, drop,
                                               test, pairs, shown):
    df = one_factor(levels, drop=drop)
    plan = advise(df, Answers(value="V", factor_a="Dose", subject="Souris",
                              same_a=same, scores=scores), shown)
    info = ran(df, plan)
    assert info.test_used == test
    assert {c.test for c in info.comparisons} == {pairs}
    assert len(info.comparisons) == levels * (levels - 1) // 2
    assert plan.settings["plot_type"] == (
        shown or ("paired" if same else "bar"))


@pytest.mark.parametrize("drop", [0, 1])
def test_a_wide_table_leads_to_the_same_p_as_a_long_one(drop):
    df = one_factor(3)
    if drop:
        df = df.drop(index=3)
    wide = df.pivot(index="Souris", columns="Dose", values="V").reset_index()
    ask = Answers(wide=True, columns=["d0", "d1", "d2"], subject="Souris",
                  same_a=True)
    plan = advise(wide, ask)
    assert plan.table is None            # drawn from the user's own table
    long = ran(df, advise(df, Answers(value="V", factor_a="Dose",
                                      subject="Souris", same_a=True)))
    assert [c.p for c in ran(wide, plan).comparisons] == pytest.approx(
        [c.p for c in long.comparisons])


TWO = [
    # group, week the same subjects?, lost rows -> test, repeated, along X
    (False, False, 0, "welch", "auto", "Groupe"),
    (False, True, 0, "mixed", "first", "Semaine"),
    (False, True, 1, "mixed", "first", "Semaine"),
    (True, False, 0, "mixed", "first", "Groupe"),
    (True, True, 0, "mixed", "both", "Groupe"),
    (True, True, 1, "mixed", "both", "Groupe"),
]


@pytest.mark.parametrize("group,week,drop,test,factor,first", TWO)
def test_two_factors_say_which_one_is_repeated(group, week, drop, test,
                                               factor, first):
    df = two_factors(drop=drop)
    plan = advise(df, Answers(value="V", factor_a="Groupe",
                              factor_b="Semaine", subject="Souris",
                              same_a=group, same_b=week))
    info = ran(df, plan)
    assert info.test_used == test
    assert plan.settings["repeated_factor"] == factor
    assert plan.settings["group"] == first
    assert plan.incomplete == drop * (group or week)
    assert ("Modèle mixte" in plan.title) == bool(drop)
    if test == "mixed":
        # what the model really took as repeated, not only what was asked
        assert info.mixed["repeated"] == factor
        assert info.mixed["subjects"] == (6 if group and week else
                                          12 if week else 18)


def test_which_factor_is_compared_within_the_other_can_be_chosen():
    df = two_factors()
    base = {"value": "V", "factor_a": "Groupe", "factor_b": "Semaine",
            "subject": "Souris", "same_a": False, "same_b": True}
    plan = advise(df, Answers(**base, within="a"))
    assert (plan.settings["group"], plan.settings["subgroup"]) == (
        "Groupe", "Semaine")
    assert plan.settings["repeated_factor"] == "second"
    # the same model, turned round: the effects do not move
    other = ran(df, advise(df, Answers(**base)))
    turned = ran(df, plan)
    assert len(turned.comparisons) == 6 and len(other.comparisons) == 3

    def effects(info):
        rows = [row["p"] for row in info.anova if row["p"] == row["p"]]
        assert len(rows) == 3
        return sorted(rows)
    assert effects(turned) == pytest.approx(effects(other))


def test_wells_of_one_mouse_do_not_count_as_mice():
    """The mistake that makes most false discoveries: n is the mice."""
    df = one_factor(2)
    wells = pd.concat([df.assign(V=df["V"] + shift)
                       for shift in (-.1, 0, .1)], ignore_index=True)
    ask = Answers(value="V", factor_a="Dose", subject="Souris", same_a=False)
    plan = advise(wells, ask)
    assert plan.table is None and "n = 8" in plan.counts
    a, b = (part["V"].to_numpy() for _, part in df.groupby("Dose"))
    info = ran(wells, plan)
    assert info.test_used == "nested"
    # as many wells each: the t test of the mice, equal variances assumed
    assert info.comparisons[0].p == pytest.approx(sps.ttest_ind(a, b)[1])
    # with no subject column the danger is said
    blind = advise(wells, Answers(value="V", factor_a="Dose", same_a=False))
    assert blind.table is None and "n = 24" in blind.counts
    assert any("effectif est gonflé" in note for note in blind.notes)


def test_the_means_follow_their_subject_whatever_the_order_of_rows():
    df = two_factors()
    wells = pd.concat([df.assign(V=df["V"] - 1), df.assign(V=df["V"] + 1)])
    wells = wells.sample(frac=1, random_state=4)
    plan = advise(wells, Answers(value="V", factor_a="Groupe",
                                 factor_b="Semaine", subject="Souris",
                                 same_a=False, same_b=True))
    keys = ["Groupe", "Semaine", "Souris"]
    got = plan.table.set_index(keys)["V"].sort_index()
    want = df.set_index(keys)["V"].sort_index()
    pd.testing.assert_series_equal(got, want)     # weeks still numbers


def test_a_wide_table_with_groups_is_put_in_long_format():
    df = two_factors()
    df["Souris"] = df["Groupe"] + df["Souris"].astype(str)
    wide = df.pivot(index=["Groupe", "Souris"], columns="Semaine",
                    values="V").reset_index()
    wide.columns = [str(c) for c in wide.columns]
    asked = {"wide": True, "columns": ["1", "2", "3"],
             "columns_name": "Semaine", "factor_b": "Groupe",
             "same_a": True, "same_b": False}
    for subject in ("Souris", ""):        # or one mouse per row
        plan = advise(wide, Answers(**asked, subject=subject))
        assert len(plan.table) == 18 * 2 and plan.incomplete == 0
        info = ran(wide, plan)
        long = ran(df, advise(df, Answers(
            value="V", factor_a="Semaine", factor_b="Groupe",
            subject="Souris", same_a=True, same_b=False)))
        assert [c.p for c in info.comparisons] == pytest.approx(
            [c.p for c in long.comparisons])


def test_a_control_group_gets_dunnett_t3():
    df = one_factor(4)
    plan = advise(df, Answers(value="V", factor_a="Dose", same_a=False,
                              control="d1"))
    info = ran(df, plan)
    assert {c.test for c in info.comparisons} == {"Dunnett T3"}
    assert len(info.comparisons) == 3 and "Dunnett T3" in plan.title
    # two groups have no family: the control changes nothing
    plan = advise(one_factor(2), Answers(value="V", factor_a="Dose",
                                         same_a=False, control="d1"))
    assert plan.settings["stats_mode"] == "all_pairs"


@pytest.mark.parametrize("change,said", [
    ({"value": ""}, "colonne de la mesure"),
    ({"factor_a": ""}, "colonne des groupes"),
    ({"factor_b": "V"}, "choisie deux fois"),
    ({"same_b": None}, "Précisez pour « Semaine »"),
    ({"subject": ""}, "colonne qui nomme les sujets"),
    ({"factor_a": "Fixe"}, "un seul niveau"),
    ({"factor_a": "Unique"}, "36 valeurs différentes"),
    ({"subject": "Unique"}, "Aucun sujet ne se retrouve"),
    ({"wide": True, "columns": ["V"]}, "au moins deux colonnes"),
])
def test_what_is_missing_is_asked_and_nothing_is_run(change, said):
    df = two_factors().assign(Fixe="x")
    df["Unique"] = [f"u{i}" for i in range(len(df))]
    asked = {"value": "V", "factor_a": "Groupe", "factor_b": "Semaine",
             "subject": "Souris", "same_a": False, "same_b": True}
    plan = advise(df, Answers(**{**asked, **change}))
    assert not plan.ready
    assert any(said in text for text in plan.problems), plan.problems


def test_an_empty_or_single_cell_is_no_design():
    df = two_factors()
    asked = {"value": "V", "factor_a": "Groupe", "factor_b": "Semaine",
             "same_a": False, "same_b": False}
    hole = df[~((df["Groupe"] == "Trt") & (df["Semaine"] == 2))]
    plan = advise(hole, Answers(**asked))
    assert not plan.ready and "Trt / 2" in plan.problems[0]
    alone = df[(df["Groupe"] == "Ctl") | (df["Souris"] == 1)]
    plan = advise(alone, Answers(**asked))
    assert not plan.ready and "une seule mesure" in plan.problems[0]


def test_first_answers_are_read_from_the_table():
    """And where names cannot tell, the question stays open."""
    ds = demo.follow_up()
    found = design.suggest(ds.df)
    assert (found.value, found.subject) == ("Volume (mm³)", "Souris")
    assert {found.factor_a: found.same_a, found.factor_b: found.same_b} == {
        "Semaine": True, "Groupe": False}
    found = design.suggest(two_factors())     # mice 1 to 6 in both groups
    assert found.subject == "Souris" and found.value == "V"
    assert {found.factor_a, found.factor_b} == {"Groupe", "Semaine"}
    assert found.same_a is None and found.same_b is None
    found = design.suggest(demo.paired().df)
    assert found.wide and found.columns == ["Avant", "Après"]
    assert found.subject == "Patient" and found.same_a
    # no subject column: nothing is presumed
    found = design.suggest(demo.two_factor().df)
    assert found.same_a is None and found.same_b is None


def test_applying_keeps_the_look_and_the_typed_titles():
    df = one_factor(3)
    spec = PlotSpec(plot_type="box", group="Dose", y=["V"], theme="Cell",
                    ylabel="Volume (mm³)", stats_correction="none",
                    stats_mode="vs_control", stats_control="d0")
    plan = advise(df, Answers(value="V", factor_a="Dose", subject="Souris",
                              same_a=True), "box")
    design.apply(spec, plan)
    assert (spec.plot_type, spec.theme, spec.ylabel) == (
        "box", "Cell", "Volume (mm³)")
    assert spec.stats_pair_by == "Souris" and spec.stats_mode == "all_pairs"
    assert spec.stats_correction == "holm"      # the plan announces one
    spec.stats_correction = "sidak"
    design.apply(spec, plan)
    assert spec.stats_correction == "sidak"


# --------------------------------------------------------------------------
# The dialog and the window
# --------------------------------------------------------------------------
def choose(combo, data):
    combo.setCurrentIndex(combo.findData(data))


def test_the_dialog_answers_as_the_questions_are_filled_in(qapp):
    dialog = DesignDialog(Dataset("Suivi", two_factors()))
    assert not dialog.btn_ok.isEnabled()
    assert "Précisez" in dialog.lbl_answer.text()
    same = dict(zip((dialog.cmb_a.currentData(), dialog.cmb_b.currentData()),
                    (dialog.cmb_same["a"], dialog.cmb_same["b"])))
    choose(same["Groupe"], False)
    choose(same["Semaine"], True)
    assert dialog.btn_ok.isEnabled()
    assert "mesures répétées" in dialog.lbl_title.text()
    assert "« Semaine »" in dialog.lbl_answer.text().replace("\u00a0", " ")
    # back to one factor: its question goes, a control can be chosen
    choose(dialog.cmb_a, "Semaine")
    choose(dialog.cmb_b, "")
    assert not dialog.form.isRowVisible(dialog.cmb_same["b"])
    choose(dialog.cmb_same["a"], False)
    assert dialog.cmb_compare.count() == 4
    dialog.cmb_compare.setCurrentIndex(2)
    assert dialog.plan.settings["stats_control"] == "2"
    # one column per condition: other questions
    choose(dialog.cmb_shape, True)
    assert dialog.form.isRowVisible(dialog.lst_columns)
    assert not dialog.form.isRowVisible(dialog.cmb_value)
    dialog.deleteLater()


def test_an_answer_given_by_hand_is_not_read_again(qapp):
    dialog = DesignDialog(demo.follow_up())
    key = "a" if dialog.cmb_a.currentData() == "Groupe" else "b"
    combo = dialog.cmb_same[key]
    assert combo.currentData() is False           # read from the names
    choose(combo, None)
    combo.activated.emit(combo.currentIndex())    # as a click does
    choose(dialog.cmb_subject, "")
    choose(dialog.cmb_subject, "Souris")
    assert combo.currentData() is None
    dialog.deleteLater()


def accept(monkeypatch, fill):
    """The dialog, filled in and accepted as soon as it opens."""
    def run(dialog):
        fill(dialog)
        assert dialog.plan.ready, dialog.plan.problems
        return DesignDialog.DialogCode.Accepted
    monkeypatch.setattr(DesignDialog, "exec", run)


def test_the_window_sets_the_analysis_up_and_can_undo_it(window,
                                                         monkeypatch):
    window.load_example("Viabilité cellulaire (barres, stats)")
    spec = window.current_spec()
    assert not window.inspector.btn_design.isHidden()
    plots = len(window.project.plots)

    def fill(dialog):
        assert dialog.in_place
        choose(dialog.cmb_b, "")
        choose(dialog.cmb_same["a"], False)
        choose(dialog.cmb_scale, True)
    accept(monkeypatch, fill)
    window.inspector.btn_design.click()
    window._render_now()
    assert window.current_spec() is spec
    assert len(window.project.plots) == plots
    assert window.canvas.last_info.test_used == "kruskal_dunn"
    assert window.inspector.cmb_test.currentData() == "kruskal_dunn"
    window.undo()
    assert window.current_spec().stats_test != "kruskal_dunn"


def test_a_table_is_created_beside_the_users_own(window, monkeypatch):
    df = one_factor(3)
    wells = pd.concat([df, df], ignore_index=True)
    ds = window.project.add_dataset(Dataset("Puits", wells))
    window.data_panel.set_datasets(window.project.datasets,
                                   window.project.datasets.index(ds))
    before = window.current_spec()
    plots, tables = len(window.project.plots), len(window.project.datasets)

    def fill(dialog):
        assert dialog.cmb_subject.currentData() == "Souris"
        dialog.cmb_same["a"].setCurrentIndex(
            dialog.cmb_same["a"].findData(True))
    accept(monkeypatch, fill)
    window.choose_analysis()
    window._render_now()
    spec = window.current_spec()
    assert spec is not before and len(window.project.plots) == plots + 1
    assert spec.dataset == "Puits (moyennes par sujet)"
    assert len(window.project.datasets) == tables + 1
    assert len(window.project.get_dataset(spec.dataset).df) == 24
    assert len(ds.df) == 48                       # untouched
    assert window.canvas.last_info.test_used == "rm_anova"
    window.undo()
    assert len(window.project.plots) == plots
    assert len(window.project.datasets) == tables


def test_a_curve_is_left_alone_and_the_analysis_gets_its_plot(window,
                                                              monkeypatch):
    window.load_example("Suivi longitudinal (modèle mixte)")
    curve = window.current_spec()
    curve.plot_type = "line"
    accept(monkeypatch, lambda dialog: None)
    window.choose_analysis()
    window._render_now()
    assert curve.plot_type == "line"
    assert window.current_spec() is not curve
    assert window.canvas.last_info.test_used == "mixed"
