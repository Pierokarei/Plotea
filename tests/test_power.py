"""How many subjects: the power of the test that will really be run.

Checked against what G*Power publishes, then by drawing thousands of
experiments and handing them to Plotea's own tests: the share found
significant must be the power announced.
"""
import math

import numpy as np
import pytest
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QApplication
from scipy import stats as sps

from plotea import i18n
from plotea.core import demo, mixed, plotting, power
from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec
from plotea.core.power import Question, answer, power_at
from plotea.ui.power_dialog import PROBLEMS, PowerDialog, percent, written

# --------------------------------------------------------------------------
# Published results (G*Power, tutorials of UCLA's statistical consulting)
# --------------------------------------------------------------------------
#: Two diets, SD of 15 and 17, a difference of 10.
DIETS = {"design": "nested", "difference": 10, "sd_within": 1e-9,
         "sd": math.sqrt((15 ** 2 + 17 ** 2) / 2)}


def test_two_groups_as_gpower():
    """Student's t: that of the subjects' means in the nested design."""
    assert power_at(Question(**DIETS), 30) == pytest.approx(.661223, abs=1e-6)
    assert answer(Question(**DIETS)).n == 42


@pytest.mark.parametrize("wanted, alpha, n", [
    (.8, .05, 10), (.85, .05, 12), (.9, .05, 13), (.9107, .01, 19)])
def test_paired_subjects_as_gpower(wanted, alpha, n):
    assert answer(Question("paired", difference=5, sd=5, power=wanted,
                           alpha=alpha)).n == n


def test_more_paired_subjects_as_gpower():
    assert power_at(Question("paired", difference=5, sd=10), 35) == \
        pytest.approx(.819536, abs=1e-6)
    gaps = math.sqrt(7 ** 2 + 12 ** 2 - 2 * .5 * 7 * 12)
    assert answer(Question("paired", difference=5, sd=gaps)).n == 37


def test_the_anova_as_gpower():
    ask = Question("several", groups=4, family="global", difference=96, sd=80)
    assert answer(ask).n == 17
    assert power_at(ask, 25) == pytest.approx(.951, abs=5e-4)
    ask.difference = 60
    assert answer(ask).n == 40


# --------------------------------------------------------------------------
# Against Plotea's own tests, on simulated experiments
# --------------------------------------------------------------------------
@pytest.mark.parametrize("n, effect", [(3, 3), (5, 2), (12, 1)])
def test_welch_finds_as_often_as_announced(n, effect):
    rng = np.random.default_rng(n)
    a, b = (rng.normal(m, 1, (40_000, n)) for m in (0, effect))
    found = np.mean(sps.ttest_ind(a, b, axis=1, equal_var=False).pvalue < .05)
    told = power_at(Question(difference=effect, sd=1), n)
    assert told == pytest.approx(found, abs=.01)


@pytest.mark.parametrize("family, posthoc", [("pairs", st.games_howell),
                                             ("control", st.dunnett_t3)])
def test_a_pair_among_several_groups(family, posthoc):
    rng, runs, n, found = np.random.default_rng(2), 500, 6, 0
    for _ in range(runs):
        groups = {g: rng.normal(2 * (g == "b"), 1, n) for g in "abcd"}
        pairs = [("a", g) for g in "bcd"]
        found += posthoc(groups, pairs)[0].p_adj < .05
    told = power_at(Question("several", groups=4, family=family,
                             difference=2, sd=1), n)
    assert told == pytest.approx(found / runs, abs=.065)


def test_welch_anova_is_a_little_less_powerful():
    """What the window says of the global test."""
    rng, runs, found = np.random.default_rng(3), 3000, 0
    for _ in range(runs):
        groups = {i: rng.normal(m, 1, 5) for i, m in enumerate((0, 1, 2))}
        found += st.omnibus(groups, "welch_anova")[2] < .05
    told = power_at(Question("several", family="global", difference=2, sd=1),
                    5)
    assert found / runs < told < found / runs + .15


def test_the_nested_model_finds_as_often_as_announced():
    rng, runs, found = np.random.default_rng(4), 1500, 0
    ask = Question("nested", difference=2.5, sd=1, sd_within=2, measures=6)
    for _ in range(runs):
        groups = {g: {i: rng.normal(rng.normal(2.5 * (g == "b"), 1), 2, 6)
                      for i in range(6)} for g in "ab"}
        found += mixed.nested(groups)["effects"][0][1]["p"] < .05
    assert power_at(ask, 6) == pytest.approx(found / runs, abs=.04)


def test_every_outcome_of_fishers_test():
    for n in (2, 5, 11, 24):
        for alpha in (.05, .01):
            wanted = [[sps.fisher_exact([[a, n - a], [b, n - b]])[1] <= alpha
                       for b in range(n + 1)] for a in range(n + 1)]
            assert (power._rejected(n, alpha) == wanted).all()


def test_fishers_power_is_the_chance_of_its_outcomes():
    n, first, second = 9, .15, .8
    told = sum(sps.binom.pmf(a, n, first) * sps.binom.pmf(b, n, second)
               for a in range(n + 1) for b in range(n + 1)
               if sps.fisher_exact([[a, n - a], [b, n - b]])[1] <= .05)
    ask = Question("shares", share_a=first, share_b=second)
    assert power_at(ask, n) == pytest.approx(told)


@pytest.mark.parametrize("first, second", [(.3, .42), (.05, .13), (.5, .6),
                                           (.02, .3)])
def test_large_samples_take_over_smoothly(first, second):
    ask = Question("shares", share_a=first, share_b=second)
    assert power_at(ask, power.COUNTED + 1) == pytest.approx(
        power_at(ask, power.COUNTED), abs=.02)
    far = answer(Question("shares", share_a=.10, share_b=.12))
    assert not far.counted and far.power == pytest.approx(.8, abs=.001)


# --------------------------------------------------------------------------
# Questions and answers
# --------------------------------------------------------------------------
EVERY = [Question(difference=1.2, sd=1), Question("paired", difference=1,
                                                  sd=1.3),
         Question("nested", difference=1, sd=.6, sd_within=1),
         Question("shares", share_a=.2, share_b=.55),
         *(Question("several", difference=1.2, sd=1, groups=5, family=f)
           for f in power.FAMILIES)]


@pytest.mark.parametrize("ask", EVERY, ids=lambda q: q.design + q.family)
def test_the_three_questions_agree(ask):
    found = answer(ask)
    assert found.power >= ask.power
    assert power_at(ask, found.n - 1) < ask.power
    assert found.total == found.n * power.arms(ask)
    told = answer(power.replace(ask, seek="power", n=found.n))
    assert told.power == found.power
    least = answer(power.replace(ask, seek="difference", n=found.n))
    if ask.design == "shares":
        assert .2 < least.difference <= .55
        assert power_at(ask, found.n, least.difference) == \
            pytest.approx(.8, abs=1e-4)
    else:
        assert least.difference <= ask.difference
        assert power_at(ask, found.n, least.difference) == \
            pytest.approx(.8, abs=1e-6)
    sizes, powers = zip(*found.curve)
    assert sizes[0] == 2 and sizes[-1] >= found.n
    assert min(powers) >= 0 and max(powers) <= 1 + 1e-9


def test_fishers_answer_holds_for_more_subjects():
    """Its power goes up in saw teeth: one subject more may lose some."""
    ask = Question("shares", share_a=.1, share_b=.45)
    n = answer(ask).n
    assert all(power_at(ask, m) >= .8 for m in range(n, n + 30))


def test_critical_values_between_the_points():
    for kind, count in (("pairs", 4), ("control", 3), ("pairs", 12)):
        for df in (1, 1.7, 3.1, 7.7, 23, 400):
            t = float(power._critical(df, .05, kind, count))
            assert power._tail(kind, count, t, df) == pytest.approx(
                .05, rel=1e-3)


def test_the_family_is_the_comparisons_made():
    """Tukey's range over four groups, or three comparisons with one."""
    for df in (5, 30):
        assert float(power._critical(df, .05, "pairs", 4)) == pytest.approx(
            sps.studentized_range.isf(.05, 4, df) / math.sqrt(2), rel=1e-4)
    ask = Question("several", groups=4, difference=1, sd=1)
    for family, count in (("pairs", 4), ("control", 3)):
        assert power_at(power.replace(ask, family=family), 9) == \
            power.welch_power(1, 9, .05, family, count)


def test_how_many_in_all():
    totals = {q.design: answer(q).total / answer(q).n for q in EVERY}
    assert totals == {"two": 2, "paired": 1, "nested": 2, "shares": 2,
                      "several": 5}


def test_lost_subjects_are_added():
    found = answer(Question(difference=1, sd=1, lost=.2))
    assert found.included == math.ceil(found.n / .8)
    assert answer(Question(difference=1, sd=1, seek="power", n=8,
                           lost=.2)).included == 10


@pytest.mark.parametrize("ask, problem", [
    (Question(), "sd"), (Question(sd=0, difference=1), "sd"),
    (Question(sd=-1, difference=1), "sd"), (Question(sd=1), "difference"),
    (Question(sd=1, difference=0), "difference"),
    (Question("nested", sd=0, difference=1), "within"),
    (Question("shares", share_a=.2), "shares"),
    (Question("shares", share_a=.2, share_b=1.2), "shares"),
    (Question("shares", share_a=.2, share_b=.2), "same"),
    (Question(sd=1, difference=1, seek="power"), "n"),
    (Question(sd=1, difference=1, seek="power", n=1), "n"),
    (Question(sd=1, difference=1e-4), "many"),
    (Question(sd=1, difference=1, seek="power", n=10 ** 6), "many"),
    (Question("shares", share_a=.5, share_b=.5001), "many"),
    (Question("shares", share_a=.5, seek="difference", n=3), "few")])
def test_what_is_missing_is_named(ask, problem):
    assert answer(ask).problem == problem
    assert problem in PROBLEMS


def test_extremes_stay_finite():
    for n in (2, 3, 50, power.MOST):
        for gap in (1e-3, 1, 50):
            for ask in (Question(sd=1), Question("paired", sd=1),
                        Question("several", sd=1, family="global")):
                assert 0 <= power_at(ask, n, gap) <= 1 + 1e-9
    assert answer(Question("shares", share_a=0, share_b=1)).n == 4
    assert power_at(Question("shares", share_a=0, share_b=1), 500) == 1


def test_a_spread_rarely_exceeded():
    """Eight times out of ten, the true one is below."""
    rng = np.random.default_rng(6)
    sds = rng.normal(0, 3, (4000, 6)).std(axis=1, ddof=1)
    assert np.mean([power.upper_sd(sd, 5) > 3 for sd in sds]) == \
        pytest.approx(.8, abs=.02)


# --------------------------------------------------------------------------
# What a plot can say
# --------------------------------------------------------------------------
def read(name, **settings):
    ds = getattr(demo, name)()
    spec = PlotSpec(**{"name": "n", **ds.meta["plot"], **settings})
    return power.pilot(plotting.render(Figure(), spec, ds.df), spec,
                       ds.df), ds.df, spec


def test_the_spread_of_groups():
    found, df, spec = read("viability")
    parts = [v[spec.y[0]] for _, v in df.groupby(spec.group)]
    assert (found.design, found.groups) == ("several", 4)
    assert found.sd == pytest.approx(math.sqrt(np.mean([v.var()
                                                        for v in parts])))
    assert found.df == len(df) - 4


def test_the_spread_of_differences():
    found, _, _ = read("paired")
    assert found.design == "paired" and found.df == 11
    wide = [c for c in demo.paired().meta["plot"]["y"]]
    if len(wide) == 2:
        gaps = demo.paired().df[wide[1]] - demo.paired().df[wide[0]]
        assert found.sd == pytest.approx(gaps.std())


def test_the_spread_between_and_within_subjects():
    found, df, _ = read("cells_of_mice")
    assert (found.design, found.measures, found.df) == ("nested", 18, 8)
    assert found.sd > 0 and found.sd_within > 0


@pytest.mark.parametrize("name, settings", [
    ("reported", {}), ("survival", {}), ("contingency", {}),
    ("dose_response", {}), ("expression", {"plot_type": "histogram"}),
    ("follow_up", {"subgroup": "", "stats_enabled": False})])
def test_plots_that_say_nothing_of_it(name, settings):
    """Means already computed, curves, counts, four weeks of one mouse."""
    assert read(name, **settings)[0] is None
    assert power.pilot(None, None, None) is None


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
@pytest.fixture
def dialog():
    made = []

    def make(pilot=None):
        made.append(PowerDialog(pilot))
        return made[-1]
    yield make
    for item in made:
        item.deleteLater()


def choose(combo, value):
    index = combo.findData(value)
    assert index >= 0
    combo.setCurrentIndex(index)


def test_the_answer_follows_the_questions(dialog):
    box = dialog()
    assert box.found.problem == "sd" and not box.btn_copy.isEnabled()
    box.txt_sd.setText("9,5")
    box.txt_difference.setText("10")
    box.refresh()
    wanted = answer(Question(sd=9.5, difference=10))
    assert box.found.n == wanted.n
    assert box.lbl_title.text() == f"{wanted.n} sujets par groupe"
    assert "t de Welch" in box.lbl_answer.text()
    choose(box.cmb_seek, "power")
    box.spn_n.setValue(5)
    box.refresh()
    assert box.lbl_title.text().startswith("Puissance : ")
    choose(box.cmb_seek, "difference")
    assert box.lbl_title.text().startswith("Différence détectable : ")
    choose(box.cmb_design, "shares")
    assert box.found.problem == "shares"
    box.txt_a.setText("20")
    box.refresh()
    assert box.found.problem == "few"         # five a group: none is
    box.spn_n.setValue(30)
    box.refresh()
    assert "20 % contre" in box.lbl_title.text()


def test_only_the_questions_that_apply(dialog):
    box = dialog()

    def shown():
        return {name for name in ("spn_groups", "txt_sd", "txt_within",
                                  "txt_a", "spn_n", "spn_power")
                if box.form.isRowVisible(getattr(box, name))}
    assert shown() == {"txt_sd", "spn_power"}
    choose(box.cmb_design, "several")
    choose(box.cmb_seek, "power")
    assert shown() == {"txt_sd", "spn_groups", "spn_n"}
    choose(box.cmb_design, "nested")
    assert shown() == {"txt_sd", "txt_within", "spn_n"}
    choose(box.cmb_design, "shares")
    assert shown() == {"txt_a", "spn_n"}


def test_a_spread_read_stays_with_its_design(dialog):
    box = dialog(power.Pilot("two", 2.5, 8))
    assert box.txt_sd.text() == "2,5" and "graphique" in box.hint_source.text()
    choose(box.cmb_design, "several")
    assert box.txt_sd.text() == "2,5"
    choose(box.cmb_design, "paired")          # not that of the differences
    assert box.txt_sd.text() == ""
    choose(box.cmb_design, "two")
    assert box.txt_sd.text() == "2,5"
    box.txt_difference.setText("3")
    box.refresh()
    assert "Prudence" in box.lbl_answer.text()
    box.txt_sd.setText("4")
    choose(box.cmb_design, "paired")
    assert box.txt_sd.text() == "4"           # typed: kept
    assert "Prudence" not in box.lbl_answer.text()


@pytest.mark.parametrize("language", ["fr", "en"])
@pytest.mark.parametrize("ask", EVERY, ids=lambda q: q.design + q.family)
def test_the_justification_says_everything(dialog, ask, language):
    before = i18n.language()
    i18n.set_language(language)
    try:
        box = dialog()
        choose(box.cmb_design, ask.design)
        choose(box.cmb_family, ask.family)
        box.spn_groups.setValue(ask.groups)
        for field, value in ((box.txt_sd, ask.sd),
                             (box.txt_difference, ask.difference),
                             (box.txt_within, ask.sd_within),
                             (box.txt_a, 20), (box.txt_b, 55)):
            field.setText("" if value is None else str(value))
        box.spn_lost.setValue(10)
        box.refresh()
        assert box.found.n == answer(ask).n
        box.copy()
        text = QApplication.clipboard().text()
        for part in (str(box.found.n), str(box.found.included),
                     i18n.tr(power.test_name(ask)), "5 %", "Plotea"):
            assert part in text, part
        if ask.design != "shares":
            assert written(ask.sd) in text and written(ask.difference) in text
        assert "{" not in text + box.lbl_answer.text()
    finally:
        i18n.set_language(before)


def test_nearly_certain_is_not_certain():
    assert percent(.9999) == "plus de 99" and percent(1.0) == "100"
    assert percent(.001) == "moins de 1" and percent(.804) == "80"


def test_the_menu_reads_the_plot_and_changes_nothing(window, monkeypatch):
    window.load_example("Viabilité cellulaire (barres, stats)")
    seen = []
    monkeypatch.setattr(PowerDialog, "exec",
                        lambda box: seen.append(box.pilot))
    plots, dirty = len(window.project.plots), window.project.dirty
    window.a_power.trigger()
    assert seen[0].design == "several" and seen[0].groups == 4
    assert (len(window.project.plots), window.project.dirty) == (plots, dirty)
