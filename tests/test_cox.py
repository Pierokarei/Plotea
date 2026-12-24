"""Cox regression, held to what R's `survival` prints and to what its
author worked out by hand."""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from matplotlib.figure import Figure

from plotea.core import analysis_report, cox, demo, methods, plotting, results
from plotea.core import stats as st
from plotea.core.dataset import Dataset
from plotea.core.plotspec import PlotSpec

#: Remission of 42 leukaemia patients (Freireich et al. Blood 1963;21:699),
#: with their sex (1 = male) and log white cell count: weeks, relapse, sex,
#: log WBC, for 6-MP then for placebo.
SIX_MP = """35 0 1 1.45;34 0 1 1.47;32 0 1 2.20;32 0 1 2.53;25 0 1 1.78;
23 1 1 2.57;22 1 1 2.32;20 0 1 2.01;19 0 0 2.05;17 0 0 2.16;16 1 1 3.60;
13 1 0 2.88;11 0 0 2.60;10 0 0 2.70;10 1 0 2.96;9 0 0 2.80;7 1 0 4.43;
6 0 0 3.20;6 1 0 2.31;6 1 1 4.06;6 1 0 3.28"""
PLACEBO = """23 1 1 1.97;22 1 0 2.73;17 1 0 2.95;15 1 0 2.30;12 1 0 1.50;
12 1 0 3.06;11 1 0 3.49;11 1 0 2.12;8 1 0 3.52;8 1 0 3.05;8 1 0 2.32;
8 1 1 3.26;5 1 1 3.49;5 1 0 3.97;4 1 1 4.36;4 1 1 2.42;3 1 1 4.01;
2 1 1 4.91;2 1 1 4.48;1 1 1 2.80;1 1 1 5.00"""


def leukaemia() -> pd.DataFrame:
    rows = [[*map(float, row.split()), arm]
            for arm, text in (("6-MP", SIX_MP), ("Placebo", PLACEBO))
            for row in text.split(";")]
    df = pd.DataFrame(rows, columns=["Weeks", "Relapse", "sex", "logWBC",
                                     "Arm"])
    df["Sex"] = np.where(df.pop("sex") == 1, "M", "F")
    return df


def drawn(df=None, **fields):
    fields = {"plot_type": "survival", "x": "Weeks", "event_col": "Relapse",
              "group": "Arm", "cox": True,
              "cox_covariates": ["Sex", "logWBC"], "cox_reference": "6-MP",
              **fields}
    figure, spec = Figure(), PlotSpec(**fields)
    info = plotting.render(figure, spec, leukaemia() if df is None else df)
    return info, figure.axes[0], spec


# --------------------------------------------------------------------------
# Published results
# --------------------------------------------------------------------------
def test_the_leukaemia_trial_as_r_prints_it():
    """Rocke DM, BST 222 (UC Davis), lecture on stratified Cox models."""
    fitted = drawn()[0].cox.fit
    # treatment, sex (here female against male: the sign turns), log WBC
    assert fitted.beta == pytest.approx([1.504, -.315, 1.682], abs=6e-4)
    assert fitted.se == pytest.approx([.462, .455, .337], abs=6e-4)
    assert fitted.likelihood_ratio == pytest.approx(47.2, abs=.05)
    assert (fitted.n, fitted.events) == (42, 30)


def test_proportional_hazards_as_cox_zph():
    fitted = drawn()[0].cox.fit
    for at, stat, p in (([0], .036, .85), ([1], 5.420, .02),
                        ([2], .142, .71), ([0, 1, 2], 5.879, .12)):
        found = fitted.drift(at)
        assert found[0] == pytest.approx(stat, abs=6e-4)
        assert found[1] == pytest.approx(p, abs=6e-3)


def test_stratified_by_sex():
    info, _, spec = drawn(cox_covariates=["logWBC"], cox_strata="Sex")
    fitted = info.cox.fit
    assert fitted.beta == pytest.approx([.9981, 1.4537], abs=6e-5)
    assert fitted.se == pytest.approx([.4736, .3441], abs=6e-5)
    assert fitted.likelihood_ratio == pytest.approx(32.06, abs=6e-3)
    assert fitted.wald([0, 1])[0] == pytest.approx(22.75, abs=6e-3)
    assert fitted.score_test == pytest.approx(30.8, abs=.05)
    assert fitted.concordance == pytest.approx(.812, abs=6e-4)
    assert fitted.loglik == pytest.approx(-55.735, abs=6e-4)
    rows = cox.table(info.cox)
    assert [round(r[k], 3) for r in rows for k in (
        "Rapport de risques", "IC95 bas", "IC95 haut")] == [
            2.713, 1.072, 6.864, 4.279, 2.180, 8.398]
    assert [round(r["p"], 4) for r in rows] == [.0351, 0]
    assert "stratified by Sex" in methods.methods_text(spec, info, "en")


def test_five_terms_and_their_drift():
    df = leukaemia()
    male, placebo = df["Sex"] == "M", df["Arm"] == "Placebo"
    x = np.column_stack([placebo, df["logWBC"], male, df["logWBC"] * male,
                         placebo & male]).astype(float)
    fitted = cox.fit(df["Weeks"], df["Relapse"], x)
    assert fitted.beta == pytest.approx(
        [.37481, 1.06370, -4.98338, 1.23031, 2.17816], abs=6e-6)
    assert fitted.se == pytest.approx(
        [.55452, .47261, 2.11360, .63008, .91095], abs=6e-6)
    assert [round(fitted.drift([k])[0], 3) for k in range(5)] == [
        .136, 1.652, 1.266, .102, 1.637]
    assert fitted.drift(list(range(5)))[0] == pytest.approx(3.747, abs=6e-4)


def test_therneaus_example_worked_by_hand():
    """Six subjects, Efron's method: the solution has a closed form
    (`survival`, validation vignette, test data 1)."""
    fitted = cox.fit([1, 1, 6, 6, 8, 9], [1, 0, 1, 1, 0, 1],
                     np.c_[[1, 1, 1, 0, 0, 0]])
    turn = np.arccos(45 / 23 * np.sqrt(3 / 23))
    ratio = 2 * np.sqrt(23 / 3) * np.cos(turn / 3)
    assert fitted.beta[0] == pytest.approx(np.log(ratio), abs=1e-9)
    assert fitted.loglik_null == pytest.approx(-4.276666, abs=1e-6)
    assert fitted.loglik == pytest.approx(-3.358979, abs=5e-6)
    assert 1 / fitted.covariance[0, 0] == pytest.approx(.612632, abs=1e-6)
    assert fitted.score_test == pytest.approx((52 / 48) ** 2 / (83 / 144))


# --------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------
def test_the_score_test_of_two_groups_is_the_log_rank():
    rng = np.random.default_rng(5)
    times, events = rng.exponential(size=60), rng.random(60) < .7
    arm = np.arange(60) % 2
    chi2 = st.logrank({k: (times[arm == k], events[arm == k].astype(float))
                       for k in (0, 1)})[0]
    assert cox.fit(times, events, arm[:, None]).score_test \
        == pytest.approx(chi2)


def test_units_and_order_change_nothing():
    df = leukaemia()
    x = np.c_[df["Arm"] == "Placebo", df["logWBC"]].astype(float)
    one = cox.fit(df["Weeks"], df["Relapse"], x)
    order = np.random.default_rng(1).permutation(42)
    two = cox.fit(df["Weeks"][order] * 7, df["Relapse"][order],
                  (x * [1, 1e6] + [0, 5])[order])
    assert two.beta * [1, 1e6] == pytest.approx(one.beta)
    assert two.se * [1, 1e6] == pytest.approx(one.se)
    assert two.drift([1]) == pytest.approx(one.drift([1]))
    assert two.concordance == one.concordance


def test_concordance_counts_every_pair():
    rng = np.random.default_rng(4)
    times, events = rng.integers(1, 9, 50), rng.random(50) < .6
    risk, strata = rng.integers(0, 3, 50), rng.integers(0, 2, 50)
    agree = pairs = 0
    for i in range(50):
        for j in range(50):
            later = times[j] > times[i] or (times[j] == times[i]
                                            and not events[j])
            if events[i] and later and strata[i] == strata[j]:
                pairs += 1
                agree += 1 if risk[i] > risk[j] else \
                    .5 if risk[i] == risk[j] else 0
    assert cox.concordance(times.astype(float), events, risk.astype(float),
                           strata) == pytest.approx(agree / pairs)


def test_far_values_do_not_throw_the_search_off():
    """Full steps from zero overshoot here: the maximum must still be one."""
    rng = np.random.default_rng(6)
    for _ in range(20):
        x = np.exp(rng.normal(0, 2.5, (40, 2)))
        times = rng.exponential(1 / (1 + x[:, 0]))
        fitted = cox.fit(times, np.ones(40), x)
        order = np.argsort(times)
        z, eta = x[order], (x @ fitted.beta)[order]
        weight = np.exp(eta - eta.max())
        mean = np.array([(weight[k:, None] * z[k:]).sum(axis=0)
                         / weight[k:].sum() for k in range(40)])
        slope = (z - mean).sum(axis=0) / x.std(axis=0)
        assert np.abs(slope).max() < 1e-5
        assert fitted.loglik >= fitted.loglik_null


def test_simulated_effects_are_found_and_covered():
    """Two known effects, 400 trials of 120 subjects: the estimates centre
    on the truth, 95 % of the intervals hold it, and the tests of an effect
    and of a drift that do not exist cry wolf 5 % of the time."""
    rng = np.random.default_rng(8)
    truth = np.array([.6, -.4, 0.0])
    inside, estimates, false, drift = [], [], [], []
    for _ in range(400):
        x = np.c_[rng.random(120) < .5, rng.normal(size=(120, 2))]
        event = rng.exponential(np.exp(-x @ truth))
        leaves = rng.uniform(0, 4, 120)
        found = cox.fit(np.minimum(event, leaves), event <= leaves, x)
        estimates.append(found.beta)
        inside.append(abs(found.beta - truth) < 1.96 * found.se)
        false.append(abs(found.beta[2] / found.se[2]) > 1.96)
        drift.append(found.drift([0, 1, 2])[1] < .05)
    assert np.mean(estimates, axis=0) == pytest.approx(truth, abs=.04)
    assert np.mean(inside) == pytest.approx(.95, abs=.02)
    assert np.mean(false) < .085 and np.mean(drift) < .085


def test_an_effect_that_fades_is_seen():
    rng = np.random.default_rng(3)
    arm = np.arange(400) % 2
    # three times the risk until 0.5, a third of it afterwards
    early = rng.exponential(1 / np.where(arm == 1, 3, 1))
    late = .5 + rng.exponential(1 / np.where(arm == 1, 1 / 3, 1))
    times = np.where(early < .5, early, late)
    df = pd.DataFrame({"Weeks": times, "Relapse": 1, "Arm":
                       np.where(arm == 1, "new", "old"), "z": 1.0 * arm})
    info, _, _ = drawn(df, cox_covariates=[], cox_reference="old")
    assert any("changer avec le temps" in w and "stratifier par" in w.lower()
               for w in info.warnings)
    info, _, _ = drawn(df, cox_covariates=["z"], group="")
    assert any("découper en classes" in w for w in info.warnings)


# --------------------------------------------------------------------------
# What cannot be fitted says why
# --------------------------------------------------------------------------
@pytest.mark.parametrize("change, fields, words", [
    ({"same": 1.0}, {"cox_covariates": ["same"]}, "« same » n'apporte rien"),
    ({"one": "x"}, {"cox_covariates": ["one"]}, "« one » n'apporte rien"),
    ({"twice": lambda d: 2 * d["logWBC"] + 1},
     {"cox_covariates": ["logWBC", "twice"]}, "« twice » n'apporte rien"),
    ({"id": lambda d: [f"p{i}" for i in range(len(d))]},
     {"cox_covariates": ["id"]}, "42 catégories"),
    ({"id": lambda d: [f"p{i}" for i in range(len(d))]},
     {"cox_strata": "id"}, "42 catégories"),
    ({"safe": lambda d: np.where(d["Relapse"] == 1, "no", "yes")},
     {"cox_covariates": ["safe"]}, "« safe » n'a pas de valeur finie"),
    ({"Relapse": 0}, {}, "aucun événement"),
    ({}, {"group": "", "cox_covariates": []}, "choisissez un groupe")])
def test_what_has_no_answer_is_refused(change, fields, words):
    info, ax, _ = drawn(leukaemia().assign(**change), **fields)
    assert info.cox is None and not results.cox_rows(info)
    assert any(words in w for w in info.warnings), info.warnings
    assert ax.get_xlabel() == "Weeks"               # the curves stay
    forest, _, _ = drawn(leukaemia().assign(**change),
                         survival_view="forest", **fields)
    assert any(words in w for w in forest.warnings)


def test_no_estimate_rather_than_an_endless_interval():
    """Small tables where a ratio runs away: nothing infinite is shown, and
    nothing breaks."""
    rng = np.random.default_rng(12)
    fitted = refused = 0
    for _ in range(600):
        n = int(rng.integers(3, 14))
        x = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 3, n),
                             rng.normal(size=n)])[:, :rng.integers(1, 4)]
        events = rng.random(n) < .5
        if not events.any():
            continue
        found = cox.fit(rng.integers(1, 9, n) * 1e-300, events, x,
                        rng.integers(0, 3, n))
        if not isinstance(found, cox.Fit) or found.infinite:
            refused += 1
            continue
        fitted += 1
        with np.errstate(over="raise"):
            high = np.exp((found.beta + 1.96 * found.se) * x.std(axis=0))
        assert np.isfinite(high).all() and (found.se > 0).all()
    assert fitted > 80 and refused > 80


def test_incomplete_subjects_are_left_out_and_counted():
    df = leukaemia()
    df.loc[[0, 5], "logWBC"] = np.nan
    df.loc[7, "Sex"] = None
    info, _, _ = drawn(df)
    whole, _, _ = drawn(df.dropna())
    assert info.cox.fit.beta == pytest.approx(whole.cox.fit.beta)
    assert info.cox.left_out == 3
    assert any("3 sujet(s) laissé(s) de côté" in w for w in info.warnings)


def test_what_a_subject_lacks_keeps_it_out():
    df = leukaemia()
    whole = drawn(df, cox_covariates=["logWBC"], cox_strata="Sex")[0].cox.fit
    more = pd.concat([df, df.iloc[[5, 6]].assign(Weeks=-3.0),
                      df.iloc[[2, 3]].assign(Sex=None)], ignore_index=True)
    info, _, _ = drawn(more, cox_covariates=["logWBC", "Sex"],
                       cox_strata="Sex")      # ticked too: only a stratum
    assert info.cox.fit.beta == pytest.approx(whole.beta)
    assert info.cox.left_out == 2


def test_the_outcome_explains_nothing():
    info, _, _ = drawn(cox_covariates=["Weeks", "Relapse", "logWBC"])
    assert [t.name for t in info.cox.terms] == ["Arm", "logWBC"]


def test_groups_written_as_numbers_are_groups():
    df = leukaemia()
    df["Arm"] = np.tile([1, 2, 3], 14)
    rows = cox.table(drawn(df, cox_covariates=[], cox_reference="2")[0].cox)
    assert [r["Comparaison"] for r in rows] == ["1 contre 2", "3 contre 2"]


def test_few_events_are_pointed_out():
    df = leukaemia().iloc[::3]
    assert any("fragiles" in w for w in drawn(df)[0].warnings)
    assert not any("fragiles" in w for w in drawn()[0].warnings)


def test_the_reference_turns_the_ratio_over():
    placebo = cox.table(drawn(cox_reference="Placebo")[0].cox)[0]
    drug = cox.table(drawn(cox_reference="6-MP")[0].cox)[0]
    assert placebo["Comparaison"] == "6-MP contre Placebo"
    assert placebo["Rapport de risques"] == pytest.approx(
        1 / drug["Rapport de risques"])


def test_a_variable_of_three_categories_gets_one_p_value():
    df = leukaemia()
    df["Stage"] = np.tile(["I", "II", "III"], 14)
    rows = cox.table(drawn(df, cox_covariates=["Stage"])[0].cox)
    stage = [r for r in rows if r["Variable"] == "Stage"]
    assert [r["Comparaison"] for r in stage] == ["II contre I",
                                                 "III contre I"]
    assert stage[0]["p de la variable"] == stage[1]["p de la variable"]
    assert rows[0]["p de la variable"] == pytest.approx(rows[0]["p"])


# --------------------------------------------------------------------------
# On the page
# --------------------------------------------------------------------------
def test_the_forest_plot_shows_the_table():
    info, ax, _ = drawn(survival_view="forest", xlabel="Weeks", xmax=40.0,
                        ymax=1.0, title="Trial")
    rows = cox.table(info.cox)
    spans = [line.get_xdata() for line in ax.lines[1::2]]
    marks = [line.get_xdata()[0] for line in ax.lines[2::2]]
    for row, span, mark in zip(rows, spans, marks):
        assert list(span) == [row["IC95 bas"], row["IC95 haut"]]
        assert mark == row["Rapport de risques"]
    assert ax.get_xscale() == "log" and ax.get_title() == "Trial"
    assert ax.get_xlabel() == "Rapport de risques (IC 95 %)"
    assert ax.get_ylim() == (2.5, -.5)                # first row on top
    low, high = ax.get_xlim()
    assert high < 20                    # the 40 weeks were for the curves
    assert low < min(s[0] for s in spans) and high > max(s[1] for s in spans)
    assert ax.texts[0].get_text().startswith("4.50 (1.82 - ")


@pytest.mark.parametrize("low, high", [(.7, 1.4), (.02, 60), (1e-6, 1e7),
                                       (.4, 9)])
def test_a_forest_plot_has_few_round_ticks(low, high):
    ticks = plotting.forest_ticks(low, high)
    assert 1 in ticks and len(ticks) <= 7
    assert all(low <= t <= high for t in ticks)


def test_headline_methods_and_report():
    info, _, spec = drawn(survival_view="forest")
    line = " ".join(results.headline(info, spec))
    assert "42 sujets, 30 événements" in line and "concordance 0.851" in line
    assert "Cox" in [title for title, _, _ in results.tables(info)]
    text = methods.methods_text(spec, info, "en")
    assert "Cox proportional hazards regression on Arm, Sex and logWBC" \
        in text and "global P = 0.118" in text
    assert "Kaplan-Meier" not in text
    assert "Kaplan-Meier" in methods.methods_text(*drawn()[2:], drawn()[0],
                                                  "en")
    assert ("Régression de Cox", "Arm, Sex, logWBC") in \
        analysis_report.settings(spec, info)


def test_the_example_shows_what_adjusting_changes():
    """Raw curves apart, and yet no effect of its own for the treatment."""
    table = demo.cohort()
    settings = {**table.meta["plot"], "survival_view": "curves"}
    info = plotting.render(Figure(), PlotSpec(**settings), table.df)
    assert info.omnibus[2] < .01 < .05 < cox.table(info.cox)[0]["p"]
    assert not info.warnings


def test_the_panel_fits_the_model(window):
    window.project.add_dataset(Dataset("T", leukaemia()))
    spec = window.project.add_plot(PlotSpec(
        name="S", dataset="T", plot_type="survival", x="Weeks", group="Arm",
        event_col="Relapse"))
    window._sync_tabs(window.project.plots.index(spec))
    window._render_now()
    panel, table = window.inspector, window.stats_panel
    assert not panel.chk_cox.isHidden() and panel.lst_cox.isHidden()
    assert not table.tabs.isTabVisible(table.tabs.indexOf(table.cox))
    panel.chk_cox.setChecked(True)
    window._render_now()
    assert not panel.lst_cox.isHidden()
    assert [panel.cmb_cox_ref.itemText(i)
            for i in range(panel.cmb_cox_ref.count())] == ["", "6-MP",
                                                           "Placebo"]
    panel.cmb_cox_ref.setCurrentText("Placebo")
    window._render_now()
    assert spec.cox_reference == "Placebo"
    assert table.tabs.isTabVisible(table.tabs.indexOf(table.cox))
    assert table.cox.rowCount() == 1
    spec.cox_covariates, spec.cox_strata = ["logWBC"], "Sex"
    window._auto_map(spec, window.project.get_dataset("T"))
    assert (spec.cox_covariates, spec.cox_strata, spec.cox_reference) == (
        [], "", "")


def test_a_renamed_column_is_followed():
    spec = PlotSpec(dataset="T", cox_covariates=["age", "sex"],
                    cox_strata="sex")
    spec.rename_column("T", "sex", "gender")
    assert (spec.cox_covariates, spec.cox_strata) == (["age", "gender"],
                                                      "gender")


def test_a_missing_covariate_is_named():
    info, _, _ = drawn(leukaemia().drop(columns="logWBC"))
    assert "logWBC" in info.warnings[0] and info.cox is None


def test_large_cohorts_are_quick():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 6))
    fitted = cox.fit(rng.exponential(np.exp(-.3 * x[:, 0])),
                     rng.random(20000) < .5, x)
    assert fitted.beta[0] == pytest.approx(.3, abs=.04)
    assert abs(sps.norm.ppf(fitted.drift([0])[1])) < 4
