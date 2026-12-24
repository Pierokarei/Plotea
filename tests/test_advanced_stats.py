"""Dunnett, repeated measures and outlier flagging, checked against
independent computations rather than against themselves."""
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from scipy import stats as sps

from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import render


def draw(spec: PlotSpec, df: pd.DataFrame):
    return render(Figure(figsize=(4, 3)), spec, df)


@pytest.fixture
def within_subject():
    """Ten subjects measured in three conditions, with a real effect."""
    rng = np.random.default_rng(3)
    rows = []
    for subject in range(10):
        base = rng.normal(100, 12)          # large between-subject spread
        for condition, shift in (("Avant", 0), ("Traitement", 9),
                                 ("Après", 4)):
            rows.append({"Sujet": f"S{subject + 1}", "Condition": condition,
                         "Mesure": base + shift + rng.normal(0, 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Repeated measures
# --------------------------------------------------------------------------
def test_rm_anova_matches_a_least_squares_fit():
    """Same F as a dummy-coded regression, by a completely different route.

    The module computes sums of squares from condition and subject means;
    this recomputes the effect as the residual variance a full model removes
    compared with one that knows only the subjects.
    """
    rng = np.random.default_rng(7)
    n, k = 12, 4
    grid = (rng.normal(0, 5, size=(n, 1))          # subject
            + np.array([0.0, 1.5, 3.0, 2.0])       # condition
            + rng.normal(0, 1.2, size=(n, k)))
    paired = {f"C{j + 1}": {f"S{i + 1}": grid[i, j] for i in range(n)}
              for j in range(k)}

    rows, message = st.repeated_measures_anova(paired)
    mine = {r["Source"]: r for r in rows}

    y = grid.reshape(-1)
    conditions = np.zeros((y.size, k))
    conditions[np.arange(y.size), np.tile(np.arange(k), n)] = 1
    subjects = np.zeros((y.size, n))
    subjects[np.arange(y.size), np.repeat(np.arange(n), k)] = 1

    def rss(matrix):
        beta, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        residual = y - matrix @ beta
        return float(residual @ residual)

    full = np.column_stack([conditions, subjects[:, 1:]])
    without = np.column_stack([np.ones(y.size), subjects[:, 1:]])
    df_error = y.size - np.linalg.matrix_rank(full)
    f_ols = ((rss(without) - rss(full)) / (k - 1)) / (rss(full) / df_error)

    assert mine["Conditions"]["F"] == pytest.approx(f_ols, rel=1e-9)
    assert mine["Conditions"]["ddl"] == k - 1
    assert mine["Résidus"]["ddl"] == (k - 1) * (n - 1)
    assert "epsilon" in message


def test_rm_anova_needs_subjects_seen_everywhere():
    """A subject missing from a condition cannot be half-counted."""
    paired = {"A": {"s1": 1.0, "s2": 2.0, "s3": 3.0},
              "B": {"s1": 2.0, "s2": 3.0},              # s3 absent
              "C": {"s1": 4.0, "s2": 4.5, "s3": 5.0}}
    conditions, subjects, grid = st.complete_cases(paired)
    assert subjects == ["s1", "s2"], subjects
    assert grid.shape == (2, 3)


def test_rm_anova_says_why_it_cannot_run():
    rows, message = st.repeated_measures_anova(
        {"A": {"s1": 1.0}, "B": {"s2": 2.0}})      # no subject in common
    assert rows == []
    assert "aucun sujet" in message.lower()


@pytest.mark.parametrize("size", [3, 4, 6])
def test_sphericity_holds_under_compound_symmetry(size):
    """Equal variances and equal covariances is the textbook spherical case."""
    rng = np.random.default_rng(11)
    cov = np.full((size, size), 4.0) + np.eye(size) * 6.0
    sample = rng.multivariate_normal(np.zeros(size), cov, size=4000)
    assert st.greenhouse_geisser(sample) == pytest.approx(1.0, abs=0.02)


def test_sphericity_stays_inside_its_bounds():
    """Epsilon lives in [1/(k-1), 1], and two conditions are always spherical."""
    rng = np.random.default_rng(5)
    skewed = rng.multivariate_normal(np.zeros(4),
                                     np.diag([1.0, 1.0, 1.0, 40.0]), size=400)
    epsilon = st.greenhouse_geisser(skewed)
    assert 1 / 3 <= epsilon < 1
    _, _, grid = st.complete_cases({"A": {"s1": 1.0, "s2": 2.0, "s3": 4.0},
                                    "B": {"s1": 2.0, "s2": 2.5, "s3": 5.5}})
    assert st.greenhouse_geisser(grid) == 1.0


def test_repeated_measures_reaches_the_figure(within_subject):
    spec = PlotSpec(plot_type="bar", group="Condition", y=["Mesure"],
                    stats_enabled=True, stats_test="rm_anova",
                    stats_pair_by="Sujet")
    info = draw(spec, within_subject)

    assert not info.warnings, info.warnings
    assert info.anova_title == "ANOVA à mesures répétées"
    assert [r["Source"] for r in info.anova] == ["Conditions", "Sujets",
                                                 "Résidus"]
    assert info.omnibus[0] == "ANOVA à mesures répétées"
    # the follow-up comparisons stay within subject
    assert {c.test for c in info.comparisons} == {"t apparié"}


def test_repeated_measures_demands_the_pairing_column(within_subject):
    spec = PlotSpec(plot_type="bar", group="Condition", y=["Mesure"],
                    stats_enabled=True, stats_test="rm_anova")
    info = draw(spec, within_subject)
    assert info.comparisons == []
    assert any("appariement" in w for w in info.warnings), info.warnings


def test_the_subject_variance_leaves_the_error_term(within_subject):
    """The point of the design: what a between-subject ANOVA cannot see.

    The same numbers analysed as independent groups keep the subject spread
    inside the residual, so the effect is swamped.
    """
    paired = {}
    for condition, sub in within_subject.groupby("Condition"):
        paired[condition] = dict(zip(sub["Sujet"], sub["Mesure"]))
    rows, _ = st.repeated_measures_anova(paired)
    within_p = rows[0]["p"]

    groups = {c: sub["Mesure"].to_numpy()
              for c, sub in within_subject.groupby("Condition")}
    between_p = float(sps.f_oneway(*groups.values()).pvalue)

    assert within_p < 0.01
    assert between_p > 0.2
    assert within_p < between_p


# --------------------------------------------------------------------------
# Dunnett
# --------------------------------------------------------------------------
def test_dunnett_matches_scipy_and_compares_only_with_the_control():
    rng = np.random.default_rng(7)
    groups = {"Contrôle": rng.normal(10, 2, 9), "Dose 1": rng.normal(12, 2, 9),
              "Dose 2": rng.normal(14, 2, 9), "Dose 3": rng.normal(10.5, 2, 9)}

    comps = st.pairwise(groups, test="dunnett", mode="vs_control",
                        control="Contrôle")
    expected = sps.dunnett(*[groups[k] for k in ("Dose 1", "Dose 2", "Dose 3")],
                           control=groups["Contrôle"],
                           random_state=np.random.default_rng(12345))

    assert [c.b for c in comps] == ["Dose 1", "Dose 2", "Dose 3"]
    assert {c.a for c in comps} == {"Contrôle"}
    for comp, p in zip(comps, expected.pvalue):
        assert comp.p == pytest.approx(float(p), abs=1e-12)
        assert comp.p_adj == comp.p, "Dunnett corrige déjà la multiplicité"
        assert comp.test == "Dunnett"


def test_dunnett_gives_the_same_answer_twice():
    """SciPy integrates by Monte Carlo; a figure must not change on redraw."""
    rng = np.random.default_rng(1)
    groups = {"T": rng.normal(0, 1, 12), "A": rng.normal(1, 1, 12),
              "B": rng.normal(2, 1, 12)}
    first = st.pairwise(groups, test="dunnett", mode="vs_control", control="T")
    second = st.pairwise(groups, test="dunnett", mode="vs_control", control="T")
    assert [c.p for c in first] == [c.p for c in second]


def test_dunnett_without_a_control_explains_itself(within_subject):
    spec = PlotSpec(plot_type="bar", group="Condition", y=["Mesure"],
                    stats_enabled=True, stats_test="dunnett")
    info = draw(spec, within_subject)
    assert info.comparisons == []
    assert any("contrôle" in w for w in info.warnings), info.warnings


def test_dunnett_beats_all_pairs_for_the_same_question():
    """Fewer comparisons and a sharper correction when only the control matters.

    Six pairs corrected by Holm cost more than three Dunnett contrasts on the
    same data, which is the whole reason the test exists.
    """
    rng = np.random.default_rng(4)
    groups = {"Contrôle": rng.normal(10, 1.5, 10),
              "A": rng.normal(11.4, 1.5, 10),
              "B": rng.normal(11.6, 1.5, 10),
              "C": rng.normal(11.5, 1.5, 10)}
    dunnett = {c.b: c.p_adj for c in st.pairwise(
        groups, test="dunnett", mode="vs_control", control="Contrôle")}
    holm = {c.b: c.p_adj for c in st.pairwise(
        groups, test="student", correction="holm", mode="all_pairs")
        if c.a == "Contrôle"}
    assert set(dunnett) == set(holm)
    assert all(dunnett[k] < holm[k] for k in dunnett), (dunnett, holm)


# --------------------------------------------------------------------------
# Outliers
# --------------------------------------------------------------------------
def test_grubbs_on_the_published_example():
    """The eight-value set from the NIST handbook: G = 2.4687."""
    sample = [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57]
    flagged = st.grubbs(sample)
    assert len(flagged) == 1
    assert flagged[0]["value"] == 245.57
    assert flagged[0]["G"] == pytest.approx(2.4687, abs=5e-4)
    assert flagged[0]["p"] < 0.001


def test_grubbs_leaves_clean_data_alone():
    rng = np.random.default_rng(12)
    for _ in range(20):
        assert st.grubbs(rng.normal(0, 1, 40)) == []


def test_grubbs_does_not_eat_the_sample():
    """Each removal narrows the spread, so the next point looks extreme.

    Without a budget the test walks through the whole sample; a tenth is as
    far as it is allowed to go.
    """
    rng = np.random.default_rng(2)
    values = list(rng.normal(0, 1, 40)) + [12.0, -11.0, 13.5]
    flagged = st.grubbs(values)
    assert 3 <= len(flagged) <= max(1, int(0.1 * len(values)))


def test_rout_on_the_worked_example_of_its_authors():
    """Motulsky and Brown 2006, table 1: residuals of a fit of three
    parameters to thirteen points, RSDR 78.24."""
    residuals = [.31, 7.85, -17.26, 25.38, 31.05, 35.16, -40.49, 49.48,
                 56.23, -76.82, -108.51, -302.88, -395.21]
    five = st.far_residuals(residuals, 78.24, 3, .05)
    assert [h["index"] for h in five] == [12, 11]
    assert [round(h["t"], 2) for h in five] == [5.05, 3.87]
    assert [round(h["p"], 4) for h in five] == [.0005, .0031]
    assert [h["seuil"] for h in five] == pytest.approx([.0039, .0077],
                                                       abs=1e-4)
    assert [h["index"] for h in st.far_residuals(
        residuals, 78.24, 3, .01)] == [12]


@pytest.mark.parametrize("n, count, low, high, q, published", [
    (10, 0, 0, 0, .05, 95.13), (10, 0, 0, 0, .01, 98.65),
    (10, 1, 50, 75, .01, 78.11), (10, 1, 100, 125, .01, 15.38),
    (100, 2, 50, 75, .01, 29.08)])
def test_rout_finds_as_often_as_prism_says(n, count, low, high, q,
                                           published):
    """GraphPad's own simulations: how often nothing is flagged, in % -
    normal values (100, SD 15), outliers further by `low` to `high`."""
    rng = np.random.default_rng(6)
    runs = 2000
    nothing = 100 / runs * sum(
        not st.rout(np.r_[rng.normal(100, 15, n - count),
                          100 + rng.uniform(low, high, count)], q)
        for _ in range(runs))
    error = 100 * np.sqrt(published / 100 * (1 - published / 100) / runs)
    assert abs(nothing - published) < 3.5 * error


def test_rout_holds_each_rank_to_its_own_threshold():
    """Four of twenty equally far, p = 0.0018: too much for the furthest
    alone (0.0005), not for the fourth (0.002) - and the others follow it."""
    far = float(sps.t.isf(.0009, 19))
    residuals = [0.1 * k for k in range(1, 17)] + [far] * 4
    assert sorted(h["index"] for h in st.far_residuals(residuals, 1.0)) == \
        [16, 17, 18, 19]
    assert st.far_residuals(residuals[:-1] + [0.0], 1.0) == []


def test_rout_sees_two_outliers_that_hide_each_other():
    values = [10.1, 9.8, 10.3, 9.9, 10.0, 10.2, 9.7, 10.4, 25.0, 25.5]
    assert st.grubbs(values) == []
    assert sorted(h["value"] for h in st.rout(values)) == [25.0, 25.5]
    # wherever they are written, whatever the unit, and gaps do not count
    turned = [np.nan, *(1e-6 * v for v in reversed(values))]
    assert sorted(h["index"] for h in st.rout(turned)) == [1, 2]


def test_rout_does_not_judge_without_a_scatter():
    assert st.rout([5.0] * 9 + [7.0]) == []
    assert st.rout([0.1 + 0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 4.0]) == []
    assert st.rout([1.0, 9.0]) == [] and st.rout([]) == []


def test_the_robust_mean_settles():
    """The centre is where the pulls balance, on the scale it has there."""
    rng = np.random.default_rng(9)
    for n in (3, 4, 6, 11, 40):
        for _ in range(60):
            x = rng.standard_t(2, n)
            centre, scale = st.robust_mean(x)
            pull = (x - centre) / (1 + ((x - centre) / scale) ** 2)
            assert abs(pull.sum()) < 1e-8 * n * scale


def test_the_method_chosen_is_the_one_shown_and_said():
    from plotea.core import analysis_report, methods
    from plotea.core.plotting import render
    frame = pd.DataFrame({"Groupe": ["A"] * 10, "Valeur": [
        10.1, 9.8, 10.3, 9.9, 10.0, 10.2, 9.7, 10.4, 25.0, 25.5]})
    spec = PlotSpec(plot_type="bar", group="Groupe", y=["Valeur"],
                    stats_enabled=True, design="independent")
    assert not draw(spec, frame).outliers
    spec.outlier_method, spec.outlier_q = "rout", 0.5
    info = render(Figure(), spec, frame)
    assert [r["Valeur"] for r in info.outliers] == [25.5, 25.0]
    assert info.outliers[0]["Seuil de p"] == pytest.approx(.0005)
    assert ("Valeurs aberrantes", "ROUT (Q = 0.5 %)") in \
        analysis_report.settings(spec, info)
    two = pd.concat([frame, frame.assign(Groupe="B")])
    info = render(Figure(), spec, two)
    assert "ROUT (Q = 0,5 %) a signalé 4" in \
        methods.methods_text(spec, info, "fr")
    assert "ROUT method (Q = 0.5%) flagged 4" in \
        methods.methods_text(spec, info, "en")


def test_outliers_are_listed_without_being_removed():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        "Groupe": ["A"] * 12 + ["B"] * 12,
        "Valeur": list(rng.normal(100, 8, 12)) + list(rng.normal(100, 8, 12)),
    })
    frame.loc[0, "Valeur"] = 400.0

    info = draw(PlotSpec(plot_type="bar", group="Groupe", y=["Valeur"]), frame)

    assert [r["Groupe"] for r in info.outliers] == ["A"]
    assert info.outliers[0]["Valeur"] == 400.0
    # and the descriptive table still counts it: flagging is not excluding
    counts = {r["Groupe"]: r["n"] for r in info.descriptives}
    assert counts == {"A": 12, "B": 12}


def test_outliers_do_not_wait_for_the_comparisons():
    """Descriptive, so it shows up without switching the statistics on."""
    frame = pd.DataFrame({"Groupe": ["A"] * 10,
                          "Valeur": [1, 1.1, 0.9, 1.05, 0.95, 1.02, 0.98,
                                     1.01, 0.99, 9.0]})
    info = draw(PlotSpec(plot_type="bar", group="Groupe", y=["Valeur"]), frame)
    assert info.outliers and info.outliers[0]["Valeur"] == 9.0


# --------------------------------------------------------------------------
# Dunn's test, the follow-up of Kruskal-Wallis
# --------------------------------------------------------------------------
def test_dunn_on_two_groups_is_the_kruskal_wallis_test():
    """With two groups Dunn's z squared is Kruskal-Wallis' H, ties
    included: two derivations that share nothing but the ranks."""
    rng = np.random.default_rng(1)
    a = np.round(rng.normal(0, 1, 9), 1)       # rounded: there are ties
    b = np.round(rng.normal(1, 1, 11), 1)
    z = st.dunn({"A": a, "B": b}, [("A", "B")])[0].stat
    assert z ** 2 == pytest.approx(sps.kruskal(a, b).statistic, rel=1e-12)


def test_kruskal_dunn_runs_dunn_not_mann_whitney():
    rng = np.random.default_rng(3)
    groups = {k: rng.normal(m, 1, 8) for k, m in
              (("A", 0.0), ("B", 1.5), ("C", 0.2))}
    comps = st.pairwise(groups, "kruskal_dunn", "holm")
    assert {c.test for c in comps} == {"Dunn"}
    raw = [c.p for c in comps]
    assert [c.p_adj for c in comps] == pytest.approx(st.adjust(raw, "holm"))
    # ranked once across all three groups, not pair by pair
    mw = sps.mannwhitneyu(groups["A"], groups["B"]).pvalue
    assert comps[0].p != pytest.approx(mw)


def test_a_test_chosen_by_name_brings_its_own_global_test():
    # normal by construction: the quantiles of a normal distribution
    shape = sps.norm.ppf(np.linspace(0.02, 0.98, 30))
    normal = {k: shape + m for k, m in (("A", 0.0), ("B", 0.5), ("C", 1.0))}
    assert st.omnibus(normal)[0] == "ANOVA de Welch"
    assert st.omnibus(normal, "kruskal_dunn")[0] == "Kruskal-Wallis"
    assert st.omnibus(normal, "anova_tukey")[0] == "ANOVA à un facteur"
    # skewed by construction: the shape of the data never decides
    skew = sps.expon.ppf(np.linspace(0.02, 0.98, 30)) ** 2
    skewed = {k: skew + m for k, m in (("A", 0.0), ("B", 0.5), ("C", 1.0))}
    assert st.omnibus(skewed)[0] == "ANOVA de Welch"
    assert st.omnibus(skewed, "kruskal_dunn")[0] == "Kruskal-Wallis"
    assert st.omnibus(skewed, "anova_tukey")[0] == "ANOVA à un facteur"
