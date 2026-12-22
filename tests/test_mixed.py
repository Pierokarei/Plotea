"""The mixed model: repeated measures, some of them missing.

Checked against what R publishes for incomplete tables, against the
textbook ANOVA when nothing is missing, and by simulation for the rest: the
rate of false alarms, and the bias that dropping incomplete subjects makes.
"""
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from scipy.optimize import minimize

from plotea.core import demo, methods, mixed, results
from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import CELL_SEP, render

#: Shoe wear, ten boys, one material on each foot (Box, Hunter and Hunter;
#: `shoes` in R's MASS).
SHOES = {"A": [13.2, 8.2, 10.9, 14.3, 10.7, 6.6, 9.5, 10.8, 8.8, 13.3],
         "B": [14.0, 8.8, 11.2, 14.2, 11.8, 6.4, 9.8, 11.3, 9.3, 13.6]}

#: Prater's petrol data, two to four measures per crude oil (`petrol` in
#: MASS): oil, SG, VP, V10, EP, yield.
PETROL = """
A 50.8 8.6 190 205 12.2|A 50.8 8.6 190 275 22.3|A 50.8 8.6 190 345 34.7
A 50.8 8.6 190 407 45.7|B 40.8 3.5 210 218 8.0|B 40.8 3.5 210 273 13.1
B 40.8 3.5 210 347 26.6|C 40.0 6.1 217 212 7.4|C 40.0 6.1 217 272 18.2
C 40.0 6.1 217 340 30.4|D 38.4 6.1 220 235 6.9|D 38.4 6.1 220 300 15.2
D 38.4 6.1 220 365 26.0|D 38.4 6.1 220 410 33.6|E 40.3 4.8 231 307 14.4
E 40.3 4.8 231 367 26.8|E 40.3 4.8 231 395 34.9|F 32.2 5.2 236 267 10.0
F 32.2 5.2 236 360 24.8|F 32.2 5.2 236 402 31.7|G 41.3 1.8 267 235 2.8
G 41.3 1.8 267 275 6.4|G 41.3 1.8 267 358 16.1|G 41.3 1.8 267 416 27.8
H 38.1 1.2 274 285 5.0|H 38.1 1.2 274 365 17.6|H 38.1 1.2 274 444 32.1
I 32.2 2.4 284 351 14.0|I 32.2 2.4 284 424 23.2|J 31.8 0.2 316 365 8.5
J 31.8 0.2 316 379 14.7|J 31.8 0.2 316 428 18.0"""


def by_column(grid) -> dict:
    return {f"c{j}": dict(enumerate(grid[:, j]))
            for j in range(grid.shape[1])}


def in_cells(arrays, apart=True) -> dict:
    """[subjects x B] for each level of A."""
    return {(f"a{i}", f"b{j}"): {f"{i}-{s}" if apart else str(s): v
                                 for s, v in enumerate(array[:, j])}
            for i, array in enumerate(arrays)
            for j in range(array.shape[1])}


def with_holes(rng, grid, share=0.2):
    grid = grid.copy()
    grid[rng.random(grid.shape) < share] = np.nan
    return grid


# --------------------------------------------------------------------------
# Published results
# --------------------------------------------------------------------------
def test_kenward_roger_is_the_one_of_pbkrtest():
    """The vignette of R's pbkrtest: complete, then two measures removed."""
    paired = {k: dict(enumerate(v)) for k, v in SHOES.items()}
    whole = mixed.one_factor(paired)["effects"][0][1]
    assert whole["F"] == pytest.approx(11.215, abs=5e-4)
    assert whole["ddf"] == pytest.approx(9.0)
    del paired["A"][0], paired["B"][1]
    holed = mixed.one_factor(paired)["effects"][0][1]
    assert holed["F"] == pytest.approx(5.9893, abs=5e-5)
    assert holed["ddf"] == pytest.approx(7.0219, abs=5e-5)


def test_reml_is_the_one_of_nlme():
    """lme(Y ~ SG + VP + V10 + EP, random = ~ 1 | No), covariates centred."""
    rows = [r.split() for line in PETROL.split("\n") for r in line.split("|")
            if r]
    values = np.array([[float(v) for v in r[1:]] for r in rows])
    x = values[:, :4] - values[:, :4].mean(axis=0)
    model = mixed.fit(values[:, 4], np.column_stack([np.ones(32), x]),
                      [r[0] for r in rows])
    assert np.sqrt(model["variances"]) == pytest.approx([1.445, 1.872],
                                                        abs=6e-4)
    assert model["beta"] == pytest.approx(
        [19.7068, 0.21940, 0.54586, -0.15424, 0.157177], abs=2e-5)
    assert np.sqrt(np.diag(model["phi"])) == pytest.approx(
        [0.5683, 0.14695, 0.52057, 0.039966, 0.0055878], abs=2e-4)
    assert model["loglik"] == pytest.approx(-76.19098, abs=1e-4)


# --------------------------------------------------------------------------
# Nothing missing: the analyses of variance
# --------------------------------------------------------------------------
@pytest.mark.parametrize("alike", [2.0, 0.0, -0.9])
def test_complete_it_is_the_repeated_measures_anova(alike):
    """Even when subjects resemble themselves less than others (-0.9)."""
    rng = np.random.default_rng(3)
    grid = rng.normal(size=(7, 4))
    grid += alike * (grid.mean(axis=1, keepdims=True) if alike < 0
                     else rng.normal(size=(7, 1)))
    paired = by_column(grid)
    rows, message = st.repeated_measures_anova(paired)
    found = mixed.one_factor(paired)
    test = found["effects"][0][1]
    assert test["F"] == pytest.approx(rows[0]["F"])
    assert (test["df"], test["ddf"]) == pytest.approx((3, 18))
    assert test["p"] == pytest.approx(rows[0]["p"])
    assert test["epsilon"] == pytest.approx(st.greenhouse_geisser(grid))
    if alike:
        assert (found["variances"][0][1] < 0) == (alike < 0)
    # and each pair, the pooled error over the subjects
    pair = mixed.compare(found, "c0", "c2")
    error = np.sqrt(2 * rows[2]["MS"] / 7)
    assert pair["t"] == pytest.approx(
        (grid[:, 0] - grid[:, 2]).mean() / error)
    assert pair["ddf"] == pytest.approx(18)


def test_one_factor_repeated_is_the_split_plot_anova():
    rng = np.random.default_rng(4)
    g = np.array([rng.normal(size=(5, 4)) + 2 * rng.normal(size=(5, 1))
                  for _ in range(3)])                       # a, subject, b
    a, n, b = g.shape
    grand, of_a, of_b = g.mean(), g.mean((1, 2)), g.mean((0, 1))
    cell, own = g.mean(axis=1), g.mean(axis=2)
    ss_a = n * b * ((of_a - grand) ** 2).sum()
    ss_s = b * ((own - of_a[:, None]) ** 2).sum()
    ss_b = a * n * ((of_b - grand) ** 2).sum()
    ss_ab = n * ((cell - of_a[:, None] - of_b + grand) ** 2).sum()
    ss_e = ((g - grand) ** 2).sum() - ss_a - ss_s - ss_b - ss_ab
    between, within = a * (n - 1), a * (n - 1) * (b - 1)
    expected = [(ss_a / (a - 1) / (ss_s / between), between),
                (ss_b / (b - 1) / (ss_e / within), within),
                (ss_ab / ((a - 1) * (b - 1)) / (ss_e / within), within)]
    found = mixed.two_factors(in_cells(g), "A", "B")
    assert found["repeated"] == "second"
    for (_, test), (f, ddf) in zip(found["effects"], expected):
        assert (test["F"], test["ddf"]) == pytest.approx((f, ddf))
    # sphericity is that of the mice around their own group
    around = (g - cell[:, None, :]).reshape(-1, b)
    assert found["effects"][1][1]["epsilon"] == pytest.approx(
        st.greenhouse_geisser(around))
    # the factors the other way round: the same analysis
    turned = {(b, a): v for (a, b), v in in_cells(g).items()}
    other = mixed.two_factors(turned, "B", "A")
    assert other["repeated"] == "first"
    assert [t["p"] for _, t in other["effects"]] == pytest.approx(
        [found["effects"][i][1]["p"] for i in (1, 0, 2)])
    assert other["effects"][0][1]["p_gg"] == pytest.approx(
        found["effects"][1][1]["p_gg"])


def test_both_factors_repeated_each_has_its_own_error():
    rng = np.random.default_rng(5)
    g = (rng.normal(size=(6, 3, 4)) + rng.normal(size=(6, 3, 1))
         + rng.normal(size=(6, 1, 4)) + rng.normal(size=(6, 1, 1)))
    n, a, b = g.shape
    m, s, fa, fb = g.mean(), g.mean((1, 2)), g.mean((0, 2)), g.mean((0, 1))
    sa, sb, ab = g.mean(2), g.mean(1), g.mean(0)
    rest = (g - sa[:, :, None] - sb[:, None, :] - ab + s[:, None, None]
            + fa[:, None] + fb - m)
    expected = [
        (n * b * ((fa - m) ** 2).sum() / (a - 1),
         b * ((sa - s[:, None] - fa + m) ** 2).sum(), (n - 1) * (a - 1)),
        (n * a * ((fb - m) ** 2).sum() / (b - 1),
         a * ((sb - s[:, None] - fb + m) ** 2).sum(), (n - 1) * (b - 1)),
        (n * ((ab - fa[:, None] - fb + m) ** 2).sum() / ((a - 1) * (b - 1)),
         (rest ** 2).sum(), (n - 1) * (a - 1) * (b - 1))]
    found = mixed.two_factors(in_cells([g[:, i] for i in range(a)], False),
                              "A", "B")
    assert found["repeated"] == "both"
    for (_, test), (ms, ss, ddf) in zip(found["effects"], expected):
        assert (test["F"], test["ddf"]) == pytest.approx((ms / (ss / ddf),
                                                          ddf))


# --------------------------------------------------------------------------
# With holes
# --------------------------------------------------------------------------
def test_no_other_variances_are_more_likely():
    """The REML likelihood written out in one matrix, and maximised apart."""
    rng = np.random.default_rng(6)
    grid = with_holes(rng, rng.normal(size=(9, 4))
                      + 1.5 * rng.normal(size=(9, 1)))
    subject, level = np.nonzero(np.isfinite(grid))
    y = grid[subject, level]
    x = np.eye(4)[level]
    same = (subject[:, None] == subject).astype(float)

    def deviance(theta):
        v = theta[0] * same + theta[1] * np.eye(y.size)
        if np.linalg.eigvalsh(v)[0] <= 1e-9:
            return 1e9
        logdet = np.linalg.slogdet(v)[1]
        vi = np.linalg.inv(v)
        a = x.T @ vi @ x
        r = y - x @ np.linalg.solve(a, x.T @ vi @ y)
        return logdet + np.linalg.slogdet(a)[1] + r @ vi @ r

    with np.errstate(all="ignore"):
        apart = minimize(deviance, [1, 1], method="Nelder-Mead",
                         options={"xatol": 1e-9, "fatol": 1e-12})
    found = mixed.one_factor(by_column(grid))
    assert [v for _, v in found["variances"]] == pytest.approx(
        list(apart.x), rel=1e-5)
    # and the means are those of generalised least squares
    v = np.linalg.inv(apart.x[0] * same + apart.x[1] * np.eye(y.size))
    assert [row["mean"] for row in mixed.means(found)] == pytest.approx(
        list(np.linalg.solve(x.T @ v @ x, x.T @ v @ y)), rel=1e-5)


def test_the_scaled_f_written_out_in_whole_matrices():
    """Kenward and Roger (1997), three degrees of freedom, with holes: the
    whole covariance in one matrix, its derivatives by finite differences,
    and the F of which it takes the first two moments."""
    rng = np.random.default_rng(16)
    grid = with_holes(rng, rng.normal(size=(6, 4))
                      + rng.normal(size=(6, 1)), 0.25)
    subject, level = np.nonzero(np.isfinite(grid))
    y, x = grid[subject, level], np.eye(4)[level]
    parts = [(subject[:, None] == subject).astype(float), np.eye(y.size)]
    found = mixed.one_factor(by_column(grid))
    theta = np.array([v for _, v in found["variances"]])

    def inverse(t):
        return np.linalg.inv(t[0] * parts[0] + t[1] * parts[1])

    vi, step = inverse(theta), 1e-5
    v = np.linalg.inv(vi)
    d = [(inverse(theta + step * e) - inverse(theta - step * e)) / (2 * step)
         for e in np.eye(2)]
    phi = np.linalg.inv(x.T @ vi @ x)
    p = [x.T @ di @ x for di in d]
    q = [[x.T @ di @ v @ dj @ x for dj in d] for di in d]
    info = np.array([[np.trace(d[i] @ v @ d[j] @ v) / 2
                      - np.trace(phi @ q[i][j])
                      + np.trace(phi @ p[i] @ phi @ p[j]) / 2
                      for j in (0, 1)] for i in (0, 1)])
    w = np.linalg.inv(info)
    both = [(i, j) for i in (0, 1) for j in (0, 1)]
    adjusted = phi + 2 * phi @ sum(
        w[i, j] * (q[i][j] - p[i] @ phi @ p[j]) for i, j in both) @ phi
    lines = np.array([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1.0]])
    m = lines.T @ np.linalg.inv(lines @ phi @ lines.T) @ lines @ phi
    a1 = sum(w[i, j] * np.trace(m @ p[i] @ phi) * np.trace(m @ p[j] @ phi)
             for i, j in both)
    a2 = sum(w[i, j] * np.trace(m @ p[i] @ phi @ m @ p[j] @ phi)
             for i, j in both)
    b = (a1 + 6 * a2) / 6
    g = (4 * a1 - 7 * a2) / (5 * a2)
    c1, c2, c3 = (c / (9 + 2 * (1 - g)) for c in (g, 3 - g, 5 - g))
    mean = 1 / (1 - a2 / 3)
    variance = 2 / 3 * (1 + c1 * b) / ((1 - c2 * b) ** 2 * (1 - c3 * b))
    means = np.linalg.solve(x.T @ vi @ x, x.T @ vi @ y)
    wald = (lines @ means) @ np.linalg.solve(lines @ adjusted @ lines.T,
                                             lines @ means) / 3
    test = found["effects"][0][1]
    ddf, scale = test["ddf"], test["F"] / wald
    # scale x Wald has the mean and the variance of F(3, ddf)
    assert scale * mean == pytest.approx(ddf / (ddf - 2), rel=1e-7)
    assert scale ** 2 * variance == pytest.approx(
        2 * ddf ** 2 * (ddf + 1) / (3 * (ddf - 2) ** 2 * (ddf - 4)), rel=1e-7)
    assert abs(scale - 1) > 1e-5               # it does something


def test_neither_the_unit_nor_the_order_matters():
    rng = np.random.default_rng(7)
    grid = with_holes(rng, rng.normal(size=(10, 4))
                      + rng.normal(size=(10, 1)))
    one = mixed.one_factor(by_column(grid))["effects"][0][1]
    other = mixed.one_factor(by_column(
        1e-7 * grid[rng.permutation(10)][:, ::-1] + 5e-6))["effects"][0][1]
    for key in ("F", "ddf", "p", "epsilon"):
        assert other[key] == pytest.approx(one[key], rel=1e-5), key


def test_false_alarms_stay_at_five_percent():
    """Ten subjects, four conditions, one measure in five lost."""
    rng = np.random.default_rng(8)
    draws, alarms, pair = 1500, 0, 0
    for _ in range(draws):
        grid = with_holes(rng, rng.normal(size=(10, 4))
                          + rng.normal(size=(10, 1)))
        subject, level = np.nonzero(np.isfinite(grid))
        x = np.column_stack([np.ones(level.size), np.eye(4)[level][:, 1:]])
        model = mixed.fit(grid[subject, level], x, subject)
        alarms += mixed.kenward_roger(model, np.eye(4)[1:])["p"] < 0.05
        pair += mixed.difference(model, [0, 1, 0, 0])["p"] < 0.05
    assert 0.035 < alarms / draws < 0.068, alarms / draws
    assert 0.035 < pair / draws < 0.068, pair / draws


def test_keeping_the_incomplete_subjects_avoids_a_bias():
    """Nothing changes between the two days, but the subjects highest on the
    first are not measured again. Among those left, the second day looks
    higher; the model, which still has the others' first day, is not
    fooled."""
    rng = np.random.default_rng(9)
    kept, model = [], []
    for _ in range(400):
        grid = rng.normal(size=(30, 2)) + rng.normal(size=(30, 1))
        grid[grid[:, 0] > 0.5, 1] = np.nan
        whole = grid[np.isfinite(grid[:, 1])]
        kept.append((whole[:, 1] - whole[:, 0]).mean())
        found = mixed.one_factor(by_column(grid))
        model.append(mixed.compare(found, "c1", "c0")["estimate"])
    assert np.mean(kept) > 0.3
    assert abs(np.mean(model)) < 0.06, np.mean(model)


def test_the_covariance_with_holes_is_the_most_likely_one():
    rng = np.random.default_rng(10)
    grid = rng.multivariate_normal([0, 1, 2], [[1, .8, .2], [.8, 2, .5],
                                               [.2, .5, 1.5]], 40)
    whole = mixed.covariance(grid)
    assert whole == pytest.approx(np.cov(grid, rowvar=False, bias=True))
    holed = with_holes(rng, grid, 0.15)
    cov = mixed.covariance(holed)

    def loglik(c, mean):
        total = 0.0
        for row in holed:
            k = np.isfinite(row)
            if k.any():
                r = row[k] - mean[k]
                part = c[np.ix_(k, k)]
                total -= (np.linalg.slogdet(part)[1]
                          + r @ np.linalg.solve(part, r)) / 2
        return total

    def best_mean(c):
        a, b = np.zeros((3, 3)), np.zeros(3)
        for row in holed:
            k = np.isfinite(row)
            if k.any():
                inv = np.linalg.inv(c[np.ix_(k, k)])
                a[np.ix_(k, k)] += inv
                b[k] += inv @ row[k]
        return np.linalg.solve(a, b)

    top = loglik(cov, best_mean(cov))
    for _ in range(40):
        step = rng.normal(0, 0.03, (3, 3))
        near = cov + (step + step.T) / 2
        assert loglik(near, best_mean(near)) < top


# --------------------------------------------------------------------------
# Who is who
# --------------------------------------------------------------------------
def test_mice_numbered_alike_in_each_group_are_told_apart():
    """"1" in the controls and "1" in the treated: two mice or one? The
    names say one, the user can say two."""
    rng = np.random.default_rng(11)
    arrays = [rng.normal(size=(6, 3)) + rng.normal(size=(6, 1))
              for _ in range(2)]
    apart = mixed.two_factors(in_cells(arrays), "A", "B")
    alike = in_cells(arrays, apart=False)
    assert mixed.two_factors(alike, "A", "B")["repeated"] == "both"
    told = mixed.two_factors(alike, "A", "B", "second")
    assert [t["p"] for _, t in told["effects"]] == pytest.approx(
        [t["p"] for _, t in apart["effects"]])
    assert told["subjects"] == 12


@pytest.mark.parametrize("cells, problem", [
    ({("a", "x"): {"1": 1.0}, ("a", "y"): {"1": 2.0}}, "levels"),
    ({("a", "x"): {"1": 1.0}, ("a", "y"): {"1": 2.0}, ("b", "x"): {"2": 1.0},
      ("b", "y"): {"3": np.nan}}, "empty"),
    ({(a, b): {f"{a}{b}{i}": float(i) for i in range(4)}
      for a in "ab" for b in "xy"}, "independent"),
    ({(a, b): {f"{a}{i}": 1.0 for i in range(4)}
      for a in "ab" for b in "xy"}, "estimate")])
def test_what_cannot_be_fitted_says_why(cells, problem):
    assert mixed.two_factors(cells, "A", "B")["problem"] == problem


# --------------------------------------------------------------------------
# On a plot
# --------------------------------------------------------------------------
def follow_up(**fields):
    ds = demo.follow_up()
    spec = PlotSpec(**{**ds.meta["plot"], **fields})
    return ds.df, spec, render(Figure(), spec, ds.df)


def test_a_follow_up_with_holes_on_grouped_bars():
    df, spec, info = follow_up()
    assert not info.warnings and info.anova_title == "Modèle mixte"
    assert [r["Source"] for r in info.anova] == [
        "Semaine", "Groupe", "Semaine x Groupe", "Sujets", "Résidus"]
    # treatments are compared week by week, each with all the mice
    assert [(c.a, c.b) for c in info.comparisons] == [
        (f"S{w}{CELL_SEP}Contrôle", f"S{w}{CELL_SEP}Traité")
        for w in range(1, 5)]
    assert all(c.p <= c.p_adj <= 1 and 12 < c.df < 48
               for c in info.comparisons)
    assert info.mixed["subjects"] == 14 and info.mixed["incomplete"] == 5
    assert [c.p_adj for c in info.comparisons] == pytest.approx(
        st.adjust([c.p for c in info.comparisons], "holm"))
    holed = info.estimates[1]                 # one treated mouse missing
    assert holed["Moyenne du modèle"] < holed["Moyenne observée"] - 1
    first = info.estimates[0]
    seen = df[(df["Semaine"] == "S1") & (df["Groupe"] == "Contrôle")]
    assert first["Moyenne observée"] == pytest.approx(
        seen[spec.y[0]].mean())
    head = " ".join(results.headline(info, spec))
    assert "14 sujets, dont 5 incomplet(s), tous gardés" in head
    assert "sujets différents selon « Groupe »" in head
    for language, words in (("fr", ("Kenward et Roger", "au hasard",
                                    "50 mesures de 14 sujets")),
                            ("en", ("Kenward-Roger", "missing at random",
                                    "50 from 14 subjects"))):
        text = methods.methods_text(spec, info, language)
        assert all(word in text for word in words), text


def test_shared_names_are_pointed_out_until_the_design_is_said():
    ds = demo.follow_up()
    df = ds.df.copy()
    df["Souris"] = [f"M{(int(m[1:]) - 1) % 7}" for m in df["Souris"]]
    spec = PlotSpec(**ds.meta["plot"])
    info = render(Figure(), spec, df)
    assert info.mixed["repeated"] == "both"
    assert any("même nom" in w for w in info.warnings)
    spec.repeated_factor = "first"               # the weeks
    told = render(Figure(), spec, df)
    assert not told.warnings
    assert [r["p"] for r in told.anova[:3]] == pytest.approx(
        [r["p"] for r in follow_up()[2].anova[:3]])


def wide(rows=8, holes=True, seed=2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(rows, 3)) + rng.normal(size=(rows, 1))
                      + [0, 1, 2], columns=["J0", "J7", "J14"])
    if holes:
        df.loc[1, "J7"] = df.loc[4, "J14"] = np.nan
    return df


def before_after(df, test, **fields):
    spec = PlotSpec(plot_type="paired", y=["J0", "J7", "J14"],
                    stats_enabled=True, stats_test=test, **fields)
    return render(Figure(), spec, df)


def test_the_anova_says_whom_it_leaves_out():
    text = " ".join(before_after(wide(), "rm_anova").warnings)
    assert "2 sujet(s) incomplet(s)" in text and "Modèle mixte" in text
    assert not before_after(wide(holes=False), "rm_anova").warnings
    info = before_after(wide(), "mixed")
    assert not info.warnings and info.mixed["incomplete"] == 2
    assert info.omnibus[0] == "Modèle mixte" and len(info.comparisons) == 3
    control = before_after(wide(), "mixed", stats_mode="vs_control",
                           stats_control="J0")
    assert [(c.a, c.b) for c in control.comparisons] == [("J0", "J7"),
                                                         ("J0", "J14")]


def test_paired_pairs_come_under_a_paired_global_test():
    """They came under a one-way ANOVA and a Kruskal-Wallis, which take the
    measures of one subject for those of several."""
    df = wide(holes=False)
    grid = by_column(df.to_numpy())
    info = before_after(df, "paired_t")
    assert info.omnibus[0] == "ANOVA à mesures répétées"
    assert info.omnibus[2] == pytest.approx(
        st.repeated_measures_anova(grid)[0][0]["p"])
    assert {c.test for c in info.comparisons} == {"t apparié"}
    info = before_after(df, "wilcoxon")
    assert info.omnibus[0] == "Friedman"
    assert info.omnibus[2] == pytest.approx(st.friedman(grid)["p"])
    assert {c.test for c in info.comparisons} == {"Wilcoxon apparié"}


def test_replicates_of_a_subject_are_averaged_and_said():
    """The last one alone was used, and nothing said so."""
    df = pd.DataFrame({
        "souris": ["a", "a", "b", "c", "a", "b", "c", "c", None],
        "jour": ["J0"] * 4 + ["J1"] * 5,
        "v": [1.0, 3.0, 4.0, 6.0, 5.0, 5.0, 7.0, 9.5, 99.0]})
    spec = PlotSpec(plot_type="paired", group="jour", y=["v"],
                    stats_pair_by="souris", stats_enabled=True,
                    stats_test="paired_t")
    info = render(Figure(), spec, df)
    before, after = np.array([2, 4, 6.0]), np.array([5, 5, 8.25])
    d = after - before
    assert abs(info.comparisons[0].stat) == pytest.approx(
        d.mean() / (d.std(ddof=1) / np.sqrt(3)))
    assert info.comparisons[0].n_a == 3          # nobody is called "None"
    alone = df.drop(index=[1, 7])
    alone.loc[10] = [None, "J0", 50.0]
    assert render(Figure(), spec, alone).comparisons[0].n_a == 3
    said = [w for w in info.warnings if "leur moyenne" in w]
    assert len(said) == 1 and said[0].startswith("2 fois")


def test_the_window_shows_it(window, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog

    window.load_example("Suivi longitudinal (modèle mixte)")
    window._render_now()
    panel, inspector = window.stats_panel, window.inspector
    assert panel.tabs.isTabVisible(panel.tabs.indexOf(panel.estimates))
    assert panel.tabs.tabText(panel.tabs.indexOf(panel.anova)) == \
        "Modèle mixte"
    assert not inspector.cmb_repeated.isHidden()
    assert "sujets différents selon « Groupe »" in panel.header.toolTip()
    panel.tabs.setCurrentWidget(panel.estimates)
    path = str(tmp_path / "moyennes.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    panel.export_csv()
    assert len(pd.read_csv(path)) == 8
    inspector.cmb_test.setCurrentIndex(
        inspector.cmb_test.findData("welch"))
    window._render_now()
    assert inspector.cmb_repeated.isHidden()
    assert not panel.tabs.isTabVisible(panel.tabs.indexOf(panel.estimates))
    # the two-way ANOVA is back in its place
    assert panel.tabs.tabText(panel.tabs.indexOf(panel.anova)) == \
        "ANOVA 2 facteurs"
