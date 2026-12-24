"""One test per row: every row the test it would have alone, all of them
corrected together, and a plot that says which way each one goes."""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from matplotlib.figure import Figure

from plotea.core import analysis_report, demo, methods, multiple, results
from plotea.core import stats as st
from plotea.core.plotspec import PlotSpec
from plotea.core.plotting import render
from plotea.ui import stats_view


def wide(rows=60, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"gène": [f"g{i}" for i in range(rows)]})
    for name, size, shift in (("WT", 3, 0.0), ("KO", 4, 1.0)):
        for i in range(1, size + 1):
            df[f"{name}_{i}"] = 9 + rng.normal(0, 0.5, rows) + shift * (
                np.arange(rows) < 10) * 3
    return df


def spec_of(df, **fields) -> PlotSpec:
    return PlotSpec(**{"plot_type": "volcano", "group": "gène",
                       "y": list(df.columns[1:]), **fields})


def computed(df, test="welch", correction="fdr_bh", **fields):
    rows, problem = multiple.extract(df, spec_of(df, **fields))
    assert not problem
    return rows, multiple.tests(rows, test, correction)


@pytest.mark.parametrize("test, equal", [("welch", False), ("student", True)])
def test_each_row_gets_the_test_it_would_have_alone(test, equal):
    df = wide()
    df.loc[3, "WT_2"] = np.nan
    rows, found = computed(df, test)
    assert rows.conditions == ("WT", "KO")
    for i, line in df.iterrows():
        a, b = (line[[c for c in df if c.startswith(n)]].astype(float)
                .dropna() for n in ("WT", "KO"))
        alone = sps.ttest_ind(b, a, equal_var=equal)
        assert found["t"][i] == pytest.approx(alone.statistic)
        assert found["p"][i] == pytest.approx(alone.pvalue)
        assert found["df"][i] == pytest.approx(alone.df)
        assert found["difference"][i] == pytest.approx(b.mean() - a.mean())
    assert list(found["p_adj"]) == pytest.approx(
        st.adjust(list(found["p"]), "fdr_bh"))


def test_long_and_wide_tables_agree_whatever_the_order():
    df = wide()
    long = df.melt("gène", var_name="c", value_name="v")
    long["c"] = long["c"].str[:2]
    long = long.sample(frac=1, random_state=3)
    rows, found = computed(df)
    again, other = computed(long, subgroup="c", y=["v"], volcano_ref="WT")
    assert again.conditions == ("WT", "KO")
    order = [again.names.index(name) for name in rows.names]
    assert found["p"] == pytest.approx(other["p"][order])
    assert found["difference"] == pytest.approx(other["difference"][order])


def test_the_reference_turns_the_sign_and_nothing_else():
    df = wide()
    _, one = computed(df)
    rows, two = computed(df, volcano_ref="KO")
    assert rows.conditions == ("KO", "WT")
    assert two["difference"] == pytest.approx(-one["difference"])
    assert two["p"] == pytest.approx(one["p"])


def test_a_row_without_a_test_is_said_and_not_counted():
    df = wide(20)
    df.loc[0, ["WT_1", "WT_2"]] = np.nan          # a single value
    df.loc[1, df.columns[1:]] = 5.0               # no scatter at all
    df.loc[2, ["WT_1", "WT_2", "WT_3"]] = 0.1     # none either, but apart
    df.loc[2, ["KO_1", "KO_2", "KO_3", "KO_4"]] = 0.3
    _, found = computed(df, correction="bonferroni")
    assert np.isnan(found["p"][:3]).all() and np.isfinite(found["p"][3:]).all()
    assert found["p_adj"][3:] == pytest.approx(
        np.minimum(17 * found["p"][3:], 1))
    info = render(Figure(), spec_of(df), df)
    assert any(w.startswith("3 ligne(s) sans test") for w in info.warnings)
    assert info.volcano["tested"] == 17
    assert [r["Ligne"] for r in info.multiple[-3:]] == ["g0", "g1", "g2"]


@pytest.mark.parametrize("column, condition", [
    ("Contrôle 1", "Contrôle"), ("KO_rep2", "KO"), ("KO.1", "KO"),
    ("T24_1", "T24"), ("siRNA-3", "siRNA"), ("12", "12"), ("KO", "KO")])
def test_replicates_are_told_by_their_names(column, condition):
    assert multiple.condition_of(column) == condition


def test_three_conditions_are_refused_with_the_reason():
    df = wide().assign(HET_1=1.0, HET_2=2.0)
    info = render(Figure(), spec_of(df), df)
    assert not info.multiple
    assert "3 trouvée(s) : WT, KO, HET" in info.warnings[0]


def test_what_is_retained_passes_both_thresholds():
    ds = demo.proteome()
    spec = PlotSpec(**ds.meta["plot"])
    info = render(Figure(), spec, ds.df)
    for row in info.multiple:
        passes = row["p ajusté"] < 0.05 and abs(row["Différence"]) >= 1
        assert row["Sens"] == ("" if not passes else "hausse"
                               if row["Différence"] > 0 else "baisse")
    ps = [row["p brut"] for row in info.multiple]
    assert ps == sorted(ps)
    many = info.volcano
    assert many["up"] > 20 and many["down"] > 10
    assert "39 retenues : 25 en hausse et 14 en baisse" in \
        " ".join(results.headline(info, spec))
    text = methods.methods_text(spec, info, "en")
    assert "400 rows" in text and "Welch" in text and "at least 1" in text


def test_false_discoveries_stay_where_they_were_put():
    """Nine rows in ten unmoved: of what is retained, 5 % false at most, on
    average - and none retained, nearly always, when nothing moves."""
    rng = np.random.default_rng(12)
    share, empty = [], 0
    for _ in range(150):
        real = np.arange(300) < 30
        a = rng.normal(0, 1, (300, 5))
        b = rng.normal(0, 1, (300, 5)) + 3 * real[:, None]
        for moved in (True, False):
            values = np.hstack([a, b if moved else b - 3 * real[:, None]])
            df = pd.DataFrame(values, columns=[
                f"{n}_{i}" for n in "AB" for i in range(5)])
            df.insert(0, "gène", [f"g{i}" for i in range(300)])
            _, found = computed(df, "student")
            kept = found["p_adj"] < 0.05
            if moved:
                share.append((kept & ~real).sum() / max(kept.sum(), 1))
            else:
                empty += not kept.any()
    assert np.mean(share) < 0.06, np.mean(share)
    assert empty / 150 > 0.90, empty / 150


def test_a_ratio_needs_positive_means():
    df = wide()
    df.loc[4, df.columns[1:]] -= 30
    info = render(Figure(), spec_of(df, volcano_effect="log2"), df)
    assert any("1 ligne(s) non tracée(s)" in w for w in info.warnings)
    row = next(r for r in info.multiple if r["Ligne"] == "g7")
    a, b = (df.loc[7, [c for c in df if c.startswith(n)]].astype(float).mean()
            for n in ("WT", "KO"))
    assert row["log2 du rapport"] == pytest.approx(np.log2(b / a))
    # not given beside a difference: these data may already be logarithms
    plain = render(Figure(), spec_of(df), df)
    assert "log2 du rapport" not in plain.multiple[0]


def test_the_dashed_line_parts_the_retained_from_the_others():
    df = wide()
    figure = Figure()
    info = render(figure, spec_of(df), df)
    line = next(ln.get_ydata()[0] for ln in figure.axes[0].lines
                if ln.get_ydata()[0] == ln.get_ydata()[1])
    for row in info.multiple:
        assert (-np.log10(row["p brut"]) > line) == (row["p ajusté"] < 0.05)


def test_twenty_thousand_genes_show_a_thousand_and_export_all(
        window, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog

    df = wide(20_000)
    info = render(Figure(), spec_of(df), df)
    panel = window.stats_panel
    panel.update_from(info, spec_of(df))
    assert panel.multiple.rowCount() == stats_view.MAX_SHOWN
    assert "20000" in panel.header.text()
    panel.tabs.setCurrentWidget(panel.multiple)
    path = str(tmp_path / "tout.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    panel.export_csv()
    assert len(pd.read_csv(path)) == 20_000
    printed = analysis_report._table(info.multiple, "p ajusté")
    assert printed.count("<tr>") == analysis_report.MAX_ROWS + 1
    assert "20000" in printed


def test_the_window_finds_the_columns(window):
    window.load_example("Protéome (tests t multiples, volcan)")
    spec = window.current_spec()
    spec.plot_type, spec.y, spec.group = "volcano", [], ""
    ds = window.project.get_dataset(spec.dataset)
    window._auto_map(spec, ds)
    window._sync_inspector()
    window._render_now()
    assert spec.group == "Protéine" and len(spec.y) == 8
    inspector = window.inspector
    assert [inspector.cmb_vol_ref.itemText(i) for i in range(3)] == [
        "", "Contrôle", "Traité"]
    inspector.cmb_vol_ref.setCurrentText("Traité")
    assert spec.volcano_ref == "Traité"
    window._render_now()
    assert window.stats_panel._info.volcano["conditions"] == (
        "Traité", "Contrôle")


# --------------------------------------------------------------------------
# Paired rows, and ranks
# --------------------------------------------------------------------------
def patients(rows=40, seed=2, holes=True) -> pd.DataFrame:
    """Six patients before and after, far apart from one another."""
    rng = np.random.default_rng(seed)
    own = rng.normal(0, 3, (rows, 6))
    df = pd.DataFrame({"gène": [f"g{i}" for i in range(rows)]})
    for name, shift in (("Av", 0.0), ("Ap", 2.5)):
        for i in range(6):
            df[f"{name}_{i + 1}"] = 20 + own[:, i] + rng.normal(
                0, 0.5, rows) + shift * (np.arange(rows) < 8)
    if holes:
        df.loc[3, "Av_2"] = np.nan
        df.loc[5, ["Ap_1", "Ap_4"]] = np.nan
    return df


def test_paired_rows_get_the_paired_t_test():
    df = patients()
    # the columns of a condition in any order: the number says the patient
    df = df[["gène", *sorted(df.columns[1:], key=lambda c: (c[-1], c[1]),
                             reverse=True)]]
    rows, found = computed(df, "paired_t", volcano_ref="Av",
                           volcano_test="paired_t")
    assert rows.conditions == ("Av", "Ap")
    for i, line in df.iterrows():
        a, b = (line[[f"{n}_{k}" for k in range(1, 7)]].astype(float)
                .to_numpy() for n in ("Av", "Ap"))
        both = np.isfinite(a) & np.isfinite(b)
        alone = sps.ttest_rel(b[both], a[both])
        assert found["t"][i] == pytest.approx(alone.statistic)
        assert found["p"][i] == pytest.approx(alone.pvalue)
        assert list(found["n"][i]) == [both.sum()] * 2
        assert found["difference"][i] == pytest.approx(
            (b - a)[both].mean())
    # what the patients differ by hides everything from the unpaired test
    _, apart = computed(df, "welch", volcano_ref="Av")
    assert (found["p_adj"][:8] < .05).all()
    assert not (apart["p_adj"][:8] < .05).any()


def test_a_long_table_names_its_subjects():
    df = patients()
    long = df.melt("gène", var_name="c", value_name="v")
    long["patient"] = "P" + long["c"].str[-1]
    long["c"] = long["c"].str[:2]
    # one measurement in two halves, on either side of its value
    split = long.head(7).assign(v=long["v"] - 1)
    long.loc[long.index[:7], "v"] += 1
    long = pd.concat([long, split]).sample(frac=1, random_state=1)
    settings = dict(subgroup="c", y=["v"], volcano_ref="Av",
                    volcano_test="paired_t")
    rows, problem = multiple.extract(long, spec_of(long, **settings))
    assert rows is None and "Appariement" in problem
    again, other = computed(long, "paired_t", volcano_subject="patient",
                            **settings)
    rows, found = computed(df, "paired_t", volcano_test="paired_t",
                           volcano_ref="Av")
    order = [again.names.index(name) for name in rows.names]
    assert other["p"][order] == pytest.approx(found["p"])


def test_two_columns_of_the_same_number_are_refused():
    df = patients().rename(columns={"Av_3": "Av-2"})
    rows, problem = multiple.extract(df, spec_of(df, volcano_test="paired_t"))
    assert rows is None and "réplicat" in problem


def test_rows_are_ranked_as_scipy_does_alone():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"gène": [f"g{i}" for i in range(50)]})
    for name, size in (("A", 5), ("B", 9)):
        for i in range(size):
            df[f"{name}_{i + 1}"] = rng.normal(5 + 2 * (name == "B"), 2, 50)
    df.loc[10:20, df.columns[1:]] = df.loc[10:20, df.columns[1:]].round()
    df.loc[3, ["A_1", "B_2"]] = np.nan
    df.loc[4, df.columns[1:]] = 2.0
    rows, found = computed(df, "mannwhitney")
    for i, line in df.drop(index=4).iterrows():
        a, b = (line[[c for c in df if c.startswith(n + "_")]].astype(float)
                .dropna() for n in "AB")
        alone = sps.mannwhitneyu(b, a)
        assert found["t"][i] == alone.statistic
        assert found["p"][i] == pytest.approx(alone.pvalue)
    assert np.isnan(found["p"][4])
    table = multiple.table(rows, found, np.zeros(50), test="mannwhitney")
    assert "U" in table[0] and "ddl" not in table[0]


def test_too_few_values_for_ranks_is_said():
    df = wide()
    info = render(Figure(), spec_of(df, volcano_test="mannwhitney"), df)
    assert any("inférieur à 0.057" in w for w in info.warnings)
    df = patients(holes=False)
    info = render(Figure(), spec_of(df, volcano_test="mannwhitney"), df)
    assert not info.warnings


def test_ranks_of_twenty_thousand_rows_take_no_time():
    import time
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(0, 1, (20_000, 12)),
                      columns=[f"{c}_{i}" for c in "AB" for i in range(6)])
    df.insert(0, "gène", [f"g{i}" for i in range(20_000)])
    start = time.perf_counter()
    computed(df, "mannwhitney")
    computed(df, "paired_t", volcano_test="paired_t")
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("test, words", [
    ("paired_t", "paired t tests"), ("mannwhitney", "Mann-Whitney U tests")])
def test_methods_name_the_test_of_each_row(test, words):
    df = patients()
    spec = spec_of(df, volcano_test=test)
    info = render(Figure(), spec, df)
    assert words in methods.methods_text(spec, info, "en")


def test_the_panel_asks_for_the_subject_only_when_needed(window):
    from plotea.core.dataset import Dataset
    df = patients().melt("gène", var_name="c", value_name="v")
    df["patient"], df["c"] = "P" + df["c"].str[-1], df["c"].str[:2]
    ds = window.project.add_dataset(Dataset("P", df))
    window.data_panel.set_datasets(window.project.datasets,
                                   window.project.datasets.index(ds))
    spec = window.project.add_plot(spec_of(df, dataset="P", subgroup="c",
                                           y=["v"], name="V"))
    window._sync_tabs(window.project.plots.index(spec))
    panel = window.inspector
    assert panel.cmb_vol_subject.isHidden()
    panel.cmb_vol_test.setCurrentIndex(panel.cmb_vol_test.findData("paired_t"))
    assert not panel.cmb_vol_subject.isHidden()
    panel.cmb_vol_subject.setCurrentText("patient")
    window._render_now()
    assert window.canvas.last_info.volcano["tested"] == 40
