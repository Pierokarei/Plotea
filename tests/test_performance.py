"""Nothing is computed twice, and nothing old is ever shown for new.

A colour must not run the statistics again, nor a save write again a table
that did not move. The danger of remembering is to remember wrongly: so
every way of changing the question must change the answer, down to the last
bit of one value, and what a caller does to its result must stay there.
"""
import os
import zipfile

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QMessageBox, QProgressDialog

from plotea import i18n
from plotea.core import demo, memo, plotting
from plotea.core import project as project_mod
from plotea.core import stats as st
from plotea.core.dataset import Dataset
from plotea.core.plotspec import PlotSpec
from plotea.core.project import Project, SaveCancelled
from plotea.ui.projects import ProjectFiles


@pytest.fixture(autouse=True)
def nothing_remembered():
    memo.forget()
    project_mod._written.clear()
    yield
    memo.forget()
    project_mod._written.clear()


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
@pytest.fixture
def runs(monkeypatch):
    """How many times each statistic really ran."""
    seen = []
    for name in ("pairwise", "omnibus", "describe", "outliers",
                 "assumption_checks"):
        real = getattr(st, name)

        def counted(*a, _name=name, _real=real, **k):
            seen.append(_name)
            return _real(*a, **k)
        counted.__qualname__ = name
        monkeypatch.setattr(st, name, counted)
    return seen


def draw(df, **fields):
    ds = demo.viability()
    return plotting.render(Figure(), PlotSpec(
        **{**ds.meta["plot"], "stats_test": "anova_tukey", **fields}), df)


def test_a_change_of_style_runs_no_statistics(runs):
    df = demo.viability().df
    first = draw(df)
    assert sorted(runs) == ["assumption_checks", "describe", "omnibus",
                            "outliers", "pairwise"]
    runs.clear()
    again = draw(df, bar_width=0.4, theme="Cell", error_type="sd",
                 custom_colors={"Contrôle": "#112233"}, title="Autre")
    assert runs == []
    assert again.comparisons == first.comparisons
    assert again.descriptives == first.descriptives


@pytest.mark.parametrize("change", [
    {"stats_test": "student"}, {"stats_correction": "bonferroni"},
    {"stats_mode": "vs_control", "stats_control": "Contrôle"},
    {"posthoc": "dunnett_t3"}])
def test_each_choice_of_the_statistics_asks_again(runs, change):
    df = demo.viability().df
    draw(df)
    runs.clear()
    draw(df, **change)
    assert "pairwise" in runs


def test_the_last_bit_of_one_value_is_another_question(runs):
    df = demo.viability().df
    draw(df)
    runs.clear()
    moved = df.copy()
    moved.iloc[17, 2] = np.nextafter(moved.iloc[17, 2], np.inf)
    draw(moved)
    assert "pairwise" in runs and "describe" in runs
    # and undoing the change finds the first results again
    runs.clear()
    draw(df)
    assert runs == []


@pytest.mark.parametrize("label", list(demo.EXAMPLES))
def test_the_second_time_gives_what_the_first_gave(label):
    ds = demo.EXAMPLES[label]()
    from plotea.core import results

    def everything():
        info = plotting.render(Figure(), PlotSpec(**ds.meta["plot"]), ds.df)
        return repr((results.tables(info), results.headline(info),
                     results.fit_blocks(info), info.warnings))
    assert everything() == everything()


def digests(*values):
    import hashlib
    out = []
    for value in values:
        digest = hashlib.blake2b(digest_size=20)
        memo._add(digest, value)
        out.append(digest.digest())
    return out


def test_different_arguments_never_read_the_same():
    a = np.array([1.0, 2.0])
    every = digests(
        a, a.astype(np.float32), a.reshape(1, 2), a[::-1].copy(), [1.0, 2.0],
        (1.0, 2.0), [[1.0], 2.0], [1.0, [2.0]], {"a": 1, "b": 2},
        {"b": 2, "a": 1}, {"a": 1}, ["ab", "c"], ["a", "bc"], "1", 1, 1.0,
        True, None, "None", 0.0, -0.0, [], (), {})
    assert len(set(every)) == len(every)
    assert digests(a[::2]) == digests(np.array([1.0]))    # not its memory


def test_what_cannot_be_told_apart_is_computed_each_time():
    calls = []

    def f(x):
        calls.append(x)
        return len(calls)
    thing = object()
    assert (memo.recall(f, thing), memo.recall(f, thing)) == (1, 2)
    odd = np.array([thing], dtype=object)
    assert (memo.recall(f, odd), memo.recall(f, odd)) == (3, 4)


def test_a_result_belongs_to_whoever_asked():
    def f(x):
        return {"rows": [x]}
    memo.recall(f, 1)["rows"].append("ajout")
    found = memo.recall(f, 1)
    assert found == {"rows": [1]}
    found["rows"].clear()
    assert memo.recall(f, 1) == {"rows": [1]}


def test_messages_follow_the_language(monkeypatch):
    def f():
        return i18n.language()
    assert memo.recall(f) == "fr"
    monkeypatch.setattr(i18n, "_current", "en")
    assert memo.recall(f) == "en"


def test_the_memory_is_bounded():
    for i in range(memo.SIZE + 50):
        memo.recall(abs, i)
    assert len(memo._kept) == memo.SIZE


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def big(rows=50_000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "v": rng.normal(size=rows), "w": rng.normal(size=rows),
        "g": rng.choice(["Contrôle", "à, b", '"x"', "001"], rows),
        "n": rng.integers(0, 9, rows)})


@pytest.mark.parametrize("rows", [0, 1, project_mod.CHUNK,
                                  project_mod.CHUNK + 1, 50_000])
def test_written_in_parts_a_table_is_the_same(rows):
    df = big(rows)
    assert project_mod._table_text(df) == \
        df.to_csv(index=False).encode("utf-8")


def test_dates_keep_one_form_all_along():
    """Only the last one has a time: the first ones must show theirs too."""
    days = pd.Series(pd.date_range("2024-01-01", periods=30_000, freq="min"))
    days = days.dt.normalize()
    days.iloc[-1] += pd.Timedelta(hours=5)
    df = pd.DataFrame({"jour": days, "v": 1.0})
    assert project_mod._table_text(df) == \
        df.to_csv(index=False).encode("utf-8")


def project_with(df) -> Project:
    project = Project(name="Grand")
    project.add_dataset(Dataset("T", df))
    return project


def test_a_large_project_comes_back_exactly(tmp_path):
    df = big()
    path = project_with(df).save(str(tmp_path / "g.plotea"))
    pd.testing.assert_frame_equal(Project.load(path).datasets[0].df, df,
                                  check_dtype=False, check_exact=True)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None


def test_an_unchanged_table_is_not_written_out_again(tmp_path, monkeypatch):
    df = big(3000)
    project = project_with(df)
    project.save(str(tmp_path / "a.plotea"))
    written = []
    real = pd.DataFrame.to_csv
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: (
        written.append(len(self)), real(self, *a, **k))[1])
    project.add_plot(PlotSpec(name="Nouveau", dataset="T"))
    project.save(str(tmp_path / "b.plotea"))
    assert written == []
    df.iloc[7, 0] = np.nextafter(df.iloc[7, 0], np.inf)
    path = project.save(str(tmp_path / "c.plotea"))
    assert written == [3000]
    assert Project.load(path).datasets[0].df.iloc[7, 0] == df.iloc[7, 0]


@pytest.mark.parametrize("change", [
    lambda d: d.rename(columns={"v": "vv"}), lambda d: d.iloc[::-1],
    lambda d: d.assign(g=d["g"].replace("001", "1")),
    lambda d: d.assign(n=d["n"].astype(float)),
    lambda d: d.assign(v=-d["v"] * 0.0), lambda d: d.iloc[:-1],
    lambda d: d[["w", "v", "g", "n"]],
    lambda d: d.assign(g=d["g"].where(d["g"] != "001", None))])
def test_every_change_to_a_table_is_written(change):
    df = big(500)
    project_mod._table_text(df)
    other = change(df)
    assert project_mod._table_text(other) == \
        other.to_csv(index=False).encode("utf-8")


def test_the_tables_kept_are_bounded(monkeypatch):
    monkeypatch.setattr(project_mod, "KEEP_BYTES", 100_000)
    for seed in range(8):
        project_mod._table_text(big(800, seed))
    assert 0 < sum(map(len, project_mod._written.values())) <= 100_000


def test_a_save_called_off_leaves_the_previous_file(tmp_path):
    path = project_with(big(100)).save(str(tmp_path / "p.plotea"))
    before = open(path, "rb").read()
    project, seen = project_with(big()), []
    project.dirty = True

    def stop(done, total):
        seen.append((done, total))
        if done >= total / 2:
            raise SaveCancelled
    with pytest.raises(SaveCancelled):
        project.save(path, stop)
    assert seen[0] == (project_mod.CHUNK, 50_000) and len(seen) == 2
    assert open(path, "rb").read() == before
    assert os.listdir(tmp_path) == ["p.plotea"] and project.dirty


def test_the_progress_reaches_the_end(tmp_path):
    project = project_with(big())
    project.add_dataset(Dataset("Petite", big(10)))
    for _ in range(2):                       # written, then remembered
        seen = []
        project.save(str(tmp_path / "p.plotea"),
                     lambda done, total: seen.append((done, total)))
        assert seen[-1] == (50_010, 50_010)
        assert seen == sorted(seen)


def test_a_long_save_can_be_stopped_from_the_window(window, tmp_path,
                                                    monkeypatch):
    path = str(tmp_path / "fenetre.plotea")
    window.project = project_with(big(100))
    window.project.path = path
    assert window.files.save()
    before = open(path, "rb").read()
    monkeypatch.setattr(ProjectFiles, "LONG", 1000)
    window.project.datasets[0].df = big()
    window.project.dirty = True

    shown, nested = [], []
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *a, **k: shown.append(a[2]))
    # meanwhile: no backup, no second save, and no closing the window
    monkeypatch.setattr(QProgressDialog, "wasCanceled", lambda self: (
        nested.extend((window.files.autosave(), window.files.save(),
                       window.close())), True)[1])
    assert window.files.save() is False
    assert "intact" in window.statusBar().currentMessage()
    assert open(path, "rb").read() == before and window.project.dirty
    assert nested == [False, False, False] and window.isVisible()

    monkeypatch.setattr(QProgressDialog, "wasCanceled", lambda self: False)
    assert window.files.save() is True
    assert len(Project.load(path).datasets[0].df) == 50_000
    assert window.project.dirty is False and shown == []
