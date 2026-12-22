"""What the user typed, pasted, imported or saved stays as it was - or the
change is said: cells, clipboard, files read, files written over, tables
gone from a project, the backup copies of two windows."""
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PyQt6.QtCore import QItemSelection, QItemSelectionModel, QPoint, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
)

from plotea.core import (
    analysis_report,
    cells,
    export,
    fitting,
    plotting,
    script,
)
from plotea.core import dataset as ds_mod
from plotea.core import project as project_mod
from plotea.core.dataset import Dataset
from plotea.core.plotspec import PlotSpec
from plotea.core.project import Project
from plotea.ui.data_view import DataFrameModel
from plotea.ui.dialogs import ExportDialog, ImportDialog

EDIT = Qt.ItemDataRole.EditRole


def answering(monkeypatch, answer) -> list:
    """Answer every question the same way; the questions asked, as text."""
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda parent, title, text, *a, **k: asked.append(text) or answer))
    return asked


# --------------------------------------------------------------------------
# Typing
# --------------------------------------------------------------------------
@pytest.mark.parametrize("value", [
    0.123456789, 1234567.891, 1 / 3, 1e-9, 6.02214076e23, 12345678.0, -0.5])
def test_a_cell_opened_and_left_keeps_every_digit(value):
    model = DataFrameModel(pd.DataFrame({"v": [value, 1.5]}))
    told = []
    model.aboutToChange.connect(lambda: told.append("before"))
    model.dataChangedExternally.connect(lambda: told.append("after"))
    index = model.index(0, 0)
    assert model.setData(index, model.data(index, EDIT))
    assert model.dataframe().iat[0, 0] == value
    assert not told, "rien n'a changé, mais une étape à annuler est créée"
    assert float(model.data(index, EDIT)) == value


def test_the_table_still_shows_short_numbers():
    model = DataFrameModel(pd.DataFrame({"v": [0.123456789]}))
    assert model.data(model.index(0, 0)) == "0.123457"


@pytest.mark.parametrize("column,text,expected", [
    ([1, 2, 3], "1.5", [1.5, 2, 3]),
    ([1, 2, 3], "1,5", [1.5, 2, 3]),
    ([1, 2, 3], "7", [7, 2, 3]),
    ([1, 2, 3], "ND", ["ND", 2, 3]),
    ([1, 2, 3], "", [np.nan, 2, 3]),
    ([1.5, 2, 3], "1 234,5", [1234.5, 2, 3]),
    (["a", "b", "c"], "12", ["12", "b", "c"]),
    (["a", "b", "c"], "1,5", ["1,5", "b", "c"]),
    (["a", "b", "c"], "NA", ["NA", "b", "c"]),
    (["001", "002", "003"], "004", ["004", "002", "003"]),
    ([True, False, True], "faux", [False, False, True]),
    ([True, False, True], "", [np.nan, False, True]),
    ([np.nan, np.nan, np.nan], "3,5", [3.5, np.nan, np.nan]),
    ([np.nan, np.nan, np.nan], "007", ["007", np.nan, np.nan]),
])
def test_any_text_can_be_typed_in_any_column(column, text, expected):
    """1.5 among whole numbers raised, and so did 12 among names."""
    model = DataFrameModel(pd.DataFrame({"v": column}))
    assert model.setData(model.index(0, 0), text, EDIT)
    held = list(model.dataframe()["v"])
    assert [None if pd.isna(v) else v for v in held] == \
        [None if pd.isna(v) else v for v in expected]
    assert [type(v) is str for v in held] == \
        [type(v) is str for v in expected]


def test_whole_numbers_stay_whole():
    model = DataFrameModel(pd.DataFrame({"n": [1, 2, 3]}))
    model.setData(model.index(1, 0), "12", EDIT)
    assert pd.api.types.is_integer_dtype(model.dataframe()["n"])


def test_a_word_corrected_gives_the_numbers_back():
    model = DataFrameModel(pd.DataFrame({"v": [1.5, 2.5, 3.5]}))
    model.setData(model.index(1, 0), "2,5x", EDIT)
    assert not pd.api.types.is_numeric_dtype(model.dataframe()["v"])
    model.setData(model.index(1, 0), "2,5", EDIT)
    assert pd.api.types.is_numeric_dtype(model.dataframe()["v"])
    assert list(model.dataframe()["v"]) == [1.5, 2.5, 3.5]
    # saved and reopened in between, the column is one of texts
    model = DataFrameModel(pd.DataFrame({"v": ["1.5", "2,5x", "3.5"]}))
    model.setData(model.index(1, 0), "2,5", EDIT)
    assert list(model.dataframe()["v"]) == [1.5, 2.5, 3.5]


def test_an_ambiguous_number_is_not_read_in_passing():
    """Correcting one cell must not turn "1,234" into 1234 in another."""
    model = DataFrameModel(pd.DataFrame({"v": ["<0,01", "1,234"]}))
    model.setData(model.index(0, 0), "1.5", EDIT)
    assert model.dataframe()["v"].tolist() == ["1.5", "1,234"]


def test_a_number_too_long_is_not_an_error():
    model = DataFrameModel(pd.DataFrame({"n": [1, 2]}))
    assert model.setData(model.index(0, 0), "12345678901234567890", EDIT)
    assert model.dataframe()["n"].tolist() == [12345678901234567890.0, 2]


def test_dates_are_typed_and_emptied():
    model = DataFrameModel(pd.DataFrame(
        {"d": pd.to_datetime(["2024-01-02", "2024-01-03"])}))
    model.setData(model.index(0, 0), "2024-05-06", EDIT)
    assert model.dataframe().iat[0, 0] == pd.Timestamp("2024-05-06")
    model.setData(model.index(1, 0), "", EDIT)
    assert model.data(model.index(1, 0)) == ""
    assert pd.api.types.is_datetime64_any_dtype(model.dataframe()["d"])


def test_clearing_works_on_whole_numbers():
    model = DataFrameModel(pd.DataFrame({"n": [1, 2, 3], "g": list("abc")}))
    model.clear_cells([(0, 0), (2, 0), (1, 1)])
    frame = model.dataframe()
    assert list(frame["n"].isna()) == [True, False, True]
    assert list(frame["g"].isna()) == [False, True, False]


# --------------------------------------------------------------------------
# The clipboard
# --------------------------------------------------------------------------
@pytest.fixture
def panel(window):
    window.project.datasets = [Dataset("Table", pd.DataFrame(
        {"g": list("abcd"), "n": [1, 2, 3, 4], "v": [1.5, 2.5, 3.5, 4.5]}))]
    window.data_panel.set_datasets(window.project.datasets, 0)
    QApplication.processEvents()
    return window.data_panel


def paste(panel, text, row=0, column=0) -> pd.DataFrame:
    select(panel, [(row, column)])
    QApplication.clipboard().setText(text)
    panel.paste_clipboard()
    return panel.model.dataframe()


def select(panel, where):
    chosen = QItemSelection()
    for row, column in where:
        index = panel.model.index(row, column)
        chosen.select(index, index)
    panel.table.selectionModel().select(
        chosen, QItemSelectionModel.SelectionFlag.ClearAndSelect)


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"])
def test_an_empty_cell_keeps_its_place(panel, end):
    """It was skipped, and every value below moved up one row."""
    frame = paste(panel, end.join(["10", "", "30", "40"]) + end, column=2)
    assert frame["v"].tolist()[0] == 10
    assert np.isnan(frame["v"].iloc[1])
    assert frame["v"].tolist()[2:] == [30, 40]
    assert len(frame) == 4, "la fin de la dernière ligne a ajouté une ligne"


def test_columns_and_rows_are_added_in_one_undo_step(window, panel):
    before = panel.model.dataframe().copy()
    steps = []
    panel.aboutToEdit.connect(lambda: steps.append(True))
    frame = paste(panel, "1,5\tx\n2,5\ty\n3,5\tz", row=2, column=2)
    assert frame.shape == (5, 4)
    assert frame["v"].tolist() == [1.5, 2.5, 1.5, 2.5, 3.5]
    assert frame["Col4"].tolist()[2:] == ["x", "y", "z"]
    assert frame["n"].tolist()[:4] == [1, 2, 3, 4]
    assert len(steps) == 1
    window._commit_edit() if hasattr(window, "_commit_edit") else None
    window.undo()
    pd.testing.assert_frame_equal(window.project.datasets[0].df, before)


def test_decimals_go_into_whole_numbers_and_digits_into_names(panel):
    frame = paste(panel, "12\t1,5\n13\t2,5")
    assert frame["g"].tolist() == ["12", "13", "c", "d"]
    assert frame["n"].tolist() == [1.5, 2.5, 3, 4]


def test_the_block_starts_at_the_top_left_of_the_selection(panel):
    select(panel, [(3, 2), (1, 1)])
    QApplication.clipboard().setText("77")
    panel.paste_clipboard()
    assert panel.model.dataframe()["n"].tolist() == [1, 77, 3, 4]


def test_a_cell_holding_a_line_break_stays_one_cell(panel):
    frame = paste(panel, '"une\nnote"\t5\nautre\t6')
    assert frame["g"].tolist()[:2] == ["une\nnote", "autre"]
    assert frame["n"].tolist() == [5, 6, 3, 4]
    select(panel, [(0, 0), (0, 1), (1, 0), (1, 1)])
    panel.copy_selection()
    again = paste(panel, QApplication.clipboard().text(), row=2)
    assert again["g"].tolist() == ["une\nnote", "autre"] * 2


def test_a_lone_quote_is_a_character(panel):
    assert paste(panel, '"5 pouces\nb')["g"].tolist()[:2] == ['"5 pouces', "b"]


def test_copy_then_paste_changes_no_digit(panel):
    paste(panel, repr(1 / 3), column=2)
    select(panel, [(0, 2)])
    panel.copy_selection()
    assert paste(panel, QApplication.clipboard().text(),
                 row=1, column=2)["v"].iloc[1] == 1 / 3


# --------------------------------------------------------------------------
# The column and table menus
# --------------------------------------------------------------------------
def picking(monkeypatch, text):
    monkeypatch.setattr(QMenu, "exec", lambda menu, *a: next(
        action for action in menu.actions() if action.text() == text))


@pytest.mark.parametrize("answer,kept", [
    (QMessageBox.StandardButton.No, True),
    (QMessageBox.StandardButton.Yes, False)])
def test_converting_asks_before_it_erases(panel, monkeypatch, answer, kept):
    panel.model.set_dataframe(pd.DataFrame({"v": ["1,5", "<0,01", "NA"]}))
    asked = answering(monkeypatch, answer)
    picking(monkeypatch, "Convertir en numérique")
    panel._header_menu(QPoint(5, 5))
    assert len(asked) == 1 and "<0,01" in asked[0]
    held = panel.model.dataframe()["v"]
    if kept:
        assert held.tolist() == ["1,5", "<0,01", "NA"]
    else:
        assert held.iloc[0] == 1.5 and held.iloc[1:].isna().all()


def test_transposing_repeated_names_keeps_every_column(panel, monkeypatch):
    panel.model.set_dataframe(pd.DataFrame(
        {"g": ["a", "a", "b"], "v": [1.0, 2.0, 3.0]}))
    panel._on_model_edited()
    picking(monkeypatch, "Transposer")
    panel._list_menu(QPoint(5, 5))
    frame = panel.model.dataframe()
    assert frame.columns.is_unique
    assert frame.iloc[0].tolist() == ["v", 1.0, 2.0, 3.0]


# --------------------------------------------------------------------------
# Files read
# --------------------------------------------------------------------------
@pytest.fixture
def read(tmp_path):
    def reading(text, encoding="utf-8", **settings) -> Dataset:
        path = tmp_path / "essai.csv"
        path.write_bytes(text.encode(encoding))
        return ds_mod.load_file(str(path), **settings)[0]
    return reading


def test_groups_called_na_or_none_stay_groups(read):
    table = read("g;v\nNA;1\nNone;NA\nnull;3\n")
    assert table.df["g"].tolist() == ["NA", "None", "null"]
    assert np.isnan(table.df["v"].iloc[1]), "NA parmi des nombres : un trou"
    assert table.df["v"].tolist()[::2] == [1, 3]


def test_codes_keep_their_zeros(read):
    frame = read("id;ean;v\n001;012345678901234567;1\n010;1;2\n").df
    assert frame["id"].tolist() == ["001", "010"]
    assert frame["ean"].iloc[0] == "012345678901234567"
    assert frame["v"].tolist() == [1, 2]


def test_values_left_out_are_named(read):
    table = read("v\n" + "1,5\n" * 30 + "<0,01\n")
    assert table.df["v"].iloc[0] == 1.5 and np.isnan(table.df["v"].iloc[30])
    assert "<0,01" in table.notes and "1 valeur" in table.notes


def test_a_column_kept_as_text_says_why(read):
    table = read("v;w\n1,5;1\n<0,01;2\n2;3\n")
    assert table.df["v"].tolist() == ["1,5", "<0,01", "2"]
    assert "<0,01" in table.notes


def test_names_are_not_reported_as_numbers_gone_wrong(read):
    assert read("g;v\ncontrôle;1,5\ntraité;2,5\n").notes == ""


@pytest.mark.parametrize("text,settings,values,said", [
    ("v;w\n1,234;1\n5,678;2\n", {}, [1.234, 5.678], True),
    ('v,w\n"1,234",1\n"5,678",2\n', {}, [1234, 5678], True),
    ("v;w\n1,234;1\n5,67;2\n", {}, [1.234, 5.67], False),
    ("v;w\n1,234,567;1\n5,678;2\n", {}, [1234567, 5678], False),
    ("v;w\n1,234.5;1\n5,678;2\n", {}, [1234.5, 5678], False),
    ("v;w\n1.234,5;1\n5.678;2\n", {}, [1234.5, 5678], False),
    ("v;w\n1,234;1\n5,678;2\n", {"decimal": "."}, [1234, 5678], False),
    ("v;w\n1 234,5;1\n12\u202f000;2\n", {}, [1234.5, 12000], False),
    ("v;w\n1.234;1\n5.678;2\n", {}, [1.234, 5.678], False),
    ("v;w\n1,5;1\n2.5;2\n", {}, [1.5, 2.5], False),
    ("v;w\n1e-3;1\n\u22122,5E2;2\n", {}, [0.001, -250], False),
])
def test_thousands_and_decimals(read, text, settings, values, said):
    table = read(text, **settings)
    assert table.df["v"].tolist() == values
    assert bool(table.notes) is said, table.notes


@pytest.mark.parametrize("encoding", [
    "utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_the_encoding_is_found(read, encoding):
    frame = read("Contrôle;v\nœuf;1,5\n", encoding).df
    assert list(frame.columns) == ["Contrôle", "v"]
    assert frame.iloc[0].tolist() == ["œuf", 1.5]


def test_row_names_without_a_title_are_kept(read):
    """As R writes them: pandas took them for an index and dropped them."""
    frame = read("a\tb\nr1\t3\t4\nr2\t5\t6\n").df
    assert list(frame.columns) == ["Col1", "a", "b"]
    assert frame.values.tolist() == [["r1", 3, 4], ["r2", 5, 6]]
    frame = read('"dose A" b\n"x y" 3\n', separator=r"\s+").df
    assert list(frame.columns) == ["dose A", "b"]
    assert frame.iloc[0].tolist() == ["x y", 3]


def test_a_separator_at_the_end_of_lines_adds_nothing(read):
    frame = read("a;b\n1;2;\n3;4;\n").df
    assert list(frame.columns) == ["a", "b"] and frame["b"].tolist() == [2, 4]


def test_one_column_of_french_decimals_is_one_column(read):
    assert read("v\n1,5\n2,5\n3,5\n").df["v"].tolist() == [1.5, 2.5, 3.5]


def test_columns_of_the_same_name_are_all_there(read):
    frame = read("a;a;a.1\n1;2;3\n").df
    assert frame.columns.is_unique and frame.iloc[0].tolist() == [1, 2, 3]


def test_every_digit_of_a_file_is_read(read):
    values = np.random.default_rng(4).normal(size=200) * 1e-7
    table = read("v\n" + "\n".join(map(repr, map(float, values))) + "\n")
    assert np.array_equal(table.df["v"], values)


def test_a_spreadsheet_keeps_its_words(tmp_path):
    path = str(tmp_path / "e.xlsx")
    pd.DataFrame({"g": ["NA", "None", "A"], "n": [1, 2, 3],
                  "m": [1.5, "<0,01", 3], "t": ["1,5", "2,5", "3"],
                  "d": pd.to_datetime(["2024-01-02"] * 3)}).to_excel(
                      path, index=False)
    table = ds_mod.load_file(path, sheet="Sheet1")[0]
    assert table.df["g"].tolist() == ["NA", "None", "A"]
    assert table.df["m"].tolist() == [1.5, "<0,01", 3]
    assert table.df["t"].tolist() == [1.5, 2.5, 3]
    assert pd.api.types.is_integer_dtype(table.df["n"])
    assert pd.api.types.is_datetime64_any_dtype(table.df["d"])
    assert "<0,01" in table.notes


def test_the_import_window_says_it_and_lets_choose(tmp_path, window):
    path = tmp_path / "e.csv"
    path.write_text("v;w\n1,234;1\n5,678;2\n", encoding="utf-8")
    dialog = ImportDialog(str(path), window)
    try:
        assert "1,234" in dialog.told.text() and not dialog.told.isHidden()
        dialog.cmb_dec.setCurrentIndex(dialog.cmb_dec.findData("."))
        assert dialog.told.isHidden()
        assert dialog.datasets[0].df["v"].tolist() == [1234, 5678]
    finally:
        dialog.deleteLater()


# --------------------------------------------------------------------------
# A table gone from the project
# --------------------------------------------------------------------------
@pytest.fixture
def damaged(tmp_path):
    """A project whose second table is listed but absent."""
    project = Project()
    for name, shift in (("Première", 0.0), ("Seconde", 100.0)):
        project.add_dataset(Dataset(name, pd.DataFrame(
            {"g": list("aabb"), "v": [shift + i for i in range(4)]})))
        project.add_plot(PlotSpec(name=name, dataset=name, group="g",
                                  y=["v"]))
    whole = project.save(str(tmp_path / "entier.plotea"))
    path = str(tmp_path / "abime.plotea")
    with zipfile.ZipFile(whole) as old, zipfile.ZipFile(path, "w") as new:
        for name in old.namelist():
            if "002" not in name:
                new.writestr(name, old.read(name))
    return path


def test_another_table_never_takes_its_place(damaged):
    project = Project.load(damaged)
    assert project.get_dataset("Seconde") is None
    assert project.get_dataset("Première").name == "Première"
    assert project.get_dataset("").name == "Première"
    figure = Figure()
    info = plotting.render(figure, project.plots[1], None)
    assert any("Seconde" in w for w in info.warnings)
    assert "Seconde" in figure.axes[0].texts[0].get_text()
    page = analysis_report.build(project, project.plots).html()
    assert "Table introuvable : « Seconde »" in page


def test_the_window_shows_which_table_is_gone(window, damaged):
    assert window.files.load(damaged)
    window.tabbar.setCurrentIndex(1)
    window._render_now()
    spec = window.current_spec()
    assert "Seconde" in window.canvas.figure.axes[0].texts[0].get_text()
    assert window.inspector.cmb_dataset.currentIndex() == -1
    assert (spec.dataset, spec.group, spec.y) == ("Seconde", "g", ["v"])
    window.inspector.cmb_dataset.setCurrentText("Première")
    window._render_now()
    assert spec.dataset == "Première" and spec.y == ["v"]
    assert window.canvas.last_info.groups


# --------------------------------------------------------------------------
# Files written over
# --------------------------------------------------------------------------
@pytest.mark.parametrize("typed,fmt,written", [
    ("Fig 1.2", "PNG (raster)", "Fig 1.2.png"),
    ("Fig 1.2.png", "PNG (raster)", "Fig 1.2.png"),
    ("Fig 1.2.png", "PDF (vectoriel, publication)", "Fig 1.2.pdf"),
    ("f.JPEG", "PNG (raster)", "f.png"),
    ("f", "TIFF (raster, LZW)", "f.tiff"),
])
def test_a_name_is_not_cut_at_its_dot(tmp_path, typed, fmt, written):
    path = export.save_figure(Figure(), export.ExportOptions(
        str(tmp_path / typed), fmt, dpi=50))
    assert os.path.basename(path) == written
    assert os.listdir(tmp_path) == [written]


def test_a_failed_export_leaves_the_file_there(tmp_path, monkeypatch):
    path = tmp_path / "f.png"
    path.write_bytes(b"avant")
    figure = Figure()

    def broken(target, **_):
        with open(target, "wb") as handle:
            handle.write(b"moi")
        raise OSError("disque plein")
    monkeypatch.setattr(figure, "savefig", broken)
    with pytest.raises(OSError):
        export.save_figure(figure, export.ExportOptions(str(path)))
    assert path.read_bytes() == b"avant"
    assert os.listdir(tmp_path) == ["f.png"]


def test_exporting_over_a_file_asks_once(tmp_path, window, monkeypatch):
    there = tmp_path / "Fig 1.2.png"
    there.write_bytes(b"avant")
    dialog = ExportDialog(str(tmp_path / "Fig 1.2"), 89, 69, window)
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(True))
    asked = answering(monkeypatch, QMessageBox.StandardButton.No)
    dialog._validate()
    assert len(asked) == 1 and "Fig 1.2.png" in asked[0] and not accepted
    # chosen in the system's own window, which asks by itself
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(there), "")))
    dialog._browse()
    dialog._validate()
    assert len(asked) == 1 and accepted
    dialog.deleteLater()


def test_exporting_everything_asks_before_writing(tmp_path, window,
                                                  monkeypatch):
    window.project.plots[0].name = "Courbe"
    there = tmp_path / "Courbe.png"
    there.write_bytes(b"avant")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(
        lambda *a, **k: ("PNG (raster)", True)))
    asked = answering(monkeypatch, QMessageBox.StandardButton.No)
    window.export_all()
    assert len(asked) == 1 and "Courbe.png" in asked[0]
    assert there.read_bytes() == b"avant" and len(os.listdir(tmp_path)) == 1
    answering(monkeypatch, QMessageBox.StandardButton.Yes)
    window.export_all()
    assert there.read_bytes().startswith(b"\x89PNG")


def test_save_as_asks_about_the_file_it_will_write(tmp_path, window,
                                                   monkeypatch):
    """"essai" typed without its extension wrote over essai.plotea."""
    there = tmp_path / "essai.plotea"
    there.write_bytes(b"un autre projet")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(
        lambda *a, **k: (str(tmp_path / "essai"), "")))
    asked = answering(monkeypatch, QMessageBox.StandardButton.No)
    before = window.project.path
    assert not window.files.save_as()
    assert len(asked) == 1 and "essai.plotea" in asked[0]
    assert there.read_bytes() == b"un autre projet"
    assert window.project.path == before
    answering(monkeypatch, QMessageBox.StandardButton.Yes)
    assert window.files.save_as()
    assert zipfile.is_zipfile(there)


# --------------------------------------------------------------------------
# Two windows, one backup copy each
# --------------------------------------------------------------------------
OTHER = """
import sys
from plotea.core import project as p
work = p.Project(name="Autre")
print(p.write_recovery(work), flush=True)
if sys.stdin.readline().strip() == "save":
    p.clear_recovery()
"""


@pytest.fixture
def other(tmp_path, monkeypatch):
    """Another Plotea, that has work in progress."""
    monkeypatch.setenv("PLOTEA_CONFIG_DIR", str(tmp_path / "config"))
    running = []

    def start():
        process = subprocess.Popen(
            [sys.executable, "-c", OTHER], text=True, cwd=os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        running.append(process)
        return process, process.stdout.readline().strip()
    yield start
    for process in running:
        process.kill()
        process.communicate()


def test_two_windows_do_not_share_a_copy(other):
    process, theirs = other()
    assert os.path.exists(theirs)
    assert project_mod.recovery_info() is None, "elle est encore ouverte"
    ours = project_mod.write_recovery(Project(name="La nôtre"))
    assert ours != theirs
    project_mod.clear_recovery()
    assert os.path.exists(theirs) and not os.path.exists(ours)
    process.communicate("save\n")
    assert not os.path.exists(theirs)


def test_a_copy_left_by_a_crash_waits_for_an_answer(other):
    process, theirs = other()
    process.kill()
    process.wait()
    assert project_mod.recovery_info()["name"] == "Autre"
    ours = project_mod.write_recovery(Project(name="La nôtre"))
    assert ours != theirs, "la copie non récupérée a été remplacée"
    project_mod.clear_recovery()
    assert project_mod.recovery_info()["path"] == theirs
    # reopened, it becomes this window's: replaced, then removed by a save
    project_mod.adopt_recovery(theirs)
    assert project_mod.write_recovery(Project(name="Reprise")) == theirs
    project_mod.clear_recovery()
    assert project_mod.recovery_info() is None


def test_saving_recovered_work_drops_its_copy(other, window, tmp_path):
    process, theirs = other()
    process.kill()
    process.wait()
    assert window.restore_recovery(project_mod.recovery_info())
    window.project.path = str(tmp_path / "repris.plotea")
    assert window.files.save()
    assert not os.path.exists(theirs)


def test_each_copy_left_is_offered(other, window, monkeypatch):
    from plotea.app import offer_recovery

    for _ in range(2):
        process, _path = other()
        process.kill()
        process.wait()
    shown = []

    def drop(box):
        shown.append(box.informativeText())
        next(b for b in box.buttons()
             if b.text() == "Supprimer la copie").click()
    monkeypatch.setattr(QMessageBox, "exec", drop)
    assert offer_recovery(window) is False
    assert len(shown) == 2
    assert project_mod.recovery_info() is None


# --------------------------------------------------------------------------
# A logarithm has no value at zero
# --------------------------------------------------------------------------
X = np.array([0.0, 1, 2, 5, 10, 20, 50])


@pytest.mark.parametrize("model,y", [
    ("log", 3 * np.log(np.where(X > 0, X, 1)) + 2),
    ("power", 2 * X ** 0.5)])
def test_x_at_zero_is_left_out_and_said(model, y):
    y = y + 0.05 * np.sin(np.arange(7))
    found = fitting.fit(X, y, model, extrapolate=True)
    alone = fitting.fit(X[1:], y[1:], model, extrapolate=True)
    assert found.n == 6 and found.params == alone.params
    assert "1 point" in found.note and alone.note == ""
    assert np.isfinite(found.y_fit).all() and found.x_fit.min() > 0
    compared = fitting.compare_fits({"a": (X, y), "b": (X, y + 1)}, model,
                                    "a")
    assert compared.ok and set(compared.n.values()) == {6}


def test_too_few_points_says_where_they_went():
    found = fitting.fit([0, 0, 1, 2], [1, 2, 3, 4], "log")
    assert not found.ok and "2 point" in found.message


@pytest.mark.parametrize("extrapolate", [False, True])
@pytest.mark.parametrize("model", ["log", "power"])
def test_the_exported_script_leaves_them_out_too(model, extrapolate):
    frame = pd.DataFrame({
        "x": np.tile(X, 2), "g": np.repeat(["a", "b"], 7),
        "y": np.tile(2 * X ** 0.5 + 0.1, 2) + 0.05 * np.sin(np.arange(14))})
    spec = PlotSpec(plot_type="scatter", x="x", y=["y"], group="g",
                    fit_model=model, fit_compare="a", fit_ci=True,
                    fit_extrapolate=extrapolate)
    made = script.build(spec, frame, "essai")
    assert not made.problem, made.problem
    assert "x > 0" in made.code
    # extended, the curve would reach X below zero
    assert ("else x.min()" in made.code) is extrapolate
    outcome = script.check(made, "essai")
    assert outcome.ok, outcome.error or outcome.different
    whole = script.build(spec, frame[frame["x"] > 0], "essai")
    assert "x > 0" not in whole.code


# --------------------------------------------------------------------------
def test_unique_names():
    assert cells.unique_names(["a", "a", "a.1", "", None, "a"]) == [
        "a", "a.2", "a.1", "Col4", "Col5", "a.3"]
