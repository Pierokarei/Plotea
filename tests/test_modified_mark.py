"""The project is marked modified when it changed, and only then.

Opening a project marked it modified at once, so that closing it untouched
asked whether to save. The mark always being there also hid the actions
that forgot to set it: without it they would be lost without a question.
So each action is run on a project just saved, and the mark must agree
with what the project would write.
"""
import json

import pytest
from conftest import app
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QInputDialog

from plotea.core import demo
from plotea.core.plotspec import PlotSpec
from plotea.core.project import Project


def content(project) -> str:
    """Everything a save would write, but the time of the save."""
    meta = project.to_json()
    del meta["saved"]
    return json.dumps(meta, sort_keys=True, default=str) + "".join(
        ds.df.to_csv(index=False) for ds in project.datasets)


@pytest.fixture
def opened(window, tmp_path):
    """Two plots, two tables and a figure, saved then opened."""
    project = Project(name="Essai")
    for ds in (demo.viability(), demo.survival()):
        project.add_dataset(ds)
        project.add_plot(PlotSpec(name=ds.name, dataset=ds.name,
                                  **ds.meta["plot"]))
    path = project.save(str(tmp_path / "essai.plotea"))
    window.load_project(path)
    settle(window)
    return window


def settle(window):
    app.processEvents()
    window._commit_burst()
    window._render_now()
    app.processEvents()


def test_opening_a_project_does_not_modify_it(opened):
    assert opened.project.dirty is False
    assert not opened.windowTitle().endswith("*")


def test_a_fresh_start_has_nothing_to_save(window):
    settle(window)
    assert window.project.dirty is False


def a_cell(window):
    model = window.data_panel.model
    model.setData(model.index(0, model.columnCount() - 1), "12",
                  Qt.ItemDataRole.EditRole)


def a_figure_renamed(window):
    window.new_panel()
    window.project.dirty = False
    window.panel_editor._on_rename("Figure finale")


def a_combo(window):
    combo = window.inspector.cmb_design
    combo.setCurrentIndex(combo.findData("unknown"))


ACTIONS = {
    "cellule": a_cell,
    "transposition d'onglets": lambda w: w.tabbar.moveTab(0, 1),
    "réglage": a_combo,
    "thème": lambda w: w.set_theme("Cell"),
    "nouveau graphique": lambda w: w.new_plot(),
    "dupliquer le graphique": lambda w: w.duplicate_plot(),
    "renommer le graphique": lambda w: w.rename_plot(),
    "supprimer le graphique": lambda w: w.delete_plot(),
    "figure composite": lambda w: w.new_panel(),
    "renommer la figure": a_figure_renamed,
    "nouvelle table": lambda w: w.add_table(),
    "dupliquer la table": lambda w: w.duplicate_table(
        w.project.datasets[0].name),
    "renommer la table": lambda w: w.rename_table(
        w.project.datasets[0].name),
    "exemple": lambda w: w.load_example(list(demo.EXAMPLES)[3]),
}


@pytest.mark.parametrize("action", ACTIONS)
def test_every_change_is_marked(opened, monkeypatch, action):
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("Autre nom", True)))
    before = content(opened.project)
    ACTIONS[action](opened)
    settle(opened)
    assert content(opened.project) != before, "l'action n'a rien changé"
    assert opened.project.dirty is True


def test_undoing_after_a_save_is_a_change(opened):
    a_cell(opened)
    settle(opened)
    assert opened.files.save()
    assert opened.project.dirty is False
    saved = content(opened.project)
    opened.undo()
    assert content(opened.project) != saved
    assert opened.project.dirty is True
