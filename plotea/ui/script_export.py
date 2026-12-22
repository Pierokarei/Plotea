"""File > Python script: the figure on screen as a script and its data.

Two files, side by side: the script and the CSV it reads. The script is run
before it is written, and what it finds is told: a script that would not
give Plotea's results is not handed over without a word.
"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from ..core import diagnostics, safefile
from ..i18n import tr

APP_NAME = "Plotea"

#: Results named one by one when they differ.
SHOWN = 5


def export_script(window):
    """The plot on screen, asked where, checked, written."""
    from ..core import script

    spec = window.current_spec()
    if spec is None:
        if window.current_panel() is not None:
            QMessageBox.information(window, APP_NAME, tr(
                "Un script refait un seul graphique : ouvrez l'onglet de "
                "l'un de ceux que montre cette figure composite."))
        return
    ds = window.project.get_dataset(spec.dataset)
    safe = "".join(c if c.isalnum() or c in " -_" else "_"
                   for c in spec.name).strip() or "figure"
    folder = (os.path.dirname(window.project.path) if window.project.path
              else window.last_dir())
    path, _ = QFileDialog.getSaveFileName(
        window, tr("Script Python"), os.path.join(folder, safe + ".py"),
        tr("Script Python (*.py)"))
    if not path:
        return
    if not path.lower().endswith(".py"):
        path += ".py"
        if os.path.exists(path) and not _agreed(window, path):
            return                      # the dialog asked for another name
    stem = os.path.basename(path)[:-3]
    data_path = os.path.join(os.path.dirname(path), script.data_name(stem))

    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        made = script.build(spec, ds.df if ds else None, stem)
        outcome = None if made.problem else script.check(made, stem)
    except Exception as exc:
        QApplication.restoreOverrideCursor()
        diagnostics.exception("Script Python impossible", exc)
        QMessageBox.critical(window, APP_NAME, tr(
            "Script impossible :\n{error}").format(error=exc))
        return
    QApplication.restoreOverrideCursor()
    if made.problem:
        QMessageBox.warning(window, APP_NAME, tr(
            "Script impossible :\n{error}").format(error=made.problem))
        return
    if not outcome.ok and not _wanted_anyway(window, outcome):
        return
    if _differs(data_path, made.data) and not _agreed(window, data_path):
        return
    try:
        safefile.write_atomic(data_path, _writer(made.data))
        safefile.write_text(path, made.code)
    except Exception as exc:
        diagnostics.exception("Script Python impossible", exc)
        QMessageBox.critical(window, APP_NAME, tr(
            "Script impossible :\n{error}").format(error=exc))
        return
    window._remember_dir(path)
    window.statusBar().showMessage(
        tr("Script enregistré : {path}").format(path=path), 6000)
    _tell(window, path, data_path, made, outcome)


def _writer(content: bytes):
    def write(partial):
        with open(partial, "wb") as handle:
            handle.write(content)
    return write


def _differs(path: str, content: bytes) -> bool:
    """True when another file is already there."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, "rb") as handle:
            return handle.read() != content
    except OSError:
        return True


def _agreed(window, path: str) -> bool:
    return QMessageBox.question(window, APP_NAME, tr(
        "« {name} » existe déjà. Le remplacer ?").format(
            name=os.path.basename(path))) == QMessageBox.StandardButton.Yes


def _wanted_anyway(window, outcome) -> bool:
    """The script did not find Plotea's results: say what, and ask."""
    if outcome.error:
        what = outcome.error
    else:
        lines = [" / ".join(map(str, key)) + tr(
            " : {found:.6g} au lieu de {value:.6g}").format(
                found=found, value=value)
            for key, value, found in outcome.different[:SHOWN]]
        more = len(outcome.different) - SHOWN
        if more > 0:
            lines.append(tr("... et {count} autres").format(count=more))
        what = "\n".join(lines)
    diagnostics.record("Script Python : résultats non retrouvés", what)
    return QMessageBox.warning(
        window, APP_NAME,
        tr("Lancé par Plotea, ce script ne retrouve pas tous les résultats "
           "de la figure :\n\n{what}\n\nL'enregistrer quand même ?").format(
               what=what),
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes


def _tell(window, path: str, data_path: str, made, outcome):
    text = tr("Deux fichiers, à garder ensemble :\n{script}\n{data}").format(
        script=os.path.basename(path), data=os.path.basename(data_path))
    if outcome.ok:
        text += "\n\n" + tr(
            "Plotea a lancé ce script : il retrouve les {count} résultats "
            "comparés.").format(count=len(outcome.expected))
    if made.notes:
        text += "\n\n" + tr("Ce qui diffère de la figure de Plotea : {list}."
                            ).format(list=" ; ".join(made.notes))
    QMessageBox.information(window, APP_NAME, text)
