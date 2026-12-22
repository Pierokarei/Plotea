"""Undo and redo for the main window.

Snapshots rather than inverse operations: a figure has enough coupled state
(specs, panels, tables, selection) that replaying a change backwards would be
a second implementation of everything the editor does. Keeping the history
here leaves the window with one less job, and puts the burst logic - the part
that decides what counts as a single step - in one readable place.
"""
from __future__ import annotations

from PyQt6.QtCore import QObject, QTimer

from ..core.dataset import Dataset
from ..core.history import History, Snapshot
from ..core.panel import Panel
from ..core.plotspec import PlotSpec
from ..i18n import tr

#: A run of edits closer together than this is recorded as one step, so
#: dragging a slider does not leave fifty entries to undo one by one.
BURST_MS = 700


class EditHistory(QObject):
    """Records what the window did, and puts it back."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.history = History()
        self._burst_base: Snapshot | None = None
        self._burst_label = ""
        self._burst_deep = False
        self.restoring = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(BURST_MS)
        self._timer.timeout.connect(self.commit_burst)

    # ------------------------------------------------------------------
    def capture(self, deep: bool = False) -> Snapshot:
        """Current state. `deep` copies the tables, for data edits."""
        window = self.window
        return Snapshot(
            panels=[panel.to_dict() for panel in window.project.panels],
            plots=[spec.to_dict() for spec in window.project.plots],
            datasets=[(ds.name, ds.df.copy() if deep else ds.df, ds.notes)
                      for ds in window.project.datasets],
            current_plot=max(window.tabbar.currentIndex(), 0),
            current_dataset=max(window.data_panel.list.currentRow(), 0))

    def begin(self, label: str, deep: bool = False):
        """Start (or extend) a burst of edits recorded as one undo step.

        To be called before the change: the state at this moment is what
        undoing goes back to.
        """
        if self.restoring:
            return
        self.window.project.dirty = True
        if deep and not self._burst_deep:
            # the tables of a look being changed are not copied: a cell
            # edited right after it needs a step of its own
            self.commit_burst()
        if self._burst_base is None:
            self._burst_base = self.capture(deep)
            self._burst_label = label
            self._burst_deep = deep
            self.update_actions()
        self._timer.start()

    def commit_burst(self):
        if self._burst_base is None:
            return
        before, deep = self._burst_base, self._burst_deep
        self._drop_burst()
        after = self.capture(deep)
        # leaving a box without typing in it is not a step to undo
        if deep or (before.plots, before.panels) != (after.plots,
                                                     after.panels):
            self.history.push(self._burst_label, before, after)
        self.update_actions()

    def _drop_burst(self):
        self._timer.stop()
        self._burst_base = None
        self._burst_deep = False

    def record(self, label: str, before: Snapshot, deep: bool = False):
        """Record a single, immediate action."""
        if self.restoring:
            return
        # what can be undone has changed the project: marked here, where
        # every action passes, rather than in each of them
        self.window.project.dirty = True
        # what the action itself set off is part of it; what came before
        # has its own step since the action's first copy was taken
        self._drop_burst()
        self.history.push(label, before, self.capture(deep))
        self.update_actions()

    # ------------------------------------------------------------------
    def restore(self, snapshot: Snapshot):
        window = self.window
        self.restoring = True
        self._drop_burst()
        try:
            window.project.plots = [PlotSpec.from_dict(d)
                                    for d in snapshot.plots]
            window.project.panels = [Panel.from_dict(d)
                                     for d in snapshot.panels]
            window.project.datasets = [
                # a copy: editing the restored table must not rewrite the
                # snapshot that history keeps for the next undo or redo
                Dataset(name, df.copy(), notes=notes)
                for name, df, notes in snapshot.datasets]
            # the restored plot's own table, and no plot moved on the way
            window.show_project_tables(snapshot.current_plot)
            window._sync_tabs(snapshot.current_plot)
            window._sync_inspector()
            # undone after a save, the project is no longer the file
            window.project.dirty = True
            window._render_now()
        finally:
            self.restoring = False
        self.update_actions()

    def undo(self):
        self.commit_burst()
        snapshot = self.history.undo()
        if snapshot is None:
            return
        label = self.history.redo_label()
        self.restore(snapshot)
        self.window.statusBar().showMessage(
            tr("Annulé : {action}").format(action=tr(label)), 3000)

    def redo(self):
        self.commit_burst()
        snapshot = self.history.redo()
        if snapshot is None:
            return
        self.restore(snapshot)
        self.window.statusBar().showMessage(
            tr("Rétabli : {action}").format(
                action=tr(self.history.undo_label())), 3000)

    def clear(self):
        self.history.clear()
        self._drop_burst()

    # ------------------------------------------------------------------
    def update_actions(self):
        """Keep the two menu entries saying what they would actually do."""
        window = self.window
        # a change can be undone at once, without waiting for its burst to
        # be over
        pending = self._burst_base is not None
        undo_label = (self._burst_label if pending
                      else self.history.undo_label())
        window.a_undo.setEnabled(pending or self.history.can_undo())
        window.a_redo.setEnabled(self.history.can_redo())
        # the step names are stored in French and translated on display, so
        # the history itself does not depend on the interface language
        window.a_undo.setText(
            tr("Annuler {action}").format(action=tr(undo_label)).strip()
            if pending or self.history.can_undo() else tr("Annuler"))
        window.a_redo.setText(
            tr("Rétablir {action}").format(
                action=tr(self.history.redo_label())).strip()
            if self.history.can_redo() else tr("Rétablir"))
