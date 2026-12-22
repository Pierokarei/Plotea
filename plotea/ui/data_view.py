"""Spreadsheet panel: dataset list + editable table backed by a DataFrame."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QMenu,
    QMessageBox,
    QSplitter,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.dataset import Dataset
from ..i18n import shortcuts, tr
from .widgets import follow_sections, tag_icon


class DataFrameModel(QAbstractTableModel):
    """Editable Qt model over a pandas DataFrame."""

    aboutToChange = pyqtSignal()          # before an edit: undo starts here
    columnRenamed = pyqtSignal(str, str)  # old name, new name
    dataChangedExternally = pyqtSignal()

    def __init__(self, df: pd.DataFrame | None = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    # -- required -----------------------------------------------------------
    # Le QModelIndex() par defaut vient de l'API Qt, pas d'une negligence.
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.index)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        value = self._df.iat[index.row(), index.column()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return ""
            if isinstance(value, float):
                return f"{value:g}"
            return str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if pd.api.types.is_numeric_dtype(self._df.dtypes.iloc[index.column()]):
                return int(Qt.AlignmentFlag.AlignRight
                           | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft
                       | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole and (
                value is None
                or (isinstance(value, float) and np.isnan(value))):
            return QColor("#B0B7C0")
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole) -> bool:
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        self.aboutToChange.emit()
        col = self._df.columns[index.column()]
        text = str(value).strip().replace(",", ".")
        if text == "":
            new = np.nan
        else:
            try:
                new = float(text)
                if pd.api.types.is_numeric_dtype(self._df[col]) is False:
                    new = text if not _column_is_numeric(self._df[col]) else new
            except ValueError:
                new = str(value)
                if pd.api.types.is_numeric_dtype(self._df[col]):
                    self._df[col] = self._df[col].astype(object)
        self._df.iat[index.row(), index.column()] = new
        self.dataChanged.emit(index, index)
        self.dataChangedExternally.emit()
        return True

    def flags(self, index):
        return (Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEditable)

    def headerData(self, section, orientation,
                   role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                return str(self._df.columns[section])
            return str(section + 1)
        if role == Qt.ItemDataRole.FontRole \
                and orientation == Qt.Orientation.Horizontal:
            f = QFont()
            f.setBold(True)
            return f
        if role == Qt.ItemDataRole.ToolTipRole \
                and orientation == Qt.Orientation.Horizontal:
            col = self._df.columns[section]
            kind = (tr("numérique")
                    if pd.api.types.is_numeric_dtype(self._df[col])
                    else tr("texte"))
            return tr("{name} - {kind} - {count} valeurs").format(
                name=col, kind=kind, count=self._df[col].notna().sum())
        return None

    def setHeaderData(self, section, orientation, value,
                      role=Qt.ItemDataRole.EditRole) -> bool:
        if orientation != Qt.Orientation.Horizontal:
            return False
        cols = [str(c) for c in self._df.columns]
        old, new = cols[section], str(value).strip()
        # two columns of one name could no longer be told apart
        if not new or new == old or new in cols:
            return False
        self.aboutToChange.emit()
        cols[section] = new
        self._df.columns = cols
        self.headerDataChanged.emit(orientation, section, section)
        self.columnRenamed.emit(old, new)
        self.dataChangedExternally.emit()
        return True

    # -- structural edits ---------------------------------------------------
    def dataframe(self) -> pd.DataFrame:
        return self._df

    def set_dataframe(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def add_rows(self, count: int = 1):
        self.aboutToChange.emit()
        self.beginInsertRows(QModelIndex(), len(self._df),
                             len(self._df) + count - 1)
        extra = pd.DataFrame({c: [np.nan] * count for c in self._df.columns})
        self._df = pd.concat([self._df, extra], ignore_index=True)
        self.endInsertRows()
        self.dataChangedExternally.emit()

    def add_column(self, name: str | None = None):
        self.aboutToChange.emit()
        n = len(self._df.columns)
        name = name or f"Col{n + 1}"
        while name in self._df.columns:
            n += 1
            name = f"Col{n + 1}"
        self.beginInsertColumns(QModelIndex(), n, n)
        self._df[name] = np.nan
        self.endInsertColumns()
        self.dataChangedExternally.emit()

    def remove_columns(self, indexes: list[int]):
        self.aboutToChange.emit()
        for idx in sorted(set(indexes), reverse=True):
            if 0 <= idx < len(self._df.columns):
                self.beginRemoveColumns(QModelIndex(), idx, idx)
                self._df = self._df.drop(columns=[self._df.columns[idx]])
                self.endRemoveColumns()
        self.dataChangedExternally.emit()

    def remove_rows(self, indexes: list[int]):
        self.aboutToChange.emit()
        keep = [i for i in range(len(self._df)) if i not in set(indexes)]
        self.beginResetModel()
        self._df = self._df.iloc[keep].reset_index(drop=True)
        self.endResetModel()
        self.dataChangedExternally.emit()

    def clear_cells(self, cells: list[tuple[int, int]]):
        self.aboutToChange.emit()
        for r, c in cells:
            self._df.iat[r, c] = np.nan
        self.beginResetModel()
        self.endResetModel()
        self.dataChangedExternally.emit()


def _column_is_numeric(s: pd.Series) -> bool:
    return pd.to_numeric(s, errors="coerce").notna().mean() > 0.8


class DataPanel(QWidget):
    """Left dock: the dataset list on top, the editable table below."""

    datasetChanged = pyqtSignal()        # active dataset switched
    aboutToEdit = pyqtSignal()           # cells about to change -> undo
    columnRenamed = pyqtSignal(str, str, str)   # table, old name, new name
    renameTableRequested = pyqtSignal(str)
    duplicateTableRequested = pyqtSignal(str)
    deleteTableRequested = pyqtSignal(str)
    dataEdited = pyqtSignal()            # cells changed -> re-render
    importRequested = pyqtSignal()
    addTableRequested = pyqtSignal()
    transformRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.datasets: list[Dataset] = []
        self.model = DataFrameModel()
        self.model.aboutToChange.connect(self.aboutToEdit)
        self.model.columnRenamed.connect(self._on_column_renamed)
        self.model.dataChangedExternally.connect(self._on_model_edited)

        self.list = QListWidget()
        self.list.setMaximumHeight(122)
        self.list.currentRowChanged.connect(self._on_select)
        self.list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._list_menu)

        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(96)
        self.table.horizontalHeader().setSectionsMovable(True)
        # the column tooltips change from one section to the next: tie each
        # one to its section so the bubble follows the pointer
        self._header_tips = follow_sections(self.table.horizontalHeader())
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.horizontalHeader().setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.horizontalHeader().customContextMenuRequested.connect(
            self._header_menu)
        self.table.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._cell_menu)

        self.info = QLabel(tr("Aucune donnée"))
        self.info.setProperty("hint", True)

        bar = QHBoxLayout()
        bar.setSpacing(4)
        for name, icon, tip, slot in (
                (tr("Importer"), "import",
                 shortcuts(tr("Importer CSV / Excel (Ctrl+O)")),
                 self.importRequested.emit),
                (tr("Nouvelle"), "table", tr("Nouvelle table vierge"),
                 self.addTableRequested.emit),
                (tr("+ Ligne"), "plus", tr("Ajouter 10 lignes"),
                 lambda: self.model.add_rows(10)),
                (tr("+ Colonne"), "plus", tr("Ajouter une colonne"),
                 lambda: self.model.add_column()),
                (tr("Transformer"), "fit",
                 tr("Normaliser, % du contrôle, log, score z..."),
                 self.transformRequested.emit)):
            btn = QToolButton()
            btn.setText(name)
            tag_icon(btn, icon)
            btn.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            bar.addWidget(btn)
        bar.addStretch(1)

        split = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(4)
        tl.addWidget(self.list)
        split.addWidget(top)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(4)
        bl.addWidget(self.table)
        bl.addWidget(self.info)
        split.addWidget(bottom)
        split.setStretchFactor(1, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        lay.addLayout(bar)
        lay.addWidget(split)

        copy = QAction(self)
        copy.setShortcut(QKeySequence.StandardKey.Copy)
        copy.triggered.connect(self.copy_selection)
        self.addAction(copy)
        paste = QAction(self)
        paste.setShortcut(QKeySequence.StandardKey.Paste)
        paste.triggered.connect(self.paste_clipboard)
        self.addAction(paste)
        delete = QAction(self)
        keys = [QKeySequence(QKeySequence.StandardKey.Delete)]
        if sys.platform == "darwin":
            # the key a MacBook marks "delete" is the PC's Backspace
            keys.append(QKeySequence(Qt.Key.Key_Backspace))
        delete.setShortcuts(keys)
        delete.triggered.connect(self._clear_selection)
        self.addAction(delete)

    # -- dataset plumbing ---------------------------------------------------
    def set_datasets(self, datasets: list[Dataset], select: int = 0):
        self.datasets = datasets
        self.list.blockSignals(True)
        self.list.clear()
        for ds in datasets:
            self.list.addItem(f"{ds.name}   ({len(ds.df)}x{len(ds.df.columns)})")
        self.list.blockSignals(False)
        if datasets:
            self.list.setCurrentRow(min(select, len(datasets) - 1))
        else:
            self.model.set_dataframe(pd.DataFrame())
            self.info.setText(tr("Aucune donnée"))

    def current_dataset(self) -> Dataset | None:
        i = self.list.currentRow()
        if 0 <= i < len(self.datasets):
            return self.datasets[i]
        return None

    def _on_select(self, index: int):
        ds = self.current_dataset()
        if ds is None:
            return
        self.model.set_dataframe(ds.df)
        self.refresh_current_label()
        self.datasetChanged.emit()

    def _on_model_edited(self):
        """The table on screen is the dataset: keep them one and the same.

        Adding or removing rows and columns builds a new DataFrame inside
        the model; the dataset must follow, or the plot, the saved file and
        the size shown would go on with the table as it was.
        """
        ds = self.current_dataset()
        if ds is not None:
            ds.df = self.model.dataframe()
        self.refresh_current_label()
        self.dataEdited.emit()

    def _on_column_renamed(self, old: str, new: str):
        ds = self.current_dataset()
        if ds is not None:
            self.columnRenamed.emit(ds.name, old, new)

    def refresh_current_label(self):
        """The size shown in the list and under the table."""
        i = self.list.currentRow()
        ds = self.current_dataset()
        if ds is None:
            return
        if 0 <= i < self.list.count():
            self.list.item(i).setText(
                f"{ds.name}   ({len(ds.df)}x{len(ds.df.columns)})")
        num = len(ds.numeric_columns())
        self.info.setText(
            tr("{rows} lignes - {cols} colonnes ({numeric} numériques)"
               ).format(rows=len(ds.df), cols=len(ds.df.columns), numeric=num)
            + (f" - {ds.source}" if ds.source else ""))

    # -- clipboard ----------------------------------------------------------
    def copy_selection(self):
        """Values only, as every spreadsheet does.

        A header line looks helpful until the selection is pasted back into
        the table: the column name lands in a cell. Column names travel
        through Exporter, not through the clipboard.
        """
        sel = self.table.selectedIndexes()
        if not sel:
            return
        rows = sorted({i.row() for i in sel})
        cols = sorted({i.column() for i in sel})
        df = self.model.dataframe()
        lines = []
        for r in rows:
            lines.append("\t".join(
                "" if pd.isna(df.iat[r, c]) else str(df.iat[r, c])
                for c in cols))
        QApplication.clipboard().setText("\n".join(lines))

    def paste_clipboard(self):
        text = QApplication.clipboard().text()
        if not text.strip():
            return
        self.aboutToEdit.emit()
        sel = self.table.selectedIndexes()
        r0 = sel[0].row() if sel else 0
        c0 = sel[0].column() if sel else 0
        df = self.model.dataframe()
        rows = [line.split("\t") for line in text.replace("\r", "").split("\n")
                if line.strip()]
        needed_rows = r0 + len(rows) - len(df)
        if needed_rows > 0:
            self.model.add_rows(needed_rows)
            df = self.model.dataframe()
        for dr, cells in enumerate(rows):
            for dc, cell in enumerate(cells):
                r, c = r0 + dr, c0 + dc
                if c >= len(df.columns):
                    continue
                try:
                    df.iat[r, c] = float(cell.replace(",", "."))
                except ValueError:
                    if cell.strip() == "":
                        df.iat[r, c] = np.nan
                    else:
                        df[df.columns[c]] = df[df.columns[c]].astype(object)
                        df.iat[r, c] = cell
        self.model.set_dataframe(df)
        self._on_model_edited()

    def _clear_selection(self):
        cells = [(i.row(), i.column()) for i in self.table.selectedIndexes()]
        if cells:
            self.model.clear_cells(cells)

    # -- context menus ------------------------------------------------------
    def _header_menu(self, pos):
        header = self.table.horizontalHeader()
        col = header.logicalIndexAt(pos)
        if col < 0:
            return
        menu = QMenu(self)
        rename = menu.addAction(tr("Renommer la colonne..."))
        to_num = menu.addAction(tr("Convertir en numérique"))
        menu.addSeparator()
        insert = menu.addAction(tr("Insérer une colonne"))
        delete = menu.addAction(tr("Supprimer la colonne"))
        act = menu.exec(header.mapToGlobal(pos))
        df = self.model.dataframe()
        if act is rename:
            new, ok = QInputDialog.getText(self, tr("Renommer"),
                                           tr("Nouveau nom :"),
                                           text=str(df.columns[col]))
            new = new.strip()
            if not ok or not new or new == str(df.columns[col]):
                return
            if new in {str(c) for c in df.columns}:
                QMessageBox.information(
                    self, tr("Plotea"),
                    tr("Une colonne porte déjà ce nom : « {name} ».").format(
                        name=new))
                return
            self.model.setHeaderData(col, Qt.Orientation.Horizontal, new)
        elif act is to_num:
            self.aboutToEdit.emit()
            name = df.columns[col]
            df[name] = pd.to_numeric(
                df[name].astype(str).str.replace(",", ".", regex=False),
                errors="coerce")
            self.model.set_dataframe(df)
            self._on_model_edited()
        elif act is insert:
            self.model.add_column()
        elif act is delete:
            self.model.remove_columns([col])

    def _cell_menu(self, pos):
        menu = QMenu(self)
        a_copy = menu.addAction(tr("Copier"))
        a_paste = menu.addAction(tr("Coller"))
        a_clear = menu.addAction(tr("Effacer"))
        menu.addSeparator()
        a_delrow = menu.addAction(tr("Supprimer les lignes sélectionnées"))
        act = menu.exec(self.table.viewport().mapToGlobal(pos))
        if act is a_copy:
            self.copy_selection()
        elif act is a_paste:
            self.paste_clipboard()
        elif act is a_clear:
            self._clear_selection()
        elif act is a_delrow:
            rows = sorted({i.row() for i in self.table.selectedIndexes()})
            if rows:
                self.model.remove_rows(rows)

    def _list_menu(self, pos):
        if self.list.currentRow() < 0:
            return
        menu = QMenu(self)
        a_rename = menu.addAction(tr("Renommer la table..."))
        a_dup = menu.addAction(tr("Dupliquer"))
        a_transpose = menu.addAction(tr("Transposer"))
        menu.addSeparator()
        a_del = menu.addAction(tr("Supprimer"))
        act = menu.exec(self.list.mapToGlobal(pos))
        ds = self.current_dataset()
        if ds is None:
            return
        # renaming, duplicating and deleting a table touch the plots that
        # show it, and are undone with them: the window does them
        if act is a_rename:
            self.renameTableRequested.emit(ds.name)
        elif act is a_dup:
            self.duplicateTableRequested.emit(ds.name)
        elif act is a_transpose:
            # The first column keeps its name: the old headers become its
            # values, and transposing a second time gives the table back
            # exactly. Renaming it is one double-click away.
            self.aboutToEdit.emit()
            first = str(ds.df.columns[0])
            turned = ds.df.set_index(ds.df.columns[0]).T.reset_index()
            turned.columns = [first] + [str(c) for c in turned.columns[1:]]
            self.model.set_dataframe(turned)
            self._on_model_edited()
        elif act is a_del:
            if len(self.datasets) == 1:
                QMessageBox.information(self, tr("Plotea"),
                                        tr("Au moins une table est nécessaire."))
                return
            self.deleteTableRequested.emit(ds.name)
