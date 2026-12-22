"""Import and export dialogs."""
from __future__ import annotations

import os

import pandas as pd
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import dataset as ds_mod
from ..core import export as export_mod
from ..core import report, transforms
from ..core.themes import MM
from ..i18n import tr
from .widgets import CheckList, may_replace

SEPARATORS = {"Automatique": None, "Virgule ,": ",", "Point-virgule ;": ";",
              "Tabulation": "\t", "Barre |": "|", "Espaces": r"\s+"}
ENCODINGS = ["", "utf-8", "latin-1", "cp1252", "utf-16"]


class ImportDialog(QDialog):
    """Preview a CSV/Excel file and tune the parsing before loading."""

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path
        self.setWindowTitle(tr("Importer des données"))
        self.resize(760, 540)
        self.datasets: list = []

        self.is_excel = os.path.splitext(path)[1].lower() in ds_mod.EXCEL_EXT

        self.cmb_sheet = QComboBox()
        # the label is shown translated, the French label stays the key:
        # reading the separator back from the visible text broke the moment
        # that text was in another language
        self.cmb_sep = QComboBox()
        for label in SEPARATORS:
            self.cmb_sep.addItem(tr(label), label)
        self.cmb_dec = QComboBox()
        for mark, label in (("", tr("Automatique")), (".", tr(". (point)")),
                            (",", tr(", (virgule)"))):
            self.cmb_dec.addItem(label, mark)
        self.cmb_enc = QComboBox()
        for name in ENCODINGS:
            self.cmb_enc.addItem(name or tr("Automatique"), name)
        self.spn_header = QSpinBox()
        self.spn_header.setRange(0, 50)
        self.chk_all_sheets = QCheckBox(tr("Importer toutes les feuilles"))

        if self.is_excel:
            try:
                self.cmb_sheet.addItems(ds_mod.list_sheets(path))
            except Exception as exc:
                QMessageBox.warning(self, tr("Plotea"),
                                    tr("Lecture impossible : {error}").format(error=exc))
        for w in (self.cmb_sep, self.cmb_enc):
            w.setEnabled(not self.is_excel)
        self.cmb_sheet.setEnabled(self.is_excel)
        self.chk_all_sheets.setEnabled(self.is_excel)

        form = QFormLayout()
        form.addRow(tr("Fichier"), QLabel(os.path.basename(path)))
        if self.is_excel:
            form.addRow(tr("Feuille"), self.cmb_sheet)
            form.addRow("", self.chk_all_sheets)
        else:
            form.addRow(tr("Séparateur"), self.cmb_sep)
            form.addRow(tr("Encodage"), self.cmb_enc)
        # numbers written as text are found in spreadsheets too
        form.addRow(tr("Décimale"), self.cmb_dec)
        form.addRow(tr("Ligne d'en-tête"), self.spn_header)

        self.preview = QTableWidget()
        self.preview.setAlternatingRowColors(True)
        self.preview.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.info = QLabel()
        self.info.setProperty("hint", True)
        self.told = QLabel()          # what was not kept as written
        self.told.setTextFormat(Qt.TextFormat.PlainText)
        self.told.setWordWrap(True)
        self.told.hide()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Importer"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("Annuler"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel(tr("Aperçu")))
        lay.addWidget(self.preview, 1)
        lay.addWidget(self.info)
        lay.addWidget(self.told)
        lay.addWidget(buttons)

        for w in (self.cmb_sheet, self.cmb_sep, self.cmb_dec, self.cmb_enc):
            w.currentIndexChanged.connect(self.refresh)
        self.spn_header.valueChanged.connect(self.refresh)
        self.chk_all_sheets.toggled.connect(self.refresh)
        self.refresh()

    def _load(self) -> list:
        sheet = None
        if self.is_excel:
            sheet = (None if self.chk_all_sheets.isChecked()
                     else self.cmb_sheet.currentText())
        return ds_mod.load_file(
            self.path, sheet=sheet,
            separator=SEPARATORS.get(self.cmb_sep.currentData()),
            decimal=self.cmb_dec.currentData(),
            header_row=self.spn_header.value(),
            encoding=self.cmb_enc.currentData())

    def refresh(self):
        self.told.hide()
        try:
            self.datasets = self._load()
        except Exception as exc:
            self.datasets = []
            self.info.setText(tr("Erreur : {error}").format(error=exc))
            self.preview.setRowCount(0)
            self.preview.setColumnCount(0)
            return
        if not self.datasets:
            self.info.setText(tr("Aucune donnée trouvée."))
            self.preview.setRowCount(0)
            self.preview.setColumnCount(0)
            return
        df = self.datasets[0].df
        head = df.head(60)
        self.preview.setRowCount(len(head))
        self.preview.setColumnCount(len(head.columns))
        self.preview.setHorizontalHeaderLabels([str(c) for c in head.columns])
        for r in range(len(head)):
            for c in range(len(head.columns)):
                v = head.iat[r, c]
                self.preview.setItem(
                    r, c, QTableWidgetItem("" if pd.isna(v) else str(v)))
        numeric = len([c for c in df.columns
                       if pd.api.types.is_numeric_dtype(df[c])])
        self.info.setText(
            tr("{tables} table(s) - {rows} lignes x {cols} colonnes "
               "({numeric} numériques)").format(
                tables=len(self.datasets), rows=len(df),
                cols=len(df.columns), numeric=numeric))
        several = len(self.datasets) > 1
        notes = [(f"{ds.sheet} - " if several else "") + line
                 for ds in self.datasets for line in ds.notes.splitlines()]
        if len(notes) > 6:
            notes[6:] = ["..."]
        self.told.setText("\n".join(notes))
        self.told.setVisible(bool(notes))


class ExportDialog(QDialog):
    """Pick format, resolution and physical size before writing the file."""

    def __init__(self, suggested_name: str, width_mm: float, height_mm: float,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Exporter la figure"))
        self.setMinimumWidth(460)

        self.cmb_format = QComboBox()
        for label in export_mod.FORMATS:
            self.cmb_format.addItem(tr(label), label)
        self.cmb_format.setCurrentIndex(
            self.cmb_format.findData("PNG (raster)"))
        self.cmb_dpi = QComboBox()
        self.cmb_dpi.setEditable(True)
        self.cmb_dpi.addItems([str(d) for d in export_mod.DPI_PRESETS])
        self.cmb_dpi.setCurrentText(str(export_mod.DEFAULT_DPI))
        self.chk_transparent = QCheckBox(tr("Fond transparent"))
        self.chk_tight = QCheckBox(tr("Recadrer au contenu"))
        self.chk_tight.setChecked(True)

        self.spn_w = QDoubleSpinBox()
        self.spn_w.setRange(20, 500)
        self.spn_w.setDecimals(1)
        self.spn_w.setValue(width_mm)
        self.spn_h = QDoubleSpinBox()
        self.spn_h.setRange(20, 500)
        self.spn_h.setDecimals(1)
        self.spn_h.setValue(height_mm)
        self.chk_override = QCheckBox(tr("Redimensionner à l'export"))

        self.txt_path = QLineEdit(suggested_name)
        self._asked = ""
        browse = QPushButton(tr("Parcourir..."))
        browse.clicked.connect(self._browse)
        path_row = QWidget()
        pl = QHBoxLayout(path_row)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.txt_path, 1)
        pl.addWidget(browse)

        self.lbl_result = QLabel()
        self.lbl_result.setProperty("hint", True)

        form = QFormLayout()
        form.addRow(tr("Format"), self.cmb_format)
        form.addRow(tr("Résolution (dpi)"), self.cmb_dpi)
        form.addRow(tr("Taille (mm)"), self._row(self.spn_w, self.spn_h))
        form.addRow("", self.chk_override)
        form.addRow("", self.chk_transparent)
        form.addRow("", self.chk_tight)
        form.addRow(tr("Fichier"), path_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText(
            tr("Exporter"))
        buttons.button(QDialogButtonBox.StandardButton.Save).setProperty(
            "accent", True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("Annuler"))
        buttons.accepted.connect(self._validate)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.lbl_result)
        lay.addWidget(buttons)

        self.cmb_format.currentTextChanged.connect(self._sync)
        self.cmb_dpi.currentTextChanged.connect(self._sync)
        self.spn_w.valueChanged.connect(self._sync)
        self.spn_h.valueChanged.connect(self._sync)
        self.chk_override.toggled.connect(self._sync)
        self._sync()

    @staticmethod
    def _row(*widgets) -> QWidget:
        holder = QWidget()
        lay = QHBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in widgets:
            lay.addWidget(w)
        lay.addStretch(1)
        return holder

    def _dpi(self) -> int:
        try:
            return max(int(float(self.cmb_dpi.currentText())), 36)
        except ValueError:
            return export_mod.DEFAULT_DPI

    def _format(self) -> str:
        """The export format key, whatever language the list is shown in."""
        return self.cmb_format.currentData() or "PNG (raster)"

    def _sync(self, *_):
        fmt = self._format()
        vector = export_mod.is_vector(fmt)
        self.cmb_dpi.setEnabled(not vector)
        self.spn_w.setEnabled(self.chk_override.isChecked())
        self.spn_h.setEnabled(self.chk_override.isChecked())
        path = self.txt_path.text().strip()
        if path:
            self.txt_path.setText(export_mod.final_path(path, fmt))
        if vector:
            self.lbl_result.setText(
                tr("Vectoriel : texte éditable (Illustrator / Inkscape), "
                "redimensionnable sans perte."))
        else:
            dpi = self._dpi()
            px_w = int(self.spn_w.value() * MM * dpi)
            px_h = int(self.spn_h.value() * MM * dpi)
            note = "" if dpi >= 300 else \
                "  " + tr("(300 dpi minimum recommandé)")
            self.lbl_result.setText(tr("Image finale : {w} x {h} px à {dpi} dpi").format(
                w=px_w, h=px_h, dpi=dpi) + note)

    def _browse(self):
        fmt = self.cmb_format.currentText()       # shown in the file filter
        ext = export_mod.FORMATS[self._format()][0]
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Exporter la figure"), self.txt_path.text(),
            f"{fmt} (*{ext})")
        if path:
            self._asked = path         # the system asked about this file
            self.txt_path.setText(path)
            self._sync()

    def _validate(self):
        path = self.txt_path.text().strip()
        if not path:
            QMessageBox.warning(self, tr("Plotea"), tr("Choisissez un fichier."))
            return
        path = export_mod.final_path(path, self._format())
        self.txt_path.setText(path)
        if path != self._asked and not may_replace(self, path):
            return
        self.accept()

    def options(self) -> export_mod.ExportOptions:
        return export_mod.ExportOptions(
            path=self.txt_path.text().strip(),
            fmt=self._format(),
            dpi=self._dpi(),
            transparent=self.chk_transparent.isChecked(),
            tight=self.chk_tight.isChecked(),
            width_mm=self.spn_w.value() if self.chk_override.isChecked()
            else None,
            height_mm=self.spn_h.value() if self.chk_override.isChecked()
            else None,
        )


class AboutDialog(QDialog):
    def __init__(self, version: str, parent=None):
        super().__init__(parent)
        from ..resources import logo_pixmap
        self.setWindowTitle(tr("À propos de Plotea"))
        self.setFixedWidth(430)
        badge = QLabel()
        badge.setPixmap(logo_pixmap(64))
        title = QLabel(tr("Plotea"))
        title.setStyleSheet("font-size: 24px; font-weight: 700;")
        body = QLabel(
            tr("Version {version}\n\n"
               "Figures de qualité publication, libres et gratuites.\n"
               "Alternative ouverte à GraphPad Prism.\n\n"
               "Thématiques Nature, Science, Cell, PNAS.\n"
               "Export SVG / PDF / EPS vectoriels et PNG / TIFF jusqu'à "
               "1200 dpi.\n"
               "Tests statistiques intégrés et ajustements non linéaires."
               "\n\n"
               "Construit avec PyQt6, matplotlib, pandas, SciPy.\n"
               "Licence MIT.").format(version=version))
        body.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(tr("Fermer"))
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.addWidget(badge)
        lay.addWidget(title)
        lay.addWidget(body)
        lay.addWidget(buttons, 0, Qt.AlignmentFlag.AlignRight)


class TransformDialog(QDialog):
    """Derive a new table from an existing one, with a live preview."""

    def __init__(self, dataset, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        self.setWindowTitle(tr("Transformer les données"))
        self.resize(780, 600)
        self.result_df = None
        self.result_name = ""

        self.cmb_transform = QComboBox()
        for transform in transforms.TRANSFORMS.values():
            self.cmb_transform.addItem(tr(transform.label), transform.key)
        self.lbl_about = QLabel()
        self.lbl_about.setWordWrap(True)
        self.lbl_about.setProperty("hint", True)

        self.lst_cols = CheckList()
        self.lst_cols.set_items(dataset.numeric_columns(),
                                dataset.numeric_columns()[:1])

        self.cmb_group = QComboBox()
        self.cmb_group.addItem("")
        self.cmb_group.addItems(dataset.columns)
        self.cmb_control = QComboBox()
        self.cmb_reference = QComboBox()
        self.cmb_reference.addItem("")
        self.cmb_reference.addItems(dataset.numeric_columns())
        self.txt_name = QLineEdit()

        form = QFormLayout()
        form.addRow(tr("Transformation"), self.cmb_transform)
        form.addRow("", self.lbl_about)
        form.addRow(tr("Colonnes"), self.lst_cols)
        self.row_group = form.addRow(tr("Grouper par"), self.cmb_group)
        form.addRow(tr("Contrôle"), self.cmb_control)
        form.addRow(tr("Colonne de référence"), self.cmb_reference)
        form.addRow(tr("Nom de la table"), self.txt_name)

        self.preview = QTableWidget()
        self.preview.setAlternatingRowColors(True)
        self.preview.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("hint", True)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            tr("Créer la table"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("Annuler"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel(tr("Aperçu")))
        lay.addWidget(self.preview, 1)
        lay.addWidget(self.info)
        lay.addWidget(buttons)

        self.cmb_transform.currentTextChanged.connect(self._on_transform)
        self.cmb_group.currentTextChanged.connect(self._fill_controls)
        for widget in (self.cmb_control, self.cmb_reference):
            widget.currentIndexChanged.connect(self.refresh)
        self.lst_cols.changed.connect(self.refresh)
        self._on_transform(self.cmb_transform.currentText())

    # ------------------------------------------------------------------
    def current_key(self) -> str:
        return self.cmb_transform.currentData() or ""

    def _on_transform(self, label: str):
        transform = transforms.by_label(self.current_key())
        if transform is None:
            return
        self.lbl_about.setText(tr(transform.description))
        needs = transform.needs
        self._set_visible(self.cmb_group, transforms.NEEDS_GROUP in needs)
        self._set_visible(self.cmb_control, transforms.NEEDS_CONTROL in needs)
        self._set_visible(self.cmb_reference,
                          transforms.NEEDS_REFERENCE in needs)
        base = self.dataset.name.split(" [")[0]
        self.txt_name.setText(f"{base} [{transform.suffix or transform.key}]")
        self._fill_controls()

    def _set_visible(self, widget, visible: bool):
        widget.setVisible(visible)
        label = self.layout().itemAt(0).labelForField(widget)
        if label is not None:
            label.setVisible(visible)

    def _fill_controls(self, *_):
        group = self.cmb_group.currentText()
        self.cmb_control.blockSignals(True)
        self.cmb_control.clear()
        if group and group in self.dataset.df.columns:
            values = [str(v) for v in
                      self.dataset.df[group].dropna().unique()]
            self.cmb_control.addItems(values)
        self.cmb_control.blockSignals(False)
        self.refresh()

    def params(self) -> transforms.Params:
        """Only feed a transform the arguments it declares needing.

        Driven by the transform itself, never by widget visibility: a dialog
        that has not been shown yet reports everything as hidden.
        """
        transform = transforms.by_label(self.current_key())
        needs = transform.needs if transform else set()

        def take(widget, key):
            return widget.currentText() if key in needs else ""

        return transforms.Params(
            columns=self.lst_cols.checked_items(),
            group=take(self.cmb_group, transforms.NEEDS_GROUP),
            control=take(self.cmb_control, transforms.NEEDS_CONTROL),
            reference=take(self.cmb_reference, transforms.NEEDS_REFERENCE))

    def refresh(self, *_):
        frame, message = transforms.apply(self.current_key(),
                                          self.dataset.df, self.params())
        self.result_df = frame
        head = frame.head(40)
        self.preview.setRowCount(len(head))
        self.preview.setColumnCount(len(head.columns))
        self.preview.setHorizontalHeaderLabels([str(c) for c in head.columns])
        for r in range(len(head)):
            for c in range(len(head.columns)):
                value = head.iat[r, c]
                text = "" if pd.isna(value) else (
                    f"{value:g}" if isinstance(value, float) else str(value))
                self.preview.setItem(r, c, QTableWidgetItem(text))
        self.info.setText(message or
                          tr("{rows} lignes x {cols} colonnes").format(
                              rows=len(frame), cols=len(frame.columns)))

    def accept(self):
        self.refresh()
        if not self.lst_cols.checked_items():
            QMessageBox.warning(self, tr("Plotea"),
                                tr("Choisissez au moins une colonne à "
                                "transformer."))
            return
        if self.result_df is None or self.result_df.empty:
            QMessageBox.warning(self, tr("Plotea"), tr("La transformation ne produit "
                                                "aucune donnée."))
            return
        self.result_name = self.txt_name.text().strip() or "Table transformee"
        super().accept()


class LogDialog(QDialog):
    """Show what the renderer swallowed, with its traceback."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from ..core import diagnostics
        self.diagnostics = diagnostics
        self.setWindowTitle(tr("Journal des erreurs"))
        self.resize(760, 520)

        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setStyleSheet("font-family: Consolas, monospace;")

        self.info = QLabel()
        self.info.setProperty("hint", True)
        self.info.setWordWrap(True)

        copy = QPushButton(tr("Copier"))
        copy.clicked.connect(self._copy)
        clear = QPushButton(tr("Vider"))
        clear.clicked.connect(self._clear)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(tr("Fermer"))
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        buttons.addButton(copy, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(clear, QDialogButtonBox.ButtonRole.ResetRole)
        if hasattr(parent, "report_problem"):
            self.btn_report = QPushButton(tr("Signaler un problème..."))
            self.btn_report.clicked.connect(self._report)
            buttons.addButton(self.btn_report,
                              QDialogButtonBox.ButtonRole.ActionRole)

        lay = QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.info)
        lay.addWidget(buttons)
        self.refresh()

    def refresh(self):
        log = self.diagnostics.LOG
        self.view.setPlainText(log.text())
        where = tr(" - fichier : {path}").format(path=log.path) if log.path else ""
        self.info.setText(tr("{count} événement(s)").format(count=len(log)) + where)

    def _report(self):
        self.accept()
        self.parent().report_problem()

    def _copy(self):
        QApplication.clipboard().setText(self.diagnostics.LOG.text())

    def _clear(self):
        self.diagnostics.LOG.clear()
        self.refresh()


class AnalysisReportDialog(QDialog):
    """What goes into an analysis report, before choosing where it goes."""

    def __init__(self, name: str, count: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Rapport d'analyse"))
        self.setMinimumWidth(460)
        intro = QLabel(tr(
            "Un document avec la figure, les réglages, tous les résultats, "
            "le paragraphe Méthodes en français et en anglais, les versions "
            "des logiciels et l'empreinte des données : pour le cahier de "
            "laboratoire, un coauteur ou un relecteur."))
        intro.setWordWrap(True)

        self.cmb_scope = QComboBox()
        self.cmb_scope.addItem(tr("« {name} » seulement").format(name=name),
                               "current")
        if count > 1:
            self.cmb_scope.addItem(tr(
                "Tout le projet ({count} figures)").format(count=count),
                "all")
        self.chk_data = QCheckBox(tr("Inclure les données"))
        self.chk_data.setChecked(True)
        note = QLabel(tr(
            "Sans elles, leur empreinte reste : elle permet de vérifier plus "
            "tard qu'il s'agit bien des mêmes. À décocher si le rapport sort "
            "du laboratoire et que les données sont confidentielles."))
        note.setWordWrap(True)
        note.setProperty("hint", True)
        self.chk_open = QCheckBox(tr("Ouvrir le rapport ensuite"))
        self.chk_open.setChecked(True)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("Annuler"))
        self.btn_ok = QPushButton(tr("Enregistrer le rapport..."))
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.addButton(self.btn_ok, QDialogButtonBox.ButtonRole.AcceptRole)

        form = QFormLayout()
        form.addRow(tr("Contenu"), self.cmb_scope)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        for widget in (intro, form, self.chk_data, note, self.chk_open,
                       buttons):
            (lay.addLayout if widget is form else lay.addWidget)(widget)


class ReportDialog(QDialog):
    """A problem report, read and corrected before it goes anywhere.

    The page it opens is public: everything that will be on it is on screen
    first, and can be changed. Plotea itself sends nothing.
    """

    def __init__(self, spec=None, shape=None, parent=None):
        super().__init__(parent)
        self.spec, self.shape = spec, shape
        self.setWindowTitle(tr("Signaler un problème"))
        self.resize(680, 600)

        intro = QLabel(tr(
            "Ce rapport ouvre un ticket <b>public</b> sur GitHub, où un "
            "compte gratuit est nécessaire. Vos données n'y figurent pas, et "
            "Plotea masque les noms de fichiers, de groupes et de colonnes "
            "qu'il reconnaît. Relisez-le et corrigez-le : rien n'est publié "
            "avant que vous ne validiez le ticket sur GitHub."))
        intro.setWordWrap(True)

        self.what = QPlainTextEdit()
        self.what.setPlaceholderText(tr(
            "Ce que vous avez vu, et ce que vous attendiez à la place."))
        self.what.setMaximumHeight(130)
        self.what.setTabChangesFocus(True)

        self.chk_plot = QCheckBox(tr(
            "Décrire le graphique à l'écran (réglages, sans aucun nom)"))
        self.chk_plot.setChecked(spec is not None)
        self.chk_plot.setEnabled(spec is not None)
        self.chk_errors = QCheckBox(tr("Joindre les dernières erreurs"))
        found = bool(report.errors())
        self.chk_errors.setChecked(found)
        self.chk_errors.setEnabled(found)
        for box in (self.chk_plot, self.chk_errors):
            box.toggled.connect(self.refresh)

        self.details = QPlainTextEdit()
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.details.setStyleSheet(
            "font-family: Consolas, Menlo, monospace;")

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("hint", True)
        self.info.hide()

        self.btn_open = QPushButton(tr("Ouvrir GitHub"))
        self.btn_open.setDefault(True)
        self.btn_open.clicked.connect(self._open)
        self.btn_copy = QPushButton(tr("Copier le rapport"))
        self.btn_copy.setToolTip(tr(
            "Pour l'envoyer autrement, par exemple sans compte GitHub"))
        self.btn_copy.clicked.connect(self._copy)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(
            tr("Fermer"))
        buttons.rejected.connect(self.reject)
        buttons.addButton(self.btn_copy,
                          QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self.btn_open,
                          QDialogButtonBox.ButtonRole.ActionRole)

        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(QLabel(tr("Ce qui s'est passé")))
        lay.addWidget(self.what)
        lay.addWidget(self.chk_plot)
        lay.addWidget(self.chk_errors)
        lay.addWidget(QLabel(tr("Ce que Plotea ajoute (modifiable)")))
        lay.addWidget(self.details, 1)
        lay.addWidget(self.info)
        lay.addWidget(buttons)
        self.refresh()

    def refresh(self):
        self.details.setPlainText(report.technical(
            self.spec if self.chk_plot.isChecked() else None, self.shape,
            self.chk_errors.isChecked()))

    def _say(self, message: str):
        self.info.setText(message)
        self.info.show()

    def _copy(self):
        QApplication.clipboard().setText(report.text(
            self.what.toPlainText(), self.details.toPlainText()))
        self._say(tr("Rapport copié."))

    def _open(self):
        address, rest = report.link(self.what.toPlainText(),
                                    self.details.toPlainText())
        if rest:
            QApplication.clipboard().setText(rest)
        # already encoded: parsed as such, or "%2B" would come back a "+"
        url = QUrl.fromEncoded(address.encode("ascii"))
        if not QDesktopServices.openUrl(url):
            self._copy()
            self._say(tr("Le navigateur ne s'ouvre pas. Le rapport est "
                         "copié : collez-le dans un ticket sur {url}").format(
                             url=report.NEW_ISSUE))
        elif rest:
            self._say(tr("Le rapport est trop long pour le lien : la suite "
                         "est copiée. Dans GitHub, collez-la là où c'est "
                         "indiqué."))
        else:
            self._say(tr("Le ticket est prêt dans votre navigateur : "
                         "complétez-le, puis validez-le."))


class VersionsDialog(QDialog):
    """The earlier versions of a project, to open one of them.

    Opening a version changes no file: it becomes the project on screen,
    still belonging to its file, and saving it puts it back - the state it
    replaces being set aside in turn, so nothing is ever lost by trying.
    """

    def __init__(self, entries: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Versions précédentes"))
        self.resize(720, 420)
        self.entries = list(entries)
        self.chosen = None

        info = QLabel(tr(
            "Chaque enregistrement conserve la version qu'il remplace : les "
            "20 dernières, puis une par jour pendant 30 jours. Ouvrir une "
            "version ne modifie aucun fichier ; l'enregistrer remplace le "
            "fichier, dont l'état actuel est conservé à son tour.")
            if self.entries else tr(
            "Aucune version antérieure pour ce projet : elles apparaissent à "
            "partir du deuxième enregistrement."))
        info.setWordWrap(True)
        info.setProperty("hint", True)

        self.table = QTableWidget(len(self.entries), 5)
        self.table.setHorizontalHeaderLabels(
            [tr("Enregistré le"), tr("Fichier"), tr("Tables"),
             tr("Graphiques"), tr("Taille")])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        for row, entry in enumerate(self.entries):
            cells = [entry["saved"].strftime(tr("%d/%m/%Y %H:%M:%S")),
                     os.path.basename(entry.get("origin", "")),
                     str(entry.get("tables", "")), str(entry.get("plots", "")),
                     tr("{size} Ko").format(
                         size=max(1, round(entry.get("size", 0) / 1024)))]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        if self.entries:
            self.table.selectRow(0)
        self.table.doubleClicked.connect(lambda *_: self._open())

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(
            tr("Fermer"))
        buttons.rejected.connect(self.reject)
        self.btn_open = QPushButton(tr("Ouvrir cette version"))
        buttons.addButton(self.btn_open,
                          QDialogButtonBox.ButtonRole.ActionRole)
        self.btn_open.clicked.connect(self._open)
        self.btn_open.setEnabled(bool(self.entries))

        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(self.table, 1)
        lay.addWidget(buttons)

    def _open(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        self.chosen = self.entries[rows[0].row()]
        self.accept()
