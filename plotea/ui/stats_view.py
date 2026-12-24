"""Bottom dock: descriptive statistics, pairwise tests and fit reports."""
from __future__ import annotations

import html

import pandas as pd
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..core import results, safefile
from ..core.methods import methods_text
from ..i18n import tr
from .widgets import may_replace


def _table() -> QTableWidget:
    t = QTableWidget()
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(24)
    t.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(False)
    return t


#: Rows put on screen: a screen of twenty thousand genes would take seconds
#: to fill at every touch. The rest is copied and exported all the same.
MAX_SHOWN = 1000


def _fill(table: QTableWidget, rows: list[dict], highlight: str = ""):
    table.clear()
    if not rows:
        table.setRowCount(0)
        table.setColumnCount(0)
        return
    cols = list(rows[0])
    rows = rows[:MAX_SHOWN]
    table.setColumnCount(len(cols))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels([tr(c) for c in cols])
    for r, data in enumerate(rows):
        for c, key in enumerate(cols):
            value = data.get(key)
            item = QTableWidgetItem(results.cell(value, key))
            if isinstance(value, (int, float)):
                item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter))
            if highlight and key == highlight and isinstance(value, float):
                if value < 0.05:
                    item.setForeground(QColor("#17885C"))
                    f = QFont()
                    f.setBold(True)
                    item.setFont(f)
                else:
                    item.setForeground(QColor("#8A929C"))
            table.setItem(r, c, item)


class _AdviceArea(QScrollArea):
    """The explanation above the comparisons, scrolling when space is short.

    A word-wrapped label alone would demand, as its minimum, its height at
    the narrowest width it can imagine - several hundred pixels - and the
    Analyses dock could no longer be made smaller than that. Here it asks
    for its full height at the width it actually has, and gives way, with a
    scroll bar, when the dock is made low: the dock's minimum is the one it
    had before the explanation existed.
    """

    def __init__(self, label: QLabel):
        super().__init__()
        self.label = label
        self.setWidget(label)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Preferred)
        self.viewport().setAutoFillBackground(False)
        label.setAutoFillBackground(False)

    def sizeHint(self) -> QSize:
        width = max(self.viewport().width(), 200)
        return QSize(width, self.label.heightForWidth(width))

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()      # the wrapped height follows the width


class StatsPanel(QWidget):
    """Three tabs: descriptive stats, tests, fits."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tabs = QTabWidget()
        self.desc = _table()
        self.tests = _table()
        self.fits = QPlainTextEdit()
        self.fits.setReadOnly(True)
        self.fits.setFont(QFont("Consolas" if hasattr(QFont, "Monospace")
                                else "monospace", 10))
        self.anova = _table()
        self.estimates = _table()
        self.outliers = _table()
        self.effects = _table()
        self.assay = _table()
        self.areas = _table()
        self.roc = _table()
        self.correlation = _table()
        self.multiple = _table()
        self.parts = _table()
        self.cox = _table()
        self.tabs.addTab(self.desc, tr("Descriptives"))
        self.tabs.addTab(self._build_tests(), tr("Comparaisons"))
        self.tabs.addTab(self.anova, tr("ANOVA 2 facteurs"))
        self.tabs.addTab(self.estimates, tr("Moyennes du modèle"))
        self.tabs.addTab(self.fits, tr("Ajustements"))
        self.tabs.addTab(self.assay, tr("Dosage"))
        self.tabs.addTab(self.areas, tr("Aires"))
        self.tabs.addTab(self.roc, tr("ROC"))
        self.tabs.addTab(self.correlation, tr("Corrélation"))
        self.tabs.addTab(self.multiple, tr("Tests multiples"))
        self.tabs.addTab(self.parts, tr("Parties"))
        self.tabs.addTab(self.cox, tr("Cox"))
        self.tabs.addTab(self.outliers, tr("Aberrantes"))
        self.tabs.addTab(self.effects, tr("Effets"))
        self.tabs.addTab(self._build_methods(), tr("Méthodes"))

        self.header = QLabel(tr("Aucune analyse"))
        self.header.setProperty("hint", True)
        # The summary is long and the buttons are not: let the text give way
        # first, instead of cutting "Exporter CSV" in half.
        self.header.setSizePolicy(QSizePolicy.Policy.Ignored,
                                  QSizePolicy.Policy.Preferred)
        btn_copy = QPushButton(tr("Copier"))
        btn_copy.setProperty("flat", True)
        btn_copy.clicked.connect(self.copy_current)
        btn_csv = QPushButton(tr("Exporter CSV"))
        btn_csv.setProperty("flat", True)
        btn_csv.clicked.connect(self.export_csv)
        for button in (btn_copy, btn_csv):
            button.setSizePolicy(QSizePolicy.Policy.Fixed,
                                 QSizePolicy.Policy.Fixed)

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 0)
        bar.addWidget(self.header, 1)
        bar.addWidget(btn_copy)
        bar.addWidget(btn_csv)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addLayout(bar)
        lay.addWidget(self.tabs)
        self._desc_rows: list[dict] = []
        self._test_rows: list[dict] = []
        self._anova_rows: list[dict] = []
        self._estimate_rows: list[dict] = []
        self._outlier_rows: list[dict] = []
        self._effect_rows: list[dict] = []
        self._assay_rows: list[dict] = []
        self._area_rows: list[dict] = []
        self._roc_rows: list[dict] = []
        self._correlation_rows: list[dict] = []
        self._multiple_rows: list[dict] = []
        self._part_rows: list[dict] = []
        self._cox_rows: list[dict] = []
        self._info, self._spec = None, None
        self.tabs.setTabVisible(2, False)
        self.tabs.setTabVisible(self.tabs.indexOf(self.effects), False)
        self.tabs.setTabVisible(self.tabs.indexOf(self.assay), False)
        self.tabs.setTabVisible(self.tabs.indexOf(self.areas), False)
        for table in (self.roc, self.correlation, self.multiple,
                      self.estimates, self.parts, self.cox):
            self.tabs.setTabVisible(self.tabs.indexOf(table), False)

    # ------------------------------------------------------------------
    def _build_tests(self) -> QWidget:
        """The comparisons, under the account of why this test was run."""
        page = QWidget()
        self.tests_page = page
        self.advice = QLabel()
        self.advice.setWordWrap(True)
        self.advice.setTextFormat(Qt.TextFormat.RichText)
        self.advice.setContentsMargins(8, 4, 8, 4)
        self.advice.setVisible(False)
        # in a scrolling strip that asks for no height of its own: the dock
        # stays as free to shrink and grow as before the explanation existed
        self.advice_area = _AdviceArea(self.advice)
        self.advice_area.setVisible(False)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.advice_area)
        lay.addWidget(self.tests, 1)
        return page

    def _show_advice(self, info):
        """The recommended test, why, and what can still be looked at."""
        advice = getattr(info, "recommendation", None) or {}
        if not advice:
            self.advice.setVisible(False)
            self.advice_area.setVisible(False)
            self.advice.clear()
            return
        note = results.diagnostics(info)
        last = f"<i>{html.escape(advice['footer'])}</i>"
        parts = [f"<b>{html.escape(advice['title'])}</b>",
                 html.escape(advice["body"]),
                 f"{html.escape(note)} {last}" if note else last]
        self.advice.setText("<br>".join(parts))
        self.advice.setVisible(True)
        self.advice_area.setVisible(True)
        self.advice_area.updateGeometry()

    def _build_methods(self) -> QWidget:
        """The Methods paragraph, in the language the article is written in,
        which need not be the interface's."""
        page = QWidget()
        self.methods_page = page
        self.cmb_methods_language = QComboBox()
        for code, name in i18n.LANGUAGES.items():
            self.cmb_methods_language.addItem(name, code)
        self.cmb_methods_language.setCurrentIndex(
            max(self.cmb_methods_language.findData(i18n.language()), 0))
        self.cmb_methods_language.currentIndexChanged.connect(
            lambda *_: self._refresh_methods())
        self.methods = QPlainTextEdit()
        self.methods.setReadOnly(True)
        row = QHBoxLayout()
        row.setContentsMargins(8, 4, 8, 0)
        row.addWidget(QLabel(tr("Langue du paragraphe")))
        row.addWidget(self.cmb_methods_language)
        row.addStretch(1)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.methods)
        return page

    def _refresh_methods(self):
        if self._spec is None or self._info is None:
            self.methods.setPlainText(tr(
                "Le paragraphe Méthodes décrit un graphique : sélectionnez-en "
                "un plutôt qu'une figure composite."))
            return
        language = self.cmb_methods_language.currentData() or "en"
        self.methods.setPlainText(methods_text(self._spec, self._info,
                                               language))

    def forget_plot(self):
        """A composite figure is on screen: no single plot to describe, and
        the last one's paragraph must not pass for this figure's."""
        self._info, self._spec = None, None
        self._refresh_methods()

    def update_from(self, info, spec=None):
        """Refresh every tab from a RenderInfo (and the spec it drew)."""
        self._info, self._spec = info, spec
        self._refresh_methods()
        self._desc_rows = list(info.descriptives)
        _fill(self.desc, self._desc_rows)

        rows = results.comparisons(info)
        self._test_rows = rows
        _fill(self.tests, rows, highlight="p ajusté")
        self._show_advice(info)

        _fill(self.anova, info.anova, highlight="p")
        self._anova_rows = list(info.anova)
        anova_tab = self.tabs.indexOf(self.anova)
        self.tabs.setTabVisible(anova_tab, bool(info.anova))
        self.tabs.setTabText(anova_tab, tr(info.anova_title or "ANOVA"))
        self._estimate_rows = list(info.estimates)
        _fill(self.estimates, self._estimate_rows)
        self.tabs.setTabVisible(self.tabs.indexOf(self.estimates),
                                bool(self._estimate_rows))
        _fill(self.outliers, info.outliers, highlight="p")
        self._outlier_rows = list(info.outliers)
        self.tabs.setTabVisible(self.tabs.indexOf(self.outliers),
                                bool(info.outliers))
        effects = results.effects(info)
        _fill(self.effects, effects)
        self._effect_rows = effects
        self.tabs.setTabVisible(self.tabs.indexOf(self.effects),
                                bool(effects))
        self._assay_rows = list(getattr(info, "interpolations", []) or [])
        _fill(self.assay, self._assay_rows)
        self.tabs.setTabVisible(self.tabs.indexOf(self.assay),
                                bool(self._assay_rows))
        self._area_rows = list(getattr(info, "aucs", []) or [])
        _fill(self.areas, self._area_rows)
        self.tabs.setTabVisible(self.tabs.indexOf(self.areas),
                                bool(self._area_rows))
        self._roc_rows = list(getattr(info, "rocs", []) or [])
        _fill(self.roc, self._roc_rows, highlight="p (AUC = 0,5)")
        self.tabs.setTabVisible(self.tabs.indexOf(self.roc),
                                bool(self._roc_rows))
        self._correlation_rows = list(info.correlations)
        _fill(self.correlation, self._correlation_rows, highlight="p")
        self.tabs.setTabVisible(self.tabs.indexOf(self.correlation),
                                bool(self._correlation_rows))
        self._part_rows = list(info.parts)
        _fill(self.parts, self._part_rows)
        self.tabs.setTabVisible(self.tabs.indexOf(self.parts),
                                bool(self._part_rows))
        self._cox_rows = results.cox_rows(info)
        _fill(self.cox, self._cox_rows, highlight="p")
        self.tabs.setTabVisible(self.tabs.indexOf(self.cox),
                                bool(self._cox_rows))
        self._multiple_rows = list(info.multiple)
        _fill(self.multiple, self._multiple_rows, highlight="p ajusté")
        self.tabs.setTabVisible(self.tabs.indexOf(self.multiple),
                                bool(self._multiple_rows))

        head = results.headline(info, spec)
        if len(self._multiple_rows) > MAX_SHOWN:
            head.append(tr("{shown} lignes affichées sur {count} : « Copier » "
                           "et « Exporter CSV » les donnent toutes").format(
                               shown=MAX_SHOWN,
                               count=len(self._multiple_rows)))
        self.header.setText("   |   ".join(head) if head
                            else tr("Aucune analyse à afficher"))

        if info.fits:
            self.fits.setPlainText("\n\n".join(results.fit_blocks(info)))
        else:
            self.fits.setPlainText(tr("Aucun ajustement actif."))

        if info.warnings:
            self.header.setText(self.header.text() + "   |   "
                                + " ; ".join(info.warnings))
        # one line, cut where the panel ends: the rest is under the pointer
        self.header.setToolTip(self.header.text().replace("   |   ", "\n"))

    # ------------------------------------------------------------------
    def _current_rows(self) -> list[dict]:
        """Rows of the tab on screen, found by widget: tabs get inserted."""
        return {id(self.desc): self._desc_rows,
                id(self.tests_page): self._test_rows,
                id(self.anova): self._anova_rows,
                id(self.estimates): self._estimate_rows,
                id(self.outliers): self._outlier_rows,
                id(self.effects): self._effect_rows,
                id(self.assay): self._assay_rows,
                id(self.areas): self._area_rows,
                id(self.roc): self._roc_rows,
                id(self.correlation): self._correlation_rows,
                id(self.multiple): self._multiple_rows,
                id(self.parts): self._part_rows,
                id(self.cox): self._cox_rows}.get(
                    id(self.tabs.currentWidget()), [])

    def copy_current(self):
        if self.tabs.currentWidget() is self.fits:
            QApplication.clipboard().setText(self.fits.toPlainText())
            return
        if self.tabs.currentWidget() is self.methods_page:
            QApplication.clipboard().setText(self.methods.toPlainText())
            return
        rows = self._current_rows()
        if rows:
            QApplication.clipboard().setText(
                pd.DataFrame(results.display_rows(rows)).to_csv(sep="\t", index=False))

    def export_csv(self):
        rows = self._current_rows()
        if not rows:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Exporter les statistiques"), "statistiques.csv",
            tr("CSV (*.csv)"))
        if path and not path.lower().endswith(".csv"):
            path += ".csv"
            if not may_replace(self, path):
                return
        if path:
            safefile.write_text(path, pd.DataFrame(
                results.display_rows(rows)).to_csv(
                    index=False, lineterminator="\n"))
