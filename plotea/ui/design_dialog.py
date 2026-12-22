"""Which analysis for this experiment: a few questions, and the answer
as they are filled in. The advice itself is in core/design.py."""
from __future__ import annotations

import html

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core import design
from ..i18n import tr
from .widgets import CheckList, hint, section_label


class DesignDialog(QDialog):
    """Asks what was done; `plan` holds the analysis it calls for."""

    def __init__(self, dataset, spec=None, parent=None):
        super().__init__(parent)
        self.df = dataset.df
        self.kind = spec.plot_type if spec is not None else ""
        self.in_place = spec is not None
        self.plan = design.Plan()
        #: factors whose "same subjects?" was answered by hand, not read
        self._said: set[str] = set()
        self._loading = True
        self.setWindowTitle(tr("Quelle analyse choisir ?"))
        self.resize(900, 600)

        columns = [str(c) for c in dataset.columns]
        first = design.suggest(self.df, spec)

        self.cmb_shape = QComboBox()
        self.cmb_shape.addItem(tr("Une ligne par mesure"), False)
        self.cmb_shape.addItem(tr("Une colonne par condition"), True)
        self.cmb_value = self._columns(columns)
        self.lst_columns = CheckList()
        self.lst_columns.setMaximumHeight(110)
        self.lst_columns.set_items(dataset.numeric_columns(), first.columns)
        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText(tr("Condition"))
        self.cmb_a = self._columns(columns)
        self.cmb_b = self._columns(columns, tr("(aucun)"))
        self.cmb_subject = self._columns(columns, tr("(aucune)"))
        self.cmb_same = {}
        self.lbl_same = {}
        for key in "ab":
            combo = QComboBox()
            combo.addItem(tr("À préciser"), None)
            combo.addItem(tr("Des sujets différents"), False)
            combo.addItem(tr("Les mêmes sujets"), True)
            combo.activated.connect(lambda _=0, k=key: self._said.add(k))
            self.cmb_same[key], self.lbl_same[key] = combo, QLabel()
        self.cmb_scale = QComboBox()
        self.cmb_scale.addItem(tr("Une quantité (volume, durée, taux...)"),
                               False)
        self.cmb_scale.addItem(tr("Un score ou un rang"), True)
        self.cmb_compare = QComboBox()
        self.lbl_compare = QLabel(tr("Comparer"))

        form = QFormLayout()
        self.form = form
        form.addRow(section_label(tr("Vos données")))
        form.addRow(tr("Disposition"), self.cmb_shape)
        form.addRow(tr("Mesure"), self.cmb_value)
        form.addRow(tr("Conditions"), self.lst_columns)
        form.addRow(tr("Ces colonnes sont des"), self.txt_name)
        form.addRow(tr("Facteur"), self.cmb_a)
        form.addRow(tr("Second facteur"), self.cmb_b)
        form.addRow(tr("Sujets"), self.cmb_subject)
        form.addRow(section_label(tr("Votre expérience")))
        for key in "ab":
            form.addRow(self.lbl_same[key], self.cmb_same[key])
        form.addRow(tr("Nature de la mesure"), self.cmb_scale)
        form.addRow(self.lbl_compare, self.cmb_compare)
        form.addRow(hint(tr(
            "Un sujet est ce qui a reçu le traitement ou a été suivi : un "
            "animal, un patient, une culture indépendante. Des puits ou des "
            "coupes du même sujet n'en font pas plusieurs.")))
        form.addRow(hint(tr(
            "Trois facteurs ou plus : analysez-en deux à la fois, en fixant "
            "le niveau des autres.")))
        questions = QWidget()
        questions.setLayout(form)
        questions.setFixedWidth(430)

        self.lbl_title = QLabel()
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet("font-size: 17px; font-weight: 600;")
        self.lbl_answer = QLabel()
        self.lbl_answer.setWordWrap(True)
        self.lbl_answer.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_answer.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.lbl_answer.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(self.lbl_answer)
        answer = QVBoxLayout()
        answer.addWidget(section_label(tr("Analyse conseillée")))
        answer.addWidget(self.lbl_title)
        answer.addWidget(area, 1)

        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(questions, 0, Qt.AlignmentFlag.AlignTop)
        body.addLayout(answer, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("Annuler"))
        buttons.rejected.connect(self.reject)
        self.btn_ok = QPushButton()
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.accept)
        buttons.addButton(self.btn_ok, QDialogButtonBox.ButtonRole.AcceptRole)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(buttons)

        self._pick(self.cmb_shape, first.wide)
        for combo, name in ((self.cmb_value, first.value),
                            (self.cmb_a, first.factor_a),
                            (self.cmb_b, first.factor_b),
                            (self.cmb_subject, first.subject)):
            self._pick(combo, name)
        for combo in (self.cmb_shape, self.cmb_a, self.cmb_b,
                      self.cmb_subject):
            combo.currentIndexChanged.connect(self._reread)
        for combo in (self.cmb_value, self.cmb_scale, self.cmb_compare,
                      *self.cmb_same.values()):
            combo.currentIndexChanged.connect(self.refresh)
        self.lst_columns.changed.connect(self.refresh)
        self.txt_name.textChanged.connect(self.refresh)
        self._loading = False
        self._reread()

    # ------------------------------------------------------------------
    @staticmethod
    def _columns(columns, none: str = "") -> QComboBox:
        combo = QComboBox()
        combo.addItem(none or tr("À choisir"), "")
        for name in columns:
            combo.addItem(name, name)
        return combo

    @staticmethod
    def _pick(combo: QComboBox, value):
        combo.setCurrentIndex(max(combo.findData(value), 0))

    def _show(self, widget, visible: bool):
        self.form.setRowVisible(widget, visible)

    def _reread(self, *_):
        """Another column: read again who is measured where, unless said."""
        if self._loading:
            return
        a, b = self.cmb_a.currentData(), self.cmb_b.currentData()
        subject = self.cmb_subject.currentData()
        if self.cmb_shape.currentData():
            alone = not subject or not self.df[subject].dropna().astype(
                str).duplicated().any()
            same = (True if subject and alone else None,
                    False if alone else design.shared(self.df, b, subject))
        else:
            same = design.guess_same(self.df, a, b, subject)
        self._loading = True
        for key, value in zip("ab", same):
            if key not in self._said:
                self._pick(self.cmb_same[key], value)
        self._loading = False
        self.refresh()

    def answers(self) -> design.Answers:
        wide = bool(self.cmb_shape.currentData())
        chosen = self.cmb_compare.currentData() or ("", "")
        two = bool(self.cmb_b.currentData())
        return design.Answers(
            wide=wide, value=self.cmb_value.currentData(),
            columns=self.lst_columns.checked_items(),
            columns_name=self.txt_name.text().strip(),
            factor_a="" if wide else self.cmb_a.currentData(),
            factor_b=self.cmb_b.currentData(),
            subject=self.cmb_subject.currentData(),
            same_a=self.cmb_same["a"].currentData(),
            same_b=self.cmb_same["b"].currentData() if two else None,
            scores=bool(self.cmb_scale.currentData()),
            control=chosen[1] if chosen[0] == "control" and not two else "",
            within=chosen[1] if chosen[0] == "within" and two else "")

    def _fill_compare(self, ask: design.Answers, names: dict):
        """What can be compared: pairs or a control, or one factor within
        the other."""
        kept = self.cmb_compare.currentData()
        choices = []
        if ask.factor_b:
            text = tr("« {other} » dans chaque « {first} »")
            choices = [(tr("Au choix de Plotea"), ("", "")),
                       (text.format(other=names["b"], first=names["a"]),
                        ("within", "a")),
                       (text.format(other=names["a"], first=names["b"]),
                        ("within", "b"))]
        else:
            choices = [(tr("Toutes les paires"), ("", ""))]
            levels = ask.columns if ask.wide else (
                design._levels(self.df[ask.factor_a]) if ask.factor_a
                else [])
            if 2 < len(levels) <= design.MAX_LEVELS:
                choices += [(tr("Chaque groupe à « {name} »").format(
                    name=level), ("control", level)) for level in levels]
        self.cmb_compare.blockSignals(True)
        self.cmb_compare.clear()
        for text, data in choices:
            self.cmb_compare.addItem(text, data)
        index = [data for _text, data in choices]
        self.cmb_compare.setCurrentIndex(
            index.index(kept) if kept in index else 0)
        self.cmb_compare.blockSignals(False)

    def refresh(self, *_):
        """The questions that apply, then the answer."""
        if self._loading:
            return
        ask = self.answers()
        names = {"a": (ask.columns_name or tr("Condition")) if ask.wide
                 else ask.factor_a, "b": ask.factor_b}
        for widget in (self.cmb_value, self.cmb_a):
            self._show(widget, not ask.wide)
        for widget in (self.lst_columns, self.txt_name):
            self._show(widget, ask.wide)
        self.cmb_subject.setItemText(
            0, tr("(chaque ligne est un sujet)") if ask.wide
            else tr("(aucune)"))
        for key in "ab":
            self._show(self.cmb_same[key], bool(names[key]))
            name = names[key]
            self.lbl_same[key].setText(tr("Selon « {name} »").format(
                name=name if len(name) < 19 else name[:17] + "..."))
            self.lbl_same[key].setToolTip(name)
        self._fill_compare(ask, names)
        ask = self.answers()
        self.plan = design.advise(self.df, ask, self.kind)
        self._answer()

    def _answer(self):
        plan = self.plan
        self.lbl_title.setText(plan.title if plan.ready
                               else tr("Pas encore de conseil"))
        parts = []
        if plan.ready:
            parts += [f"<p>{html.escape(text)}</p>" for text in plan.reasons]
        parts += [f"<p>{html.escape(text)}</p>" for text in plan.problems]
        if plan.notes and plan.ready:
            parts.append(f"<p><b>{html.escape(tr('À savoir'))}</b></p>")
            parts += [f"<p>{html.escape(text)}</p>" for text in plan.notes]
        if plan.counts:
            parts.append(f"<p><i>{html.escape(plan.counts)}</i></p>")
        # a guillemet never alone at the end of a line
        self.lbl_answer.setText("".join(parts).replace(
            "« ", "«\u00a0").replace(" »", "\u00a0»"))
        self.btn_ok.setEnabled(plan.ready)
        self.btn_ok.setText(
            tr("Appliquer au graphique")
            if self.in_place and plan.table is None
            else tr("Créer le graphique"))
