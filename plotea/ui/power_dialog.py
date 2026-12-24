"""How many subjects: the experiment to come, and the answer as it is
described. The calculation is in core/power.py; nothing is changed in the
project."""
from __future__ import annotations

import html
import math

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..core import power
from ..i18n import language, tr
from .style import palette_colors
from .widgets import hint, section_label

PROBLEMS = {
    "sd": "Indiquez l'écart-type attendu : celui d'un essai précédent, ou "
          "d'une publication sur la même mesure.",
    "within": "Indiquez l'écart-type entre mesures d'un même sujet.",
    "difference": "Indiquez la plus petite différence qui aurait un intérêt "
                  "biologique : c'est elle qu'il ne faut pas manquer.",
    "shares": "Indiquez les deux proportions attendues, en %.",
    "same": "Les deux proportions sont égales : il n'y a rien à détecter.",
    "n": "Indiquez le nombre de sujets, deux au moins.",
    "many": "Plus de 100 000 sujets par groupe : cette différence est hors "
            "de portée de l'expérience.",
    "few": "Avec si peu de sujets, aucune proportion n'est assez éloignée "
           "pour être détectée avec cette puissance.",
}


def written(value: float, digits: int = 4) -> str:
    """A number for reading: 4 digits, and the decimal mark of the text."""
    size = abs(value)
    if size and (size < 1e-3 or size >= 1e6):
        text = f"{value:.{digits - 1}e}"
    elif size >= 10 ** (digits - 1):
        text = f"{value:.0f}"
    else:
        text = f"{value:.{digits}g}"
    return text if language() == "en" else text.replace(".", ",")


def percent(share: float) -> str:
    """Never 100 % for what is only nearly certain."""
    shown = 100 * share
    if 99.5 <= shown < 100 - 1e-9:
        return tr("plus de 99")
    if 0 < shown < 0.5:
        return tr("moins de 1")
    return f"{shown:.0f}"


class PowerDialog(QDialog):
    """Asks what the experiment is to show; `found` holds the answer."""

    def __init__(self, pilot: power.Pilot | None = None, parent=None,
                 dark: bool = False):
        super().__init__(parent)
        self.pilot = pilot
        self.colors = palette_colors(dark)
        self.found = power.Answer("sd")
        self.setWindowTitle(tr("Combien de sujets ?"))
        self.resize(940, 640)

        self.cmb_design = self._combo(
            (tr("Deux groupes de sujets différents"), "two"),
            (tr("Trois groupes ou plus"), "several"),
            (tr("Les mêmes sujets, deux conditions"), "paired"),
            (tr("2 groupes, plusieurs mesures par sujet"), "nested"),
            (tr("Deux proportions (répondeurs, survivants...)"), "shares"))
        self.cmb_seek = self._combo(
            (tr("Le nombre de sujets"), "n"),
            (tr("La puissance, pour un nombre de sujets"), "power"),
            (tr("La plus petite différence détectable"), "difference"))
        self.spn_groups = self._whole(3, 20, 3)
        self.cmb_family = self._combo(
            (tr("Toutes les paires (Games-Howell)"), "pairs"),
            (tr("Chaque groupe à un contrôle (Dunnett T3)"), "control"),
            (tr("Test global seulement (ANOVA)"), "global"))
        self.txt_difference = self._number()
        self.txt_sd = self._number()
        self.txt_within = self._number()
        self.spn_measures = self._whole(1, 100000, 5)
        self.txt_a = self._number(tr("ex. 20"))
        self.txt_b = self._number(tr("ex. 50"))
        self.spn_n = self._whole(2, power.MOST, 6)
        self.spn_power = self._share(50, 99, 80)
        self.spn_alpha = self._share(0.1, 20, 5)
        self.spn_lost = self._share(0, 80, 0)

        form = self.form = QFormLayout()
        form.addRow(section_label(tr("Votre expérience")))
        form.addRow(tr("Ce que vous comparez"), self.cmb_design)
        form.addRow(tr("Nombre de groupes"), self.spn_groups)
        form.addRow(tr("Comparaisons"), self.cmb_family)
        form.addRow(tr("Ce que vous cherchez"), self.cmb_seek)
        form.addRow(section_label(tr("Ce que vous attendez")))
        self.lbl_sd = QLabel()
        form.addRow(tr("Différence à détecter"), self.txt_difference)
        form.addRow(self.lbl_sd, self.txt_sd)
        form.addRow(tr("Écart-type entre mesures"), self.txt_within)
        form.addRow(tr("Mesures par sujet"), self.spn_measures)
        form.addRow(tr("Proportion du 1er groupe (%)"), self.txt_a)
        form.addRow(tr("Proportion du 2e groupe (%)"), self.txt_b)
        self.lbl_n = QLabel()
        form.addRow(self.lbl_n, self.spn_n)
        self.hint_source = hint("")
        form.addRow(self.hint_source)
        form.addRow(section_label(tr("Les risques acceptés")))
        form.addRow(tr("Puissance visée"), self.spn_power)
        form.addRow(tr("Seuil (alpha)"), self.spn_alpha)
        form.addRow(tr("Sujets perdus en route"), self.spn_lost)
        questions = QWidget()
        questions.setLayout(form)
        questions.setFixedWidth(450)

        self.lbl_title = QLabel()
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet("font-size: 19px; font-weight: 600;")
        self.lbl_answer = QLabel()
        self.lbl_answer.setWordWrap(True)
        self.lbl_answer.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_answer.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.lbl_answer.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.figure = Figure(figsize=(4, 2.3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(210)
        right = QVBoxLayout()
        right.addWidget(section_label(tr("Réponse")))
        right.addWidget(self.lbl_title)
        right.addWidget(self.lbl_answer, 1)
        right.addWidget(self.canvas)

        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(questions, 0, Qt.AlignmentFlag.AlignTop)
        body.addLayout(right, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(
            tr("Fermer"))
        buttons.rejected.connect(self.reject)
        self.btn_copy = QPushButton(tr("Copier la justification"))
        self.btn_copy.setToolTip(tr(
            "Une phrase prête pour un dossier d'éthique ou un article"))
        self.btn_copy.clicked.connect(self.copy)
        buttons.addButton(self.btn_copy,
                          QDialogButtonBox.ButtonRole.ActionRole)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(buttons)

        if pilot is not None:
            self._pick(self.cmb_design, pilot.design)
            self.spn_groups.setValue(max(pilot.groups, 3))
            self.txt_sd.setText(written(pilot.sd))
            if pilot.sd_within is not None:
                self.txt_within.setText(written(pilot.sd_within))
                self.spn_measures.setValue(pilot.measures)
        self._read = self.txt_sd.text()
        self._shown = self.cmb_design.currentData()
        # typing "120" asks for 1, then 12, then 120: answer when it stops
        self._wait = QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.setInterval(200)
        self._wait.timeout.connect(self.refresh)
        for combo in (self.cmb_design, self.cmb_seek, self.cmb_family):
            combo.currentIndexChanged.connect(self.refresh)
        for field in (self.txt_difference, self.txt_sd, self.txt_within,
                      self.txt_a, self.txt_b):
            field.textChanged.connect(self._later)
        for spin in (self.spn_groups, self.spn_measures, self.spn_n,
                     self.spn_power, self.spn_alpha, self.spn_lost):
            spin.valueChanged.connect(self._later)
        self.refresh()

    # ------------------------------------------------------------------
    @staticmethod
    def _combo(*choices) -> QComboBox:
        combo = QComboBox()
        for text, data in choices:
            combo.addItem(text, data)
        return combo

    @staticmethod
    def _pick(combo: QComboBox, value):
        combo.setCurrentIndex(max(combo.findData(value), 0))

    @staticmethod
    def _number(placeholder: str = "") -> QLineEdit:
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        field.setFixedWidth(110)
        return field

    @staticmethod
    def _whole(low: int, high: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setFixedWidth(110)
        return spin

    @staticmethod
    def _share(low: float, high: float, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(1)
        spin.setValue(value)
        spin.setSuffix(" %")
        spin.setFixedWidth(110)
        return spin

    @staticmethod
    def _value(field: QLineEdit) -> float | None:
        text = "".join(field.text().split()).replace(",", ".")
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def _later(self, *_):
        self._wait.start()

    def _from_pilot(self) -> bool:
        """The spread shown is still the one read on the plot."""
        kinds = ({"two", "several"}, {"paired"}, {"nested"})
        return self.pilot is not None and bool(self._read) \
            and self.txt_sd.text() == self._read and any(
                {self.pilot.design, self.cmb_design.currentData()} <= kind
                for kind in kinds)

    def question(self) -> power.Question:
        share_a, share_b = self._value(self.txt_a), self._value(self.txt_b)
        return power.Question(
            design=self.cmb_design.currentData(),
            seek=self.cmb_seek.currentData(),
            difference=self._value(self.txt_difference),
            sd=self._value(self.txt_sd),
            sd_within=self._value(self.txt_within),
            measures=self.spn_measures.value(),
            groups=self.spn_groups.value(),
            family=self.cmb_family.currentData(),
            share_a=None if share_a is None else share_a / 100,
            share_b=None if share_b is None else share_b / 100,
            n=self.spn_n.value(), alpha=self.spn_alpha.value() / 100,
            power=self.spn_power.value() / 100,
            lost=self.spn_lost.value() / 100)

    def _switch(self, design: str):
        """A spread read for one design is not that of another."""
        if design == self._shown:
            return
        self._shown = design
        if self.pilot is None:
            return
        self.txt_sd.blockSignals(True)
        if self.txt_sd.text() in ("", self._read):
            self.txt_sd.setText(self._read)
            if not self._from_pilot():
                self.txt_sd.clear()
        self.txt_sd.blockSignals(False)

    def refresh(self, *_):
        """The questions that apply, then the answer."""
        self._wait.stop()
        design = self.cmb_design.currentData()
        seek = self.cmb_seek.currentData()
        self._switch(design)
        shares = design == "shares"
        for widget, shown in (
                (self.spn_groups, design == "several"),
                (self.cmb_family, design == "several"),
                (self.txt_difference, not shares and seek != "difference"),
                (self.txt_sd, not shares),
                (self.txt_within, design == "nested"),
                (self.spn_measures, design == "nested"),
                (self.txt_a, shares),
                (self.txt_b, shares and seek != "difference"),
                (self.spn_n, seek != "n"),
                (self.spn_power, seek != "power"),
                (self.hint_source, not shares)):
            self.form.setRowVisible(widget, shown)
        self.lbl_sd.setText({
            "paired": tr("Écart-type des différences"),
            "nested": tr("Écart-type entre sujets")}.get(
                design, tr("Écart-type")))
        self.lbl_n.setText(tr("Nombre de sujets") if design == "paired"
                           else tr("Sujets par groupe"))
        if self._from_pilot():
            source = tr(
                "Écart-type lu sur le graphique affiché. La différence, elle, "
                "ne se lit pas sur un essai : indiquez la plus petite qui "
                "aurait un intérêt.")
        elif design == "paired":
            source = tr(
                "L'écart-type des différences de chaque sujet entre les deux "
                "conditions, pas celui des mesures.")
        else:
            source = tr(
                "L'écart-type (SD), pas l'erreur type (SEM) : "
                "SD = SEM × √n.")
        self.hint_source.setText(source)
        self.asked = self.question()
        self.found = power.answer(self.asked)
        self._answer()
        self._draw()

    # ------------------------------------------------------------------
    def _count(self, n: int) -> str:
        return (tr("{n} sujets") if self.asked.design == "paired"
                else tr("{n} sujets par groupe")).format(n=n)

    def _gap(self) -> str:
        """The difference, in the words of the question."""
        q, found = self.asked, self.found
        if q.design != "shares":
            return written(abs(found.difference))
        if q.seek != "difference":
            return tr("{a} % contre {b} %").format(
                a=written(100 * q.share_a), b=written(100 * q.share_b))
        ends = [written(100 * v) + " %" for v in (found.other,
                                                  found.difference)
                if not math.isnan(v)]
        return tr("{a} % contre {b}").format(
            a=written(100 * q.share_a), b=tr(" ou ").join(ends))

    def _title(self) -> str:
        if self.found.problem:
            return tr("Pas encore de réponse")
        if self.asked.seek == "n":
            return self._count(self.found.n)
        if self.asked.seek == "power":
            return tr("Puissance : {power} %").format(
                power=percent(self.found.power))
        return tr("Différence détectable : {gap}").format(gap=self._gap())

    def _test(self) -> str:
        return tr(power.test_name(self.asked))

    def _paragraphs(self) -> list[str]:
        q, found = self.asked, self.found
        out = []
        if found.total != found.n:
            out.append(tr("Soit {total} sujets en tout.").format(
                total=found.total))
        if q.lost > 0:
            out.append(tr(
                "Si {lost} % sont perdus en route, prévoyez {n} au départ, "
                "soit {total} en tout.").format(
                    lost=written(100 * q.lost),
                    n=self._count(found.included),
                    total=found.included * power.arms(q)))
        out.append(tr(
            "Si la différence est bien celle-ci ({gap}), l'expérience la "
            "montrera {power} fois sur 100 ; le reste du temps, elle passera "
            "inaperçue.").format(gap=self._gap(), power=percent(found.power)))
        out.append(tr(
            "Calculé pour le test que Plotea recommande dans ce cas : "
            "{test}, bilatéral, au seuil de {alpha} %.").format(
                test=self._test(), alpha=written(100 * q.alpha))
                   if q.design != "several" or q.family != "global" else tr(
            "Calculé pour l'ANOVA à un facteur au seuil de {alpha} %, la "
            "différence étant celle des deux groupes extrêmes et les autres "
            "se trouvant à mi-chemin. L'ANOVA de Welch, que Plotea "
            "recommande, est un peu moins puissante sur de petits "
            "groupes.").format(alpha=written(100 * q.alpha)))
        if q.design == "several" and q.family != "global":
            out.append(tr(
                "C'est la puissance pour une paire donnée, la correction "
                "pour les comparaisons multiples comprise."))
        if not found.counted:
            out.append(tr(
                "Au-delà de {count} sujets par groupe, la puissance est "
                "donnée par une formule approchée.").format(
                    count=power.COUNTED))
        return out + self._more_measures() + self._doubt()

    def _more_measures(self) -> list[str]:
        """Nested: what more measures of each subject would change."""
        q = self.asked
        if q.design != "nested" or q.seek != "n":
            return []
        tries = [(m, power.answer(power.replace(q, measures=m)).n)
                 for m in (1, 2, 5, 10, 20, 50)]
        limit = power.answer(power.replace(q, measures=10 ** 9)).n
        return [tr("Sujets par groupe selon le nombre de mesures de chacun : "
                   "{list}. Aucun nombre de mesures ne permet de descendre "
                   "sous {limit}.").format(limit=limit, list=", ".join(
                       tr("{n} avec {m}").format(m=m, n=n)
                       for m, n in tries if n))]

    def _doubt(self) -> list[str]:
        """A spread measured on a few subjects may well be larger."""
        q = self.asked
        if not self._from_pilot() or q.seek != "n":
            return []
        high = power.upper_sd(q.sd, self.pilot.df)
        n = power.answer(power.replace(q, sd=high)).n
        if n <= self.found.n:
            return []
        return [tr("Prudence : cet écart-type est lui-même estimé, et le "
                   "vrai peut être plus grand. Avec {sd}, qu'il a 80 % de "
                   "chances de ne pas dépasser, il en faudrait {n}.").format(
                       sd=written(high), n=self._count(n))]

    def _answer(self):
        self.lbl_title.setText(self._title())
        texts = [tr(PROBLEMS[self.found.problem])] if self.found.problem \
            else self._paragraphs()
        self.lbl_answer.setText("".join(
            f"<p>{html.escape(text)}</p>" for text in texts))
        self.btn_copy.setEnabled(not self.found.problem)

    def justification(self) -> str:
        """The calculation, for an ethics form or an article."""
        q, found = self.asked, self.found
        sizes = self._count(found.n)
        if q.design == "shares":
            against = self._gap()
        elif q.design == "nested":
            against = tr(
                "une différence de {gap} (écart-type entre sujets : {sd} ; entre mesures d'un "
                "même sujet : {within} ; {m} mesures par sujet)").format(
                    gap=self._gap(), sd=written(q.sd),
                    within=written(q.sd_within), m=q.measures)
        else:
            against = tr("une différence de {gap} (écart-type : {sd})").format(
                gap=self._gap(), sd=written(q.sd)) \
                if q.design != "paired" else tr(
                "une différence de {gap} (écart-type des différences : "
                "{sd})").format(
                    gap=self._gap(), sd=written(q.sd))
        text = tr(
            "Avec {sizes}, la puissance est de {power} % pour détecter "
            "{against}, par le test suivant : {test}, "
            "bilatéral, au seuil de {alpha} %.").format(
                sizes=sizes, power=percent(found.power), against=against,
                test=self._test(), alpha=written(100 * q.alpha))
        if q.design == "several" and q.family != "global":
            text += " " + tr(
                "Le calcul porte sur une paire parmi {groups} groupes et "
                "tient compte des comparaisons multiples.").format(
                    groups=q.groups)
        if q.lost > 0:
            text += " " + tr(
                "En prévoyant {lost} % de pertes, {n} seront inclus.").format(
                    lost=written(100 * q.lost), n=self._count(found.included))
        return text + " " + tr("Calcul réalisé avec Plotea {version}.").format(
            version=__version__)

    def copy(self):
        QApplication.clipboard().setText(self.justification())
        self.btn_copy.setText(tr("Copié"))
        QTimer.singleShot(1500, self._copied)

    def _copied(self):
        self.btn_copy.setText(tr("Copier la justification"))

    def _draw(self):
        """The power against the number of subjects."""
        self.figure.clear()
        self.figure.set_facecolor(self.colors["bg"])
        self.canvas.setVisible(not self.found.problem)
        if not self.found.problem:
            text, accent = self.colors["text"], self.colors["accent"]
            ax = self.figure.add_subplot()
            ax.set_facecolor(self.colors["bg"])
            sizes, powers = zip(*self.found.curve)
            ax.plot(sizes, [100 * p for p in powers], color=accent, lw=2)
            if self.asked.seek != "power":
                ax.axhline(100 * self.asked.power, lw=1, ls="--",
                           color=self.colors["text_dim"])
            ax.plot([self.found.n], [100 * self.found.power], "o",
                    color=accent, ms=8)
            ax.set_ylim(0, 103)
            ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
            ax.set_xlabel(tr("Nombre de sujets")
                          if self.asked.design == "paired"
                          else tr("Sujets par groupe"), color=text)
            ax.set_ylabel(tr("Puissance (%)"), color=text)
            ax.tick_params(colors=text, labelsize=9)
            for name, side in ax.spines.items():
                side.set_visible(name in ("left", "bottom"))
                side.set_color(self.colors["border_strong"])
        self.canvas.draw_idle()
