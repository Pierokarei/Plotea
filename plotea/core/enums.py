"""Machine keys and the labels shown to people, kept apart.

Project files store keys, never the French wording, so translating the
interface later cannot break a `.plotea` saved today. Reading a value accepts
a key, a current label or a legacy label, which makes old files migrate on
load without a conversion step.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass


def strip_accents(text: str) -> str:
    """'apparié' -> 'apparie', for matching a label written without them."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@dataclass(frozen=True)
class Choice:
    key: str
    label: str


class Enum:
    """An ordered set of choices, addressable by key or by label."""

    def __init__(self, name: str, choices: list[tuple[str, str]],
                 legacy: dict | None = None):
        self.name = name
        self.choices = [Choice(key, label) for key, label in choices]
        self._by_key = {c.key: c for c in self.choices}
        self._by_label = {c.label: c for c in self.choices}
        #: old wording -> key, for project files written before this module
        self.legacy = dict(legacy or {})
        # An unaccented spelling of every label stays valid: scripts and
        # project files written before the interface gained its accents must
        # keep working.
        for choice in self.choices:
            plain = strip_accents(choice.label)
            if plain != choice.label and plain not in self._by_label:
                self.legacy.setdefault(plain, choice.key)
        for plain, key in list(self.legacy.items()):
            self.legacy.setdefault(strip_accents(plain), key)

    # -- lookups -----------------------------------------------------------
    def keys(self) -> list[str]:
        return [c.key for c in self.choices]

    def labels(self) -> list[str]:
        return [c.label for c in self.choices]

    def label(self, key: str) -> str:
        choice = self._by_key.get(key)
        return choice.label if choice else key

    def key(self, label: str) -> str:
        choice = self._by_label.get(label)
        return choice.key if choice else self.default

    @property
    def default(self) -> str:
        return self.choices[0].key if self.choices else ""

    def normalise(self, value) -> str:
        """Accept a key, a label or a legacy label; always return a key."""
        if value is None:
            return self.default
        text = str(value)
        if text in self._by_key:
            return text
        if text in self._by_label:
            return self._by_label[text].key
        if text in self.legacy:
            return self.legacy[text]
        return self.default

    def knows(self, text: str) -> bool:
        """Whether normalise() recognises this text, or falls back."""
        return (text in self._by_key or text in self._by_label
                or text in self.legacy)

    def __contains__(self, key: str) -> bool:
        return key in self._by_key

    def __iter__(self):
        return iter(self.choices)

    def __len__(self) -> int:
        return len(self.choices)


# --------------------------------------------------------------------------
# The enumerations a PlotSpec stores
# --------------------------------------------------------------------------
PLOT_TYPE = Enum("plot_type", [
    ("line", "Courbe"),
    ("scatter", "Nuage de points"),
    ("histogram", "Histogramme"),
    ("box", "Boxplot"),
    ("violin", "Violin plot"),
    ("bar", "Barres + erreurs"),
    ("survival", "Survie (Kaplan-Meier)"),
    ("contingency", "Contingence (effectifs)"),
    ("paired", "Avant/après apparié"),
    ("bland_altman", "Bland-Altman (concordance)"),
    ("heatmap", "Carte de chaleur"),
    ("roc", "Courbe ROC (diagnostic)"),
    ("volcano", "Tests multiples (volcan)"),
    ("parts", "Parties d'un tout"),
])

SURVIVAL_VIEW = Enum("survival_view", [
    ("curves", "Courbes de survie"),
    ("forest", "Rapports de risques"),
])

PARTS_VIEW = Enum("parts_view", [
    ("pie", "Camembert"),
    ("donut", "Anneau"),
    ("bar", "Barre empilée"),
])

PARTS_LABELS = Enum("parts_labels", [
    ("percent", "Pourcentages"),
    ("value", "Valeurs"),
    ("both", "Valeurs et pourcentages"),
    ("none", "Rien"),
])

#: What the cells of a heat map show.
HEAT_VALUES = Enum("heat_values", [
    ("values", "Valeurs brutes"),
    ("z_rows", "Score z par ligne"),
    ("z_columns", "Score z par colonne"),
    ("correlation", "Corrélation entre colonnes (Pearson)"),
    ("spearman", "Corrélation entre colonnes (Spearman)"),
])

#: Colour scales of a heat map. "auto" diverges around 0 when the values
#: are centred (z-scores, correlations) and is sequential otherwise.
HEAT_CMAP = Enum("heat_cmap", [
    ("auto", "Automatique"),
    ("viridis", "Viridis"),
    ("magma", "Magma"),
    ("blues", "Bleus"),
    ("rdbu", "Rouge-bleu (divergente)"),
])

#: Which axes a heat map reorders by hierarchical clustering.
HEAT_CLUSTER = Enum("heat_cluster", [
    ("none", "Aucun"),
    ("rows", "Lignes"),
    ("columns", "Colonnes"),
    ("both", "Lignes et colonnes"),
])

#: What the area under a curve is measured from.
AUC_BASELINE = Enum("auc_baseline", [
    ("zero", "Y = 0"),
    ("first", "Première valeur de chaque courbe"),
    ("value", "Valeur fixée"),
])

#: What a Bland-Altman plot puts on its Y axis.
BA_VIEW = Enum("ba_view", [
    ("difference", "Différence (A - B)"),
    ("percent", "Différence en % de la moyenne"),
])

ERROR_TYPE = Enum("error_type", [
    ("sem", "SEM"),
    ("sd", "SD"),
    ("ci95", "IC95"),
    ("minmax", "Min-Max"),
    ("none", "Aucune"),
])

#: What the error column of a table of means holds.
SUMMARY_KIND = Enum("summary_kind", [
    ("sd", "SD (écart-type)"),
    ("sem", "SEM (erreur type)"),
    ("ci95", "IC95 (demi-largeur)"),
    ("limits", "Limite haute (et limite basse)"),
])

HIST_STAT = Enum("hist_stat", [
    ("count", "Effectif"),
    ("density", "Densité"),
    ("probability", "Probabilité"),
    ("percent", "Pourcentage"),
])

VIOLIN_INNER = Enum("violin_inner", [
    ("box", "Boxplot"),
    ("quartiles", "Quartiles"),
    ("points", "Points"),
    ("none", "Aucun"),
])

POINT_STYLE = Enum("point_style", [
    ("jitter", "Jitter"),
    ("aligned", "Aligné"),
    ("swarm", "Swarm"),
    ("none", "Aucun"),
])

EQUATION_LOC = Enum("fit_equation_loc", [
    ("top left", "Haut gauche"),
    ("top right", "Haut droite"),
    ("bottom left", "Bas gauche"),
    ("bottom right", "Bas droite"),
])

STATS_TEST = Enum("stats_test", [
    # chosen from the declared design, never from a normality test
    ("auto", "Test recommandé"),
    ("student", "t de Student"),
    ("welch", "t de Welch"),
    ("paired_t", "t apparié"),
    ("mannwhitney", "Mann-Whitney"),
    ("wilcoxon", "Wilcoxon apparié"),
    ("welch_anova", "ANOVA de Welch"),
    ("brown_forsythe", "ANOVA de Brown-Forsythe"),
    ("anova_tukey", "ANOVA + Tukey"),
    ("kruskal_dunn", "Kruskal-Wallis + Dunn"),
    ("dunnett", "Dunnett (vs contrôle)"),
    ("rm_anova", "ANOVA à mesures répétées"),
    ("mixed", "Modèle mixte (mesures manquantes)"),
    ("friedman", "Friedman + Dunn"),
    ("nested", "Modèle imbriqué (plusieurs mesures par sujet)"),
], legacy={"Auto": "auto"})

#: What flags the outliers of a group.
OUTLIER_METHOD = Enum("outlier_method", [
    ("grubbs", "Grubbs (α = 5 %)"),
    ("rout", "ROUT"),
])

#: How the groups relate - declared, since the data cannot say it.
DESIGN = Enum("design", [
    ("unknown", "Non précisé"),
    ("independent", "Groupes indépendants"),
    ("paired", "Mêmes sujets (apparié)"),
    # cells of a mouse, wells of a culture: the subject is what counts
    ("nested", "Plusieurs mesures par sujet"),
])

#: With two factors, which one is measured on the same subjects. Read from
#: the subjects' names, unless one name serves for two animals.
REPEATED = Enum("repeated_factor", [
    ("auto", "Selon les noms des sujets"),
    ("second", "Les sous-groupes"),
    ("first", "Les groupes"),
    ("both", "Les deux facteurs"),
])

#: Pairs after an ANOVA of Welch: all pairs, or a family of chosen ones.
POSTHOC = Enum("posthoc", [
    ("games_howell", "Games-Howell"),
    ("dunnett_t3", "Dunnett T3"),
])

#: Tests of independence on a table of counts. Fisher is exact but defined
#: here on 2 x 2 tables only, as in Prism; the chi-square covers the rest.
CONTINGENCY_TEST = Enum("contingency_test", [
    ("auto", "Auto"),
    ("fisher", "Test exact de Fisher"),
    ("chi2", "Khi² de Pearson"),
    ("chi2_yates", "Khi² avec correction de Yates"),
])

#: How the counts are drawn: shares within each group, raw counts stacked,
#: or raw counts side by side.
CONTINGENCY_VIEW = Enum("contingency_view", [
    ("percent", "Pourcentages empilés"),
    ("stacked", "Effectifs empilés"),
    ("grouped", "Effectifs côte à côte"),
])

STATS_MODE = Enum("stats_mode", [
    ("all_pairs", "Toutes les paires"),
    ("vs_control", "vs contrôle"),
])

STATS_FORMAT = Enum("stats_format", [
    ("stars", "Étoiles"),
    ("pvalue", "p numérique"),
    ("both", "Les deux"),
])

CORRECTION = Enum("stats_correction", [
    ("none", "Aucune"),
    ("bonferroni", "Bonferroni"),
    ("holm", "Holm"),
    ("sidak", "Šidák"),
    ("holm_sidak", "Holm-Šidák"),
    ("fdr_bh", "Benjamini-Hochberg (FDR)"),
])

FIT_MODEL = Enum("fit_model", [
    ("none", "Aucun"),
    ("linear", "Linéaire (y = ax + b)"),
    ("poly2", "Polynôme degré 2"),
    ("poly3", "Polynôme degré 3"),
    ("exp_growth", "Croissance exponentielle"),
    ("exp_decay", "Décroissance exponentielle (1 phase)"),
    ("log", "Logarithmique (y = a ln x + b)"),
    ("power", "Puissance (y = a x^b)"),
    ("michaelis", "Michaelis-Menten"),
    ("hill4", "Dose-réponse 4PL (X linéaire)"),
    ("hill4_log", "Dose-réponse 4PL (X = log concentration)"),
    ("hill5", "Dose-réponse 5PL asymétrique (X linéaire)"),
    ("hill5_log", "Dose-réponse 5PL asymétrique (X = log concentration)"),
    ("gaussian", "Gaussienne"),
    ("sigmoid", "Sigmoïde logistique"),
], legacy={
    "Aucun": "none", "Linéaire": "linear", "Polynôme 2": "poly2",
    "Polynôme 3": "poly3", "Exponentielle": "exp_growth",
    "Décroissance exp": "exp_decay", "Logarithmique": "log",
    "Puissance": "power", "Michaelis-Menten": "michaelis",
    "Dose-réponse 4PL": "hill4", "Dose-réponse log": "hill4_log",
    "Gaussienne": "gaussian", "Sigmoïde": "sigmoid",
})

#: How much a point counts in a fit. Y is the curve's, as in Prism: weighting
#: by the measured Y would trust most the points that fell low by chance.
FIT_WEIGHT = Enum("fit_weight", [
    ("none", "Aucune"),
    ("y", "1/Y"),
    ("y2", "1/Y² (écart relatif)"),
])

#: Coefficient of correlation written beside a cloud of points.
CORRELATION = Enum("correlation", [
    ("none", "Aucune"),
    ("pearson", "Pearson (r)"),
    ("spearman", "Spearman (ρ)"),
])

#: Test of each row when there are many.
VOLCANO_TEST = Enum("volcano_test", [
    ("welch", "t de Welch"),
    ("student", "t de Student"),
    ("paired_t", "t apparié"),
    ("mannwhitney", "Mann-Whitney"),
])

#: What separates the two conditions, on the X axis of a volcano plot.
VOLCANO_EFFECT = Enum("volcano_effect", [
    ("difference", "Différence des moyennes"),
    ("log2", "log2 du rapport des moyennes"),
])

SPAN = Enum("span", [
    ("single", "Colonne simple"),
    ("double", "Double colonne"),
    ("custom", "Personnalisée"),
])

ERROR_DIRECTION = Enum("error_direction", [
    ("both", "Symétrique"),
    ("up", "Vers le haut"),
])

VIOLIN_SIDE = Enum("violin_side", [
    ("both", "Complet"),
    ("left", "Gauche"),
    ("right", "Droite"),
])

LEGEND_LOC = Enum("legend_loc", [
    ("best", "Automatique"),
    ("upper right", "Haut droite"),
    ("upper left", "Haut gauche"),
    ("lower left", "Bas gauche"),
    ("lower right", "Bas droite"),
    ("center left", "Centre gauche"),
    ("center right", "Centre droite"),
    ("upper center", "Haut centre"),
    ("lower center", "Bas centre"),
    ("outside right", "À droite du cadre"),
    ("outside top", "Au-dessus du cadre"),
])

PANEL_LETTERS = Enum("letters", [
    ("upper", "A, B, C"),
    ("lower", "a, b, c"),
    ("paren", "(a), (b), (c)"),
    ("none", "Aucune"),
])

TRANSFORM = Enum("transform", [
    ("percent", "Pourcentage du contrôle"),
    ("normalize", "Normaliser de 0 à 100"),
    ("log10", "Logarithme décimal"),
    ("ln", "Logarithme naturel"),
    ("log2", "Logarithme base 2"),
    ("zscore", "Score z"),
    ("baseline", "Soustraire la ligne de base"),
    ("ratio", "Rapport à une colonne"),
    ("aggregate", "Moyenne des réplicats"),
])

#: Fields of PlotSpec that hold a key, and the enum that governs them.
SPEC_FIELDS = {
    "plot_type": PLOT_TYPE,
    "error_type": ERROR_TYPE,
    "error_direction": ERROR_DIRECTION,
    "summary_kind": SUMMARY_KIND,
    "hist_stat": HIST_STAT,
    "violin_inner": VIOLIN_INNER,
    "violin_side": VIOLIN_SIDE,
    "point_style": POINT_STYLE,
    "fit_model": FIT_MODEL,
    "fit_equation_loc": EQUATION_LOC,
    "fit_weight": FIT_WEIGHT,
    "correlation": CORRELATION,
    "volcano_test": VOLCANO_TEST,
    "volcano_effect": VOLCANO_EFFECT,
    "volcano_correction": CORRECTION,
    "stats_test": STATS_TEST,
    "outlier_method": OUTLIER_METHOD,
    "design": DESIGN,
    "repeated_factor": REPEATED,
    "posthoc": POSTHOC,
    "contingency_test": CONTINGENCY_TEST,
    "contingency_view": CONTINGENCY_VIEW,
    "parts_view": PARTS_VIEW,
    "survival_view": SURVIVAL_VIEW,
    "parts_labels": PARTS_LABELS,
    "ba_view": BA_VIEW,
    "heat_values": HEAT_VALUES,
    "heat_cmap": HEAT_CMAP,
    "heat_cluster": HEAT_CLUSTER,
    "auc_baseline": AUC_BASELINE,
    "stats_mode": STATS_MODE,
    "stats_format": STATS_FORMAT,
    "stats_correction": CORRECTION,
    "span": SPAN,
    "legend_loc": LEGEND_LOC,
}

#: Same, for Panel.
PANEL_FIELDS = {
    "letters": PANEL_LETTERS,
    "span": SPAN,
}
