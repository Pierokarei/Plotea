"""The results of a plot as they are read: the tables, and the lines above.

The Analyses panel and the analysis report both take them from here, so
that a number cannot be written one way on screen and another on paper.
"""
from __future__ import annotations

import math

from ..i18n import tr
from . import cox, fitting, plotting
from .enums import FIT_WEIGHT

#: Columns whose values are Plotea's own words (test names, ANOVA sources)
#: rather than the user's: only these are translated. A group the user named
#: "Contrôle" stays "Contrôle" whatever the interface language.
VOCABULARY = ("Test", "Source", "Mesure", "Sens", "Coefficient",
              "Calcul de p")


def shown(value, key: str) -> str:
    return tr(value) if key in VOCABULARY and isinstance(value, str) \
        else value


def display_rows(rows: list[dict]) -> list[dict]:
    """Rows as the panel shows them, for copying and exporting."""
    return [{tr(k): shown(v, k) for k, v in row.items()} for row in rows]


#: Columns of p-values, which are never zero: a 0 is one too small to be
#: computed, and the studentized range loses its digits first, near 1e-10.
P_VALUES = ("p", "p brut", "p ajusté", "p (AUC = 0,5)",
            "p (Greenhouse-Geisser)")


def cell(value, key: str = "") -> str:
    """One value as it is shown: four figures, a dash for what is missing."""
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        if value == 0 and key in P_VALUES:
            return "<1e-10"
        small = abs(value) < 1e-3 or abs(value) >= 1e5
        return f"{value:.3g}" if small else f"{value:.4g}"
    return str(shown(value, key))


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def comparisons(info) -> list[dict]:
    # a difference and degrees of freedom of its own: after a mixed model
    modelled = any(c.df is not None for c in info.comparisons)
    return [{"Groupe A": c.a, "Groupe B": c.b, "Test": c.test,
             "n A": c.n_a, "n B": c.n_b,
             **({"Différence": c.difference} if modelled else {}),
             "Statistique": c.stat, **({"ddl": c.df} if modelled else {}),
             "p brut": c.p, "p ajusté": c.p_adj, "Signif.": c.stars,
             "Cohen d": c.effect} for c in info.comparisons]


def effects(info) -> list[dict]:
    return (list(getattr(info, "contingency", []) or [])
            + list(getattr(info, "agreement", []) or []))


def cox_rows(info) -> list[dict]:
    return cox.table(info.cox) if getattr(info, "cox", None) else []


def tables(info) -> list[tuple[str, list[dict], str]]:
    """(title, rows, column whose small values matter), without the empty."""
    every = [("Descriptives", info.descriptives, ""),
             ("Comparaisons", comparisons(info), "p ajusté"),
             (info.anova_title or "ANOVA", info.anova, "p"),
             ("Moyennes du modèle", info.estimates, ""),
             ("Effets", effects(info), ""),
             ("Dosage", info.interpolations, ""),
             ("Aires", info.aucs, ""),
             ("ROC", info.rocs, "p (AUC = 0,5)"),
             ("Corrélation", info.correlations, "p"),
             ("Tests multiples", info.multiple, "p ajusté"),
             ("Parties", info.parts, ""),
             ("Cox", cox_rows(info), "p"),
             ("Aberrantes", info.outliers, "p")]
    return [(title, list(rows), key) for title, rows, key in every if rows]


# --------------------------------------------------------------------------
# Lines
# --------------------------------------------------------------------------
def headline(info, spec=None) -> list[str]:
    """What there is to know before any table: global tests, sizes."""
    rocs = list(getattr(info, "rocs", []) or [])
    areas = list(getattr(info, "aucs", []) or [])
    assays = list(getattr(info, "interpolations", []) or [])
    head = []
    if info.anova:
        # rows without a p-value (residuals, subjects) are not effects;
        # filtering on the name missed the accented "Résidus" of the
        # repeated-measures table
        found = [f"{tr(r['Source'])} p = {r['p']:.4g}"
                   for r in info.anova
                   if isinstance(r.get("p"), float)
                   and not math.isnan(r["p"])]
        head.append(f"{tr(info.anova_title or 'ANOVA')} : "
                    + " ; ".join(found))
    if info.anova and info.anova_message:
        # the sphericity correction lives here; it was computed and
        # never shown
        head.append(info.anova_message)
    if info.omnibus and info.omnibus[0]:
        name, stat, p = info.omnibus
        # Fisher's exact test has a p-value and no statistic
        if isinstance(stat, float) and math.isnan(stat):
            head.append(f"{tr(name)}: p = {p:.4g}")
        else:
            head.append(f"{tr(name)}: stat = {stat:.4g}, p = {p:.4g}")
    if getattr(info, "cox", None):
        head.append(cox.summary_line(info.cox))
    ranked = getattr(info, "friedman", None) or {}
    if ranked:
        head.append((tr("{n} sujets complets, p exact") if ranked["exact"]
                     else tr("{n} sujets complets, p approché (khi²)")
                     ).format(n=ranked["n"]))
    many = getattr(info, "volcano", None) or {}
    if many:
        head.append(tr("{tested} lignes testées, {kept} retenues : {up} en "
                       "hausse et {down} en baisse ({b} contre {a})").format(
                           tested=many["tested"], up=many["up"],
                           down=many["down"], kept=many["up"] + many["down"],
                           a=many["conditions"][0], b=many["conditions"][1]))
    related = list(getattr(info, "correlations", []) or [])
    head += [plotting.correlation_line(row, len(related) > 1)
             for row in related[:3]]
    agreement = getattr(info, "bland_altman", None) or {}
    if agreement.get("n", 0) >= 3:
        head.append(tr("Biais {bias:.3g} ; limites d'agrément {low:.3g} "
                       "à {high:.3g} (n = {n})").format(**{
                           k: agreement[k] for k in ("bias", "low", "high",
                                                     "n")}))
    comparison = getattr(info, "fit_comparison", None)
    if comparison is not None and comparison.ok:
        head.append(plotting.comparison_line(comparison))
    if rocs:
        classes = list(getattr(info, "roc_classes", []) or [])
        if len(rocs) == 1:
            row = rocs[0]
            head.append(tr("AUC = {auc:.3f} [{low:.3f} ; {high:.3f}]"
                           ).format(auc=row["AUC"],
                                    low=row["IC 95 % bas"],
                                    high=row["IC 95 % haut"]))
        else:
            head.append(tr("{count} marqueurs").format(
                count=len(rocs)))
        if len(classes) == 2:
            head.append(tr("positif : {name}").format(name=classes[1]))
    if areas:
        per_subject = spec is not None and bool(spec.auc_subject)
        head.append((tr("Aire sous la courbe : {count} sujet(s)")
                     if per_subject else
                     tr("Aire sous la courbe : {count} courbe(s)")
                     ).format(count=len(areas)))
    if assays:
        outside = sum(1 for row in assays if row["Remarque"])
        head.append(tr("Dosage : {count} échantillon(s), {outside} sans "
                       "concentration").format(
                           count=len(assays), outside=outside))
    if info.comparisons:
        head.append(tr("{count} comparaison(s)").format(
            count=len(info.comparisons)))
    if info.groups:
        head.append(tr("groupes : {names}").format(
            names=", ".join(map(str, info.groups[:8]))))
    return head


def diagnostics(info) -> str:
    """What can be looked at beside the recommended test, never deciding."""
    found = getattr(info, "diagnostics", None) or {}
    notes = []
    levene = found.get("levene")
    if isinstance(levene, float) and not math.isnan(levene):
        notes.append(tr("Levene : p = {p:.3g}").format(p=levene))
    smallest = found.get("smallest", 0)
    if smallest:
        notes.append(tr("plus petit groupe : n = {n}").format(n=smallest))
        if smallest < 10:
            notes.append(tr("peu de puissance : ne pas détecter d'écart "
                            "à la normalité ne la prouve pas"))
    return tr("Diagnostics, à titre indicatif : ") + " ; ".join(notes) + "." \
        if notes else ""


def fit_blocks(info) -> list[str]:
    """One block of text per fitted curve, then their comparison."""
    comparison = getattr(info, "fit_comparison", None)
    blocks = []
    for label, res in info.fits.items():
        # the model's name, not its internal key ("linear")
        model = tr(fitting.model_label(res.model))
        lines = [f"=== {label} - {model} ==="]
        lines += res.summary_lines()
        if res.weight == "y2":
            lines.append(tr("R2 ajusté = {r2:.4f}    écart relatif = {cv:.3g} "
                            "%").format(r2=res.r2_adj, cv=100 * res.rmse))
        else:
            lines.append(tr("R2 ajusté = {r2:.4f}    RMSE = {rmse:.4g}"
                            ).format(r2=res.r2_adj, rmse=res.rmse))
        if res.weight != "none":
            lines.append(tr("Pondération : {weight}, R2 et écart compris"
                            ).format(weight=tr(FIT_WEIGHT.label(
                                res.weight))))
        for k, v in res.extra.items():
            lines.append(f"{tr(k)} = {v:.4g}")
        if res.note:
            lines.append(res.note)
        blocks.append("\n".join(lines))
    if comparison is not None:
        blocks.append(comparison_block(comparison))
    return blocks


def comparison_block(comparison) -> str:
    """The fits tab's account of a comparison: the test, then the values."""
    title = f"=== {tr('Comparaison des courbes')} ==="
    if not comparison.ok:
        return f"{title}\n{comparison.message}"
    what = (tr("Une seule courbe pour toutes les séries ?")
            if comparison.shared == fitting.ONE_CURVE else
            tr("{param} différent entre les séries ?").format(
                param=tr(comparison.shared)))
    lines = [title, what,
             tr("Test F des sommes de carrés supplémentaires : F({num}, {den})"
                " = {F:.4g}, p = {p:.4g}").format(
                 num=comparison.df_num, den=comparison.df_den,
                 F=comparison.F, p=comparison.p),
             tr("Conclusion : différent (p < 0,05).") if comparison.differs
             else tr("Conclusion : pas de différence démontrée (p >= 0,05).")]
    names = list(comparison.common)
    for label, params in comparison.free.items():
        values = ", ".join(f"{tr(name)} = {params[name]:.4g}"
                           for name in names)
        lines.append(tr("  {label} (ajustement libre, n = {n}) : {values}"
                        ).format(label=label, n=comparison.n.get(label, "?"),
                                 values=values))
    common = ", ".join(f"{tr(name)} = {value:.4g}"
                       for name, value in comparison.common.items())
    lines.append(tr("  Valeur commune : {values}").format(values=common))
    return "\n".join(lines)
