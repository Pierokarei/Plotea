"""Which test for this experiment: from what was done, in a few questions.

The user says what was measured, which factors were studied and whether the
same subjects were seen at each of their levels. From there the analysis
follows - it is never chosen from the look of the data. The table is read
only for what it can settle: how many levels, how many subjects, which of
them are incomplete, and measures repeated on one subject that would
otherwise count as several.

`advise` returns a Plan: the analysis, why, what to beware of, and the
settings of the plot that runs it.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..i18n import tr

#: Beyond this many levels, a column is a measure or a name, not a factor.
MAX_LEVELS = 24

#: Column names that announce a subject.
_SUBJECT = re.compile(
    r"(?i)(^|[\W_])(souris|mouse|mice|rats?|animal|animaux|sujets?|subjects?"
    r"|patients?|participants?|individus?|donneurs?|donors?|id)($|[\W_\d])")


@dataclass
class Answers:
    """What the questions of the dialog were answered."""
    wide: bool = False              # one column per condition
    value: str = ""                 # long: the measure
    columns: list = field(default_factory=list)      # wide: the conditions
    columns_name: str = ""          # wide: what the columns are levels of
    factor_a: str = ""              # long only; the columns when wide
    factor_b: str = ""
    subject: str = ""               # "" in a wide table: one per row
    same_a: bool | None = None      # same subjects at every level?
    same_b: bool | None = None
    scores: bool = False            # ranks or scores, not a quantity
    control: str = ""               # one factor: compare with this group
    within: str = ""                # two factors: compare B within each "a"


@dataclass
class Plan:
    title: str = ""
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)      # to beware of
    problems: list = field(default_factory=list)   # to answer first
    counts: str = ""
    settings: dict = field(default_factory=dict)
    table: pd.DataFrame | None = None  # a table to create first
    table_name: str = ""
    incomplete: int = 0             # subjects with a condition missing
    most: int = 0                   # measures of one subject, when nested
    first: str = "a"                # two factors: the one along X

    @property
    def ready(self) -> bool:
        return not self.problems and bool(self.settings)


# --------------------------------------------------------------------------
# What the table suggests
# --------------------------------------------------------------------------
def _levels(series: pd.Series) -> list[str]:
    return [str(v) for v in pd.unique(series.dropna())]


def _numbers(df: pd.DataFrame) -> list[str]:
    """Columns that hold numbers, whatever their type."""
    out = []
    for name in df.columns:
        values = df[name].dropna()
        if len(values) and pd.to_numeric(values,
                                         errors="coerce").notna().all():
            out.append(name)
    return out


def subject_among(names) -> str:
    """The column naming the subjects, by its title."""
    return next((c for c in names if _SUBJECT.search(str(c))), "")


def guess_subject(df: pd.DataFrame) -> str:
    return subject_among(df.columns)


def repeats(df: pd.DataFrame, spec, crossed: bool = False) -> tuple[str, int]:
    """(the column naming the subjects, the most measures one of them has in
    a single group), or ("", 0) where no column names any."""
    subject = spec.stats_pair_by or guess_subject(df)
    long = spec.group in df.columns
    values = [c for c in (spec.y[:1] if long else spec.y) if c in df.columns]
    keys = ([spec.group] if long else []) + ([spec.subgroup] if crossed
                                             else [])
    if subject not in df.columns or subject in (*keys, *values) \
            or not values:
        return "", 0
    most = 0
    for column in values:
        known = pd.to_numeric(df[column], errors="coerce").notna()
        sizes = df.loc[known].groupby([*keys, subject], sort=False).size()
        most = max(most, int(sizes.max()) if len(sizes) else 0)
    return subject, most


def shared(df: pd.DataFrame, factor: str, subject: str) -> bool | None:
    """Whether subjects are found at several levels of a factor."""
    if not factor or subject not in df.columns or factor not in df.columns:
        return None
    seen = df[[factor, subject]].dropna().astype(str).drop_duplicates()
    return bool(seen.groupby(subject)[factor].size().gt(1).any())


def guess_same(df: pd.DataFrame, a: str, b: str, subject: str) -> tuple:
    """Same subjects at each level of each factor? Read from their names.

    (None, None) when they are found across both: "1, 2, 3" in each group
    and the same animals throughout look alike, and only the user knows.
    """
    same = shared(df, a, subject), shared(df, b, subject)
    return (None, None) if all(same) else same


def suggest(df: pd.DataFrame, spec=None) -> Answers:
    """First answers, from the plot on screen, then from the table."""
    numbers = _numbers(df)
    texts = [c for c in df.columns if c not in numbers]
    subject = getattr(spec, "stats_pair_by", "")
    if subject not in df.columns:
        subject = guess_subject(df)
    found = Answers(subject=subject)
    drawn = [c for c in getattr(spec, "y", []) or [] if c in numbers]
    group = getattr(spec, "group", "")
    group = group if group in df.columns else ""
    measures = [c for c in numbers if c != subject]
    factors = [c for c in texts if c != subject
               and 2 <= len(_levels(df[c])) <= MAX_LEVELS]
    one_row_each = bool(subject) and not df[subject].dropna().astype(
        str).duplicated().any()
    if (len(drawn) > 1 and not group) or (
            len(measures) > 1 and (one_row_each or not texts)):
        found.wide = True
        found.columns = drawn if len(drawn) > 1 else measures
        found.factor_b = factors[0] if factors else ""
        if one_row_each:
            found.same_a, found.same_b = True, \
                False if found.factor_b else None
        return found
    found.value = drawn[0] if drawn else (measures[-1] if measures else "")
    # days or doses are numbers and factors all the same
    few = [c for c in measures if c != found.value
           and 2 <= len(_levels(df[c])) <= 8
           and len(_levels(df[c])) < len(df) / 2]
    wanted = [c for c in (group, getattr(spec, "subgroup", ""))
              if c in df.columns and c not in (subject, found.value)]
    wanted += [c for c in factors + few if c not in wanted]
    found.factor_a = wanted[0] if wanted else ""
    found.factor_b = wanted[1] if len(wanted) > 1 else ""
    found.same_a, found.same_b = guess_same(df, found.factor_a,
                                            found.factor_b, subject)
    return found


# --------------------------------------------------------------------------
# The table, whatever its shape, as (a, b, subject, value)
# --------------------------------------------------------------------------
def _free(name: str, taken) -> str:
    while name in taken:
        name += "_"
    return name


def _tidy(df: pd.DataFrame, ask: Answers) -> tuple[pd.DataFrame, dict]:
    """One line per measure, and the names its columns go by."""
    if ask.wide:
        kept = [c for c in ask.columns if c in df.columns]
        named = {"a": ask.columns_name or tr("Condition"),
                 "b": ask.factor_b, "s": ask.subject or tr("Sujet"),
                 "v": tr("Valeur")}
        taken = {ask.factor_b, ask.subject} - {""}
        for key in ("a", "s", "v"):
            if key != "s" or not ask.subject:
                named[key] = _free(named[key], taken)
            taken.add(named[key])
        subjects = (df[ask.subject] if ask.subject in df.columns
                    else pd.Series(range(1, len(df) + 1), index=df.index))
        parts = [pd.DataFrame({
            "a": column, "s": subjects, "v": df[column],
            **({"b": df[ask.factor_b]} if ask.factor_b else {})})
            for column in kept]
        long = pd.concat(parts, ignore_index=True) if parts else \
            pd.DataFrame(columns=["a", "s", "v", "b"])
    else:
        named = {"a": ask.factor_a, "b": ask.factor_b, "s": ask.subject,
                 "v": ask.value}
        long = pd.DataFrame({key: df[name] for key, name in named.items()
                             if name})
    long["v"] = pd.to_numeric(long["v"], errors="coerce")
    long = long.replace({"v": {np.inf: np.nan, -np.inf: np.nan}}).dropna()
    for key in ("a", "b", "s"):
        if key in long:
            long[key] = long[key].astype(str)
    return long.reset_index(drop=True), named


def _words(names) -> str:
    return ", ".join(names)


# --------------------------------------------------------------------------
# The advice
# --------------------------------------------------------------------------
def _asked(df: pd.DataFrame, ask: Answers) -> list[str]:
    """What is still to be answered before anything can be said."""
    if ask.wide:
        if len([c for c in ask.columns if c in df.columns]) < 2:
            return [tr("Cochez au moins deux colonnes : une par condition.")]
        chosen = [ask.factor_b, ask.subject, *ask.columns]
    else:
        if ask.value not in df.columns:
            return [tr("Choisissez la colonne de la mesure.")]
        if ask.factor_a not in df.columns:
            return [tr("Choisissez la colonne des groupes ou des "
                       "conditions.")]
        chosen = [ask.value, ask.factor_a, ask.factor_b, ask.subject]
    chosen = [c for c in chosen if c]
    if len(set(chosen)) < len(chosen):
        return [tr("Une même colonne est choisie deux fois.")]
    return []


def advise(df: pd.DataFrame, ask: Answers, plot_type: str = "") -> Plan:
    """The analysis this experiment calls for.

    `plot_type` is the one on screen, kept when it can show the result.
    """
    plan = Plan(problems=_asked(df, ask))
    if plan.problems:
        return plan
    long, named = _tidy(df, ask)
    two = "b" in long
    keys = ["a", "b"] if two else ["a"]
    levels = {key: _levels(long[key]) for key in keys}
    for key in keys:
        count = len(levels[key])
        if count < 2:
            plan.problems.append(tr(
                "« {name} » n'a qu'un seul niveau : il n'y a rien à "
                "comparer.").format(name=named[key]))
        elif count > MAX_LEVELS:
            plan.problems.append(tr(
                "« {name} » a {count} valeurs différentes : est-ce bien un "
                "facteur, et non une mesure ou un nom ?").format(
                    name=named[key], count=count))
    if plan.problems:
        return plan
    same = {"a": ask.same_a, "b": ask.same_b if two else False}
    for key in keys:
        if same[key] is None:
            plan.problems.append(tr(
                "Précisez pour « {name} » : les mêmes sujets à chaque "
                "niveau, ou des sujets différents ?").format(
                    name=named[key]))
    if plan.problems:
        return plan
    repeated = [key for key in keys if same[key]]
    if repeated and "s" not in long:
        plan.problems.append(tr(
            "Indiquez la colonne qui nomme les sujets : sans elle, rien ne "
            "dit quelles mesures viennent du même sujet."))
        return plan
    if two:
        empty = [f"{a} / {b}" for a, b in itertools.product(*levels.values())
                 if not ((long["a"] == a) & (long["b"] == b)).any()]
        if empty:
            plan.problems.append(tr(
                "Aucune mesure pour : {names}. L'effet de chaque facteur et "
                "leur interaction demandent toutes les combinaisons.").format(
                    names=_words(empty[:4])))
            return plan
    named_subjects = "s" in long and (bool(ask.subject) or bool(repeated))
    if named_subjects:
        # a name found in two groups of different subjects is two subjects
        own = [key for key in keys if not same[key]]
        long["who"] = long[own + ["s"]].agg("\0".join, axis=1) if own \
            else long["s"]
        for key in repeated:
            if long.groupby("who")[key].nunique().max() < 2:
                plan.problems.append(tr(
                    "Aucun sujet ne se retrouve à deux niveaux de « {name} "
                    "» : vérifiez la colonne des sujets, ou répondez « "
                    "Des sujets différents ».").format(name=named[key]))
        if plan.problems:
            return plan
        crossing = [key for key in own if long.groupby("s")[key].nunique(
            ).max() > 1]
        if crossing and ask.subject:
            plan.notes.append(tr(
                "Les mêmes noms de sujets reviennent d'un niveau de « {name} "
                "» à l'autre : ils sont comptés comme des sujets différents, "
                "comme vous l'avez indiqué.").format(
                    name=named[crossing[0]]))
    every = long
    long = _one_value_each(plan, long, keys, named_subjects, bool(repeated))
    _count(plan, long, keys, levels, named, same, repeated, named_subjects)
    if two:
        _two_factors(plan, long, levels, named, same, repeated, ask)
    else:
        _one_factor(plan, long, levels["a"], named, bool(repeated), ask,
                    plot_type)
    if plan.most and plan.settings:
        plan.settings["design"] = "nested"
        long = every               # each measure is drawn, none is compared
    _layout(plan, df, long, named, ask, two, named_subjects)
    return plan


def _one_value_each(plan, long, keys, named_subjects, repeated):
    """Several measures of one subject in one condition count for one.

    Groups of different subjects are compared with all of them at hand: the
    plot knows whose measure each is. Otherwise a table of means is made."""
    if not named_subjects:
        if not plan.problems:
            plan.notes.append(tr(
                "Sans colonne de sujets, chaque ligne compte pour un sujet. "
                "Si vous avez mesuré plusieurs fois le même (puits, coupes, "
                "champs), indiquez-la : sinon l'effectif est gonflé et les p "
                "sont trop petits."))
        return long
    cells = long.groupby([*keys, "who"], sort=False)["v"]
    most = int(cells.size().max())
    if most < 2:
        return long
    if not repeated:
        plan.most = most
    plan.reasons.append(tr(
        "Jusqu'à {count} mesures d'un même sujet dans une même condition : "
        "leur moyenne est utilisée, car un sujet mesuré plusieurs fois ne "
        "compte que pour un.").format(count=most))
    means = cells.mean().reset_index()
    first = long.drop_duplicates([*keys, "who"]).reset_index(drop=True)
    first["v"] = means["v"].to_numpy()
    if repeated:
        plan.table = first
    return first


def _count(plan, long, keys, levels, named, same, repeated, named_subjects):
    """What the table holds, in one line, and what is thin in it."""
    parts = []
    for key in keys:
        shown = _words(levels[key][:6]) + (", ..." if len(levels[key]) > 6
                                           else "")
        parts.append((tr("« {name} » : {count} niveaux ({levels}), mêmes "
                         "sujets") if same[key] else
                      tr("« {name} » : {count} niveaux ({levels}), sujets "
                         "différents")).format(
                             name=named[key], count=len(levels[key]),
                             levels=shown))
    sizes = long.groupby(keys, sort=False).size()
    if named_subjects:
        parts.append(tr("{count} sujets").format(count=long["who"].nunique()))
    low, high = int(sizes.min()), int(sizes.max())
    parts.append(tr("n = {n} par condition").format(
        n=low if low == high else f"{low}-{high}"))
    if repeated:
        full = int(np.prod([len(levels[key]) for key in repeated]))
        plan.incomplete = int((long.groupby("who").size() < full).sum())
        if plan.incomplete:
            parts.append(tr("{count} sujet(s) incomplet(s)").format(
                count=plan.incomplete))
    plan.counts = " ; ".join(parts)
    if low < 2 and plan.most:
        plan.problems.append(tr(
            "Une condition n'a qu'un seul sujet : ses mesures, si "
            "nombreuses soient-elles, ne disent rien des autres sujets, et "
            "aucun test ne peut conclure."))
    elif low < 2:
        plan.problems.append(tr(
            "Une condition n'a qu'une seule mesure : aucun test ne peut "
            "estimer sa dispersion. Si la table contient des moyennes déjà "
            "calculées, choisissez plutôt le test dans la section "
            "Statistiques."))
    elif low < 4:
        plan.notes.append(tr(
            "Une condition n'a que {n} sujets : seul un effet très grand "
            "peut être détecté, et ne rien trouver ne prouve pas l'absence "
            "d'effet.").format(n=low))


def _settings(test: str, repeated: bool, **more) -> dict:
    return {"stats_enabled": True, "stats_test": test,
            "design": "paired" if repeated else "independent",
            "stats_mode": "all_pairs", "stats_control": "", **more}


def _one_factor(plan, long, levels, named, repeated, ask, plot_type):
    count = len(levels)
    missing = plan.incomplete
    control = ask.control if ask.control in levels and count > 2 else ""
    kind = plot_type if plot_type in ("bar", "box", "violin") else (
        "paired" if repeated else "bar")
    if not repeated:
        plan.reasons.insert(0, tr(
            "Chaque sujet n'appartient qu'à un seul groupe : les groupes "
            "sont indépendants."))
        if plan.most and not ask.scores:
            test, title = "auto", tr("Modèle imbriqué")
            plan.reasons[-1] = tr(
                "Jusqu'à {count} mesures d'un même sujet : elles se "
                "ressemblent, et ne valent pas autant de sujets. Le modèle "
                "imbriqué compare les groupes d'après la variation d'un "
                "sujet à l'autre, en tenant compte du nombre de mesures de "
                "chacun.").format(count=plan.most)
        elif ask.scores and count == 2:
            test, title = "mannwhitney", tr("Test de Mann-Whitney")
        elif ask.scores:
            test, title = "kruskal_dunn", tr("Kruskal-Wallis, puis Dunn")
        elif count == 2:
            test, title = "auto", tr("Test t de Welch")
            plan.reasons.append(tr(
                "Welch compare les deux moyennes sans supposer que les "
                "groupes ont la même dispersion."))
        else:
            test = "auto"
            title = tr("ANOVA de Welch, puis {posthoc}").format(
                posthoc="Dunnett T3" if control else "Games-Howell")
            plan.reasons.append(tr(
                "L'ANOVA de Welch dit si les groupes diffèrent, sans "
                "supposer la même dispersion ; {posthoc} dit ensuite "
                "lesquels, en tenant compte du nombre de "
                "comparaisons.").format(
                    posthoc="Dunnett T3" if control else "Games-Howell"))
    else:
        plan.reasons.insert(0, tr(
            "Les mêmes sujets sont mesurés à chaque niveau de « {name} » : "
            "chacun est son propre témoin, et l'écart entre sujets ne "
            "brouille plus l'effet.").format(name=named["a"]))
        if ask.scores:
            test, title = (("wilcoxon", tr("Test de Wilcoxon apparié"))
                           if count == 2 else
                           ("friedman", tr("Friedman, puis Dunn")))
            if missing:
                plan.notes.append(tr(
                    "Ce test n'utilise que les sujets complets. Sujets "
                    "laissés de côté : {count}.").format(count=missing))
        elif missing:
            test, title = "mixed", tr("Modèle mixte")
            plan.reasons.append(_why_mixed(missing))
            plan.notes.append(_at_random())
        elif count == 2:
            test, title = "auto", tr("Test t apparié")
            plan.reasons.append(tr(
                "Le t apparié compare à zéro la moyenne des différences de "
                "chaque sujet."))
        else:
            test, title = "rm_anova", tr("ANOVA à mesures répétées")
            plan.reasons.append(tr(
                "Aucune mesure ne manque : l'ANOVA à mesures répétées "
                "convient, suivie de tests t appariés entre conditions."))
    if ask.scores:
        plan.reasons.append(_why_ranks())
    if control:
        plan.reasons.append(tr(
            "Chaque groupe est comparé à « {control} » seulement : moins de "
            "comparaisons, donc plus de puissance.").format(control=control))
    plan.title = title
    plan.settings = {"plot_type": kind, **_settings(test, repeated)}
    if control:
        plan.settings.update(stats_mode="vs_control", stats_control=control)


def _two_factors(plan, long, levels, named, same, repeated, ask):
    a, b = named["a"], named["b"]
    if not repeated:
        plan.title = tr("ANOVA à deux facteurs")
        plan.reasons.insert(0, tr(
            "Deux facteurs croisés, et chaque sujet dans une seule "
            "combinaison : l'ANOVA à deux facteurs teste l'effet de « {a} », "
            "celui de « {b} », et leur interaction.").format(a=a, b=b))
        test = "welch"
    else:
        missing = plan.incomplete
        test = "mixed"
        if len(repeated) == 2:
            plan.reasons.insert(0, tr(
                "Les mêmes sujets passent par toutes les combinaisons de « "
                "{a} » et de « {b} » : chaque effet est jugé sur sa propre "
                "variation d'un sujet à l'autre.").format(a=a, b=b))
        else:
            inner, outer = (b, a) if same["b"] else (a, b)
            plan.reasons.insert(0, tr(
                "Les mêmes sujets sont suivis selon « {inner} », et des "
                "sujets différents composent « {outer} ». Une ANOVA à deux "
                "facteurs ordinaire compterait chaque mesure pour un sujet "
                "de plus, et ses p ne seraient pas fiables.").format(
                    inner=inner, outer=outer))
        if missing:
            plan.title = tr("Modèle mixte à deux facteurs")
            plan.reasons.append(_why_mixed(missing))
            plan.notes.append(_at_random())
        else:
            plan.title = tr("ANOVA à deux facteurs, à mesures répétées")
            plan.reasons.append(tr(
                "Rien ne manque : c'est l'ANOVA à mesures répétées à deux "
                "facteurs. Plotea la calcule par le modèle mixte, qui donne "
                "alors exactement le même résultat."))
    plan.reasons.append(tr(
        "Regardez d'abord l'interaction : si elle est nette, l'effet d'un "
        "facteur dépend du niveau de l'autre, et l'effet moyen de chacun ne "
        "résume plus rien."))
    if ask.scores:
        plan.notes.append(tr(
            "Plotea n'a pas de test de rangs à deux facteurs : cette analyse "
            "compare des moyennes. Pour des scores à peu de niveaux, "
            "comparez plutôt les groupes un facteur à la fois."))
    # along X, the factor within which the other one is compared
    first = ask.within or ("b" if same["b"] and not same["a"] else "a")
    other = "b" if first == "a" else "a"
    plan.reasons.append(tr(
        "Puis les niveaux de « {other} » sont comparés au sein de chaque "
        "« {first} », avec une correction pour le nombre de "
        "comparaisons.").format(other=named[other], first=named[first]))
    plan.first = first
    factor = "auto"
    if len(repeated) == 2:
        factor = "both"
    elif repeated:
        factor = "first" if repeated[0] == first else "second"
    plan.settings = {"plot_type": "bar",
                     **_settings(test, bool(repeated),
                                 repeated_factor=factor)}


def _layout(plan, df, long, named, ask, two, named_subjects):
    """The columns of the plot, on this table or on the one to create."""
    if not plan.settings:
        return
    settings = plan.settings
    settings.update(summary=False, error_cols=[], subgroup="",
                    stats_pair_by="")
    named_so = settings["design"] in ("paired", "nested")
    if ask.wide and not two and plan.table is None:
        columns = list(dict.fromkeys(ask.columns))
        settings.update(group="", y=columns, xlabel="", ylabel="",
                        stats_pair_by=ask.subject if named_so else "")
        return
    first = plan.first
    other = "b" if first == "a" else "a"
    settings.update(group=named[first], y=[named["v"]],
                    xlabel=named[first], ylabel=named["v"],
                    stats_pair_by=named["s"] if named_so else "")
    if two:
        settings["subgroup"] = named[other]
    if plan.table is None and not ask.wide:
        return
    order = ["s", *([other] if two else []), first, "v"]
    order = [key for key in order if key != "s" or named_subjects]
    table = long[order].copy()
    for key in order[:-1]:
        # a week 1 stays the number it was in the user's table
        if named[key] in df.columns and not (ask.wide and key == "a"):
            was = {str(v): v for v in df[named[key]].dropna().unique()}
            table[key] = table[key].map(was)
    plan.table = table.rename(columns=named)
    plan.table_name = (tr("{name} (moyennes par sujet)")
                       if not ask.wide else tr("{name} (format long)"))
    plan.reasons.append(
        tr("Une table avec une seule valeur par sujet et par condition sera "
           "créée ; la vôtre ne change pas.") if not ask.wide else
        tr("Une table au format long, avec une ligne par mesure, sera créée "
           "pour ce graphique ; la vôtre ne change pas."))


def apply(spec, plan: Plan):
    """Put the analysis on a plot, whose look and typed titles stay."""
    settings = dict(plan.settings)
    if (spec.group, spec.y) == (settings["group"], settings["y"]):
        settings.pop("xlabel"), settings.pop("ylabel")
    with spec.upright():
        for key, value in settings.items():
            setattr(spec, key, value)
    if spec.stats_correction == "none":
        spec.stats_correction = "holm"     # the plan announces one


def _why_ranks() -> str:
    return tr("Des scores ou des rangs n'ont pas de moyenne qui ait un sens "
              "sûr : les tests de rangs ne regardent que leur ordre.")


def _why_mixed(count: int) -> str:
    return tr("{count} sujet(s) n'ont pas toutes leurs mesures : une ANOVA à "
              "mesures répétées les écarterait entièrement, le modèle mixte "
              "garde ce qu'ils ont donné.").format(count=count)


def _at_random() -> str:
    return tr("Le modèle mixte suppose que les mesures manquent au hasard. "
              "Si des sujets sont sortis de l'étude à cause de ce que vous "
              "mesurez (trop malades, tumeur trop grosse), aucun test ne "
              "corrige ce biais : dites-le dans l'article.")
