"""Parts of a whole: what share each category takes, and whether the shares
are those a theory foretells.

Mendel counted 556 peas and expected 9 : 3 : 3 : 1 - the question is the
same for the cell types of a tissue or the genotypes of a litter. Shares
are always drawn; their confidence interval (Wilson) and the test need
counts of independent subjects, which only the user can say they are:
percentages already computed look just like counts out of a hundred.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..i18n import tr
from . import guards

#: The tests of `goodness`, for two categories and for more.
TESTS = ("Test binomial exact", "Khi² d'ajustement")


@dataclass
class Whole:
    names: list = field(default_factory=list)
    amounts: dict = field(default_factory=dict)      # column -> one per name
    counted: bool = False                            # subjects, not amounts
    expected: np.ndarray | None = None               # adding up to one


def share_interval(count, total):
    """Wilson's 95 % confidence interval of a proportion."""
    z = sps.norm.ppf(0.975)
    share = count / total
    centre = share + z ** 2 / (2 * total)
    reach = z * np.sqrt(share * (1 - share) / total
                        + z ** 2 / (4 * total ** 2))
    return ((centre - reach) / (1 + z ** 2 / total),
            (centre + reach) / (1 + z ** 2 / total))


def goodness(counts, shares):
    """Do these counts follow these shares? (statistic, p): Pearson's
    chi-square, or for two categories the exact binomial test, which has no
    statistic."""
    counts, shares = np.asarray(counts, float), np.asarray(shares, float)
    shares = shares / shares.sum()
    if counts.size == 2:
        return np.nan, sps.binomtest(int(counts[0]), int(counts.sum()),
                                     float(shares[0])).pvalue
    expected = shares * counts.sum()
    stat = ((counts - expected) ** 2 / expected).sum()
    return stat, sps.chi2.sf(stat, counts.size - 1)


def _whole_numbers(values) -> bool:
    return bool(np.all(values >= 0) and np.all(values == np.round(values)))


def looks_counted(values) -> bool:
    """Whole numbers that do not add up to a hundred, as percentages do."""
    values = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    values = values[np.isfinite(values)]
    return bool(values.size > 1 and _whole_numbers(values)
                and values.sum() != 100)


def extract(df: pd.DataFrame, spec) -> tuple[Whole | None, str, list]:
    """(the parts, why there are none, what else to say).

    A row per part and its amount in the first Y column, or in several
    columns as many wholes; without a Y column, a row per subject, counted.
    Rows of the same name add up: they are parts of the same part.
    """
    notes: list = []
    if not spec.group or spec.group not in df.columns:
        return None, tr("Parties d'un tout : choisissez dans « Grouper par » "
                        "la colonne qui nomme les parties."), notes
    kept = df[df[spec.group].notna()].reset_index(drop=True)
    names = kept[spec.group].astype(str)
    columns = [c for c in spec.y if c in df.columns]
    if columns:
        table = kept[columns].apply(pd.to_numeric, errors="coerce")
        table = table.replace([np.inf, -np.inf], np.nan)
        if (table < 0).any(axis=None):
            return None, tr("Parties d'un tout : une valeur est négative, et "
                            "ne peut pas être une part."), notes
        sums, said = guards.counted(table, names)
        empty = [c for c in columns if not sums[c].sum() > 0]
        if empty:
            return None, tr("Parties d'un tout : le total de « {name} » est "
                            "nul.").format(name=empty[0]), notes
        notes += said
        counted = spec.parts_counts
        cells = table.to_numpy(dtype=float)
        if counted and not _whole_numbers(cells[np.isfinite(cells)]):
            counted = False
            notes.append(tr("Des effectifs sont des nombres entiers : ni "
                            "intervalle ni test sur ces valeurs."))
    else:
        sums = names.value_counts(sort=False).to_frame(spec.group)
        counted = True
        if not len(sums):
            return None, tr("Aucune donnée"), notes
    whole = Whole([str(n) for n in sums.index],
                  {str(c): sums[c].to_numpy(dtype=float) for c in sums},
                  counted)
    if spec.parts_test:
        whole.expected, problem = _expected(kept, names, whole, spec)
        if problem:
            notes.append(problem)
    return whole, "", notes


def _expected(kept, names, whole: Whole, spec):
    """The shares to compare with, or why no comparison can be made."""
    if not whole.counted:
        return None, tr("Comparer des parts à une théorie demande des "
                        "effectifs : cochez « Ce sont des effectifs » si les "
                        "valeurs comptent des sujets.")
    if len(whole.amounts) > 1:
        return None, tr("La comparaison à une répartition attendue porte sur "
                        "une seule colonne de « Valeurs Y ».")
    if len(whole.names) < 2:
        return None, tr("Il faut deux parties au moins pour les comparer à "
                        "une répartition attendue.")
    if spec.parts_expected not in kept.columns:
        return np.full(len(whole.names), 1 / len(whole.names)), ""
    given = pd.to_numeric(kept[spec.parts_expected], errors="coerce")
    if not list(spec.y):
        # a row per subject repeats the share of its category
        given = given.groupby(names, sort=False).first()
    else:
        given = given.groupby(names, sort=False).sum(min_count=1)
    shares = given.reindex(whole.names).to_numpy(dtype=float)
    if not (np.isfinite(shares).all() and (shares > 0).all()):
        return None, tr("Chaque partie doit avoir une valeur attendue "
                        "supérieure à zéro dans « {name} ».").format(
                            name=spec.parts_expected)
    return shares / shares.sum(), ""


def table(whole: Whole) -> list[dict]:
    rows = []
    for column, amounts in whole.amounts.items():
        total = amounts.sum()
        for i, (name, amount) in enumerate(zip(whole.names, amounts)):
            row = {"Colonne": column} if len(whole.amounts) > 1 else {}
            row.update({"Partie": name, ("Effectif" if whole.counted
                                         else "Valeur"):
                        int(amount) if whole.counted else float(amount),
                        "Part (%)": float(100 * amount / total)})
            if whole.counted:
                low, high = share_interval(amount, total)
                row.update({"IC95 bas": float(100 * low),
                            "IC95 haut": float(100 * high)})
            if whole.expected is not None:
                row["Attendu"] = float(whole.expected[i] * total)
            rows.append(row)
    return rows
