"""One test per row: many genes, proteins or metabolites at once.

Each row of the study - a gene - is measured in two conditions; each gets
its own test, and the p-values are corrected for their number. Thousands of
rows are ordinary here, so they are computed together, not one by one.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..i18n import tr
from . import stats as st

#: What ends the name of a replicate: "KO_2", "KO rep 2", "KO.1".
_REPLICATE = re.compile(r"[\s_.\-]*(?:rep)?[\s_.\-]*(\d+)$", re.IGNORECASE)


def condition_of(column: str) -> str:
    """The condition a column of replicates belongs to: "KO_2" -> "KO"."""
    return _REPLICATE.sub("", str(column)) or str(column)


def replicate_of(column: str) -> int:
    """Its number: "KO_2" is measured on the same subject as "WT_2"."""
    found = _REPLICATE.search(str(column))
    return int(found[1]) if found and condition_of(column) != str(column) \
        else 0


@dataclass
class Rows:
    """Every value with the row and the condition (0 or 1) it belongs to,
    and, for a paired test, the subject it was measured on."""
    names: list
    conditions: tuple
    row: np.ndarray
    side: np.ndarray
    value: np.ndarray
    subject: np.ndarray | None = None


def _numbers(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def extract(df: pd.DataFrame, spec) -> tuple[Rows | None, str]:
    """The rows and their two conditions, or why they cannot be told.

    Long tables name the row and the condition in two columns; wide ones
    have a line per row and a column per replicate, whose names say the
    condition.
    """
    columns = [c for c in spec.y if c in df.columns]
    if not columns:
        return None, tr("Tests multiples : choisissez les valeurs dans "
                        "« Valeurs Y ».")
    paired = spec.volcano_test == "paired_t"
    subject = None
    if spec.subgroup:
        if not spec.group or spec.group == spec.subgroup:
            return None, tr("Tests multiples : la colonne des lignes (gène, "
                            "protéine) va dans « Grouper par », celle des "
                            "deux conditions dans « Sous-groupe ».")
        if paired and spec.volcano_subject not in df.columns:
            return None, tr("Tests multiples appariés : choisissez dans "
                            "« Appariement » la colonne qui nomme le sujet "
                            "de chaque mesure.")
        needed = [spec.group, spec.subgroup,
                  *([spec.volcano_subject] if paired else [])]
        kept = df[df[needed].notna().all(axis=1)]
        if paired:
            subject = pd.factorize(kept[spec.volcano_subject].astype(str))[0]
        row, names = pd.factorize(kept[spec.group].astype(str))
        side, levels = pd.factorize(kept[spec.subgroup].astype(str))
        value = _numbers(kept[columns[0]])
        names = [str(n) for n in names]
        levels = [str(level) for level in levels]
    else:
        stems = [condition_of(c) for c in columns]
        levels = list(dict.fromkeys(stems))
        names = ([str(v) if pd.notna(v) else str(i + 1)
                  for i, v in enumerate(df[spec.group])]
                 if spec.group in df.columns
                 else [str(i + 1) for i in range(len(df))])
        row = np.tile(np.arange(len(df)), len(columns))
        side = np.repeat([levels.index(s) for s in stems], len(df))
        value = np.concatenate([_numbers(df[c]) for c in columns])
        if paired:
            numbers = [replicate_of(c) for c in columns]
            if len(set(zip(stems, numbers))) < len(columns):
                return None, tr(
                    "Tests multiples appariés : deux colonnes portent le "
                    "même numéro de réplicat. « KO_1 » est comparé à "
                    "« WT_1 », « KO_2 » à « WT_2 »...")
            subject = np.repeat(numbers, len(df))
    if len(levels) != 2:
        return None, tr(
            "Tests multiples : deux conditions sont attendues, {count} "
            "trouvée(s) : {names}. En format large, les colonnes d'une même "
            "condition portent le même nom suivi d'un numéro (KO_1, "
            "KO_2).").format(count=len(levels),
                             names=", ".join(levels[:6]))
    if spec.volcano_ref == levels[1]:
        levels, side = levels[::-1], 1 - side
    keep = np.isfinite(value)
    return Rows(names, tuple(levels), row[keep], side[keep],
                value[keep],
                None if subject is None else subject[keep]), ""


def _pairs_only(rows: Rows) -> Rows:
    """One value per row, subject and condition - their mean if several -
    and only the subjects measured in both."""
    if not len(rows.value):
        return rows
    table = pd.DataFrame({"row": rows.row, "subject": rows.subject,
                          "side": rows.side, "value": rows.value})
    both = table.groupby(["row", "subject", "side"])["value"].mean() \
        .unstack().reindex(columns=[0, 1]).dropna()
    row = both.index.get_level_values("row").to_numpy()
    subject = both.index.get_level_values("subject").to_numpy()
    return Rows(rows.names, rows.conditions, np.tile(row, 2),
                np.repeat([0, 1], len(both)),
                both.to_numpy().T.ravel(), np.tile(subject, 2))


def _ranks_p(rows: Rows, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mann-Whitney's U of the second condition and its p, row by row: the
    test of `stats`, made at once for all the rows of the same sizes."""
    u, p = (np.full(len(n), np.nan) for _ in range(2))
    order = np.lexsort((rows.side, rows.row))
    value, start = rows.value[order], np.concatenate(
        [[0], np.cumsum(n.sum(axis=1))]).astype(int)
    for first, second in np.unique(n[(n >= 2).all(axis=1)], axis=0):
        some = np.flatnonzero((n == (first, second)).all(axis=1))
        width = int(first + second)
        grid = value[start[some][:, None] + np.arange(width)]
        ordered = np.sort(grid, axis=1)
        ties = (np.diff(ordered, axis=1) == 0).any(axis=1)
        flat = ordered[:, 0] == ordered[:, -1]
        for tied in (False, True):
            at = (ties == tied) & ~flat
            if not at.any():
                continue
            # SciPy's own rule: counted for small samples without ties
            exact = not tied and min(first, second) <= 8
            found = sps.mannwhitneyu(
                grid[at, int(first):], grid[at, :int(first)], axis=1,
                alternative="two-sided",
                method="exact" if exact else "asymptotic")
            u[some[at]], p[some[at]] = found.statistic, found.pvalue
    return u, p


def least_p(n: np.ndarray) -> float:
    """The smallest p Mann-Whitney can give with these sizes."""
    sizes = np.unique(n[(n >= 2).all(axis=1)], axis=0)
    return min((2 / math.comb(int(a + b), int(a)) for a, b in sizes),
               default=0.0)


def tests(rows: Rows, test: str = "welch", correction: str = "fdr_bh"
          ) -> dict:
    """Arrays with one entry per row: sizes, means, difference (second
    condition minus first), log2 ratio, statistic (t, or U), degrees of
    freedom, p, adjusted p.

    A row without two values on each side, or without any scatter, has no
    test: NaN, and it does not count among the comparisons corrected for.
    """
    if test == "paired_t":
        rows = _pairs_only(rows)
    count = len(rows.names)
    cell = rows.row * 2 + rows.side
    size = np.bincount(cell, minlength=2 * count).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(cell, rows.value, 2 * count) / size
        squares = np.bincount(cell, (rows.value - mean[cell]) ** 2, 2 * count)
        n, m, ss = (a.reshape(count, 2) for a in (size, mean, squares))
        if test == "paired_t":
            pairs, half = n[:, 0], len(rows.value) // 2
            gap = rows.value[half:] - rows.value[:half]
            row = rows.row[:half]
            middle = np.bincount(row, gap, count) / pairs
            left = np.bincount(row, (gap - middle[row]) ** 2, count)
            df = pairs - 1
            error = left / df / pairs
        elif test == "student":
            df = n.sum(axis=1) - 2
            error = ss.sum(axis=1) / df * (1 / n[:, 0] + 1 / n[:, 1])
        else:
            own = ss / (n - 1) / n
            error = own.sum(axis=1)
            df = error ** 2 / (own ** 2 / (n - 1)).sum(axis=1)
        difference = m[:, 1] - m[:, 0]
        t = difference / np.sqrt(error)
        ratio = np.where((m > 0).all(axis=1), np.log2(m[:, 1] / m[:, 0]),
                         np.nan)
        # the scatter left by rounding is not scatter
        flat = error <= (1e-14 * np.abs(m).max(axis=1)) ** 2
        tested = (n >= 2).all(axis=1) & np.isfinite(t) & ~flat
        p = np.where(tested, 2 * sps.t.sf(np.abs(t), df), np.nan)
    if test == "mannwhitney":
        t, p = _ranks_p(rows, n.astype(int))
        tested, df = np.isfinite(p), np.full(count, np.nan)
    adjusted = np.full(count, np.nan)
    if tested.any():
        adjusted[tested] = st.adjust(list(p[tested]), correction)
    return {"n": n.astype(int), "mean": m, "difference": difference,
            "log2": ratio, "t": np.where(tested, t, np.nan),
            "df": np.where(tested, df, np.nan), "p": p, "p_adj": adjusted}


def table(rows: Rows, found: dict, verdict: np.ndarray,
          ratio: bool = False, test: str = "welch") -> list[dict]:
    """The rows as a table, smallest p first, the untested last.

    The ratio is given only when it is the effect asked for: of data
    already in log2, as most proteomes are, it would mean nothing."""
    first, second = rows.conditions
    order = np.lexsort((np.arange(len(rows.names)), found["p"]))
    words = {1: "hausse", -1: "baisse", 0: ""}
    return [{"Ligne": rows.names[i],
             f"n ({first})": int(found["n"][i, 0]),
             f"n ({second})": int(found["n"][i, 1]),
             f"{tr('Moyenne')} ({first})": float(found["mean"][i, 0]),
             f"{tr('Moyenne')} ({second})": float(found["mean"][i, 1]),
             "Différence": float(found["difference"][i]),
             **({"log2 du rapport": float(found["log2"][i])} if ratio
                else {}),
             **({"U": float(found["t"][i])} if test == "mannwhitney" else
                {"t": float(found["t"][i]), "ddl": float(found["df"][i])}),
             "p brut": float(found["p"][i]),
             "p ajusté": float(found["p_adj"][i]),
             "Sens": words[int(verdict[i])]} for i in order]
