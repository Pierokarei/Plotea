"""One t test per row: many genes, proteins or metabolites at once.

Each row of the study - a gene - is measured in two conditions; each gets
its own test, and the p-values are corrected for their number. Thousands of
rows are ordinary here, so they are computed together, not one by one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..i18n import tr
from . import stats as st

#: What ends the name of a replicate: "KO_2", "KO rep 2", "KO.1".
_REPLICATE = re.compile(r"[\s_.\-]*(?:rep)?[\s_.\-]*\d+$", re.IGNORECASE)


def condition_of(column: str) -> str:
    """The condition a column of replicates belongs to: "KO_2" -> "KO"."""
    return _REPLICATE.sub("", str(column)) or str(column)


@dataclass
class Rows:
    """Every value with the row and the condition (0 or 1) it belongs to."""
    names: list
    conditions: tuple
    row: np.ndarray
    side: np.ndarray
    value: np.ndarray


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
    if spec.subgroup:
        if not spec.group or spec.group == spec.subgroup:
            return None, tr("Tests multiples : la colonne des lignes (gène, "
                            "protéine) va dans « Grouper par », celle des "
                            "deux conditions dans « Sous-groupe ».")
        kept = df[df[[spec.group, spec.subgroup]].notna().all(axis=1)]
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
                value[keep]), ""


def t_tests(rows: Rows, test: str = "welch", correction: str = "fdr_bh"
            ) -> dict:
    """Arrays with one entry per row: sizes, means, difference (second
    condition minus first), log2 ratio, t, degrees of freedom, p, adjusted p.

    A row without two values on each side, or without any scatter, has no
    test: NaN, and it does not count among the comparisons corrected for.
    """
    count = len(rows.names)
    cell = rows.row * 2 + rows.side
    size = np.bincount(cell, minlength=2 * count).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(cell, rows.value, 2 * count) / size
        squares = np.bincount(cell, (rows.value - mean[cell]) ** 2, 2 * count)
        n, m, ss = (a.reshape(count, 2) for a in (size, mean, squares))
        if test == "student":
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
    adjusted = np.full(count, np.nan)
    if tested.any():
        adjusted[tested] = st.adjust(list(p[tested]), correction)
    return {"n": n.astype(int), "mean": m, "difference": difference,
            "log2": ratio, "t": np.where(tested, t, np.nan),
            "df": np.where(tested, df, np.nan), "p": p, "p_adj": adjusted}


def table(rows: Rows, found: dict, verdict: np.ndarray,
          ratio: bool = False) -> list[dict]:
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
             "t": float(found["t"][i]), "ddl": float(found["df"][i]),
             "p brut": float(found["p"][i]),
             "p ajusté": float(found["p_adj"][i]),
             "Sens": words[int(verdict[i])]} for i in order]
