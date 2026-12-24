"""What stands between odd values and a drawing that fails.

An infinity left by a division by zero, a column chosen twice, a "$" in a
title: none of them is the user's fault, and none may cost them the figure.
Each is set aside or drawn as it is written, and said.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from matplotlib import cbook
from matplotlib.mathtext import MathTextParser
from matplotlib.text import Text

from ..i18n import tr
from .checked import HUGE
from .plotspec import PlotSpec


def _measured(spec: PlotSpec) -> list[str]:
    """The columns read as numbers; one that also names things is not -
    unless only another type of plot, or an option left aside, says so."""
    names = {spec.interp_label, spec.auc_subject, spec.volcano_subject,
             spec.stats_pair_by} - {spec.x, *spec.y}
    names |= {spec.group, spec.subgroup}
    read = [spec.x, *spec.y, *spec.error_cols, spec.summary_err,
            spec.summary_low, spec.summary_n, spec.parts_expected,
            spec.interp_factor]
    return [c for c in dict.fromkeys(read) if c and c not in names]


def usable(spec: PlotSpec, df: pd.DataFrame, warnings: list
           ) -> tuple[PlotSpec, pd.DataFrame]:
    """The plot and its table without what no calculation survives."""
    if spec.group and spec.subgroup == spec.group:
        spec = replace(spec, subgroup="")
        warnings.append(tr("Le sous-groupe est la même colonne que le "
                           "groupe : il est ignoré."))
    if spec.stats_pair_by and spec.stats_pair_by in (spec.group,
                                                     spec.subgroup):
        spec = replace(spec, stats_pair_by="")
        warnings.append(tr("La colonne du sujet est aussi celle du groupe : "
                           "elle ne dit pas quelles mesures vont ensemble."))
    changed, count = {}, 0
    for name in _measured(spec):
        if name not in df.columns:
            continue
        values = pd.to_numeric(df[name], errors="coerce").to_numpy(
            dtype=float)
        beyond = np.abs(values) >= HUGE
        if beyond.any():
            changed[name] = np.where(beyond, np.nan, values)
            count += int(beyond.sum())
    if changed:
        df = df.assign(**changed)
        warnings.append(tr(
            "{count} valeur(s) infinie(s) ou démesurée(s), laissée(s) de "
            "côté : {names}").format(count=count, names=", ".join(
                tr("« {name} »").format(name=n) for n in changed)))
    return spec, df


def counted(cells: pd.DataFrame, names: pd.Series
            ) -> tuple[pd.DataFrame, list[str]]:
    """The amounts of each name, its rows added up, and what to say of the
    empty cells: a count that is missing is not a count of zero, and the
    test made with that zero is as wrong as the figure."""
    sums = cells.groupby(names, sort=False).sum(min_count=1)
    absent = [str(n) for n in sums.index[sums.isna().all(axis=1)]]
    sums = sums.dropna(how="all")
    said = []
    empty = [tr("« {column} » de {name}").format(column=column, name=name)
             for name, row in sums.iterrows() for column in sums.columns
             if np.isnan(row[column])]
    if empty:
        said.append(tr(
            "Case(s) vide(s) comptée(s) comme zéro : {cells}. Écrivez 0 si "
            "c'en est un, sinon le résultat est faux.").format(
                cells=_some(empty)))
    if absent:
        said.append(tr("Sans aucune valeur, laissé(s) de côté : {names}"
                       ).format(names=_some(absent)))
    return sums.fillna(0.0), said


def _some(names: list[str], most: int = 4) -> str:
    return ", ".join(names[:most]) + ("..." if len(names) > most else "")


def scale_problem(ax, spec: PlotSpec) -> list[str]:
    """The axes ("x", "y") asked in logarithm where nothing is positive."""
    # a message has no axes
    if not ax.axison:
        return []
    low_x, low_y = ax.dataLim.minpos
    return [name for name, asked, low in (
        ("x", spec.log_x, low_x), ("y", spec.log_y, low_y))
        if asked and not np.isfinite(low)]


_parser = MathTextParser("path")
_readable: dict[str, bool] = {}


def _reads(text: str) -> bool:
    """Whether matplotlib can read the formula between the "$"."""
    if text not in _readable:
        if len(_readable) > 2000:
            _readable.clear()
        try:
            _parser.parse(text)
            _readable[text] = True
        except Exception:
            _readable[text] = False
    return _readable[text]


def literal(text: str) -> str:
    """A text whose "$" are only dollars."""
    return text.replace("$", r"\$")


def plain_formulas(ax, warnings: list):
    """Texts whose "$...$" is no formula are drawn as they are written: a
    price or a group named "a$b" stopped the whole drawing."""
    ax.get_xticklabels(), ax.get_yticklabels()     # as they will be drawn
    for text in ax.findobj(Text):
        written = text.get_text()
        if "$" not in written or not cbook.is_math_text(written) \
                or all(_reads(line) for line in written.split("\n")):
            continue
        if text.get_wrap():       # its width is measured as a formula's
            text.set_text(literal(written))
        else:
            text.set_parse_math(False)
        message = tr("Formule illisible, écrite telle quelle : {text}"
                     ).format(text=written.replace("\n", " "))
        if message not in warnings:
            warnings.append(message)


def edges(values: np.ndarray, bins) -> np.ndarray:
    """numpy's classes; a single one for values too close to be split."""
    try:
        return np.histogram_bin_edges(values, bins=bins)
    except ValueError:
        middle = float(np.mean(values))
        half = max(abs(middle) * 1e-6, 0.5)
        return np.array([middle - half, middle + half])


def spread(values: np.ndarray, width) -> np.ndarray:
    """Values a density can be estimated from: those that hardly differ
    count as one value, drawn as a line."""
    from scipy.stats import gaussian_kde

    if np.ptp(values):
        try:
            if np.isfinite(gaussian_kde(values, width)(values[:1])).all():
                return values
        except (np.linalg.LinAlgError, ValueError):
            pass
    return np.full_like(values, values[0])
