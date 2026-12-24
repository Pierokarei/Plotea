"""The rendering engine: turn a PlotSpec + DataFrame into a matplotlib figure.

Pure matplotlib (no seaborn) so the output stays fully controllable and the
dependency list stays small. Every drawing routine honours the active Theme.
"""
from __future__ import annotations

import itertools
import unicodedata
from dataclasses import dataclass, field, replace

import matplotlib as mpl
import numpy as np
import pandas as pd

from ..i18n import tr
from . import (
    auc,
    cox,
    design,
    diagnostics,
    fitting,
    guards,
    mixed,
    multiple,
    parts,
    ranks,
    roc,
    summary,
)
from . import stats as st
from .enums import ERROR_TYPE, STATS_TEST
from .memo import recall
from .plotspec import PlotSpec
from .summary import Summary
from .themes import HATCHES, Theme, color_cycle, get_theme


@dataclass
class RenderInfo:
    """Everything the UI wants to show after a render.

    `series` are the legend/colour entities; `stat_groups` are the units that
    statistics compare. On a two-factor bar chart they differ: the colours
    follow the subgroups, the comparisons run on each category x subgroup cell.
    """
    warnings: list = field(default_factory=list)
    fits: dict = field(default_factory=dict)
    comparisons: list = field(default_factory=list)
    omnibus: tuple = ()
    descriptives: list = field(default_factory=list)
    groups: list = field(default_factory=list)      # labels of stat_groups
    series: list = field(default_factory=list)
    stat_groups: dict = field(default_factory=dict)
    stat_pairs: list | None = None                  # restrict comparisons
    anova: list = field(default_factory=list)       # two-way or within-subject
    anova_message: str = ""
    anova_title: str = "ANOVA 2 facteurs"
    outliers: list = field(default_factory=list)    # Grubbs, group by group
    contingency: list = field(default_factory=list) # odds ratio, RR, V...
    fit_comparison: object = None                  # fitting.FitComparison
    interpolations: list = field(default_factory=list)  # standard curve
    aucs: list = field(default_factory=list)        # area under the curve
    correlations: list = field(default_factory=list)  # one row per series
    friedman: dict = field(default_factory=dict)    # n, k, exact...
    multiple: list = field(default_factory=list)    # one t test per row
    volcano: dict = field(default_factory=dict)     # conditions, counts
    rocs: list = field(default_factory=list)        # ROC table
    parts: list = field(default_factory=list)       # shares of a whole
    cox: object = None                              # the Cox model, if asked
    roc_classes: list = field(default_factory=list)  # negative, positive
    test_used: str = ""          # the test that ran ("auto" resolved)
    recommendation: dict = field(default_factory=dict)  # why, in words
    diagnostics: dict = field(default_factory=dict)     # never deciding
    mixed: dict = field(default_factory=dict)       # subjects, repeated...
    estimates: list = field(default_factory=list)   # the model's means
    nested: dict = field(default_factory=dict)      # label -> {subject: v}
    nesting: dict = field(default_factory=dict)     # the nested model
    subjects: int = 0            # before-after: subjects drawn as lines
    agreement: list = field(default_factory=list)   # Bland-Altman rows
    bland_altman: dict = field(default_factory=dict)
    heatmap: dict = field(default_factory=dict)     # rows, cols, settings
    broken: bool = False         # drawn on two axes, the Y axis cut
    summaries: dict = field(default_factory=dict)   # label -> Summary
    error_shown: str = ""        # what the bars show, when not what was asked


# --------------------------------------------------------------------------
# Data shaping
# --------------------------------------------------------------------------
def _num(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def extract_groups(df: pd.DataFrame, spec: PlotSpec
                   ) -> dict[str, np.ndarray]:
    """Categorical plots: label -> raw values.

    Two supported layouts: long (a grouping column + one value column) and
    wide (one column per group).
    """
    out: dict[str, np.ndarray] = {}
    if spec.group and spec.group in df.columns and spec.y:
        value_col = spec.y[0]
        if value_col not in df.columns:
            return out
        for key, sub in df.groupby(spec.group, sort=False):
            arr = _num(sub[value_col])
            arr = arr[np.isfinite(arr)]
            if arr.size:
                out[str(key)] = arr
        return out
    for col in spec.y:
        if col in df.columns:
            arr = _num(df[col])
            arr = arr[np.isfinite(arr)]
            if arr.size:
                out[str(col)] = arr
    return out


def extract_nested(df: pd.DataFrame, spec: PlotSpec
                   ) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    """Two-factor layout: categories on X, one series per subgroup."""
    value_col = spec.y[0] if spec.y else ""
    if not (spec.group and spec.subgroup and value_col in df.columns):
        return [], {}
    cats = [str(c) for c in pd.unique(df[spec.group].dropna())]
    subs = [str(s) for s in pd.unique(df[spec.subgroup].dropna())]
    table: dict[str, dict[str, np.ndarray]] = {s: {} for s in subs}
    for (cat, sub), chunk in df.groupby([spec.group, spec.subgroup],
                                        sort=False):
        arr = _num(chunk[value_col])
        arr = arr[np.isfinite(arr)]
        table.setdefault(str(sub), {})[str(cat)] = arr
    return cats, table


def extract_summaries(df: pd.DataFrame, spec: PlotSpec
                      ) -> tuple[list[str], list[str], dict, str]:
    """Means already computed: (categories, subgroups, cells, problem).

    `cells` maps (category, subgroup) to a Summary, the subgroup being ""
    with one factor. A group on two rows has two means and no way to tell
    which is right: that is said rather than settled.
    """
    if not (spec.group and spec.y):
        return [], [], {}, tr(
            "Moyennes déjà calculées : choisissez la colonne des noms de "
            "groupes dans « Grouper par » et celle des moyennes dans "
            "« Valeurs Y ».")
    keys = [spec.group] + ([spec.subgroup] if spec.subgroup else [])
    rows = df[df[keys].notna().all(axis=1)]
    means = _num(rows[spec.y[0]])
    blank = np.full(len(rows), np.nan)
    errors, lows, sizes = (
        _num(rows[c]) if c and c in df.columns else blank
        for c in (spec.summary_err, spec.summary_low, spec.summary_n))
    cells: dict = {}
    for i in np.flatnonzero(np.isfinite(means)):
        cat = str(rows[spec.group].iloc[i])
        sub = str(rows[spec.subgroup].iloc[i]) if spec.subgroup else ""
        if (cat, sub) in cells:
            return [], [], {}, tr(
                "Moyennes déjà calculées : « {name} » est sur plusieurs "
                "lignes, une seule est attendue par groupe. Si ce sont des "
                "mesures, décochez cette option.").format(
                    name=cat + (CELL_SEP + sub if sub else ""))
        cells[cat, sub] = (
            Summary.within(means[i], lows[i], errors[i], sizes[i])
            if spec.uses_limits else
            Summary.given(means[i], errors[i], spec.summary_kind, sizes[i]))
    return (list(dict.fromkeys(c for c, _ in cells)),
            list(dict.fromkeys(s for _, s in cells)), cells, "")


def _error_kind(spec: PlotSpec, summaries, info: RenderInfo) -> str:
    """What the bars of these summaries can show: what is asked for if
    every group has it, else what was given - the same for every bar."""
    wanted = spec.error_type
    drawn = [s for s in summaries if np.isfinite(s.error(spec.summary_kind))]
    if wanted == "none" or not (drawn or spec.uses_limits) \
            or not spec.uses_limits and all(np.isfinite(s.error(wanted)) for s in drawn):
        return wanted
    given = spec.summary_kind
    info.error_shown = given
    if spec.uses_limits:
        # nothing else can be drawn, and no one asked for anything else
        odd = sum(not np.isfinite(s.high) for s in summaries)
        if odd:
            info.warnings.append(tr(
                "{count} groupe(s) sans barre d'erreur : il faut deux "
                "limites, de part et d'autre de la moyenne.").format(
                    count=odd))
        return given
    info.warnings.append(tr(
        "Barres d'erreur : {wanted} ne se calcule pas à partir de ces "
        "résumés ; {given} est montré, tel que saisi.").format(
            wanted=tr(ERROR_TYPE.label(wanted)),
            given=tr(ERROR_TYPE.label(given))))
    return given


def _centre(item) -> float:
    if isinstance(item, Summary):
        return item.mean
    return float(item.mean()) if item.size else np.nan


def _reach(item, kind: str) -> tuple[float, float]:
    """Error below and above the mean; NaN draws none, where 0 would draw a
    group measured without any error."""
    if isinstance(item, Summary):
        return item.reach(kind)
    return st.error_value(item, kind)


def _peak(item, high: float, spec: PlotSpec, subjects=None) -> float:
    """The highest thing drawn over a bar, for the brackets to clear."""
    top = _centre(item) + (high if np.isfinite(high) else 0.0)
    if isinstance(item, Summary) or not spec.show_points:
        return top
    if subjects:
        item = np.concatenate(list(subjects.values()))
    return max(top, float(item.max()))


#: How a category / subgroup cell is labelled in the stats tables.
CELL_SEP = " / "

#: Above this many points, a series is rasterised inside the vector output:
#: the file stays small and the figure still draws quickly.
RASTER_THRESHOLD = 5000

#: Individual points stop being legible long before this, and drawing every
#: one of them is what makes a large table feel slow.
MAX_OVERLAY_POINTS = 2000

#: A density estimate does not need the whole population.
MAX_KDE_SAMPLES = 20000


def _subsample(values: np.ndarray, limit: int, seed: int = 12345):
    """A fixed random subset, so the preview never jitters between renders."""
    if values.size <= limit:
        return values, False
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(values, limit, replace=False)), True


def extract_paired(df: pd.DataFrame, spec: PlotSpec) -> dict | None:
    """Subject-aligned values: {group: {subject: value}}, or None.

    Long format needs an explicit pairing column, because the row order of one
    group says nothing about the row order of another. Wide format falls back
    to the table row, which is exactly what pairing means there.
    """
    key_col = spec.stats_pair_by
    if spec.group and spec.group in df.columns and spec.y:
        value_col = spec.y[0]
        if (not key_col or key_col not in df.columns
                or value_col not in df.columns):
            return None
        return {str(label): _per_subject(sub[key_col], _num(sub[value_col]))
                for label, sub in df.groupby(spec.group, sort=False)}

    cols = [c for c in spec.y if c in df.columns]
    if len(cols) < 2:
        return None
    subjects = (df[key_col] if key_col and key_col in df.columns
                else pd.Series(range(len(df))))
    return {c: _per_subject(subjects, _num(df[c])) for c in cols}


def _per_subject(subjects, values) -> dict:
    """{subject: value}: the mean of a subject measured several times, so
    that no measure is lost and none counts as another subject. A row that
    names no subject belongs to none."""
    table = pd.DataFrame({"s": list(subjects), "v": values}).dropna(
        subset=["s"])
    if not table["s"].duplicated().any():
        return {str(s): float(v) for s, v in zip(table["s"], table["v"])}
    return {str(s): float(v) for s, v
            in table.groupby("s", sort=False)["v"].mean().items()}


def extract_cells(df: pd.DataFrame, spec: PlotSpec) -> dict | None:
    """Two crossed factors: {(group, subgroup): {subject: value}}."""
    needed = (spec.group, spec.subgroup, spec.stats_pair_by,
              spec.y[0] if spec.y else "")
    if not all(c and c in df.columns for c in needed):
        return None
    return {(str(a), str(b)): _per_subject(
                sub[spec.stats_pair_by], _num(sub[spec.y[0]]))
            for (a, b), sub in df.groupby([spec.group, spec.subgroup],
                                          sort=False)}


def extract_subjects(df: pd.DataFrame, spec: PlotSpec) -> dict:
    """Several measures of each subject: {group: {subject: its measures}},
    the group being "category / subgroup" with two factors. A measure that
    names no subject belongs to none, and is left out."""
    key = spec.stats_pair_by
    if key not in df.columns:
        return {}

    def split(part, column):
        table = pd.DataFrame({"s": part[key], "v": _num(part[column])})
        table = table.dropna()
        return {name: v.to_numpy() for name, v in table["v"].groupby(
            table["s"].astype(str), sort=False)}

    if spec.group in df.columns and spec.y:
        two = bool(spec.subgroup) and spec.plot_type == "bar"
        factors = [spec.group, spec.subgroup] if two else spec.group
        found = {CELL_SEP.join(map(str, name)) if two else str(name):
                 split(part, spec.y[0])
                 for name, part in df.groupby(factors, sort=False)}
    else:
        found = {str(c): split(df, c) for c in spec.y if c in df.columns}
    return {name: subjects for name, subjects in found.items() if subjects}


def _units(subjects: dict) -> np.ndarray:
    """One value per subject, the mean of its measures."""
    return np.array([v.mean() for v in subjects.values()])


def _nest(df: pd.DataFrame, spec: PlotSpec, info: RenderInfo) -> dict:
    """The measures by subject, and what is worth saying of them."""
    info.nested = extract_subjects(df, spec)
    values = [c for c in (spec.y[:1] if spec.group else spec.y)
              if c in df.columns]
    lost = sum(int(np.isfinite(_num(df[c])[df[spec.stats_pair_by].isna()]
                               ).sum()) for c in values)
    if lost:
        info.warnings.append(tr(
            "{count} mesure(s) sans nom de sujet, laissée(s) de côté."
        ).format(count=lost))
    return info.nested


def _warn_of_replicates(df: pd.DataFrame, spec: PlotSpec, info,
                        crossed: bool = False):
    """Say it when a subject has several values where one is expected."""
    if not spec.stats_pair_by or spec.stats_pair_by not in df.columns:
        return
    long = spec.group and spec.group in df.columns
    keys = ([spec.group] if long else []) + (
        [spec.subgroup] if crossed else []) + [spec.stats_pair_by]
    values = [c for c in (spec.y[:1] if long else spec.y) if c in df.columns]
    if not values:
        return
    known = np.any([np.isfinite(_num(df[c])) for c in values], axis=0)
    rows = df.loc[known, keys].dropna()
    count = int((rows.groupby(keys, sort=False).size() > 1).sum())
    if count:
        text = tr("{count} fois, un même sujet a plusieurs valeurs dans une "
                  "même condition : leur moyenne est utilisée.").format(
                      count=count)
        if text not in info.warnings:
            info.warnings.append(text)


@dataclass
class XYSeries:
    label: str
    x: np.ndarray
    y: np.ndarray
    err_low: np.ndarray | None = None
    err_high: np.ndarray | None = None


def extract_xy(df: pd.DataFrame, spec: PlotSpec) -> list[XYSeries]:
    """Line/scatter series, aggregating replicates sharing the same X."""
    series: list[XYSeries] = []
    aggregate = spec.error_type != "none" and spec.plot_type == "line"

    def build(label, xv, yv, err_col=None):
        mask = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[mask], yv[mask]
        if xv.size == 0:
            return None
        if err_col is not None:
            ev = err_col[mask]
            order = np.argsort(xv)
            return XYSeries(label, xv[order], yv[order], ev[order], ev[order])
        if aggregate and np.unique(xv).size < xv.size:
            xs, means, lo, hi = [], [], [], []
            for ux in np.unique(xv):
                vals = yv[xv == ux]
                e = st.error_value(vals, spec.error_type)
                xs.append(ux)
                means.append(float(vals.mean()))
                lo.append(e[0])
                hi.append(e[1])
            return XYSeries(label, np.array(xs), np.array(means),
                            np.array(lo), np.array(hi))
        order = np.argsort(xv)
        return XYSeries(label, xv[order], yv[order])

    if spec.group and spec.group in df.columns and spec.y:
        ycol = spec.y[0]
        if ycol not in df.columns:
            return series
        for key, sub in df.groupby(spec.group, sort=False):
            xv = (_num(sub[spec.x]) if spec.x in sub.columns
                  else np.arange(len(sub), dtype=float))
            s = build(str(key), xv, _num(sub[ycol]))
            if s:
                series.append(s)
        return series

    xv = (_num(df[spec.x]) if spec.x in df.columns
          else np.arange(len(df), dtype=float))
    for i, col in enumerate(spec.y):
        if col not in df.columns:
            continue
        err = None
        if i < len(spec.error_cols):
            ec = spec.error_cols[i]
            if ec and ec in df.columns:
                err = _num(df[ec])
        s = build(str(col), xv.copy(), _num(df[col]), err)
        if s:
            series.append(s)
    return series


# --------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------
def _beeswarm(values: np.ndarray, center: float, width: float,
              point_size: float) -> np.ndarray:
    """Cheap beeswarm: bin on Y, spread ties symmetrically around center."""
    if values.size == 0:
        return np.array([])
    order = np.argsort(values)
    sorted_v = values[order]
    span = float(np.ptp(sorted_v)) or 1.0
    nbins = max(int(np.sqrt(values.size) * 3), 6)
    bin_h = span / nbins
    offsets = np.zeros(values.size)
    bins: dict[int, int] = {}
    for i, v in enumerate(sorted_v):
        b = int((v - sorted_v[0]) / bin_h) if bin_h else 0
        k = bins.get(b, 0)
        bins[b] = k + 1
        step = width / max(np.sqrt(values.size), 3)
        sign = 1 if k % 2 else -1
        offsets[i] = center + sign * step * ((k + 1) // 2)
    out = np.empty_like(offsets)
    out[order] = offsets
    return out


def _point_positions(values: np.ndarray, center: float, spec: PlotSpec,
                     rng: np.random.Generator) -> np.ndarray:
    style = spec.point_style
    if style == "aligned":
        return np.full(values.size, center)
    if style == "swarm":
        return _beeswarm(values, center, spec.jitter_width * 2, spec.point_size)
    return center + rng.uniform(-spec.jitter_width, spec.jitter_width,
                                values.size)


def _lighten(color: str, amount: float = 0.55) -> tuple:
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


#: Y axis title of a histogram, by statistic; it ends up in the exported
#: figure, so it is translated where it is drawn.
HIST_LABELS = {"count": "Effectif", "density": "Densité",
               "probability": "Probabilité", "percent": "Pourcentage (%)"}


def _no_data(ax, message: str = ""):
    """Say so on the figure rather than letting an empty array explode."""
    ax.text(0.5, 0.5, message or tr("Aucune donnée à tracer"),
            ha="center", va="center", wrap=True,
            transform=ax.transAxes, color="#999999")
    ax.set_axis_off()
    return {}, {}


def _orient(spec: PlotSpec) -> str:
    return "horizontal" if spec.lies_flat else "vertical"


def _sizes(spec: PlotSpec, theme: Theme) -> dict:
    return {
        "lw": spec.line_width or theme.linewidth,
        "ms": spec.marker_size or theme.marker_size,
        "ps": (spec.point_size or theme.marker_size * 0.8) ** 2,
        "cap": spec.error_capsize or theme.capsize,
    }


def _colors(spec: PlotSpec, theme: Theme, labels: list[str]) -> list[str]:
    palette = spec.palette or theme.palette
    base = color_cycle(palette, len(labels))
    return [spec.custom_colors.get(lab, base[i]) for i, lab in
            enumerate(labels)]


# --------------------------------------------------------------------------
# Significance brackets
# --------------------------------------------------------------------------
def draw_brackets(ax, comparisons, positions: dict[str, float],
                  tops: dict[str, float], spec: PlotSpec, theme: Theme):
    """Stack significance brackets beyond the data without overlapping:
    above upright bars, to the right of those lying flat."""
    comps = [c for c in comparisons
             if c.a in positions and c.b in positions]
    if spec.stats_hide_ns:
        comps = [c for c in comps if c.p_adj < 0.05]
    if not comps:
        return
    comps.sort(key=lambda c: abs(positions[c.a] - positions[c.b]))

    flat = spec.lies_flat
    y0, y1 = ax.get_xlim() if flat else ax.get_ylim()
    span = (y1 - y0) or 1.0
    gap = spec.stats_bracket_gap * span
    baseline = max(tops.values()) if tops else y1
    occupied: list[tuple[float, float, float]] = []   # x0, x1, level y

    # Height the stars actually occupy in data units. Measuring it beats
    # guessing: on a short axes the label is a large share of the range, and
    # a fixed allowance lets it collide with the bracket stacked above.
    text_height = gap
    try:
        bbox = ax.get_window_extent()
        room = bbox.width if flat else bbox.height
        if room > 0:
            pixels = theme.base_size * ax.figure.get_dpi() / 72.0
            text_height = span * pixels / room
    except Exception:
        pass
    # the names of the groups, not laid out yet, will narrow a flat axis
    clearance = text_height * (1.4 if flat else 1.25)

    for comp in comps:
        xa, xb = sorted((positions[comp.a], positions[comp.b]))
        local = max(baseline, tops.get(comp.a, y0), tops.get(comp.b, y0))
        level = local + gap
        for ox0, ox1, oy in occupied:
            if not (xb < ox0 - 1e-9 or xa > ox1 + 1e-9):
                level = max(level, oy)
        h = gap * 0.28
        path = [xa, xa, xb, xb], [level, level + h, level + h, level]
        where = (xa + xb) / 2, level + h * 1.05
        # lying flat, the text is turned with the bracket: its foot on it
        turned = dict(ha="left", va="center", rotation=270) if flat else \
            dict(ha="center", va="bottom")
        ax.plot(*(path[::-1] if flat else path),
                lw=theme.spine_width, color="black",
                solid_joinstyle="miter", clip_on=False, zorder=20)
        ax.text(*(where[::-1] if flat else where),
                st.format_p(comp.p_adj, spec.stats_format), **turned,
                fontsize=theme.base_size, clip_on=False, zorder=21)
        occupied.append((xa, xb, level + h + clearance))

    top_needed = max(o[2] for o in occupied) + gap * 0.4
    if top_needed > y1:
        (ax.set_xlim if flat else ax.set_ylim)(y0, top_needed)


# --------------------------------------------------------------------------
# Plot types
# --------------------------------------------------------------------------
def _draw_points_overlay(ax, values, center, color, spec, theme, rng,
                         sizes, horizontal=False, info=None,
                         limit=MAX_OVERLAY_POINTS):
    if not spec.show_points or spec.point_style == "none" or values.size == 0:
        return
    values, trimmed = _subsample(values, limit)
    if trimmed and info is not None:
        message = tr("Nuage limité à {count} points par groupe pour "
                     "l'affichage ; les statistiques utilisent tout.").format(
                         count=MAX_OVERLAY_POINTS)
        if message not in info.warnings:
            info.warnings.append(message)
    pos = _point_positions(values, center, spec, rng)
    edge = "white" if spec.point_edge else "none"
    raster = values.size > RASTER_THRESHOLD
    if horizontal:
        ax.scatter(values, pos, s=sizes["ps"], facecolor=color,
                   edgecolor=edge, linewidth=theme.spine_width * 0.7,
                   alpha=spec.point_alpha, zorder=6, clip_on=False,
                   rasterized=raster)
    else:
        ax.scatter(pos, values, s=sizes["ps"], facecolor=color,
                   edgecolor=edge, linewidth=theme.spine_width * 0.7,
                   alpha=spec.point_alpha, zorder=6, clip_on=False,
                   rasterized=raster)


#: Side of a subject's measures, and of its mean, against that of a point;
#: how far a measure strays from the middle of its strip, in strips; how
#: much paler it is than a point.
MEASURE_SIZE, SUBJECT_SIZE = 0.7, 1.5
STRAY, PALE = 0.32, 0.6


def _draw_subjects(ax, subjects: dict, center, width, color, spec, theme, rng,
                   sizes, horizontal=False, info=None):
    """The measures of each subject side by side, its mean over them: what
    was measured and what is compared, told apart at a glance."""
    if not spec.show_points or spec.point_style == "none" or not subjects:
        return
    step = width / len(subjects)
    close = replace(spec, jitter_width=min(spec.jitter_width, step * STRAY),
                    point_alpha=spec.point_alpha * PALE, point_edge=False)
    small = {**sizes, "ps": sizes["ps"] * MEASURE_SIZE ** 2}
    places = center + (np.arange(len(subjects))
                       - (len(subjects) - 1) / 2) * step
    for place, values in zip(places, subjects.values()):
        _draw_points_overlay(ax, values, place, color, close, theme, rng,
                             small, horizontal, info,
                             max(MAX_OVERLAY_POINTS // len(subjects), 20))
    at = (_units(subjects), places)
    ax.scatter(*(at if horizontal else at[::-1]),
               s=sizes["ps"] * SUBJECT_SIZE ** 2, facecolor=color,
               edgecolor="white", linewidth=theme.spine_width, zorder=7,
               clip_on=False)


def draw_bar(ax, df, spec, theme, info):
    summed = {}
    kind = spec.error_type
    if spec.uses_summary:
        cats, subs, cells, problem = extract_summaries(df, spec)
        if problem or not cells:
            if problem:
                info.warnings.append(problem)
            return _no_data(ax, problem)
        kind = _error_kind(spec, cells.values(), info)
        if spec.subgroup:
            table = {sub: {cat: cells[cat, sub] for cat in cats
                           if (cat, sub) in cells} for sub in subs}
        else:
            summed = {cat: item for (cat, _), item in cells.items()}
            cats, table = [], {}
    else:
        cats, table = extract_nested(df, spec)
    if spec.is_nested:
        _nest(df, spec, info)
        table = {sub: {cat: _units(info.nested[f"{cat}{CELL_SEP}{sub}"])
                       for cat in row if f"{cat}{CELL_SEP}{sub}"
                       in info.nested} for sub, row in table.items()}
    rng = np.random.default_rng(12345)
    sizes = _sizes(spec, theme)
    positions: dict[str, float] = {}
    tops: dict[str, float] = {}

    if cats and table:                       # grouped bars, two factors
        subs = list(table)
        colors = _colors(spec, theme, subs)
        n = len(subs)
        width = spec.bar_width / max(n, 1)
        base = np.arange(len(cats), dtype=float)
        cells: dict = {}
        nothing = np.array([])
        for si, sub in enumerate(subs):
            offs = base - spec.bar_width / 2 + width * (si + 0.5)
            means, unders, errs = [], [], []
            for ci, cat in enumerate(cats):
                vals = table[sub].get(cat, nothing)
                lo, hi = _reach(vals, kind)
                means.append(_centre(vals))
                unders.append(lo)
                errs.append(hi)
                if isinstance(vals, Summary) or vals.size:
                    # each cell is a comparable unit: keep it addressable so
                    # significance brackets can be drawn between two bars
                    key = f"{cat}{CELL_SEP}{sub}"
                    if key in info.nested:
                        _draw_subjects(ax, info.nested[key], offs[ci],
                                       width * 0.86, "#3A3A3A", spec, theme,
                                       rng, sizes, info=info)
                    elif not isinstance(vals, Summary):
                        _draw_points_overlay(ax, vals, offs[ci], "#3A3A3A",
                                             spec, theme, rng, sizes,
                                             info=info)
                    cells[key] = vals
                    positions[key] = float(offs[ci])
                    tops[key] = _peak(vals, hi, spec, info.nested.get(key))
            ax.bar(offs, means, width * 0.92, label=sub, color=colors[si],
                   edgecolor="black" if spec.bar_edge else "none",
                   linewidth=theme.spine_width if spec.bar_edge else 0,
                   alpha=spec.alpha, zorder=2,
                   hatch=HATCHES[si % len(HATCHES)] if spec.monochrome_hatch
                   else None)
            if kind != "none":
                yerr = [np.zeros(len(cats)) if spec.error_direction == "up"
                        else unders, errs]
                ax.errorbar(offs, means, yerr=yerr, fmt="none", ecolor="black",
                            elinewidth=theme.spine_width,
                            capsize=sizes["cap"], zorder=5)
        ax.set_xticks(base)
        ax.set_xticklabels(cats)
        # compare subgroups inside each category: the comparison a two-factor
        # design is drawn for, and the only one whose brackets stay local
        info.stat_pairs = [
            (f"{cat}{CELL_SEP}{a}", f"{cat}{CELL_SEP}{b}")
            for cat in cats for a, b in itertools.combinations(subs, 2)]
        info.series = subs
        design = {(cat, sub): table[sub].get(cat, nothing)
                  for cat in cats for sub in subs}
        if spec.uses_summary:
            info.summaries = cells
            # a cell without SD or size has a mean the model cannot weigh:
            # left out, the effects would be those of another design
            design = {key: s.stand_in() if isinstance(s, Summary)
                      and s.testable else nothing
                      for key, s in design.items()}
            if not all(v.size for v in design.values()):
                info.anova_message = tr(
                    "ANOVA à deux facteurs : il manque un SD ou un effectif.")
                return positions, tops
        else:
            info.stat_groups = cells
        info.anova, info.anova_message = recall(
            st.two_way_anova, design, spec.group or "Facteur A",
            spec.subgroup or "Facteur B")
        if spec.stats_enabled and spec.stats_test != "mixed" \
                and info.anova_message and not info.anova:
            info.warnings.append(info.anova_message)
        return positions, tops

    groups = summed or ({name: _units(v) for name, v in info.nested.items()}
                        if spec.is_nested else extract_groups(df, spec))
    info.groups = list(groups)
    info.series = list(groups)
    if summed:
        info.summaries = summed
    else:
        info.stat_groups = groups
    labels = list(groups)
    if not labels:
        return _no_data(ax)
    colors = _colors(spec, theme, labels)
    pos = np.arange(len(labels), dtype=float)
    means, lows, highs = [], [], []
    for lab in labels:
        means.append(_centre(groups[lab]))
        lo, hi = _reach(groups[lab], kind)
        lows.append(lo)
        highs.append(hi)

    horiz = spec.lies_flat
    hatches = [HATCHES[i % len(HATCHES)] for i in range(len(labels))] \
        if spec.monochrome_hatch else [None] * len(labels)
    err = None
    if kind != "none":
        err = ([np.zeros(len(labels)), highs] if spec.error_direction == "up"
               else [lows, highs])

    if horiz:
        ax.barh(pos, means, spec.bar_width, color=colors,
                edgecolor="black" if spec.bar_edge else "none",
                linewidth=theme.spine_width if spec.bar_edge else 0,
                alpha=spec.alpha, zorder=2, hatch=hatches)
        if err is not None:
            ax.errorbar(means, pos, xerr=err, fmt="none", ecolor="black",
                        elinewidth=theme.spine_width, capsize=sizes["cap"],
                        zorder=5)
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
    else:
        ax.bar(pos, means, spec.bar_width, color=colors,
               edgecolor="black" if spec.bar_edge else "none",
               linewidth=theme.spine_width if spec.bar_edge else 0,
               alpha=spec.alpha, zorder=2, hatch=hatches)
        if err is not None:
            ax.errorbar(pos, means, yerr=err, fmt="none", ecolor="black",
                        elinewidth=theme.spine_width, capsize=sizes["cap"],
                        zorder=5)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)

    for i, lab in enumerate(labels):
        if lab in info.nested:
            _draw_subjects(ax, info.nested[lab], pos[i],
                           spec.bar_width * 0.86, "#2B2B2B", spec, theme,
                           rng, sizes, horiz, info)
        elif not summed:
            _draw_points_overlay(ax, groups[lab], pos[i], "#2B2B2B", spec,
                                 theme, rng, sizes, horizontal=horiz,
                                 info=info)
        positions[lab] = pos[i]
        tops[lab] = _peak(groups[lab], highs[i], spec,
                          info.nested.get(lab))

    if spec.connect_means and not horiz:
        ax.plot(pos, means, color="black", lw=theme.linewidth,
                marker="", zorder=7)
    if spec.y_from_zero and not horiz:
        ax.set_ylim(bottom=min(0.0, float(np.nanmin(means)) * 1.1))
    return positions, tops


def _style_box(bp, colors, theme, spec):
    for i, patch in enumerate(bp["boxes"]):
        c = colors[i % len(colors)]
        patch.set_facecolor(_lighten(c, 0.55))
        patch.set_edgecolor(c)
        patch.set_linewidth(theme.spine_width * 1.2)
        patch.set_alpha(spec.alpha)
        if spec.monochrome_hatch:
            patch.set_hatch(HATCHES[i % len(HATCHES)])
    for key in ("whiskers", "caps"):
        for i, item in enumerate(bp[key]):
            item.set_color(colors[(i // 2) % len(colors)])
            item.set_linewidth(theme.spine_width)
    for i, med in enumerate(bp["medians"]):
        med.set_color("black")
        med.set_linewidth(theme.spine_width * 1.6)
    for i, fl in enumerate(bp.get("fliers", [])):
        fl.set_marker("o")
        fl.set_markersize(theme.marker_size * 0.6)
        fl.set_markerfacecolor("none")
        fl.set_markeredgecolor(colors[i % len(colors)])
        fl.set_markeredgewidth(theme.spine_width)


def _spread_out(df, spec, info) -> dict:
    """The values a box or a violin shows: every measure. What is compared
    is the subject, when it was measured several times."""
    if spec.is_nested:
        groups = {name: np.concatenate(list(subjects.values()))
                  for name, subjects in _nest(df, spec, info).items()}
        info.stat_groups = {name: _units(subjects)
                            for name, subjects in info.nested.items()}
    else:
        groups = info.stat_groups = extract_groups(df, spec)
    info.groups = list(groups)
    info.series = list(groups)
    return groups


def _overlay(ax, label, values, center, color, spec, theme, rng, sizes, info):
    """The points over a box or a violin, by subject if there are any."""
    if label in info.nested:
        _draw_subjects(ax, info.nested[label], center, spec.box_width * 0.86,
                       color, spec, theme, rng, sizes, spec.lies_flat, info)
    else:
        _draw_points_overlay(ax, values, center, color, spec, theme, rng,
                             sizes, horizontal=spec.lies_flat, info=info)


def draw_box(ax, df, spec, theme, info):
    groups = _spread_out(df, spec, info)
    labels = list(groups)
    if not labels:
        return _no_data(ax)
    colors = _colors(spec, theme, labels)
    data = [groups[key] for key in labels]
    pos = np.arange(len(labels), dtype=float)
    rng = np.random.default_rng(12345)
    sizes = _sizes(spec, theme)

    bp = ax.boxplot(data, positions=pos, widths=spec.box_width,
                    patch_artist=True, notch=spec.notch,
                    showfliers=spec.show_outliers and not spec.show_points,
                    orientation=_orient(spec), zorder=3,
                    medianprops={}, manage_ticks=False)
    _style_box(bp, colors, theme, spec)

    positions, tops = {}, {}
    for i, lab in enumerate(labels):
        _overlay(ax, lab, groups[lab], pos[i], colors[i], spec, theme, rng,
                 sizes, info)
        positions[lab] = pos[i]
        tops[lab] = float(np.max(groups[lab]))

    if spec.lies_flat:
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
    if spec.connect_means and not spec.lies_flat:
        ax.plot(pos, [float(np.mean(info.stat_groups[key]))
                      for key in labels],
                color="black", lw=theme.linewidth, zorder=7)
    return positions, tops


def draw_violin(ax, df, spec, theme, info):
    groups = _spread_out(df, spec, info)
    labels = list(groups)
    if not labels:
        return _no_data(ax)
    colors = _colors(spec, theme, labels)
    data = [groups[key] for key in labels]
    pos = np.arange(len(labels), dtype=float)
    rng = np.random.default_rng(12345)
    sizes = _sizes(spec, theme)

    kwargs = dict(positions=pos, widths=spec.box_width, showextrema=False,
                  showmeans=False, showmedians=False,
                  orientation=_orient(spec),
                  side={"left": "low", "right": "high"}.get(
                      spec.violin_side, "both"))
    if spec.violin_bw:
        kwargs["bw_method"] = spec.violin_bw
    parts = ax.violinplot([guards.spread(v, spec.violin_bw or None)
                           for v in data], **kwargs)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(_lighten(colors[i], 0.45))
        body.set_edgecolor(colors[i])
        body.set_linewidth(theme.spine_width)
        body.set_alpha(spec.alpha if spec.alpha < 1 else 0.85)

    inner = spec.violin_inner
    if inner == "box":
        bp = ax.boxplot(data, positions=pos, widths=spec.box_width * 0.18,
                        patch_artist=True, showfliers=False,
                        orientation=_orient(spec), manage_ticks=False,
                        zorder=5)
        for patch in bp["boxes"]:
            patch.set_facecolor("black")
            patch.set_edgecolor("black")
        for key in ("whiskers", "caps"):
            for item in bp[key]:
                item.set_color("black")
                item.set_linewidth(theme.spine_width)
        for med in bp["medians"]:
            med.set_color("white")
            med.set_linewidth(theme.spine_width * 1.4)
    elif inner == "quartiles":
        for i, vals in enumerate(data):
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            if spec.lies_flat:
                ax.plot([q1, q3], [pos[i]] * 2, color="black",
                        lw=theme.spine_width * 2.6, zorder=5)
                ax.scatter([med], [pos[i]], color="white", s=sizes["ps"] * 0.6,
                           zorder=6, edgecolor="black",
                           linewidth=theme.spine_width)
            else:
                ax.plot([pos[i]] * 2, [q1, q3], color="black",
                        lw=theme.spine_width * 2.6, zorder=5)
                ax.scatter([pos[i]], [med], color="white", s=sizes["ps"] * 0.6,
                           zorder=6, edgecolor="black",
                           linewidth=theme.spine_width)

    positions, tops = {}, {}
    for i, lab in enumerate(labels):
        if inner == "points" or spec.show_points:
            _overlay(ax, lab, groups[lab], pos[i], colors[i], spec, theme,
                     rng, sizes, info)
        positions[lab] = pos[i]
        tops[lab] = float(np.max(groups[lab]))

    if spec.lies_flat:
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
    return positions, tops


def draw_histogram(ax, df, spec, theme, info):
    groups = extract_groups(df, spec)
    info.groups = list(groups)
    info.series = list(groups)
    info.stat_groups = groups
    labels = list(groups)
    if not labels:
        return _no_data(ax)
    colors = _colors(spec, theme, labels)
    allv = np.concatenate([groups[key] for key in labels])
    bins = ("auto" if spec.bins_auto else
            np.linspace(allv.min(), allv.max(), max(spec.bins, 2) + 1))
    # "Densité" is matplotlib's density; the two relative modes are obtained
    # with per-observation weights so the bin heights stay comparable.
    density = spec.hist_stat == "density"
    histtype = "step" if spec.hist_step else "bar"

    for i, lab in enumerate(labels):
        vals = groups[lab]
        w = None
        if spec.hist_stat == "percent":
            w = np.full(vals.size, 100.0 / vals.size)
        elif spec.hist_stat == "probability":
            w = np.full(vals.size, 1.0 / vals.size)
        # numpy chooses no number of classes for weighted values: the
        # classes first, from the values alone
        edges = guards.edges(vals, bins)
        ax.hist(vals, bins=edges, density=density, weights=w, label=lab,
                color=colors[i], alpha=spec.alpha if len(labels) == 1
                else min(spec.alpha, 0.6),
                edgecolor="black" if histtype == "bar" else colors[i],
                linewidth=theme.spine_width, histtype=histtype,
                cumulative=spec.hist_cumulative, zorder=2 + i,
                hatch=HATCHES[i % len(HATCHES)] if spec.monochrome_hatch
                else None)
        if spec.hist_kde and vals.size > 2:
            try:
                from scipy.stats import gaussian_kde
                sample, _ = _subsample(vals, MAX_KDE_SAMPLES)
                kde = gaussian_kde(sample)
                xs = np.linspace(vals.min(), vals.max(), 256)
                ys = kde(xs)
                if not density:             # on the scale of the bars
                    total = vals.size if w is None else w.sum()
                    ys = ys * total * float(np.diff(edges).mean())
                ax.plot(xs, ys, color=colors[i], lw=theme.linewidth * 1.4,
                        zorder=10)
            except Exception:
                info.warnings.append(tr("KDE indisponible (scipy requis)."))
    if not spec.ylabel:
        ax.set_ylabel(tr(HIST_LABELS[spec.hist_stat]))
    return {}, {}


def replicate_points(df: pd.DataFrame, spec: PlotSpec) -> dict:
    """Each series as measured: every replicate its own point, no means.

    What the curves are fitted to and compared on, as Prism does by default.
    The plot itself may show means with error bars, but fitting the means
    would hide the scatter of the replicates: the parameters would come with
    errors that ignore it, R2 would flatter the fit, and the confidence band
    would count fewer points than were measured.
    """
    raw = spec.clone()
    raw.error_type = "none"
    return {s.label: (s.x, s.y) for s in extract_xy(df, raw)}


def _series_parts(df: pd.DataFrame, spec: PlotSpec) -> list[tuple]:
    """(series name, its rows, its Y column), as extract_xy splits them."""
    if spec.group and spec.group in df.columns and spec.y:
        return [(str(key), sub, spec.y[0])
                for key, sub in df.groupby(spec.group, sort=False)]
    return [(str(col), df, col) for col in spec.y if col in df.columns]


def auc_rows(df: pd.DataFrame, spec: PlotSpec) -> list[dict]:
    """The area under each curve - or under each subject's, when a subject
    column is given: one value per animal or patient, the way groups are
    compared (a bar chart of these areas, with its tests)."""
    if spec.x not in df.columns:
        return []
    named = (spec.group if spec.group and spec.group in df.columns
             else "Série")
    parts = _series_parts(df, spec)
    by_subject = spec.auc_subject and spec.auc_subject in df.columns
    rows = []
    for series, sub, column in parts:
        if by_subject:
            pieces = [(str(key), part) for key, part
                      in sub.groupby(spec.auc_subject, sort=False)]
        else:
            pieces = [(None, sub)]
        for subject, part in pieces:
            found = auc.area(_num(part[spec.x]), _num(part[column]),
                             spec.auc_baseline, spec.auc_baseline_value)
            if not found.ok:
                continue
            row = {named: series} if len(parts) > 1 or by_subject else {}
            if by_subject:
                row[spec.auc_subject] = subject
            row.update({"Aire nette": found.net})
            if not by_subject:
                row.update({"ES": found.se, "IC 95 % bas": found.low,
                            "IC 95 % haut": found.high})
            row.update({"Aire au-dessus": found.above,
                        "Aire au-dessous": found.below})
            if spec.auc_baseline == "first":
                row["Ligne de base"] = found.baseline
            row.update({"Y max": found.peak_y, "X du max": found.peak_x})
            rows.append(row)
    return rows


def unknown_rows(df: pd.DataFrame, spec: PlotSpec) -> list[dict]:
    """The unknowns of a standard curve: rows with a Y and no X.

    The way Prism lays them out - standards and samples in one XY table,
    the samples' X left empty for the curve to fill in. Each comes with
    its series, its name (the label column, else its row number) and its
    dilution factor (1 when there is no factor column or no value).
    """
    if spec.x not in df.columns:
        return []
    labels = (df[spec.interp_label] if spec.interp_label in df.columns
              else None)
    factors = (_num(df[spec.interp_factor])
               if spec.interp_factor in df.columns else None)
    positions = {index: i for i, index in enumerate(df.index)}
    found = []
    for series, sub, column in _series_parts(df, spec):
        if column not in sub.columns:
            continue
        xv, yv = _num(sub[spec.x]), _num(sub[column])
        for index, x, y in zip(sub.index, xv, yv):
            if np.isfinite(x) or not np.isfinite(y):
                continue
            row = positions[index]
            name = labels.iloc[row] if labels is not None else None
            factor = factors[row] if factors is not None else np.nan
            found.append({
                "series": series, "y": float(y),
                "label": (str(name) if name is not None and pd.notna(name)
                          and str(name).strip()
                          else tr("Ligne {n}").format(n=row + 1)),
                "factor": float(factor) if np.isfinite(factor) else 1.0})
    return found


def interpolate_unknowns(df: pd.DataFrame, spec: PlotSpec,
                         fits: dict) -> list[dict]:
    """One row per sample: replicates averaged in Y, then read off the curve.

    The order of an ELISA protocol: average the replicate signals, read the
    concentration off the standard curve, multiply by the dilution. The CV
    of the replicates is given for the usual quality check. A sample beyond
    the standards is reported as beyond them, not extrapolated. With the
    log-concentration 4PL the curve gives log10(X): the concentration is
    10^X.
    """
    samples: dict = {}
    for row in unknown_rows(df, spec):
        key = (row["series"], row["label"], row["factor"])
        samples.setdefault(key, []).append(row["y"])
    several = len({key[0] for key in samples}) > 1
    as_log = fitting.FIT_MODEL.normalise(spec.fit_model) in (
        "hill4_log", "hill5_log")
    diluted = bool(spec.interp_factor)
    converted = as_log or diluted

    def concentration(x, factor):
        return (10 ** x if as_log else x) * factor

    rows = []
    for (series, label, factor), ys in samples.items():
        ys = np.asarray(ys)
        mean = float(ys.mean())
        cv = (float(ys.std(ddof=1) / abs(mean) * 100)
              if ys.size > 1 and mean else float("nan"))
        result = fits.get(series)
        # the interval counts the sample's own replicates: their mean
        # scatters less than one reading
        found = (recall(fitting.inverse, result, mean, replicates=ys.size)
                 if result is not None else fitting.Inverse())
        row = {"Série": series} if several else {}
        row.update({"Échantillon": label, "n": int(ys.size),
                    "Y moyen": mean, "CV (%)": cv,
                    spec.x: found.x})
        if diluted:
            row["Dilution"] = factor
        if converted:
            row["Concentration"] = concentration(found.x, factor)
        row["IC 95 % bas"] = concentration(found.low, factor)
        row["IC 95 % haut"] = concentration(found.high, factor)
        lo, hi = result.x_range if result is not None and result.ok \
            else (float("nan"), float("nan"))
        row["Remarque"] = {
            "ok": "",
            "below": tr("Sous la gamme (< {limit:.4g})").format(
                limit=concentration(lo, factor)),
            "above": tr("Au-dessus de la gamme (> {limit:.4g})").format(
                limit=concentration(hi, factor)),
            "ambiguous": tr("Plusieurs solutions sur la gamme"),
            "none": tr("Pas de courbe ajustée"),
        }[found.status]
        row["_x"], row["_series"] = found.x, series     # for the plot
        rows.append(row)
    return rows


def draw_xy(ax, df, spec, theme, info):
    series = extract_xy(df, spec)
    info.groups = [s.label for s in series]
    info.series = [s.label for s in series]
    if not series:
        return _no_data(ax)
    correlated = spec.correlation != "none"
    points = (replicate_points(df, spec)
              if spec.fit_model != "none" or correlated else {})
    colors = _colors(spec, theme, [s.label for s in series])
    sizes = _sizes(spec, theme)
    scatter_mode = spec.plot_type == "scatter"

    for i, s in enumerate(series):
        color = colors[i]
        marker = spec.marker if spec.show_markers else "None"
        heavy = s.x.size > RASTER_THRESHOLD
        if scatter_mode:
            ax.scatter(s.x, s.y, s=sizes["ms"] ** 2, facecolor=color,
                       edgecolor=("white" if spec.point_edge and not heavy
                                  else "none"),
                       linewidth=theme.spine_width * 0.8, label=s.label,
                       alpha=spec.alpha, zorder=4, rasterized=heavy)
        else:
            if s.err_low is not None and spec.error_band:
                ax.fill_between(s.x, s.y - s.err_low, s.y + s.err_high,
                                color=color, alpha=spec.fill_alpha,
                                linewidth=0, zorder=2)
                ax.plot(s.x, s.y, color=color, lw=sizes["lw"],
                        ls=spec.line_style if spec.show_line else "None",
                        marker=marker, ms=sizes["ms"], label=s.label,
                        markerfacecolor=color, markeredgecolor="white",
                        alpha=spec.alpha, zorder=4)
            elif s.err_low is not None:
                ax.errorbar(s.x, s.y, yerr=[s.err_low, s.err_high],
                            color=color, lw=sizes["lw"],
                            ls=spec.line_style if spec.show_line else "None",
                            marker=marker, ms=sizes["ms"], label=s.label,
                            capsize=sizes["cap"],
                            elinewidth=theme.spine_width,
                            markerfacecolor=color, markeredgecolor="white",
                            alpha=spec.alpha, zorder=4)
            else:
                ax.plot(s.x, s.y, color=color, lw=sizes["lw"],
                        ls=spec.line_style if spec.show_line else "None",
                        marker="None" if heavy else marker, ms=sizes["ms"],
                        label=s.label, markerfacecolor=color,
                        markeredgecolor="white", alpha=spec.alpha, zorder=4,
                        rasterized=heavy)

        if spec.fit_model != "none":
            x_fit, y_fit = points.get(s.label, (s.x, s.y))
            res = recall(fitting.fit, x_fit, y_fit, spec.fit_model,
                         extrapolate=spec.fit_extrapolate,
                         weight=spec.fit_weight)
            if res and res.ok:
                info.fits[s.label] = res
                ax.plot(res.x_fit, res.y_fit, color=color,
                        lw=sizes["lw"] * 1.2, ls="--" if scatter_mode else "-",
                        zorder=5)
                if spec.fit_ci and res.ci_low is not None:
                    ax.fill_between(res.x_fit, res.ci_low, res.ci_high,
                                    color=color, alpha=0.15, linewidth=0,
                                    zorder=1)
                if res.note:
                    info.warnings.append(f"{s.label} : {res.note}")
            elif res:
                info.warnings.append(f"{s.label}: {res.message}")

    if spec.auc:
        info.aucs = auc_rows(df, spec)
        if spec.auc_shade:
            raw = replicate_points(df, spec)
            for i, s in enumerate(series):
                xs, means, _, _ = auc.means_by_x(*raw.get(s.label,
                                                          (s.x, s.y)))
                if xs.size < 2:
                    continue
                base = 0.0
                if spec.auc_baseline == "first":
                    base = means[0]
                elif spec.auc_baseline == "value":
                    base = spec.auc_baseline_value or 0.0
                ax.fill_between(xs, base, means, color=colors[i],
                                alpha=spec.fill_alpha, linewidth=0,
                                zorder=1)

    if spec.fit_model != "none" and spec.interpolate:
        rows = interpolate_unknowns(df, spec, info.fits)
        if not rows:
            info.warnings.append(tr(
                "Aucune inconnue à doser : laissez vide la colonne X des "
                "échantillons."))
        index = {s.label: i for i, s in enumerate(series)}
        for row in rows:
            x = row.pop("_x")
            color = colors[index.get(row.pop("_series"), 0)]
            if np.isfinite(x):              # the sample, on the curve
                ax.scatter([x], [row["Y moyen"]], marker="D",
                           s=sizes["ms"] ** 2, facecolor="white",
                           edgecolor=color, linewidth=theme.spine_width,
                           zorder=6)
        info.interpolations = rows

    if spec.fit_model != "none" and spec.fit_compare:
        info.fit_comparison = recall(
            fitting.compare_fits, points, spec.fit_model, spec.fit_compare,
            weight=spec.fit_weight)
        if not info.fit_comparison.ok:
            info.warnings.append(info.fit_comparison.message)

    if correlated:
        info.correlations = correlation_rows(points, spec.correlation)
        left = [s.label for s in series if s.label not in
                {row["Série"] for row in info.correlations}]
        if left:
            info.warnings.append(tr(
                "Corrélation impossible (moins de trois points, ou valeurs "
                "toutes égales) : {names}").format(names=", ".join(left)))

    lines = [correlation_line(row, len(series) > 1)
             for row in info.correlations]
    if spec.fit_show_equation and info.fits:
        # One series: the full equation fits. Several: stay compact and let
        # the Analyses panel carry the detail.
        if len(info.fits) == 1:
            res = next(iter(info.fits.values()))
            lines = [res.equation, f"R2 = {res.r2:.4f}", *lines]
        else:
            for lab, res in info.fits.items():
                lines.append(f"{lab}: R2 = {res.r2:.4f}")
        comparison = info.fit_comparison
        if comparison is not None and comparison.ok:
            lines.append(comparison_line(comparison))
    if lines:
        anchors = {
            "top left": (0.02, 0.98, "top", "left"),
            "top right": (0.98, 0.98, "top", "right"),
            "bottom left": (0.02, 0.02, "bottom", "left"),
            "bottom right": (0.98, 0.02, "bottom", "right"),
        }
        px, py, va, ha = anchors.get(spec.fit_equation_loc,
                                     anchors["top left"])
        ax.text(px, py, "\n".join(lines), transform=ax.transAxes,
                va=va, ha=ha, fontsize=theme.base_size * 0.9,
                linespacing=1.35, zorder=30,
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none",
                          boxstyle="round,pad=0.25"))
    return {}, {}


#: How each coefficient is written.
COEFFICIENTS = {"pearson": "r", "spearman": "ρ"}


def correlation_rows(points: dict, method: str) -> list[dict]:
    """One row per series, from every replicate."""
    rows = []
    for label, (x, y) in points.items():
        found = recall(ranks.correlation, x, y, method)
        if not found:
            continue
        rows.append({
            "Série": label,
            "Coefficient": "r de Pearson" if method == "pearson"
            else "ρ de Spearman",
            "Valeur": found["r"], "IC 95 % bas": found["low"],
            "IC 95 % haut": found["high"], "p": found["p"],
            "n": found["n"],
            "Calcul de p": "exact" if found["exact"] else "loi de Student"})
    return rows


def _p_shown(p: float) -> str:
    return f"p = {p:.2g}" if p >= 1e-4 else "p < 0.0001"


def correlation_line(row: dict, several: bool = False) -> str:
    """"ρ = 0.83, p = 0.0021", with the series when there are several."""
    symbol = row["Coefficient"].split()[0]
    text = f"{symbol} = {row['Valeur']:.3f}, {_p_shown(row['p'])}"
    return f"{row['Série']} : {text}" if several else text


def comparison_line(comparison) -> str:
    """One line for the figure: what was compared, and the verdict."""
    what = (tr("une seule courbe") if comparison.shared == fitting.ONE_CURVE
            else tr(comparison.shared))
    return tr("{what} : F({num}, {den}) = {F:.3g}, {p}").format(
        what=what, num=comparison.df_num, den=comparison.df_den,
        F=comparison.F, p=_p_shown(comparison.p))


#: Words of a follow-up table that say the event was seen, or was not;
#: compared without case nor accents.
EVENT_WORDS = {
    1: ("oui", "o", "yes", "y", "vrai", "true", "evenement", "event",
        "deces", "decede", "decedee", "dcd", "mort", "morte", "dead",
        "death", "died", "deceased"),
    0: ("non", "n", "no", "faux", "false", "censure", "censuree", "censored",
        "vivant", "vivante", "en vie", "alive", "perdu de vue",
        "perdue de vue", "lost to follow-up")}


def _plain_word(value) -> str:
    text = unicodedata.normalize("NFKD", str(value).strip().casefold())
    return "".join(c for c in text if not unicodedata.combining(c))


def event_codes(column: pd.Series) -> tuple[np.ndarray, dict, str]:
    """(1 seen / 0 censored / NaN unknown, what each value was taken for,
    the values not understood).

    Anything above zero used to count as an event, and any word as nothing:
    a column coded 1/2 - R's way, 2 the event - lost all its censoring, and
    one of yes and no lost every subject. The second item is empty for a
    plain 0/1 column, which needs no explanation.
    """
    filled = (column.notna()
              & (column.astype(str).str.strip() != "")).to_numpy(dtype=bool)
    given = column[filled]
    status = np.full(len(column), np.nan)
    if given.empty:
        return status, {}, ""
    numeric = pd.to_numeric(given, errors="coerce")
    if numeric.notna().all():
        values = {float(v) for v in numeric.unique()}
        numbers = _num(column)
        if values <= {0.0, 1.0}:
            return numbers, {}, ""
        if values == {1.0, 2.0}:
            return numbers - 1.0, {1: 0, 2: 1}, ""
        unknown = sorted(values - {0.0, 1.0})
        return status, {}, ", ".join(f"{v:g}" for v in unknown[:4])
    codes = {word: code for code, words in EVENT_WORDS.items()
             for word in words}
    taken = {str(v): codes.get(_plain_word(v)) for v in given.unique()}
    unknown = [name for name, code in taken.items() if code is None]
    if unknown:
        return status, {}, ", ".join(unknown[:4])
    status[filled] = [taken[str(v)] for v in given]
    return status, taken, ""


def _say_event_codes(name: str, taken: dict, info: RenderInfo):
    """What a column that is not 0/1 was taken for: a wrong guess would
    turn the curve over, so it never goes without saying."""
    if taken == {1: 0, 2: 1}:
        info.warnings.append(tr(
            "« {name} » est codé 1/2 : 2 est compté comme l'événement et 1 "
            "comme une censure, comme dans R. Si c'est l'inverse, recodez "
            "la colonne en 1 (événement) et 0 (censure).").format(name=name))
    elif taken:
        said = [", ".join(v for v, c in taken.items() if c == code) or "-"
                for code in (1, 0)]
        info.warnings.append(tr(
            "« {name} » : événement = {seen} ; censure = {censored}."
            ).format(name=name, seen=said[0], censored=said[1]))


def draw_survival(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                  info: RenderInfo):
    """Kaplan-Meier curves, one per group, with the censoring marks.

    The X column holds the follow-up time and the event column says whether
    that time ended in the event (1) or in censoring (0) - or in the words
    and codes `event_codes` knows. Without an event
    column every subject is treated as having had the event, which is what a
    naive survival curve does.
    """
    time_col = spec.x or (spec.y[0] if spec.y else "")
    if time_col not in df.columns:
        info.warnings.append(
            tr("Survie : choisissez la colonne de temps de suivi (axe X)."))
        return _no_data(ax)

    event_col = spec.event_col if spec.event_col in df.columns else ""
    if not event_col:
        info.warnings.append(
            tr("Aucune colonne d'événement : toutes les observations sont "
            "comptées comme des événements, sans censure."))
    df = df.reset_index(drop=True)      # each event stays with its own row
    status = np.ones(len(df))
    if event_col:
        status, taken, unknown = event_codes(df[event_col])
        if unknown:
            message = tr(
                "Survie : « {name} » contient {values}. L'événement doit "
                "valoir 1 (survenu) ou 0 (censuré), ou oui / non.").format(
                    name=event_col, values=unknown)
            info.warnings.append(message)
            return _no_data(ax, message)
        _say_event_codes(event_col, taken, info)
        lost = int((np.isfinite(_num(df[time_col])) & np.isnan(status)).sum())
        if lost:
            info.warnings.append(tr(
                "{count} sujet(s) dont l'événement n'est pas renseigné, "
                "laissé(s) de côté.").format(count=lost))

    curves = {}
    if spec.group and spec.group in df.columns:
        for label, sub in df.groupby(spec.group, sort=False):
            curves[str(label)] = (_num(sub[time_col]),
                                  status[sub.index])
    else:
        curves["Ensemble"] = (_num(df[time_col]), status)

    if spec.cox:
        info.cox, said = cox.model(df, _num(df[time_col]), status, spec)
        info.warnings += said
    labels = list(curves)
    if spec.is_forest:
        info.groups, info.stat_groups = labels, {}
        info.descriptives = st.describe_survival(curves)
        if info.cox is None:
            return _no_data(ax, said[0])
        _draw_forest(ax, spec, theme, info)
        return {}, {}
    colors = _colors(spec, theme, labels)
    width = spec.line_width or theme.linewidth
    for (name, (times, events)), color in zip(curves.items(), colors):
        km = st.kaplan_meier(times, events)
        ax.step(km["time"], km["survival"], where="post", color=color,
                lw=width, label=name, alpha=spec.alpha)
        if spec.survival_ci:
            ax.fill_between(km["time"], km["lower"], km["upper"], step="post",
                            color=color, alpha=spec.fill_alpha, lw=0)
        if spec.show_censors and km["censored_time"]:
            ax.plot(km["censored_time"], km["censored_survival"], "|",
                    color=color, ms=max(4.0, width * 4),
                    mew=max(0.8, width * 0.9), linestyle="none")

    ax.set_ylim(0, 1.04)
    ax.set_xlabel(spec.xlabel or str(time_col))
    ax.set_ylabel(spec.ylabel or tr("Survie"))
    info.series = labels
    info.groups = labels
    info.stat_groups = {}
    info.descriptives = st.describe_survival(curves)
    if len(curves) >= 2 and spec.stats_enabled:
        chi2, p, _ = st.logrank(curves)
        info.omnibus = ("Log-rank", chi2, p)
        if len(curves) > 2 \
                and not _too_many_pairs(len(curves), spec, info):
            info.comparisons = recall(st.logrank_pairs, curves,
                                      spec.stats_correction)
    return {}, {}


def forest_ticks(low: float, high: float) -> list[float]:
    """Round ratios to write under a forest plot: 0.1, 0.5, 1, 2, 10..."""
    for steps in ((1, 2, 5), (1,)):
        ticks = [float(f"{m}e{e}") for e in range(-9, 10) for m in steps
                 if low <= float(f"{m}e{e}") <= high]
        if len(ticks) <= 7:
            break
    while len(ticks) > 7:
        ticks = [t for i, t in enumerate(ticks)
                 if (i - ticks.index(1.0)) % 2 == 0]
    return ticks


def _draw_forest(ax, spec: PlotSpec, theme: Theme, info: RenderInfo):
    """Each hazard ratio and its interval, against the line of no effect."""
    rows = cox.table(info.cox)
    color = _colors(spec, theme, [""])[0]
    width = spec.line_width or theme.linewidth
    ax.axvline(1, color="#888888", lw=theme.spine_width, ls="--", zorder=1)
    for i, row in enumerate(rows):
        ratio, low, high = (row[k] for k in ("Rapport de risques", "IC95 bas",
                                             "IC95 haut"))
        ax.plot([low, high], [i, i], color=color, lw=width, zorder=2,
                solid_capstyle="butt", alpha=spec.alpha)
        ax.plot(ratio, i, "s", color=color, ms=max(4.0, width * 4),
                zorder=3, alpha=spec.alpha)
        ax.text(1.02, i, f"{ratio:.2f} ({low:.2f} - {high:.2f})",
                transform=ax.get_yaxis_transform(), va="center",
                fontsize=theme.base_size * 0.9)
    ax.set_yticks(range(len(rows)), [
        f"{row['Variable']}\n{row['Comparaison']}" for row in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xscale("log")
    low = min(0.8, min(row["IC95 bas"] for row in rows) / 1.1)
    high = max(1.25, max(row["IC95 haut"] for row in rows) * 1.1)
    ax.set_xlim(low, high)
    ticks = forest_ticks(low, high)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(tr("Rapport de risques (IC 95 %)"))


def _first_seen(values: pd.Series) -> list:
    """Distinct values in the order they first appear: the user's order."""
    return list(dict.fromkeys(values.dropna()))


def count_columns(df: pd.DataFrame, spec: PlotSpec) -> list[str]:
    """The columns of counts of a contingency table: not the one that names
    the groups, ticked or not."""
    return [c for c in spec.y if c in df.columns and c != spec.group]


def _cells(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    cells = df[columns].apply(pd.to_numeric, errors="coerce")
    return cells.replace([np.inf, -np.inf], np.nan)


def extract_contingency(df: pd.DataFrame, spec: PlotSpec,
                        notes: list | None = None):
    """(counts, groups, outcomes, problem) from either layout of the data.

    Counts already totalled, as in Prism: one row per group (named by the
    "Grouper par" column) and one column of counts per outcome, ticked in
    "Valeurs Y". Or raw data, one row per subject: "Grouper par" gives the
    group and "Sous-groupe" the outcome, and the counts are tallied here.
    What is to be known of empty cells is added to `notes`.
    """
    y = count_columns(df, spec)
    if y:
        cells = _cells(df, y)
        if spec.group in df.columns:
            # a group written on two rows is one group: add its counts up
            named = df[spec.group].notna() | cells.notna().any(axis=1)
            cells = cells[named]
            labels = df.loc[named, spec.group].astype(str)
        else:
            cells = cells.dropna(how="all")
            labels = pd.Series([tr("Ligne {number}").format(number=i + 1)
                                for i in range(len(cells))],
                               index=cells.index, dtype=object)
        counts, said = guards.counted(cells, labels)
        if notes is not None:
            notes += said
        return counts.to_numpy(dtype=float), list(counts.index), y, ""
    if spec.group in df.columns and spec.subgroup in df.columns \
            and spec.group != spec.subgroup:
        frame = df[[spec.group, spec.subgroup]].dropna().astype(str)
        groups = _first_seen(frame[spec.group])
        outcomes = _first_seen(frame[spec.subgroup])
        table = pd.crosstab(frame[spec.group], frame[spec.subgroup])
        table = table.reindex(index=groups, columns=outcomes, fill_value=0)
        return table.to_numpy(dtype=float), groups, outcomes, ""
    return None, [], [], tr(
        "Contingence : cochez les colonnes d'effectifs dans « Valeurs Y », "
        "ou, pour des données brutes, choisissez le groupe dans « Grouper "
        "par » et l'issue dans « Sous-groupe ».")


def draw_contingency(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                     info: RenderInfo):
    """Bars of a table of counts: one bar per group, one colour per outcome.

    Shares within each group stacked to 100 % by default - what a reader
    compares - or the counts themselves, stacked or side by side. The test of
    independence is drawn as a bracket between two groups; beyond two, each
    pair of groups is tested on its own and corrected for multiplicity.
    """
    counts, groups, outcomes, problem = extract_contingency(
        df, spec, info.warnings)
    if problem or counts is None or not len(groups) or not outcomes:
        info.warnings.append(problem or tr("Aucune donnée"))
        return _no_data(ax)

    totals = counts.sum(axis=1)
    view = spec.contingency_view
    colors = _colors(spec, theme, outcomes)
    x = np.arange(len(groups), dtype=float)
    width = spec.bar_width
    edge = "black" if spec.bar_edge else "none"
    lw = theme.spine_width if spec.bar_edge else 0
    if view == "grouped":
        step = width / len(outcomes)
        for j, (name, color) in enumerate(zip(outcomes, colors)):
            ax.bar(x - width / 2 + step * (j + 0.5), counts[:, j], step * 0.95,
                   color=color, edgecolor=edge, linewidth=lw, label=name,
                   alpha=spec.alpha, zorder=2)
        tops = counts.max(axis=1)
        default_label = tr("Effectif")
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            shown = (100.0 * counts / totals[:, None] if view == "percent"
                     else counts)
        shown = np.nan_to_num(shown)
        bottom = np.zeros(len(groups))
        for j, (name, color) in enumerate(zip(outcomes, colors)):
            ax.bar(x, shown[:, j], width, bottom=bottom, color=color,
                   edgecolor=edge, linewidth=lw, label=name, alpha=spec.alpha,
                   zorder=2)
            bottom = bottom + shown[:, j]
        tops = bottom
        if view == "percent":
            ax.set_ylim(0, 100)
            default_label = tr("Pourcentage (%)")
        else:
            default_label = tr("Effectif")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(spec.ylabel or default_label)
    if spec.xlabel or spec.group:
        ax.set_xlabel(spec.xlabel or spec.group)

    info.series = list(outcomes)
    info.groups = list(groups)
    info.stat_groups = {}
    info.descriptives = st.describe_contingency(counts, groups, outcomes)
    # before the rows of a group add up: -1 and 5 are no count of 4
    cells = _cells(df, count_columns(df, spec)).to_numpy(dtype=float)
    cells = cells[np.isfinite(cells)]
    sound = bool((cells >= 0).all() and (cells == np.round(cells)).all())
    info.contingency = st.contingency_effects(counts) if sound else []
    positions = dict(zip(groups, x))
    heights = dict(zip(groups, tops))
    if spec.stats_enabled:
        # what is no count is told so by the test
        result = st.contingency(counts if sound else counts + 0.5,
                                spec.contingency_test)
        if result["warning"]:
            info.warnings.append(result["warning"])
        if np.isfinite(result["p"]):
            info.omnibus = (result["test"], result["stat"], result["p"])
            if len(groups) == 2:
                info.comparisons = [st.Comparison(
                    groups[0], groups[1], result["stat"], result["p"],
                    result["p"], result["test"], int(totals[0]),
                    int(totals[1]))]
            elif not _too_many_pairs(len(groups), spec, info):
                info.comparisons = st.contingency_pairs(
                    counts, groups, spec.contingency_test,
                    spec.stats_correction, spec.stats_mode,
                    spec.stats_control)
            draw_brackets(ax, info.comparisons, positions, heights, spec,
                          theme)
    return {}, {}


#: Under this share, a wedge or a segment has no room for its label.
PART_ROOM, WEDGE_ROOM = 0.06, 0.08

#: From the centre of a pie to the next one, in radii.
PIE_STEP = 2.7


def part_label(amount: float, share: float, kind: str) -> str:
    """What is written on a part."""
    percent = tr("{share} %").format(share=f"{100 * share:.1f}")
    return {"percent": percent, "value": f"{amount:g}",
            "both": f"{amount:g} ({percent})"}.get(kind, "")


def ink_on(color: str) -> str:
    """Black or white, whichever reads on this colour."""
    red, green, blue = mpl.colors.to_rgb(color)
    return "#1A1A1A" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.5 \
        else "white"


def draw_parts(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
               info: RenderInfo):
    """Shares of a whole: a pie, a ring or a stacked bar per column."""
    whole, problem, notes = parts.extract(df, spec)
    info.warnings += notes
    if whole is None:
        info.warnings.append(problem)
        return _no_data(ax, problem)
    names = whole.names
    info.series, info.groups = list(names), list(whole.amounts)
    info.parts = parts.table(whole)
    if whole.expected is not None:
        counts = next(iter(whole.amounts.values()))
        stat, p = parts.goodness(counts, whole.expected)
        info.omnibus = (parts.TESTS[len(names) > 2], float(stat), float(p))
        if len(names) > 2 and (whole.expected * counts.sum()).min() < 5:
            info.warnings.append(tr(
                "Khi² d'ajustement : un effectif attendu est inférieur à 5, "
                "le p n'est qu'approché."))
    colors = _colors(spec, theme, names)
    small = theme.base_size * 0.9
    if spec.is_round:
        _draw_pies(ax, whole, colors, spec, theme, small)
        return {}, {}
    for i, amounts in enumerate(whole.amounts.values()):
        shares = amounts / amounts.sum()
        bottom = 0.0
        for name, color, amount, share in zip(names, colors, amounts, shares):
            ax.bar(i, 100 * share, spec.bar_width, bottom=bottom, color=color,
                   edgecolor="black" if spec.bar_edge else "none",
                   linewidth=theme.spine_width if spec.bar_edge else 0,
                   label=name if i == 0 else None, alpha=spec.alpha, zorder=2)
            if share >= PART_ROOM and spec.parts_labels != "none":
                ax.text(i, bottom + 50 * share,
                        part_label(amount, share, spec.parts_labels),
                        ha="center", va="center", color=ink_on(color),
                        fontsize=small, zorder=5)
            bottom += 100 * share
    ax.set_xticks(range(len(whole.amounts)), list(whole.amounts))
    ax.set_xlim(-0.6, len(whole.amounts) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel(tr("Pourcentage (%)"))
    return {}, {}


def room_for_pies(ax, count: int):
    """The discs, their names and labels; what is left over goes around.
    Set again after the layout: matplotlib widens these limits to keep the
    discs round, and would start from the last ones."""
    low, right = -1.5 if count > 1 else -1.25, PIE_STEP * (count - 1) + 1.25
    ax.update_datalim([(-1.25, low), (right, 1.25)])
    ax.margins(0)
    ax.set_xlim(-1.25, right, auto=True)
    ax.set_ylim(low, 1.25, auto=True)


def _draw_pies(ax, whole, colors, spec: PlotSpec, theme: Theme, small: float):
    """One pie per column, side by side, from noon and clockwise."""
    ring = 0.42 if spec.parts_view == "donut" else 1.0
    many = len(whole.amounts) > 1
    for i, (column, amounts) in enumerate(whole.amounts.items()):
        shares, x = amounts / amounts.sum(), PIE_STEP * i
        wedges = ax.pie(shares, colors=colors, startangle=90,
                        counterclock=False, center=(x, 0), normalize=True,
                        wedgeprops=dict(width=ring, edgecolor="white",
                                        linewidth=theme.linewidth,
                                        alpha=spec.alpha))[0]
        for j, share in enumerate(shares):
            if i == 0:
                wedges[j].set_label(whole.names[j])
            if spec.parts_labels == "none" or share <= 0:
                continue
            angle = 2 * np.pi * (0.25 - shares[:j].sum() - share / 2)
            inside = share >= WEDGE_ROOM
            away = (1 - ring / 2 if ring < 1 else 0.62) if inside else 1.14
            ax.text(x + away * np.cos(angle), away * np.sin(angle),
                    part_label(amounts[j], share, spec.parts_labels),
                    ha="center", va="center", fontsize=small,
                    color=ink_on(colors[j]) if inside else "#1A1A1A")
        if many:
            ax.text(x, -1.32, column, ha="center", va="top",
                    fontsize=theme.base_size)
    room_for_pies(ax, len(whole.amounts))
    # the frame keeps the room it is given and the disc stays round in it: a
    # frame shrunk to a square would leave the legend out of the layout
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()


def draw_paired(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                info: RenderInfo):
    """Before-after: one line per subject across the conditions.

    What a bar chart of means hides, this shows: whether every subject moved
    the same way or a few carried the mean. The points sit exactly on their
    condition - jitter would leave the lines ending beside them - and the
    mean with its error stands just outside them, when asked for.
    """
    groups = extract_groups(df, spec)
    labels = list(groups)
    info.groups = info.series = labels
    info.stat_groups = groups
    if len(labels) < 2:
        info.warnings.append(tr(
            "Avant/après : il faut au moins deux conditions - deux colonnes "
            "Y en format large, ou une colonne « Grouper par » en format "
            "long."))
        return _no_data(ax)
    colors = _colors(spec, theme, labels)
    sizes = _sizes(spec, theme)
    pos = np.arange(len(labels), dtype=float)

    paired = extract_paired(df, spec)
    if paired is None:
        info.warnings.append(tr(
            "Avant/après : choisissez la colonne du sujet dans « Appariement »"
            " pour relier les mesures d'un même sujet."))
    else:
        _warn_of_replicates(df, spec, info)
        subjects = list(dict.fromkeys(s for lab in labels
                                      for s in paired.get(lab, {})))
        drawn = 0
        for subject in subjects:
            ys = np.array([paired.get(lab, {}).get(subject, np.nan)
                           for lab in labels], dtype=float)
            present = np.flatnonzero(np.isfinite(ys))
            if present.size < 2:
                continue
            drawn += 1
            # neighbours measured: a solid line; a condition missing in
            # between: dotted, so the subject stays visible without a
            # measurement being implied where there is none
            for a, b in zip(present, present[1:]):
                ax.plot(pos[[a, b]], ys[[a, b]], color="#9AA0A6",
                        lw=sizes["lw"] * 0.8, alpha=0.75, zorder=2,
                        ls="-" if b == a + 1 else ":",
                        solid_capstyle="round")
        info.subjects = drawn

    positions, tops = {}, {}
    for i, lab in enumerate(labels):
        values = groups[lab]
        ax.scatter(np.full(values.size, pos[i]), values, s=sizes["ps"],
                   color=colors[i], edgecolors="white", linewidths=0.5,
                   alpha=spec.point_alpha, zorder=4)
        positions[lab] = pos[i]
        tops[lab] = float(np.max(values))
        if spec.error_type != "none":
            low, high = st.error_value(values, spec.error_type)
            side = -0.16 if i == 0 else 0.16
            ax.errorbar(pos[i] + side, float(values.mean()),
                        yerr=[[low], [high]], fmt="_", color="black",
                        markersize=sizes["ms"] * 2.2, capsize=sizes["cap"],
                        elinewidth=sizes["lw"] * 1.3,
                        markeredgewidth=sizes["lw"] * 1.6, zorder=6)
    if spec.connect_means:
        ax.plot(pos, [float(groups[lab].mean()) for lab in labels],
                color="black", lw=sizes["lw"] * 1.6, zorder=5)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if spec.ylabel or spec.y:
        ax.set_ylabel(spec.ylabel or ("" if not spec.group else spec.y[0]))
    return positions, tops


def roc_markers(df: pd.DataFrame, spec: PlotSpec):
    """((negative, positive), {marker: frame of status + value}, problem).

    Long format: a two-level status column, one column per marker - the
    markers then come from the same subjects and can be compared. Prism's
    layout: two columns of values, the healthy and the diseased, one
    marker.
    """
    if spec.group and spec.group in df.columns:
        status = df[spec.group]
        levels = [str(v) for v in pd.unique(status.dropna())]
        if len(levels) != 2:
            return None, {}, tr(
                "Une courbe ROC compare deux classes : la colonne « {name} » "
                "en a {count}.").format(name=spec.group, count=len(levels))
        positive = (spec.roc_positive if spec.roc_positive in levels
                    else levels[1])
        negative = levels[0] if positive == levels[1] else levels[1]
        sick = (status.astype(str) == positive).to_numpy()
        known = status.notna().to_numpy()
        markers = {col: (sick[known], _num(df[col])[known])
                   for col in spec.y if col in df.columns}
        return (negative, positive), markers, ""
    columns = [c for c in spec.y if c in df.columns]
    if len(columns) != 2:
        return None, {}, tr(
            "Une courbe ROC demande une colonne de classes (malade / sain) "
            "et les marqueurs, ou deux colonnes de valeurs : les sains, "
            "puis les malades.")
    positive = (spec.roc_positive if spec.roc_positive in columns
                else columns[1])
    negative = columns[0] if positive == columns[1] else columns[1]
    values = np.concatenate([_num(df[negative]), _num(df[positive])])
    sick = np.repeat([False, True], len(df))
    name = tr("{positive} contre {negative}").format(positive=positive,
                                                     negative=negative)
    return (negative, positive), {name: (sick, values)}, ""


def draw_roc(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
             info: RenderInfo):
    """Sensitivity against 100 % - specificity, one curve per marker."""
    classes, markers, problem = roc_markers(df, spec)
    if problem or not markers:
        info.warnings.append(problem or tr("Aucun marqueur à analyser."))
        return _no_data(ax, problem)
    info.roc_classes = list(classes)
    negative, positive = classes
    names = list(markers)
    colors = _colors(spec, theme, names)
    sizes = _sizes(spec, theme)
    ax.plot([0, 100], [0, 100], ls="--", color="#9AA1A9",
            lw=theme.spine_width, zorder=1)
    results, groups = {}, {}
    for i, name in enumerate(names):
        sick, values = markers[name]
        found = roc.analyse(values[~sick], values[sick])
        if not found.ok:
            info.warnings.append(tr(
                "{name} : il faut au moins deux sujets dans chaque classe."
            ).format(name=name))
            continue
        results[name] = found
        groups[f"{name} - {negative}"] = _clean_values(values[~sick])
        groups[f"{name} - {positive}"] = _clean_values(values[sick])
        ax.plot(100 * found.fpr, 100 * found.tpr, color=colors[i],
                lw=sizes["lw"], label=f"{name} (AUC = {found.auc:.3f})",
                zorder=3)
        if spec.roc_youden:
            ax.scatter([100 * (1 - found.specificity)],
                       [100 * found.sensitivity], s=sizes["ms"] ** 2 * 1.4,
                       facecolor="white", edgecolor=colors[i],
                       linewidth=theme.spine_width * 1.2, zorder=4)
        sign = "<" if found.lower_is_positive else ">"
        info.rocs.append({
            "Marqueur": name, "n positifs": found.n_pos,
            "n négatifs": found.n_neg, "AUC": found.auc,
            "IC 95 % bas": found.low, "IC 95 % haut": found.high,
            "ES": found.se, "p (AUC = 0,5)": found.p,
            "Seuil optimal": f"{sign} {found.cutoff:.4g}",
            "Sensibilité (%)": 100 * found.sensitivity,
            "Sens. IC bas": 100 * found.sens_ci[0],
            "Sens. IC haut": 100 * found.sens_ci[1],
            "Spécificité (%)": 100 * found.specificity,
            "Spéc. IC bas": 100 * found.spec_ci[0],
            "Spéc. IC haut": 100 * found.spec_ci[1]})
    info.series = info.groups = list(results)
    info.descriptives = recall(st.describe, groups)

    # markers measured on the same subjects: DeLong's paired test
    pairs = list(itertools.combinations(results, 2))
    found_pairs = []
    for a, b in pairs:
        sick, first = markers[a]
        _, second = markers[b]
        both = np.isfinite(first) & np.isfinite(second)
        if not spec.group or both.sum() < 4:
            continue
        ra = roc.analyse(first[both][~sick[both]], first[both][sick[both]])
        rb = roc.analyse(second[both][~sick[both]],
                         second[both][sick[both]])
        z, p = roc.compare(ra, rb)
        if np.isfinite(p):
            found_pairs.append((a, b, z, p, int(both.sum())))
    adjusted = st.adjust([pair[3] for pair in found_pairs],
                         spec.stats_correction) if len(found_pairs) > 1 \
        else [pair[3] for pair in found_pairs]
    info.comparisons = [
        st.Comparison(a, b, z, p, p_adj, "DeLong (apparié)", n, n)
        for (a, b, z, p, n), p_adj in zip(found_pairs, adjusted)]

    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(tr("100 % - spécificité (%)"))
    ax.set_ylabel(tr("Sensibilité (%)"))
    return {}, {}


def _name_points(ax, x, y, names, size: float):
    """Write names beside their points, each where it covers no other; one
    that fits nowhere is left out - the table has them all."""
    to_screen = ax.transData.transform
    unit = ax.figure.dpi / 72.0
    taken = []
    frame = ax.get_window_extent()
    for px, py, name in zip(x, y, names):
        cx, cy = to_screen((px, py))
        width, height = 0.58 * size * unit * len(name), 1.15 * size * unit
        gap = 3 * unit
        for ha, va, left, bottom in (
                ("left", "bottom", cx + gap, cy + gap),
                ("right", "bottom", cx - gap - width, cy + gap),
                ("left", "top", cx + gap, cy - gap - height),
                ("right", "top", cx - gap - width, cy - gap - height)):
            box = (left, bottom, left + width, bottom + height)
            if box[0] < frame.x0 or box[2] > frame.x1 \
                    or box[1] < frame.y0 or box[3] > frame.y1 \
                    or any(box[0] < b[2] and b[0] < box[2]
                           and box[1] < b[3] and b[1] < box[3]
                           for b in taken):
                continue
            taken.append(box)
            ax.annotate(name, (px, py), textcoords="offset points",
                        xytext=(3 if ha == "left" else -3,
                                3 if va == "bottom" else -3),
                        ha=ha, va=va, fontsize=size, zorder=6)
            break


def draw_volcano(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                 info: RenderInfo):
    """One test per row: how far apart the two conditions are on X, how
    sure one can be of it on Y.

    Y shows the p-value of each test on its own; the colours, and the
    dashed line, say which stay significant once corrected for their
    number.
    """
    rows, problem = multiple.extract(df, spec)
    if rows is None:
        info.warnings.append(problem)
        return _no_data(ax, problem)
    first, second = rows.conditions
    found = multiple.tests(rows, spec.volcano_test, spec.volcano_correction)
    as_ratio = spec.volcano_effect == "log2"
    effect = found["log2" if as_ratio else "difference"]
    p, adjusted = found["p"], found["p_adj"]
    tested = np.isfinite(p)
    shown = tested & np.isfinite(effect)
    least = max(spec.volcano_min or 0.0, 0.0)
    kept = shown & (adjusted < 0.05) & (np.abs(effect) >= least)
    verdict = np.where(kept, np.sign(effect), 0).astype(int)
    info.multiple = multiple.table(rows, found, verdict,
                                   spec.volcano_effect == "log2",
                                   spec.volcano_test)
    info.volcano = {
        "conditions": (first, second), "rows": len(rows.names),
        "tested": int(tested.sum()), "up": int((verdict > 0).sum()),
        "down": int((verdict < 0).sum()), "min": least,
        "effect": spec.volcano_effect,
        "sizes": sorted({int(v) for v in found["n"][tested].ravel()})}
    if not tested.all():
        info.warnings.append((tr(
            "{count} ligne(s) sans test : il faut deux sujets mesurés dans "
            "les deux conditions, et des différences qui varient.")
            if spec.volcano_test == "paired_t" else tr(
            "{count} ligne(s) sans test : il faut deux valeurs par "
            "condition, et qu'elles varient.")).format(
                count=int((~tested).sum())))
    if spec.volcano_test == "mannwhitney" and tested.any():
        least_p = multiple.least_p(found["n"][tested])
        if least_p >= 0.05:
            info.warnings.append(tr(
                "Avec si peu de valeurs, Mann-Whitney ne peut pas donner de "
                "p inférieur à {p:.2g} : aucune ligne ne peut être retenue. "
                "Prévoyez quatre valeurs ou plus par condition, et davantage "
                "avec la correction ; le test t reste possible.").format(
                    p=least_p))
    if (tested & ~shown).any():
        info.warnings.append(tr(
            "{count} ligne(s) non tracée(s) : un rapport demande des "
            "moyennes positives. Des données déjà en log se comparent par "
            "leur différence.").format(count=int((tested & ~shown).sum())))
    if not shown.any():
        return _no_data(ax)

    height = -np.log10(np.clip(p, 1e-300, None))
    up, down = f"{second} > {first}", f"{second} < {first}"
    info.series = [up, down]
    colors = _colors(spec, theme, info.series)
    sizes = _sizes(spec, theme)
    heavy = int(shown.sum()) > RASTER_THRESHOLD
    for sign, color, label, order in (
            (0, "#B4BAC2", tr("Non retenu"), 2), (1, colors[0], up, 4),
            (-1, colors[1], down, 4)):
        some = shown & (verdict == sign)
        ax.scatter(effect[some], height[some], s=sizes["ms"] ** 2 * 0.6,
                   facecolor=color, linewidth=0, zorder=order, label=label,
                   alpha=spec.alpha * (0.6 if sign == 0 else 0.9),
                   rasterized=heavy)
    dashes = dict(color="#8A929C", lw=theme.spine_width, ls="--", zorder=1)
    passed = tested & (adjusted < 0.05)
    if passed.any() and (tested & ~passed).any():
        # every correction keeps the order of the p-values: one height
        # separates those it retains from the others
        ax.axhline((height[passed].min()
                    + height[tested & ~passed].max()) / 2, **dashes)
    ax.axvline(0, color="#C5CBD3", lw=theme.spine_width, zorder=1)
    if least > 0:
        for side in (-least, least):
            ax.axvline(side, **dashes)
    reach = float(np.abs(effect[shown]).max()) or 1.0
    ax.set_xlim(-1.12 * reach, 1.12 * reach)
    ax.set_ylim(0, 1.1 * float(height[shown].max()) or 1.0)
    ax.set_xlabel(f"log2 ({second} / {first})" if as_ratio
                  else tr("Différence ({b} - {a})").format(a=first, b=second))
    ax.set_ylabel(tr("-log10 (p)"))
    if spec.volcano_labels > 0:
        best = np.flatnonzero(kept)
        best = best[np.argsort(p[best], kind="stable")][:spec.volcano_labels]
        _name_points(ax, effect[best], height[best],
                     [rows.names[i] for i in best], theme.base_size * 0.85)
    return {}, {}


def _clean_values(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def draw_bland_altman(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                       info: RenderInfo):
    """Agreement of two methods: difference against mean, per subject.

    The bias (mean difference) and the 95 % limits of agreement are lines
    across the plot, labelled at its right edge; their confidence intervals
    are bands when asked for. Wide format - two columns, one row per
    subject - or long format with a two-level group and a pairing column.
    """
    groups = extract_groups(df, spec)
    labels = list(groups)
    if len(labels) != 2:
        info.warnings.append(tr(
            "Bland-Altman : choisissez exactement deux méthodes - deux "
            "colonnes Y, ou une colonne « Grouper par » à deux valeurs et "
            "la colonne du sujet dans « Appariement »."))
        return _no_data(ax)
    paired = extract_paired(df, spec)
    if paired is None:
        info.warnings.append(tr(
            "Bland-Altman : choisissez la colonne du sujet dans "
            "« Appariement » pour savoir quelles mesures vont ensemble."))
        return _no_data(ax)
    _warn_of_replicates(df, spec, info)
    a, b = st.matched(paired, labels[0], labels[1])
    percent = spec.ba_view == "percent"
    result = st.bland_altman(a, b, percent=percent)
    info.groups = info.series = labels
    info.bland_altman = result
    if result["n"] < 3:
        info.warnings.append(tr(
            "Bland-Altman : il faut au moins trois sujets mesurés par les "
            "deux méthodes."))
        return _no_data(ax)
    info.agreement = st.agreement_rows(result)

    sizes = _sizes(spec, theme)
    color = _colors(spec, theme, labels)[0]
    ax.axhline(0.0, color="#B0B5BB", lw=sizes["lw"] * 0.8, ls=":", zorder=1)
    # "1.96 SD" as the numbers beside it are written, in either language
    lines = (("bias", "bias_ci", "-", tr("Biais")),
             ("low", "low_ci", "--", "-1.96 SD"),
             ("high", "high_ci", "--", "+1.96 SD"))
    label_axis = ax.get_yaxis_transform()     # x in axes, y in data
    for key, ci_key, style, name in lines:
        value = result[key]
        if spec.ba_ci:
            ax.axhspan(*result[ci_key], color=color if key == "bias"
                       else "#9AA0A6", alpha=0.15, lw=0, zorder=0)
        ax.axhline(value, color="black" if key == "bias" else "#5F6368",
                   lw=sizes["lw"] * (1.3 if key == "bias" else 1.0),
                   ls=style, zorder=2)
        # a few points above its line, so the dashes do not cross it
        ax.annotate(f"{name} {value:.3g}", xy=(0.99, value),
                    xycoords=label_axis, xytext=(0, 2),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=theme.base_size * 0.85, color="#3C4043",
                    zorder=5)
    ax.scatter(result["mean"], result["diff"], s=sizes["ps"], color=color,
               edgecolors="white", linewidths=0.5, alpha=spec.point_alpha,
               zorder=4)
    first, second = labels
    ax.set_xlabel(spec.xlabel or tr("Moyenne de {a} et {b}").format(
        a=first, b=second))
    default_y = (tr("({a} - {b}) / moyenne (%)") if percent
                 else tr("{a} - {b}")).format(a=first, b=second)
    ax.set_ylabel(spec.ylabel or default_y)
    # room above the upper limit for its label, below the lower one
    span = (result["high"] - result["low"]) or 1.0
    low = min(result["low"], float(np.min(result["diff"])))
    high = max(result["high"], float(np.max(result["diff"])))
    if spec.ba_ci:                       # the bands whole, not cut off
        low = min(low, result["low_ci"][0])
        high = max(high, result["high_ci"][1])
    ax.set_ylim(low - 0.12 * span, high + 0.12 * span)
    return {}, {}


#: Beyond this many cells, values written inside them are unreadable.
HEAT_ANNOTATE_MAX = 600

#: Beyond this many rows, their names would overlap: they are left out.
HEAT_ROW_LABELS_MAX = 60


def extract_matrix(df: pd.DataFrame, spec: PlotSpec):
    """(values, row names, column names, problem) of a heat map.

    Wide: one row per item, named by "Grouper par" (a name on two rows is
    averaged), one column per checked Y. Long: rows from "Grouper par",
    columns from "Sous-groupe", the cell the mean of the Y values.
    """
    if (spec.group in df.columns and spec.subgroup in df.columns
            and spec.group != spec.subgroup and spec.y
            and spec.y[0] in df.columns):
        frame = df[[spec.group, spec.subgroup]].astype(str)
        frame = frame.assign(_v=pd.to_numeric(df[spec.y[0]], errors="coerce"))
        rows = _first_seen(frame[spec.group])
        cols = _first_seen(frame[spec.subgroup])
        table = frame.pivot_table(index=spec.group, columns=spec.subgroup,
                                  values="_v", aggfunc="mean")
        table = table.reindex(index=rows, columns=cols)
        return table.to_numpy(dtype=float), rows, cols, ""
    cols = [c for c in spec.y if c in df.columns]
    if not cols:
        return None, [], [], tr(
            "Carte de chaleur : cochez les colonnes à afficher dans « Valeurs "
            "Y », ou, en format long, choisissez les lignes dans « Grouper "
            "par » et les colonnes dans « Sous-groupe ».")
    values = df[cols].apply(pd.to_numeric, errors="coerce")
    if spec.group in df.columns:
        names = df[spec.group].astype(str)
        rows = _first_seen(names)
        values = values.groupby(names, sort=False).mean().loc[rows]
    else:
        rows = [str(i + 1) for i in range(len(values))]
    return values.to_numpy(dtype=float), rows, cols, ""


def _zscore(matrix: np.ndarray, axis: int) -> np.ndarray:
    """Centre and scale each row (axis=1) or column (axis=0); a line that
    never varies stays at 0 rather than dividing by zero."""
    mean = np.nanmean(matrix, axis=axis, keepdims=True)
    sd = np.nanstd(matrix, axis=axis, ddof=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
    z = (matrix - mean) / sd
    return np.where(np.isnan(sd) & np.isfinite(matrix), 0.0, z)


def _cluster(matrix: np.ndarray):
    """Rows in the order of their average-linkage clustering (Euclidean),
    leaves optimally ordered so that neighbours are alike - and the tree,
    as scipy lays it out, for the dendrogram (None under three rows).

    The order is read off that same layout, so the branches drawn always
    end on the rows they join.
    """
    from scipy.cluster import hierarchy

    if matrix.shape[0] < 3:
        return np.arange(matrix.shape[0]), None
    filled = np.where(np.isfinite(matrix), matrix,
                      np.nanmean(matrix, axis=0, keepdims=True))
    filled = np.nan_to_num(filled)
    tree = hierarchy.linkage(filled, method="average", metric="euclidean",
                             optimal_ordering=True)
    drawn = hierarchy.dendrogram(tree, no_plot=True)
    return np.asarray(drawn["leaves"]), drawn


def _cluster_order(matrix: np.ndarray) -> np.ndarray:
    return _cluster(matrix)[0]


#: Heat maps of coefficients between columns -> how pandas calls each.
CORRELATIONS = {"correlation": "pearson", "spearman": "spearman"}


def heat_matrix(df: pd.DataFrame, spec: PlotSpec, trees: dict | None = None):
    """The matrix as drawn: transformed, then reordered if asked.

    `trees`, when given, receives the dendrogram of each axis reordered:
    "rows" and "columns".
    """
    trees = {} if trees is None else trees
    matrix, rows, cols, problem = extract_matrix(df, spec)
    if problem or matrix is None or not matrix.size:
        return None, rows, cols, problem or tr("Aucune donnée")
    mode = spec.heat_values
    if mode == "z_rows":
        matrix = _zscore(matrix, axis=1)
    elif mode == "z_columns":
        matrix = _zscore(matrix, axis=0)
    elif mode in CORRELATIONS:
        if len(cols) < 2:
            return None, rows, cols, tr(
                "Carte de chaleur : la corrélation demande au moins deux "
                "colonnes.")
        matrix = pd.DataFrame(matrix, columns=cols).corr(
            method=CORRELATIONS[mode]).to_numpy()
        rows = list(cols)
    cluster = spec.heat_cluster
    if mode in CORRELATIONS and cluster != "none":
        # a correlation matrix is symmetric: one order for both axes
        order, tree = _cluster(matrix)
        matrix = matrix[np.ix_(order, order)]
        rows = cols = [rows[i] for i in order]
        trees["rows"] = trees["columns"] = tree
    else:
        if cluster in ("rows", "both"):
            order, trees["rows"] = _cluster(matrix)
            matrix, rows = matrix[order], [rows[i] for i in order]
        if cluster in ("columns", "both"):
            order, trees["columns"] = _cluster(matrix.T)
            matrix, cols = matrix[:, order], [cols[i] for i in order]
    return matrix, rows, cols, ""


def draw_heatmap(ax, df: pd.DataFrame, spec: PlotSpec, theme: Theme,
                 info: RenderInfo):
    """A matrix of colours, with its scale and, if asked, its values.

    Centred values (z-scores, correlations) get a diverging scale around 0,
    the rest a sequential one; both read for the colour-blind. Missing cells
    are grey, not a colour of the scale.
    """
    import matplotlib as mpl
    from matplotlib.colors import Normalize, TwoSlopeNorm

    trees: dict = {}
    matrix, rows, cols, problem = heat_matrix(df, spec, trees)
    if problem:
        info.warnings.append(problem)
        return _no_data(ax)
    mode = spec.heat_values
    centred = mode in ("z_rows", "z_columns", *CORRELATIONS)
    name = spec.heat_cmap
    if name == "auto":
        name = "rdbu" if centred else "viridis"
    cmap = mpl.colormaps[{"viridis": "viridis", "magma": "magma",
                          "blues": "Blues", "rdbu": "RdBu_r"}[name]]
    cmap = cmap.with_extremes(bad="#D9D9D9")
    finite = matrix[np.isfinite(matrix)]
    low, high = (float(finite.min()), float(finite.max())) if finite.size \
        else (0.0, 1.0)
    if mode in CORRELATIONS:
        norm = Normalize(-1.0, 1.0)
    elif name == "rdbu" and low < 0 < high:
        reach = max(abs(low), abs(high))
        norm = TwoSlopeNorm(0.0, -reach, reach)
    else:
        norm = Normalize(low, high if high > low else low + 1.0)
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                      aspect="auto", interpolation="nearest", zorder=1)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols)
    if len(rows) <= HEAT_ROW_LABELS_MAX:
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows)
    else:
        ax.set_yticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if spec.heat_annotate and matrix.size <= HEAT_ANNOTATE_MAX:
        whole = finite.size and np.all(finite == np.round(finite)) and \
            not centred
        for (i, j), value in np.ndenumerate(matrix):
            if not np.isfinite(value):
                continue
            red, green, blue, _ = cmap(norm(value))
            light = 0.299 * red + 0.587 * green + 0.114 * blue > 0.5
            text = (f"{value:.2f}" if centred else
                    f"{value:.0f}" if whole else f"{value:.3g}")
            ax.text(j, i, text,
                    ha="center", va="center", fontsize=theme.base_size * 0.75,
                    color="black" if light else "white", zorder=3)

    label = spec.ylabel or {
        "z_rows": tr("Score z"), "z_columns": tr("Score z"),
        "correlation": tr("r de Pearson"),
        "spearman": tr("ρ de Spearman"),
    }.get(mode, spec.y[0] if spec.subgroup and spec.y else tr("Valeur"))
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label(label)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=theme.base_size,
                       labelfontfamily=theme.fonts)
    bar.ax.yaxis.label.set_fontfamily(theme.fonts)
    drawn = (draw_dendrograms(ax, trees, len(rows), len(cols), theme)
             if spec.heat_dendrogram else [])
    info.series = list(cols)
    info.groups = list(rows)
    info.heatmap = {"rows": len(rows), "cols": len(cols), "values": mode,
                    "cluster": spec.heat_cluster, "trees": drawn}
    return {}, {}


#: Room each dendrogram takes, as a share of the matrix beside it.
TREE_SHARE = 0.22


def draw_dendrograms(ax, trees: dict, n_rows: int, n_cols: int,
                     theme: Theme) -> list[str]:
    """The clustering trees, in the matrix's own frame: the columns' above,
    the rows' to the right - between the matrix and its colour scale, so
    the row names keep their side and nothing overlaps.

    scipy lays leaf k at 5 + 10 k; a cell's centre is at k. The leaves sit
    against the matrix and the root lies farthest from it, the height of
    each joint being the distance at which its two branches merge.
    """
    drawn = []
    pen = dict(color="#55595F", lw=max(theme.spine_width * 0.9, 0.5),
               solid_capstyle="butt", zorder=2, clip_on=False)
    right, top = n_cols - 0.5, -0.5
    x_max, y_min = right, top
    row_tree, col_tree = trees.get("rows"), trees.get("columns")
    if row_tree is not None:
        width, gap = TREE_SHARE * n_cols, 0.04 * n_cols
        scale = width / (max(max(d) for d in row_tree["dcoord"]) or 1.0)
        for xs, ds in zip(row_tree["icoord"], row_tree["dcoord"]):
            ax.plot([right + gap + d * scale for d in ds],
                    [(x - 5) / 10 for x in xs], **pen)
        x_max = right + gap + width
        drawn.append("rows")
    if col_tree is not None:
        height, gap = TREE_SHARE * n_rows, 0.04 * n_rows
        scale = height / (max(max(d) for d in col_tree["dcoord"]) or 1.0)
        for xs, ds in zip(col_tree["icoord"], col_tree["dcoord"]):
            ax.plot([(x - 5) / 10 for x in xs],
                    [top - gap - d * scale for d in ds], **pen)
        y_min = top - gap - height
        drawn.append("columns")
    if drawn:
        ax.set_xlim(-0.5, x_max)
        ax.set_ylim(n_rows - 0.5, y_min)
    return drawn


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
DRAWERS = {
    "bar": draw_bar,
    "box": draw_box,
    "violin": draw_violin,
    "histogram": draw_histogram,
    "line": draw_xy,
    "scatter": draw_xy,
    "survival": draw_survival,
    "contingency": draw_contingency,
    "paired": draw_paired,
    "bland_altman": draw_bland_altman,
    "heatmap": draw_heatmap,
    "roc": draw_roc,
    "volcano": draw_volcano,
    "parts": draw_parts,
}


#: Plot types whose X axis names categories rather than measuring something.
CATEGORY_AXES = ("bar", "box", "violin", "contingency", "paired",
                 "heatmap", "parts")

#: Share of the space between two ticks a label may take: the rest is air.
LABEL_ROOM = 0.92

#: Beyond this many lines a wrapped name is harder to read than a slanted one.
MAX_LABEL_LINES = 3


def _renderer(fig):
    canvas = fig.canvas
    if hasattr(canvas, "get_renderer"):
        return canvas.get_renderer()
    return fig._get_renderer()


def fit_category_labels(ax, spec: PlotSpec) -> str:
    """Keep the names under a categorical axis from running into each other.

    Measured, not guessed: the widest name is compared with the room between
    two ticks once the layout is known. A name that does not fit is broken
    between words, on up to three lines; when a single word is still too wide
    every name is slanted at 45 degrees instead. A rotation chosen by the
    user always wins. Returns what was done: "", "wrap" or "rotate".
    """
    if (spec.plot_type not in CATEGORY_AXES or spec.tick_rotation
            or spec.lies_flat):
        return ""
    labels = [label for label in ax.get_xticklabels() if label.get_text()]
    ticks = ax.get_xticks()
    if len(labels) < 2 or len(ticks) < 2:
        return ""
    if any(label.get_rotation() for label in labels):
        return ""                          # already slanted on a first pass
    renderer = _renderer(ax.figure)
    xs = sorted(ax.transData.transform([(t, 0) for t in ticks])[:, 0])
    room = min(b - a for a, b in zip(xs, xs[1:])) * LABEL_ROOM
    if room <= 0:
        return ""

    def widest() -> float:
        return max(label.get_window_extent(renderer).width
                   for label in labels)

    if widest() <= room:
        return ""
    import textwrap

    # on a second pass the names may already be wrapped: start from whole
    names = [label.get_text().replace("\n", " ") for label in labels]
    longest = max(len(name) for name in names)
    for width in range(longest - 1, 3, -1):
        wrapped = [textwrap.fill(name, width, break_long_words=False,
                                 break_on_hyphens=True) for name in names]
        if max(w.count("\n") for w in wrapped) >= MAX_LABEL_LINES:
            break
        for label, text in zip(labels, wrapped):
            label.set_text(text)
        if widest() <= room:
            # through set_xticks: the axis rebuilds its labels at draw time
            # from what it was given, and would put the long names back
            ax.set_xticks(ticks, wrapped, multialignment="center")
            return "wrap"
    # a word too long to break: slant every name, the end under its tick
    ax.set_xticks(ticks, names, rotation=45, ha="right",
                  rotation_mode="anchor")
    return "rotate"


def pin_ticks(ax, theme: Theme):
    """Give the axes the theme's ticks for good, not only while drawing it.

    Ticks are made again whenever the axis is drawn, and they read their
    style from matplotlib's settings of that moment - by then the theme's
    context has closed, so the preview and the export used to get
    matplotlib's defaults. Worse than a wrong font: the number of ticks
    depends on the label size, so the export drew other ticks (17.5 instead
    of 18) than the layout had made room for, and they spilled over the
    edge. Stored on the axes, the style survives any later redraw.
    """
    rc = theme.rc()
    for axis in ("x", "y"):
        for which in ("major", "minor"):
            settings = dict(
                direction=rc[f"{axis}tick.direction"],
                length=rc[f"{axis}tick.{which}.size"],
                width=rc[f"{axis}tick.{which}.width"],
                labelsize=rc[f"{axis}tick.labelsize"])
            ax.tick_params(axis=axis, which=which, **settings)
            try:
                ax.tick_params(axis=axis, which=which,
                               labelfontfamily=theme.fonts)
            except (TypeError, ValueError):       # matplotlib < 3.8
                pass


def render(fig, spec: PlotSpec, df: pd.DataFrame) -> RenderInfo:
    """Draw `spec` onto `fig` (which is cleared first)."""
    info = RenderInfo()
    theme = get_theme(spec.theme)
    fig.clear()

    if df is None or df.empty:
        return draw_into(fig.add_subplot(111), spec, df, info, theme)

    with mpl.rc_context(theme.rc()):
        ax = fig.add_subplot(111)
        draw_into(ax, spec, df, info, theme)
        if spec.y_break:
            problem = break_problem(spec, ax.get_ylim())
            if problem:
                info.warnings.append(problem)
            else:
                fig.clear()
                info = RenderInfo()
                top, bottom = draw_broken(fig, spec, df, info, theme)
                try:
                    settle_layout(fig, [(bottom, spec)])
                    restack(top, bottom, spec)
                except Exception:
                    pass
                return info
        try:
            settle_layout(fig, [(ax, spec)])
        except Exception:
            pass
    return info


#: Plot types whose Y axis measures something and can be cut.
BREAKABLE = ("bar", "box", "violin", "paired", "line", "scatter",
             "histogram")

#: Room between the two parts of a broken axis, as a share of its height.
BREAK_GAP = 0.03


def break_problem(spec: PlotSpec, natural: tuple) -> str:
    """Why this axis cannot be cut where asked, or "" if it can."""
    if spec.plot_type not in BREAKABLE or spec.lies_flat:
        return tr("Axe interrompu indisponible pour ce type de graphique.")
    if spec.log_y:
        return tr("Axe interrompu indisponible avec une échelle log Y.")
    low, high = spec.y_break_from, spec.y_break_to
    if low is None or high is None:
        return tr("Axe interrompu : indiquez où la coupure commence et où "
                  "elle finit.")
    bottom, top = natural
    if not (bottom < low < high < top):
        return tr("Axe interrompu : la coupure doit tomber entre {low:g} "
                  "et {high:g}, son début avant sa fin.").format(
                      low=bottom, high=top)
    return ""


def draw_broken(fig, spec: PlotSpec, df: pd.DataFrame, info: RenderInfo,
                theme: Theme, where=None):
    """The plot twice, on two stacked axes that share their X.

    The lower part runs up to the start of the cut and carries the X axis;
    the upper part starts at its end and carries what is drawn once - the
    statistics and their brackets, the legend, the title. Each part keeps
    the limit of its far side from the plot's own scaling.

    `where`, a tile of a composite figure, holds the two parts; without
    it they fill the figure.
    """
    share = min(max(spec.y_break_top, 0.1), 0.9)
    if where is None:
        # no hspace here: tight_layout refuses a grid that sets its own,
        # and restack() closes the gap once the layout is done
        top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={
            "height_ratios": [share, 1 - share]})
    else:
        tile = where.subgridspec(2, 1, height_ratios=[share, 1 - share],
                                 hspace=0.0)
        top = fig.add_subplot(tile[0])
        bottom = fig.add_subplot(tile[1], sharex=top)
    lower = spec.clone(spec.name)
    lower.stats_enabled = False
    lower.show_legend = False
    lower.title = ""
    lower.annotations = []
    lower.ymax = None
    draw_into(bottom, lower, df, RenderInfo(), theme)
    upper = spec.clone(spec.name)
    upper.ymin = None
    draw_into(top, upper, df, info, theme)

    bottom.set_ylim(bottom.get_ylim()[0], spec.y_break_from)
    top.set_ylim(spec.y_break_to, top.get_ylim()[1])
    # Each part shows its own range and nothing beyond: a point drawn
    # unclipped (so that it is not cut in half at an edge) would otherwise
    # show the low values below the upper part, in the cut.
    for part in (top, bottom):
        for artist in [*part.collections, *part.lines, *part.patches]:
            artist.set_clip_on(True)
    top.spines["bottom"].set_visible(False)
    bottom.spines["top"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    top.set_xlabel("")
    bottom.set_title("")
    label = top.get_ylabel() or bottom.get_ylabel()
    top.set_ylabel("")
    bottom.set_ylabel(label)

    # the cut, drawn as two short slants on each spine that is shown
    sides = [0.0] if spec.despine else [0.0, 1.0]
    slant = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=7,
                 linestyle="none", color="black", mec="black",
                 mew=theme.spine_width, clip_on=False, zorder=30)
    top.plot(sides, [0.0] * len(sides), transform=top.transAxes, **slant)
    bottom.plot(sides, [1.0] * len(sides), transform=bottom.transAxes,
                **slant)
    info.broken = True
    return top, bottom


def restack(top, bottom, spec: PlotSpec):
    """Put the two parts back against each other after the layout.

    tight_layout spaces axes as if they were separate plots; a cut axis
    wants its two halves a hair apart, the upper one taking its share of
    the height. The Y title is then centred on the whole.
    """
    lower = bottom.get_position()
    upper = top.get_position()
    y0, y1 = lower.y0, upper.y1
    height = y1 - y0
    gap = BREAK_GAP * height
    share = min(max(spec.y_break_top, 0.1), 0.9)
    upper_height = (height - gap) * share
    lower_height = height - gap - upper_height
    bottom.set_position([lower.x0, y0, lower.width, lower_height])
    top.set_position([lower.x0, y0 + lower_height + gap, lower.width,
                      upper_height])
    # only the height: matplotlib keeps placing it beside the tick labels
    bottom.yaxis.label.set_y((height / 2) / lower_height)


def centre_stacked_title(top, bottom):
    """The Y title at the middle of both parts together, as laid out now."""
    lower = bottom.get_position()
    upper = top.get_position()
    bottom.yaxis.label.set_y(((upper.y1 + lower.y0) / 2 - lower.y0)
                             / lower.height)


def keep_title_centred(top, bottom):
    """Centre the Y title again at every drawing, once the layout has run.

    In a composite figure the layout engine stacks the two parts itself:
    moving them after it (restack, or an axes locator) either comes undone
    at the next drawing or misleads the engine, whose margins are measured
    on the axes where it put them. Only the title is left to place.

    The layout engine runs at each drawing, and an export to SVG or PDF
    measures text a little differently from the screen: the parts move by
    a pixel or two, and a title centred once would drift with them. An
    invisible artist of the lower part, drawn before its axes, centres it
    with the places of that very drawing.
    """
    from matplotlib.artist import Artist
    from matplotlib.transforms import Bbox

    class Recentre(Artist):
        def draw(self, renderer):
            centre_stacked_title(top, bottom)

        def get_window_extent(self, renderer=None):
            return Bbox.null()

        def get_tightbbox(self, renderer=None):
            return None

    hook = Recentre()
    hook.set_in_layout(False)
    hook.set_zorder(-10)                 # before the axis and its title
    bottom.add_artist(hook)
    centre_stacked_title(top, bottom)


def settle_layout(fig, placed, layout=None):
    """Lay the figure out, fit the category names, and lay out again.

    The room under each bar is only known once the layout is, and the
    layout depends on the labels: a few passes settle both. When no name had
    to change, the first pass is the only one - most figures, and every
    curve, pay for a single layout as before.
    """
    lay_out = layout or (lambda: fig.tight_layout(pad=0.4))

    def layout():
        lay_out()
        for ax, spec in placed:
            if spec.is_round and ax.patches:
                room_for_pies(ax, max(1, len(spec.y)))

    layout()
    for _ in range(4):
        if not any([fit_category_labels(ax, spec) for ax, spec in placed]):
            break
        layout()


#: Plot types drawn differently when a second factor is given.
_SUBGROUPED = ("bar", "box", "violin", "contingency", "heatmap", "volcano")

#: Plots of values: a table of means has none to show.
_OF_VALUES = ("box", "violin", "paired", "histogram")


def missing_columns(spec: PlotSpec, df: pd.DataFrame) -> tuple[list, list]:
    """Columns the plot names that the table does not have.

    First those it is drawn from, without which it would not be the plot
    asked for; then those that only add to it - error bars, events,
    subjects - and whose absence is said, not drawn.
    """
    have = {str(c) for c in df.columns}
    drawn = [] if spec.plot_type == "survival" else list(spec.y)
    if spec.x and (spec.is_xy or spec.plot_type == "survival"):
        drawn.append(spec.x)
    if spec.group:
        drawn.append(spec.group)
    if spec.subgroup and spec.plot_type in _SUBGROUPED:
        drawn.append(spec.subgroup)
    extra = [c for c in spec.error_cols if c]
    if spec.uses_summary:
        extra += [c for c in (spec.summary_err, spec.summary_n,
                              spec.summary_low if spec.uses_limits else "")
                  if c]
    if spec.plot_type == "survival" and spec.event_col:
        extra.append(spec.event_col)
    if spec.plot_type == "survival" and spec.cox:
        drawn += [c for c in (*spec.cox_covariates, spec.cox_strata) if c]
    if spec.plot_type == "volcano" and spec.volcano_test == "paired_t" \
            and spec.subgroup and spec.volcano_subject:
        drawn.append(spec.volcano_subject)
    if spec.plot_type == "parts" and spec.parts_test and spec.parts_expected:
        extra.append(spec.parts_expected)
    if spec.is_nested:
        drawn.append(spec.stats_pair_by)
    elif spec.stats_pair_by and (spec.stats_enabled
                                 or spec.plot_type == "paired"):
        extra.append(spec.stats_pair_by)
    if spec.interpolate and spec.is_xy:
        extra += [c for c in (spec.interp_label, spec.interp_factor) if c]
    if spec.auc and spec.is_xy and spec.auc_subject:
        extra.append(spec.auc_subject)

    def gone(columns):
        return list(dict.fromkeys(c for c in columns if str(c) not in have))
    return gone(drawn), gone(extra)


def draw_into(ax, spec: PlotSpec, df: pd.DataFrame,
              info: RenderInfo | None = None, theme: Theme | None = None
              ) -> RenderInfo:
    """Draw one plot onto an existing axes.

    Split out of `render` so a multi-panel figure can place several plots on
    the same figure. The caller owns the rc_context and the layout.
    """
    info = info if info is not None else RenderInfo()
    _draw_into(ax, spec, df, info, theme or get_theme(spec.theme))
    guards.plain_formulas(ax, info.warnings)
    return info


#: Beyond, the names, the bars and the colours are unreadable, and a table of
#: ten thousand genes kept the window frozen for minutes.
MOST_GROUPS = 300

#: Beyond this many comparisons the redrawing would take seconds each time.
MOST_PAIRS = 1500

#: These have rows by the thousand, or do not draw one thing per group.
_OF_MANY = ("heatmap", "volcano", "roc", "bland_altman")


def _names_drawn(df: pd.DataFrame, spec: PlotSpec) -> int:
    """How many groups, or series, the plot would have."""
    if spec.plot_type in _OF_MANY:
        return 0
    if spec.group not in df.columns:
        return len(df) if spec.is_contingency and count_columns(df, spec) \
            else 0
    return int(df[spec.group].nunique())


def _too_many_pairs(count: int, spec: PlotSpec, info: RenderInfo) -> bool:
    """Whether comparing `count` groups two by two is out of reach."""
    pairs = count * (count - 1) // 2
    if pairs <= MOST_PAIRS:
        return False
    if spec.is_survival:                  # always two by two
        info.warnings.append(tr(
            "{groups} courbes font {pairs} comparaisons deux à deux : elles "
            "ne sont pas calculées. Le test global l'est.").format(
                groups=count, pairs=pairs))
        return True
    if spec.stats_mode == "vs_control":
        return False
    info.warnings.append(tr(
        "{groups} groupes font {pairs} comparaisons deux à deux : elles ne "
        "sont pas calculées. Comparez chaque groupe au contrôle (section "
        "Statistiques), ou gardez moins de groupes.").format(
            groups=count, pairs=pairs))
    return True


def _draw_into(ax, spec: PlotSpec, df: pd.DataFrame, info: RenderInfo,
               theme: Theme) -> RenderInfo:
    if df is None or df.empty:
        message = tr("Aucune donnée")
        if df is None and spec.dataset:
            # never another table in its place: that would be a figure of
            # other data under the same title
            message = tr("Table introuvable : « {name} »").format(
                name=spec.dataset)
            info.warnings.append(message)
        ax.text(0.5, 0.5, message, ha="center", va="center",
                transform=ax.transAxes, color="#999999")
        ax.set_axis_off()
        return info

    spec, df = guards.usable(spec, df, info.warnings)
    lost, unused = missing_columns(spec, df)
    if unused:
        info.warnings.append(tr("Colonne introuvable : {names}").format(
            names=", ".join(tr("« {name} »").format(name=c)
                            for c in unused)))
    if lost:
        # half a plot drawn from what is left would pass for the real one
        message = tr("Colonne introuvable : {names}").format(
            names=", ".join(tr("« {name} »").format(name=c)
                            for c in lost))
        info.warnings.append(message)
        ax.text(0.5, 0.5, message + "\n" + tr(
                    "Renommée ou supprimée ? Choisissez-la de nouveau dans "
                    "Mise en forme."),
                ha="center", va="center", transform=ax.transAxes,
                color="#999999", wrap=True)
        ax.set_axis_off()
        return info

    if spec.summary and spec.plot_type in _OF_VALUES:
        message = tr("Ce graphique montre des mesures, et la table n'a que "
                     "des moyennes déjà calculées : seules les barres "
                     "peuvent les tracer.")
        info.warnings.append(message)
        _no_data(ax, message)
        return info

    count = _names_drawn(df, spec)
    if count > MOST_GROUPS:
        message = tr(
            "{count} groupes : aucune figure ne peut les montrer, et la "
            "fenêtre se figerait. Pour un test par ligne (gènes, protéines), "
            "choisissez « Volcan » ; pour les voir ensemble, « Carte de "
            "chaleur ». Sinon, vérifiez la colonne de « Grouper par »."
            ).format(count=count)
        info.warnings.append(message)
        _no_data(ax, message)
        return info

    drawer = DRAWERS.get(spec.plot_type, draw_bar)
    try:
        positions, tops = drawer(ax, df, spec, theme, info)
    except Exception as exc:       # keep the window alive, but keep the trace
        diagnostics.exception(
            tr("Rendu de « {name} » ({kind})").format(
                name=spec.name, kind=spec.plot_type), exc)
        info.warnings.append(
            tr("Erreur de rendu : {error} - détails dans Aide > Journal."
               ).format(error=exc))
        positions, tops = {}, {}

    _finish_axes(ax, spec, theme, info)
    pin_ticks(ax, theme)

    if spec.uses_summary:
        info.groups = list(info.summaries)
        info.descriptives = summary.describe(info.summaries)
        if spec.stats_enabled and positions:
            groups = {name: s.stand_in() for name, s
                      in info.summaries.items() if s.testable}
            left_out = [n for n in info.summaries if n not in groups]
            if spec.uses_limits:
                info.warnings.append(tr(
                    "Des limites haute et basse ne disent pas le SD : les "
                    "groupes sont tracés, pas comparés."))
            elif left_out:
                info.warnings.append(tr(
                    "Sans SD ou sans effectif, non comparé : {names}").format(
                        names=", ".join(left_out)))
            if len(groups) > 1:
                _run_statistics(ax, groups, positions, tops, spec, theme, df,
                                info)
    elif spec.is_categorical:
        groups = info.stat_groups or extract_groups(df, spec)
        info.groups = list(groups)
        info.descriptives = recall(st.describe, groups)
        if info.nested:
            info.descriptives = [_with_measures(row, info.nested[
                row["Groupe"]]) for row in info.descriptives]
        # Flagging outliers is descriptive, not inferential: it does not wait
        # for the comparisons to be switched on, and it never drops a point.
        info.outliers = recall(st.outliers, groups, 0.05,
                               spec.outlier_method, spec.outlier_q / 100)
        if spec.stats_enabled and positions:
            _run_statistics(ax, groups, positions, tops, spec, theme, df, info)

    _finish_legend(ax, spec, theme)
    for ann in spec.annotations:
        data = ann if isinstance(ann, dict) else ann.__dict__
        if not data.get("text"):
            continue
        ax.text(data.get("x", 0.5), data.get("y", 0.95),
                data["text"], transform=ax.transAxes,
                fontsize=data.get("size", theme.base_size),
                color=data.get("color", "#000000"),
                ha=data.get("ha", "center"),
                fontweight="bold" if data.get("bold") else "normal",
                fontstyle="italic" if data.get("italic") else "normal")
    return info


def _with_measures(row: dict, subjects: dict) -> dict:
    """n counts the subjects; how many measures they gave comes beside."""
    out = {}
    for key, value in row.items():
        out[key] = value
        if key == "n":
            out["Mesures"] = int(sum(v.size for v in subjects.values()))
    return out


def _values_footer() -> str:
    return tr("Les diagnostics de normalité, les effectifs et les valeurs "
              "atypiques restent consultables (onglets Descriptives et "
              "Aberrantes). Le choix du test peut être modifié dans la "
              "section Statistiques.")


def recommend(spec: PlotSpec, groups: dict, two_factor: bool) -> dict:
    """The recommended test, from the design declared - and why, in words.

    Never from Shapiro-Wilk or Levene: with few values, not finding a
    departure proves nothing, and a test chosen on the data it then tests
    is not the test it claims to be. The design is said by the user; a
    before-after plot says it by itself. Where the design does not settle
    the question - unknown, several factors, several times - nothing is
    run and the reason is given.

    Returns {"test": key or None, "title", "body", "footer"}.
    """
    k = len(groups)
    design = "paired" if spec.plot_type == "paired" else spec.design
    if spec.uses_summary:
        footer = tr("Calculé à partir des moyennes, des SD et des effectifs "
                    "saisis : le résultat est celui des mesures elles-mêmes, "
                    "mais la normalité et les valeurs atypiques ne peuvent "
                    "pas être vérifiées. Le choix du test peut être modifié "
                    "dans la section Statistiques.")
    else:
        footer = _values_footer()

    def advice(test, title, body):
        return {"test": test, "title": title, "body": body, "footer": footer}

    if two_factor:
        return advice(None, tr("Aucun test recommandé automatiquement"), tr(
            "Deux facteurs croisés : le test dépend de la question posée. "
            "Laissez-vous guider par « Quelle analyse choisir ? », dans la "
            "section Statistiques, ou choisissez-le vous-même ; l'onglet "
            "ANOVA 2 facteurs donne l'effet de chaque facteur."))
    if design == "nested":
        return advice("nested", tr("Test recommandé : modèle imbriqué"), tr(
            "Chaque sujet a donné plusieurs mesures. Elles se ressemblent, "
            "et ne valent pas autant de sujets : le modèle imbriqué compare "
            "les groupes d'après la variation d'un sujet à l'autre, tout en "
            "tenant compte du nombre de mesures de chacun."))
    if design not in ("independent", "paired"):
        return advice(None, tr("Précisez le plan expérimental"), tr(
            "Les groupes sont-ils indépendants, s'agit-il des mêmes sujets "
            "dans chaque groupe, ou chaque sujet a-t-il donné plusieurs "
            "mesures (cellules, puits) ? Indiquez-le dans « Plan "
            "expérimental », section Statistiques : le test en dépend."))
    if design == "paired" and spec.uses_summary:
        return advice(None, tr("Test impossible à partir de résumés"), tr(
            "Comparer deux mesures des mêmes sujets demande la différence de "
            "chacun : des moyennes et des SD par condition ne la contiennent "
            "pas. Il faut les mesures, sujet par sujet."))
    if design == "paired":
        if k == 2:
            return advice("paired_t", tr("Test recommandé : t apparié"), tr(
                "Deux conditions mesurées sur les mêmes sujets ont été "
                "identifiées. Le test t apparié compare la moyenne de leurs "
                "différences à zéro."))
        return advice(None, tr("Aucun test recommandé automatiquement"), tr(
            "Plusieurs temps ou conditions mesurés sur les mêmes sujets : "
            "le test dépend de la question posée. Laissez-vous guider par « "
            "Quelle analyse choisir ? », dans la section Statistiques, ou "
            "choisissez-le vous-même, par exemple l'ANOVA à mesures "
            "répétées, ou le modèle mixte s'il manque des mesures."))
    if k == 2:
        return advice("welch", tr("Test recommandé : Welch"), tr(
            "Deux groupes indépendants ont été identifiés. Le test de Welch "
            "compare leurs moyennes sans supposer des variances égales."))
    t3 = spec.posthoc == "dunnett_t3" or spec.stats_mode == "vs_control"
    posthoc = "Dunnett T3" if t3 else "Games-Howell"
    return advice("welch_anova", tr(
        "Test recommandé : ANOVA de Welch, puis {posthoc}").format(
            posthoc=posthoc), tr(
        "{count} groupes indépendants ont été identifiés. L'ANOVA de Welch "
        "compare leurs moyennes sans supposer des variances égales ; les "
        "paires sont comparées par {posthoc}, qui tient compte des "
        "comparaisons multiples.").format(count=k, posthoc=posthoc))


def _run_statistics(ax, groups, positions, tops, spec: PlotSpec, theme: Theme,
                    df: pd.DataFrame, info: RenderInfo):
    """Compare the groups and draw the brackets, or explain why it cannot."""
    if _too_many_pairs(len(groups), spec, info):
        return
    test = spec.stats_test
    if not spec.uses_summary:
        info.diagnostics = recall(st.assumption_checks, groups)
    elif test not in summary.TESTS:
        info.warnings.append(tr(
            "« {test} » demande les mesures : à partir de moyennes, de SD et "
            "d'effectifs, seuls les tests t non appariés, l'ANOVA (classique "
            "ou de Welch) et Dunnett se calculent.").format(
                test=tr(STATS_TEST.label(test))))
        return
    crossed = info.stat_pairs is not None
    if spec.says_nested and not spec.uses_summary and not spec.is_nested:
        info.warnings.append(tr(
            "Plusieurs mesures par sujet : choisissez la colonne qui nomme "
            "les sujets, dans la section Statistiques. Sans elle, chaque "
            "mesure compterait pour un sujet."))
        return
    if test == "nested" and (crossed or not spec.is_nested):
        info.warnings.append(tr(
            "Le modèle imbriqué compare les groupes d'un seul facteur, en "
            "barres, en boîtes ou en violons. Avec deux facteurs, gardez « "
            "Plusieurs mesures par sujet » dans « Plan expérimental » et "
            "choisissez un autre test : chaque sujet y compte par la "
            "moyenne de ses mesures."))
        return
    if test not in st.PAIRED_TESTS and not spec.uses_summary:
        _warn_of_the_unit(df, spec, info, crossed)
    if test == "auto":
        info.recommendation = recommend(spec, groups,
                                        info.stat_pairs is not None)
        test = info.recommendation["test"]
        if test is None:                  # the design does not settle it
            info.warnings.append(info.recommendation["title"])
            return
    info.test_used = test
    if test in st.CONTROL_TESTS:
        if spec.stats_mode != "vs_control" or spec.stats_control not in groups:
            info.warnings.append(
                tr("Dunnett compare chaque groupe au contrôle : choisissez "
                "« vs contrôle » et le groupe de référence."))
            return
        if info.stat_pairs is not None:
            info.warnings.append(
                tr("Dunnett indisponible sur des barres groupées à deux "
                "facteurs."))
            return

    if test == "nested":
        _run_nested(ax, groups, positions, tops, spec, theme, info)
        return
    if test == "mixed":
        _run_mixed(ax, groups, positions, tops, spec, theme, df, info)
        return
    paired = None
    if test in st.PAIRED_TESTS:
        if info.stat_pairs is not None:
            info.warnings.append(
                tr("Test apparié indisponible sur des barres groupées à deux "
                "facteurs."))
            return
        paired = extract_paired(df, spec)
        if paired is None:
            info.warnings.append(
                tr("Test apparié : choisissez la colonne d'appariement "
                "(sujet, patient, réplicat) dans la section Statistiques."))
            return
        _warn_of_replicates(df, spec, info)

    # the pairs asked for are paired: so is the global test above them
    several = len(paired or {}) > 2
    if test == "rm_anova" or (test == "paired_t" and several):
        rows, message = recall(st.repeated_measures_anova, paired)
        info.anova, info.anova_message = rows, message
        info.anova_title = "ANOVA à mesures répétées"
        if rows:
            effect = rows[0]
            info.omnibus = ("ANOVA à mesures répétées", effect["F"],
                            effect["p"])
            _suggest_mixed(paired, info)
        elif message:
            info.warnings.append(message)
    elif test == "friedman" or (test == "wilcoxon" and several):
        if len(paired) < 3:
            info.warnings.append(tr(
                "Friedman compare au moins trois conditions : pour deux, "
                "choisissez « Wilcoxon apparié »."))
            return
        found = recall(st.friedman, paired)
        if not found["mean_ranks"]:
            info.warnings.append(tr(
                "Friedman : il faut au moins deux sujets mesurés dans toutes "
                "les conditions."))
            if test == "friedman":
                return
        else:
            info.friedman = found
            info.omnibus = ("Friedman", found["stat"], found["p"])
    elif len(groups) > 2 and info.stat_pairs is None:
        info.omnibus = recall(st.omnibus, groups, test)
    comps = recall(st.pairwise, groups, test, spec.stats_correction,
                   spec.stats_mode, spec.stats_control,
                   pairs=info.stat_pairs, paired=paired,
                   posthoc=spec.posthoc)
    info.comparisons = comps
    if not comps and paired is not None:
        info.warnings.append(
            tr("Aucun sujet mesuré dans les deux groupes : appariement "
            "impossible avec cette colonne."))
    draw_brackets(ax, comps, positions, tops, spec, theme)


def _warn_of_the_unit(df: pd.DataFrame, spec: PlotSpec, info: RenderInfo,
                      crossed: bool):
    """Cells counted as mice are the commonest way to a false discovery."""
    if spec.is_nested:
        seen: dict = {}
        for label, subjects in info.nested.items():
            for name in subjects:
                seen.setdefault(name, []).append(label)
        twice = [name for name, labels in seen.items() if len(labels) > 1]
        if twice:
            info.warnings.append(tr(
                "Des noms de sujets reviennent d'un groupe à l'autre "
                "({names}) : ils sont comptés comme des sujets différents. "
                "Si ce sont les mêmes, choisissez « Mêmes sujets (apparié) » "
                "dans « Plan expérimental ».").format(
                    names=", ".join(twice[:3])
                    + (", ..." if len(twice) > 3 else "")))
        return
    name, most = design.repeats(df, spec, crossed)
    if most > 1:
        info.warnings.append(tr(
            "« {name} » : jusqu'à {count} mesures d'un même sujet dans un "
            "groupe, comptées ici comme autant de sujets ; les p sont trop "
            "petits. Choisissez « Plusieurs mesures par sujet » dans « Plan "
            "expérimental ».").format(name=name, count=most))


#: Why the nested model could not be fitted, in words.
_NOT_NESTED = {
    "groups": "Modèle imbriqué : deux groupes au minimum sont nécessaires.",
    "alone": "Modèle imbriqué : il faut au moins deux sujets par groupe. Les "
             "mesures d'un seul sujet, si nombreuses soient-elles, ne "
             "disent rien des autres.",
    "single": "Modèle imbriqué : chaque sujet n'a qu'une mesure. Choisissez "
              "« Groupes indépendants » dans « Plan expérimental ».",
    "copies": "Modèle imbriqué : les mesures de chaque sujet sont "
              "identiques. Ce sont des copies, pas des mesures répétées.",
    "estimate": "Modèle imbriqué : trop peu de sujets, ou des nombres de "
                "mesures trop inégaux, pour ce calcul. Choisissez un autre "
                "test : chaque sujet y comptera par la moyenne de ses "
                "mesures.",
}


def _run_nested(ax, groups, positions, tops, spec, theme, info):
    """Groups of subjects measured several times each."""
    found = recall(mixed.nested, info.nested)
    if found["problem"]:
        info.warnings.append(tr(_NOT_NESTED[found["problem"]]))
        return
    test = found["effects"][0][1]
    info.anova_title = "Modèle imbriqué"
    info.anova = mixed_rows(found, spec)
    info.anova_message = tr(
        "{subjects} sujets, {observations} mesures ; {share:.0f} % de la "
        "variance vient des sujets").format(
            subjects=found["subjects"], observations=found["observations"],
            share=100 * found["share"])
    info.omnibus = ("Modèle imbriqué", float(test["F"]), test["p"])
    info.nesting = {key: found[key] for key in (
        "subjects", "observations", "share", "measures")}
    info.estimates = [{
        "Groupe": row["name"], "n": row["n"], "Mesures": count,
        "Moyenne observée": row["observed"],
        "Moyenne du modèle": row["mean"], "Erreur type": row["se"],
        "IC 95 % bas": row["low"], "IC 95 % haut": row["high"]}
        for row, count in zip(mixed.means(found), found["measures"])]
    pairs = ([(spec.stats_control, g) for g in groups
              if g != spec.stats_control]
             if spec.stats_mode == "vs_control"
             and spec.stats_control in groups
             else list(itertools.combinations(groups, 2)))
    info.comparisons = st.mixed_pairs(
        found, {name: name for name in groups}, groups, pairs,
        spec.stats_correction, "nested")
    draw_brackets(ax, info.comparisons, positions, tops, spec, theme)


def _suggest_mixed(paired: dict, info: RenderInfo):
    """A subject missing once was left out whole: the mixed model keeps it."""
    present = {s for values in paired.values() for s, v in values.items()
               if np.isfinite(v)}
    left_out = len(present) - len(st.complete_cases(paired)[1])
    if left_out:
        info.warnings.append(tr(
            "{count} sujet(s) incomplet(s) laissé(s) de côté par l'ANOVA : "
            "« Modèle mixte (mesures manquantes) » les garde.").format(
                count=left_out))


#: Why the mixed model could not be fitted, in words.
_NOT_MIXED = {
    "conditions": "Modèle mixte : deux conditions au minimum sont "
                  "nécessaires.",
    "levels": "Deux niveaux au minimum sont nécessaires par facteur.",
    "empty": "Certaines combinaisons n'ont aucune donnée.",
    "subjects": "Modèle mixte : il faut au moins deux sujets mesurés "
                "plusieurs fois.",
    "independent": "Modèle mixte : aucun sujet n'est mesuré plusieurs fois. "
                   "Vérifiez la colonne d'appariement ; pour des sujets "
                   "tous différents, l'ANOVA à deux facteurs convient.",
    "estimate": "Modèle mixte : ces données ne permettent pas d'estimer la "
                "variance entre sujets et celle des mesures.",
}


def _run_mixed(ax, groups, positions, tops, spec, theme, df, info):
    """The mixed model, on one factor or on two crossed ones."""
    crossed = info.stat_pairs is not None
    data = extract_cells(df, spec) if crossed else extract_paired(df, spec)
    info.anova, info.anova_message = [], ""      # not beside another ANOVA
    if data is None:
        info.warnings.append(
            tr("Test apparié : choisissez la colonne d'appariement "
               "(sujet, patient, réplicat) dans la section Statistiques."))
        return
    _warn_of_replicates(df, spec, info, crossed)
    if crossed:
        found = recall(mixed.two_factors, data, spec.group, spec.subgroup,
                       spec.repeated_factor)
        named = {f"{a}{CELL_SEP}{b}": (a, b) for a, b in data}
        pairs = info.stat_pairs
    else:
        found = recall(mixed.one_factor, data)
        named = {name: name for name in data}
        pairs = ([(spec.stats_control, g) for g in groups
                  if g != spec.stats_control]
                 if spec.stats_mode == "vs_control"
                 and spec.stats_control in groups
                 else list(itertools.combinations(groups, 2)))
    if not found["problem"] and not all(
            np.isfinite(test["p"]) for _, test in found["effects"]):
        found = {"problem": "estimate"}
    if found["problem"]:
        info.warnings.append(tr(_NOT_MIXED[found["problem"]]))
        return
    info.anova_title = "Modèle mixte"
    info.anova = mixed_rows(found, spec)
    info.anova_message = mixed_message(found, spec)
    if not crossed:
        test = found["effects"][0][1]
        info.omnibus = ("Modèle mixte", float(test["F"]), test["p"])
    if found["variances"][0][1] < 0:
        info.warnings.append(tr(
            "Variance entre sujets négative : deux mesures d'un même sujet "
            "ne se ressemblent pas plus que celles de deux sujets. "
            "Vérifiez la colonne d'appariement."))
    if crossed and spec.repeated_factor == "auto" \
            and found["repeated"] == "both":
        info.warnings.append(tr(
            "Les mêmes noms de sujets se retrouvent dans chaque « {a} » et "
            "chaque « {b} » : ils sont pris pour les mêmes sujets. Si des "
            "sujets différents portent le même nom, indiquez dans « Mêmes "
            "sujets dans » lequel des deux facteurs est répété.").format(
                a=spec.group, b=spec.subgroup))
    info.mixed = {key: found[key] for key in (
        "subjects", "incomplete", "observations", "repeated")}
    info.mixed["epsilon"] = any("p_gg" in t for _, t in found["effects"])
    label = {condition: name for name, condition in named.items()}
    info.estimates = [{
        "Groupe": label[row["name"]], "n": row["n"],
        "Moyenne observée": row["observed"],
        "Moyenne du modèle": row["mean"], "Erreur type": row["se"],
        "IC 95 % bas": row["low"], "IC 95 % haut": row["high"]}
        for row in mixed.means(found)]
    # one value per subject, as the model saw them
    seen = {name: np.array([v for v in data[condition].values()
                            if np.isfinite(v)])
            for name, condition in named.items()}
    info.comparisons = st.mixed_pairs(found, named, seen, pairs,
                                      spec.stats_correction)
    draw_brackets(ax, info.comparisons, positions, tops, spec, theme)


def mixed_rows(found: dict, spec: PlotSpec) -> list[dict]:
    """The effects, then the variances: the table of the Analyses panel."""
    nothing = float("nan")
    corrected = any("p_gg" in test for _, test in found["effects"])
    rows = []
    for source, test in found["effects"]:
        row = {"Source": source, "ddl": test["df"], "ddl (dén.)": test["ddf"],
               "F": float(test["F"]), "p": test["p"]}
        if corrected:
            row["p (Greenhouse-Geisser)"] = test.get("p_gg", nothing)
        rows.append({**row, "Variance": nothing, "SD": nothing})
    for source, variance in found["variances"]:
        if " x " in source:
            source = tr("Sujets x {factor}").format(
                factor=source.split(" x ", 1)[1])
        row = {"Source": source, "ddl": nothing, "ddl (dén.)": nothing,
               "F": nothing, "p": nothing}
        if corrected:
            row["p (Greenhouse-Geisser)"] = nothing
        rows.append({**row, "Variance": float(variance),
                     "SD": float(np.sqrt(variance)) if variance >= 0
                     else nothing})
    return rows


def mixed_message(found: dict, spec: PlotSpec) -> str:
    """Who was measured, and what was understood of the design."""
    parts = [tr("{subjects} sujets, dont {incomplete} incomplet(s), tous "
                "gardés ; {observations} mesures").format(**{
                    key: found[key] for key in ("subjects", "incomplete",
                                                "observations")})]
    if found["repeated"] != "one":
        parts.append({
            "second": tr("mêmes sujets pour chaque « {b} », sujets "
                         "différents selon « {a} »"),
            "first": tr("mêmes sujets pour chaque « {a} », sujets "
                        "différents selon « {b} »"),
            "both": tr("mêmes sujets pour chaque « {a} » et chaque "
                       "« {b} »")}[found["repeated"]].format(
                           a=spec.group, b=spec.subgroup))
    for _, test in found["effects"]:
        if "epsilon" in test:
            parts.append(tr("Greenhouse-Geisser epsilon = {epsilon:.3f}"
                            ).format(epsilon=test["epsilon"]))
            break
    return " ; ".join(parts)


def series_colors(spec: PlotSpec, labels: list[str]) -> list[str]:
    """Colours the renderer would assign to `labels` (used by the UI)."""
    return _colors(spec, get_theme(spec.theme), labels)


def forget_default_colors(spec: PlotSpec, labels: list[str]):
    """Keep only the colours that differ from those of the palette."""
    usual = color_cycle(spec.palette or get_theme(spec.theme).palette,
                        len(labels))
    spec.custom_colors = {
        name: color for name, color in spec.custom_colors.items()
        if name not in labels
        or str(color).lower() != usual[labels.index(name)].lower()}


def unmeasured(ax) -> list[str]:
    """The axes ("x", "y") whose ticks were placed one by one, under names.
    Nothing lies between two groups; and a limit of a million there would
    draw five million small ticks, the window frozen meanwhile."""
    return [name for name in "xy"
            if isinstance(getattr(ax, f"{name}axis").get_major_locator(),
                          mpl.ticker.FixedLocator)]


def _finish_axes(ax, spec: PlotSpec, theme: Theme, info: RenderInfo):
    if spec.title:
        ax.set_title(spec.title)
    if spec.is_round:
        return                          # no axes to finish
    if spec.is_forest:
        # the titles and limits of the curves are times and survival
        spec = replace(spec, log_x=False, log_y=False, xmin=None, xmax=None,
                       ymin=None, ymax=None, xlabel="", ylabel="")
    if spec.xlabel:
        ax.set_xlabel(spec.xlabel)
    if spec.ylabel:
        ax.set_ylabel(spec.ylabel)
    if spec.plot_type in ("heatmap", "parts") and (spec.log_x or spec.log_y):
        # left over from another type: names and shares have no logarithm
        spec = replace(spec, log_x=False, log_y=False)
    impossible = guards.scale_problem(ax, spec)
    if spec.log_x and "x" not in impossible:
        ax.set_xscale("log")
    if spec.log_y and "y" not in impossible:
        ax.set_yscale("log")
    for name in impossible:
        info.warnings.append(tr("Échelle log {axis} impossible : aucune "
                                "valeur positive.").format(axis=name.upper()))
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    if spec.ymin is not None or spec.ymax is not None:
        ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
    if spec.minor_ticks:
        ax.minorticks_on()
        for name in unmeasured(ax):
            getattr(ax, f"set_{name}ticks")([], minor=True)
    ax.grid(spec.grid_x, axis="x")
    ax.grid(spec.grid_y, axis="y")
    if spec.despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    if spec.tick_rotation:
        for lab in ax.get_xticklabels():
            lab.set_rotation(spec.tick_rotation)
            lab.set_ha("right" if spec.tick_rotation > 0 else "left")


def _finish_legend(ax, spec: PlotSpec, theme: Theme):
    handles, labels = ax.get_legend_handles_labels()
    if not spec.show_legend or not handles:
        return
    kwargs = dict(title=spec.legend_title or None, ncol=max(spec.legend_ncol, 1),
                  fontsize=theme.base_size, markerscale=1.3,
                  borderpad=0.2, borderaxespad=0.4)
    loc = spec.legend_loc
    if spec.is_contingency and spec.contingency_view != "grouped":
        # read like the bars, top segment first; and stacked to the top,
        # the bars leave no corner where "best" could put the legend
        handles, labels = handles[::-1], labels[::-1]
        if loc == "best":
            loc = "outside right"
    if spec.plot_type == "parts":
        if not spec.is_round:
            handles, labels = handles[::-1], labels[::-1]
        loc = "outside right" if loc == "best" else loc
    if loc == "outside right":
        ax.legend(handles, labels, loc="center left",
                  bbox_to_anchor=(1.02, 0.5), **kwargs)
    elif loc == "outside top":
        ax.legend(handles, labels, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), **kwargs)
    else:
        ax.legend(handles, labels, loc=loc, **kwargs)
