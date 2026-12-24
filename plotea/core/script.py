"""A figure and its statistics as a Python script that stands on its own.

For the supplementary files of an article, or a colleague without Plotea:
the script reads the CSV written beside it, does the tests again with SciPy,
draws the figure with matplotlib, and sets its results against those Plotea
found. It needs numpy, pandas, SciPy and matplotlib, not Plotea.

It is written to be read: the steps in the order one would do them, and only
the functions this figure needs (`script_parts.py`), copied above them.
`check` runs it before it is handed over: a script that did not find
Plotea's results is not given without saying so.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import io
import math
import os
import platform
import pprint
import tempfile
import textwrap
import warnings
from dataclasses import dataclass, field, fields

import matplotlib as mpl
import numpy as np
import pandas as pd
import scipy
from matplotlib.figure import Figure

from .. import __version__
from ..i18n import tr
from . import fitting, guards, plotting, script_parts  # noqa: F401 (see COPIED)
from . import stats as st
from .enums import CORRECTION, FIT_MODEL, PLOT_TYPE, STATS_TEST
from .plotspec import PlotSpec
from .themes import HATCHES, get_theme

HERE = os.path.dirname(os.path.abspath(__file__))

#: What a script imports, by the name that needs it.
IMPORTS = {
    "itertools": "import itertools", "math": "import math",
    "hashlib": "import hashlib",
    "textwrap": "import textwrap",
    "Path": "from pathlib import Path",
    "dataclass": "from dataclasses import dataclass, field",
    "mpl": "import matplotlib as mpl", "np": "import numpy as np",
    "pd": "import pandas as pd",
    "Figure": "from matplotlib.figure import Figure",
    "TwoSlopeNorm": "from matplotlib.colors import TwoSlopeNorm",
    "integrate": "from scipy import integrate",
    "special": "from scipy import special",
    "stats": "from scipy import stats", "sps": "from scipy import stats as sps",
    "hierarchy": "from scipy.cluster import hierarchy",
    "brentq": "from scipy.optimize import brentq",
    "curve_fit": "from scipy.optimize import curve_fit",
    "least_squares": "from scipy.optimize import least_squares",
}
#: The modules functions are copied from. A frozen build carries their
#: sources (plotea.spec), and what they import because this module imports
#: them all.
COPIED = ("script_parts", "mixed", "ranks", "auc", "roc", "parts", "cox",
          "plotting", "fitting")
_STANDARD = ("itertools", "math", "hashlib", "textwrap", "Path",
             "dataclass")

#: Most values of a kind set against Plotea's: a proteome has thousands.
MOST = 60


@dataclass
class Script:
    """The script, its data, and what is to be known of it."""
    code: str = ""
    data: bytes = b""
    problem: str = ""                    # why there is no script
    notes: list = field(default_factory=list)   # what it does not redo


# --------------------------------------------------------------------------
# Copying functions
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _library(module: str) -> tuple[dict, dict]:
    """{name: source} and {name: names it uses} of a module of the engine."""
    if module not in COPIED:
        raise KeyError(module)
    with open(os.path.join(HERE, module + ".py"), encoding="utf-8") as handle:
        text = handle.read()
    lines = text.splitlines()
    sources, uses = {}, {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        else:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(
            node, "decorator_list", [])])
        for name in names:
            sources[name] = "\n".join(lines[start - 1:node.end_lineno])
            uses[name] = {n.id for n in ast.walk(node)
                          if isinstance(n, ast.Name)}
    return sources, uses


def _copied(module: str, wanted) -> list[tuple[str, str]]:
    """(name, source) of these functions and of all they call, in order."""
    sources, uses = _library(module)
    kept, todo = set(), [name for name in wanted if name in sources]
    while todo:
        name = todo.pop()
        if name not in kept:
            kept.add(name)
            todo += [n for n in uses[name] if n in sources]
    return [(name, text) for name, text in sources.items() if name in kept]


def _names(code: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Name)}


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def _lit(value) -> str:
    """A value as Python writes it, numpy's types aside."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isinf(value):
            return "np.inf" if value > 0 else "-np.inf"
        value = float(f"{value:.12g}")       # 0.6, not 0.6000000000000001
        return repr(int(value)) if value == int(value) and abs(
            value) < 1e9 else repr(value)
    return repr(value)


def _wrapped(name: str, value) -> str:
    """`name = value`, a long list or dict on several lines."""
    line = f"{name} = {value!r}"
    if len(line) < 79:
        return line
    text = pprint.pformat(value, width=74, sort_dicts=False)
    head, body, tail = text[0], text[1:-1], text[-1]
    return f"{name} = {head}\n    " + "\n    ".join(
        part.strip() if part.startswith(" ") else part
        for part in body.splitlines()) + f",\n{tail}"


def _plain(spec: PlotSpec) -> PlotSpec:
    """The spec with a number wherever a number is due.

    A project file is not checked when it is read, and its settings end in
    code that Plotea runs: a text in place of a width would be code too.
    Raises ValueError or TypeError.
    """
    values = spec.to_dict()
    for entry in fields(PlotSpec):
        value = values[entry.name]
        kind = str(entry.type)
        if value is None and "None" in kind:
            continue
        if kind == "bool":
            values[entry.name] = bool(value)
        elif kind.startswith(("float", "int")):
            values[entry.name] = (int if kind == "int" else float)(value)
        elif kind == "str":
            values[entry.name] = str(value)
        elif kind == "list[str]":
            values[entry.name] = [str(v) for v in value]
    values["annotations"] = [
        {**one, **{k: float(one[k]) for k in ("x", "y", "size") if k in one}}
        for one in values["annotations"]]
    values["custom_colors"] = {str(k): str(v) for k, v
                               in values["custom_colors"].items()}
    return PlotSpec.from_dict(values)


class _Writer:
    """The body of the script, and Plotea's results to set beside its own."""

    def __init__(self, spec: PlotSpec, df: pd.DataFrame, info, notes: list):
        self.spec, self.df, self.info, self.notes = spec, df, info, notes
        self.fitted = "series"     # the points the curves are fitted to
        self.theme = get_theme(spec.theme)
        self.sizes = plotting._sizes(spec, self.theme)
        self.lines: list[str] = []
        self.borrowed: list[tuple[str, str]] = []    # (module, function)
        self.expected: dict = {}
        self.labels: set[str] = set()        # columns whose values are names

    def add(self, *lines: str):
        for line in lines:
            self.lines += line.split("\n")

    def say(self, comment: str):
        """A comment, wrapped."""
        words, line = comment.split(), "#"
        for word in words:
            if len(line) + len(word) > 77:
                self.lines.append(line)
                line = "#"
            line += " " + word
        self.lines.append(line)

    def part(self, title: str):
        rule = "# " + "-" * 70
        self.add("", "", rule, f"# {title}", rule)

    def borrow(self, module: str, *names: str):
        self.borrowed += [(module, name) for name in names]

    def expect(self, *key, value, within: float | None = None,
               ratio: float = 1e-6, floor: float = 1e-12):
        """A result of Plotea's: the script must find it again, within
        `within` or this ratio of it.

        A p-value is compared as closely when it is tiny; `floor` is for
        those computed by numerical integration, exact to so much only.
        """
        if value is None or not np.isfinite(value):
            return
        value = float(value)
        if within is None:
            within = abs(value) * ratio
        if key[0] in ("p", "p_adj") and floor == 1e-12:
            floor = 1e-300
        self.expected[key] = (value, float(f"{max(within, floor):.1e}"))


# --------------------------------------------------------------------------
# Data and descriptive statistics
# --------------------------------------------------------------------------
def _colors(w: _Writer, names: list[str]):
    colors = plotting._colors(w.spec, w.theme, names)
    w.add(_wrapped("COLORS", dict(zip(names, colors))))


def _subjects(w: _Writer):
    """`nest`: {group: {subject: its measures}}; `groups`: their means."""
    spec, subject = w.spec, w.spec.stats_pair_by
    w.say(tr("Chaque sujet a donné plusieurs mesures : c'est lui qui compte, "
             "par leur moyenne, et non chaque mesure."))
    w.labels.add(subject)
    if spec.group in w.df.columns:
        w.labels.add(spec.group)
        two = spec.plot_type == "bar" and spec.subgroup
        factors = [spec.group, spec.subgroup] if two else spec.group
        w.add(f"nest = {{name: measures_of(part[{subject!r}], "
              f"part[{spec.y[0]!r}])",
              f"        for name, part in data.groupby({factors!r}, "
              "sort=False)}")
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.add(_wrapped("columns", columns),
              f"nest = {{name: measures_of(data[{subject!r}], data[name])",
              "        for name in columns}")
    w.add("nest = {name: found for name, found in nest.items() if found}")


_MEANS = ("{name: np.array([values.mean() for values in found.values()])",
          "for name, found in nest.items()}")


def _groups(w: _Writer):
    """`groups`: the values of each group."""
    spec = w.spec
    if spec.is_nested:
        _subjects(w)
        w.add(f"groups = {_MEANS[0]}", f"          {_MEANS[1]}")
    elif spec.group in w.df.columns:
        w.labels.add(spec.group)
        w.add(f"groups = values_by(data, {spec.group!r}, {spec.y[0]!r})")
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.add(_wrapped("columns", columns),
              "groups = {name: finite(data[name]) for name in columns}")


def _describe(w: _Writer, source: str = "groups", key: str = "name"):
    w.add(f"for name, values in {source}.items():",
          f'    results["n", {key}] = values.size',
          f'    results["mean", {key}] = values.mean()',
          "    if values.size > 1:",
          f'        results["sd", {key}] = values.std(ddof=1)')
    # a histogram shows no table of them, but its script compares them
    for row in w.info.descriptives or st.describe(w.info.stat_groups):
        w.expect("n", row["Groupe"], value=row["n"])
        w.expect("mean", row["Groupe"], value=row["Moyenne"],
                 within=1e-9 * max(abs(row["Moyenne"]), row["SD"]))
        if row["n"] > 1:
            w.expect("sd", row["Groupe"], value=row["SD"])


# --------------------------------------------------------------------------
# Comparisons between groups
# --------------------------------------------------------------------------
_PAIR = {
    "student": "stats.ttest_ind(groups[a], groups[b])",
    "welch": "stats.ttest_ind(groups[a], groups[b], equal_var=False)",
    "mannwhitney": "stats.mannwhitneyu(groups[a], groups[b])",
    "paired_t": "stats.ttest_rel(*matched(paired, a, b))",
    "wilcoxon": "stats.wilcoxon(*matched(paired, a, b))",
}


def _paired(w: _Writer):
    """`paired`: {condition: {subject: value}}."""
    spec = w.spec
    w.say(tr("Chaque mesure avec son sujet ; plusieurs valeurs d'un même "
             "sujet dans une condition comptent par leur moyenne."))
    if spec.stats_pair_by in w.df.columns:
        w.labels.add(spec.stats_pair_by)
    if spec.group in w.df.columns:
        w.add("paired = {",
              f"    name: per_subject(part[{spec.stats_pair_by!r}], "
              f"part[{spec.y[0]!r}])",
              f"    for name, part in data.groupby({spec.group!r}, "
              "sort=False)}")
    else:
        subject = (f"data[{spec.stats_pair_by!r}]"
                   if spec.stats_pair_by in w.df.columns else "data.index")
        w.add(f"paired = {{name: per_subject({subject}, data[name])",
              "          for name in columns}")


def _pairs(w: _Writer, crossed: bool):
    spec = w.spec
    if crossed:
        w.say(tr("Les sous-groupes sont comparés au sein de chaque groupe."))
        w.add("first = list(dict.fromkeys(a for a, _ in cells))",
              "second = list(dict.fromkeys(b for _, b in cells))",
              'pairs = [(f"{a} / {x}", f"{a} / {y}") for a in first',
              "         for x, y in itertools.combinations(second, 2)]")
    elif spec.stats_mode == "vs_control" and \
            spec.stats_control in w.info.groups:
        w.add(f"control = {spec.stats_control!r}",
              "pairs = [(control, name) for name in groups "
              "if name != control]")
    else:
        w.add("pairs = list(itertools.combinations(groups, 2))")
    if any(row["n"] < 2 for row in w.info.descriptives) or crossed:
        w.add("pairs = [(a, b) for a, b in pairs if a in groups "
              "and b in groups",
              "         and min(groups[a].size, groups[b].size) > 1]")


def _expect_pairs(w: _Writer, ratio: float = 1e-6):
    floor = 1e-10 if w.info.test_used in ("anova_tukey", "welch_anova",
                                          "brown_forsythe", "dunnett") else 1e-12
    for c in w.info.comparisons:
        w.expect("stat", c.a, c.b, value=c.stat, ratio=max(ratio, 1e-6),
                 within=max(1e-9, ratio * abs(c.stat)))
        w.expect("p", c.a, c.b, value=c.p, ratio=ratio, floor=floor)
        w.expect("p_adj", c.a, c.b, value=c.p_adj, ratio=ratio, floor=floor)


def _expect_global(w: _Writer):
    if w.info.omnibus:
        _name, stat, p = w.info.omnibus
        w.expect("stat", "global", value=stat, ratio=1e-6)
        w.expect("p", "global", value=p)


def _corrected(w: _Writer) -> str:
    """The line that corrects `p` for the comparisons, all at once."""
    method = w.spec.stats_correction
    if method == "none":
        w.say(tr("Aucune correction pour le nombre de comparaisons."))
        return "p_adj = p"
    w.say(tr("Correction pour le nombre de comparaisons : {name}.").format(
        name=tr(CORRECTION.label(method))))
    return f"p_adj = adjust(p, {method!r})"


def _record_pairs(w: _Writer):
    w.add("for (a, b), t, raw, corrected in zip(pairs, stat, p, p_adj):",
          '    results["stat", a, b] = t',
          '    results["p", a, b] = raw',
          '    results["p_adj", a, b] = corrected')


def _statistics(w: _Writer, crossed: bool = False) -> bool:
    """The tests Plotea ran; False when it ran none."""
    spec, info = w.spec, w.info
    test = info.test_used
    if not spec.stats_enabled or not (info.comparisons or info.omnibus):
        return False
    w.part(tr("Tests : {name}").format(name=tr(STATS_TEST.label(test))))
    several = len(info.groups) > 2 and not crossed
    if test == "mixed":
        _mixed(w, crossed)
        return True
    if test == "nested":
        _nested(w)
        return True
    if test in st.PAIRED_TESTS:
        _paired(w)
    _pairs(w, crossed)
    if several:
        _global_test(w, test)
    if not info.comparisons:
        w.add("pairs, p_adj = [], []")
        return True

    if test in ("friedman", "kruskal_dunn"):
        w.say(tr("Test de Dunn, sur les rangs moyens."))
        if test == "friedman":
            w.add('means = dict(zip(paired, ranked["mean_ranks"]))',
                  "stat = [(means[a] - means[b]) "
                  '/ np.sqrt(ranked["variance"]) for a, b in pairs]',
                  "p = [2 * stats.norm.sf(abs(z)) for z in stat]")
        else:
            w.add("found = dunn(groups, pairs)",
                  "stat = [found[pair][0] for pair in pairs]",
                  "p = [found[pair][1] for pair in pairs]")
        w.add(_corrected(w))
    elif test == "dunnett":
        w.say(tr("Test de Dunnett. SciPy en calcule les p par tirage au "
                 "hasard : à graine fixée, mais avec quelques écarts d'une "
                 "version à l'autre."))
        w.add("others = [name for _, name in pairs]",
              "found = stats.dunnett(*[groups[name] for name in others],",
              "                      control=groups[control],",
              "                      random_state=np.random.default_rng("
              "12345))",
              "stat, p = found.statistic, found.pvalue", "p_adj = p")
    elif test in ("welch_anova", "brown_forsythe"):
        t3 = spec.posthoc == "dunnett_t3" or "control =" in "\n".join(w.lines)
        name = "Dunnett T3" if t3 else "Games-Howell"
        w.say(tr("{name} : des t de Welch, dont le p tient compte de toutes "
                 "les comparaisons.").format(name=name))
        call = ("dunnett_t3(groups[a], groups[b], len(pairs))" if t3 else
                "games_howell(groups[a], groups[b], len(groups))")
        w.add(f"found = [{call}", "         for a, b in pairs]",
              "stat, p = np.array(found).T", "p_adj = p")
    elif test == "anova_tukey" and len(info.groups) > 2:
        w.say(tr("Test de Tukey : ses p tiennent compte de toutes les "
                 "comparaisons."))
        w.add("names = list(groups)",
              "found = stats.tukey_hsd(*groups.values())",
              "at = [(names.index(a), names.index(b)) for a, b in pairs]",
              "stat = [found.statistic[i, j] for i, j in at]",
              "p = [found.pvalue[i, j] for i, j in at]", "p_adj = p")
    else:
        run = {"rm_anova": "paired_t", "anova_tukey": "student"}.get(test,
                                                                     test)
        w.add(f"found = [{_PAIR[run]}", "         for a, b in pairs]",
              "stat = [row.statistic for row in found]",
              "p = [row.pvalue for row in found]")
        w.add(_corrected(w))
    _record_pairs(w)
    _expect_pairs(w, 2e-2 if test == "dunnett" else 1e-6)
    return True


def _global_test(w: _Writer, test: str):
    info = w.info
    if not info.omnibus:
        return
    if test in ("rm_anova", "paired_t"):
        w.say(tr("ANOVA à mesures répétées, sur les sujets complets."))
        w.add("f, df1, df2, p, epsilon, p_gg = "
              "repeated_measures(complete(paired))",
              'results["stat", "global"], results["p", "global"] = f, p',
              'results["epsilon", "Greenhouse-Geisser"] = epsilon',
              'results["p", "Greenhouse-Geisser"] = p_gg')
        grid = st.complete_cases(plotting.extract_paired(w.df, w.spec))[2]
        epsilon = st.greenhouse_geisser(grid)
        n, k = grid.shape
        w.expect("epsilon", "Greenhouse-Geisser", value=epsilon)
        from scipy import stats as sps
        w.expect("p", "Greenhouse-Geisser", value=sps.f.sf(
            info.omnibus[1], (k - 1) * epsilon,
            (k - 1) * (n - 1) * epsilon))
    elif test in ("friedman", "wilcoxon"):
        w.borrow("ranks", "friedman")
        w.say(tr("Test de Friedman, sur les sujets complets ; p exact quand "
                 "l'effectif le permet."))
        w.add("ranked = friedman(complete(paired))",
              'results["stat", "global"] = ranked["stat"]',
              'results["p", "global"] = ranked["p"]')
    else:
        w.add("samples = [v for v in groups.values() if v.size > 1]")
        if test == "welch_anova":
            w.say(tr("ANOVA de Welch, sans supposer des variances égales."))
            w.add("f, df1, df2, p = welch_anova(samples)",
                  'results["stat", "global"], results["p", "global"] = f, p')
        elif test == "brown_forsythe":
            w.say(tr("ANOVA de Brown-Forsythe, sans supposer des variances "
                     "égales."))
            w.add("f, df1, df2, p = brown_forsythe(samples)",
                  'results["stat", "global"], results["p", "global"] = f, p')
        else:
            ranks = test in ("kruskal_dunn", "mannwhitney")
            call = "kruskal" if ranks else "f_oneway"
            w.say(tr("Test global : {name}.").format(
                name=tr(info.omnibus[0])))
            w.add(f"found = stats.{call}(*samples)",
                  'results["stat", "global"] = found.statistic',
                  'results["p", "global"] = found.pvalue')
    _expect_global(w)


def _nested(w: _Writer):
    """The nested model, on the measures of every subject."""
    w.borrow("mixed", "nested", "compare")
    w.say(tr("Modèle imbriqué : le sujet est un effet aléatoire dans son "
             "groupe ; variances par REML, tests de Kenward-Roger. Les "
             "fonctions sont celles de Plotea, recopiées plus haut."))
    w.add("model = nested(nest)", "names = {name: name for name in nest}")
    _model_results(w, False)


def _mixed(w: _Writer, crossed: bool):
    """The mixed model: its engine is long, and copied whole."""
    spec, info = w.spec, w.info
    w.borrow("mixed", "two_factors" if crossed else "one_factor", "compare")
    w.say(tr("Modèle mixte : le sujet est un effet aléatoire ; variances par "
             "REML, tests de Kenward-Roger. Les fonctions sont celles de "
             "Plotea, recopiées plus haut."))
    if crossed:
        w.labels.add(spec.stats_pair_by)
        w.add("measures = {",
              f"    cell: per_subject(part[{spec.stats_pair_by!r}], "
              f"part[{spec.y[0]!r}])",
              "    for cell, part in data.groupby("
              f"{[spec.group, spec.subgroup]!r}, sort=False)}}",
              f"model = two_factors(measures, {spec.group!r}, "
              f"{spec.subgroup!r},",
              f"                    {info.mixed['repeated']!r})",
              'names = {f"{a} / {b}": (a, b) for a, b in measures}')
    else:
        _paired(w)
        w.add("model = one_factor(paired)",
              "names = {name: name for name in paired}")
    _model_results(w, crossed)


def _model_results(w: _Writer, crossed: bool):
    info = w.info
    w.add('for source, test in model["effects"]:',
          '    results["F", source] = test["F"]',
          '    results["p", source] = test["p"]')
    for row in info.anova:
        w.expect("F", row["Source"], value=row["F"], ratio=1e-5)
        w.expect("p", row["Source"], value=row["p"], ratio=1e-5)
    _pairs(w, crossed)
    w.add("found = [compare(model, names[a], names[b]) for a, b in pairs]",
          'stat = [row["t"] for row in found]',
          'p = [row["p"] for row in found]')
    w.add(_corrected(w))
    _record_pairs(w)
    _expect_pairs(w, 1e-5)


# --------------------------------------------------------------------------
# Drawing: what every plot shares
# --------------------------------------------------------------------------
def _start_figure(w: _Writer):
    spec, theme = w.spec, w.theme
    w.part(tr("Figure"))
    style = {k: v for k, v in theme.rc().items()
             if k not in ("axes.grid", "font.sans-serif")}
    style = {k: float(f"{v:.6g}") if isinstance(v, float) else v
             for k, v in style.items()}
    style["font.family"] = list(theme.fonts)
    w.say(tr("Le style de la thématique {name}.").format(name=spec.theme))
    w.add(_wrapped("STYLE", style), "mpl.rcParams.update(STYLE)")
    w.add(f"fig = Figure(figsize=({_lit(float(spec.width_mm))} / 25.4, "
          f"{_lit(float(spec.height_mm))} / 25.4), "
          'layout="constrained")', "ax = fig.add_subplot()")


def _finish_axes(w: _Writer):
    spec = w.spec
    for kind in ("title", "xlabel", "ylabel"):
        if getattr(spec, kind) and (kind == "title" or not spec.is_forest):
            w.add(f"ax.set_{kind}({getattr(spec, kind)!r})")
    for axis in "xy":
        # as drawn: asked where nothing is positive, it was refused
        if getattr(w.axes[0], f"get_{axis}scale")() == "log":
            w.add(f'ax.set_{axis}scale("log")')
    for axis, low, high, names in (
            ("x", spec.xmin, spec.xmax, ("left", "right")),
            ("y", spec.ymin, spec.ymax, ("bottom", "top"))):
        given = [f"{name}={_lit(v)}" for name, v in zip(names, (low, high))
                 if v is not None]
        if given and not spec.is_forest:
            w.add(f"ax.set_{axis}lim({', '.join(given)})")
    if spec.minor_ticks:
        w.add("ax.minorticks_on()")
        for name in plotting.unmeasured(w.axes[0]):
            w.add(f"ax.set_{name}ticks([], minor=True)")
    for axis in "xy":
        if getattr(spec, "grid_" + axis):
            w.add(f'ax.grid(True, axis="{axis}")')
    w.add(f'ax.spines[["top", "right"]].set_visible({not spec.despine})')
    if spec.tick_rotation:
        side = "right" if spec.tick_rotation > 0 else "left"
        w.add("for label in ax.get_xticklabels():",
              f'    label.set(rotation={_lit(spec.tick_rotation)}, '
              f'ha="{side}")')


def _finish_figure(w: _Writer, series: bool = False, limits: bool = True):
    """Titles, scales, limits and legend, as _finish_axes sets them."""
    spec, theme = w.spec, w.theme
    if spec.is_round:                   # a pie has no axes to finish
        if spec.title:
            w.add(f"ax.set_title({spec.title!r})")
    else:
        _finish_axes(w)
    _long_names(w)
    if w.wants_brackets:
        w.say(tr("Les barres de significativité."))
        w.add("brackets(ax, [(a, b, q) for (a, b), q in zip(pairs, p_adj)],",
              "         positions, tops, "
              f"style={spec.stats_format!r}, gap={spec.stats_bracket_gap},",
              f"         size={_lit(theme.base_size)}, "
              f"width={theme.spine_width}, hide_ns={spec.stats_hide_ns}"
              f"{', flat=True' if spec.lies_flat else ''})")
    if series and spec.show_legend:
        _legend(w)
    for ann in spec.annotations:
        one = ann if isinstance(ann, dict) else ann.__dict__
        if one.get("text"):
            w.add(f"ax.text({one.get('x', 0.5)}, {one.get('y', 0.95)}, "
                  f"{one['text']!r}, transform=ax.transAxes,",
                  f"        size={one.get('size', theme.base_size)}, "
                  f"color={one.get('color', '#000000')!r}, "
                  f"ha={one.get('ha', 'center')!r},",
                  f"        weight={'bold' if one.get('bold') else 'normal'!r}"
                  ", "
                  f"style={'italic' if one.get('italic') else 'normal'!r})")


def _long_names(w: _Writer):
    """Names under the axis broken or slanted, where Plotea did it."""
    if w.spec.tick_rotation or w.spec.lies_flat \
            or w.spec.plot_type not in plotting.CATEGORY_AXES:
        return
    labels = [label for ax in w.axes for label in ax.get_xticklabels()
              if label.get_visible()]
    lines = [line for label in labels
             for line in label.get_text().split("\n")]
    if len(lines) > len(labels):
        w.add("ax.set_xticks(ax.get_xticks(), [",
              f"    textwrap.fill(label.get_text(), {max(map(len, lines))}, "
              "break_long_words=False)",
              '    for label in ax.get_xticklabels()], '
              'multialignment="center")')
    elif any(label.get_rotation() for label in labels):
        w.add("for label in ax.get_xticklabels():",
              '    label.set(rotation=45, ha="right", '
              'rotation_mode="anchor")')


def _legend(w: _Writer):
    spec = w.spec
    loc = spec.legend_loc
    handles = "*ax.get_legend_handles_labels()"
    if spec.is_contingency and spec.contingency_view != "grouped":
        handles = "*(part[::-1] for part in ax.get_legend_handles_labels())"
        loc = "outside right" if loc == "best" else loc
    if spec.plot_type == "parts":
        if not spec.is_round:
            handles = ("*(part[::-1] for part in "
                       "ax.get_legend_handles_labels())")
        loc = "outside right" if loc == "best" else loc
    where = {"outside right": 'loc="center left", '
                              "bbox_to_anchor=(1.02, 0.5)",
             "outside top": 'loc="lower center", '
                            "bbox_to_anchor=(0.5, 1.02)"}.get(
                                loc, f"loc={loc!r}")
    title = f"title={spec.legend_title!r}, " if spec.legend_title else ""
    w.add(f"ax.legend({handles},", f"          {where},",
          f"          {title}ncols={max(spec.legend_ncol, 1)}, "
          "markerscale=1.3, borderpad=0.2,",
          "          borderaxespad=0.4)")


def _bar_look(w: _Writer) -> str:
    spec = w.spec
    edge = "black" if spec.bar_edge else "none"
    line = w.theme.spine_width if spec.bar_edge else 0
    return (f'edgecolor="{edge}", linewidth={line}, alpha={_lit(spec.alpha)}'
            ", zorder=2")


def _dots(w: _Writer, values: str, place: str, color: str,
          indent: str = "    ", horizontal: bool = False):
    """The measured values, over the bar, the box or the violin."""
    spec = w.spec
    if not spec.show_points or spec.point_style == "none":
        return
    if any(g.size > plotting.MAX_OVERLAY_POINTS
           for g in w.info.stat_groups.values()):
        note = tr("tous les points sont tracés, quand Plotea en limite le "
                  "nombre à {count} par groupe").format(
                      count=plotting.MAX_OVERLAY_POINTS)
        if note not in w.notes:
            w.notes.append(note)
    if spec.point_style == "aligned":
        w.add(f"{indent}beside = np.full({values}.size, float({place}))")
    elif spec.point_style == "swarm":
        w.borrow("plotting", "_beeswarm")
        w.add(f"{indent}beside = _beeswarm({values}, {place}, "
              f"{_lit(spec.jitter_width * 2)}, 0)")
    else:
        width = _lit(spec.jitter_width)
        w.add(f"{indent}beside = {place} + rng.uniform(-{width}, {width}, "
              f"{values}.size)")
    where = f"{values}, beside" if horizontal else f"beside, {values}"
    edge = "white" if spec.point_edge else "none"
    w.add(f"{indent}ax.scatter({where}, s={_lit(w.sizes['ps'])}, "
          f"facecolor={color},",
          f'{indent}           edgecolor="{edge}", '
          f"linewidth={_lit(w.theme.spine_width * 0.7)},",
          f"{indent}           alpha={_lit(spec.point_alpha)}, zorder=6, "
          "clip_on=False)")


def _dots_by_subject(w: _Writer, subjects: str, place: str, width: str,
                     color: str, indent: str = "    ",
                     horizontal: bool = False):
    """The measures of each subject side by side, its mean over them."""
    spec, theme = w.spec, w.theme
    if not spec.show_points or spec.point_style == "none":
        return
    if any(v.size > max(plotting.MAX_OVERLAY_POINTS // len(found), 20)
           for found in w.info.nested.values() for v in found.values()):
        w.notes.append(tr("tous les points sont tracés, quand Plotea en "
                          "limite le nombre à {count} par groupe").format(
                              count=plotting.MAX_OVERLAY_POINTS))
    stray = (f"min({_lit(spec.jitter_width)}, "
             f"{_lit(plotting.STRAY)} * step)")
    w.add(f"{indent}step = {width} / len({subjects})",
          f"{indent}for k, values in enumerate({subjects}.values()):",
          f"{indent}    at = {place} + (k - (len({subjects}) - 1) / 2) * step")
    pad = indent + "    "
    if spec.point_style == "aligned":
        w.add(f"{pad}beside = np.full(values.size, at)")
    elif spec.point_style == "swarm":
        w.borrow("plotting", "_beeswarm")
        w.add(f"{pad}beside = _beeswarm(values, at, 2 * {stray}, 0)")
    else:
        w.add(f"{pad}stray = {stray}",
              f"{pad}beside = at + rng.uniform(-stray, stray, values.size)")
    small, large = ("values, beside", "values.mean(), at") if horizontal \
        else ("beside, values", "at, values.mean()")
    size = w.sizes["ps"]
    w.add(f"{pad}ax.scatter({small}, "
          f"s={_lit(size * plotting.MEASURE_SIZE ** 2)}, facecolor={color},",
          f'{pad}           edgecolor="none", '
          f"alpha={_lit(spec.point_alpha * plotting.PALE)}, zorder=6, "
          "clip_on=False)",
          f"{pad}ax.scatter({large}, "
          f"s={_lit(size * plotting.SUBJECT_SIZE ** 2)}, facecolor={color},",
          f'{pad}           edgecolor="white", '
          f"linewidth={_lit(theme.spine_width)}, zorder=7, clip_on=False)")


def _error_line(w: _Writer, place: str, mean: str, indent: str = "    ",
                horizontal: bool = False):
    axis = "xerr" if horizontal else "yerr"
    where = f"{mean}, {place}" if horizontal else f"{place}, {mean}"
    down = "0" if w.spec.error_direction == "up" else "low"
    w.add(f"{indent}ax.errorbar({where}, {axis}=[[{down}], [high]], "
          'fmt="none", ecolor="black",',
          f"{indent}            elinewidth={w.theme.spine_width}, "
          f"capsize={_lit(w.sizes['cap'])}, zorder=5)")


def _names_axis(w: _Writer, names: str = "groups", horizontal: bool = False):
    w.add(f"ax.set_{'y' if horizontal else 'x'}ticks("
          f"range(len({names})), list({names}))")


# --------------------------------------------------------------------------
# One writer per type of plot
# --------------------------------------------------------------------------
def _bar(w: _Writer):
    spec = w.spec
    if spec.uses_summary:
        _summary_bar(w)
    elif spec.subgroup:
        _grouped_bar(w)
    else:
        _simple_bar(w)


def _start_rng(w: _Writer):
    if w.spec.show_points and w.spec.point_style == "jitter":
        w.say(tr("Le hasard qui écarte les points est toujours le même."))
        w.add("rng = np.random.default_rng(12345)")


def _hatch(w: _Writer, position: str = "i") -> str:
    if not w.spec.monochrome_hatch:
        return ""
    w.add(f"HATCHES = {HATCHES!r}")
    return f", hatch=HATCHES[{position} % 8]"


def _simple_bar(w: _Writer):
    spec, theme = w.spec, w.theme
    _groups(w)
    _describe(w)
    w.wants_brackets = _statistics(w)
    _start_figure(w)
    _colors(w, w.info.groups)
    hatch = _hatch(w)
    horiz = spec.lies_flat
    w.add("positions, tops = {}, {}")
    w.add("for i, (name, values) in enumerate(groups.items()):",
          f"    ax.{'barh' if horiz else 'bar'}(i, values.mean(), "
          f"{spec.bar_width}, color=COLORS[name],",
          f"           {_bar_look(w)}{hatch})")
    if spec.error_type != "none":
        w.add(f"    low, high = error(values, {spec.error_type!r})")
        _error_line(w, "i", "values.mean()", horizontal=horiz)
    else:
        w.add("    high = 0.0")
    w.add("    positions[name], tops[name] = i, values.mean() + high")
    if spec.show_points and spec.is_nested:
        w.add("    tops[name] = max(tops[name], "
              "*map(np.max, nest[name].values()))")
    elif spec.show_points:
        w.add("    tops[name] = max(tops[name], values.max())")
    _start_rng(w)
    if spec.show_points and spec.point_style != "none" and spec.is_nested:
        w.add("for i, subjects in enumerate(nest.values()):")
        _dots_by_subject(w, "subjects", "i", _lit(spec.bar_width * 0.86),
                         "'#2B2B2B'", horizontal=horiz)
    elif spec.show_points and spec.point_style != "none":
        w.add("for i, values in enumerate(groups.values()):")
        _dots(w, "values", "i", "'#2B2B2B'", horizontal=horiz)
    _names_axis(w, horizontal=horiz)
    if spec.connect_means and not horiz:
        w.add("ax.plot(range(len(groups)), "
              "[values.mean() for values in groups.values()],",
              f'        color="black", lw={theme.linewidth}, zorder=7)')
    if spec.y_from_zero and not horiz:
        w.add("ax.set_ylim(bottom=min(0, 1.1 * min(v.mean() "
              "for v in groups.values())))")
    _finish_figure(w)


def _cells(w: _Writer):
    """`cells` by pair of levels, `groups` by the name of the bar."""
    spec = w.spec
    w.labels |= {spec.group, spec.subgroup}
    if spec.is_nested:
        _subjects(w)
        w.add(f"cells = {_MEANS[0]}", f"         {_MEANS[1]}")
    else:
        w.add(f"cells = values_by(data, {[spec.group, spec.subgroup]!r}, "
              f"{spec.y[0]!r})")
    w.say(tr("Les barres dans l'ordre du dessin : par sous-groupe, puis par "
             "groupe."))
    w.add(f"categories = list(data[{spec.group!r}].dropna().unique())",
          f"series = list(data[{spec.subgroup!r}].dropna().unique())",
          'groups = {f"{a} / {b}": cells[a, b] for b in series',
          "          for a in categories if (a, b) in cells}")


def _two_way(w: _Writer):
    rows = [r for r in w.info.anova if "SS" in r]
    if not rows:
        return
    spec = w.spec
    a, b = spec.group, spec.subgroup
    w.part(tr("ANOVA à deux facteurs"))
    w.say(tr("Sommes des carrés de type III : l'effet de chaque facteur est "
             "ce que le modèle perd sans lui."))
    w.add("effects, df = two_way_anova(cells)",
          f"sources = {[r['Source'] for r in rows[:-1]]!r}",
          "for source, (f, _, p) in zip(sources, effects):",
          '    results["F", source], results["p", source] = f, p')
    for row in rows[:-1]:
        w.expect("F", row["Source"], value=row["F"], ratio=1e-6,
                 within=max(1e-8, 1e-6 * abs(row["F"])))
        w.expect("p", row["Source"], value=row["p"])
    del a, b


def _draw_cells(w: _Writer, body):
    """Bars side by side: `body(place)` draws one of them."""
    spec = w.spec
    width = spec.bar_width
    w.add("positions, tops = {}, {}",
          f"width = {width} / len(series)")
    hatch = _hatch(w, "j")
    w.add("for j, sub in enumerate(series):",
          f"    places = np.arange(len(categories)) - {width} / 2 "
          "+ width * (j + 0.5)")
    body(hatch)
    w.add("ax.set_xticks(range(len(categories)), categories)")


def _grouped_bar(w: _Writer):
    spec = w.spec
    _cells(w)
    _describe(w)
    _two_way(w)
    w.wants_brackets = _statistics(w, crossed=True)
    _start_figure(w)
    _colors(w, w.info.series)
    _start_rng(w)

    def body(hatch):
        w.add("    ax.bar(places, [cells[cat, sub].mean() "
              "if (cat, sub) in cells else np.nan",
              "                    for cat in categories],",
              "           width * 0.92, label=sub, color=COLORS[sub],",
              f"           {_bar_look(w)}{hatch})",
              "    for place, cat in zip(places, categories):",
              "        if (cat, sub) not in cells:",
              "            continue",
              "        values, name = cells[cat, sub], "
              'f"{cat} / {sub}"')
        pad = " " * 8
        if spec.error_type != "none":
            w.add(f"{pad}low, high = error(values, {spec.error_type!r})")
            _error_line(w, "place", "values.mean()", pad)
        else:
            w.add(f"{pad}high = 0.0")
        w.add(f"{pad}positions[name] = place",
              f"{pad}tops[name] = values.mean() + high")
        if spec.is_nested and spec.show_points:
            w.add(f"{pad}subjects = nest[cat, sub]",
                  f"{pad}tops[name] = max(tops[name], "
                  "*map(np.max, subjects.values()))")
            _dots_by_subject(w, "subjects", "place", "width * 0.86",
                             "'#3A3A3A'", pad)
            return
        if spec.show_points:
            w.add(f"{pad}tops[name] = max(tops[name], values.max())")
        _dots(w, "values", "place", "'#3A3A3A'", pad)

    _draw_cells(w, body)
    _finish_figure(w, series=True)


def _summary_bar(w: _Writer):
    """Bars and tests of means already computed."""
    spec, info = w.spec, w.info
    two = bool(spec.subgroup)
    w.labels |= {spec.group} | ({spec.subgroup} if two else set())
    w.say(tr("La table contient des moyennes déjà calculées : chaque groupe "
             "est remplacé par un échantillon qui a exactement sa moyenne, "
             "son SD et son effectif. Les tests de moyennes donnent alors le "
             "même résultat qu'avec les mesures."))
    known = [n for n, s in info.summaries.items() if s.testable]
    w.add("summary, groups, cells = {}, {}, {}",
          "for _, row in data.iterrows():")
    if two:
        w.add(f"    cell = row[{spec.group!r}], row[{spec.subgroup!r}]",
              '    name = f"{cell[0]} / {cell[1]}"')
    else:
        w.add(f"    name = row[{spec.group!r}]")
    limits = spec.uses_limits
    columns = [spec.y[0], spec.summary_err, spec.summary_n,
               *([spec.summary_low] if limits else [])]
    values = ", ".join(
        f"numbers(row[[{c!r}]])[0]" if c in w.df.columns else "np.nan"
        for c in columns)
    names = "mean, top, n, bottom" if limits else "mean, given, n"
    w.add(f"    {names} = ({values})".replace(
        ", numbers", ",\n                      numbers"),
        "    if np.isnan(mean):", "        continue")
    shown = info.error_shown or spec.error_type
    if limits:
        w.add("    if not bottom <= mean <= top:",
              "        bottom = top = np.nan")
    else:
        w.add({"sd": "    sd = given", "sem": "    sd = given * np.sqrt(n)",
               "ci95": "    sd = given / stats.t.ppf(0.975, n - 1) "
               "* np.sqrt(n)"}[spec.summary_kind])
    reach = ("given" if shown == spec.summary_kind else {
        "sd": "sd", "sem": "sd / np.sqrt(n)",
        "ci95": "stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)"}.get(shown,
                                                                    "np.nan"))
    if limits:
        w.add("    summary[name] = mean, mean - bottom, top - mean")
    else:
        w.add(f"    summary[name] = mean, {reach}, {reach}",
              "    if n >= 2 and np.isfinite(sd):",
              "        groups[name] = sample_like(mean, sd, n)")
    if two and not limits:
        w.add("        cells[cell] = groups[name]")
    if limits:
        w.add("for name, (mean, low, high) in summary.items():",
              '    results["mean", name] = mean',
              "    if np.isfinite(high):",
              '        results["low", name] = mean - low',
              '        results["high", name] = mean + high')
        for name, s in info.summaries.items():
            w.expect("mean", name, value=s.mean)
            if np.isfinite(s.high):
                w.expect("low", name, value=s.low)
                w.expect("high", name, value=s.high)
    else:
        _describe(w)
    w.expected = {k: v for k, v in w.expected.items()
                  if limits or k[1] in known}
    if two:
        w.add(f"categories = list(data[{spec.group!r}].dropna().unique())",
              f"series = list(data[{spec.subgroup!r}].dropna().unique())")
        _two_way(w)
    w.wants_brackets = _statistics(w, crossed=two)
    _start_figure(w)
    _colors(w, info.series)

    def one(place, color, name, width, pad, hatch, label=""):
        horiz = spec.lies_flat
        w.add(f"{pad}mean, low, high = summary[{name}]",
              f"{pad}ax.{'barh' if horiz else 'bar'}({place}, mean, {width}, "
              f"color=COLORS[{color}],{label}",
              f"{pad}       {_bar_look(w)}{hatch})")
        if shown != "none":
            _error_line(w, place, "mean", pad, horizontal=horiz)
        else:
            w.add(f"{pad}high = 0.0")
        w.add(f"{pad}positions[{name}] = {place}",
              f"{pad}tops[{name}] = mean + np.nan_to_num(high)")

    if two:
        def body(hatch):
            w.add("    for place, cat in zip(places, categories):",
                  '        name = f"{cat} / {sub}"',
                  "        if name not in summary:", "            continue")
            one("place", "sub", "name", "width * 0.92", " " * 8, hatch)
            w.add("    ax.bar(np.nan, np.nan, color=COLORS[sub], label=sub)")
        _draw_cells(w, body)
    else:
        w.add("positions, tops = {}, {}")
        hatch = _hatch(w)
        w.add("for i, name in enumerate(summary):")
        one("i", "name", "name", spec.bar_width, "    ", hatch)
        _names_axis(w, "summary", spec.lies_flat)
        if spec.connect_means and not spec.lies_flat:
            w.add("ax.plot(range(len(summary)), "
                  "[mean for mean, *_ in summary.values()],",
                  f'        color="black", lw={w.theme.linewidth}, zorder=7)')
        if spec.y_from_zero and not spec.lies_flat:
            w.add("ax.set_ylim(bottom=min(0, 1.1 * min(mean for mean, *_ "
                  "in summary.values())))")
    _finish_figure(w, series=two)


def _box(w: _Writer):
    spec, theme = w.spec, w.theme
    _groups(w)
    shown = "groups"
    if spec.is_nested:
        shown = "shown"
        w.say(tr("Les boîtes et les violons montrent toutes les mesures."))
        w.add("shown = {name: np.concatenate(list(found.values()))",
              "         for name, found in nest.items()}")
    _describe(w)
    w.wants_brackets = _statistics(w)
    _start_figure(w)
    _colors(w, w.info.groups)
    if spec.plot_type == "violin":
        _violins(w, shown)
    else:
        _boxes(w, shown)
    if spec.show_points or spec.violin_inner == "points" \
            and spec.plot_type == "violin":
        _start_rng(w)
        if spec.is_nested:
            w.add("for i, (name, subjects) in enumerate(nest.items()):")
            _dots_by_subject(w, "subjects", "i",
                             _lit(spec.box_width * 0.86), "COLORS[name]",
                             horizontal=spec.lies_flat)
        else:
            w.add("for i, (name, values) in enumerate(groups.items()):")
            _dots(w, "values", "i", "COLORS[name]",
                  horizontal=spec.lies_flat)
        if spec.point_style == "none" or not spec.show_points:
            w.lines.pop()
    _names_axis(w, horizontal=spec.lies_flat)
    w.add("positions = {name: i for i, name in enumerate(groups)}",
          f"tops = {{name: values.max() for name, values in {shown}.items()}}")
    if spec.plot_type == "box" and spec.connect_means \
            and not spec.lies_flat:
        w.add("ax.plot(range(len(groups)), "
              "[values.mean() for values in groups.values()],",
              f'        color="black", lw={theme.linewidth}, zorder=7)')
    _finish_figure(w)


def _boxes(w: _Writer, shown: str):
    spec, theme = w.spec, w.theme
    thin = theme.spine_width
    hatch = _hatch(w)
    way = "horizontal" if spec.lies_flat else "vertical"
    w.add(f"for i, (name, values) in enumerate({shown}.items()):",
          "    line = COLORS[name]",
          f"    box = ax.boxplot([values], positions=[i], "
          f"widths={spec.box_width}, patch_artist=True,",
          f"               notch={spec.notch}, "
          f"showfliers={spec.show_outliers and not spec.show_points},",
          f'               orientation="{way}", manage_ticks=False, zorder=3,',
          "               boxprops=dict(facecolor=lighter(line, 0.55), "
          "edgecolor=line,",
          f"                             linewidth={_lit(thin * 1.2)}, "
          f"alpha={_lit(spec.alpha)}{hatch}),",
          f"               whiskerprops=dict(color=line, linewidth={thin}),",
          f"               capprops=dict(color=line, linewidth={thin}),",
          '               medianprops=dict(color="black", '
          f"linewidth={_lit(thin * 1.6)}),",
          '               flierprops=dict(marker="o", '
          f"markersize={_lit(theme.marker_size * 0.6)},",
          '                               markerfacecolor="none", '
          "markeredgecolor=line,",
          f"                               markeredgewidth={thin}))")
    w.lines = [line.replace("    box = ax.boxplot", "    ax.boxplot")
               for line in w.lines]


def _violins(w: _Writer, shown: str):
    spec, theme = w.spec, w.theme
    thin, inner = theme.spine_width, spec.violin_inner
    way = "horizontal" if spec.lies_flat else "vertical"
    side = {"left": "low", "right": "high"}.get(spec.violin_side, "both")
    smooth = f", bw_method={spec.violin_bw}" if spec.violin_bw else ""
    w.add(f"for i, (name, values) in enumerate({shown}.items()):",
          f"    shape = ax.violinplot([values], positions=[i], "
          f"widths={spec.box_width},",
          f'                          showextrema=False, side="{side}",',
          f'                          orientation="{way}"{smooth})',
          '    shape["bodies"][0].set(facecolor=lighter(COLORS[name], 0.45),',
          "                           edgecolor=COLORS[name], "
          f"linewidth={thin},",
          "                           alpha="
          f"{_lit(spec.alpha if spec.alpha < 1 else 0.85)})")
    if inner == "box":
        w.add(f"    ax.boxplot([values], positions=[i], "
              f"widths={_lit(spec.box_width * 0.18)},",
              "               patch_artist=True, showfliers=False, "
              "manage_ticks=False,",
              f'               orientation="{way}", zorder=5, '
              'boxprops=dict(fc="black", ec="black"),',
              '               whiskerprops=dict(color="black", '
              f"linewidth={thin}),",
              '               capprops=dict(color="black", '
              f"linewidth={thin}),",
              '               medianprops=dict(color="white", '
              f"linewidth={_lit(thin * 1.4)}))")
    elif inner == "quartiles":
        line, dot = (("[q1, q3], [i, i]", "median, i") if spec.lies_flat
                     else ("[i, i], [q1, q3]", "i, median"))
        w.add("    q1, median, q3 = np.percentile(values, [25, 50, 75])",
              f'    ax.plot({line}, color="black", lw={_lit(thin * 2.6)}, '
              "zorder=5)",
              f'    ax.scatter({dot}, color="white", '
              f"s={_lit(w.sizes['ps'] * 0.6)}, zorder=6,",
              f'               edgecolor="black", linewidth={thin})')


def _histogram(w: _Writer):
    spec, theme = w.spec, w.theme
    _groups(w)
    _describe(w)
    _start_figure(w)
    _colors(w, w.info.groups)
    hatch = _hatch(w)
    if spec.bins_auto:
        w.add('bins = "auto"')
    else:
        w.add("every = np.concatenate(list(groups.values()))",
              "bins = np.linspace(every.min(), every.max(), "
              f"{max(spec.bins, 2) + 1})")
    whole = {"percent": 100, "probability": 1}.get(spec.hist_stat)
    weights = (f"np.full(values.size, {whole} / values.size)" if whole
               else "None")
    alpha = spec.alpha if len(w.info.groups) == 1 else min(spec.alpha, 0.6)
    edge = "COLORS[name]" if spec.hist_step else '"black"'
    w.add("for i, (name, values) in enumerate(groups.items()):",
          "    edges = np.histogram_bin_edges(values, bins)",
          f"    ax.hist(values, bins=edges, weights={weights},",
          f"            density={spec.hist_stat == 'density'}, "
          f"cumulative={spec.hist_cumulative},",
          f"            histtype={'step' if spec.hist_step else 'bar'!r}, "
          "label=name, color=COLORS[name],",
          f"            edgecolor={edge}, linewidth={theme.spine_width}, "
          f"alpha={_lit(alpha)}, zorder=2 + i{hatch})")
    if spec.hist_kde:
        w.add("    if values.size > 2:",
              "        x = np.linspace(values.min(), values.max(), 256)",
              "        density = stats.gaussian_kde(values)(x)")
        if spec.hist_stat != "density":
            total = whole or "values.size"
            w.add(f"        density *= {total} * np.diff(edges).mean()")
        w.add("        ax.plot(x, density, color=COLORS[name], "
              f"lw={_lit(theme.linewidth * 1.4)}, zorder=10)")
        if any(v.size > plotting.MAX_KDE_SAMPLES
               for v in w.info.stat_groups.values()):
            w.notes.append(tr("la densité est estimée sur toutes les "
                              "valeurs, et non sur un échantillon"))
    if not spec.ylabel:
        w.add("ax.set_ylabel("
              f"{tr(plotting.HIST_LABELS[spec.hist_stat])!r})")
    _finish_figure(w, series=True)


def _paired_plot(w: _Writer):
    spec, theme, sizes = w.spec, w.theme, w.sizes
    _groups(w)
    _describe(w)
    linked = plotting.extract_paired(w.df, spec) is not None
    w.wants_brackets = _statistics(w)
    if linked and "paired = {" not in "\n".join(w.lines):
        w.add("")
        _paired(w)
    _start_figure(w)
    _colors(w, w.info.groups)
    if linked:
        w.say(tr("Une ligne par sujet ; en pointillés au-dessus d'une "
                 "condition qui manque."))
        w.add("table = pd.DataFrame(paired).reindex(columns=list(groups))",
              "table = table.reindex(dict.fromkeys(",
              "    s for name in groups for s in paired[name]))",
              "for line in table.to_numpy(dtype=float):",
              "    measured = np.flatnonzero(np.isfinite(line))",
              "    for a, b in zip(measured, measured[1:]):",
              "        ax.plot([a, b], line[[a, b]], color=\"#9AA0A6\", "
              f"lw={_lit(sizes['lw'] * 0.8)},",
              '                ls="-" if b == a + 1 else ":", alpha=0.75, '
              'zorder=2,',
              '                solid_capstyle="round")')
    w.add("positions, tops = {}, {}",
          "for i, (name, values) in enumerate(groups.items()):",
          f"    ax.scatter(np.full(values.size, i), values, "
          f"s={_lit(sizes['ps'])}, color=COLORS[name],",
          '               edgecolors="white", linewidths=0.5, '
          f"alpha={_lit(spec.point_alpha)}, zorder=4)",
          "    positions[name], tops[name] = i, values.max()")
    if spec.error_type != "none":
        w.add(f"    low, high = error(values, {spec.error_type!r})",
              "    ax.errorbar(i + (0.16 if i else -0.16), values.mean(), "
              "yerr=[[low], [high]],",
              '                fmt="_", color="black", '
              f"markersize={_lit(sizes['ms'] * 2.2)},",
              f"                capsize={_lit(sizes['cap'])}, "
              f"elinewidth={_lit(sizes['lw'] * 1.3)},",
              f"                markeredgewidth={_lit(sizes['lw'] * 1.6)}, "
              "zorder=6)")
    if spec.connect_means:
        w.add("ax.plot(range(len(groups)), "
              "[values.mean() for values in groups.values()],",
              f'        color="black", lw={_lit(sizes["lw"] * 1.6)}, '
              "zorder=5)")
    _names_axis(w)
    w.add("ax.set_xlim(-0.6, len(groups) - 0.4)")
    if spec.group and not spec.ylabel:
        w.add(f"ax.set_ylabel({spec.y[0]!r})")
    _finish_figure(w)
    del theme


# -- curves ----------------------------------------------------------------
def _xy(w: _Writer):
    spec, theme, sizes, info = w.spec, w.theme, w.sizes, w.info
    x = spec.x
    if spec.group in w.df.columns:
        w.labels.add(spec.group)
        w.add(f"series = {{name: points(part, {x!r}, {spec.y[0]!r})",
              f"          for name, part in data.groupby({spec.group!r}, "
              "sort=False)}")
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.add(_wrapped("columns", columns),
              f"series = {{name: points(data, {x!r}, name) "
              "for name in columns}")
    w.add("series = {name: xy for name, xy in series.items() "
          "if xy[0].size}",
          "for name, (x, y) in series.items():",
          '    results["n", name], results["mean", name] = y.size, y.mean()')
    for name, (_x, y) in plotting.replicate_points(w.df, spec).items():
        w.expect("n", name, value=y.size)
        w.expect("mean", name, value=y.mean(),
                 within=1e-9 * max(np.abs(y).max(), 1e-300))
    notes = _curve_analyses(w)
    _start_figure(w)
    _colors(w, info.series)
    marker = spec.marker if spec.show_markers else "None"
    style = spec.line_style if spec.show_line else "None"
    look = (f"color=COLORS[name], lw={_lit(sizes['lw'])}, ls={style!r}, "
            f"marker={marker!r},\n            ms={_lit(sizes['ms'])}, "
            "label=name, markerfacecolor=COLORS[name],\n            "
            f'markeredgecolor="white", alpha={_lit(spec.alpha)}, zorder=4')
    given = [c for c in spec.error_cols if c in w.df.columns]
    averaged = (spec.error_type != "none" and spec.plot_type == "line")
    if spec.plot_type == "scatter":
        w.add("for name, (x, y) in series.items():",
              f"    ax.scatter(x, y, s={_lit(sizes['ms'] ** 2)}, "
              "facecolor=COLORS[name], label=name,",
              f'               edgecolor="{"white" if spec.point_edge else "none"}'
              f'", linewidth={_lit(theme.spine_width * 0.8)},',
              f"               alpha={_lit(spec.alpha)}, zorder=4)")
    elif given and spec.group not in w.df.columns:
        _given_errors(w, look)
    elif averaged:
        w.say(tr("Un point par X : la moyenne des réplicats et son erreur."))
        w.add("for name, (x, y) in series.items():",
              "    if np.unique(x).size < x.size:",
              f"        x, y, low, high = means_at_x(x, y, "
              f"{spec.error_type!r})",
              "    else:",
              "        low = high = None")
        _line_with_error(w, look)
    else:
        w.add("for name, (x, y) in series.items():",
              f"    ax.plot(x, y, {look})")
    _draw_curve_analyses(w, notes)
    _finish_figure(w, series=True)


def _line_with_error(w: _Writer, look: str):
    spec = w.spec
    w.add("    if low is None:", f"        ax.plot(x, y, {look})",
          "        continue")
    if spec.error_band:
        w.add("    ax.fill_between(x, y - low, y + high, color=COLORS[name],",
              f"                    alpha={_lit(spec.fill_alpha)}, "
              "linewidth=0, zorder=2)",
              f"    ax.plot(x, y, {look})")
    else:
        w.add(f"    ax.errorbar(x, y, yerr=[low, high], {look},",
              f"            capsize={_lit(w.sizes['cap'])}, "
              f"elinewidth={w.theme.spine_width})")


def _given_errors(w: _Writer, look: str):
    """Errors already in the table, one column per curve."""
    spec = w.spec
    columns = dict(zip(spec.y, spec.error_cols))
    columns = {y: e for y, e in columns.items()
               if e in w.df.columns and y in w.df.columns}
    w.say(tr("Les erreurs sont des colonnes de la table."))
    w.add(_wrapped("ERRORS", columns))
    x = (f"numbers(data[{spec.x!r}])" if spec.x in w.df.columns
         else "np.arange(len(data), dtype=float)")
    w.add("for name in series:",
          f"    x, y, low = {x}, numbers(data[name]), None",
          "    if name in ERRORS:",
          "        low = high = numbers(data[ERRORS[name]])",
          "    keep = np.isfinite(x) & np.isfinite(y)",
          "    order = np.flatnonzero(keep)[np.argsort(x[keep])]",
          "    x, y = x[order], y[order]", "    if low is not None:",
          "        low = high = low[order]")
    if spec.error_type != "none" and len(columns) < len(spec.y):
        w.add("    elif np.unique(x).size < x.size:",
              f"        x, y, low, high = means_at_x(x, y, "
              f"{spec.error_type!r})")
    _line_with_error(w, look)


def _curve_analyses(w: _Writer) -> list[str]:
    """Fits, comparison, unknowns, areas, correlation: the lines to write
    on the figure, as Python."""
    spec, info = w.spec, w.info
    notes: list[str] = []
    if info.fits:
        notes += _fits(w)
    if info.interpolations:
        _unknowns(w)
    if spec.auc and info.aucs:
        _areas(w)
    if info.correlations:
        found = _correlations(w)
        notes = notes + found if len(info.fits) == 1 else found + notes
    return notes + ([w.comparison] if w.comparison else [])


def _fits(w: _Writer) -> list[str]:
    spec, info = w.spec, w.info
    key = FIT_MODEL.normalise(spec.fit_model)
    model = fitting.MODELS[key]
    curve = model.func.__name__
    w.borrow("fitting", curve)
    power = fitting.POWERS[spec.fit_weight]
    w.part(tr("Ajustement : {name}").format(name=tr(model.label)))
    w.say(tr("Moindres carrés sur chaque réplicat. Le calcul part de valeurs "
             "proches de la solution de Plotea, arrondies."))
    # where the points settle nothing, elsewhere is where it would end
    starts = {name: [float(v if found.loose else f"{v:.3g}")
                     for v in found.popt]
              for name, found in info.fits.items()}
    w.add(_wrapped("PARAMETERS", [str(p) for p in model.params]),
          _wrapped("START", starts))
    w.say(tr("L'ordre de grandeur de chaque paramètre, dans les unités de la "
             "table."))
    w.add(_wrapped("SCALE", [float(v) for v in np.max(
        [found.sizes for found in info.fits.values()], axis=0)]))
    low, high = model.bounds
    bounds = ""
    if np.ndim(low) or np.isfinite(low):
        w.add(f"BOUNDS = ({_bound(low)},\n          {_bound(high)})")
        bounds = ", BOUNDS"
        for name, values in starts.items():      # rounding may step over one
            starts[name] = list(np.clip(values, low, high))
    weighted = f", power={power}" if power else ""
    if model.positive_x and any(
            (x <= 0).any() for x, _y in plotting.replicate_points(
                w.df, spec).values()):
        w.fitted = "fitted"
        w.say(tr("Ce modèle n'a pas de valeur où X n'est pas positif : ces "
                 "points restent sur la figure, hors de l'ajustement."))
        w.add("fitted = {name: (x[x > 0], y[x > 0]) "
              "for name, (x, y) in series.items()}")
    if power:
        w.say(tr("Chaque point est pondéré par 1/Y{power} de la courbe."
                 ).format(power="²" if power == 2 else ""))
    w.add("fits = {}", "for name, start in START.items():",
          f"    fits[name] = fit({curve}, *{w.fitted}[name], start, SCALE{bounds}"
          f"{weighted})",
          '    results["R2", name] = fits[name]["r2"]',
          "    for i, parameter in enumerate(PARAMETERS):",
          '        results[parameter, name] = fits[name]["params"][i]',
          '        results["SE " + parameter, name] = fits[name]["se"][i]')
    for name, found in info.fits.items():
        w.expect("R2", name, value=found.r2,
                 within=1e-3 if found.loose else 1e-6)
        for parameter in () if found.loose else model.params:
            value, se = found.params[parameter], found.stderr[parameter]
            slack = 1e-3 * se if np.isfinite(se) else math.inf
            w.expect(parameter, name, value=value,
                     within=max(slack, 1e-5 * abs(value)))
            w.expect("SE " + parameter, name, value=se, ratio=1e-2)
    notes = []
    if spec.fit_show_equation:
        if len(info.fits) == 1:
            (name,) = info.fits
            notes = [f"{model.equation!r}.format("
                     f"**dict(zip(PARAMETERS, fits[{name!r}][\"params\"])))",
                     f"f\"R2 = {{fits[{name!r}]['r2']:.4f}}\""]
        else:
            notes = ["*[f\"{name}: R2 = {found['r2']:.4f}\" "
                     "for name, found in fits.items()]"]
    comparison = info.fit_comparison
    if comparison is not None and comparison.ok:
        names = list(model.params)
        shared = (list(range(len(names)))
                  if comparison.shared == fitting.ONE_CURVE
                  else [names.index(comparison.shared)])
        text = plotting.comparison_line(comparison).split(" : F(")[0]
        w.say(tr("Test F des sommes de carrés supplémentaires : la même "
                 "courbe, avec ce paramètre commun, s'ajuste-t-elle nettement "
                 "moins bien ?"))
        begin = []
        for label in comparison.free:
            values = [comparison.common.get(p, comparison.free[label][p])
                      for p in names]
            begin.append([float(f"{v:.4g}") for v in values])
        w.add(_wrapped("start", begin),
              f"f, df1, df2, p = shared_fit({curve}, {w.fitted}, fits, "
              f"{shared!r}, start,",
              f"                              "
              f"{'BOUNDS' if bounds else '(-np.inf, np.inf)'}, "
              f"ordered={model.ordered})",
              'results["F", "comparison"], results["p", "comparison"] = f, p')
        w.expect("F", "comparison", value=comparison.F,
                 within=max(1e-3 * comparison.F, 1e-5))
        w.expect("p", "comparison", value=comparison.p,
                 within=max(1e-2 * comparison.p, 1e-12))
        if spec.fit_show_equation:
            w.comparison = f'f"{text} : F({{df1}}, {{df2}}) = {{f:.3g}}, "' \
                + ' + ("p < 0.0001" if p < 1e-4 else f"p = {p:.2g}")'
            w.add(f"comparison = ({w.comparison})")
            w.comparison = "comparison"
    return notes


def _bound(value) -> str:
    if np.ndim(value) == 0:
        return _lit(float(value))
    return "[" + ", ".join(_lit(float(v)) for v in value) + "]"


def _unknowns(w: _Writer):
    """The samples read off the standard curve."""
    spec, info = w.spec, w.info
    curve = fitting.MODELS[spec.fit_model].func.__name__
    power = fitting.POWERS[spec.fit_weight]
    as_log = spec.fit_model in ("hill4_log", "hill5_log")
    w.part(tr("Dosage des échantillons"))
    w.say(tr("Les échantillons sont les lignes qui ont un Y et pas de X. "
             "Leurs réplicats sont moyennés, puis lus sur la courbe ; rien "
             "n'est extrapolé hors des étalons."))
    keys = [c for c in (spec.interp_label,) if c in w.df.columns]
    w.labels |= set(keys)
    if spec.group in w.df.columns:
        w.add(f"rows = data.assign(series=data[{spec.group!r}], "
              f"y=numbers(data[{spec.y[0]!r}]))")
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.add("rows = pd.concat([data.assign(series=name, "
              "y=numbers(data[name]))",
              f"                  for name in {columns!r}])")
    line = tr("Ligne {n}").format(n="") if not keys else ""
    line_name = f"{line!r} + (rows.index + 1).astype(str)" if not keys else ""
    w.add(f"rows = rows[np.isnan(numbers(rows[{spec.x!r}])) "
          "& np.isfinite(rows[\"y\"])]")
    if keys:
        numbered = tr("Ligne {n}").format(n="")
        w.add(f"named = rows[{keys[0]!r}]",
              "rows = rows.assign(sample=named.where(named.notna(),",
              f"    {numbered!r} + (rows.index + 1).astype(str)))")
    else:
        w.add(f"rows = rows.assign(sample={line_name})")
    if spec.interp_factor in w.df.columns:
        w.add(f"factor = numbers(rows[{spec.interp_factor!r}])",
              "rows = rows.assign(factor=np.where("
              "np.isfinite(factor), factor, 1.0))")
    else:
        w.add("rows = rows.assign(factor=1.0)")
    result = ("10 ** v * factor" if as_log else "v * factor")
    weighted = f", power={power}" if power else ""
    w.add("samples = []",
          'for (name, sample, factor), part in rows.groupby(["series", '
          '"sample", "factor"],',
          "                                                 sort=False):",
          "    if name not in fits:", "        continue",
          '    y = part["y"].to_numpy()',
          f"    found = read_back({curve}, fits[name], {w.fitted}[name][0], "
          f"y.mean(), y.size{weighted})",
          "    samples.append((name, found[0], y.mean()))",
          f"    value, low, high = ({result} for v in found)",
          "    key = name, sample, float(factor)",
          '    results["concentration", *key] = value',
          '    results["95 % low", *key] = low',
          '    results["95 % high", *key] = high')
    several = any("Série" in row for row in info.interpolations)
    only = next(iter(info.fits))
    for row in info.interpolations:
        key = (row["Série"] if several else only, row["Échantillon"],
               float(row.get("Dilution", 1.0)))
        value = row["Concentration"] if "Concentration" in row \
            else row[spec.x]
        high, low = row["IC 95 % haut"], row["IC 95 % bas"]
        reach = max([abs(v - value) for v in (low, high)
                     if np.isfinite(v)] or [abs(value)])
        slack = max(1e-3 * reach, 1e-6 * abs(value))
        w.expect("concentration", *key, value=value, within=slack)
        w.expect("95 % low", *key, value=low, within=10 * slack)
        w.expect("95 % high", *key, value=high, within=10 * slack)


def _areas(w: _Writer):
    spec, info = w.spec, w.info
    w.borrow("auc", "area")
    w.part(tr("Aire sous la courbe"))
    w.say(tr("Méthode des trapèzes, sur la moyenne des réplicats à chaque "
             "X."))
    base = f"{spec.auc_baseline!r}, {_lit(spec.auc_baseline_value)}"
    subject = spec.auc_subject if spec.auc_subject in w.df.columns else ""
    grouped = spec.group in w.df.columns
    named = next((k for k in info.aucs[0] if k == spec.group or k == "Série"),
                 None)
    if subject:
        w.labels.add(subject)
        w.say(tr("Une aire par sujet."))
        if grouped:
            w.add(f"parts = {{key: points(part, {spec.x!r}, {spec.y[0]!r})",
                  "         for key, part in data.groupby("
                  f"{[spec.group, subject]!r}, sort=False)}}")
        else:
            columns = [c for c in spec.y if c in w.df.columns]
            w.add(f"parts = {{(name, who): points(part, {spec.x!r}, name)",
                  f"         for name in {columns!r}",
                  f"         for who, part in data.groupby({subject!r}, "
                  "sort=False)}")
    else:
        w.add("parts = {(name,): xy for name, xy in series.items()}")
    w.add("for key, (x, y) in parts.items():",
          f"    found = area(x, y, {base})",
          "    if found.ok:",
          '        results["area", *key] = found.net',
          '        results["area above", *key] = found.above',
          '        results["area below", *key] = found.below')
    only = w.info.series[0]
    for row in info.aucs[:MOST]:
        key = (row.get(named, only),) + ((row[subject],) if subject else ())
        scale = 1e-6 * max(abs(row["Aire au-dessus"]),
                           abs(row["Aire au-dessous"]))
        w.expect("area", *key, value=row["Aire nette"], within=scale)
        w.expect("area above", *key, value=row["Aire au-dessus"],
                 within=scale)
        w.expect("area below", *key, value=row["Aire au-dessous"],
                 within=scale)


def _correlations(w: _Writer) -> list[str]:
    spec, info = w.spec, w.info
    symbol = plotting.COEFFICIENTS[spec.correlation]
    w.part(tr("Corrélation"))
    w.add("correlations = {}", "for name, (x, y) in series.items():",
          "    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:",
          "        continue")
    if spec.correlation == "pearson":
        w.add("    found = stats.pearsonr(x, y)",
              "    correlations[name] = found.statistic, found.pvalue")
    else:
        w.borrow("ranks", "correlation")
        w.say(tr("Spearman : p exact jusqu'à douze points."))
        w.add('    found = correlation(x, y, "spearman")',
              '    correlations[name] = found["r"], found["p"]')
    w.add(f'    results["{symbol}", name], results["p", name] = '
          "correlations[name]")
    for row in info.correlations:
        w.expect(symbol, row["Série"], value=row["Valeur"], within=1e-8)
        w.expect("p", row["Série"], value=row["p"])
    several = "{name} : " if len(info.series) > 1 else ""
    return [f'*[f"{several}{symbol} = {{r:.3f}}, "',
            '  + ("p < 0.0001" if p < 1e-4 else f"p = {p:.2g}")',
            "  for name, (r, p) in correlations.items()]"]


def _draw_curve_analyses(w: _Writer, notes: list[str]):
    spec, theme, sizes, info = w.spec, w.theme, w.sizes, w.info
    if info.fits:
        curve = fitting.MODELS[spec.fit_model].func.__name__
        w.say(tr("Les courbes ajustées."))
        pad = "0.08 * np.ptp(x)" if spec.fit_extrapolate else ""
        ends = (f"x.min() - {pad}, x.max() + {pad}" if pad
                else "x.min(), x.max()")
        if pad and any(found.x_fit[0] == found.x_range[0]
                       for found in info.fits.values()):
            # the extension would reach X <= 0, where there is no curve
            ends = (f"x.min() - {pad} if x.min() > {pad} else x.min(), "
                    f"x.max() + {pad}")
        w.add("for name, found in fits.items():",
              f"    x = {w.fitted}[name][0]",
              f"    x = np.linspace({ends}, 200)",
              f'    y = {curve}(x, *found["params"])',
              "    ax.plot(x, y, color=COLORS[name], "
              f"lw={_lit(sizes['lw'] * 1.2)}, "
              f"ls={'--' if spec.plot_type == 'scatter' else '-'!r}, "
              "zorder=5)")
        if spec.fit_ci:
            w.add(f"    half = confidence_band({curve}, x, found)",
                  "    ax.fill_between(x, y - half, y + half, "
                  "color=COLORS[name], alpha=0.15,",
                  "                    linewidth=0, zorder=1)")
    if spec.auc and spec.auc_shade:
        base = {"zero": "0", "first": "y[0]"}.get(
            spec.auc_baseline, _lit(spec.auc_baseline_value or 0.0))
        w.add("for name, (x, y) in series.items():",
              '    x, y, _, _ = means_at_x(x, y, "none")',
              f"    ax.fill_between(x, {base}, y, color=COLORS[name], "
              f"alpha={_lit(spec.fill_alpha)},",
              "                    linewidth=0, zorder=1)")
    if info.interpolations:
        w.add("for name, x, y in samples:",
              f'    ax.scatter(x, y, marker="D", '
              f"s={_lit(sizes['ms'] ** 2)}, facecolor=\"white\",",
              "               edgecolor=COLORS[name], "
              f"linewidth={theme.spine_width}, zorder=6)")
    if notes:
        px, py, va, ha = {
            "top right": (0.98, 0.98, "top", "right"),
            "bottom left": (0.02, 0.02, "bottom", "left"),
            "bottom right": (0.98, 0.02, "bottom", "right"),
        }.get(spec.fit_equation_loc, (0.02, 0.98, "top", "left"))
        w.add("notes = [")
        for note in notes:
            w.add("    " + note + ("" if note.startswith("*[f") and
                                   not note.endswith("]") or
                                   note.startswith("  +") else ","))
        w.add("]", f'ax.text({px}, {py}, "\\n".join(notes), '
              f'transform=ax.transAxes, va="{va}", ha="{ha}",',
              f"        fontsize={_lit(theme.base_size * 0.9)}, "
              "linespacing=1.35, zorder=30,",
              '        bbox=dict(facecolor="white", alpha=0.75, '
              'edgecolor="none",',
              '                  boxstyle="round,pad=0.25"))')


# -- the other types -------------------------------------------------------
def _survival(w: _Writer):
    spec, info = w.spec, w.info
    time = spec.x or spec.y[0]
    event = spec.event_col if spec.event_col in w.df.columns else ""
    ended = f", part[{event!r}]" if event else ""
    if event:
        _, taken, _ = plotting.event_codes(w.df[event])
        if taken:
            if taken != {1: 0, 2: 1}:
                w.labels.add(event)         # words: read as they are written
            w.say(tr("Ce que valent les codes de l'événement : 1 survenu, "
                     "0 censuré."))
            w.add(_wrapped("EVENT", taken))
            ended = f", part[{event!r}].map(EVENT)"
    if spec.group in w.df.columns:
        w.labels.add(spec.group)
        w.add(f"curves = {{name: follow_up(part[{time!r}]{ended})",
              f"          for name, part in data.groupby({spec.group!r}, "
              "sort=False)}")
    else:
        ended = ended.replace("part", "data")
        w.add(f'curves = {{{info.groups[0]!r}: follow_up('
              f"data[{time!r}]{ended})}}")
    w.say(tr("Estimation de Kaplan-Meier, avec l'intervalle de confiance à "
             "95 %."))
    w.add("survival = {}", "for name, (t, event) in curves.items():",
          "    survival[name] = kaplan_meier(t, event)",
          "    times, share = survival[name][:2]",
          '    results["n", name] = t.size',
          '    results["events", name] = event.sum()',
          '    results["final survival", name] = share[-1]',
          "    if (share <= 0.5).any():",
          '        results["median", name] = times[np.argmax(share <= 0.5)]')
    for row in info.descriptives:
        name = row["Groupe"]
        w.expect("n", name, value=row["n"])
        w.expect("events", name, value=row["Événements"])
        w.expect("final survival", name, value=row["Survie finale"])
        w.expect("median", name, value=row["Survie médiane"])
    if info.omnibus:
        w.say(tr("Test du log-rank."))
        w.add('results["stat", "global"], results["p", "global"] = '
              "logrank(curves)")
        _expect_global(w)
    if info.comparisons:
        w.add("pairs = list(itertools.combinations(curves, 2))",
              "found = [logrank({a: curves[a], b: curves[b]}) "
              "for a, b in pairs]",
              "stat, p = np.array(found).T")
        w.add(_corrected(w))
        _record_pairs(w)
        _expect_pairs(w)
    if info.cox:
        _cox(w, time, event)
    _start_figure(w)
    if spec.is_forest:
        _forest(w)
        return
    _colors(w, info.series)
    width = spec.line_width or w.theme.linewidth
    w.add("for name, (times, share, low, high) in survival.items():",
          '    ax.step(times, share, where="post", color=COLORS[name], '
          f"lw={width},",
          f"            label=name, alpha={_lit(spec.alpha)})")
    if spec.survival_ci:
        w.add('    ax.fill_between(times, low, high, step="post", '
              "color=COLORS[name],",
              f"                    alpha={_lit(spec.fill_alpha)}, lw=0)")
    if spec.show_censors:
        w.add("    t, event = curves[name]", "    left = np.unique(t[~event])",
              '    at = np.searchsorted(times, left, side="right") - 1',
              '    ax.plot(left, share[at], "|", color=COLORS[name], '
              f"ms={_lit(max(4.0, width * 4))},",
              f'            mew={_lit(max(0.8, width * 0.9))}, '
              'linestyle="none")')
    w.add("ax.set_ylim(0, 1.04)", f"ax.set_xlabel({time!r})",
          f"ax.set_ylabel({tr('Survie')!r})")
    _finish_figure(w, series=True)


def _cox(w: _Writer, time: str, event: str):
    """The model on its own: its table of variables, the fit, the tests."""
    from . import cox

    found, df = w.info.cox, w.df
    fitted, terms = found.fit, found.terms
    w.part(tr("Régression de Cox"))
    w.borrow("cox", "fit")
    taken = plotting.event_codes(df[event])[1] if event else {}
    w.add(f"time = numbers(data[{time!r}])",
          f"event = numbers(data[{event!r}]{'.map(EVENT)' if taken else ''})"
          if event else "event = np.ones(len(data))")
    w.say(tr("Une colonne par coefficient : un nombre tel quel, une catégorie "
             "contre celle de référence."))
    w.add("x = pd.DataFrame({")
    names = []
    for term in terms:
        if term.reference:
            w.labels.add(term.name)
        for label in term.labels:
            name = f"{term.name} : {cox.comparison(term, label)}"
            names.append(name)
            w.add(f"    {name!r}: (data[{term.name!r}] == {label!r})"
                  ".astype(float)," if term.reference else
                  f"    {name!r}: numbers(data[{term.name!r}]),")
    columns = [t.name for t in terms]
    w.add("})")
    if found.strata:
        w.labels.add(found.strata)
        columns.append(found.strata)
    w.add("known = (np.isfinite(time) & (time >= 0) & np.isfinite(event)",
          f"         & data[{columns!r}].notna().all(axis=1)",
          "         & np.isfinite(x).all(axis=1)).to_numpy()")
    strata = (f", data.loc[known, {found.strata!r}]" if found.strata else "")
    w.add(f"cox = fit(time[known], event[known], x[known]{strata})",
          "reach = stats.norm.ppf(0.975) * cox.se",
          'hazard = pd.DataFrame({"ratio": np.exp(cox.beta),',
          '                       "low": np.exp(cox.beta - reach),',
          '                       "high": np.exp(cox.beta + reach),',
          '                       "p": 2 * stats.norm.sf(abs(cox.beta '
          "/ cox.se))}, index=list(x))",
          "for name, row in hazard.iterrows():",
          "    for what, value in row.items():",
          '        results["hazard " + what, name] = value')
    for name, row in zip(names, cox.table(found)):
        for what, key in (("ratio", "Rapport de risques"),
                          ("low", "IC95 bas"), ("high", "IC95 haut"),
                          ("p", "p")):
            w.expect("hazard " + what, name, value=row[key],
                     within=1e-6 * max(1.0, abs(row[key])))
    w.say(tr("Les risques restent-ils proportionnels ? Test de Grambsch et "
             "Therneau, par variable puis pour toutes."))
    places = {t.name: t.at for t in terms}
    w.add(_wrapped("TERMS", places),
          "for name, at in TERMS.items():",
          '    results["proportional p", name] = cox.drift(at)[1]',
          'results["proportional p", "global"] = '
          "cox.drift(list(range(cox.beta.size)))[1]",
          'results["likelihood ratio", "global"] = cox.likelihood_ratio',
          'results["concordance", "global"] = cox.concordance')
    for name, at in places.items():
        w.expect("proportional p", name, value=fitted.drift(at)[1],
                 within=1e-6)
    w.expect("proportional p", "global", within=1e-6,
             value=fitted.drift(list(range(fitted.beta.size)))[1])
    w.expect("likelihood ratio", "global", value=fitted.likelihood_ratio,
             within=1e-6)
    w.expect("concordance", "global", value=fitted.concordance)


def _forest(w: _Writer):
    from . import cox

    spec, theme, ax = w.spec, w.theme, w.axes[0]
    rows = cox.table(w.info.cox)
    color = plotting._colors(spec, theme, [""])[0]
    width = spec.line_width or theme.linewidth
    alpha = _lit(spec.alpha)
    w.add(_wrapped("NAMES", [f"{r['Variable']}\n{r['Comparaison']}"
                             for r in rows]),
          f'ax.axvline(1, color="#888888", lw={theme.spine_width}, ls="--", '
          "zorder=1)",
          "for i, row in enumerate(hazard.itertuples()):",
          f"    ax.plot([row.low, row.high], [i, i], color={color!r}, "
          f'lw={width}, solid_capstyle="butt",',
          f"            alpha={alpha}, zorder=2)",
          f'    ax.plot(row.ratio, i, "s", color={color!r}, '
          f"ms={_lit(max(4.0, width * 4))}, alpha={alpha}, zorder=3)",
          '    ax.text(1.02, i, f"{row.ratio:.2f} ({row.low:.2f} - '
          '{row.high:.2f})",',
          "            transform=ax.get_yaxis_transform(), "
          f'va="center", fontsize={_lit(theme.base_size * 0.9)})',
          "ax.set_yticks(range(len(NAMES)), NAMES)",
          "ax.set_ylim(len(NAMES) - 0.5, -0.5)",
          'ax.set_xscale("log")',
          f"ax.set_xlim({', '.join(_lit(v) for v in ax.get_xlim())})")
    ticks = [float(t) for t in ax.get_xticks()]
    w.add(f"ax.set_xticks({ticks!r}, {[f'{t:g}' for t in ticks]!r})",
          "ax.set_xticks([], minor=True)",
          f"ax.set_xlabel({tr('Rapport de risques (IC 95 %)')!r})")
    _finish_figure(w)


def _contingency(w: _Writer):
    spec, info = w.spec, w.info
    counts, groups, outcomes, _ = plotting.extract_contingency(w.df, spec)
    columns = plotting.count_columns(w.df, spec)
    if columns:
        w.say(tr("Une ligne par groupe, une colonne d'effectifs par issue."))
        w.add(_wrapped("outcomes", columns),
              "table = data[outcomes].apply(pd.to_numeric, "
              'errors="coerce")')
        if spec.group in w.df.columns:
            w.labels.add(spec.group)
            w.add('table = table.dropna(how="all").fillna(0).groupby('
                  f"data[{spec.group!r}], sort=False).sum()")
        else:
            w.add('table = table.dropna(how="all").fillna(0)',
                  _wrapped("table.index", groups))
    else:
        w.labels |= {spec.group, spec.subgroup}
        w.say(tr("Une ligne par sujet : on compte les issues de chaque "
                 "groupe."))
        w.add(f"rows = data[[{spec.group!r}, {spec.subgroup!r}]].dropna()",
              f"table = pd.crosstab(rows[{spec.group!r}], "
              f"rows[{spec.subgroup!r}])",
              f"table = table.reindex(index=rows[{spec.group!r}].unique(),",
              f"                      columns=rows[{spec.subgroup!r}]"
              ".unique())")
    w.add("counts = table.to_numpy(dtype=float)",
          "for (name, outcome), count in table.stack().items():",
          '    results["count", name, outcome] = count')
    for name, line in zip(groups, counts):
        for outcome, count in zip(outcomes, line):
            w.expect("count", name, outcome, value=count)
    effects = {row["Mesure"]: row for row in info.contingency}
    if "Odds ratio" in effects:
        w.say(tr("Odds ratio (Woolf) et risque relatif (Katz) du premier "
                 "groupe, et leurs intervalles à 95 %."))
        w.add('for name, found in zip(["odds ratio", "relative risk"], '
              "ratios(counts)):",
              '    for part, value in zip(["", " low", " high"], found):',
              "        results[name + part, table.index[0]] = value")
        for name, key in (("odds ratio", "Odds ratio"),
                          ("relative risk", "Risque relatif")):
            for part, column in (("", "Valeur"), (" low", "IC95 bas"),
                                 (" high", "IC95 haut")):
                w.expect(name + part, groups[0], value=effects[key][column])
    if spec.stats_enabled and info.omnibus:
        w.part(tr("Tests : {name}").format(name=tr(info.omnibus[0])))
        test = spec.contingency_test
        w.add("names = list(table.index)",
              f"stat, p = independence(counts, {test!r})",
              'results["stat", "global"], results["p", "global"] = stat, p')
        _expect_global(w)
        if len(groups) == 2:
            w.add("pairs, stat, p, p_adj = [tuple(names)], [stat], [p], [p]")
        else:
            w.say(tr("Chaque paire de groupes est testée à part."))
            if spec.stats_mode == "vs_control" \
                    and spec.stats_control in groups:
                w.add(f"control = {spec.stats_control!r}",
                      "pairs = [(control, name) for name in names "
                      "if name != control]")
            else:
                w.add("pairs = list(itertools.combinations(names, 2))")
            w.add("found = [independence(table.loc[[a, b]], "
                  f"{test!r}) for a, b in pairs]",
                  "stat, p = np.array(found).T")
            w.add(_corrected(w))
        _record_pairs(w)
        _expect_pairs(w)
        w.wants_brackets = bool(info.comparisons)
    _start_figure(w)
    _colors(w, info.series)
    view, width = spec.contingency_view, spec.bar_width
    look = _bar_look(w)
    if view == "grouped":
        w.add("x = np.arange(len(table))", f"width = {width} / counts.shape[1]",
              "for j, name in enumerate(table.columns):",
              f"    ax.bar(x - {width} / 2 + width * (j + 0.5), counts[:, j],"
              " width * 0.95,",
              f"           color=COLORS[name], label=name, {look})",
              "tops = counts.max(axis=1)")
    else:
        w.add("shown = 100 * counts / counts.sum(axis=1, keepdims=True)"
              if view == "percent" else "shown = counts",
              "tops = np.zeros(len(table))",
              "for j, name in enumerate(table.columns):",
              f"    ax.bar(range(len(table)), shown[:, j], {width}, "
              "bottom=tops,",
              f"           color=COLORS[name], label=name, {look})",
              "    tops = tops + shown[:, j]")
        if view == "percent":
            w.add("ax.set_ylim(0, 100)")
    w.add("tops = dict(zip(table.index, tops))",
          "positions = {name: i for i, name in enumerate(table.index)}")
    _names_axis(w, "table.index")
    label = tr("Pourcentage (%)") if view == "percent" else tr("Effectif")
    w.add("ax.set_xlim(-0.6, len(table) - 0.4)",
          f"ax.set_ylabel({label!r})")
    if spec.group:
        w.add(f"ax.set_xlabel({spec.group!r})")
    # Plotea draws these brackets before it finishes the axes
    _finish_figure(w, series=True)


def _bland_altman(w: _Writer):
    spec, theme, sizes, found = w.spec, w.theme, w.sizes, w.info.bland_altman
    _groups(w)
    _paired(w)
    w.add("first, second = groups",
          "a, b = matched(paired, first, second)",
          "mean, difference = (a + b) / 2, a - b")
    if spec.ba_view == "percent":
        w.say(tr("En pourcentage de la moyenne."))
        w.add("a, b, mean, difference = (v[mean != 0] for v in "
              "(a, b, mean, difference))",
              "difference = 100 * difference / mean")
    w.say(tr("Biais, limites d'agrément à 1,96 SD, et leurs intervalles à "
             "95 % (Bland et Altman)."))
    w.add("n, bias, sd = (difference.size, difference.mean(), "
          "difference.std(ddof=1))",
          "low, high = bias - 1.96 * sd, bias + 1.96 * sd",
          "t = stats.t.ppf(0.975, n - 1)",
          'results["n", "pairs"], results["bias", "pairs"] = n, bias',
          'results["sd", "pairs"] = sd',
          'results["limit", "low"], results["limit", "high"] = low, high',
          'results["95 %", "bias"] = t * sd / np.sqrt(n)',
          'results["95 %", "limits"] = t * sd * np.sqrt(3 / n)')
    for key, value in ((("n", "pairs"), found["n"]),
                       (("bias", "pairs"), found["bias"]),
                       (("sd", "pairs"), found["sd"]),
                       (("limit", "low"), found["low"]),
                       (("limit", "high"), found["high"]),
                       (("95 %", "bias"), found["bias_ci"][1]
                        - found["bias"]),
                       (("95 %", "limits"), found["high_ci"][1]
                        - found["high"])):
        w.expect(*key, value=value, within=1e-8 * max(found["sd"],
                                                      abs(value)))
    if np.isfinite(found["p"]):
        w.add('results["p", "bias"] = stats.ttest_1samp(difference, 0)'
              ".pvalue")
        w.expect("p", "bias", value=found["p"])
    _start_figure(w)
    _colors(w, w.info.series)
    lw = sizes["lw"]
    w.add(f'ax.axhline(0, color="#B0B5BB", lw={_lit(lw * 0.8)}, ls=":", '
          "zorder=1)",
          "for value, half, color, line, width, name in (",
          f'        (bias, results["95 %", "bias"], "black", "-", '
          f"{_lit(lw * 1.3)}, {tr('Biais')!r}),",
          f'        (low, results["95 %", "limits"], "#5F6368", "--", '
          f'{_lit(lw)}, "-1.96 SD"),',
          f'        (high, results["95 %", "limits"], "#5F6368", "--", '
          f'{_lit(lw)}, "+1.96 SD")):')
    if spec.ba_ci:
        w.add("    ax.axhspan(value - half, value + half, alpha=0.15, lw=0, "
              "zorder=0,",
              '               color=COLORS[first] if line == "-" '
              'else "#9AA0A6")')
    w.add("    ax.axhline(value, color=color, lw=width, ls=line, zorder=2)",
          '    ax.annotate(f"{name} {value:.3g}", xy=(0.99, value), '
          "xytext=(0, 2),",
          "                xycoords=ax.get_yaxis_transform(), "
          'textcoords="offset points",',
          '                ha="right", va="bottom", '
          f"fontsize={_lit(theme.base_size * 0.85)}, color=\"#3C4043\", "
          "zorder=5)",
          f"ax.scatter(mean, difference, s={_lit(sizes['ps'])}, "
          "color=COLORS[first],",
          '           edgecolors="white", linewidths=0.5, '
          f"alpha={_lit(spec.point_alpha)}, zorder=4)")
    x = tr("Moyenne de {a} et {b}")
    y = (tr("({a} - {b}) / moyenne (%)") if spec.ba_view == "percent"
         else tr("{a} - {b}"))
    w.add(f"ax.set_xlabel({x!r}.format(a=first, b=second))",
          f"ax.set_ylabel({y!r}.format(a=first, b=second))")
    extra = (' - results["95 %", "limits"]', ' + results["95 %", "limits"]') \
        if spec.ba_ci else ("", "")
    w.add("room = 0.12 * (high - low)",
          f"ax.set_ylim(min(low{extra[0]}, difference.min()) - room,",
          f"            max(high{extra[1]}, difference.max()) + room)")
    _finish_figure(w)


def _heatmap(w: _Writer):
    spec, theme, info = w.spec, w.theme, w.info
    mode = spec.heat_values
    long = (spec.group in w.df.columns and spec.subgroup in w.df.columns
            and spec.group != spec.subgroup)
    if long:
        w.labels |= {spec.group, spec.subgroup}
        w.add(f"data[{spec.y[0]!r}] = numbers(data[{spec.y[0]!r}])",
              f"table = data.pivot_table(index={spec.group!r}, "
              f"columns={spec.subgroup!r},",
              f"                         values={spec.y[0]!r}, "
              'aggfunc="mean")',
              f"table = table.reindex(index=data[{spec.group!r}].dropna()"
              ".unique(),",
              f"                      columns=data[{spec.subgroup!r}].dropna()"
              ".unique())")
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.add(_wrapped("columns", columns),
              'table = data[columns].apply(pd.to_numeric, errors="coerce")')
        if spec.group in w.df.columns:
            w.labels.add(spec.group)
            w.add(f"table = table.groupby(data[{spec.group!r}], "
                  "sort=False).mean()")
        else:
            w.add("table.index = [str(i + 1) for i in range(len(table))]")
    if mode in ("z_rows", "z_columns"):
        w.say(tr("Scores z : centrés et réduits."))
        w.add(f"table[:] = z_scores(table.to_numpy(), "
              f"axis={1 if mode == 'z_rows' else 0})")
    elif mode in plotting.CORRELATIONS:
        w.say(tr("Corrélation entre les colonnes."))
        w.add(f"table = table.corr({plotting.CORRELATIONS[mode]!r})")
    trees = []
    both = mode in plotting.CORRELATIONS and spec.heat_cluster != "none"
    matrix, rows, cols, _ = plotting.heat_matrix(w.df, spec)
    if spec.heat_cluster != "none":
        w.say(tr("Lignes ou colonnes voisines quand elles se ressemblent : "
                 "classification hiérarchique."))
        w.add("trees = {}")
        if both:
            if len(rows) > 2:
                w.add('trees["rows"] = trees["columns"] = '
                      "cluster(table.to_numpy())",
                      'order = trees["rows"]["leaves"]',
                      "table = table.iloc[order, order]")
                trees = ["rows", "columns"]
        else:
            for axis, size in (("rows", len(rows)), ("columns", len(cols))):
                if spec.heat_cluster in (axis, "both") and size > 2:
                    turned = "" if axis == "rows" else ".T"
                    at = ":, " if axis == "columns" else ""
                    w.add(f"trees[{axis!r}] = cluster(table.to_numpy()"
                          f"{turned})",
                          f"table = table.iloc[{at}trees[{axis!r}]"
                          '["leaves"]]')
                    trees.append(axis)
    w.add("matrix = table.to_numpy(dtype=float)",
          'results["n", "cells"] = np.isfinite(matrix).sum()',
          "for i, row in enumerate(table.index):",
          "    for j, column in enumerate(table.columns):",
          '        results["cell", f"{i + 1}, {j + 1}", row, column] = '
          "matrix[i, j]")
    w.expect("n", "cells", value=np.isfinite(matrix).sum())
    spread = float(np.nanmax(np.abs(matrix)))
    for at, ((i, j), value) in enumerate(np.ndenumerate(matrix)):
        if at < MOST:
            w.expect("cell", f"{i + 1}, {j + 1}", rows[i], cols[j],
                     value=value, within=1e-9 * spread)
    _start_figure(w)
    centred = mode in ("z_rows", "z_columns", *plotting.CORRELATIONS)
    name = spec.heat_cmap
    if name == "auto":
        name = "rdbu" if centred else "viridis"
    colormap = {"blues": "Blues", "rdbu": "RdBu_r"}.get(name, name)
    w.add(f'colors = mpl.colormaps[{colormap!r}].with_extremes('
          'bad="#D9D9D9")')
    finite = matrix[np.isfinite(matrix)]
    if mode in plotting.CORRELATIONS:
        w.add("norm = mpl.colors.Normalize(-1, 1)")
    elif name == "rdbu" and finite.min() < 0 < finite.max():
        w.add("reach = np.nanmax(np.abs(matrix))",
              "norm = TwoSlopeNorm(0, -reach, reach)")
    else:
        top = ("np.nanmin(matrix) + 1" if finite.min() == finite.max()
               else "np.nanmax(matrix)")
        w.add(f"norm = mpl.colors.Normalize(np.nanmin(matrix), {top})")
    w.add("image = ax.imshow(np.ma.masked_invalid(matrix), cmap=colors, "
          "norm=norm,",
          '                  aspect="auto", interpolation="nearest", '
          "zorder=1)",
          "ax.set_xticks(range(len(table.columns)), table.columns)")
    if len(rows) <= plotting.HEAT_ROW_LABELS_MAX:
        w.add("ax.set_yticks(range(len(table)), table.index)")
    else:
        w.add("ax.set_yticks([])")
    w.add("ax.tick_params(length=0)")
    if spec.heat_annotate and matrix.size <= plotting.HEAT_ANNOTATE_MAX:
        whole = np.all(finite == np.round(finite)) and not centred
        style = ".2f" if centred else ".0f" if whole else ".3g"
        w.add("for (i, j), value in np.ndenumerate(matrix):",
              "    if np.isfinite(value):",
              "        light = np.dot(colors(norm(value))[:3], "
              "[0.299, 0.587, 0.114]) > 0.5",
              f'        ax.text(j, i, f"{{value:{style}}}", ha="center", '
              'va="center", zorder=3,',
              f"                fontsize={_lit(theme.base_size * 0.75)}, "
              'color="black" if light else "white")')
    label = spec.ylabel or {
        "z_rows": tr("Score z"), "z_columns": tr("Score z"),
        "correlation": tr("r de Pearson"),
        "spearman": tr("ρ de Spearman")}.get(
            mode, spec.y[0] if long else tr("Valeur"))
    w.add("bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)",
          f"bar.set_label({label!r})", "bar.outline.set_visible(False)")
    if spec.heat_dendrogram:
        for axis in trees:
            w.add(f'draw_tree(ax, trees["{axis}"], *matrix.shape, "{axis}", '
                  f"{_lit(max(theme.spine_width * 0.9, 0.5))})")
    _finish_figure(w)
    w.add("ax.spines[:].set_visible(False)")
    if not spec.despine:
        w.lines.pop()
    del info


def _roc(w: _Writer):
    spec, theme, sizes, info = w.spec, w.theme, w.sizes, w.info
    negative, positive = info.roc_classes
    w.borrow("roc", "analyse")
    w.say(tr("Pour chaque marqueur, les valeurs des sujets sains puis celles "
             "des malades."))
    w.add(f"negative, positive = {negative!r}, {positive!r}")
    if spec.group in w.df.columns:
        w.labels.add(spec.group)
        markers = [c for c in spec.y if c in w.df.columns]
        w.add(f"known = data[data[{spec.group!r}].notna()]",
              f"sick = (known[{spec.group!r}] == positive).to_numpy()",
              _wrapped("columns", markers),
              "markers = {name: numbers(known[name]) for name in columns}",
              "curves = {name: analyse(v[~sick], v[sick]) "
              "for name, v in markers.items()}")
    else:
        name = tr("{positive} contre {negative}").format(
            positive=positive, negative=negative)
        w.add(f"curves = {{{name!r}: analyse(numbers(data[negative]),",
              "          numbers(data[positive]))}")
    w.say(tr("Aire et son erreur type selon DeLong, seuil de Youden."))
    w.add("curves = {name: roc for name, roc in curves.items() if roc.ok}",
          "for name, roc in curves.items():",
          '    results["AUC", name], results["SE", name] = '
          "roc.auc, roc.se",
          '    results["p", name], results["cutoff", name] = '
          "roc.p, roc.cutoff",
          '    results["sensitivity", name] = roc.sensitivity',
          '    results["specificity", name] = roc.specificity')
    for row in info.rocs:
        name = row["Marqueur"]
        w.expect("AUC", name, value=row["AUC"])
        w.expect("SE", name, value=row["ES"])
        w.expect("p", name, value=row["p (AUC = 0,5)"])
        cutoff = float(row["Seuil optimal"][2:])       # shown to 4 digits
        w.expect("cutoff", name, value=cutoff, ratio=1e-3)
        w.expect("sensitivity", name, value=row["Sensibilité (%)"] / 100)
        w.expect("specificity", name, value=row["Spécificité (%)"] / 100)
    if info.comparisons:
        w.borrow("roc", "compare")
        w.say(tr("Marqueurs mesurés sur les mêmes sujets : test apparié de "
                 "DeLong."))
        w.add("pairs, found = [], []",
              "for a, b in itertools.combinations(curves, 2):",
              "    both = np.isfinite(markers[a]) & np.isfinite(markers[b])",
              "    if both.sum() < 4:", "        continue",
              "    pairs.append((a, b))",
              "    found.append(compare(*(",
              "        analyse(markers[m][both & ~sick], "
              "markers[m][both & sick])",
              "        for m in (a, b))))", "stat, p = np.array(found).T")
        w.add(_corrected(w) if len(info.comparisons) > 1 else "p_adj = p")
        _record_pairs(w)
        _expect_pairs(w)
    _start_figure(w)
    _colors(w, info.series)
    w.add('ax.plot([0, 100], [0, 100], ls="--", color="#9AA1A9", '
          f"lw={theme.spine_width}, zorder=1)",
          "for name, roc in curves.items():",
          "    ax.plot(100 * roc.fpr, 100 * roc.tpr, color=COLORS[name], "
          f"lw={_lit(sizes['lw'])},",
          '            label=f"{name} (AUC = {roc.auc:.3f})", zorder=3)')
    if spec.roc_youden:
        w.add("    ax.scatter(100 * (1 - roc.specificity), "
              "100 * roc.sensitivity,",
              f"               s={_lit(sizes['ms'] ** 2 * 1.4)}, "
              'facecolor="white", edgecolor=COLORS[name],',
              f"               linewidth={_lit(theme.spine_width * 1.2)}, "
              "zorder=4)")
    w.add("ax.set(xlim=(-2, 102), ylim=(-2, 102))",
          'ax.set_aspect("equal", adjustable="box")',
          f"ax.set_xlabel({tr('100 % - spécificité (%)')!r})",
          f"ax.set_ylabel({tr('Sensibilité (%)')!r})")
    _finish_figure(w, series=True)


def _volcano(w: _Writer):
    from . import multiple

    spec, theme, sizes, info = w.spec, w.theme, w.sizes, w.info
    first, second = info.volcano["conditions"]
    paired = spec.volcano_test == "paired_t"
    if spec.subgroup:
        used = [spec.group, spec.subgroup, spec.y[0],
                *([spec.volcano_subject] if paired else [])]
        w.labels |= {c for c in used if c != spec.y[0]}
        names = ["row", "condition", "value", *(["subject"] * paired)]
        w.add(_wrapped("rows", used).replace("rows = [", "rows = data[[", 1)
              + "].copy()", f"rows.columns = {names!r}",
              'rows["name"] = rows["row"]')
    else:
        columns = [c for c in spec.y if c in w.df.columns]
        w.say(tr("La condition de chaque colonne de réplicats."))
        w.add(_wrapped("CONDITION", {c: multiple.condition_of(c)
                                     for c in columns}))
        if paired:
            w.add(_wrapped("REPLICATE", {c: multiple.replicate_of(c)
                                         for c in columns}))
        if spec.group in w.df.columns:
            w.labels.add(spec.group)
            name = (f"data[{spec.group!r}].fillna("
                    "pd.Series(data.index + 1).astype(str))")
        else:
            name = "pd.Series(data.index + 1).astype(str)"
        w.add(f"names = {name}",
              "rows = pd.concat([pd.DataFrame({",
              '    "row": data.index, "name": names, '
              '"condition": CONDITION[column],',
              *(['    "subject": REPLICATE[column],'] if paired else []),
              '    "value": data[column]}) for column in CONDITION])')
    w.add('rows["value"] = numbers(rows["value"])',
          "rows = rows[np.isfinite(rows[\"value\"])].dropna()",
          'names = rows.groupby("row", sort=False)["name"].first()',
          f"first, second = {first!r}, {second!r}")
    if paired:
        w.say(tr("Les sujets mesurés dans les deux conditions, et la "
                 "différence de chacun."))
        w.add('pairs = rows.groupby(["row", "subject", "condition"], '
              'sort=False)["value"].mean()',
              "pairs = pairs.unstack().reindex(columns=[first, second])"
              ".dropna()",
              'gap = (pairs[second] - pairs[first]).groupby("row")',
              'rows = pairs.stack().rename("value").reset_index()')
    w.say(tr("Moyenne, SD et effectif de chaque ligne dans chaque "
             "condition."))
    w.add('cells = rows.groupby(["row", "condition"], sort=False)["value"]',
          "mean, sd, n = (part.unstack().reindex(index=names.index, "
          "columns=[first, second])",
          "               for part in (cells.mean(), cells.std(), "
          "cells.count()))")
    w.part(tr("Un test par ligne"))
    equal = "" if spec.volcano_test == "student" else ", equal_var=False"
    effect = ("np.log2((mean[second] / mean[first]).where("
              "(mean > 0).all(axis=1)))" if spec.volcano_effect == "log2"
              else "mean[second] - mean[first]")
    w.add(f"effect = {effect}")
    if paired:
        w.add("error = (gap.std() / np.sqrt(gap.count())).reindex(mean.index)",
              "t = gap.mean().reindex(mean.index) / error",
              "p = pd.Series(2 * stats.t.sf(t.abs(), n[first] - 1), "
              "index=mean.index)",
              "varies = (error > 1e-14 * mean.abs().max(axis=1)) "
              "& (n >= 2).all(axis=1)")
    elif spec.volcano_test == "mannwhitney":
        w.add('sides = {side: part.groupby("row")["value"] for side, part',
              '         in rows.groupby("condition")}',
              'distinct = rows.groupby("row")["value"].nunique()',
              "varies = (n >= 2).all(axis=1) "
              "& (distinct.reindex(mean.index) > 1)",
              "p = pd.Series({row: stats.mannwhitneyu(",
              "    sides[second].get_group(row), sides[first].get_group(row)"
              ").pvalue",
              "    for row in mean.index[varies]}, "
              "dtype=float).reindex(mean.index)")
    else:
        # arrays: some versions of SciPy refuse the columns of a table
        w.add("found = stats.ttest_ind_from_stats(",
              "    *(part[name].to_numpy() for name in (second, first)",
              f"      for part in (mean, sd, n)){equal})",
              "p = pd.Series(found.pvalue, index=mean.index)",
              "varies = (sd > 1e-14 * mean.abs()).any(axis=1) "
              "& (n >= 2).all(axis=1)")
    w.add("p = p.where(varies)", "tested = p.notna()", "p_adj = p.copy()")
    if spec.volcano_correction != "none":
        w.say(tr("Correction pour le nombre de comparaisons : {name}."
                 ).format(name=tr(CORRECTION.label(spec.volcano_correction))))
        w.add(f"p_adj[tested] = adjust(p[tested], "
              f"{spec.volcano_correction!r})")
    least = info.volcano["min"]
    w.add("shown = tested & effect.notna()",
          "kept = shown & (p_adj < 0.05) "
          f"& (effect.abs() >= {_lit(float(least))})",
          'results["n", "tested"] = tested.sum()',
          'results["n", "up"] = (kept & (effect > 0)).sum()',
          'results["n", "down"] = (kept & (effect < 0)).sum()',
          "for row in p.sort_values(kind=\"stable\").index"
          f"[:{MOST // 3}]:",
          '    results["effect", names[row]] = effect[row]',
          '    results["p", names[row]] = p[row]',
          '    results["p_adj", names[row]] = p_adj[row]')
    w.expect("n", "tested", value=info.volcano["tested"])
    w.expect("n", "up", value=info.volcano["up"])
    w.expect("n", "down", value=info.volcano["down"])
    seen = [row["Ligne"] for row in info.multiple[:MOST // 3]]
    for row in info.multiple[:MOST // 3]:
        if seen.count(row["Ligne"]) > 1:
            continue
        change = row["log2 du rapport" if spec.volcano_effect == "log2"
                     else "Différence"]
        w.expect("effect", row["Ligne"], value=change,
                 within=1e-8 * max(1.0, abs(change)))
        w.expect("p", row["Ligne"], value=row["p brut"], ratio=1e-5)
        w.expect("p_adj", row["Ligne"], value=row["p ajusté"], ratio=1e-5)
    _start_figure(w)
    colors = plotting._colors(spec, theme, info.series)
    w.add("height = -np.log10(p.clip(lower=1e-300))",
          "for some, color, label, alpha, order in (",
          f'        (shown & ~kept, "#B4BAC2", {tr("Non retenu")!r}, '
          f"{_lit(spec.alpha * 0.6)}, 2),",
          f"        (kept & (effect > 0), {colors[0]!r}, "
          f'f"{{second}} > {{first}}", {_lit(spec.alpha * 0.9)}, 4),',
          f"        (kept & (effect < 0), {colors[1]!r}, "
          f'f"{{second}} < {{first}}", {_lit(spec.alpha * 0.9)}, 4)):',
          "    ax.scatter(effect[some], height[some], "
          f"s={_lit(sizes['ms'] ** 2 * 0.6)}, facecolor=color,",
          "               linewidth=0, alpha=alpha, zorder=order, "
          "label=label)")
    thin = theme.spine_width
    dash = f'color="#8A929C", lw={thin}, ls="--", zorder=1'
    w.say(tr("En pointillés, la limite entre ce que la correction retient et "
             "le reste."))
    w.add("passed = p_adj < 0.05", "if passed.any() and "
          "(tested & ~passed).any():",
          "    ax.axhline((height[passed].min() + height[tested & ~passed]"
          ".max()) / 2,", f"               {dash})",
          f'ax.axvline(0, color="#C5CBD3", lw={thin}, zorder=1)')
    if least > 0:
        w.add(f"for side in ({_lit(-least)}, {_lit(least)}):",
              f"    ax.axvline(side, {dash})")
    label = ('f"log2 ({second} / {first})"' if spec.volcano_effect == "log2"
             else f"{tr('Différence ({b} - {a})')!r}"
             ".format(a=first, b=second)")
    w.add("reach = 1.12 * effect[shown].abs().max()",
          "ax.set(xlim=(-reach, reach), ylim=(0, 1.1 * height[shown].max()))",
          f"ax.set_xlabel({label})", f"ax.set_ylabel({tr('-log10 (p)')!r})")
    if spec.volcano_labels > 0:
        w.notes.append(tr("les noms du volcan sont posés à côté de leur "
                          "point, sans éviter les autres"))
        w.add("for row in p[kept].sort_values(kind=\"stable\").index"
              f"[:{spec.volcano_labels}]:",
              "    ax.annotate(names[row], (effect[row], height[row]), "
              "xytext=(3, 3),",
              '                textcoords="offset points", '
              f"fontsize={_lit(theme.base_size * 0.85)}, zorder=6)")
    _finish_figure(w, series=True)


def _parts(w: _Writer):
    from . import parts

    spec, theme, info = w.spec, w.theme, w.info
    whole = parts.extract(w.df, spec)[0]
    w.labels.add(spec.group)
    columns = [c for c in spec.y if c in w.df.columns]
    if columns:
        w.say(tr("Une ligne par partie ; celles du même nom s'ajoutent."))
        w.add(_wrapped("columns", columns),
              "amounts = pd.DataFrame({c: numbers(data[c]) for c in columns})",
              "amounts = amounts.dropna(how=\"all\").fillna(0)",
              f"amounts = amounts.groupby(data[{spec.group!r}], "
              "sort=False).sum()")
    else:
        w.say(tr("Une ligne par sujet : on compte ceux de chaque partie."))
        w.add(f"amounts = data[{spec.group!r}].dropna().value_counts("
              f"sort=False).to_frame({spec.group!r})")
    w.add("shares = amounts / amounts.sum()",
          "for column in amounts:",
          "    for name in amounts.index:",
          '        results["share", column, name] = shares.loc[name, column]')
    for column, values in whole.amounts.items():
        for name, share in zip(whole.names, values / values.sum()):
            w.expect("share", column, name, value=share)
    if whole.counted:
        w.borrow("parts", "share_interval")
        w.say(tr("Intervalle de confiance à 95 % de Wilson de chaque part."))
        w.add("for column in amounts:",
              "    for name, count in amounts[column].items():",
              '        results["low", column, name], '
              'results["high", column, name] = \\',
              "            share_interval(count, amounts[column].sum())")
        for column, values in whole.amounts.items():
            for name, count in zip(whole.names, values):
                low, high = parts.share_interval(count, values.sum())
                w.expect("low", column, name, value=low, within=1e-9)
                w.expect("high", column, name, value=high)
    if whole.expected is not None:
        w.borrow("parts", "goodness")
        w.part(tr("Tests : {name}").format(name=tr(info.omnibus[0])))
        w.add(_wrapped("EXPECTED", {n: float(e) for n, e in zip(
                  whole.names, whole.expected)}),
              "stat, p = goodness(amounts.iloc[:, 0], "
              "[EXPECTED[name] for name in amounts.index])",
              'results["p", "global"] = p')
        w.expect("p", "global", value=info.omnibus[2])
        if len(whole.names) > 2:
            w.add('results["stat", "global"] = stat')
            w.expect("stat", "global", value=info.omnibus[1],
                     within=1e-8 * max(1.0, info.omnibus[1]))
    _start_figure(w)
    _colors(w, whole.names)
    ink = {n: plotting.ink_on(c) for n, c in zip(
        whole.names, plotting._colors(spec, theme, whole.names))}
    w.add(_wrapped("INK", ink))
    percent = tr("{share} %").format(share="{100 * share:.1f}")
    text = {"percent": percent, "value": "{amount:g}",
            "both": f"{{amount:g}} ({percent})"}.get(spec.parts_labels)
    small = _lit(theme.base_size * 0.9)
    if spec.is_round:
        _round_parts(w, text, small)
        _finish_figure(w, series=True)
        return
    w.add("for i, column in enumerate(amounts):", "    bottom = 0",
          "    for name, share in shares[column].items():",
          "        amount = amounts.loc[name, column]",
          f"        ax.bar(i, 100 * share, {spec.bar_width}, bottom=bottom, "
          "color=COLORS[name],",
          "               label=name if i == 0 else None, "
          f"{_bar_look(w)})")
    if text:
        w.add(f"        if share >= {plotting.PART_ROOM}:",
              f"            ax.text(i, bottom + 50 * share, f{text!r},",
              '                    ha="center", va="center", '
              f"color=INK[name], fontsize={small}, zorder=5)")
    w.add("        bottom += 100 * share",
          "ax.set_xticks(range(len(amounts.columns)), amounts.columns)",
          "ax.set(xlim=(-0.6, len(amounts.columns) - 0.4), ylim=(0, 100))",
          f"ax.set_ylabel({tr('Pourcentage (%)')!r})")
    _finish_figure(w, series=True)


def _round_parts(w: _Writer, text: str | None, small: str):
    spec, theme = w.spec, w.theme
    ring = 0.42 if spec.parts_view == "donut" else 1.0
    middle = _lit(1 - ring / 2 if ring < 1 else 0.62)
    many = len(w.info.groups) > 1
    w.say(tr("Un disque par colonne, à partir de midi et dans le sens des "
             "aiguilles d'une montre."))
    w.add("for i, column in enumerate(amounts):",
          f"    x = {plotting.PIE_STEP} * i",
          "    wedges = ax.pie(shares[column], colors=list(COLORS.values()), "
          "startangle=90,",
          "                    counterclock=False, center=(x, 0), "
          "normalize=True,",
          f"                    wedgeprops=dict(width={ring}, "
          f'edgecolor="white", linewidth={_lit(theme.linewidth)},',
          f"                                    alpha={_lit(spec.alpha)}))[0]",
          "    before = 0",
          "    for wedge, (name, share) in zip(wedges, "
          "shares[column].items()):",
          "        if i == 0:", "            wedge.set_label(name)")
    if text:
        w.add("        amount = amounts.loc[name, column]",
              "        angle = 2 * np.pi * (0.25 - before - share / 2)",
              f"        inside = share >= {plotting.WEDGE_ROOM}",
              f"        away = {middle} if inside else 1.14",
              "        if share > 0:",
              "            ax.text(x + away * np.cos(angle), "
              f"away * np.sin(angle), f{text!r},",
              '                    ha="center", va="center", '
              f"fontsize={small},",
              '                    color=INK[name] if inside else "#1A1A1A")')
    w.add("        before += share")
    if many:
        w.add('    ax.text(x, -1.32, column, ha="center", va="top", '
              f"fontsize={_lit(theme.base_size)})")
    w.say(tr("De la place autour, et des disques qui restent ronds."))
    w.add(f"left, right = -1.25, {plotting.PIE_STEP} * "
          "(len(amounts.columns) - 1) + 1.25",
          f"low, high = {-1.5 if many else -1.25}, 1.25",
          "ax.update_datalim([(left, low), (right, high)])", "ax.margins(0)",
          "ax.set_xlim(left, right, auto=True)",
          "ax.set_ylim(low, high, auto=True)",
          'ax.set_aspect("equal", adjustable="datalim")',
          "ax.set_axis_off()")


WRITERS = {
    "bar": _bar, "box": _box, "violin": _box, "histogram": _histogram,
    "line": _xy, "scatter": _xy, "survival": _survival,
    "contingency": _contingency, "paired": _paired_plot,
    "bland_altman": _bland_altman, "heatmap": _heatmap, "roc": _roc,
    "volcano": _volcano, "parts": _parts,
}


# --------------------------------------------------------------------------
# The whole script
# --------------------------------------------------------------------------
def _used_columns(spec: PlotSpec, df: pd.DataFrame) -> list[str]:
    """The columns the figure rests on: the others stay at home."""
    named = [spec.x, spec.group, spec.subgroup, spec.stats_pair_by,
             spec.event_col, spec.interp_label, spec.interp_factor,
             spec.auc_subject, spec.volcano_subject, spec.summary_err,
             spec.summary_low, spec.parts_expected,
             spec.summary_n, *spec.y,
             *spec.error_cols, spec.cox_strata, *spec.cox_covariates]
    return [c for c in df.columns if c in set(named)]


def _table(df: pd.DataFrame, columns: list, labels: set) -> pd.DataFrame:
    """The columns as the script will read them: a name is a text, "1" and
    not 1.0, whatever the table made of it."""
    out = df[columns].copy()
    for name in columns:
        if name in labels:
            out[name] = [str(v) if pd.notna(v) else "" for v in df[name]]
    return out


_CHECK = '''
if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA256:
    print({changed!r})
print(f"\\n{{{result!r}:<44}} {{{here!r}:<14}} Plotea")
different = 0
for key, value in results.items():
    line = f"{{' / '.join(map(str, key)):<44}} {{value:<14.6g}}"
    if key in PLOTEA:
        expected, allowed = PLOTEA[key]
        same = abs(value - expected) <= allowed
        different += not same
        line += f" {{expected:<14.6g}} {{'=' if same else {differs!r}}}"
    print(line)
different += len(set(PLOTEA) - set(results))
print()
if different:
    print(different, {some!r})
else:
    print(len(PLOTEA), {all_same!r})
'''


def data_name(name: str) -> str:
    """The CSV written beside the script `name`.py."""
    return tr("{name}_donnees.csv").format(name=name)


def build(spec: PlotSpec, df: pd.DataFrame, stem: str) -> Script:
    """The script of one plot, to be saved as `stem`.py."""
    if df is None or df.empty:
        return Script(problem=tr("Aucune donnée"))
    try:
        spec = _plain(spec)
    except (TypeError, ValueError, AttributeError) as exc:
        return Script(problem=tr("Un réglage du graphique est illisible "
                                 "({error}).").format(error=exc))
    ignored: list[str] = []
    spec, df = guards.usable(spec, df.reset_index(drop=True), ignored)
    figure = Figure(figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4))
    info = plotting.render(figure, spec, df)
    lost, _ = plotting.missing_columns(spec, df)
    if lost or not (info.series or info.groups):
        return Script(problem="\n".join(info.warnings)
                      or tr("Aucune donnée à tracer"))
    notes: list[str] = ignored
    w = _Writer(spec, df, info, notes)
    w.wants_brackets, w.comparison, w.axes = False, "", figure.axes
    WRITERS[spec.plot_type](w)
    if spec.y_break:
        notes.append(tr("l'axe Y n'est pas interrompu"))

    columns = _used_columns(spec, df)
    data = _table(df, columns, w.labels).to_csv(
        index=False, lineterminator="\n").encode("utf-8")
    texts = [c for c in columns if c in w.labels]

    head = _Writer(spec, df, info, notes)
    head.part(tr("Données"))
    if texts:
        head.say(tr("Les colonnes de noms sont lues comme du texte."))
    head.add("data = pd.read_csv(DATA, keep_default_na=False, "
             "na_values=[\"\"],",
             "                   skip_blank_lines=False, "
             f"dtype={dict.fromkeys(texts, 'str')!r})",
             "results = {}")
    body = "\n".join(head.lines + w.lines)
    tail = _ending(w)

    copied, seen = [], set()
    wanted = [("script_parts", name) for name in sorted(_names(body + tail))]
    borrowed = dict.fromkeys(module for module, _ in w.borrowed)
    for module in borrowed:
        names = [name for m, name in w.borrowed if m == module]
        copied += [(module, *item) for item in _copied(module, names)]
    taken = {name for _, name, _ in copied}
    parts = _copied("script_parts",
                    [name for _, name in wanted if name not in taken])
    copied = [("script_parts", *item) for item in parts] + copied
    functions = []
    for module, name, text in copied:
        if text not in seen:
            seen.add(text)
            gap = "\n\n" if text.startswith(("def ", "class ", "@")) else ""
            functions.append(gap + text)
        del module, name

    rest = "\n".join(functions) + "\n" + body + tail
    used = _names(rest)
    imports = [line for name, line in IMPORTS.items()
               if name in used or name == "Path"]
    standard = [IMPORTS[n] for n in _STANDARD if IMPORTS[n] in imports]
    others = [line for line in imports if line not in standard]
    code = "\n".join([
        _header(spec, info, stem, notes),
        "from __future__ import annotations", "",
        *sorted(standard, key=lambda s: (s.startswith("from"), s)), "",
        *sorted(others, key=lambda s: (s.split()[1].split(".")[0],
                                       s.startswith("from"), s)), "",
        "HERE = Path(__file__).resolve().parent",
        f"DATA = HERE / {data_name(stem)!r}",
        f'SHA256 = "{hashlib.sha256(data).hexdigest()}"',
    ]) + "\n" + rest
    code = "\n".join(line.rstrip() for line in code.split("\n"))
    return Script(code, data, "", notes)


def _header(spec: PlotSpec, info, name: str, notes: list) -> str:
    def clean(text: str) -> str:
        return " ".join(str(text).replace("\\", "/").replace('"""', "'''"
                                                             ).split())
    lines = [f"{clean(spec.name)} - {tr(PLOT_TYPE.label(spec.plot_type))}",
             "",
             *_fold(tr("Script écrit par Plotea {version}. Il lit {data}, "
                       "refait les calculs et la figure, puis compare ses "
                       "résultats à ceux de Plotea.").format(
                           version=__version__, data=clean(data_name(name)))),
             "", tr("Pour le lancer :"), "",
             '    pip install numpy "pandas>=2" "scipy>=1.11" '
             '"matplotlib>=3.10"',
             f'    python "{clean(name)}.py"', "",
             *_fold(tr("Les fonctions recopiées de Plotea sont sous licence "
                       "MIT : https://github.com/Pierokarei/Plotea")), "",
             *_fold(tr("Versions avec lesquelles il a été vérifié : {list}."
                       ).format(list=_versions()))]
    if notes:
        lines += ["", *_fold(tr("Ce qui diffère de la figure de Plotea : "
                                "{list}.").format(list=" ; ".join(notes)))]
    if info.warnings:
        lines += ["", tr("Plotea avait prévenu :")]
        for text in info.warnings:
            lines += _fold("- " + clean(text))
    lines += ["", *_fold(tr("Les tests de normalité et la recherche de "
                            "valeurs aberrantes, qui ne changent rien aux "
                            "résultats, ne sont pas repris."))]
    return ('#!/usr/bin/env python3\n"""' + "\n".join(lines) + '\n"""')


def _versions() -> str:
    return ", ".join([f"Python {platform.python_version()}",
                      f"numpy {np.__version__}", f"pandas {pd.__version__}",
                      f"SciPy {scipy.__version__}",
                      f"matplotlib {mpl.__version__}"])


def _fold(text: str) -> list[str]:
    return textwrap.wrap(text, 76, break_long_words=False,
                         break_on_hyphens=False)


def _ending(w: _Writer) -> str:
    out = _Writer(w.spec, w.df, w.info, [])
    out.add("")
    out.part(tr("Enregistrer la figure"))
    clear = ", transparent=True" if w.spec.transparent_bg else ""
    out.add('for kind in ("pdf", "png"):',
            '    target = Path(__file__).with_suffix(f".{kind}")',
            f"    fig.savefig(target, dpi=600, bbox_inches=\"tight\"{clear})",
            f"    print({tr('Figure enregistrée :')!r}, target)")
    out.part(tr("Vérification"))
    out.say(tr("Ce que Plotea a trouvé, et l'écart admis : la précision des "
               "calculs."))
    out.add("PLOTEA = {", *(
        f"    {key!r}: ({_lit(value)}, {allowed!r}),"
        for key, (value, allowed) in w.expected.items()), "}")
    text = "\n".join(out.lines) + _CHECK.format(
        changed=tr("Attention : les données ne sont plus celles que Plotea a "
                   "analysées."),
        differs=tr("DIFFÉRENT"),
        result=tr("Résultat"), here=tr("Ce script"),
        all_same=tr("résultats de Plotea, tous retrouvés."),
        some=tr("résultat(s) de Plotea non retrouvé(s)."))
    return text


# --------------------------------------------------------------------------
# Running it, before it is handed over
# --------------------------------------------------------------------------
@dataclass
class Outcome:
    """What running the script gave."""
    expected: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    different: list = field(default_factory=list)
    figure: object = None
    printed: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and not self.different


def check(script: Script, name: str) -> Outcome:
    """Run the script in a folder of its own and compare."""
    outcome, printed = Outcome(), io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, data_name(name)), "wb") as handle:
            handle.write(script.data)
        path = os.path.join(folder, "script.py")
        space = {"__name__": "__main__", "__file__": path}
        try:
            with mpl.rc_context(), warnings.catch_warnings(), \
                    contextlib.redirect_stdout(printed):
                warnings.simplefilter("ignore")
                exec(compile(script.code, path, "exec"), space)
        except Exception as exc:
            outcome.error = f"{type(exc).__name__}: {exc}"
            return outcome
    outcome.printed = printed.getvalue()
    outcome.expected = space["PLOTEA"]
    outcome.results = space["results"]
    outcome.figure = space["fig"]
    for key, (value, allowed) in outcome.expected.items():
        found = outcome.results.get(key, float("nan"))
        if not abs(found - value) <= allowed:
            outcome.different.append((key, value, found))
    return outcome
