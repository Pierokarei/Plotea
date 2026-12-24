"""Every text Plotea may show, as the keys a translation must cover.

Two harvests:

- literal: the strings written inside tr("..."), plus the French names stored
  as data and translated when displayed (undo steps, log entries);
- runtime: labels that live in tables rather than in tr() calls - choices of
  the enumerations, theme descriptions, transforms, examples, test names,
  the headers of the statistics tables - collected by asking the modules.

    python tools/i18n_keys.py            missing English entries
    python tools/i18n_keys.py --update   add them to en.json, empty

The test suite runs the same harvest, so a text added without its
translation fails the build instead of reaching an English user in French.
"""
from __future__ import annotations

import ast
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "plotea")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

#: Calls whose first argument is a French name stored as data and translated
#: where it is displayed.
STORED_NAMES = {"_record", "_begin_edit", "record", "begin"}


def _python_files():
    for folder, _dirs, files in os.walk(PACKAGE):
        for name in files:
            if name.endswith(".py"):
                yield os.path.join(folder, name)


def literal_keys() -> dict[str, str]:
    """Key -> first place it appears, from the source itself."""
    found: dict[str, str] = {}
    for path in _python_files():
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        rel = os.path.relpath(path, ROOT)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            name = getattr(func, "id", getattr(func, "attr", ""))
            first = node.args[0]
            if not (isinstance(first, ast.Constant)
                    and isinstance(first.value, str)):
                continue
            if name == "tr" or (name in STORED_NAMES
                                and any(c.isalpha() for c in first.value)):
                found.setdefault(first.value, f"{rel}:{first.lineno}")
        # ask_to_keep_changes translates the texts it is handed
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "ask_to_keep_changes"):
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    if isinstance(arg, ast.Constant) and \
                            isinstance(arg.value, str):
                        found.setdefault(arg.value, f"{rel}:{arg.lineno}")
        # the row headers of the comparisons table are dictionary keys
        if rel.endswith(os.path.join("core", "results.py")):
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    for key in node.keys:
                        if isinstance(key, ast.Constant) and \
                                isinstance(key.value, str):
                            found.setdefault(key.value, f"{rel}:{key.lineno}")
        # extra fit statistics are subscripts of `extra`
        if rel.endswith(os.path.join("core", "fitting.py")):
            for node in ast.walk(tree):
                if (isinstance(node, ast.Subscript)
                        and getattr(node.value, "id", "") == "extra"
                        and isinstance(node.slice, ast.Constant)):
                    found.setdefault(node.slice.value, f"{rel}:{node.lineno}")
    return found


def runtime_keys() -> set[str]:
    """Labels kept in tables, asked of the modules themselves."""
    import inspect

    import numpy as np

    from plotea.core import (
        cox,
        demo,
        enums,
        export,
        fitting,
        parts,
        plotting,
        pzfx,
        stats,
        transforms,
    )
    from plotea.core.plotspec import PLOT_TYPES
    from plotea.core.project import Project
    from plotea.core.themes import THEMES

    keys: set[str] = set()
    for value in vars(enums).values():
        if isinstance(value, enums.Enum):
            keys.update(choice.label for choice in value)
    keys.update(PLOT_TYPES.values())
    keys.update(theme.description for theme in THEMES.values())
    for transform in transforms.TRANSFORMS.values():
        keys.update({transform.label, transform.description})
        if transform.suffix:
            keys.add(transform.suffix)
    keys.update(demo.EXAMPLES)
    # Prism import: subcolumn names and the table types it cannot plot
    keys.update(part for parts in pzfx.SUMMARY.values() for part in parts
                if " " in part)
    keys.update(pzfx.UNPLOTTED.values())
    keys.update(stats.TEST_LABELS.values())
    keys.update(export.FORMATS)
    keys.update(parts.TESTS)
    found = cox.fit(np.arange(1, 9), np.ones(8),
                    np.eye(8)[:, [2, 5]])
    keys.update(cox.table(cox.Model(found, [
        cox.Term("a", ["b", "c"], "d", [0, 1])]))[0])
    whole = parts.Whole(["a", "b"], {"x": np.ones(2), "y": np.ones(2)}, True,
                        np.full(2, 0.5))
    keys.update(parts.table(whole)[0])
    keys.update(plotting.HIST_LABELS.values())
    keys.update({"ANOVA à un facteur", "Kruskal-Wallis", "Log-rank",
                 "ANOVA 2 facteurs", "ANOVA à mesures répétées", "ANOVA"})
    for model in fitting.MODELS.values():
        keys.add(model.label)
        keys.update(model.params)
    keys.add(Project().name)

    # the statistics tables: run them on a little data and read the headers
    rng = np.random.default_rng(0)
    groups = {"A": rng.normal(0, 1, 12), "B": rng.normal(1, 1, 12)}
    groups["A"][0] = 40.0                        # one outlier for the table
    for rows in (stats.describe(groups), stats.outliers(groups),
                 stats.outliers(groups, method="rout"),
                 stats.describe_survival({"A": ([1, 2, 3], [1, 0, 1])})):
        for row in rows:
            keys.update(row)
    # contingency: the effect table's headers and measure names, and the
    # descriptive columns that are Plotea's own (not the outcome names)
    for row in stats.contingency_effects([[3, 1], [1, 3]]):
        keys.update(row)
        keys.add(row["Mesure"])
    keys.update({"Groupe", "n"})
    # Bland-Altman: the agreement rows of the Effects tab
    for row in stats.agreement_rows(stats.bland_altman([1, 2, 3, 4],
                                                       [1.5, 2, 2.5, 4.2])):
        keys.update(row)
        keys.add(row["Mesure"])
    keys.update(stats.CONTINGENCY_LABELS.values())
    cells = {(a, b): rng.normal(0, 1, 6) for a in "xy" for b in "uv"}
    anova, _ = stats.two_way_anova(cells)
    paired = {c: {f"s{i}": float(rng.normal()) for i in range(8)}
              for c in ("c1", "c2", "c3")}
    rm, _ = stats.repeated_measures_anova(paired)
    for rows in (anova, rm):
        for row in rows:
            keys.update(row)
            keys.add(row["Source"])
    defaults = inspect.signature(stats.two_way_anova).parameters
    keys.update({defaults["factor_a"].default, defaults["factor_b"].default})
    # standard curve: the Dosage tab's headers - the X column is the user's
    from matplotlib.figure import Figure

    from plotea.core.plotspec import PlotSpec
    curve = demo.standard_curve()
    spec = PlotSpec(**curve.meta["plot"])
    info = plotting.render(Figure(), spec, curve.df)
    for row in info.interpolations:
        keys.update(k for k in row if k != spec.x)
    keys.add("Série")                    # shown when there are several
    # area under the curve: the Aires tab, per curve and per subject
    tolerance = demo.glucose_tolerance()
    for subject in ("", tolerance.meta["plot"]["auc_subject"]):
        spec = PlotSpec(**{**tolerance.meta["plot"], "auc_subject": subject,
                           "auc_baseline": "first"})
        info = plotting.render(Figure(), spec, tolerance.df)
        for row in info.aucs:
            keys.update(k for k in row if k not in (spec.group, subject))
    # ROC: the ROC tab's headers
    markers = demo.diagnostic()
    info = plotting.render(Figure(), PlotSpec(**markers.meta["plot"]),
                           markers.df)
    for row in info.rocs:
        keys.update(row)
    keys.update(c.test for c in info.comparisons)
    # correlations beside a cloud of points, and one t test per row: their
    # headers, less those that carry the user's condition names, their words
    cloud = demo.correlation()
    for method in ("pearson", "spearman"):
        for count in (8, len(cloud.df)):       # counted, then approximated
            info = plotting.render(Figure(), PlotSpec(
                **{**cloud.meta["plot"], "correlation": method,
                   "group": ""}), cloud.df.head(count))
            for row in info.correlations:
                keys.update(row)
                keys.update({row["Coefficient"], row["Calcul de p"]})
    proteins = demo.proteome()
    info = plotting.render(Figure(), PlotSpec(
        **{**proteins.meta["plot"], "volcano_effect": "log2",
           "volcano_min": 0.0}), proteins.df)
    for row in info.multiple:
        keys.update(k for k in row if "(" not in k)
        keys.add(row["Sens"])
    keys.add("Friedman")
    # the mixed model: its table, its means, and why it may not be fitted
    mice = demo.follow_up()
    info = plotting.render(Figure(), PlotSpec(**mice.meta["plot"]), mice.df)
    for row in info.anova + info.estimates:
        keys.update(row)
    keys.update(plotting._NOT_MIXED.values())
    cells = demo.cells_of_mice()
    info = plotting.render(Figure(), PlotSpec(**cells.meta["plot"]), cells.df)
    for row in info.anova + info.estimates + info.descriptives:
        keys.update(row)
    keys.update(row["Source"] for row in info.anova)
    keys.update(plotting._NOT_NESTED.values())
    keys.update(c.test for c in stats.dunn_paired(paired, [("c1", "c2")]))

    # interface tables
    from plotea.ui.dialogs import SEPARATORS
    from plotea.ui.inspector import Inspector
    from plotea.ui.main_window import MainWindow
    from plotea.ui.power_dialog import PROBLEMS
    from plotea.ui.projects import ProjectFiles

    keys.update(SEPARATORS)
    keys.update(PROBLEMS.values())
    keys.update(Inspector.CARD_LABELS.values())
    keys.add(Inspector.PLACEHOLDER)
    keys.update(MainWindow.DOCK_TIPS.values())
    asking = inspect.signature(ProjectFiles.ask_to_keep_changes).parameters
    keys.update({asking["discard"].default, asking["question"].default})
    return {k for k in keys if isinstance(k, str) and k.strip()}


def all_keys() -> set[str]:
    return set(literal_keys()) | runtime_keys()


def needs_translation(text: str) -> bool:
    """Whether a key holds language at all: "n A", "SEM" or "Tukey HSD" are
    the same in English, but are kept in the catalogue all the same so the
    check stays simple - a missing key is always a mistake."""
    return any(ch.isalpha() for ch in text)


def main() -> int:
    from plotea import i18n

    path = i18n.catalogue_path("en")
    try:
        with open(path, encoding="utf-8") as handle:
            catalogue = json.load(handle)
    except (OSError, ValueError):
        catalogue = {}
    keys = {k for k in all_keys() if needs_translation(k)}
    missing = sorted(k for k in keys if not catalogue.get(k))
    unused = sorted(k for k in catalogue if k not in keys)
    print(f"{len(keys)} clés, {len(missing)} sans traduction, "
          f"{len(unused)} inutilisées")
    if "--update" in sys.argv:
        for key in missing:
            catalogue.setdefault(key, "")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(dict(sorted(catalogue.items())), handle,
                      ensure_ascii=False, indent=1)
            handle.write("\n")
        print("écrit", path)
    else:
        for key in missing:
            print("  manque :", repr(key))
        for key in unused:
            print("  inutile :", repr(key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
