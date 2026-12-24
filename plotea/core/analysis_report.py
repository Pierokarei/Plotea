"""The analysis report: everything a figure rests on, in one document.

For a lab notebook, a co-author or a reviewer: the figure, how it was set,
every table of results, the Methods paragraph, the versions of the software,
and the data themselves with their fingerprint - so that a figure can be
traced back to numbers, and those numbers recognised years later.

Built from the project, not from the screen: each plot is drawn again, and
its results are those the Analyses panel reads (core.results). The HTML
stands on its own, with the data to download; the PDF is the same document,
laid out by the interface.
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from html import escape

from matplotlib.figure import Figure

from ..i18n import language, tr
from . import export, panel, plotting, report, results
from .enums import (
    CORRECTION,
    DESIGN,
    FIT_WEIGHT,
    OUTLIER_METHOD,
    REPEATED,
    STATS_MODE,
    STATS_TEST,
    SUMMARY_KIND,
    VOLCANO_EFFECT,
    VOLCANO_TEST,
)
from .methods import SELF_CORRECTING, methods_text
from .plotspec import PLOT_TYPES, PlotSpec
from .themes import get_theme

#: Rows of a table printed in full. Beyond, the first ones and a word: the
#: whole table is attached to the HTML, and its fingerprint covers it all.
MAX_ROWS = 500

#: Figures inside the report: sharp in print, and a file one can e-mail.
DPI = 300

#: Widest figure on an A4 page with its margins, in mm.
PAGE_MM = 175.0

STYLE = """
body { font-family: Arial, Helvetica, sans-serif; font-size: 12px;
       color: #1c2430; margin: 24px auto; max-width: 760px; }
h1 { font-size: 21px; margin: 0 0 4px 0; }
h2 { font-size: 16px; margin: 26px 0 6px 0; color: #1f4fb0; }
h3 { font-size: 13px; margin: 14px 0 4px 0; }
p { margin: 4px 0 6px 0; }
table { margin: 2px 0 8px 0; }
th { background-color: #eaeef5; text-align: left; font-size: 10px; }
td { font-size: 10px; }
pre { font-family: Menlo, Consolas, monospace; font-size: 10px; }
.quiet { color: #5c6675; font-size: 10px; }
.warn { color: #9a4a00; }
"""


@dataclass
class Report:
    """The document, its figures and its tables, before a format is chosen."""

    title: str
    body: str
    images: dict = field(default_factory=dict)       # name -> PNG bytes
    data: dict = field(default_factory=dict)         # name -> CSV bytes

    def html(self) -> str:
        """One file that stands on its own: figures and data inside."""
        body = self.body
        for name, png in self.images.items():
            body = body.replace(f'src="{name}"', 'src="data:image/png;base64,'
                                + base64.b64encode(png).decode() + '"')
        links = "".join(
            f'<p><a download="{escape(_file_name(name))}.csv" href="data:'
            f"text/csv;charset=utf-8;base64,{base64.b64encode(csv).decode()}"
            f'">{escape(tr("Télécharger {name} (CSV)").format(name=name))}'
            "</a></p>" for name, csv in self.data.items())
        return (f'<!DOCTYPE html>\n<html lang="{language()}"><head>'
                f'<meta charset="utf-8"><title>{escape(self.title)}</title>'
                f"<style>{STYLE}</style></head><body>{body}{links}"
                "</body></html>\n")

    def printable(self) -> str:
        """The same for a layout engine that is given the images apart."""
        # the page has its margins: the body's would be added to them
        return (f"<html><head><style>{STYLE}\nbody {{ margin: 0; }}"
                f"</style></head><body>{self.body}</body></html>")


def _file_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_" else "_"
                   for c in name).strip() or "table"


# --------------------------------------------------------------------------
# Pieces
# --------------------------------------------------------------------------
def _table(rows: list[dict], strong: str = "") -> str:
    """Rows as the Analyses panel shows them."""
    keys = list(rows[0])
    lines = ["<tr>" + "".join(f"<th>{escape(tr(k))}</th>" for k in keys)
             + "</tr>"]
    for row in rows[:MAX_ROWS]:
        cells = []
        for key in keys:
            value = row.get(key)
            text = escape(results.cell(value, key))
            if key == strong and isinstance(value, float) and value < 0.05:
                text = f"<b>{text}</b>"
            side = ' align="right"' if isinstance(value, (int, float)) else ""
            cells.append(f"<td{side}>{text}</td>")
        lines.append("<tr>" + "".join(cells) + "</tr>")
    more = "" if len(rows) <= MAX_ROWS else (
        '<p class="quiet">' + escape(tr(
            "Les {shown} premières lignes sur {count} : le tableau entier "
            "s'exporte depuis le panneau Analyses.").format(
                shown=MAX_ROWS, count=len(rows))) + "</p>")
    return _framed(lines) + more


def _framed(lines: list[str]) -> str:
    # attributes, not CSS: Qt's layout engine only draws these
    return ('<table border="1" cellspacing="0" cellpadding="3" '
            'style="border-collapse: collapse; border-color: #c5ccd8;">'
            + "".join(lines) + "</table>")


def _pairs(pairs: list[tuple[str, str]]) -> str:
    return _framed([f"<tr><th>{escape(label)}</th><td>{escape(value)}</td>"
                    "</tr>" for label, value in pairs if value])


def settings(spec: PlotSpec, info) -> list[tuple[str, str]]:
    """What the plot was drawn from, and what was asked of the statistics:
    only what this type of plot reads."""
    t = spec.plot_type
    pairs = [(tr("Type de graphique"), tr(PLOT_TYPES.get(t, t)))]
    if spec.is_xy or t == "survival":
        pairs.append((tr("Axe X"), spec.x))
    if t != "survival":
        pairs.append((tr("Valeurs Y"), ", ".join(spec.y)))
    pairs.append((tr("Grouper par"), spec.group))
    if t in ("bar", "contingency", "heatmap", "volcano"):
        pairs.append((tr("Sous-groupe"), spec.subgroup))
    if spec.is_xy:
        pairs.append((tr("Colonnes d'erreur"), ", ".join(spec.error_cols)))
        if info.fits and spec.fit_weight != "none":
            pairs.append((tr("Pondération"),
                          tr(FIT_WEIGHT.label(spec.fit_weight))))
    if t == "parts":
        pairs.append((tr("Répartition attendue"), (
            spec.parts_expected or tr("(parts égales)"))
            if spec.parts_test else ""))
    if t == "volcano":
        pairs += [(tr("Test"), tr(VOLCANO_TEST.label(spec.volcano_test))),
                  (tr("Correction"),
                   tr(CORRECTION.label(spec.volcano_correction))),
                  (tr("Effet montré"),
                   tr(VOLCANO_EFFECT.label(spec.volcano_effect))),
                  (tr("Effet minimal"),
                   f"{spec.volcano_min:g}" if spec.volcano_min else "")]
    if t == "survival":
        pairs.append((tr("Événement (1/0)"), spec.event_col))
        if info.cox:
            pairs += [(tr("Régression de Cox"),
                       ", ".join(t.name for t in info.cox.terms)),
                      (tr("Stratifier par"), info.cox.strata)]
    if spec.uses_summary:
        pairs += [(tr("Moyennes déjà calculées"), " - ".join(
                      x for x in (spec.summary_err, spec.summary_low
                                  if spec.uses_limits else "", tr(SUMMARY_KIND.label(
                          spec.summary_kind))) if x)),
                  (tr("Effectif (n)"), spec.summary_n)]
    if spec.is_categorical and not spec.uses_summary:
        method = tr(OUTLIER_METHOD.label(spec.outlier_method))
        if spec.outlier_method == "rout":
            method += f" (Q = {spec.outlier_q:g} %)"
        pairs.append((tr("Valeurs aberrantes"), method))
    if spec.stats_enabled and spec.is_categorical:
        test = tr(STATS_TEST.label(spec.stats_test))
        if spec.stats_test == "auto" and info.test_used:
            test += f" : {tr(STATS_TEST.label(info.test_used))}"
        design = "paired" if t == "paired" else spec.design
        mode = tr(STATS_MODE.label(spec.stats_mode))
        if spec.stats_mode == "vs_control":
            mode += f" ({spec.stats_control})"
        # the correction chosen is not applied by a test that has its own,
        # nor to a single comparison: written here, it would be believed
        applied = (len(info.comparisons) > 1
                   and info.comparisons[0].test not in SELF_CORRECTING)
        pairs += [(tr("Plan expérimental"), tr(DESIGN.label(design))),
                  (tr("Test"), test), (tr("Comparaisons"), mode),
                  (tr("Correction"), tr(CORRECTION.label(
                      spec.stats_correction)) if applied else ""),
                  (tr("Sujets") if spec.is_nested else tr("Appariement"),
                   spec.stats_pair_by),
                  (tr("Mêmes sujets dans"), tr(REPEATED.label(
                      spec.repeated_factor)) if info.mixed
                   and spec.subgroup else "")]
    return pairs


def _png(figure: Figure) -> tuple[bytes, float]:
    """The figure as exported, and its width in mm once trimmed."""
    png = export.figure_to_png_bytes(figure, dpi=DPI)
    pixels = int.from_bytes(png[16:20], "big")      # PNG's own header
    return png, pixels / DPI * 25.4


def draw(spec: PlotSpec, df) -> tuple[bytes, float, object]:
    """The figure at its printed size: (PNG, width in mm, RenderInfo)."""
    theme = get_theme(spec.theme)
    size = ((spec.width_mm / 25.4, spec.height_mm / 25.4)
            if spec.span == "custom" else theme.figsize(spec.span))
    figure = Figure(figsize=size)
    info = plotting.render(figure, spec, df)
    return *_png(figure), info


def _image(name: str, width_mm: float) -> str:
    pixels = round(min(width_mm, PAGE_MM) / 25.4 * 96)
    return f'<p><img src="{name}" width="{pixels}"></p>'


def _plot(spec: PlotSpec, ds, number: int, out: Report) -> str:
    png, width, info = draw(spec, ds.df)
    name = f"figure-{number}.png"
    out.images[name] = png
    parts = [f"<h2>{number}. {escape(spec.name)}</h2>", _image(name, width),
             '<p class="quiet">' + escape(tr("Table : {name}").format(
                 name=ds.name)) + "</p>"]
    if info.warnings:
        # said on the document as on the screen: a report that kept quiet
        # about them would look sounder than the analysis
        parts += [f"<h3>{escape(tr('Avertissements'))}</h3>"] + [
            f'<p class="warn">{escape(str(w))}</p>' for w in info.warnings]
    lines = results.headline(info, spec)
    advice = info.recommendation
    found = results.tables(info)
    if lines or found or info.fits:
        parts.append(f"<h3>{escape(tr('Résultats'))}</h3>")
    parts += [f"<p>{escape(line)}</p>" for line in lines]
    if advice:
        parts.append(f"<p><b>{escape(advice['title'])}</b><br>"
                     f"{escape(advice['body'])}</p>")
        note = results.diagnostics(info)
        if note:
            parts.append(f'<p class="quiet">{escape(note)}</p>')
    for title, rows, strong in found:
        parts += [f"<h3>{escape(tr(title))}</h3>", _table(rows, strong)]
    if info.fits:
        parts.append(f"<h3>{escape(tr('Ajustements'))}</h3>")
        parts += [f"<pre>{escape(block)}</pre>"
                  for block in results.fit_blocks(info)]
    parts += [f"<h3>{escape(tr('Réglages'))}</h3>",
              _pairs(settings(spec, info))]
    # both: a French lab often writes its article in English
    for code, title in (("fr", "Méthodes (français)"),
                        ("en", "Méthodes (anglais)")):
        parts += [f"<h3>{escape(tr(title))}</h3>",
                  f"<p>{escape(methods_text(spec, info, code))}</p>"]
    return "".join(parts)


def _composite(figure, number: int, specs: dict, frames: dict,
               out: Report) -> str:
    width, height = figure.size_mm()
    drawing = Figure(figsize=(width / 25.4, height / 25.4))
    info = panel.render_panel(drawing, figure, specs, frames)
    name = f"figure-{number}.png"
    out.images[name], width = _png(drawing)
    return "".join([
        f"<h2>{number}. {escape(figure.name)}</h2>", _image(name, width),
        "<p>", escape(tr("Figure composite : {names}").format(
            names=", ".join(n for n in figure.plots if n))), "</p>",
        *(f'<p class="warn">{escape(str(w))}</p>' for w in info.warnings)])


def csv_bytes(df) -> bytes:
    """A table as it is fingerprinted, and handed out: UTF-8, "\\n"."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def fingerprint(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _source(ds) -> tuple[str, str]:
    """(file name, its fingerprint today): the name alone, since a report is
    shown to others and a folder says where on whose computer."""
    path = str(ds.source or "")
    name = os.path.basename(path.replace("\\", "/"))
    try:
        with open(path, "rb") as handle:
            return name, fingerprint(handle.read())
    except OSError:
        return name, ""


def _value(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _data(ds, with_rows: bool, out: Report) -> str:
    content = csv_bytes(ds.df)
    name, original = _source(ds)
    sheet = f" ({ds.sheet})" if ds.sheet else ""
    parts = [f"<h3>{escape(ds.name)}</h3>", _pairs([
        (tr("Taille"), tr("{rows} lignes, {cols} colonnes").format(
            rows=len(ds.df), cols=len(ds.df.columns))),
        (tr("Empreinte (SHA-256)"), fingerprint(content)),
        (tr("Fichier d'origine"), name + sheet if name else ""),
        (tr("Empreinte du fichier, au moment du rapport"), original)])]
    if ds.notes:
        parts.append(f"<p>{escape(ds.notes)}</p>")
    if with_rows:
        out.data[ds.name] = content
        lines = ["<tr>" + "".join(f"<th>{escape(str(c))}</th>"
                                  for c in ds.df.columns) + "</tr>"]
        lines += ["<tr>" + "".join(f"<td>{escape(_value(v))}</td>"
                                   for v in row) + "</tr>"
                  for row in ds.df.head(MAX_ROWS).itertuples(index=False,
                                                             name=None)]
        parts.append(_framed(lines))
        if len(ds.df) > MAX_ROWS:
            parts.append('<p class="quiet">' + escape(tr(
                "Les {shown} premières lignes sur {count}. La table complète "
                "est jointe au rapport HTML.").format(
                    shown=MAX_ROWS, count=len(ds.df))) + "</p>")
    return "".join(parts)


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------
def build(project, plots: list[PlotSpec], composites: list = (),
          with_data: bool = True, when: datetime | None = None) -> Report:
    """The report on these plots, and these composite figures, of a project."""
    when = when or datetime.now().astimezone()
    name = tr(project.name)
    out = Report(tr("Rapport d'analyse - {name}").format(name=name), "")
    parts = [f"<h1>{escape(out.title)}</h1>", '<p class="quiet">', escape(
        tr("Établi le {date} avec Plotea {version}").format(
            date=when.strftime("%Y-%m-%d %H:%M %z").strip(),
            version=report.version())), "</p>"]
    tables, number = [], 0
    for spec in plots:
        ds = project.get_dataset(spec.dataset)
        if ds is None:
            parts.append(f'<h2>{escape(spec.name)}</h2><p class="warn">'
                         + escape(tr("Table introuvable : « {name} »").format(
                             name=spec.dataset)) + "</p>")
            continue
        number += 1
        parts.append(_plot(spec, ds, number, out))
        if ds not in tables:
            tables.append(ds)
    for figure in composites:
        number += 1
        parts.append(_composite(figure, number, project.specs_by_name(),
                                project.frames_by_name(), out))
    parts.append(f"<h2>{escape(tr('Données'))}</h2><p class=\"quiet\">"
                 + escape(tr(
        "L'empreinte identifie une table à la valeur près : la même "
        "empreinte, ce sont les mêmes données. Elle porte sur la table "
        "enregistrée en CSV (UTF-8).")) + "</p>")
    parts += [_data(ds, with_data, out) for ds in tables]
    parts += [f"<h2>{escape(tr('Logiciels'))}</h2>",
              f"<p>Plotea {escape(report.version())} - "
              f"{escape(report.system())}<br>{escape(report.libraries())}"
              "</p>"]
    out.body = "".join(parts)
    return out
