"""The analysis report: what is on paper is what was on screen.

Someone will read a p-value on it months later, away from Plotea. So every
number is compared with the Analyses panel's, warnings must not be lost on
the way, the data attached must be the data analysed - checked through the
fingerprint printed beside them - and what was asked to stay out must be
nowhere in the file.
"""
import base64
import hashlib
import io
import re
from datetime import datetime, timezone
from html import unescape

import numpy as np
import pandas as pd
import pytest
from conftest import app
from PyQt6.QtGui import QDesktopServices, QImage
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from plotea.core import analysis_report, demo, results
from plotea.core.dataset import Dataset
from plotea.core.methods import methods_text
from plotea.core.panel import Panel
from plotea.core.plotspec import PlotSpec
from plotea.core.project import Project
from plotea.ui.dialogs import AnalysisReportDialog
from plotea.ui.pdf import pdf_bytes

WHEN = datetime(2026, 3, 4, 15, 30, tzinfo=timezone.utc)


def project_of(*tables, name="Étude <pilote> & suite") -> Project:
    project = Project(name=name)
    for ds in tables:
        project.add_dataset(ds)
        project.add_plot(PlotSpec(name=ds.name, dataset=ds.name,
                                  **ds.meta["plot"]))
    return project


def text(page: str) -> str:
    """What a reader sees of the page."""
    page = re.sub(r"<style>.*?</style>", "", page, flags=re.S)
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", page)))


def built(project, **options):
    return analysis_report.build(project, project.plots, project.panels,
                                 when=WHEN, **options)


# --------------------------------------------------------------------------
# The same numbers
# --------------------------------------------------------------------------
@pytest.mark.parametrize("label", list(demo.EXAMPLES))
def test_every_example_reports_what_its_panel_shows(label):
    project = project_of(demo.EXAMPLES[label]())
    spec, ds = project.plots[0], project.datasets[0]
    _png, _width, info = analysis_report.draw(spec, ds.df)
    seen = text(built(project).html())
    for _title, rows, _key in results.tables(info):
        for row in rows:
            for key, value in row.items():
                assert results.cell(value, key).strip() in seen, (key, value)
    for line in results.headline(info, spec):
        assert re.sub(r"\s+", " ", line).strip() in seen
    for code in ("fr", "en"):
        assert methods_text(spec, info, code) in seen


def test_the_panel_and_the_report_read_the_same_tables(window):
    window.load_example("Viabilité cellulaire (barres, stats)")
    app.processEvents()
    window._render_now()
    table = window.stats_panel.tests
    shown = [[table.item(r, c).text() for c in range(table.columnCount())]
             for r in range(table.rowCount())]
    spec = window.current_spec()
    page = analysis_report.build(window.project, [spec]).html()
    for row in shown:
        cells = "".join(rf"<td[^>]*>(?:<b>)?{re.escape(c)}(?:</b>)?</td>"
                        for c in map(_escaped, row))
        assert re.search(cells, page), row


def _escaped(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;")


def test_a_p_value_too_small_is_not_written_zero():
    assert results.cell(0.0, "p ajusté") == "<1e-10"
    assert results.cell(0.0, "Statistique") == "0"
    seen = text(built(project_of(demo.viability())).html())
    assert "<1e-10" in seen


@pytest.mark.parametrize("noise", [0.0, 3.3306690738754696e-16, 9e-11])
@pytest.mark.parametrize("test", ["welch_anova", "anova_tukey"])
def test_rounding_noise_is_not_a_p_value(monkeypatch, noise, test):
    """What scipy leaves of a tiny p depends on the processor."""
    import scipy.stats as sps

    from plotea.core import stats as st

    st._range_sf.cache_clear()
    real = sps.studentized_range.sf
    monkeypatch.setattr(sps.studentized_range, "sf", lambda *a, **k: (
        lambda p: np.where(p < 1e-10, noise, p)[()])(np.asarray(
            real(*a, **k))))
    groups = {"a": [1.0, 1.1, 0.9, 1.05] * 3, "b": [9.0, 9.1, 8.9, 9.05] * 3,
              "c": [1.0, 1.2, 0.8, 1.15] * 3}
    found = {(c.a, c.b): c for c in st.pairwise(groups, test=test)}
    assert found["a", "b"].p == found["a", "b"].p_adj == 0.0
    assert results.cell(found["a", "b"].p, "p ajusté") == "<1e-10"
    assert found["a", "c"].p > 0.5
    st._range_sf.cache_clear()


def test_warnings_are_on_the_report():
    ds = demo.reported()
    project = project_of(ds)
    project.plots[0].stats_test = "mannwhitney"
    seen = text(built(project).html())
    assert "Avertissements" in seen and "demande les mesures" in seen


def test_the_settings_are_those_the_plot_reads():
    project = project_of(demo.viability())
    spec = project.plots[0]
    spec.x, spec.event_col = "Réplicat", "Lignée"      # left by another type
    _png, _width, info = analysis_report.draw(spec, project.datasets[0].df)
    pairs = dict(analysis_report.settings(spec, info))
    assert pairs["Grouper par"] == "Traitement"
    assert pairs["Test"] == "Test recommandé : ANOVA de Welch"
    assert pairs["Plan expérimental"] == "Groupes indépendants"
    assert "Axe X" not in pairs and "Événement (1/0)" not in pairs


@pytest.mark.parametrize("test, applied", [
    ("auto", False), ("anova_tukey", False), ("welch", True),
    ("kruskal_dunn", True)])
def test_a_correction_is_only_named_when_it_was_applied(test, applied):
    """Games-Howell and Tukey correct themselves: "Holm" beside them, the
    menu's choice, was in the report and never in the p-values."""
    project = project_of(demo.viability())
    spec = project.plots[0]
    spec.stats_test = test
    _png, _width, info = analysis_report.draw(spec, project.datasets[0].df)
    assert bool(dict(analysis_report.settings(spec, info))["Correction"]) \
        is applied
    assert applied is any(c.p != c.p_adj for c in info.comparisons)
    page = text(built(project).html())
    assert ("Correction Holm" in page) is applied


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------
def attached(page: str) -> list[bytes]:
    return [base64.b64decode(b) for b in re.findall(
        r'href="data:text/csv;charset=utf-8;base64,([^"]+)"', page)]


def test_the_data_attached_are_the_data_analysed():
    ds = demo.viability()
    page = built(project_of(ds)).html()
    (content,) = attached(page)
    pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(content)), ds.df)
    assert hashlib.sha256(content).hexdigest() in page


def test_one_value_changed_changes_the_fingerprint():
    ds = demo.viability()
    before = analysis_report.fingerprint(analysis_report.csv_bytes(ds.df))
    again = analysis_report.csv_bytes(demo.viability().df)
    assert analysis_report.fingerprint(again) == before
    ds.df.iloc[3, 2] += 1e-9
    assert analysis_report.fingerprint(
        analysis_report.csv_bytes(ds.df)) != before


def test_data_left_out_are_nowhere_in_the_file():
    ds = demo.paired()
    project = project_of(ds)
    kept, bare = built(project), built(project, with_data=False)
    assert "P07" in kept.html() and str(ds.df["Avant"][6]) in kept.html()
    # the picture is left out: its encoding holds any three letters
    readable = re.sub(r"base64,[A-Za-z0-9+/=]+", "", bare.html())
    assert len(readable) < len(bare.html()) and "Méthodes" in readable
    assert "P07" not in readable and not bare.data
    assert not attached(bare.html())
    content = analysis_report.csv_bytes(ds.df)
    assert analysis_report.fingerprint(content) in bare.html()


def test_the_original_file_is_named_not_located(tmp_path):
    folder = tmp_path / "Dossier confidentiel"
    folder.mkdir()
    path = folder / "mesures.csv"
    path.write_bytes(b"x")
    ds = demo.viability()
    ds.source, ds.sheet = str(path), "Feuille 2"
    page = built(project_of(ds)).html()
    assert "mesures.csv (Feuille 2)" in page
    assert "confidentiel" not in page
    assert hashlib.sha256(b"x").hexdigest() in page
    path.unlink()                                  # gone since: still named
    assert "mesures.csv (Feuille 2)" in built(project_of(ds)).html()


def test_a_long_table_is_cut_on_paper_and_whole_when_attached():
    count = analysis_report.MAX_ROWS + 50
    ds = Dataset("Longue", pd.DataFrame({
        "G": ["a", "b"] * (count // 2), "V": range(count)}),
        meta={"plot": {"plot_type": "box", "group": "G", "y": ["V"]}})
    report = built(project_of(ds))
    assert f"{analysis_report.MAX_ROWS} premières lignes sur {count}" in \
        text(report.html())
    assert f"<td>{count - 1}</td>" not in report.body
    (content,) = attached(report.html())
    assert len(pd.read_csv(io.BytesIO(content))) == count


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------
def test_names_cannot_break_or_inject_into_the_page():
    ds = Dataset("<script>x</script>", pd.DataFrame({
        "<b>G</b>": ["a<i>", "b&"] * 3, 'V"': [1.0, 2, 3, 4, 5, 6]}))
    ds.meta["plot"] = {"plot_type": "bar", "group": "<b>G</b>",
                       "y": ['V"']}
    page = built(project_of(ds)).html()
    assert "<script>" not in page and "<b>G</b>" not in page
    assert "a&lt;i&gt;" in page


def test_the_page_stands_on_its_own():
    project = project_of(demo.viability(), demo.survival())
    project.add_panel(Panel(name="Figure 1",
                            plots=[s.name for s in project.plots]))
    page = built(project).html()
    sources = re.findall(r'(?:src|href)="([^"]{0,30})', page)
    assert sources and all(s.startswith("data:") for s in sources)
    pictures = re.findall(r"data:image/png;base64,([^\"]+)", page)
    assert len(pictures) == 3
    assert all(not QImage.fromData(base64.b64decode(p)).isNull()
               for p in pictures)
    assert "2026-03-04 15:30" in page


def test_a_figure_keeps_its_printed_size():
    project = project_of(demo.viability())
    spec = project.plots[0]
    spec.span, spec.width_mm, spec.height_mm = "custom", 80.0, 60.0
    png, width, _info = analysis_report.draw(spec, project.datasets[0].df)
    assert 72 < width <= 81
    # trimmed of its blank edge: the picture's own width, or it is stretched
    assert width == pytest.approx(
        QImage.fromData(png).width() / analysis_report.DPI * 25.4)
    assert width != 80.0
    (shown,) = re.findall(r'width="(\d+)"', built(project).body)
    assert int(shown) == round(width / 25.4 * 96)


def test_the_pdf_has_its_pages_and_its_figures(qapp):
    project = project_of(demo.viability(), demo.dose_response())
    content = pdf_bytes(built(project))
    assert content.startswith(b"%PDF-") and b"%%EOF" in content[-64:]
    pages = len(re.findall(rb"/Type\s*/Page\b", content))
    assert 3 <= pages <= 12
    assert len(re.findall(rb"/Subtype\s*/Image", content)) >= 2
    fewer = pdf_bytes(built(project, with_data=False))
    assert len(re.findall(rb"/Type\s*/Page\b", fewer)) < pages


def test_no_title_is_left_alone_at_the_foot_of_a_page(qapp):
    from PyQt6.QtCore import QSizeF
    from PyQt6.QtGui import QTextDocument

    from plotea.ui.pdf import _keep_titles

    for lines in range(20, 60, 3):
        document = QTextDocument()
        document.setPageSize(QSizeF(500, 600))
        document.setHtml("<p>x</p>" * lines + "<h3>Titre</h3><p>Suite</p>"
                         + "<h3>Autre</h3><table><tr><td>a</td></tr></table>")
        _keep_titles(document, 600)
        layout, block = document.documentLayout(), document.begin()
        while block.isValid():
            if block.blockFormat().headingLevel():
                top = layout.blockBoundingRect(block).top()
                then = layout.blockBoundingRect(block.next()).top()
                assert int(top // 600) == int(then // 600), lines
            block = block.next()


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
@pytest.fixture
def saving(monkeypatch, tmp_path):
    """The report asked for from the menu, and what became of it."""
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(
        lambda url: opened.append(url.toLocalFile()) or True))

    def run(window, name, kind="", everything=False, data=True):
        def accept(dialog):
            if everything:
                dialog.cmb_scope.setCurrentIndex(1)
            dialog.chk_data.setChecked(data)
            return AnalysisReportDialog.DialogCode.Accepted
        monkeypatch.setattr(AnalysisReportDialog, "exec", accept)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(
            lambda *a, **k: (str(tmp_path / name) if name else "", kind)))
        window.a_analysis_report.trigger()
        return sorted(p.name for p in tmp_path.iterdir()), opened
    return run


def test_from_the_menu_to_a_pdf_and_a_page(window, saving, tmp_path):
    window.load_example("Viabilité cellulaire (barres, stats)")
    window.project.dirty = False
    files, opened = saving(window, "essai")
    assert files == ["essai.pdf"]
    assert (tmp_path / "essai.pdf").read_bytes().startswith(b"%PDF-")
    files, opened = saving(window, "page", "Page HTML autonome (*.html)")
    assert files == ["essai.pdf", "page.html"] and len(opened) == 2
    assert window.project.dirty is False          # nothing was changed


def test_the_whole_project_or_the_plot_on_screen(window, saving, tmp_path):
    window.load_example("Essai de survie (Kaplan-Meier)")
    window.new_plot()
    window.new_panel()
    names = [s.name for s in window.project.plots]
    window.tabbar.setCurrentIndex(0)
    saving(window, "un.html")
    saving(window, "tout.html", everything=True)
    one, whole = (text((tmp_path / n).read_text(encoding="utf-8"))
                  for n in ("un.html", "tout.html"))
    assert f"1. {names[0]}" in one and "2. " + names[1] not in one
    assert f"2. {names[1]}" in whole and "3. Figure 1" in whole
    # a composite figure brings the analysis of what it shows
    window.tabbar.setCurrentIndex(2)
    saving(window, "composite.html", data=False)
    page = text((tmp_path / "composite.html").read_text(encoding="utf-8"))
    assert f"1. {names[0]}" in page and f"2. {names[1]}" in page
    assert "3. Figure 1" in page


def test_a_report_that_cannot_be_written_says_so(window, saving, tmp_path,
                                                 monkeypatch):
    (tmp_path / "garde.html").write_text("ancien")
    said = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(
        lambda *a, **k: said.append(a[2])))
    monkeypatch.setattr(analysis_report, "build",
                        lambda *a, **k: 1 / 0)
    files, opened = saving(window, "garde.html")
    assert said and "division" in said[0] and not opened
    assert (tmp_path / "garde.html").read_text() == "ancien"
    assert app.overrideCursor() is None


def test_calling_it_off_writes_nothing(window, saving):
    assert saving(window, "") == ([], [])
