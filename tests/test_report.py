"""Reporting a problem: a useful report, on a public page, without the study.

The log of a real session speaks of patients' files and of columns: none of
it may reach the report. What is left must still serve, the form it fills
must exist, and the address must be one a browser can be given.
"""
import os
import re
import time
from urllib.parse import parse_qs, urlsplit

import pytest
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication

from plotea.core import diagnostics, report
from plotea.core.plotspec import PlotSpec
from plotea.ui.dialogs import LogDialog, ReportDialog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# What must not be published
# --------------------------------------------------------------------------
@pytest.mark.parametrize("line", [
    "FileNotFoundError: No such file: '/Users/jdupont/Études/Mme Dupont 2.csv'",
    "Ouverture impossible : dupont.plotea",
    "D:/labo/étude Dupont/résultats finaux.xlsx",
    r"C:\\Users\\jdupont\\Documents\\bras A.pzfx",
    r"OSError: [Errno 13] Permission denied: 'C:\\\\Users\\\\jdupont\\\\x.plotea'",
    'File "/home/jdupont/plotea/core/project.py", line 3, in load',
    r'File "C:\Users\J Dupont\Plotea\plotea\app.py", line 3, in main',
    "[10:00:00] Rendu de « Essai Dupont » (bar) : KeyError: 'Dupont'",
    "ValueError: could not convert string to float: 'Dupont, Marie'",
    'KeyError: "Dupont"',
    "PermissionError: [Errno 13] refusé : '/Volumes/labo/Dupont'",
    "Colonne introuvable : « Dupont »", "Column “Dupont” is missing",
])
def test_nothing_that_names_the_study_or_the_user_is_left(line):
    assert "dupont" not in report.private(line).lower(), report.private(line)


@pytest.mark.parametrize("line", [
    "AttributeError: 'NoneType' object has no attribute 'mean'",
    'File "/Applications/Plotea.app/plotea/core/stats.py", line 12, in f',
    "ZeroDivisionError: float division by zero",
    "TypeError: f() got an unexpected keyword argument 'ddof'"])
def test_what_names_the_program_stays(line):
    assert report.private(line) == line


def test_masking_keeps_the_kind_of_file_and_the_place_in_the_code():
    text = report.private('File "/Users/x/plotea/core/pzfx.py", line 9\n'
                          "PzfxError: /Users/x/essai A.pzfx")
    assert "plotea/core/pzfx.py" in text and "line 9" in text
    assert "<fichier .pzfx>" in text


def test_the_settings_say_nothing_the_user_wrote():
    spec = PlotSpec(name="Dupont", dataset="Dupont", title="Dupont",
                    xlabel="Dupont", y=["Dupont"], group="Dupont",
                    stats_control="Dupont", custom_colors={"Dupont": "#000"},
                    plot_type="bar", stats_enabled=True, error_type="sd",
                    notes="Dupont", design="independent")
    text = report.settings(spec, (48, 4))
    assert "dupont" not in text.lower()
    for said in ("plot_type=bar", "stats_enabled=True", "error_type=sd",
                 "design=independent", "table=48x4"):
        assert said in text


# --------------------------------------------------------------------------
# What helps
# --------------------------------------------------------------------------
@pytest.fixture
def log(monkeypatch):
    fresh = diagnostics.Log()
    monkeypatch.setattr(diagnostics, "LOG", fresh)
    return fresh


def fail(log, name, times=1):
    for _ in range(times):
        try:
            {}[name]
        except KeyError as exc:
            log.exception(f"Rendu de « {name} »", exc)


def test_the_last_errors_come_first_and_masked(log):
    fail(log, "Dupont", 7)
    log.record("Dernière", "ZeroDivisionError: float division by zero")
    text = report.technical()
    assert "dupont" not in text.lower().replace('fail(log, "dupont"', "")
    assert text.index("ZeroDivisionError") < text.index("KeyError")
    assert text.count("KeyError: ") >= report.MAX_ERRORS - 1
    assert text.count("Rendu de") == report.MAX_ERRORS - 1
    assert report.version() in text and "Python" in text and "Qt" in text
    assert "ZeroDivisionError" not in report.technical(with_errors=False)


def test_an_endless_error_is_cut_by_whole_lines(log):
    """Masking 100 000 characters froze the window for ten seconds; and a
    file name cut in two would no longer be masked."""
    log.record("Long", "début", "\n".join(
        [f"/Users/x/{'a' * 60}/Dupont {i}.csv" for i in range(3000)]
        + ["Dupont" * 20_000, "ZeroDivisionError: fin"]))
    started = time.perf_counter()
    text = report.errors()
    assert time.perf_counter() - started < 2
    assert len(text.splitlines()) < 2 * report.MAX_LINES + 5
    assert "début" in text and "ZeroDivisionError: fin" in text
    assert "Dupont" not in text


# --------------------------------------------------------------------------
# The address
# --------------------------------------------------------------------------
def fields(address: str) -> dict:
    assert re.fullmatch(r"[\x21-\x7e]+", address)
    return {k: v[0] for k, v in parse_qs(urlsplit(address).query,
                                         strict_parsing=True).items()}


WHAT = "Les barres « 100 % » & l'axe Y+1 = faux ?\nÀ #2 aussi"


def test_the_form_comes_back_as_it_was_written():
    address, rest = report.link(WHAT, "ligne 1\nligne 2")
    got = fields(address)
    assert rest == "" and address.startswith(report.NEW_ISSUE + "?")
    assert got["what"] == WHAT and got["log"] == "ligne 1\nligne 2"
    assert got["title"] == WHAT.replace("\n", " ")
    assert got["version"] == report.version()
    assert got["system"] == report.system()


@pytest.mark.parametrize("what, details", [
    (WHAT, "erreur é\n" * 500), ("é" * 3000, "court"),
    ("é" * 3000, "erreur é\n" * 500), ("", "z" * 5000)])
def test_what_does_not_fit_is_handed_back_never_lost(what, details):
    address, rest = report.link(what, details)
    assert len(address) <= report.MAX_URL
    got = fields(address)
    assert "presse-papiers" in got.get("log", "") + got.get("what", "")
    for part, key in ((what.strip(), "what"), (details.strip(), "log")):
        assert part in rest or got.get(key) == part


def test_the_form_on_github_has_the_fields_that_are_filled():
    """Text fields only: GitHub promises to fill no other."""
    with open(os.path.join(ROOT, ".github", "ISSUE_TEMPLATE",
                           report.TEMPLATE), encoding="utf-8") as handle:
        form = handle.read()
    kinds = {name: kind for kind, name in re.findall(
        r"- type: (\w+)\n    id: (\w+)", form)}
    filled = set(fields(report.link("a", "b")[0])) - {"template", "title"}
    assert filled == {"what", "version", "system", "language", "log"}
    for name in filled:
        assert kinds[name] in ("input", "textarea"), name


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
@pytest.fixture
def browser(monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(
        lambda url: opened.append(
            bytes(url.toEncoded()).decode("ascii")) or True))
    return opened


def test_the_report_is_read_before_it_leaves(qapp, browser, log):
    fail(log, "Dupont")
    dialog = ReportDialog(PlotSpec(plot_type="box"), (10, 2))
    assert "plot_type=box" in dialog.details.toPlainText()
    assert "Traceback" in dialog.details.toPlainText()
    dialog.chk_errors.setChecked(False)
    dialog.chk_plot.setChecked(False)
    assert "Traceback" not in dialog.details.toPlainText()
    assert "plot_type" not in dialog.details.toPlainText()
    dialog.what.setPlainText(WHAT)
    dialog.details.setPlainText("corrigé à la main")
    assert browser == []                      # nothing left on its own
    dialog.btn_open.click()
    got = fields(browser[0])
    assert (got["what"], got["log"]) == (WHAT, "corrigé à la main")
    dialog.deleteLater()


def test_a_long_report_is_put_on_the_clipboard(qapp, browser, log):
    fail(log, "a", 5)
    dialog = ReportDialog()
    assert not dialog.chk_plot.isEnabled()
    dialog.what.setPlainText("Ça plante")
    dialog.btn_open.click()
    assert "presse-papiers" in fields(browser[0])["log"]
    assert QApplication.clipboard().text() == \
        dialog.details.toPlainText().strip()
    assert "trop long" in dialog.info.text()
    dialog.deleteLater()


def test_without_a_browser_the_report_is_not_lost(qapp, monkeypatch, log):
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        staticmethod(lambda url: False))
    dialog = ReportDialog()
    dialog.what.setPlainText("Ça plante")
    dialog.btn_open.click()
    copied = QApplication.clipboard().text()
    assert "Ça plante" in copied and report.version() in copied
    assert report.NEW_ISSUE in dialog.info.text()
    dialog.deleteLater()


def test_the_help_menu_and_the_log_lead_to_it(window, monkeypatch):
    seen = []
    monkeypatch.setattr(ReportDialog, "exec", lambda self: seen.append(
        self.details.toPlainText()))
    window.load_example("Viabilité cellulaire (barres, stats)")
    window.a_report.trigger()
    assert "table=48x4" in seen[0] and "Viabilité" not in seen[0]
    dialog = LogDialog(window)
    dialog.btn_report.click()
    dialog.deleteLater()
    assert len(seen) == 2
