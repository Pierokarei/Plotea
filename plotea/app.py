"""Application bootstrap."""
from __future__ import annotations

import os
import sys
import traceback

from PyQt6.QtCore import (
    QEvent,
    QLibraryInfo,
    QLocale,
    Qt,
    QTimer,
    QTranslator,
)
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from .core import diagnostics
from .core.project import config_dir
from .i18n import tr
from .resources import app_icon
from .ui.main_window import APP_NAME, VERSION, MainWindow
from .ui.style import build_qss

#: Qt's own number format and dialog buttons, per interface language.
QT_LOCALES = {
    "fr": (QLocale.Language.French, QLocale.Country.France),
    "en": (QLocale.Language.English, QLocale.Country.UnitedStates),
}


def install_language(app: QApplication, language: str) -> list:
    """Make Qt's own texts and number formats follow the interface.

    Without this the standard buttons of a QMessageBox come out as "Save",
    "Discard" and "Cancel" in a French interface, and spin boxes use a
    decimal comma in an English one. Qt speaks English by itself, so only
    French needs a translator. The translators are returned because Qt
    drops one that nothing keeps a reference to.
    """
    for old in getattr(app, "_translators", []):
        app.removeTranslator(old)
    lang, country = QT_LOCALES.get(language, QT_LOCALES["fr"])
    QLocale.setDefault(QLocale(lang, country))
    kept = []
    if language == "fr":
        folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        for name in ("qtbase_fr", "qt_fr"):
            translator = QTranslator(app)
            if translator.load(name, folder):
                app.installTranslator(translator)
                kept.append(translator)
    app._translators = kept
    return kept


def install_french(app: QApplication) -> list:
    """Kept for the callers that only ever wanted French."""
    return install_language(app, "fr")


def choose_language(memory) -> str:
    """The interface language, in order of authority.

    PLOTEA_LANG (tests, scripts), then the choice made in the menu, then the
    system's own language: a French system starts in French, anything else
    in English, so nobody meets a first screen they cannot read.
    """
    from . import i18n

    forced = os.environ.get("PLOTEA_LANG", "")
    if forced in i18n.LANGUAGES:
        return forced
    chosen = memory.language()
    if chosen in i18n.LANGUAGES:
        return chosen
    system = QLocale.system().language()
    return "fr" if system == QLocale.Language.French else "en"


def steady_tooltips(app: QApplication):
    """Turn off the fade and slide Windows applies to tooltips.

    The effect outlives the pointer: the old bubble is still fading out over
    one button while another one is already asking for its own, which shows
    up as a tooltip that flickers, lags or lingers with the wrong text.
    """
    for effect in (Qt.UIEffect.UI_FadeTooltip, Qt.UIEffect.UI_AnimateTooltip):
        app.setEffectEnabled(effect, False)


def selftest_report(app: QApplication, window) -> list[str]:
    """What a packaged build cannot otherwise be asked about.

    Freezing drops what nothing imports and Python collects what nothing
    references; both failures are silent, so the smoke test states them out
    loud rather than only proving that a window appeared.
    """
    from .ui.widgets import _SectionTips

    lines = []
    fade = app.isEffectEnabled(Qt.UIEffect.UI_FadeTooltip)
    animate = app.isEffectEnabled(Qt.UIEffect.UI_AnimateTooltip)
    lines.append(f"infobulles : fondu={'on' if fade else 'off'} "
                 f"animation={'on' if animate else 'off'}")
    guard = getattr(window.data_panel, "_header_tips", None)
    lines.append("filtre d'en-tête : "
                 + ("actif" if isinstance(guard, _SectionTips) else "PERDU"))
    icons = getattr(window, "dock_icons", {})
    lines.append(f"glyphes de panneau : {len(icons)} fichiers")
    # a packaged build that lost its catalogues would fall back to French
    # without a word; say which language is in effect and how complete
    from . import i18n
    loaded = [f"{code}: {len(i18n.load_catalogue(code))}"
              for code in i18n.LANGUAGES if code != i18n.SOURCE]
    lines.append(f"langue : {i18n.language()} - traductions "
                 + ", ".join(loaded))
    lines.append(f"import Prism : {_prism_selftest()}")
    lines.append(f"certificats : {_certificates_selftest()}")
    lines.append(f"rapport PDF : {_report_selftest()}")
    lines.append(f"script Python : {_script_selftest()}")
    return lines


def _script_selftest() -> str:
    """Export a script and run it: the sources it copies from, and all it
    imports, have to be in the build."""
    try:
        from .core import demo, script
        from .core.plotspec import PlotSpec

        for ds in (demo.follow_up(), demo.standard_curve()):
            made = script.build(PlotSpec(**ds.meta["plot"]), ds.df, "essai")
            outcome = script.check(made, "essai")
            if not outcome.ok:
                return f"PERDU ({outcome.error or outcome.different[:3]})"
    except Exception as exc:
        return f"PERDU ({type(exc).__name__}: {exc})"
    return "ok"


def _report_selftest() -> str:
    """Lay a small analysis report out as a PDF: Qt's writer, its fonts and
    its PNG reader all have to be in the build."""
    try:
        from .core import analysis_report, demo
        from .core.plotspec import PlotSpec
        from .core.project import Project
        from .ui.pdf import pdf_bytes

        project = Project()
        ds = project.add_dataset(demo.reported())
        project.add_plot(PlotSpec(dataset=ds.name, **ds.meta["plot"]))
        content = pdf_bytes(analysis_report.build(project, project.plots))
    except Exception as exc:
        return f"PERDU ({type(exc).__name__}: {exc})"
    drawn = content.startswith(b"%PDF-") and b"/Image" in content
    return "ok" if drawn else "VIDE"


def _certificates_selftest() -> str:
    """The update check verifies GitHub's certificate against certifi's
    roots: a build that lost them would fail every check, silently.
    Nothing is asked of the network here."""
    try:
        import certifi

        from .core import updates
        updates._context()
        path = certifi.where()
        return "ok" if os.path.getsize(path) > 10_000 else "VIDES"
    except Exception as exc:
        return f"PERDUS ({type(exc).__name__}: {exc})"


def _prism_selftest() -> str:
    """Read a tiny .pzfx: the reader rests on an XML parser nothing else
    in the application uses, the kind of module a frozen build can lose."""
    import tempfile

    from .core import pzfx

    sample = ('<GraphPadPrismFile><Table TableType="OneWay"><Title>T</Title>'
              '<YColumn><Title>A</Title><Subcolumn><d>1</d><d>2</d>'
              '</Subcolumn></YColumn></Table></GraphPadPrismFile>')
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "selftest.pzfx")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(sample)
            tables = pzfx.read_pzfx(path).tables
    except Exception as exc:
        return f"PERDU ({type(exc).__name__}: {exc})"
    return "ok" if tables and len(tables[0].dataset.df) == 2 else "VIDE"


def offer_recovery(window) -> bool:
    """Offer the copy a session that ended badly left behind.

    Only reached when one exists: a normal exit and every real save remove
    it, so its mere presence means the previous run did not end on its own
    terms. Closing the dialog decides nothing and keeps the copy.
    """
    from PyQt6.QtWidgets import QMessageBox

    from .core import project as project_mod

    info = project_mod.recovery_info()
    if not info:
        return False
    path = info["path"]

    day, _sep, hour = (info.get("saved", "") or "").partition("T")
    when = tr("{day} à {hour}").format(day=day, hour=hour) if hour else day
    origin = info.get("origin") or tr("projet jamais enregistré")
    box = QMessageBox(window)
    box.setWindowTitle(APP_NAME)
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(tr("La session précédente ne s'est pas terminée normalement."))
    box.setInformativeText(
        tr("Une copie de secours de « {name} » a été enregistrée le {when}."
           "\n{origin}\n\nVoulez-vous la récupérer ?").format(
            name=info.get("name", tr("Projet")), when=when, origin=origin))
    recover = box.addButton(tr("Récupérer"), QMessageBox.ButtonRole.AcceptRole)
    box.addButton(tr("Supprimer la copie"),
                  QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(recover)
    box.exec()

    if box.clickedButton() is recover:
        return window.restore_recovery(info)
    if box.clickedButton() is not None:       # "Supprimer la copie"
        project_mod.clear_recovery(path)
        if not os.path.exists(path):
            return offer_recovery(window)     # another window left one too
    return False                              # closed: decide next time


def _excepthook(exc_type, exc, tb):
    """Keep the app alive when a slot raises: report instead of aborting."""
    traceback.print_exception(exc_type, exc, tb)
    diagnostics.LOG.record(
        "Exception non rattrapée", f"{exc_type.__name__}: {exc}",
        "".join(traceback.format_exception(exc_type, exc, tb)))
    try:
        from PyQt6.QtWidgets import QMessageBox
        window = QApplication.activeWindow()
        QMessageBox.warning(
            window, APP_NAME,
            tr("Une opération a échoué :\n\n{error}\n\n"
               "L'application continue de fonctionner. Pour nous aider à "
               "corriger ce problème : Aide > Signaler un problème."
               ).format(
                error=f"{exc_type.__name__}: {exc}"))
    except Exception:
        pass


class FileOpener:
    """The projects macOS asks Plotea to open, kept until it can."""

    def __init__(self):
        self.window = None
        self.waiting = []

    def receive(self, path: str):
        if path.lower().endswith(".plotea"):
            self.waiting.append(path)
            if self.window is not None:
                # not inside the event itself: opening may ask a question
                QTimer.singleShot(0, self.open_waiting)

    def serve(self, window):
        """The window is ready: give it what arrived before it."""
        self.window = window
        self.open_waiting()

    def open_waiting(self):
        if not self.waiting:
            return
        if QApplication.activeModalWidget() is not None:
            QTimer.singleShot(300, self.open_waiting)    # a dialog is open
            return
        # one window, one project: of several files, the last one
        path = self.waiting[-1]
        self.waiting.clear()
        self.window.raise_()
        self.window.activateWindow()
        if self.window.files.ask_to_keep_changes():
            self.window.load_project(path)


class Application(QApplication):
    """Qt's application, which also opens what macOS hands it.

    A project double-clicked in the Finder, or dropped on the Dock icon, is
    not passed on the command line: macOS sends an event, to the Plotea
    already running if there is one. Unanswered, the double-click did
    nothing at all.
    """

    # on the class: an event may arrive while Qt is still starting
    opener = FileOpener()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.FileOpen:
            self.opener.receive(event.file())
            return True
        return super().event(event)


def build(argv: list[str]) -> tuple:
    """Everything up to the event loop, as (application, window).

    Separate from main() so a test can inspect a real startup without
    entering a loop it would then have to get out of.
    """
    sys.excepthook = _excepthook
    try:
        diagnostics.use_file(config_dir())
    except Exception:              # a read-only install must still start
        pass
    QApplication.setAttribute(
        Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings, True)
    # Qt allows one application object per process; a test session, or an
    # embedding host, already has one.
    app = QApplication.instance() or Application(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(VERSION)
    app.setOrganizationName("Plotea")
    app.setStyle("Fusion")
    steady_tooltips(app)

    # before the first widget: every caption is read at construction
    from . import i18n
    from .ui.session import SessionMemory
    language = i18n.set_language(choose_language(SessionMemory()))
    install_language(app, language)
    app.setDesktopFileName("plotea")       # Wayland / GNOME task switcher
    app.setWindowIcon(app_icon())

    font = QFont()
    font.setPointSize(10 if sys.platform.startswith("win") else 11)
    app.setFont(font)
    app.setStyleSheet(build_qss(False))

    window = MainWindow()
    window.show()
    return app, window


def open_arguments(window, argv: list[str]) -> bool:
    """Open a .plotea given on the command line, and say so when it fails.

    Double-clicking a damaged project used to open an empty window with no
    explanation at all.
    """
    from .core.project import Project
    from .ui.widgets import may_unpack

    for arg in argv[1:]:
        if not arg.lower().endswith(".plotea"):
            continue
        if not may_unpack(window, arg):
            return False
        try:
            window.project = Project.load(arg)
        except Exception as exc:
            diagnostics.LOG.record("Ouverture au démarrage impossible",
                                   f"{type(exc).__name__}: {exc}", arg)
            window.statusBar().showMessage(
                tr("Ouverture impossible : {name} - détail dans Aide > Journal "
                   "des erreurs").format(name=os.path.basename(arg)), 10000)
            return False
        window._reload_all(0)
        window._update_title()
        window.files.tell_what_is_missing(arg)
        return True
    return False


def tear_down(app: QApplication, window) -> None:
    """Destroy the window while the application still exists.

    Left to the interpreter's exit, the two are destroyed in whatever order
    Python picks; when the application goes first, deleting the window
    touches freed memory and Windows ends the process with an access
    violation (0xC0000005) - after everything had gone well, and only now
    and then.
    """
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app, window = build(argv)

    if os.environ.get("PLOTEA_SELFTEST"):
        # Smoke test for packaged builds: prove the app starts, then leave
        # without entering the event loop.
        app.processEvents()
        report = selftest_report(app, window)
        for line in report:
            print(line)
        window.project.dirty = False
        window.close()
        tear_down(app, window)
        # said out loud is not enough: the release workflow reads the exit
        # code, and an archive that lost a part must not be published
        lost = [line for line in report if "PERDU" in line or "VIDE" in line]
        if lost:
            print(f"{APP_NAME} {VERSION} : parties perdues - "
                  + " ; ".join(lost))
            return 1
        print(f"{APP_NAME} {VERSION} démarré correctement")
        return 0

    offer_recovery(window)
    open_arguments(window, argv)
    if isinstance(app, Application):
        app.opener.serve(window)
    # here, not in the window: tests and the self-test never ask the network
    window.updates.on_startup()
    code = app.exec()
    tear_down(app, window)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
