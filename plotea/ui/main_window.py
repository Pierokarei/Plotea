"""Main window: assembles the data panel, canvas, inspector and stats dock."""
from __future__ import annotations

import copy
import os

from PyQt6.QtCore import QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QTabBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, i18n
from ..core import (
    analysis_report,
    demo,
    diagnostics,
    plotting,
    safefile,
    summary,
)
from ..core import export as export_mod
from ..core import project as project_mod
from ..core.dataset import empty_dataset
from ..core.history import Snapshot
from ..core.multiple import condition_of
from ..core.panel import Panel
from ..core.parts import looks_counted
from ..core.plotspec import PlotSpec
from ..core.project import Project, config_dir
from ..core.themes import THEMES
from ..i18n import tr
from ..resources import app_icon, write_dock_icons
from . import script_export
from .canvas import PlotCanvas
from .data_view import DataPanel
from .dialogs import (
    AboutDialog,
    AnalysisReportDialog,
    ExportDialog,
    ImportDialog,
    LogDialog,
    ReportDialog,
    TransformDialog,
)
from .editing import EditHistory
from .inspector import Inspector
from .panel_editor import PanelEditor
from .projects import ProjectFiles
from .session import SessionMemory
from .stats_view import StatsPanel
from .style import build_qss, palette_colors
from .updates import Banner, UpdateNotifier
from .widgets import (
    may_replace,
    may_unpack,
    refresh_icons,
    set_icon_color,
    tag_icon,
)

APP_NAME = "Plotea"
VERSION = __version__

#: The page for people coming from Prism, in each language of the interface.
PRISM_GUIDE = {
    "fr": "https://github.com/Pierokarei/Plotea/blob/main/docs/"
          "prism-vers-plotea.md",
    "en": "https://github.com/Pierokarei/Plotea/blob/main/docs/"
          "from-prism.md",
}

#: How each analysis is checked: method, reference, the test that holds it.
VALIDATION_PAGE = {
    "fr": "https://github.com/Pierokarei/Plotea/blob/main/docs/"
          "validation-statistique.md",
    "en": "https://github.com/Pierokarei/Plotea/blob/main/docs/"
          "statistical-validation.md",
}

#: How often the work in progress is copied beside the configuration. Two
#: minutes is the most a power cut may cost: often enough to go unnoticed,
#: rare enough that a large project is not written all day long.
AUTOSAVE_MS = 120_000


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.memory = SessionMemory()
        self.settings = self.memory.settings      # still used by the tests
        self.project = Project()
        self.dark = self.memory.dark()
        self.edits = EditHistory(self)
        self.files = ProjectFiles(self, APP_NAME)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(120)
        self._render_timer.timeout.connect(self._render_now)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(AUTOSAVE_MS)
        self._autosave_timer.timeout.connect(self.autosave)
        self._autosave_warned = False

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.resize(1520, 940)
        self.setDockOptions(QMainWindow.DockOption.AllowNestedDocks
                            | QMainWindow.DockOption.AllowTabbedDocks
                            | QMainWindow.DockOption.AnimatedDocks)

        self._prepare_stylesheet()
        self._build_central()
        self.updates = UpdateNotifier(self, self.update_banner)
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._label_dock_buttons()
        for dock in (self.dock_data, self.dock_inspector, self.dock_stats):
            # floating a panel rebuilds its title bar; re-label it there and
            # then rather than leave a button with no tooltip
            dock.topLevelChanged.connect(
                lambda _=False: self._label_dock_buttons())
        self.statusBar().showMessage(tr("Prêt"))
        self.apply_theme(self.dark)
        self._restore_layout()

        self._new_project(with_example=True)
        self._autosave_timer.start()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def _build_central(self):
        self.tabbar = QTabBar()
        self.tabbar.setExpanding(False)
        self.tabbar.setMovable(True)
        self.tabbar.setDrawBase(False)
        self.tabbar.setDocumentMode(True)
        self.tabbar.currentChanged.connect(self._on_tab_changed)
        self.tabbar.tabMoved.connect(self._on_tab_moved)
        self.tabbar.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.tabbar.customContextMenuRequested.connect(self._tab_menu)

        add = QToolButton()
        tag_icon(add, "plus")
        add.setToolTip(i18n.shortcuts(tr("Nouveau graphique (Ctrl+T)")))
        add.setAutoRaise(True)
        add.clicked.connect(self.new_plot)

        # The journal theme belongs to the graph on screen, so it sits on the
        # tab row rather than in the toolbar, where it was crowding out the
        # labels of the file actions.
        self.cmb_theme_quick = QComboBox()
        self.cmb_theme_quick.addItems(list(THEMES))
        self.cmb_theme_quick.setFixedWidth(126)
        self.cmb_theme_quick.setToolTip(
            tr("Thématique de journal du graphique courant"))
        self.cmb_theme_quick.currentTextChanged.connect(self.set_theme)
        lbl_theme = QLabel(tr("Thématique"))
        lbl_theme.setProperty("hint", True)

        bar = QWidget()
        from PyQt6.QtWidgets import QHBoxLayout
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(8, 6, 8, 0)
        bl.setSpacing(4)
        bl.addWidget(self.tabbar)
        bl.addWidget(add)
        bl.addStretch(1)
        bl.addWidget(lbl_theme)
        bl.addWidget(self.cmb_theme_quick)

        self.canvas = PlotCanvas()
        # a newer version, or the question whether to look for one
        self.update_banner = Banner()
        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.update_banner)
        lay.addWidget(bar)
        lay.addWidget(self.canvas, 1)
        self.setCentralWidget(central)

    def _build_docks(self):
        self.data_panel = DataPanel()
        self.data_panel.datasetChanged.connect(self._on_dataset_changed)
        self.data_panel.columnRenamed.connect(self._on_column_renamed)
        self.data_panel.renameTableRequested.connect(self.rename_table)
        self.data_panel.duplicateTableRequested.connect(self.duplicate_table)
        self.data_panel.deleteTableRequested.connect(self.delete_table)
        # the copy for undo is taken before the cells change, not after
        self.data_panel.aboutToEdit.connect(
            lambda: self._begin_edit("Modification des données", deep=True))
        self.data_panel.dataEdited.connect(
            lambda: self._begin_edit("Modification des données", deep=True))
        self.data_panel.dataEdited.connect(self.schedule_render)
        self.data_panel.told.connect(
            lambda note: self.statusBar().showMessage(note, 10000))
        self.data_panel.importRequested.connect(self.import_data)
        self.data_panel.addTableRequested.connect(self.add_table)
        self.data_panel.transformRequested.connect(self.transform_data)

        self.dock_data = QDockWidget(tr("Données"), self)
        self.dock_data.setObjectName("dock_data")
        self.dock_data.setWidget(self.data_panel)
        self.dock_data.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea,
                           self.dock_data)

        self.inspector = Inspector()
        # like the tables: the copy for undo is taken before the change
        self.inspector.aboutToChange.connect(
            lambda: self._begin_edit("Mise en forme"))
        self.inspector.changed.connect(self.schedule_render)
        self.inspector.datasetSwitched.connect(self._on_inspector_dataset)
        self.inspector.plotTypeChanged.connect(self._on_plot_type_changed)
        self.inspector.summaryAsked.connect(self._on_summary_asked)
        self.inspector.aucTableRequested.connect(self.compare_aucs)
        self.inspector.designAsked.connect(self.choose_analysis)
        self.panel_editor = PanelEditor()
        self.panel_editor.aboutToChange.connect(
            lambda: self._begin_edit("Figure composite"))
        self.panel_editor.changed.connect(self.schedule_render)
        self.panel_editor.renamed.connect(self._on_panel_renamed)

        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self.inspector)
        self.right_stack.addWidget(self.panel_editor)

        self.dock_inspector = QDockWidget(tr("Mise en forme"), self)
        self.dock_inspector.setObjectName("dock_inspector")
        self.dock_inspector.setWidget(self.right_stack)
        self.dock_inspector.setMinimumWidth(340)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,
                           self.dock_inspector)

        self.stats_panel = StatsPanel()
        self.dock_stats = QDockWidget(tr("Analyses"), self)
        self.dock_stats.setObjectName("dock_stats")
        self.dock_stats.setWidget(self.stats_panel)
        self.dock_stats.setMinimumHeight(150)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea,
                           self.dock_stats)
        self.resizeDocks([self.dock_stats], [210],
                         Qt.Orientation.Vertical)

    #: Tooltips of the title-bar buttons, translated where they are shown.
    DOCK_TIPS = {
        "qt_dockwidget_floatbutton":
            "Détacher le panneau dans sa propre fenêtre",
        "qt_dockwidget_closebutton":
            "Fermer le panneau (menu Affichage pour le rouvrir)",
    }

    def _label_dock_buttons(self):
        """Give the title-bar buttons the tooltip every other button has.

        Qt names them for screen readers but shows nothing on hover, so what
        they do - and that a closed panel comes back from the Affichage menu -
        is left to guesswork.
        """
        for dock in (self.dock_data, self.dock_inspector, self.dock_stats):
            for button in dock.findChildren(QAbstractButton):
                tip = self.DOCK_TIPS.get(button.objectName())
                if tip:
                    button.setToolTip(f"{tr(tip)} - {dock.windowTitle()}")

    def _act(self, text, slot, shortcut=None, icon=None, tip=""):
        action = QAction(text, self)
        if icon:
            tag_icon(action, icon)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.setToolTip(tip or text)
        action.triggered.connect(slot)
        return action

    def _build_actions(self):
        self.a_new = self._act(tr("Nouveau projet"), self.new_project, "Ctrl+N")
        self.a_open = self._act(tr("Ouvrir un projet..."), self.open_project,
                                "Ctrl+Shift+O", "open")
        self.a_import = self._act(tr("Importer des données..."), self.import_data,
                                  "Ctrl+O", "import",
                                  tr("Importer un fichier CSV ou Excel"))
        self.a_save = self._act(tr("Enregistrer"), self.save_project, "Ctrl+S",
                                "save")
        self.a_save_as = self._act(tr("Enregistrer sous..."), self.save_project_as,
                                   "Ctrl+Shift+S")
        self.a_versions = self._act(
            tr("Versions précédentes..."), lambda: self.files.show_versions(),
            tip=tr("Retrouver un état enregistré auparavant"))
        self.a_export = self._act(tr("Exporter la figure..."), self.export_figure,
                                  "Ctrl+E", "export",
                                  tr("SVG, PDF, PNG 600 dpi..."))
        self.a_export_all = self._act(tr("Exporter toutes les figures..."),
                                      self.export_all)
        self.a_analysis_report = self._act(
            tr("Rapport d'analyse..."), self.export_report,
            tip=tr("Figure, résultats, Méthodes et données en un document"))
        self.a_script = self._act(
            tr("Script Python..."), lambda: script_export.export_script(self),
            tip=tr("Le code qui refait la figure et ses tests à partir des "
                   "données"))
        self.a_quit = self._act(tr("Quitter"), self.close, "Ctrl+Q")

        self.a_undo = self._act(tr("Annuler"), self.undo, "Ctrl+Z")
        self.a_redo = self._act(tr("Rétablir"), self.redo, "Ctrl+Y")
        self.a_undo.setEnabled(False)
        self.a_redo.setEnabled(False)

        self.a_copy_png = self._act(tr("Copier la figure (PNG)"),
                                    lambda: self._copy(False),
                                    "Ctrl+Shift+C", "copy")
        self.a_copy_svg = self._act(tr("Copier la figure (SVG)"),
                                    lambda: self._copy(True))
        self.a_paste = self._act(tr("Coller des données"), self._paste_data)

        self.a_new_plot = self._act(tr("Nouveau graphique"), self.new_plot,
                                    "Ctrl+T", "plus")
        # "composite", not "table": the data panel already uses the table
        # glyph for its blank-table button and the two must not look alike.
        self.a_new_panel = self._act(tr("Nouvelle figure composite"),
                                     self.new_panel, "Ctrl+Shift+T",
                                     "composite",
                                     tr("Assembler plusieurs graphiques (A, B, C)"))
        # its own glyph: side by side with Copier, two sets of overlapping
        # sheets were indistinguishable
        self.a_dup_plot = self._act(tr("Dupliquer le graphique"),
                                    self.duplicate_plot, "Ctrl+D", "duplicate")
        self.a_rename_plot = self._act(tr("Renommer le graphique..."),
                                       self.rename_plot, "F2")
        self.a_del_plot = self._act(tr("Supprimer le graphique"),
                                    self.delete_plot, None, "trash")

        self.a_design = self._act(
            tr("Quelle analyse choisir ?..."), self.choose_analysis, None,
            None, tr("Quelques questions sur l'expérience, puis l'analyse "
                     "qui convient, expliquée"))
        self.a_power = self._act(
            tr("Combien de sujets ?..."), self.plan_size, None, None,
            tr("Le nombre de sujets à prévoir, la puissance d'une "
               "expérience, ou la plus petite différence détectable"))
        self.a_transform = self._act(tr("Transformer les données..."),
                                     self.transform_data, "Ctrl+M", "fit",
                                     tr("Normaliser, % du contrôle, log..."))
        self.a_save_preset = self._act(tr("Enregistrer le style courant..."),
                                       self.save_preset)
        self.a_reset_layout = self._act(tr("Réinitialiser la disposition"),
                                        self.reset_layout)
        self.a_dark = self._act(tr("Interface sombre"),
                                lambda: self.apply_theme(not self.dark))
        self.a_dark.setCheckable(True)
        self.a_dark.setChecked(self.dark)
        self.a_log = self._act(tr("Journal des erreurs..."), self.show_log)
        self.a_report = self._act(tr("Signaler un problème..."),
                                  self.report_problem)
        self.a_about = self._act(tr("À propos"), self.show_about)
        self.a_shortcuts = self._act(tr("Raccourcis clavier"), self.show_shortcuts)
        self.a_prism_guide = self._act(tr("Passer de Prism à Plotea"),
                                       self.show_prism_guide)
        self.a_validation = self._act(tr("Validation statistique"),
                                      self.show_validation)
        self.a_check_updates = self._act(
            tr("Rechercher une mise à jour..."),
            lambda: self.updates.check(manual=True))
        self.a_auto_updates = self._act(
            tr("Vérifier chaque jour s'il existe une nouvelle version"),
            lambda: self.updates.set_allowed(self.a_auto_updates.isChecked()))
        self.a_auto_updates.setCheckable(True)
        self.a_auto_updates.setChecked(bool(self.memory.update_checks()))

    def _build_menus(self):
        mb = self.menuBar()
        m_file = mb.addMenu(tr("&Fichier"))
        m_file.addAction(self.a_new)
        m_file.addAction(self.a_open)
        self.m_recent = m_file.addMenu(tr("Projets récents"))
        self.m_recent.aboutToShow.connect(self._fill_recent)
        m_file.addSeparator()
        m_file.addAction(self.a_import)
        m_examples = m_file.addMenu(tr("Jeux de données d'exemple"))
        for label in demo.EXAMPLES:
            m_examples.addAction(
                self._act(tr(label),
                          lambda _=False, name=label:
                          self.load_example(name)))
        m_file.addSeparator()
        m_file.addAction(self.a_save)
        m_file.addAction(self.a_save_as)
        m_file.addAction(self.a_versions)
        m_file.addSeparator()
        m_file.addAction(self.a_export)
        m_file.addAction(self.a_export_all)
        m_file.addAction(self.a_analysis_report)
        m_file.addAction(self.a_script)
        m_file.addSeparator()
        m_file.addAction(self.a_quit)

        m_data = mb.addMenu(tr("&Données"))
        m_data.addAction(self.a_import)
        m_data.addAction(self.a_transform)

        m_edit = mb.addMenu(tr("&Édition"))
        m_edit.addAction(self.a_undo)
        m_edit.addAction(self.a_redo)
        m_edit.addSeparator()
        m_edit.addAction(self.a_copy_png)
        m_edit.addAction(self.a_copy_svg)
        m_edit.addAction(self.a_paste)

        m_plot = mb.addMenu(tr("&Graphique"))
        m_plot.addAction(self.a_new_plot)
        m_plot.addAction(self.a_new_panel)
        m_plot.addAction(self.a_dup_plot)
        m_plot.addAction(self.a_rename_plot)
        m_plot.addSeparator()
        m_plot.addAction(self.a_design)
        m_plot.addAction(self.a_power)
        m_plot.addSeparator()
        m_plot.addAction(self.a_del_plot)

        m_style = mb.addMenu(tr("&Style"))
        m_theme = m_style.addMenu(tr("Thématique de journal"))
        for name, theme in THEMES.items():
            act = self._act(f"{name} - {tr(theme.description)}",
                            lambda _=False, n=name: self.set_theme(n))
            m_theme.addAction(act)
        m_style.addSeparator()
        m_style.addAction(self.a_save_preset)
        self.m_presets = m_style.addMenu(tr("Appliquer un style enregistré"))
        self.m_presets.aboutToShow.connect(self._fill_presets)

        m_view = mb.addMenu(tr("&Affichage"))
        m_view.addAction(self.dock_data.toggleViewAction())
        m_view.addAction(self.dock_inspector.toggleViewAction())
        m_view.addAction(self.dock_stats.toggleViewAction())
        m_view.addSeparator()
        m_view.addAction(self.a_reset_layout)
        m_view.addAction(self.a_dark)
        m_view.addSeparator()
        # "Langue / Language": whoever opens this menu may not read the
        # current interface, so the entry names itself in both
        self.m_language = m_view.addMenu("Langue / Language")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.language_actions = {}
        for code, name in i18n.LANGUAGES.items():
            action = self.m_language.addAction(name)
            action.setCheckable(True)
            action.setChecked(code == i18n.language())
            action.triggered.connect(
                lambda _=False, chosen=code: self.choose_language(chosen))
            group.addAction(action)
            self.language_actions[code] = action

        m_help = mb.addMenu(tr("&Aide"))
        m_help.addAction(self.a_prism_guide)
        m_help.addAction(self.a_validation)
        m_help.addAction(self.a_shortcuts)
        m_help.addAction(self.a_log)
        m_help.addAction(self.a_report)
        m_help.addSeparator()
        m_help.addAction(self.a_check_updates)
        m_help.addAction(self.a_auto_updates)
        m_help.addSeparator()
        m_help.addAction(self.a_about)

    def _build_toolbar(self):
        tb = QToolBar(tr("Principal"))
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(17, 17))
        for action in (self.a_import, self.a_open, self.a_save):
            tb.addAction(action)
        tb.addSeparator()
        tb.addAction(self.a_new_plot)
        tb.addAction(self.a_new_panel)
        tb.addAction(self.a_dup_plot)
        tb.addSeparator()
        tb.addAction(self.a_copy_png)
        tb.addAction(self.a_export)
        tb.addSeparator()

        self.a_new_plot.setIconText(tr("Nouveau"))
        self.a_new_panel.setIconText(tr("Composite"))
        self.a_dup_plot.setIconText(tr("Dupliquer"))
        self.a_import.setIconText(tr("Importer"))
        self.a_open.setIconText(tr("Ouvrir"))
        self.a_save.setIconText(tr("Enregistrer"))
        self.a_export.setIconText(tr("Exporter"))
        self.a_copy_png.setIconText(tr("Copier"))

        self.addToolBar(tb)

    # ------------------------------------------------------------------
    # project lifecycle
    # ------------------------------------------------------------------
    # -- project lifecycle (the work itself lives in ProjectFiles) ------
    def _new_project(self, with_example: bool = False):
        self.files.start_new(with_example)

    def new_project(self):
        self.files.new_project()

    def open_project(self):
        self.files.open_dialog()

    def load_project(self, path: str) -> bool:
        return self.files.load(path)

    def save_project(self):
        self.files.save()

    def save_project_as(self):
        self.files.save_as()

    def autosave(self) -> bool:
        return self.files.autosave()

    def _ask_to_keep_changes(self) -> bool:
        return self.files.ask_to_keep_changes()

    def restore_recovery(self, info: dict) -> bool:
        return self.files.restore_recovery(info)

    def _update_title(self):
        self.files.update_title()

    def _reload_all(self, select_plot: int = 0):
        """Rebuild every panel around the project that is now in place.

        Showing a project is not changing it: it stays modified or not, as
        it came. It used to be marked modified the moment it opened, and
        closing it untouched asked whether to save.
        """
        modified = self.project.dirty
        self.edits.clear()
        self.show_project_tables(select_plot)
        self._sync_tabs(select_plot)
        self._sync_inspector()
        self._render_timer.start()
        self.project.dirty = modified
        self._update_history_actions()

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def import_data(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Importer des données"), self.last_dir(),
            tr("Tableaux (*.csv *.txt *.tsv *.xlsx *.xlsm *.xls *.pzfx);;"
            "CSV (*.csv *.txt *.tsv);;Excel (*.xlsx *.xlsm *.xls);;"
            "GraphPad Prism (*.pzfx);;"
            "Tous les fichiers (*)"))
        if not path:
            return
        self._remember_dir(path)
        if os.path.splitext(path)[1].lower() in (".pzfx", ".prism"):
            self.import_prism(path)
            return
        if not may_unpack(self, path):
            return
        dlg = ImportDialog(path, self)
        if dlg.exec() != ImportDialog.DialogCode.Accepted or not dlg.datasets:
            return
        before = self._capture()
        first = None
        for ds in dlg.datasets:
            added = self.project.add_dataset(ds)
            first = first or added
        self.data_panel.set_datasets(self.project.datasets,
                                     self.project.datasets.index(first))
        spec = self.current_spec()
        if spec and first is not None:
            self._show_table(spec, first)
        self._sync_inspector()
        self.schedule_render()
        self._record("Import de données", before)
        self.statusBar().showMessage(
            tr("{count} table(s) importée(s)").format(count=len(dlg.datasets)), 4000)

    def import_prism(self, path: str) -> bool:
        """Every data table of a Prism file, each with the plot that suits it.

        Prism files hold tables already laid out for analysis, so there is
        nothing to ask: no separator, no header row. What could surprise -
        excluded values left out, table types Plotea cannot draw yet, the
        graphs that stay behind in Prism - is said once, at the end.
        """
        from ..core import pzfx

        name = os.path.basename(path)
        try:
            prism = pzfx.read_pzfx(path)
        except pzfx.PzfxError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return False
        except Exception as exc:          # a Prism version we have not met
            diagnostics.LOG.record("Import Prism impossible",
                                   f"{type(exc).__name__}: {exc}", path)
            QMessageBox.warning(self, APP_NAME, tr(
                "Impossible de lire {name}. Le détail est dans Aide > "
                "Journal des erreurs.").format(name=name))
            return False
        if not prism.tables:
            QMessageBox.information(self, APP_NAME, tr(
                "{name} ne contient aucun tableau de données.").format(
                    name=name) + "\n\n" + "\n".join(prism.notes))
            return False

        before = self._capture()
        theme = self.current_spec().theme if self.current_spec() else "Nature"
        first_table, first_plot = None, None
        for table in prism.tables:
            dataset = self.project.add_dataset(table.dataset)
            first_table = first_table or dataset
            if not table.plot:
                continue
            spec = self.project.add_plot(PlotSpec(
                name=dataset.name, dataset=dataset.name, theme=theme,
                **table.plot))
            if first_plot is None:
                first_plot = self.project.plots.index(spec)
        self.data_panel.set_datasets(self.project.datasets,
                                     self.project.datasets.index(first_table))
        self._sync_tabs(first_plot if first_plot is not None
                        else self.tabbar.currentIndex())
        self._record("Import Prism", before)

        plots = sum(1 for table in prism.tables if table.plot)
        lines = [tr("{tables} tableau(x) importé(s) de {name}, "
                    "{plots} graphique(s) créé(s).").format(
                        tables=len(prism.tables), name=name, plots=plots)]
        lines += prism.notes
        lines.append(tr("Les graphiques et analyses de Prism ne sont pas "
                        "repris : seules les données le sont."))
        QMessageBox.information(self, APP_NAME, "\n\n".join(lines))
        return True

    def add_table(self):
        before = self._capture()
        self.project.add_dataset(
            empty_dataset(f"Table {len(self.project.datasets) + 1}"))
        self.data_panel.set_datasets(self.project.datasets,
                                     len(self.project.datasets) - 1)
        self._record("Nouvelle table", before)

    def transform_data(self):
        ds = self.data_panel.current_dataset()
        if ds is None:
            return
        dlg = TransformDialog(ds, self)
        if dlg.exec() != TransformDialog.DialogCode.Accepted:
            return
        from ..core.dataset import Dataset
        before = self._capture()
        created = self.project.add_dataset(
            Dataset(dlg.result_name, dlg.result_df, ds.source, ds.sheet,
                    tr("Dérivée de {name}").format(name=ds.name)))
        self.data_panel.set_datasets(self.project.datasets,
                                     self.project.datasets.index(created))
        self._record("Transformation des données", before)
        self.statusBar().showMessage(
            tr("Table '{name}' créée").format(name=created.name), 5000)

    def load_example(self, label: str):
        before = self._capture()
        ds = self.project.add_dataset(demo.load_example(label))
        self.data_panel.set_datasets(self.project.datasets,
                                     len(self.project.datasets) - 1)
        spec = self.current_spec()
        if spec:
            self._show_table(spec, ds)
            self._show_as_made(spec, ds)
            self._sync_inspector()
            self.schedule_render()
        self._record("Jeu de données d'exemple", before)

    @staticmethod
    def _show_as_made(spec: PlotSpec, ds):
        """Give an example the plot it was made for, from a clean slate.

        What the previous table was shown with - a fit, a second factor,
        statistics - has nothing to do with this one; the style stays.
        """
        made = ds.meta.get("plot")
        if not made:
            return
        settings = {**PlotSpec().table_settings(), **copy.deepcopy(made)}
        for key, value in settings.items():
            setattr(spec, key, value)

    def _paste_data(self):
        self.data_panel.paste_clipboard()

    def _auto_map(self, spec: PlotSpec, ds):
        """Pick sensible X/Y/group columns and axis titles for a table."""
        if ds is not None:
            with spec.upright():
                self._choose_columns(spec, ds)

    def _choose_columns(self, spec: PlotSpec, ds):
        numeric = ds.numeric_columns()
        categorical = ds.categorical_columns()
        spec.error_cols = []
        spec.summary, spec.summary_err, spec.summary_n = False, "", ""
        spec.summary_low = spec.cox_strata = spec.cox_reference = ""
        spec.cox_covariates = []
        if spec.plot_type == "contingency":
            self._map_contingency(spec, ds)
            return
        if spec.plot_type == "heatmap":
            self._map_heatmap(spec, ds)
            return
        if spec.plot_type == "survival":
            self._map_survival(spec, ds)
            return
        if spec.plot_type == "roc":
            self._map_roc(spec, ds)
            return
        if spec.plot_type == "volcano":
            self._map_volcano(spec, ds)
            return
        if spec.plot_type == "parts":
            self._map_parts(spec, ds)
            return
        if spec.plot_type in ("paired", "bland_altman"):
            self._map_paired(spec, ds)
            if spec.plot_type == "bland_altman":
                if not spec.group:
                    spec.y = spec.y[:2]       # two methods, not more
                spec.xlabel = spec.ylabel = ""
            return
        if spec.plot_type in ("line", "scatter"):
            spec.x = numeric[0] if numeric else (ds.columns[0] if ds.columns
                                                 else "")
            rest = [c for c in numeric if c != spec.x]
            if categorical and rest:
                spec.group = categorical[0]
                spec.y = rest[:1]
            else:
                spec.group = ""
                spec.y = rest[:4] or numeric[:1]
            spec.xlabel = spec.x
        elif spec.plot_type == "bar" and self._map_summary(spec, ds):
            return
        else:
            by = categorical[0] if categorical else ""
            # a replicate or row number is not a measurement
            values = [c for c in numeric
                      if not self._numbering(ds, c, by)] or numeric
            if categorical and values:
                spec.group = categorical[0]
                spec.y = values[:1]
            else:
                spec.group = ""
                spec.y = values[:4]
            spec.xlabel = spec.group if spec.plot_type != "histogram" else (
                spec.y[0] if spec.y else "")
        if spec.plot_type == "histogram":
            spec.ylabel = ""
        elif spec.y:
            spec.ylabel = spec.y[0]
        spec.subgroup = ""

    @staticmethod
    def _numbering(ds, column: str, by: str = "") -> bool:
        """Whether a column only numbers the rows: 1, 2, 3... in each group."""
        import pandas as pd

        values = pd.to_numeric(ds.df[column], errors="coerce")
        parts = values.groupby(ds.df[by]) if by in ds.df else [("", values)]
        for _, part in parts:
            part = sorted(part.dropna())
            if len(part) < 2 or part[0] not in (0, 1):
                return False
            if part != list(range(int(part[0]), int(part[0]) + len(part))):
                return False
        return True

    @staticmethod
    def _counts(ds, columns: list[str]) -> bool:
        """Whether these columns hold counts: whole numbers, none negative."""
        import numpy as np
        import pandas as pd

        if not columns or not set(columns) <= set(ds.columns):
            return False
        values = ds.df[columns].apply(pd.to_numeric, errors="coerce")
        values = values.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        return bool(values.size) and bool(
            np.all(values >= 0) and np.all(values == np.round(values)))

    def _map_contingency(self, spec: PlotSpec, ds):
        """Counts per outcome if the table has them, else two categories."""
        categorical = ds.categorical_columns()
        counts = [c for c in ds.numeric_columns() if self._counts(ds, [c])]
        spec.subgroup = ""
        if categorical and counts:
            spec.group, spec.y = categorical[0], counts[:8]
        elif len(categorical) >= 2:
            spec.group, spec.subgroup, spec.y = (categorical[0],
                                                 categorical[1], [])
        else:
            spec.group, spec.y = (categorical[0] if categorical else ""), \
                counts[:8]
        spec.xlabel = spec.group
        spec.ylabel = ""

    @staticmethod
    def _map_survival(spec: PlotSpec, ds):
        """Follow-up times, the 0/1 event column, and the arms if any."""
        import pandas as pd

        numeric = ds.numeric_columns()
        categorical = ds.categorical_columns()

        def zero_one(column):
            values = set(pd.to_numeric(ds.df[column], errors="coerce")
                         .dropna().unique())
            return bool(values) and values <= {0, 1}
        events = [c for c in numeric if zero_one(c)]
        times = [c for c in numeric if c not in events]
        spec.x = times[0] if times else ""
        spec.event_col = events[0] if events else ""
        spec.group = categorical[0] if categorical else ""
        spec.subgroup, spec.y = "", []
        spec.xlabel, spec.ylabel = spec.x, ""

    def _map_roc(self, spec: PlotSpec, ds):
        """The two-valued column is the diagnosis; the numbers, markers."""
        numeric = [c for c in ds.numeric_columns()
                   if not self._numbering(ds, c)]
        status = [c for c in ds.categorical_columns()
                  if ds.df[c].dropna().nunique() == 2]
        spec.subgroup, spec.roc_positive = "", ""
        if status:
            spec.group, spec.y = status[0], numeric[:4]
        else:                              # Prism's two columns of values
            spec.group, spec.y = "", numeric[:2]
        spec.xlabel = spec.ylabel = ""

    def _map_volcano(self, spec: PlotSpec, ds):
        """A text of two conditions beside another naming the rows - or a
        line per row, named by a text, and a column per replicate."""
        numeric = [c for c in ds.numeric_columns()
                   if not self._numbering(ds, c)]
        categorical = ds.categorical_columns()
        two = [c for c in categorical if ds.df[c].dropna().nunique() == 2]
        names = [c for c in categorical if c not in two[:1]]
        spec.volcano_ref = spec.xlabel = spec.ylabel = ""
        if two and names and numeric:
            spec.group, spec.subgroup = names[0], two[0]
            spec.y = numeric[:1]
        else:
            spec.group = categorical[0] if categorical else ""
            spec.subgroup, spec.y = "", numeric

    def _map_parts(self, spec: PlotSpec, ds):
        """A text naming the parts and their amounts - or, when names come
        back row after row without a number, subjects to be counted."""
        numeric = [c for c in ds.numeric_columns()
                   if not self._numbering(ds, c)]
        categorical = ds.categorical_columns()
        spec.group = categorical[0] if categorical else ""
        spec.subgroup, spec.y = "", numeric[:1]
        spec.xlabel = spec.ylabel = spec.parts_expected = ""
        spec.parts_counts = bool(numeric) and looks_counted(
            ds.df[numeric[0]])

    @staticmethod
    def _map_heatmap(spec: PlotSpec, ds):
        """Rows named by a text column, every numeric column a column - or,
        with a single number to show, a long table pivoted on two texts."""
        numeric = ds.numeric_columns()
        categorical = ds.categorical_columns()
        spec.subgroup = ""
        if len(numeric) >= 2 or (numeric and len(categorical) < 2):
            spec.group = categorical[0] if categorical else ""
            spec.y = numeric[:60]
        elif numeric and len(categorical) >= 2:
            spec.group, spec.subgroup = categorical[0], categorical[1]
            spec.y = numeric[:1]
        else:
            spec.group, spec.y = "", []
        spec.xlabel = spec.ylabel = ""

    @staticmethod
    def _map_paired(spec: PlotSpec, ds):
        """Wide (a column per condition) or long (condition + subject).

        A text column with a different value on every row names the
        subjects of a wide table; otherwise the text column with the fewest
        values holds the conditions and the one with the most the subjects.
        """
        numeric = ds.numeric_columns()
        categorical = ds.categorical_columns()
        rows = len(ds.df)
        ids = [c for c in categorical if ds.df[c].nunique() == rows]
        spec.subgroup = ""
        if len(numeric) >= 2 and (ids or not categorical):
            spec.group, spec.y = "", numeric[:6]
            spec.stats_pair_by = ids[0] if ids else ""
        elif categorical and numeric:
            by_size = sorted(categorical, key=lambda c: ds.df[c].nunique())
            spec.group, spec.y = by_size[0], numeric[:1]
            spec.stats_pair_by = by_size[-1] if len(by_size) > 1 else ""
        else:
            spec.group, spec.y = "", numeric[:6]
        spec.xlabel = spec.group
        spec.ylabel = spec.y[0] if spec.group and spec.y else ""

    @staticmethod
    def _map_summary(spec: PlotSpec, ds) -> bool:
        """A table of means, SDs and sizes: take each for what it is, rather
        than the size of a group for a measurement."""
        found = summary.guess(ds.df)
        for field, value in found.items():
            setattr(spec, field, value)
        if found:
            spec.xlabel, spec.ylabel = spec.group, spec.y[0]
            if not spec.summary_n and not spec.uses_limits:
                spec.error_type = spec.summary_kind  # all that can be drawn
        return bool(found)

    def _on_summary_asked(self):
        """The columns the names point at, for the box just ticked; those
        already chosen stay."""
        spec = self.current_spec()
        ds = self.project.get_dataset(spec.dataset) if spec else None
        if ds is None or spec.summary_err:
            return
        self._begin_edit("Mise en forme")
        with spec.upright():
            found = self._map_summary(spec, ds)
        if found:
            self._sync_inspector()
            self.schedule_render()

    def _on_plot_type_changed(self, plot_type: str):
        """Re-map columns when the new type cannot use the current mapping."""
        spec = self.current_spec()
        if spec is None:
            return
        ds = self.project.get_dataset(spec.dataset)
        if not self._mapping_fits(spec, ds, plot_type):
            self._auto_map(spec, ds)
        elif plot_type == "bar" and ds is not None and not spec.summary:
            with spec.upright():
                self._map_summary(spec, ds)  # back from a curve, say
        self._sync_inspector()
        self.schedule_render()

    def _mapping_fits(self, spec: PlotSpec, ds, plot_type: str) -> bool:
        """Whether this plot type can draw the columns the plot points at."""
        cols = set(ds.columns) if ds else set()
        needs_x = plot_type in ("line", "scatter")
        invalid = (not spec.y or not set(spec.y) <= cols
                   or (needs_x and spec.x not in cols)
                   or (not needs_x and spec.group and spec.group not in cols)
                   or (spec.subgroup and spec.subgroup not in cols)
                   or (plot_type == "bar" and spec.summary
                       and not {spec.summary_err, spec.summary_low,
                                spec.summary_n} - {""} <= cols))
        if plot_type == "roc":
            # a two-class status column and markers, or two columns
            if spec.group:
                invalid = (spec.group not in cols or not spec.y
                           or not set(spec.y) <= cols
                           or ds is None
                           or ds.df[spec.group].dropna().nunique() != 2)
            else:
                invalid = len(spec.y) != 2 or not set(spec.y) <= cols
        if plot_type == "survival":
            # times, and the groups and events when there are any: no Y
            invalid = (spec.x not in cols
                       or bool(spec.group and spec.group not in cols)
                       or bool(spec.event_col
                               and spec.event_col not in cols))
        if plot_type == "volcano" and ds is not None:
            if spec.subgroup:
                invalid = not (spec.group in cols and spec.subgroup in cols
                               and spec.group != spec.subgroup and spec.y
                               and set(spec.y) <= cols and ds.df[
                                   spec.subgroup].dropna().nunique() == 2)
            else:
                invalid = not (set(spec.y) <= cols and len(
                    {condition_of(c) for c in spec.y}) == 2)
        if plot_type == "parts":
            invalid = spec.group not in cols or not set(spec.y) <= cols
        if plot_type == "heatmap" and ds is not None:
            # numbers to show: checked columns, or a long table's two texts
            long = (spec.group in cols and spec.subgroup in cols
                    and spec.group != spec.subgroup and bool(spec.y))
            invalid = not (long or (spec.y and set(spec.y) <= cols
                                    and not spec.subgroup
                                    and len(spec.y) >= 2))
        if plot_type in ("paired", "bland_altman") and ds is not None:
            # two conditions at least: Y columns, or a condition column - and
            # not a subject identifier, which would make every subject a
            # "condition" of one value (what the bar chart left behind)
            long = False
            if spec.group in cols and spec.y and set(spec.y) <= cols:
                levels = ds.df[spec.group].nunique()
                long = 2 <= levels < len(ds.df)
            invalid = not (long or (not spec.group and len(spec.y) >= 2
                                    and set(spec.y) <= cols))
        if plot_type == "contingency" and ds is not None:
            # counts in Y, or raw data with a group and an outcome column
            raw = (not spec.y and spec.group in cols
                   and spec.subgroup in cols and spec.group != spec.subgroup)
            # one count column is not a table: at least two outcomes
            invalid = not (raw or (len(spec.y) >= 2
                                   and self._counts(ds, spec.y)))
        return not invalid

    def _show_table(self, spec: PlotSpec, ds):
        """Point the plot at another table, as that table was last shown.

        A table this plot has shown before comes back with its plot type,
        columns, titles and statistics. A new one keeps the plot as it is
        when it has the same columns - a copy, the next experiment laid out
        the same way - and gets its columns chosen otherwise. Choosing them
        again for a table already set up is what turned the cell viability
        bars into bars of replicate numbers on the way back from a
        contingency table.
        """
        if ds is None or spec.dataset == ds.name:
            return
        spec.switch_table(ds.name)
        if not self._mapping_fits(spec, ds, spec.plot_type):
            self._auto_map(spec, ds)

    def show_project_tables(self, select_plot: int = 0):
        """Fill the data panel for a project just put in place, on the
        table of the plot about to be shown - without moving any plot.

        Selecting a table moves the plot on screen to it. While a project
        is being put in place, the plot "on screen" is still the previous
        one's tab: the first table used to be selected, and a reopened
        survival plot came back as bars on the first, empty table.
        """
        plots = self.project.plots
        shown = plots[select_plot] if 0 <= select_plot < len(plots) else None
        names = self.project.dataset_names()
        row = (names.index(shown.dataset)
               if shown is not None and shown.dataset in names else 0)
        self._placing = True
        try:
            self.data_panel.set_datasets(self.project.datasets, row)
        finally:
            self._placing = False

    def _on_dataset_changed(self):
        if getattr(self, "_placing", False):
            return
        ds = self.data_panel.current_dataset()
        spec = self.current_spec()
        if ds and spec:
            self._show_table(spec, ds)
        self._sync_inspector()
        self.schedule_render()

    def _on_column_renamed(self, table: str, old: str, new: str):
        """Every plot drawn from that column follows it to its new name."""
        for spec in self.project.plots:
            spec.rename_column(table, old, new)
        self._sync_inspector()

    # ------------------------------------------------------------------
    # tables: renamed, copied and deleted with the plots that show them
    # ------------------------------------------------------------------
    def _table(self, name: str):
        return next((d for d in self.project.datasets if d.name == name),
                    None)

    def _select_table(self, name: str):
        """Show `name` in the data panel without moving the current plot."""
        names = self.project.dataset_names()
        self.data_panel.set_datasets(self.project.datasets,
                                     names.index(name) if name in names
                                     else 0)

    def rename_table(self, name: str):
        ds = self._table(name)
        if ds is None:
            return
        new, ok = QInputDialog.getText(self, tr("Renommer la table"),
                                       tr("Nom :"), text=name)
        new = new.strip()
        if not ok or not new or new == name:
            return
        if self._table(new) is not None:
            QMessageBox.information(
                self, tr("Plotea"),
                tr("Une table porte déjà ce nom : « {name} ».").format(
                    name=new))
            return
        before = self._capture()
        ds.name = new
        for spec in self.project.plots:
            spec.rename_table(name, new)
        self.data_panel.refresh_current_label()
        self._sync_inspector()
        self.schedule_render()
        self._record("Renommer la table", before)

    def duplicate_table(self, name: str):
        ds = self._table(name)
        if ds is None:
            return
        before = self._capture()
        twin = self.project.add_dataset(ds.copy())     # a name of its own
        for spec in self.project.plots:
            # the copy is shown the way the original was
            if spec.dataset == name:
                spec.per_table[twin.name] = spec.table_settings()
            elif name in spec.per_table:
                spec.per_table[twin.name] = copy.deepcopy(
                    spec.per_table[name])
        self._select_table(twin.name)
        self._record("Dupliquer la table", before)

    def delete_table(self, name: str):
        """Delete a table; the plots that showed it move to another one.

        Undone in one step, plots included: nothing is asked, and the
        status bar says which plots moved.
        """
        if self._table(name) is None or len(self.project.datasets) < 2:
            return
        before = self._capture()
        current = self.current_spec()
        self.project.remove_dataset(name)
        replacement = self.project.datasets[0]
        moved = []
        for spec in self.project.plots:
            spec.per_table.pop(name, None)
            if spec.dataset == name:
                spec.dataset = ""         # nothing to remember of it
                self._show_table(spec, replacement)
                moved.append(spec.name)
        self._select_table(current.dataset if current else replacement.name)
        self._sync_inspector()
        self.schedule_render()
        self._record("Supprimer la table", before)
        message = tr("Table « {name} » supprimée.").format(name=name)
        if moved:
            message += " " + i18n.shortcuts(tr(
                "{plots} : désormais sur « {table} ». Ctrl+Z pour annuler."
            )).format(plots=", ".join(moved), table=replacement.name)
        self.statusBar().showMessage(message, 8000)

    def _on_inspector_dataset(self, name: str):
        spec = self.current_spec()
        if not spec or not name or name == spec.dataset:
            return
        ds = self.project.get_dataset(name)
        if ds is None:
            return
        self._begin_edit("Mise en forme")
        self._show_table(spec, ds)
        idx = self.project.datasets.index(ds)
        self.data_panel.list.setCurrentRow(idx)
        self._sync_inspector()
        self.schedule_render()

    # ------------------------------------------------------------------
    # plots
    # ------------------------------------------------------------------
    def current_spec(self) -> PlotSpec | None:
        i = self.tabbar.currentIndex()
        if 0 <= i < len(self.project.plots):
            return self.project.plots[i]
        return None

    def current_panel(self) -> Panel | None:
        i = self.tabbar.currentIndex() - len(self.project.plots)
        if 0 <= i < len(self.project.panels):
            return self.project.panels[i]
        return None

    def _panel_tab_text(self, panel) -> str:
        return f"\u25a6 {panel.name}"

    def _sync_tabs(self, select: int = 0):
        self.tabbar.blockSignals(True)
        while self.tabbar.count():
            self.tabbar.removeTab(0)
        for spec in self.project.plots:
            self.tabbar.addTab(spec.name)
        for panel in self.project.panels:
            self.tabbar.addTab(self._panel_tab_text(panel))
        self.tabbar.blockSignals(False)
        if self.tabbar.count():
            self.tabbar.setCurrentIndex(
                min(max(select, 0), self.tabbar.count() - 1))

    def _on_tab_changed(self, index: int):
        if self.current_panel() is not None:
            self._sync_panel_editor()
            self.schedule_render()
            return
        spec = self.current_spec()
        if spec is None:
            return
        ds = self.project.get_dataset(spec.dataset)
        if ds is not None:
            idx = self.project.datasets.index(ds)
            if self.data_panel.list.currentRow() != idx:
                self.data_panel.list.blockSignals(True)
                self.data_panel.list.setCurrentRow(idx)
                self.data_panel.list.blockSignals(False)
                self.data_panel.model.set_dataframe(ds.df)
        self._sync_inspector()
        self.schedule_render()

    def _on_tab_moved(self, frm: int, to: int):
        count = len(self.project.plots)
        if frm < count and to < count:
            self.project.plots.insert(to, self.project.plots.pop(frm))
        elif frm >= count and to >= count:
            panels = self.project.panels
            panels.insert(to - count, panels.pop(frm - count))
        else:                    # would interleave plots and panels: put back
            self._sync_tabs(frm)
            return
        self.project.dirty = True              # the order is saved
        self._update_title()

    def _tab_menu(self, pos):
        index = self.tabbar.tabAt(pos)
        if index < 0:
            return
        self.tabbar.setCurrentIndex(index)
        menu = QMenu(self)
        menu.addAction(self.a_rename_plot)
        menu.addAction(self.a_dup_plot)
        menu.addSeparator()
        menu.addAction(self.a_del_plot)
        menu.exec(self.tabbar.mapToGlobal(pos))

    def new_plot(self):
        base = self.current_spec()
        ds = self.data_panel.current_dataset() or (
            self.project.datasets[0] if self.project.datasets else None)
        spec = PlotSpec(name=tr("Graphique {number}").format(
                            number=len(self.project.plots) + 1),
                        dataset=ds.name if ds else "",
                        theme=base.theme if base else "Nature")
        if ds is not None:
            self._auto_map(spec, ds)
        before = self._capture()
        self.project.add_plot(spec)
        self._sync_tabs(len(self.project.plots) - 1)
        self._record("Nouveau graphique", before)

    def compare_aucs(self):
        """One area per subject -> a table of its own, and a bar chart.

        How groups are compared on areas under the curve: each animal or
        patient gives one value, and the groups are compared on those
        values with the usual tests - not on the area of the mean curves.
        """
        import pandas as pd

        from ..core.dataset import Dataset

        spec = self.current_spec()
        rows = getattr(self.canvas.last_info, "aucs", None) or []
        if spec is None or not spec.auc_subject or not rows:
            self.statusBar().showMessage(
                tr("Choisissez d'abord la colonne des sujets."), 5000)
            return
        group = next(iter(rows[0]))          # the group, or "Série"
        # Plotea's headers in the interface language; the user's column
        # names as they are
        theirs = {group, spec.auc_subject} - {"Série"}
        frame = pd.DataFrame(rows).rename(
            columns=lambda c: c if c in theirs else tr(c))
        group = group if group in theirs else tr(group)
        before = self._capture()
        table = self.project.add_dataset(Dataset(
            tr("Aires - {name}").format(name=spec.name), frame,
            notes=tr("Une aire sous la courbe par sujet, de « {name} »."
                     ).format(name=spec.name)))
        bars = self.project.add_plot(PlotSpec(
            name=tr("Aires - {name}").format(name=spec.name),
            plot_type="bar", dataset=table.name, group=group,
            y=[tr("Aire nette")], xlabel=group,
            ylabel=tr("Aire sous la courbe"), stats_enabled=True,
            design="independent",           # one area per distinct subject
            theme=spec.theme))
        self.data_panel.set_datasets(
            self.project.datasets,
            self.project.datasets.index(self.project.get_dataset(
                spec.dataset)))
        self._sync_tabs(self.project.plots.index(bars))
        self._record("Comparer les aires", before)

    def plan_size(self):
        """How many subjects for the next experiment, from the spread of the
        plot on screen when it shows one."""
        from ..core import power
        from .power_dialog import PowerDialog

        spec = self.current_spec()
        ds = self.project.get_dataset(spec.dataset) if spec else None
        found = None
        if ds is not None:
            self._render_now()               # the plot as it is now
            found = power.pilot(self.canvas.last_info, spec, ds.df)
        PowerDialog(found, self, self.dark).exec()

    def choose_analysis(self):
        """From the design of the experiment to the analysis it calls for.

        The plot on screen is changed when it already compares groups of
        this table; otherwise - curves, another table, a table of one value
        per subject to create first - the analysis gets a plot of its own.
        """
        from ..core import design
        from ..core.dataset import Dataset
        from .design_dialog import DesignDialog

        shown = self.current_spec()
        ds = self.project.get_dataset(shown.dataset) if shown else None
        ds = ds or self.data_panel.current_dataset()
        if ds is None or ds.df.empty:
            self.statusBar().showMessage(
                tr("Importez d'abord un tableau de données."), 5000)
            return
        reuse = (shown is not None and shown.dataset == ds.name
                 and shown.is_categorical and not shown.uses_summary)
        dialog = DesignDialog(ds, shown if reuse else None, self)
        if dialog.exec() != DesignDialog.DialogCode.Accepted:
            return
        plan = dialog.plan
        before = self._capture()
        table = ds
        if plan.table is not None:
            table = self.project.add_dataset(Dataset(
                plan.table_name.format(name=ds.name), plan.table, ds.source,
                ds.sheet, tr("Dérivée de {name}").format(name=ds.name)))
        if reuse and table is ds:
            design.apply(shown, plan)
            self._sync_inspector()
            self.schedule_render()
        else:
            spec = self.project.add_plot(PlotSpec(
                name=plan.title, dataset=table.name,
                theme=shown.theme if shown else "Nature"))
            design.apply(spec, plan)
            self.data_panel.set_datasets(self.project.datasets,
                                         self.project.datasets.index(table))
            self._sync_tabs(self.project.plots.index(spec))
        self._record("Choix de l'analyse", before)
        self.statusBar().showMessage(
            tr("Analyse en place : {title}").format(title=plan.title), 6000)

    def new_panel(self):
        before = self._capture()
        spec = self.current_spec()
        panel = Panel(name=f"Figure {len(self.project.panels) + 1}",
                      plots=[s.name for s in self.project.plots[:4]],
                      theme=spec.theme if spec else "Nature")
        self.project.add_panel(panel)
        self._sync_tabs(len(self.project.plots) + len(self.project.panels) - 1)
        self._record("Nouvelle figure composite", before)

    def _sync_panel_editor(self):
        panel = self.current_panel()
        if panel is None:
            return
        self.right_stack.setCurrentWidget(self.panel_editor)
        self.panel_editor.set_panel(panel, self.project.plot_names())
        self.dock_inspector.setWindowTitle(tr("Figure composite"))

    def _on_panel_renamed(self):
        panel = self.current_panel()
        if panel is not None:
            self.tabbar.setTabText(self.tabbar.currentIndex(),
                                   self._panel_tab_text(panel))
            self.project.dirty = True
            self._update_title()

    def duplicate_plot(self):
        spec = self.current_spec()
        if spec is None:
            return
        before = self._capture()
        self.project.add_plot(spec.clone())
        self._sync_tabs(len(self.project.plots) - 1)
        self._record("Duplication", before)

    def rename_plot(self):
        panel = self.current_panel()
        if panel is not None:
            name, ok = QInputDialog.getText(self, tr("Renommer"),
                                            tr("Nom de la figure :"),
                                            text=panel.name)
            if ok and name.strip():
                before = self._capture()
                panel.name = name.strip()
                self.tabbar.setTabText(self.tabbar.currentIndex(),
                                       self._panel_tab_text(panel))
                self.panel_editor.set_panel(panel, self.project.plot_names())
                self._record("Renommage", before)
            return
        spec = self.current_spec()
        if spec is None:
            return
        name, ok = QInputDialog.getText(self, tr("Renommer"), tr("Nom du graphique :"),
                                        text=spec.name)
        if ok and name.strip():
            before = self._capture()
            kept = self.project.rename_plot(self.tabbar.currentIndex(),
                                            name.strip())
            self.tabbar.setTabText(self.tabbar.currentIndex(), kept)
            self._record("Renommage", before)
            self._update_title()
            if kept != name.strip():
                self.statusBar().showMessage(
                    tr("Nom déjà pris : renommé en « {name} »").format(name=kept), 5000)

    def delete_plot(self):
        index = self.tabbar.currentIndex()
        if self.current_panel() is not None:
            before = self._capture()
            self.project.remove_panel(index - len(self.project.plots))
            self._sync_tabs(max(index - 1, 0))
            self._record("Suppression de la figure composite", before)
            return
        if len(self.project.plots) <= 1:
            QMessageBox.information(self, APP_NAME,
                                    tr("Au moins un graphique est nécessaire."))
            return
        before = self._capture()
        self.project.remove_plot(index)
        self._sync_tabs(max(index - 1, 0))
        self._record("Suppression du graphique", before)

    def set_theme(self, name: str):
        spec = self.current_spec()
        if spec is None or name not in THEMES or spec.theme == name:
            return
        self._begin_edit("Mise en forme")
        self.inspector.forget_default_colors()
        spec.theme = name
        self._sync_inspector()
        self.schedule_render()

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _sync_inspector(self):
        spec = self.current_spec()
        if spec is None:
            self._sync_panel_editor()
            return
        self.right_stack.setCurrentWidget(self.inspector)
        self.dock_inspector.setWindowTitle(tr("Mise en forme"))
        ds = self.project.get_dataset(spec.dataset)
        columns = ds.columns if ds else []
        self.inspector.set_spec(spec, columns, self.project.dataset_names())
        self.cmb_theme_quick.blockSignals(True)
        self.cmb_theme_quick.setCurrentText(spec.theme)
        self.cmb_theme_quick.blockSignals(False)

    # ------------------------------------------------------------------
    # remembered session
    # ------------------------------------------------------------------
    def _restore_layout(self):
        """Put the window and its docks back where they were left."""
        geometry, state = self.memory.layout()
        try:
            if geometry is not None:
                self.restoreGeometry(geometry)
            if state is not None:
                self.restoreState(state)
        except Exception:            # a settings file from another version
            self.memory.forget_layout()

    def _save_layout(self):
        self.memory.remember_layout(self.saveGeometry(), self.saveState())

    def reset_layout(self):
        """Bring the panels back, for a layout dragged into a corner."""
        self.memory.forget_layout()
        for dock, area in ((self.dock_data,
                            Qt.DockWidgetArea.LeftDockWidgetArea),
                           (self.dock_inspector,
                            Qt.DockWidgetArea.RightDockWidgetArea),
                           (self.dock_stats,
                            Qt.DockWidgetArea.BottomDockWidgetArea)):
            dock.setFloating(False)
            dock.show()
            self.addDockWidget(area, dock)
        self.resize(1520, 940)
        self.resizeDocks([self.dock_data, self.dock_inspector], [340, 360],
                         Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_stats], [210], Qt.Orientation.Vertical)
        self.statusBar().showMessage(tr("Disposition réinitialisée"), 3000)

    #: Kept on the window: the menu and the tests both ask for it here.
    RECENT_MAX = SessionMemory.RECENT_MAX

    def recent_projects(self) -> list:
        return self.memory.recent_projects()

    def _remember_project(self, path: str):
        self.memory.remember_project(path)

    def _forget_project(self, path: str):
        self.memory.forget_project(path)

    def _fill_recent(self):
        """Rebuilt on every opening: files come and go behind our back."""
        self.m_recent.clear()
        entries = self.memory.existing_projects()
        if not entries:
            empty = self.m_recent.addAction(tr("Aucun projet récent"))
            empty.setEnabled(False)
            return
        for path in entries:
            action = self.m_recent.addAction(os.path.basename(path))
            action.setToolTip(path)
            action.triggered.connect(
                lambda _=False, target=path: self._open_recent(target))
        self.m_recent.addSeparator()
        self.m_recent.addAction(tr("Vider la liste")).triggered.connect(
            self.memory.clear_projects)

    def _open_recent(self, path: str):
        if self._ask_to_keep_changes():
            self.load_project(path)

    def last_dir(self) -> str:
        return self.memory.last_dir()

    def _remember_dir(self, path: str):
        self.memory.remember_dir(path)

    # ------------------------------------------------------------------
    # undo / redo  (the work itself lives in EditHistory)
    # ------------------------------------------------------------------
    @property
    def history(self):
        return self.edits.history

    def _capture(self, deep: bool = False) -> Snapshot:
        """The state before an action, for `_record` once it is done."""
        self.edits.commit_burst()
        return self.edits.capture(deep)

    def _begin_edit(self, label: str, deep: bool = False):
        self.edits.begin(label, deep)

    def _record(self, label: str, before: Snapshot, deep: bool = False):
        self.edits.record(label, before, deep)

    def _commit_burst(self):
        self.edits.commit_burst()

    def _restore(self, snapshot: Snapshot):
        self.edits.restore(snapshot)

    def _update_history_actions(self):
        self.edits.update_actions()

    def undo(self):
        self.edits.undo()

    def redo(self):
        self.edits.redo()

    def schedule_render(self):
        self.project.dirty = True
        self._render_timer.start()

    def _render_now(self):
        panel = self.current_panel()
        if panel is not None:
            info = self.canvas.render_panel(panel,
                                            self.project.specs_by_name(),
                                            self.project.frames_by_name())
            self.tabbar.setTabText(self.tabbar.currentIndex(),
                                   self._panel_tab_text(panel))
            self.stats_panel.forget_plot()
            self._update_title()
            if info.warnings:
                self.statusBar().showMessage(" ; ".join(info.warnings), 6000)
            return
        spec = self.current_spec()
        if spec is None:
            return
        ds = self.project.get_dataset(spec.dataset)
        df = ds.df if ds else None
        info = self.canvas.render_spec(spec, df)
        series = [str(s) for s in info.series]
        self.inspector.update_series(
            series, plotting.series_colors(spec, series))
        self.inspector.set_group_labels([str(g) for g in info.groups])
        if spec.plot_type == "roc":
            self.inspector.set_roc_classes(list(info.roc_classes))
        if spec.plot_type == "survival" and spec.group:
            self.inspector.set_cox_groups([str(g) for g in info.groups])
        if spec.plot_type == "volcano" and info.volcano:
            self.inspector.set_conditions(list(info.volcano["conditions"]))
        self.stats_panel.update_from(info, spec)
        self.tabbar.setTabText(self.tabbar.currentIndex(), spec.name)
        self.data_panel.refresh_current_label()
        self._update_title()
        if info.warnings:
            self.statusBar().showMessage(" ; ".join(info.warnings), 6000)

    # ------------------------------------------------------------------
    # export
    # ------------------------------------------------------------------
    def export_figure(self):
        spec = self.current_spec()
        if spec is None:
            return
        safe = "".join(c if c.isalnum() or c in " -_" else "_"
                       for c in spec.name).strip() or "figure"
        folder = (os.path.dirname(self.project.path) if self.project.path
                  else self.last_dir())
        dlg = ExportDialog(os.path.join(folder, safe + ".png"),
                           spec.width_mm, spec.height_mm, self)
        if dlg.exec() != ExportDialog.DialogCode.Accepted:
            return
        options = dlg.options()
        options.transparent = options.transparent or spec.transparent_bg
        try:
            path = export_mod.save_figure(self.canvas.figure, options)
            self._remember_dir(path)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, tr("Export impossible :\n{error}").format(error=exc))
            return
        self.canvas.refresh()
        self.statusBar().showMessage(tr("Exporté : {path}").format(path=path), 6000)

    def export_report(self):
        """One document with all a figure rests on: PDF, or HTML."""
        panel, spec = self.current_panel(), self.current_spec()
        shown = panel or spec
        if shown is None:
            return
        plots, panels = self.project.plots, self.project.panels
        dialog = AnalysisReportDialog(shown.name, len(plots) + len(panels),
                                      self)
        accepted = dialog.exec() == AnalysisReportDialog.DialogCode.Accepted
        everything = dialog.cmb_scope.currentData() == "all"
        with_data = dialog.chk_data.isChecked()
        then_open = dialog.chk_open.isChecked()
        dialog.deleteLater()
        if not accepted:
            return
        if not everything and panel is not None:
            # a composite figure, and the analysis of each plot it shows
            named = self.project.specs_by_name()
            plots = [named[n] for n in dict.fromkeys(panel.plots)
                     if n in named]
            panels = [panel]
        elif not everything:
            plots, panels = [spec], []

        what = tr(self.project.name) if everything else shown.name
        safe = "".join(c if c.isalnum() or c in " -_" else "_"
                       for c in what).strip() or "figure"
        folder = (os.path.dirname(self.project.path) if self.project.path
                  else self.last_dir())
        path, kind = QFileDialog.getSaveFileName(
            self, tr("Rapport d'analyse"),
            os.path.join(folder, tr("Rapport - {name}").format(name=safe)
                         + ".pdf"),
            tr("Document PDF (*.pdf);;Page HTML autonome (*.html)"))
        if not path:
            return
        web = path.lower().endswith((".html", ".htm")) or (
            "html" in kind and not path.lower().endswith(".pdf"))
        if not path.lower().endswith((".html", ".htm") if web else ".pdf"):
            path += ".html" if web else ".pdf"
            if not may_replace(self, path):
                return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report = analysis_report.build(self.project, plots, panels,
                                           with_data)
            if web:
                safefile.write_text(path, report.html())
            else:
                from .pdf import pdf_bytes
                content = pdf_bytes(report)

                def write(partial):
                    with open(partial, "wb") as handle:
                        handle.write(content)
                safefile.write_atomic(path, write)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            diagnostics.exception("Rapport d'analyse impossible", exc)
            QMessageBox.critical(self, APP_NAME, tr(
                "Rapport impossible :\n{error}").format(error=exc))
            return
        QApplication.restoreOverrideCursor()
        self._remember_dir(path)
        self.statusBar().showMessage(
            tr("Rapport enregistré : {path}").format(path=path), 6000)
        if then_open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def export_all(self):
        folder = QFileDialog.getExistingDirectory(
            self, tr("Dossier de destination"), self.last_dir())
        if not folder:
            return
        self._remember_dir(folder)
        keys = list(export_mod.FORMATS)
        shown = [tr(key) for key in keys]
        choice, ok = QInputDialog.getItem(self, tr("Format"),
                                          tr("Format d'export :"),
                                          shown, 3, False)
        if not ok:
            return
        # the dialog hands back the text it showed; the export wants the key
        fmt = keys[shown.index(choice)] if choice in shown else choice
        current = self.tabbar.currentIndex()
        items = list(self.project.plots) + list(self.project.panels)
        paths, used = [], set()
        for i, item in enumerate(items):
            safe = "".join(c if c.isalnum() or c in " -_" else "_"
                           for c in item.name).strip() or f"figure{i + 1}"
            # "Figure 1/2" and "Figure 1_2" sanitise to the same file, and a
            # plot may share its name with a composite figure: never let one
            # silently overwrite the other
            stem, n = safe, 2
            while stem.lower() in used:
                stem = f"{safe} ({n})"
                n += 1
            used.add(stem.lower())
            paths.append(export_mod.final_path(os.path.join(folder, stem),
                                               fmt))
        there = [os.path.basename(p) for p in paths if os.path.exists(p)]
        if there and QMessageBox.question(self, APP_NAME, tr(
                "{count} fichier(s) de ce dossier seront remplacé(s) :\n"
                "{names}\n\nContinuer ?").format(
                    count=len(there), names="\n".join(
                        there[:8] + ["..."] * (len(there) > 8)))) \
                != QMessageBox.StandardButton.Yes:
            return
        written = []
        for i, (item, path) in enumerate(zip(items, paths)):
            self.tabbar.setCurrentIndex(i)
            self._render_now()
            options = export_mod.ExportOptions(
                path, fmt,
                dpi=export_mod.DEFAULT_DPI,
                # a composite figure has no transparency setting of its own
                transparent=getattr(item, "transparent_bg", False))
            try:
                written.append(export_mod.save_figure(self.canvas.figure,
                                                      options))
            except Exception as exc:
                QMessageBox.warning(self, APP_NAME,
                                    f"{item.name} : {exc}")
        self.tabbar.setCurrentIndex(current)
        self.statusBar().showMessage(
            tr("{count} figure(s) exportée(s) dans {folder}").format(
                count=len(written), folder=folder), 6000)

    def _copy(self, as_svg: bool):
        if as_svg:
            self.canvas.copy_svg_to_clipboard()
            self.statusBar().showMessage(tr("SVG copié dans le presse-papiers"),
                                         3000)
        else:
            self.canvas.copy_to_clipboard(dpi=300)
            self.statusBar().showMessage(tr("Figure copiée (300 dpi)"), 3000)

    # ------------------------------------------------------------------
    # styles & appearance
    # ------------------------------------------------------------------
    def save_preset(self):
        spec = self.current_spec()
        if spec is None:
            return
        name, ok = QInputDialog.getText(self, tr("Style"), tr("Nom du style :"),
                                        text=tr("{theme} personnalisé").format(theme=spec.theme))
        if ok and name.strip():
            project_mod.save_preset(name.strip(),
                                    project_mod.extract_style(spec))
            self.statusBar().showMessage(tr("Style '{name}' enregistré").format(name=name), 3000)

    def _fill_presets(self):
        self.m_presets.clear()
        presets = project_mod.load_presets()
        if not presets:
            act = self.m_presets.addAction(tr("(aucun style enregistré)"))
            act.setEnabled(False)
            return
        for name, style in presets.items():
            self.m_presets.addAction(
                self._act(name, lambda _=False, s=style: self.apply_preset(s)))
        self.m_presets.addSeparator()
        self.m_presets.addAction(self._act(tr("Appliquer à tous les graphiques"),
                                           self.apply_style_to_all))

    def apply_preset(self, style: dict):
        spec = self.current_spec()
        if spec is None:
            return
        before = self._capture()
        project_mod.apply_style(spec, style)
        self._sync_inspector()
        self.schedule_render()
        self._record("Style enregistré", before)

    def apply_style_to_all(self):
        """Give every other plot the look of this one, undoably.

        It used to change the other plots without marking the project as
        modified - closing then asked nothing and the change was lost - and
        without an undo step.
        """
        spec = self.current_spec()
        if spec is None:
            return
        others = [p for p in self.project.plots if p is not spec]
        if not others:
            self.statusBar().showMessage(tr("Aucun autre graphique."), 3000)
            return
        before = self._capture()
        style = project_mod.extract_style(spec)
        for other in others:
            project_mod.apply_style(other, style)
        self.project.dirty = True
        self._update_title()
        self._record("Style appliqué à tous", before)
        self.statusBar().showMessage(
            tr("Style appliqué à {count} autre(s) graphique(s)").format(
                count=len(others)), 4000)

    def choose_language(self, language: str) -> bool:
        """Remember the language and offer to restart in it.

        Every caption is set when its widget is built, so the language takes
        effect on the next start; restarting now goes through the usual
        closing, which asks before losing anything.
        """
        if language not in i18n.LANGUAGES:
            return False
        self.memory.remember_language(language)
        if language == i18n.language():
            return False
        # said in the language just chosen: the user may not read the other
        box = QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setIcon(QMessageBox.Icon.Information)
        if language == "fr":
            box.setText("Plotea s'affichera en français au prochain "
                        "démarrage.")
            restart = box.addButton("Redémarrer maintenant",
                                    QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Plus tard", QMessageBox.ButtonRole.RejectRole)
        else:
            box.setText("Plotea will be in English from the next start.")
            restart = box.addButton("Restart now",
                                    QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is restart:
            return self.restart()
        return False

    def restart(self) -> bool:
        """Close (asking about unsaved work), then start again."""
        if not self.close():
            return False                 # the user kept the window open
        import sys

        from PyQt6.QtCore import QProcess

        if getattr(sys, "frozen", False):        # packaged: Plotea.exe
            QProcess.startDetached(sys.executable, sys.argv[1:])
        else:
            QProcess.startDetached(sys.executable, sys.argv)
        QApplication.instance().quit()
        return True

    @staticmethod
    def _install_stylesheet(sheet: str):
        """Set the application's stylesheet, unless it is already that one.

        Setting it walks and restyles every widget of the application -
        five to six seconds for the thousand widgets of a window, the same
        sheet or not. The window installs its sheet before it builds its
        widgets, so that they take it once as they are shown, and the
        light / dark switch still restyles everything since the sheet
        changes.
        """
        app = QApplication.instance()
        if app.styleSheet() != sheet:
            app.setStyleSheet(sheet)

    def _prepare_stylesheet(self):
        """The sheet of the theme this window starts in, before any widget."""
        colors = palette_colors(self.dark)
        icons = write_dock_icons(config_dir(), colors["text"],
                                 {"close": colors["danger"],
                                  "float": colors["accent"]})
        self._install_stylesheet(build_qss(self.dark, icons))

    def apply_theme(self, dark: bool):
        colors = palette_colors(dark)
        self.dark = dark
        self.a_dark.setChecked(dark)
        self.memory.remember_dark(dark)
        icons = write_dock_icons(config_dir(), colors["text"],
                                 {"close": colors["danger"],
                                  "float": colors["accent"]})
        self.dock_icons = icons        # kept for the packaged smoke test
        self._install_stylesheet(build_qss(dark, icons))
        set_icon_color(colors["text"])
        refresh_icons(self)
        # Qt rebuilds the title bar when a panel is floated; re-apply the
        # tooltips so they never go missing after a detach.
        self._label_dock_buttons()
        self.canvas.set_desk_color(colors["canvas"])

    # ------------------------------------------------------------------
    def report_problem(self):
        """A report to read, then GitHub's form filled in with it."""
        spec = self.current_spec()
        ds = self.project.get_dataset(spec.dataset) if spec else None
        dialog = ReportDialog(spec, ds.df.shape if ds else None, self)
        dialog.exec()
        dialog.deleteLater()

    def show_log(self):
        dialog = LogDialog(self)
        dialog.exec()
        dialog.deleteLater()      # otherwise every opening leaves one behind

    def show_prism_guide(self):
        """Where each Prism analysis is, in the interface's language."""
        QDesktopServices.openUrl(QUrl(PRISM_GUIDE.get(
            i18n.language(), PRISM_GUIDE["en"])))

    def show_validation(self):
        """How each result is checked, in the interface's language."""
        QDesktopServices.openUrl(QUrl(VALIDATION_PAGE.get(
            i18n.language(), VALIDATION_PAGE["en"])))

    def show_about(self):
        dialog = AboutDialog(VERSION, self)
        dialog.exec()
        dialog.deleteLater()

    def show_shortcuts(self):
        QMessageBox.information(
            self, tr("Raccourcis clavier"),
            i18n.shortcuts(tr("Ctrl+O        Importer des données\n"
            "Ctrl+Shift+O  Ouvrir un projet\n"
            "Ctrl+S        Enregistrer le projet\n"
            "Ctrl+E        Exporter la figure\n"
            "Ctrl+T        Nouveau graphique\n"
            "Ctrl+D        Dupliquer le graphique\n"
            "F2            Renommer le graphique\n"
            "Ctrl+C / V    Copier / coller dans le tableau\n"
            "Ctrl+Shift+C  Copier la figure en PNG\n"
            "Suppr         Effacer les cellules sélectionnées")))

    def closeEvent(self, event):
        if self.files.saving:
            event.ignore()          # Annuler is there to stop it first
            return
        # The same question as Ctrl+N and Ouvrir, asked by the same code:
        # this copy used to close the window even when "Enregistrer" was
        # followed by a cancelled file dialog, and the work was gone.
        if self.project.dirty and not self.files.ask_to_keep_changes(
                discard="Quitter sans enregistrer",
                question="Voulez-vous l'enregistrer avant de quitter ?"):
            event.ignore()
            return
        self._save_layout()
        # An orderly exit: whatever happens to the work, it was the user's
        # call, so no copy is left to claim a crash on the next start.
        project_mod.clear_recovery()
        event.accept()
