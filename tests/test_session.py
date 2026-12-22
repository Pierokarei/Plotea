"""Application icon, remembered layout and remembered folder."""
import os
import sys

from PyQt6.QtCore import QSettings, QSize

from plotea import resources
from plotea.ui.main_window import MainWindow
from plotea.ui.session import SessionMemory, user_settings


def test_the_tests_never_touch_the_real_preferences(closer, monkeypatch,
                                                    tmp_path):
    """setDefaultFormat and setPath do not apply to QSettings("Plotea",
    "Plotea"): the suite used to rewrite the installed Plotea's layout,
    in the registry on Windows and in its .plist on macOS."""
    def inside(settings, folder) -> bool:
        # Qt writes "/" on Windows too, where the folder has "\\"
        return os.path.dirname(os.path.normpath(
            settings.fileName())) == os.path.normpath(folder)

    real = QSettings("Plotea", "Plotea").fileName()
    win = MainWindow()
    assert win.settings.fileName() != real
    assert inside(win.settings, os.environ["PLOTEA_CONFIG_DIR"])
    closer(win)
    monkeypatch.setenv("PLOTEA_CONFIG_DIR", str(tmp_path))
    assert inside(SessionMemory().settings, str(tmp_path))
    monkeypatch.delenv("PLOTEA_CONFIG_DIR")
    assert user_settings().fileName() == real      # read only: not written


def test_icon_is_drawn_at_every_size():
    icon = resources.app_icon()
    assert not icon.isNull()
    for size in (16, 32, 256):
        pixmap = icon.pixmap(QSize(size, size))
        assert not pixmap.isNull(), size
        assert pixmap.width() > 0


def test_icon_has_visible_content():
    """Not a blank square: the tile and the three bars must be there."""
    image = resources.logo_pixmap(64).toImage()
    colours = {image.pixelColor(x, y).name()
               for x in range(8, 56, 4) for y in range(8, 56, 4)}
    assert len(colours) >= 3, colours
    assert resources.BACKGROUND.lower() in {c.lower() for c in colours}
    corner = image.pixelColor(0, 0)
    assert corner.alpha() == 0, "les coins doivent etre transparents"


def test_icon_files_exist_for_packaging():
    for extension in (".png", ".ico"):
        path = resources.icon_path(extension)
        assert path and os.path.getsize(path) > 500, extension


def test_window_carries_the_icon(closer):
    win = MainWindow()
    assert not win.windowIcon().isNull()
    closer(win)


def test_layout_survives_a_restart(closer):
    """isHidden, not isVisible: nothing is ever visible on a headless screen,
    and the virtual screen clamps window sizes."""
    first = MainWindow()
    first.resize(1200, 800)
    first.dock_stats.hide()
    first._save_layout()
    saved = bytes(first.saveState())
    closer(first)

    second = MainWindow()
    second._restore_layout()
    assert second.dock_stats.isHidden(), "l'etat des panneaux est perdu"
    assert bytes(second.saveState()) == saved, "disposition non restauree"
    closer(second)


def test_reset_puts_the_panels_back(closer):
    win = MainWindow()
    win.dock_stats.hide()
    win.dock_inspector.setFloating(True)
    win.reset_layout()
    assert not win.dock_stats.isHidden()
    assert not win.dock_inspector.isFloating()
    assert win.settings.value("windowState") is None
    closer(win)


def test_last_folder_is_remembered(closer):
    win = MainWindow()
    target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out")
    win._remember_dir(os.path.join(target, "figure.png"))
    assert win.last_dir() == target, win.last_dir()

    # a folder that no longer exists must not break the next dialog
    win.settings.setValue("lastDir", os.path.join(target, "disparu"))
    assert os.path.isdir(win.last_dir()), win.last_dir()
    closer(win)


def test_corrupt_settings_do_not_block_startup(closer):
    settings = user_settings()
    settings.setValue("geometry", "ceci n'est pas une geometrie")
    settings.setValue("windowState", 42)
    win = MainWindow()
    win._restore_layout()          # must swallow it and carry on
    assert win.isEnabled()
    closer(win)


def test_layout_saved_on_close(closer):
    win = MainWindow()
    win.resize(1100, 720)
    closer(win)                    # closeEvent must persist the layout
    assert user_settings().value("geometry") is not None


def _run_entry(command: list[str]) -> str:
    """Start the app through `command` in self-test mode and return stdout."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PLOTEA_SELFTEST="1", QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(command, capture_output=True, text=True, env=env,
                            cwd=root, timeout=240)
    assert result.returncode == 0, result.stderr[-900:]
    return result.stdout


def test_entry_script_runs_standalone():
    """run_plotea.py must work when run as a top-level script.

    PyInstaller executes it outside any package, so a relative import here
    would break the packaged application while leaving `python -m plotea` fine.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = _run_entry([sys.executable, os.path.join(root, "run_plotea.py")])
    assert "correctement" in out, out


def test_module_entry_still_works():
    out = _run_entry([sys.executable, "-m", "plotea"])
    assert "correctement" in out, out
