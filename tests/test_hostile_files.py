"""Files that are damaged, or made to harm, and values nothing prepares
for: refused or set aside with a reason, never a window that breaks."""
import json
import os
import random
import re
import zipfile

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from plotea.core import (
    checked,
    demo,
    diagnostics,
    fitting,
    guards,
    plotting,
    pzfx,
    safefile,
    script,
    versions,
)
from plotea.core import project as project_mod
from plotea.core import stats as st
from plotea.core.panel import Panel
from plotea.core.plotspec import Annotation, PlotSpec
from plotea.core.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("PLOTEA_CONFIG_DIR", str(tmp_path / "config"))
    return tmp_path / "config"


@pytest.fixture
def rewritten(tmp_path):
    """A sound project whose description is then altered."""
    ds = demo.viability()
    project = Project()
    project.add_dataset(ds)
    project.add_plot(PlotSpec(**{**ds.meta["plot"], "name": "Un",
                                 "dataset": ds.name}))
    project.add_panel(Panel(name="Planche", plots=["Un"]))
    whole = project.save(str(tmp_path / "entier.plotea"))

    def write(change) -> str:
        path = str(tmp_path / "change.plotea")
        with zipfile.ZipFile(whole) as old, \
                zipfile.ZipFile(path, "w") as new:
            meta = json.loads(old.read("project.json"))
            changed = change(meta)
            meta = meta if changed is None else changed
            for name in old.namelist():
                new.writestr(name, old.read(name) if name != "project.json"
                             else json.dumps(meta))
        return path
    return write


def draw(spec, df):
    figure = Figure(figsize=(3.5, 2.7))
    info = plotting.render(figure, spec, df)
    figure.draw_without_rendering()
    return figure, info


# --------------------------------------------------------------------------
# Settings of the wrong kind
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name,value", [
    ("width_mm", 1e308), ("width_mm", "89"), ("width_mm", None),
    ("alpha", -1), ("alpha", True), ("bins", 2.5), ("bins", 10 ** 400),
    ("bins", 10 ** 9), ("title", ["a"]), ("title", 3), ("show_legend", "x"),
    ("show_legend", 1.0), ("y", "Viabilité"), ("y", [1]), ("xmin", "0"),
    ("xmin", float("nan")), ("marker", "}"), ("line_style", "~"),
    ("theme", "Inconnu"), ("plot_type", "camembert"), ("plot_type", 4),
    ("custom_colors", []), ("custom_colors", {"a": "rouge vif"}),
    ("annotations", {}), ("per_table", 3),
])
def test_a_setting_that_does_not_fit_goes_back_to_its_default(
        rewritten, name, value):
    project = Project.load(rewritten(
        lambda meta: meta["plots"][0].update({name: value})))
    assert getattr(project.plots[0], name) == getattr(PlotSpec(), name)
    assert len(project.load_warnings) == 1
    assert "« Un »" in project.load_warnings[0]
    assert name in project.load_warnings[0]


def test_what_fits_is_untouched():
    """Every setting, of every example, and of a plot with all of them."""
    specs = [PlotSpec(), PlotSpec(
        annotations=[Annotation("n = 3", 0.1, 0.9, 7, "red").__dict__],
        custom_colors={"a": "#112233"}, xmin=-1.5, xmax=3, y=["a", "b"],
        per_table={"T": {"title": "Un", "ymax": 4.0}}, legend_ncol=2)]
    specs += [PlotSpec(**ds.meta["plot"]) for ds in (
        demo.viability(), demo.follow_up(), demo.two_factor(),
        demo.survival(), demo.standard_curve())]
    for spec in specs:
        said = []
        data = json.loads(json.dumps(spec.to_dict()))
        kept = PlotSpec.from_dict(checked.settings(PlotSpec, data, said))
        assert not said
        assert kept.to_dict() == spec.to_dict()
    said = []
    panel = Panel(plots=["a", ""], rows=2)
    assert checked.settings(Panel, panel.to_dict(), said) == panel.to_dict()
    assert not said


def test_every_choice_of_the_interface_fits(window):
    """The check is wider than what the widgets allow, or a project saved
    by Plotea would reopen changed."""
    from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox

    seen = 0
    for widget, attr, _ in window.inspector._bindings:
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            values = [widget.minimum(), widget.maximum()]
        elif isinstance(widget, QComboBox) and attr in (
                {*checked.SPEC_FIELDS, *checked.KNOWN}):
            values = [widget.itemData(i) or widget.itemText(i)
                      for i in range(widget.count())]
            if attr == "palette":
                values = [v for v in values if v in checked.PALETTES]
        else:
            continue
        for value in values:
            said = []
            checked.settings(PlotSpec, {attr: value}, said)
            assert not said, (attr, value)
            seen += 1
    assert seen > 150


def test_labels_of_older_versions_are_still_read():
    said = []
    checked.settings(PlotSpec, {"plot_type": "Barres + erreurs",
                                "stats_test": "t de Welch"}, said)
    assert not said


def test_the_settings_of_other_tables_are_checked_too(rewritten):
    project = Project.load(rewritten(lambda meta: meta["plots"][0].update(
        per_table={"Autre": {"alpha": "x", "title": "Gardé", "per_table": 1},
                   "Rien": 4})))
    assert project.plots[0].per_table == {"Autre": {"title": "Gardé"}}
    assert "alpha" in project.load_warnings[0]


def test_half_a_character_is_replaced(rewritten, tmp_path):
    project = Project.load(rewritten(
        lambda meta: meta["plots"][0].update(title="a\ud800b")))
    assert project.plots[0].title == "a?b"
    project.save(str(tmp_path / "encore.plotea"))


def test_two_things_of_one_name_are_told_apart(rewritten):
    def twice(meta):
        meta["plots"] *= 2
        meta["datasets"] *= 2
    project = Project.load(rewritten(twice))
    assert project.plot_names() == ["Un", "Un (2)"]
    assert len(set(project.dataset_names())) == 2


@pytest.mark.parametrize("change", [
    lambda meta: [], lambda meta: "x", lambda meta: 3,
    lambda meta: {**meta, "plots": {}}, lambda meta: {**meta, "plots": [1]},
    lambda meta: {**meta, "datasets": "x"},
    lambda meta: {**meta, "panels": [None]}])
def test_a_description_of_another_shape_is_refused(rewritten, change):
    with pytest.raises(project_mod.NotAProject, match="projet Plotea"):
        Project.load(rewritten(change))


@pytest.mark.parametrize("content", [
    b"rien", b"", b"{", b"\xff\xfe\x00", b"[" * 200_000])
def test_a_file_that_is_no_project_says_so(tmp_path, content):
    path = tmp_path / "x.plotea"
    path.write_bytes(content)
    with pytest.raises(project_mod.NotAProject):
        Project.load(str(path))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("project.json", content)
    with pytest.raises(project_mod.NotAProject):
        Project.load(str(path))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("autre", content)
    with pytest.raises(project_mod.NotAProject):
        Project.load(str(path))


JUNK = [None, [], {}, "x", -1, 1e308, float("nan"), True, [["a"]], {"a": 1},
        "$\\bad{$", 10 ** 400, "\ud800", 0, "", [None], -1e-300]


def test_junk_in_any_setting_opens_draws_and_saves(window, rewritten,
                                                   tmp_path, monkeypatch):
    """Each setting in turn holds something absurd."""
    draws = random.Random(3)
    diagnostics.LOG.clear()
    for name in PlotSpec.__dataclass_fields__:
        value = draws.choice(JUNK)
        path = rewritten(
            lambda meta, n=name, v=value: meta["plots"][0].update({n: v}))
        assert window.files.load(path), (name, value)
        window.tabbar.setCurrentIndex(0)
        window._render_now()
        broken = [e for e in diagnostics.LOG.entries
                  if e.context != "Projet incomplet"]
        assert not broken, (name, value, broken[0].full())
    window.project.save(str(tmp_path / "fin.plotea"))


def test_opened_by_a_double_click_it_says_what_is_lost(window, rewritten):
    from plotea.app import open_arguments

    path = rewritten(lambda meta: meta["plots"][0].update(alpha="x"))
    assert open_arguments(window, ["plotea", path])
    assert "alpha" in window.statusBar().currentMessage()


# --------------------------------------------------------------------------
# A small file that fills the memory
# --------------------------------------------------------------------------
@pytest.fixture
def bomb(tmp_path):
    path = tmp_path / "piege.plotea"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project.json", "{}")
        with archive.open("data/a.csv", "w") as member:
            for _ in range(41):
                member.write(b"0" * 5_000_000)
    return str(path)


def test_a_swollen_file_is_asked_about(window, bomb, tmp_path, monkeypatch):
    asked, opened = [], []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda parent, title, text, *a: asked.append(text)
        or QMessageBox.StandardButton.No))
    monkeypatch.setattr(Project, "load", classmethod(
        lambda cls, path: opened.append(path) or cls()))
    from plotea.app import open_arguments

    assert not window.files.load(bomb)
    assert not open_arguments(window, ["plotea", bomb])
    book = str(tmp_path / "piege.xlsx")
    os.rename(bomb, book)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (book, "")))
    monkeypatch.setattr("plotea.ui.main_window.ImportDialog",
                        lambda path, *a: opened.append(path))
    window.import_data()
    assert len(asked) == 3 and not opened
    assert "205" in asked[0]


def test_ordinary_files_are_not_asked_about(rewritten, tmp_path):
    assert safefile.swollen(rewritten(lambda meta: None)) == 0
    text = tmp_path / "a.csv"
    text.write_text("a;b\n1;2\n", encoding="utf-8")
    assert safefile.swollen(str(text)) == 0
    assert safefile.swollen(str(tmp_path / "absent")) == 0


# --------------------------------------------------------------------------
# Prism files
# --------------------------------------------------------------------------
PRISM = ('<GraphPadPrismFile><Table TableType="OneWay"><Title>T</Title>'
         '<YColumn><Title>A</Title><Subcolumn><d>1</d></Subcolumn></YColumn>'
         '</Table></GraphPadPrismFile>')
DTD = '<!DOCTYPE GraphPadPrismFile [<!ENTITY a "b">]>'


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
@pytest.mark.parametrize("before", ["", "<!-- " + "x" * 6000 + " -->"])
def test_a_document_type_is_refused_wherever_it_is(tmp_path, encoding,
                                                   before):
    path = tmp_path / "f.pzfx"
    head = f'<?xml version="1.0" encoding="{encoding}"?>'
    path.write_bytes((head + before + PRISM).encode(encoding))
    assert len(pzfx.read_pzfx(str(path)).tables) == 1
    path.write_bytes((head + before + DTD + PRISM).encode(encoding))
    with pytest.raises(pzfx.PzfxError):
        pzfx.read_pzfx(str(path))


# --------------------------------------------------------------------------
# Plotea's own files
# --------------------------------------------------------------------------
def test_a_style_that_cannot_be_read_is_not_lost(config):
    project_mod.save_preset("Revue", {"theme": "Nature", "alpha": 0.5})
    path = config / "presets.json"
    path.write_text(json.dumps({
        "Revue": {"theme": "Nature", "alpha": "x"}, "Rien": 3}),
        encoding="utf-8")
    assert project_mod.load_presets() == {"Revue": {"theme": "Nature"}}
    path.write_text('{"Revue": {"theme"', encoding="utf-8")
    assert project_mod.load_presets() == {}
    project_mod.save_preset("Autre", {"alpha": 0.5})
    assert project_mod.load_presets() == {"Autre": {"alpha": 0.5}}
    assert (config / "presets-illisible.json").read_text(
        encoding="utf-8") == '{"Revue": {"theme"'


def test_deleting_a_style_is_all_or_nothing(config, monkeypatch):
    project_mod.save_preset("A", {"alpha": 0.5})
    project_mod.save_preset("B", {"alpha": 0.6})

    def no_disk(path):
        raise OSError("disque plein")
    with monkeypatch.context() as patch:
        patch.setattr(safefile, "sync", no_disk)
        with pytest.raises(OSError):
            project_mod.delete_preset("A")
    assert set(project_mod.load_presets()) == {"A", "B"}
    project_mod.delete_preset("A")
    assert set(project_mod.load_presets()) == {"B"}


def test_notes_beside_the_copies_may_be_anything(config, tmp_path):
    project = Project(name="Essai")
    path = project.save(str(tmp_path / "p.plotea"))
    project.save(path)
    entry = versions.versions(project.uid)[0]
    project_mod.write_recovery(project)
    for beside in (entry["path"], project_mod.recovery_path()):
        with open(beside[:-len(".plotea")] + ".json", "w") as handle:
            handle.write("[1, 2]")
    assert versions.versions(project.uid)[0]["path"] == entry["path"]
    assert project_mod.recovery_info()["name"]
    project_mod.clear_recovery()


def test_a_damaged_file_written_over_is_kept(config, tmp_path):
    path = tmp_path / "p.plotea"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("project.json", "[]")
    before = path.read_bytes()
    project = Project(name="Essai")
    project.save(str(path))
    (kept,) = versions.versions(project.uid)
    with open(kept["path"], "rb") as handle:
        assert handle.read() == before


def test_the_log_file_stays_small(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "MAX_BYTES", 5000)
    log = diagnostics.Log(path=str(tmp_path / "journal.log"))
    for number in range(400):
        log.record("Essai", f"erreur {number}", "détail\nà lire")
    assert os.path.getsize(log.path) < 5500
    with open(log.path, encoding="utf-8") as handle:
        lines = handle.read()
    assert "erreur 399" in lines and "erreur 0\n" not in lines


def test_the_tests_run_without_the_right_to_write():
    path = os.path.join(HERE, "..", ".github", "workflows", "tests.yml")
    if not os.path.exists(path):
        pytest.skip("hors du dépôt")
    with open(path, encoding="utf-8") as handle:
        assert re.search(r"^permissions:\n  contents: read$", handle.read(),
                         re.M)


# --------------------------------------------------------------------------
# Values nothing prepares for
# --------------------------------------------------------------------------
def frame(values, **others) -> pd.DataFrame:
    count = len(values)
    return pd.DataFrame({"g": (["a", "b"] * count)[:count], "v": values,
                         "x": np.arange(1.0, count + 1), **others})


@pytest.mark.parametrize("kind", list(plotting.DRAWERS))
def test_infinite_values_are_left_out_and_said(kind):
    values = [1.0, 2, 3, 4, 5, 6, 7, 8, np.inf, 1e200]
    spec = PlotSpec(plot_type=kind, group="g", y=["v"], x="x",
                    stats_enabled=True, design="independent")
    diagnostics.LOG.clear()
    _, info = draw(spec, frame(values))
    assert not diagnostics.LOG.entries, diagnostics.LOG.text()
    assert any("2 valeur(s) infinie(s)" in w and "« v »" in w
               for w in info.warnings)
    if kind == "bar":
        assert [r["n"] for r in info.descriptives] == [4, 4]


def test_an_infinite_name_is_only_a_name():
    df = pd.DataFrame({"g": ["inf", "inf", "b", "b"], "v": [1.0, 2, 3, 4]})
    _, info = draw(PlotSpec(plot_type="bar", group="g", y=["v"]), df)
    assert info.groups == ["inf", "b"] and not info.warnings
    kept = guards.usable(PlotSpec(group="g", x="g", y=["v"]), df, [])[1]
    assert kept["g"].tolist() == ["inf", "inf", "b", "b"]


def test_the_exported_script_leaves_them_out_too():
    spec = PlotSpec(plot_type="bar", group="g", y=["v"], stats_enabled=True,
                    design="independent")
    made = script.build(spec, frame([1.0, 2, 3, 4, 5, 6.5, np.inf, 8]), "e")
    assert any("infinie" in note for note in made.notes)
    outcome = script.check(made, "e")
    assert outcome.ok, outcome.error or outcome.different


@pytest.mark.parametrize("kind", ["bar", "box", "violin", "heatmap",
                                  "contingency", "paired", "bland_altman"])
@pytest.mark.parametrize("twice", ["subgroup", "stats_pair_by"])
def test_a_column_chosen_twice(kind, twice):
    spec = PlotSpec(plot_type=kind, group="g", y=["v"], stats_enabled=True,
                    **{twice: "g"})
    diagnostics.LOG.clear()
    _, info = draw(spec, frame([1.0, 2, 3, 4, 5, 6.5]))
    assert not diagnostics.LOG.entries, diagnostics.LOG.text()
    assert any("groupe" in w for w in info.warnings)
    assert getattr(spec, twice) == "g", "le réglage a été changé"


@pytest.mark.parametrize("values", [
    [5.0] * 6, [0.1 + 0.2, 0.3, 0.3, 0.3, 0.1 + 0.2, 0.3], [1e-300] * 6,
    [1e-300, 2e-300, 3e-300, 1e-300, 5e-300, 2e-300], [0.0] * 6])
@pytest.mark.parametrize("kind", ["violin", "histogram", "heatmap", "bar"])
def test_values_that_hardly_differ(kind, values):
    diagnostics.LOG.clear()
    draw(PlotSpec(plot_type=kind, group="g" if kind != "heatmap" else "",
                  y=["v"], hist_kde=True), frame(values))
    assert not diagnostics.LOG.entries, diagnostics.LOG.text()


def test_a_violin_that_can_be_estimated_is_untouched():
    values = np.random.default_rng(1).normal(size=30)
    assert guards.spread(values, None) is values
    assert np.array_equal(guards.edges(values, "auto"),
                          np.histogram_bin_edges(values, "auto"))


@pytest.mark.parametrize("kind", ["bar", "scatter", "box"])
def test_a_logarithm_of_nothing_positive(kind):
    spec = PlotSpec(plot_type=kind, group="g", y=["v"], x="x", log_y=True)
    figure, info = draw(spec, frame([-1.0, -2, -3, -4]))
    assert figure.axes[0].get_yscale() == "linear"
    assert any("Échelle log Y impossible" in w for w in info.warnings)
    figure, info = draw(spec, frame([-1.0, 2, 3, 4]))
    assert figure.axes[0].get_yscale() == "log"
    assert not any("impossible" in w for w in info.warnings)


def test_the_script_has_the_scale_that_was_drawn():
    spec = PlotSpec(plot_type="scatter", x="x", y=["v"], log_x=True,
                    log_y=True)
    made = script.build(spec, frame([-1.0, -2, -3, -4]), "e")
    assert 'set_xscale("log")' in made.code
    assert 'set_yscale("log")' not in made.code


@pytest.mark.parametrize("values", [
    [1.0, 2, 3], [5.0] * 3, [1e-300, 2e-300, 3e-300],
    [1e15, 1e15 + 0.125, 1e15 + 0.25], [1e149, -1e149, 0.0]])
@pytest.mark.parametrize("settings", [
    {}, {"log_x": True, "log_y": True}, {"heat_cmap": "rdbu"}])
def test_a_heat_map_has_no_logarithm(values, settings):
    diagnostics.LOG.clear()
    figure, _ = draw(PlotSpec(plot_type="heatmap", y=["v"], **settings),
                     frame(values))
    assert not diagnostics.LOG.entries, diagnostics.LOG.text()
    assert figure.axes[0].get_yscale() == "linear"


def test_a_dollar_is_not_always_a_formula():
    df = frame([1.0, 2, 3, 4])
    df["g"] = ["a$\\b", "a$\\b", "10$ à 20$", "10$ à 20$"]
    df.loc[2:, "g"] = "$\\bad{$"
    spec = PlotSpec(plot_type="bar", group="g", y=["v"],
                    title="$\\bad{$", ylabel="$\\mu$g")
    figure, info = draw(spec, df)
    ax = figure.axes[0]
    assert not ax.title.get_parse_math()
    assert ax.yaxis.label.get_parse_math(), "une vraie formule est gardée"
    assert sum("Formule illisible" in w for w in info.warnings) == 1
    figure, _ = draw(PlotSpec(plot_type="bar", y=["$\\bad{$"]), df)


def test_a_figure_that_cannot_be_drawn_says_why(window, monkeypatch):
    canvas = window.canvas.canvas
    real, calls = canvas.draw, []

    def once():
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("trop grand $\\bad{$")
        real()
    monkeypatch.setattr(canvas, "draw", once)
    window._render_now()
    assert "trop grand" in window.canvas.figure.texts[0].get_text()
    assert any("trop grand" in w for w in window.canvas.last_info.warnings)


def test_decimals_are_not_counts():
    assert st.contingency_effects([[1.5, 2], [3, 4]]) == []
    assert st.contingency_effects([[1, -2], [3, 4]]) == []
    assert st.contingency_effects([[1, 2], [3, 4]])


def test_a_weight_that_does_not_exist():
    x = np.arange(6.0)
    found = fitting.fit(x, np.zeros(6), "linear", weight="y2")
    assert not found.ok and found.message
    found = fitting.fit(x, (x + 1) * 1e-200, "linear", weight="y2")
    assert not found.ok and "Pondération" in found.message


def test_doses_taken_for_logarithms_are_not_an_error():
    x = np.array([1.0, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7])
    found = fitting.fit(x, 100 / (1 + x / 5e5), "hill4_log")
    assert not found.ok or "EC50" in found.extra
