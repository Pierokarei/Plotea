"""Every change made in the side panels can be undone, one step at a time.

The copy an undo goes back to used to be taken after the change: undoing a
single setting did nothing.
"""
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QSpinBox,
)

from plotea.core import demo, plotting
from plotea.ui.editing import BURST_MS
from plotea.ui.inspector import OptionalFloat
from plotea.ui.widgets import CheckList, ColorButton

pytestmark = pytest.mark.gui


@pytest.fixture
def bars(window):
    window.load_example("Viabilité cellulaire (barres, stats)")
    window._render_now()
    window.history.clear()
    return window


def state(window) -> dict:
    return window.current_spec().to_dict()


def change(widget) -> bool:
    """Operate a widget as a user would; False if it offers no other value."""
    if isinstance(widget, OptionalFloat):
        widget.setValue(3.0)
        widget.editingFinished.emit()
    elif isinstance(widget, QCheckBox):
        widget.toggle()
    elif isinstance(widget, QComboBox):
        if widget.count() < 2:
            return False
        widget.setCurrentIndex((widget.currentIndex() + 1) % widget.count())
    elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        old = widget.value()
        widget.stepUp()
        if widget.value() == old:
            widget.stepDown()
    elif isinstance(widget, QLineEdit):
        widget.setText("essai")
        widget.textEdited.emit("essai")
    elif isinstance(widget, CheckList):
        widget.changed.emit([])
        return False
    elif isinstance(widget, ColorButton):
        widget.setColor("#123456")
        widget.colorChanged.emit("#123456")
    return True


def test_every_setting_is_undone_and_redone(bars):
    tried = 0
    for index in range(len(bars.inspector._bindings)):
        widget, attr, _ = bars.inspector._bindings[index]
        before = state(bars)
        if not change(widget):
            continue
        bars._render_now()       # sets the size a theme or a span stands for
        after = state(bars)
        if after == before:
            continue
        tried += 1
        assert bars.a_undo.isEnabled(), attr
        bars.undo()
        assert state(bars) == before, attr
        bars.redo()
        assert state(bars) == after, attr
        bars.undo()
        bars.history.clear()
    assert tried > 70, tried


def test_two_changes_apart_are_two_steps(bars):
    spec = bars.current_spec()
    start = (spec.bar_edge, spec.grid_y)
    bars.inspector.chk_baredge.toggle()
    QTest.qWait(BURST_MS + 150)
    bars.inspector.chk_gridy.toggle()
    assert len(bars.history) == 1
    bars.undo()
    spec = bars.current_spec()
    assert (spec.bar_edge, spec.grid_y) == (not start[0], start[1])
    bars.undo()
    spec = bars.current_spec()
    assert (spec.bar_edge, spec.grid_y) == start


def test_the_type_of_plot_comes_back_with_its_settings(bars):
    before = state(bars)
    for button in bars.inspector.type_buttons.buttons():
        if button.property("plot_type") == "histogram":
            button.click()
    assert bars.current_spec().plot_type == "histogram"
    bars.undo()
    assert state(bars) == before


def test_the_quick_theme_and_the_table_are_undone(bars):
    before = state(bars)
    bars.set_theme("Science")
    bars.undo()
    assert state(bars) == before
    bars.project.add_dataset(demo.expression())
    bars._sync_inspector()
    bars._on_inspector_dataset(bars.project.datasets[-1].name)
    assert bars.current_spec().dataset != before["dataset"]
    bars.undo()
    assert state(bars) == before


def test_annotations_are_undone(bars):
    panel = bars.inspector
    steps = [state(bars)]
    panel._add_annotation()
    bars._commit_burst()
    steps.append(state(bars))
    panel.ann_text.setText("n = 12")
    panel.ann_text.textEdited.emit("n = 12")
    bars._commit_burst()
    steps.append(state(bars))
    panel._remove_annotation()
    assert not bars.current_spec().annotations
    for expected in reversed(steps):
        bars.undo()
        assert state(bars) == expected


def test_a_composite_figure_is_undone(bars):
    bars.new_panel()
    editor = bars.panel_editor
    bars.history.clear()
    before = bars.current_panel().to_dict()
    editor.chk_sharey.toggle()
    bars.undo()
    assert bars.current_panel().to_dict() == before
    editor.txt_name.setText("Figure 3")
    editor.txt_name.textEdited.emit("Figure 3")
    assert bars.current_panel().name == "Figure 3"
    bars.undo()
    assert bars.current_panel().to_dict() == before


def test_a_cell_edited_right_after_a_setting(bars):
    """The two used to make one step, which kept the new value."""
    model = bars.data_panel.model
    column = list(model.dataframe().columns).index("Viabilité")
    was = model.dataframe().iat[0, column]
    edge = bars.current_spec().bar_edge
    bars.inspector.chk_baredge.toggle()
    model.setData(model.index(0, column), "999")
    bars.undo()
    assert bars.data_panel.model.dataframe().iat[0, column] == was
    assert bars.current_spec().bar_edge is not edge
    bars.undo()
    assert bars.current_spec().bar_edge is edge


def test_an_action_right_after_a_setting(bars):
    edge = bars.current_spec().bar_edge
    bars.inspector.chk_baredge.toggle()
    bars.duplicate_plot()
    assert len(bars.history) == 2
    bars.undo()
    assert len(bars.project.plots) == 1
    assert bars.current_spec().bar_edge is not edge
    bars.undo()
    assert bars.current_spec().bar_edge is edge
    bars.redo()
    assert len(bars.project.plots) == 1
    bars.redo()
    assert len(bars.project.plots) == 2


def test_a_change_after_an_undo_is_not_lost_by_redo(bars):
    spec = bars.current_spec()
    grid = spec.grid_y
    bars.inspector.chk_baredge.toggle()
    bars.undo()
    bars.inspector.chk_gridy.toggle()
    bars.redo()
    assert bars.current_spec().grid_y is not grid


# --------------------------------------------------------------------------
# What a click changes besides its own setting: nothing
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(demo.EXAMPLES))
def test_leaving_a_box_untouched_changes_nothing(window, name):
    window.load_example(name)
    window._render_now()
    window._sync_inspector()
    window.history.clear()
    before = state(window)
    window.inspector.f_ymin.editingFinished.emit()
    assert state(window) == before
    window._commit_burst()
    assert not window.history.can_undo()


def shown(window) -> list:
    from matplotlib.colors import to_hex
    window._render_now()
    return [to_hex(bar.get_facecolor())
            for bar in window.canvas.figure.axes[0].patches]


def test_a_palette_colours_the_series(bars):
    first = shown(bars)
    bars.inspector.chk_baredge.toggle()
    assert bars.current_spec().custom_colors == {}
    bars.inspector.cmb_palette.setCurrentText("Okabe-Ito (CB-safe)")
    second = shown(bars)
    assert not set(first) & set(second)
    bars.inspector.cmb_palette.setCurrentIndex(0)
    assert shown(bars) == first
    bars.set_theme("Science")
    assert shown(bars) != first


def test_a_colour_chosen_stays_through_palettes(bars):
    button = bars.inspector._color_buttons["Drogue A"]
    button.setColor("#123456")
    button.colorChanged.emit("#123456")
    assert bars.current_spec().custom_colors == {"Drogue A": "#123456"}
    bars.inspector.cmb_palette.setCurrentText("Okabe-Ito (CB-safe)")
    colours = shown(bars)
    assert colours[1] == "#123456" and colours.count("#123456") == 1


def test_a_project_with_colours_frozen_by_a_click(bars):
    spec = bars.current_spec()
    names = list(bars.inspector._color_buttons)
    spec.custom_colors = dict(zip(names, plotting.series_colors(spec, names)))
    # a colour chosen for a series this plot does not show at the moment
    spec.custom_colors["Placebo"] = "#654321"
    first = shown(bars)
    bars.inspector.cmb_palette.setCurrentText("Okabe-Ito (CB-safe)")
    assert not set(first) & set(shown(bars))
    assert bars.current_spec().custom_colors == {"Placebo": "#654321"}
