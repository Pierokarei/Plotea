"""Settings read from a file, before anything uses them.

A project comes from a colleague, a repository, a disk that failed. What it
holds is not trusted to be what Plotea wrote: a text where a number is due,
a width of 10^308 mm or a colour that is none stopped the window in the
middle of a drawing, long after the file was opened. Here every setting is
checked against its declared type, and what does not fit goes back to its
default - and is named, so that nothing changes without a word.
"""
from __future__ import annotations

from dataclasses import MISSING, fields
from numbers import Real

from matplotlib.colors import is_color_like
from matplotlib.markers import MarkerStyle

from .enums import PANEL_FIELDS, SPEC_FIELDS
from .plotspec import Annotation, PlotSpec
from .themes import PALETTES, THEMES

#: Beyond, a square overflows: no measurement reaches it.
HUGE = 1e150

#: What the drawing can take - wider than what the interface offers.
RANGES = {
    "width_mm": (10, 1000), "height_mm": (10, 1000), "legend_ncol": (1, 50),
    "tick_rotation": (-360, 360), "y_break_top": (0.05, 0.95),
    "line_width": (0, 50), "marker_size": (0, 200), "alpha": (0, 1),
    "fill_alpha": (0, 1), "error_capsize": (0, 100), "bins": (1, 10_000),
    "box_width": (0.01, 5), "violin_bw": (0, 100), "bar_width": (0.01, 5),
    "point_size": (0, 200), "point_alpha": (0, 1), "jitter_width": (0, 5),
    "volcano_min": (0, HUGE), "volcano_labels": (0, 100_000),
    "outlier_q": (0.01, 50),
    "stats_bracket_gap": (0, 5), "dpi_preview": (20, 1200),
    "rows": (0, 50), "cols": (1, 50), "letter_size": (1, 100),
    "wspace": (0, 10), "hspace": (0, 10), "size": (1, 500),
}

#: The texts that must be one of a list; "" is the palette of the theme.
KNOWN = {
    "theme": set(THEMES),
    "palette": {""} | set(PALETTES),
    "marker": {str(m) for m in MarkerStyle.markers},
    "line_style": {"-", "--", "-.", ":", "None", "none", " ", ""},
    "ha": {"left", "center", "right"},
}


class Unfit(ValueError):
    """A value that cannot be what its name says."""


def _text(value) -> str:
    if not isinstance(value, str):
        raise Unfit
    # half a character, which nothing can write or draw
    return value.encode("utf-8", "replace").decode("utf-8")


def _number(name: str, value, whole: bool):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise Unfit
    # neither an infinity nor a NaN is within any range
    low, high = RANGES.get(name, (-HUGE, HUGE))
    if not low <= value <= high or (whole and value != int(value)):
        raise Unfit
    return int(value) if whole else float(value)


def _colours(value, said: list) -> dict:
    if not isinstance(value, dict):
        raise Unfit
    kept = {_text(k): v for k, v in value.items()
            if isinstance(v, str) and is_color_like(v)}
    if len(kept) < len(value) and "custom_colors" not in said:
        said.append("custom_colors")
    return kept


def _tables(value, said: list) -> dict:
    """How each table was last shown: settings again, one level down."""
    if not isinstance(value, dict):
        raise Unfit
    return {_text(name): settings(PlotSpec, kept, said, nested=True)
            for name, kept in value.items() if isinstance(kept, dict)}


def _labels(value, said: list) -> list:
    if not isinstance(value, list):
        raise Unfit
    return [settings(Annotation, label, said) for label in value
            if isinstance(label, dict)]


def _fit(name: str, kind: str, value, said: list):
    if name == "per_table":
        return _tables(value, said)
    if name == "annotations":
        return _labels(value, said)
    if name == "custom_colors":
        return _colours(value, said)
    if kind == "bool":
        if value not in (True, False) or isinstance(value, float):
            raise Unfit
        return bool(value)
    if kind == "str":
        text = _text(value)
        choices = SPEC_FIELDS.get(name) or PANEL_FIELDS.get(name)
        if choices is not None and not choices.knows(text):
            raise Unfit
        if name in KNOWN and text not in KNOWN[name]:
            raise Unfit
        if name == "color" and not is_color_like(text):
            raise Unfit
        return text
    if kind.startswith("list"):
        if not isinstance(value, list):
            raise Unfit
        return [_text(item) for item in value]
    if value is None and "None" in kind:
        return None
    return _number(name, value, whole=kind == "int")


def settings(cls, data: dict, said: list, nested: bool = False) -> dict:
    """The settings of `cls` found in `data`, each of the type declared.

    Names nobody knows - a later version's - are left out, as before. The
    names of those that did not fit are added to `said`.
    """
    out = {}
    for item in fields(cls):
        if item.name not in data or (nested and item.name == "per_table"):
            continue
        try:
            out[item.name] = _fit(item.name, str(item.type),
                                  data[item.name], said)
        except (Unfit, OverflowError, TypeError):
            if item.name not in said:
                said.append(item.name)
            if not nested:
                out[item.name] = (item.default if item.default is not MISSING
                                  else item.default_factory())
    return out
