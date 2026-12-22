"""A problem report: what a developer needs, and nothing of the user's.

A report ends up on a public page, and an error log speaks of files, folders
and columns: "essai_Dupont.csv", a session name, the very value that could
not be read. So the text is masked before anyone sees it - files, folders,
quoted names and values - and it is shown, to be read and corrected, before
anything leaves the computer. The data themselves are never part of it.

Plotea sends nothing: it opens GitHub's own form, filled in through its
address. Addresses are short, about two thousand characters on Windows;
what does not fit is handed back, to be pasted.
"""
from __future__ import annotations

import dataclasses
import platform
import re
import sys
from urllib.parse import quote

from .. import __version__
from ..i18n import language, tr
from . import diagnostics
from .enums import SPEC_FIELDS
from .plotspec import PlotSpec

NEW_ISSUE = "https://github.com/Pierokarei/Plotea/issues/new"
TEMPLATE = "bug.yml"

#: Windows hands an address to the browser through a call that cuts it at
#: 2048 characters; GitHub itself refuses them somewhere above 6000.
MAX_URL = 1900

#: The last errors are the ones the report is about.
MAX_ERRORS = 5
#: Lines kept at each end of a long error - where it started, what failed -
#: and the length past which a line is data rather than a message.
MAX_LINES = 40
MAX_LINE = 500


# --------------------------------------------------------------------------
# What must not be published
# --------------------------------------------------------------------------
_KINDS = (r"\.(plotea|csv|tsv|txt|xlsx|xlsm|xls|pzfx|prism|png|pdf|svg|eps"
          r"|tiff?|jpe?g|html?|docx?|pptx?)\b")
_FILES = [re.compile(pattern + _KINDS, re.I) for pattern in (
    r"(?<=')[^'\n]*?", r"(?<=\")[^\"\n]*?",          # quoted, spaces and all
    r"(?:[A-Za-z]:[\\/]|~[\\/]|(?<![\w.])/)[^\n'\"<>|]*?",      # from a root
    r"[^\s'\"<>|()«»“”]+")]                              # a bare file name
_ACCOUNT = re.compile(
    r"([\\/]+(?:Users|home|Utilisateurs)[\\/]+)[^\\/\n'\"<>|]+", re.I)
_NAMED = re.compile(r"«[^»\n]*»|“[^”\n]*”")
_ERROR = re.compile(r"^(.*?\b\w*(?:Error|Exception|Warning|Interrupt))"
                    r"(: )(.*)$", re.M)
_QUOTED = re.compile(r"'([^'\n]*)'|\"([^\"\n]*)\"")
_CODE_ERRORS = ("AttributeError", "NameError", "ImportError", "TypeError",
                "ModuleNotFoundError")


def private(text: str) -> str:
    """`text` without file names, account names, or quoted names and values.

    In the message of an error, a quoted word is mostly the user's: a column
    that is missing, a cell that is not a number. It is kept only where it
    names a piece of the program.
    """
    for pattern in _FILES:
        text = pattern.sub(lambda m: f"<{tr('fichier')} .{m.group(1)}>",
                           text)
    text = _ACCOUNT.sub(r"\1<…>", text)
    text = _NAMED.sub("« … »", text)

    def message(found):
        code = found.group(1).endswith(_CODE_ERRORS)

        def word(quoted):
            inside = quoted.group(1) or quoted.group(2) or ""
            if inside.startswith("<") or (
                    code and re.fullmatch(r"[A-Za-z_][\w.]*", inside,
                                          re.ASCII)):
                return quoted.group(0)
            return "'…'"
        return found.group(1) + found.group(2) + _QUOTED.sub(
            word, found.group(3))
    return _ERROR.sub(message, text)


# --------------------------------------------------------------------------
# What helps
# --------------------------------------------------------------------------
def system() -> str:
    """The system and its version, in words."""
    machine = platform.machine()
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]} ({machine})"
    if sys.platform.startswith("win"):
        return f"Windows {platform.release()} {platform.version()} ({machine})"
    try:
        name = platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, KeyError, AttributeError):
        name = platform.system()
    return f"{name} ({machine})"


def version() -> str:
    packaged = getattr(sys, "frozen", False)
    return f"{__version__} ({'application' if packaged else 'sources'})"


def libraries() -> str:
    import matplotlib
    import numpy
    import pandas
    import scipy

    names = [("Python", platform.python_version())]
    try:
        from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        names += [("Qt", QT_VERSION_STR), ("PyQt", PYQT_VERSION_STR)]
    except ImportError:                       # the engine used on its own
        pass
    names += [(m.__name__, m.__version__)
              for m in (matplotlib, numpy, pandas, scipy)]
    return ", ".join(f"{name} {number}" for name, number in names)


def settings(spec: PlotSpec, shape: tuple | None = None) -> str:
    """How the plot on screen is set, without a word the user wrote.

    Only switches and choices from Plotea's own lists: a title, a column or
    a colour name could say what the study is about.
    """
    plain = PlotSpec()
    chosen = [f"plot_type={spec.plot_type}"]
    for field in dataclasses.fields(PlotSpec):
        value = getattr(spec, field.name)
        if field.name == "plot_type" or value == getattr(plain, field.name):
            continue
        if isinstance(value, bool) or field.name in SPEC_FIELDS:
            chosen.append(f"{field.name}={value}")
    if shape:
        chosen.append(f"table={shape[0]}x{shape[1]}")
    return ", ".join(chosen)


def _shortened(text: str) -> str:
    """Before masking, whole lines at a time: a name cut in two would no
    longer be recognised, and half of it would be published."""
    lines = [line if len(line) <= MAX_LINE else "[…]"
             for line in text.splitlines()]
    if len(lines) > 2 * MAX_LINES:
        lines[MAX_LINES:-MAX_LINES] = ["[…]"]
    return "\n".join(lines)


def errors(log: diagnostics.Log | None = None) -> str:
    """The last errors of the session, masked, the most recent first."""
    entries = (diagnostics.LOG if log is None else log).entries
    return "\n\n".join(private(_shortened(e.full())).strip()
                       for e in reversed(entries[-MAX_ERRORS:]))


def technical(spec: PlotSpec | None = None, shape: tuple | None = None,
              with_errors: bool = True) -> str:
    """The part of the report Plotea writes itself."""
    lines = [f"Plotea {version()} - {system()} - {language()}", libraries()]
    if spec is not None:
        lines.append(settings(spec, shape))
    found = errors() if with_errors else ""
    return "\n".join(lines) + (f"\n\n{found}" if found else "")


# --------------------------------------------------------------------------
# Where it goes
# --------------------------------------------------------------------------
def _address(fields: dict) -> str:
    return NEW_ISSUE + "?" + "&".join(
        f"{key}={quote(value, safe='')}" for key, value in fields.items()
        if value)


def link(what: str, details: str, limit: int = MAX_URL) -> tuple[str, str]:
    """GitHub's form filled in, and what the address had no room for.

    The details go first when it is too long, then the description: each is
    replaced, in the form, by a line saying to paste it there.
    """
    what, details = what.strip(), details.strip()
    paste = tr("(Collez ici : le texte est dans votre presse-papiers.)")
    summary = " ".join(what.split())
    fields = {"template": TEMPLATE,
              "title": summary[:80] + ("…" if len(summary) > 80 else ""),
              "version": version(), "system": system(),
              "language": language(), "what": what, "log": details}
    address = _address(fields)
    if len(address) <= limit:
        return address, ""
    address = _address({**fields, "log": paste})
    if len(address) <= limit:
        return address, details
    return (_address({**fields, "what": paste, "log": ""}),
            text(what, details))


def text(what: str, details: str) -> str:
    """The whole report, for a message or for what has to be pasted."""
    what = what.strip()
    return (f"{what}\n\n" if what else "") + f"```\n{details.strip()}\n```"
