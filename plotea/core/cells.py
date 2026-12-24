"""What a cell means: one rule for the files imported, the cells typed and
the blocks pasted.

A table must not change on its own. Whatever cannot be read as it was
written is kept as text, or left out and said - never altered in silence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from numbers import Number

import numpy as np
import pandas as pd

from ..i18n import tr

#: Words that stand for "no value" in a column of numbers. In a column of
#: names they stay what they are: a group may well be called NA or None.
MISSING = {"na", "n/a", "#n/a", "#na", "nan", "-nan", "null", "none", "<na>",
           "-", "--", "#div/0!", "#value!", "#valeur!", "#ref!", "#name?",
           "#nom?", "#num!", "#nombre!", "#null!", "#nul!"}

_SPACES = " \u00a0\u2009\u202f"
_PLAIN = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_BY_THREE = re.compile(rf"[+-]?\d{{1,3}}([{_SPACES}]\d{{3}})+([.,]\d*)?")
_THREE_AFTER = re.compile(r"[+-]?[1-9]\d{0,2}[.,]\d{3}")
_CODE = re.compile(r"0\d+|\d{16,}")
#: What tells which mark is the decimal one: "0,5" does, and so does
#: "<0,01"; a date (12.05.2026) or "Dose, mg" does not.
_TELLING = re.compile(r"(?=.*\d)[<>≤≥~]?\s*[+-]?(\d{1,3}([.,]\d{3})+([.,]\d*)?"
                      r"|\d*[.,]\d*)([eE][+-]?\d+)?\s*%?")
_WHOLE = re.compile(r"[+-]?\d+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?")

#: Up to this share of unreadable values, a column is still one of numbers.
FEW = 0.05

#: Beyond, a whole number no longer has all its digits.
_EXACT = 2 ** 53


def is_blank(value) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return (isinstance(value, float) and np.isnan(value)) \
        or (isinstance(value, str) and not value.strip())


def _is_number(value) -> bool:
    return isinstance(value, Number) and not isinstance(value, (bool,
                                                                np.bool_))


def is_code(text: str) -> bool:
    """Digits that name something: "01" is not 1, and a bar code of
    eighteen digits does not fit in a number."""
    return bool(_CODE.fullmatch(text.strip()))


# --------------------------------------------------------------------------
# Numbers as people write them
# --------------------------------------------------------------------------
def _tidy(text: str) -> str:
    text = text.strip().replace("\u2212", "-")
    if _BY_THREE.fullmatch(text):                      # 1 234,5
        text = re.sub(f"[{_SPACES}]", "", text)
    return text


def _decimal_of(texts: list[str]) -> str:
    """The decimal mark these numbers give away, or "" when none does."""
    votes = {".": 0, ",": 0}
    for text in texts:
        if not _TELLING.fullmatch(text):
            continue
        dots, commas = text.count("."), text.count(",")
        if dots and commas:
            votes["." if text.rindex(".") > text.rindex(",") else ","] += 1
        elif dots > 1:
            votes[","] += 1
        elif commas > 1:
            votes["."] += 1
        elif dots + commas and not _THREE_AFTER.fullmatch(text):
            votes["." if dots else ","] += 1
    if bool(votes["."]) == bool(votes[","]):
        return ""
    return "." if votes["."] else ","


def decimal_among(columns: list[list]) -> str:
    """The decimal mark a whole table gives away: a column of "1,234" alone
    says nothing, "0,5" in the next one does."""
    texts = [_tidy(v) for column in columns for v in column
             if isinstance(v, str) and ("," in v or "." in v)]
    return _decimal_of(texts)


def _to_number(text: str, decimal: str) -> float | None:
    other = "," if decimal == "." else "."
    if other in text:
        groups = re.compile(
            rf"[+-]?\d{{1,3}}(\{other}\d{{3}})+(\{decimal}\d*)?([eE][+-]?\d+)?")
        if groups.fullmatch(text):
            text = text.replace(other, "")
        elif text.count(other) == 1 and decimal not in text:
            text = text.replace(other, decimal)    # 12,5 among 1.5: a decimal
        else:
            return None
    text = text.replace(",", ".")
    return float(text) if _PLAIN.fullmatch(text) else None


@dataclass(frozen=True)
class Doubt:
    """A number that can be read in two ways, and the decimal mark taken."""

    text: str
    mark: str

    def value(self, mark: str) -> str:
        return edit_text(_to_number(_tidy(self.text), mark))

    def __str__(self) -> str:
        return tr("« {text} » est lu {value}, pas {other}").format(
            text=self.text, value=self.value(self.mark),
            other=self.value("." if self.mark == "," else ","))


def numbers(texts: list[str], decimal: str = "", likely: str = ",",
            seen: str = "") -> tuple[list, Doubt | None]:
    """([number, or None where there is none to read], what is doubtful).

    "1,234" is 1.234 for some and 1234 for others. The other values of the
    column usually tell; when they do not, the rest of the table may (`seen`,
    see `decimal_among`), and `likely` is the decimal mark taken otherwise.
    A doubt is returned unless the table as a whole agrees on decimals: an
    error there is one of a thousandfold.
    """
    texts = [_tidy(t) for t in texts]
    marked = [t for t in texts if "," in t or "." in t]
    found = decimal or _decimal_of(marked)
    doubtful = [] if found else [t for t in marked
                                 if _THREE_AFTER.fullmatch(t)]
    # a dot is a decimal mark unless something says otherwise
    commas = [t for t in doubtful if "," in t]
    mark = found or seen or (likely if commas else ".")
    values = [_to_number(t, mark) for t in texts]
    odd = [t for t in doubtful if mark not in t] if seen else commas
    return values, Doubt(odd[0], mark) if odd else None


def edit_text(value) -> str:
    """A value as it is typed: every digit, so that opening a cell and
    leaving it changes nothing."""
    if is_blank(value):
        return ""
    if _is_number(value) and not isinstance(value, (int, np.integer)):
        value = float(value)
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    return str(value)


# --------------------------------------------------------------------------
# A whole column, as a file gives it
# --------------------------------------------------------------------------
def some(texts) -> str:
    different = list(dict.fromkeys(texts))
    shown = ", ".join(tr("« {name} »").format(name=t) for t in different[:3])
    return shown + (", ..." if len(different) > 3 else "")


class Doubtful(str):
    """A note to be read before the others: values may be a thousand times
    too large or too small."""


def _numeric(values: list) -> pd.Series:
    """Numbers, whole ones staying whole when none is missing."""
    column = pd.Series([np.nan if v is None else v for v in values],
                       dtype=float)
    whole = all(isinstance(v, (int, np.integer)) and abs(v) < _EXACT
                for v in values)
    return column.astype("int64") if whole and values else column


def read_column(name: str, values: list, decimal: str = "",
                likely: str = ",", seen: str = ""
                ) -> tuple[pd.Series, list[str]]:
    """(the column with its type, what is worth telling about it)."""
    blank = [is_blank(v) for v in values]
    words = [str(v).strip() for v, b in zip(values, blank)
             if not b and isinstance(v, str)]
    if not words:                       # native values, from a spreadsheet
        clean = [np.nan if b else v for v, b in zip(values, blank)]
        return pd.Series(clean, dtype=object).infer_objects(), []
    native = [v for v, b in zip(values, blank)
              if not b and not isinstance(v, str)]
    told = [w for w in words if w.casefold() not in MISSING]
    as_text = pd.Series([np.nan if b else v for v, b in zip(values, blank)])
    if not told and not native:         # nothing but NA: names, or no matter
        return as_text, []
    if any(not _is_number(v) for v in native):
        return as_text, []
    if not native and not any(blank) and len(told) == len(words) \
            and {w.casefold() for w in told} <= {"true", "false"}:
        return pd.Series([w.casefold() == "true" for w in words]), []

    read, doubt = numbers(told, decimal, likely, seen)
    lost = [w for w, v in zip(told, read) if v is None]
    codes = [w for w in told if is_code(w)]
    if codes and all(_WHOLE.fullmatch(w) for w in told) and not native:
        return as_text, [tr("« {column} » est gardée comme du texte : "
                            "{values} (un code, pas un nombre).").format(
                                column=name, values=some(codes))]
    total = len(told) + len(native)
    if len(lost) > FEW * total:
        notes = []
        if len(lost) <= total / 2:
            notes.append(tr("« {column} » est lue comme du texte à cause de "
                            "{values}.").format(column=name,
                                                values=some(lost)))
        kept = [w for w in words if w.casefold() in MISSING]
        if kept and not notes:
            notes.append(tr("« {column} » : {values} est gardé comme un nom, "
                            "pas comme une valeur manquante.").format(
                                column=name, values=some(kept)))
        return as_text, notes

    notes = []
    if lost:
        notes.append(tr("« {column} » : {count} valeur(s) illisible(s) comme "
                        "nombre, laissée(s) vide(s) : {values}.").format(
                            column=name, count=len(lost), values=some(lost)))
    if doubt:
        notes.insert(0, Doubtful(tr(
            "« {column} » : {guess} ; vérifiez la décimale.").format(
                column=name, guess=doubt)))
    found = iter(read)
    out = []
    for value, empty in zip(values, blank):
        if empty:
            out.append(None)
        elif not isinstance(value, str):
            out.append(value)
        elif value.strip().casefold() in MISSING:
            out.append(None)
        else:
            number = next(found)
            whole = number is not None and _WHOLE.fullmatch(_tidy(value))
            out.append(int(number) if whole else number)
    return _numeric(out), notes


# --------------------------------------------------------------------------
# Typing and pasting
# --------------------------------------------------------------------------
def _obstacles(values) -> bool:
    """Whether something in there keeps the column from being numbers: a
    word, a code, or a "1,234" that could be read in two ways."""
    texts = [_tidy(v) for v in values if isinstance(v, str) and v.strip()]
    if any("," in t for t in texts) \
            and any(_THREE_AFTER.fullmatch(t) for t in texts):
        return True
    return any(v is None for v in numbers(texts)[0]) \
        or any(is_code(t) for t in texts)


def _nature(held: pd.Series) -> tuple[bool, bool, bool]:
    """(of true/false, of dates, of numbers)."""
    is_bool = pd.api.types.is_bool_dtype(held.dtype)
    return (is_bool, pd.api.types.is_datetime64_any_dtype(held.dtype),
            pd.api.types.is_numeric_dtype(held.dtype) and not is_bool)


def _takes_numbers(held: pd.Series, rows: list[int], filled: list[str],
                   read: list) -> bool:
    """Whether what is written in this column is to be read as numbers."""
    is_bool, is_date, numeric = _nature(held)
    if is_bool or is_date:
        return False
    blank = held.map(is_blank).to_numpy(dtype=bool)
    # codes stay codes in a column they fill, not among numbers
    if (blank.all() or (numeric and blank[np.setdiff1d(
            np.arange(len(held)), rows)].all())) \
            and any(is_code(t) for t in filled) \
            and all(_WHOLE.fullmatch(_tidy(t))
                    for t, v in zip(filled, read) if v is not None):
        return False
    return bool(blank.all()) or numeric \
        or any(_is_number(v) for v in held[~blank])


def doubt_in(df: pd.DataFrame, position: int, rows: list[int],
             texts: list[str], seen: str = "") -> Doubt | None:
    """What could be read in two ways if `write` were given these texts."""
    filled = [t for t in (str(t).strip() for t in texts)
              if t and t.casefold() not in MISSING]
    read, doubt = numbers(filled, seen=seen)
    return doubt if doubt and _takes_numbers(
        df.iloc[:, position], rows, filled, read) else None


def write(df: pd.DataFrame, position: int, rows: list[int],
          texts: list[str], decimal: str = "", seen: str = "") -> str:
    """Put texts in cells of one column, as a spreadsheet would: numbers in
    a column of numbers, text in a column of text. A word among numbers
    turns the column to text; replacing it turns the column back.

    Returns what is worth telling: a number read one way out of two, or a
    code kept as text or turned into a number."""
    held = df.iloc[:, position]
    kind = held.dtype
    texts = [str(t).strip() for t in texts]
    is_bool, is_date, numeric = _nature(held)
    values = list(held.astype(object))
    present = [v for v in values if not is_blank(v)]
    empty = not present and not is_date

    if is_bool or is_date:
        for row, text in zip(rows, texts):
            values[row] = _as_held(text, is_bool)
        df.isetitem(position, pd.Series(
            values, index=df.index, dtype=object).infer_objects())
        return ""

    filled = [t for t in texts if t and t.casefold() not in MISSING]
    found, doubt = numbers(filled, decimal, seen=seen)
    # "ND" typed among numbers leaves them numbers; names are kept as typed
    among_numbers = _takes_numbers(held, rows, filled, found)
    codes = [t for t in filled if is_code(t)]
    told = ""
    if among_numbers and doubt:
        told = f"{doubt}."
    elif codes and among_numbers:
        told = tr("Lu comme un nombre, puisque la colonne en contient : "
                  "{values}.").format(values=some(codes))
    elif codes and (empty or numeric):
        told = tr("Gardé comme du texte : {values} (un code, pas un "
                  "nombre).").format(values=some(codes))
    read = iter(found)
    blocked = not numeric and not empty and _obstacles(present)
    for row, text in zip(rows, texts):
        if not text:
            values[row] = np.nan
        elif text.casefold() in MISSING:
            values[row] = np.nan if numeric or empty else text
        else:
            number = next(read)
            values[row] = number if among_numbers and number is not None \
                else text
    column = pd.Series([np.nan if is_blank(v) else v for v in values],
                       index=df.index, dtype=object)
    left = [v for v in column if not is_blank(v)]
    if all(_is_number(v) for v in left):
        whole = pd.api.types.is_integer_dtype(kind) \
            and len(left) == len(column) \
            and all(float(v).is_integer() and abs(v) < _EXACT for v in left)
        column = column.astype("int64" if whole else float)
    elif blocked and not _obstacles(left):
        read = numbers([v for v in left if isinstance(v, str)])[0]
        found = iter(read)
        column = pd.Series(
            [np.nan if is_blank(v) else next(found) if isinstance(v, str)
             else v for v in column], index=df.index, dtype=float)
    else:
        column = column.infer_objects()
    df.isetitem(position, column)
    return told


def _as_held(text: str, is_bool: bool):
    """A text typed among true/false, or among dates."""
    if not text:
        return np.nan if is_bool else pd.NaT
    if is_bool:
        known = {"true": True, "vrai": True, "false": False, "faux": False}
        return known.get(text.casefold(), text)
    if _DATE.fullmatch(text):       # 03/04 is March for some, April for others
        try:
            return pd.Timestamp(text)
        except ValueError:
            pass
    return text


def _words(column: pd.Series) -> list[str]:
    words = [str(v).strip() for v in column
             if not is_blank(v) and not _is_number(v)]
    return [w for w in words if w.casefold() not in MISSING]


def doubt_of(column: pd.Series) -> Doubt | None:
    """What `to_numbers` could read in two ways."""
    return numbers(_words(column))[1]


def to_numbers(column: pd.Series,
               decimal: str = "") -> tuple[pd.Series, list[str]]:
    """A column turned into numbers on request, and what would be lost."""
    texts = _words(column)
    read = dict(zip(texts, numbers(texts, decimal)[0]))
    found = [np.nan if is_blank(v) else float(v) if _is_number(v)
             else read.get(str(v).strip()) for v in column]
    lost = [t for t in dict.fromkeys(texts) if read[t] is None]
    return pd.Series([np.nan if v is None else v for v in found],
                     index=column.index, dtype=float), lost


def unique_names(names: list) -> list[str]:
    """Column names made different: two of one name cannot be told apart."""
    taken = {str(n).strip() for n in names}
    out: list[str] = []
    for i, name in enumerate(names):
        name = "" if is_blank(name) else str(name).strip()
        name = name or f"Col{i + 1}"
        new, k = name, 1
        while new in out or (k > 1 and new in taken):
            new = f"{name}.{k}"
            k += 1
        out.append(new)
    return out
