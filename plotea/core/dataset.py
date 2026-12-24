"""Data import and the in-memory table model used across the app."""
from __future__ import annotations

import csv
import io
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cells
from .stats import t975

CSV_EXT = {".csv", ".txt", ".tsv", ".tab", ".dat"}
EXCEL_EXT = {".xlsx", ".xlsm", ".xls"}


def detect_encoding(path: str) -> str:
    """UTF-8 when the file is, else what Excel writes on a French Windows.

    Not a guess that alters anything: a file that is not UTF-8 cannot be
    read as such, and every accent of the others would be wrong.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            data.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _fields(lines: list[str], separator: str) -> list[list[str]]:
    """The cells of each line that has any."""
    if len(separator) == 1:
        rows = csv.reader(lines, delimiter=separator)
    else:
        # "Dose A" stays one cell, as programs that write such files mean it
        rows = ([a or b for a, b in re.findall(r'"([^"]*)"|(\S+)', line)]
                if separator == r"\s+" else re.split(separator, line.strip())
                for line in lines)
    return [row for row in rows if any(cell.strip() for cell in row)]


def separator_of(text: str) -> str:
    """The separator under which most lines have the same number of cells."""
    lines = text.splitlines()[:200]
    best, best_share = ",", 0.0
    for sep in ("\t", ";", "|", ","):
        try:
            sizes = [len(row) for row in _fields(lines, sep)]
        except csv.Error:
            continue
        wide = [n for n in sizes if n > 1]
        if not wide:
            continue
        usual = max(set(wide), key=wide.count)
        share = wide.count(usual) / len(sizes)
        if share > best_share + 1e-9:
            best, best_share = sep, share
    if best == ",":
        rows = _fields(lines, ",")
        # one column of French decimals: a name, then "1,5" on every line
        if len(rows) > 1 and len(rows[0]) == 1 and all(
                len(row) == 1 or (len(row) == 2 and re.fullmatch(
                    r"\s*[<>≤≥~]?\s*[+-]?\d+", row[0]) and re.fullmatch(
                    r"\d+([eE][+-]?\d+)?\s*", row[1])) for row in rows[1:]):
            return ";"
    return best


def sniff_separator(path: str, encoding: str = "utf-8") -> str:
    """Guess the field separator of a delimited text file."""
    try:
        with open(path, "r", encoding=encoding, errors="replace") as fh:
            return separator_of(fh.read(65536).rpartition("\n")[0]
                                or fh.read())
    except OSError:
        return ","


@dataclass
class Dataset:
    """A named table plus the provenance needed to reload it."""

    name: str
    df: pd.DataFrame
    source: str = ""
    sheet: str = ""
    notes: str = ""
    meta: dict = field(default_factory=dict)

    # -- column helpers ----------------------------------------------------
    @property
    def columns(self) -> list[str]:
        return [str(c) for c in self.df.columns]

    def numeric_columns(self) -> list[str]:
        return [str(c) for c in self.df.columns
                if pd.api.types.is_numeric_dtype(self.df[c])]

    def categorical_columns(self) -> list[str]:
        return [str(c) for c in self.df.columns
                if not pd.api.types.is_numeric_dtype(self.df[c])]

    def copy(self, new_name: str | None = None) -> "Dataset":
        return Dataset(new_name or f"{self.name} (copie)", self.df.copy(),
                       self.source, self.sheet, self.notes, dict(self.meta))


# --------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------
def _table(names: list, columns: list[list], decimal: str,
           likely: str) -> tuple[pd.DataFrame, list[str]]:
    """The table these cells make, without its empty rows and columns."""
    count = max(map(len, columns), default=0)
    kept_rows = [i for i in range(count)
                 if not all(cells.is_blank(c[i]) for c in columns)]
    named, notes = [], []
    seen = decimal or cells.decimal_among(columns)
    for name, column in zip(cells.unique_names(names), columns):
        read, said = cells.read_column(name, [column[i] for i in kept_rows],
                                       decimal, likely, seen)
        if len(read) and read.isna().all():
            continue
        named.append((name, read))
        notes += said
    # a doubt first: the window shows the first notes only
    notes.sort(key=lambda note: not isinstance(note, cells.Doubtful))
    return pd.DataFrame(dict(named)), notes


def _read_text(path: str, separator: str | None, header_row: int,
               encoding: str) -> tuple[list, list[list], str]:
    """(names, columns, separator) of a delimited file, every cell as it is
    written.

    A line may hold one cell more than the names: the row names R writes,
    or a separator at the end of each line. pandas took the first column
    for an index and dropped it without a word.
    """
    with open(path, "r", encoding=encoding, newline="") as fh:
        text = fh.read()
    separator = separator or separator_of(text)
    rows = _fields(io.StringIO(text, newline="") if len(separator) == 1
                   else text.splitlines(), separator)
    if len(rows) <= header_row:
        return [], [], separator
    names, body = list(rows[header_row]), rows[header_row + 1:]
    width = max(map(len, body), default=0)
    while width > len(names) and not any(
            row[width - 1].strip() for row in body if len(row) >= width):
        width -= 1
    if width == len(names) + 1 and all(n.strip() for n in names) \
            and all(len(row) >= width for row in body):
        names.insert(0, "")
    width = max(width, len(names))
    names += [""] * (width - len(names))
    return names, [[row[i] if i < len(row) else "" for row in body]
                   for i in range(width)], separator


def load_file(path: str, sheet: str | int | None = None,
              separator: str | None = None, decimal: str = "",
              header_row: int = 0, encoding: str = "") -> list[Dataset]:
    """Load a CSV/TSV/Excel file into one Dataset per sheet.

    `decimal` and `encoding` are found when they are not given. What could
    not be kept as written is told in the notes of each table.
    """
    ext = os.path.splitext(path)[1].lower()
    base = os.path.splitext(os.path.basename(path))[0]

    def made(name, names, columns, sheet_name="", likely=","):
        df, notes = _table(names, columns, decimal, likely)
        return Dataset(name, df, path, sheet_name, "\n".join(notes))

    if ext in EXCEL_EXT:
        # as the cells are: pandas would take a group called NA for a hole
        book = pd.read_excel(path, sheet_name=sheet, header=header_row,
                             dtype=object, keep_default_na=False,
                             na_values=[""])

        def of_sheet(name, frame, sheet_name):
            names = ["" if str(c).startswith("Unnamed:") else c
                     for c in frame.columns]
            return made(name, names, [frame.iloc[:, i].tolist()
                                      for i in range(frame.shape[1])],
                        sheet_name)
        if isinstance(book, dict):
            return [of_sheet(f"{base}:{k}", v, str(k))
                    for k, v in book.items() if not v.dropna(how="all").empty]
        return [of_sheet(base, book, str(sheet or ""))]

    names, columns, used = _read_text(path, separator, header_row,
                                      encoding or detect_encoding(path))
    if not names:
        return []
    # where commas separate the cells, a comma in a number is no decimal
    return [made(base, names, columns, likely="." if used == "," else ",")]


def list_sheets(path: str) -> list[str]:
    if os.path.splitext(path)[1].lower() in EXCEL_EXT:
        return pd.ExcelFile(path).sheet_names
    return []


def empty_dataset(name: str = "Table 1", rows: int = 12,
                  cols: int = 4) -> Dataset:
    """A blank spreadsheet the user can type into."""
    data = {f"Col{i + 1}": [np.nan] * rows for i in range(cols)}
    return Dataset(name, pd.DataFrame(data))


# --------------------------------------------------------------------------
# Reshaping helpers
# --------------------------------------------------------------------------
def to_long(df: pd.DataFrame, value_cols: list[str], id_cols: list[str] | None =
            None, var_name: str = "Groupe",
            value_name: str = "Valeur") -> pd.DataFrame:
    """Wide -> long (tidy) conversion."""
    return df.melt(id_vars=id_cols or [], value_vars=value_cols,
                   var_name=var_name, value_name=value_name).dropna(
                       subset=[value_name])


def to_wide(df: pd.DataFrame, index: str, columns: str,
            values: str) -> pd.DataFrame:
    out = df.pivot_table(index=index, columns=columns, values=values,
                         aggfunc="mean")
    out.columns = [str(c) for c in out.columns]
    return out.reset_index()


def aggregate(df: pd.DataFrame, group: str, value: str,
              error: str = "SEM") -> pd.DataFrame:
    """Mean and dispersion per group, ready to feed a bar chart."""
    g = df.groupby(group, sort=False)[value]
    out = g.agg(["count", "mean", "std", "median"]).reset_index()
    out = out.rename(columns={"count": "n", "mean": "Moyenne",
                              "std": "SD", "median": "Médiane"})
    out["SD"] = out["SD"].fillna(0.0)
    out["SEM"] = out["SD"] / np.sqrt(out["n"].clip(lower=1))
    out["IC95"] = out["n"].map(t975) * out["SEM"]
    out["Erreur"] = out[error if error in out.columns else "SEM"]
    return out
