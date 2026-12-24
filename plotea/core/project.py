"""Project container and .plotea file format.

A .plotea file is a zip archive:
    project.json        metadata + every PlotSpec
    data/<slug>.csv     one CSV per dataset
"""
from __future__ import annotations

import errno
import glob
import hashlib
import json
import os
import pickle
import re
import uuid
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd

from ..i18n import tr
from . import checked, diagnostics, safefile, versions
from .dataset import Dataset
from .panel import Panel
from .plotspec import STYLE_FIELDS, PlotSpec

FORMAT_VERSION = 1
EXTENSION = ".plotea"
#: Up to this many values, a save reads every table back before it
#: replaces the previous file.
CHECK_CELLS = 250_000


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return s or "table"


def _kinds(df: pd.DataFrame) -> dict:
    """Which columns hold numbers and which hold text, as written."""
    return {str(c): ("number" if pd.api.types.is_numeric_dtype(df[c])
                     else "text") for c in df.columns}


def _read_table(handle, kinds: dict | None) -> pd.DataFrame:
    """A table as it was saved, not as pandas would guess it.

    Read with pandas' defaults, "NA", "None", "null" or "N/A" became
    missing values - a group of that name vanished from the analysis on
    reopening -, "001" became the number 1 - two subjects "01" and "001"
    one and the same -, and a number could come back a last digit off.
    Texts stay texts, numbers come back exactly, and only an empty cell is
    missing - as it was in the table, where an empty group is no group.
    Files saved before the kinds were recorded are read the same way, the
    kinds guessed.
    """
    kinds = kinds if isinstance(kinds, dict) else {}
    text = [name for name, kind in kinds.items() if kind == "text"]
    try:
        return pd.read_csv(handle, keep_default_na=False, na_values=[""],
                           float_precision="round_trip",
                           dtype={name: str for name in text} or None)
    except pd.errors.EmptyDataError:
        # a table whose every column was deleted is written as an empty
        # file; it used to make the whole project impossible to reopen
        return pd.DataFrame()


class SaveCancelled(Exception):
    """Raised by whoever follows the progress, to call a save off."""


#: Rows written between two words on the progress.
CHUNK = 20_000
#: Above this many bytes a table is packed lightly: a tenth larger on the
#: disk, several times faster.
BIG = 4_000_000
#: Tables kept as written, for the next save: most saves change one plot,
#: and writing every number out again is what takes the time.
KEEP_BYTES = 64_000_000
_written: OrderedDict = OrderedDict()


def _table_key(df: pd.DataFrame) -> bytes:
    """A digest of every value, its type and its column: one bit changed
    anywhere is another table."""
    digest = hashlib.blake2b(repr((list(df.columns), len(df))).encode(),
                             digest_size=20)
    for i in range(df.shape[1]):
        column = df.iloc[:, i]
        digest.update(str(column.dtype).encode())
        plain = getattr(column.dtype, "kind", "O") in "biufc" \
            and isinstance(column.dtype, np.dtype)
        digest.update(np.ascontiguousarray(column.to_numpy()).tobytes()
                      if plain else pickle.dumps(column.tolist()))
    return digest.digest()


def _table_text(df: pd.DataFrame, tell=None) -> bytes:
    """The table as CSV, `tell(rows)` being called as it goes."""
    key = _table_key(df)
    if key in _written:
        _written.move_to_end(key)
        if tell:
            tell(len(df))
        return _written[key]
    # pandas writes a column of dates in the shortest form that holds them
    # all: in parts, each part would choose its own
    dates = any(getattr(kind, "kind", "O") in "mM" for kind in df.dtypes)
    if len(df) <= CHUNK or dates:
        text = df.to_csv(index=False)
        if tell:
            tell(len(df))
    else:
        parts = []
        for start in range(0, len(df), CHUNK):
            part = df.iloc[start:start + CHUNK]
            parts.append(part.to_csv(index=False, header=start == 0))
            if tell:
                tell(len(part))
        text = "".join(parts)
    content = text.encode("utf-8")
    if len(content) <= KEEP_BYTES:
        _written[key] = content
        while sum(map(len, _written.values())) > KEEP_BYTES:
            _written.popitem(last=False)
    return content


def _ordinary(value):
    """A setting numpy gave, as JSON writes it: a single True of numpy's
    among the settings made the whole project impossible to save."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__}: {value!r}")


@dataclass
class Project:
    name: str = "Projet sans titre"
    datasets: list = field(default_factory=list)      # list[Dataset]
    plots: list = field(default_factory=list)         # list[PlotSpec]
    panels: list = field(default_factory=list)        # list[Panel]
    path: str = ""
    dirty: bool = False
    #: what load() could not read back, for the window to say out loud
    load_warnings: list = field(default_factory=list)
    created: str = field(default_factory=lambda: datetime.now().isoformat())
    #: carried by the file, so that its earlier versions follow it when it
    #: is renamed or moved
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    # -- dataset helpers ---------------------------------------------------
    def dataset_names(self) -> list[str]:
        return [d.name for d in self.datasets]

    def get_dataset(self, name: str) -> Dataset | None:
        for d in self.datasets:
            if d.name == name:
                return d
        # a plot that names no table yet shows the first one; the table one
        # names may be gone from a damaged file, and is then not replaced
        return self.datasets[0] if self.datasets and not name else None

    def add_dataset(self, ds: Dataset) -> Dataset:
        existing = set(self.dataset_names())
        if ds.name in existing:
            i = 2
            while f"{ds.name} ({i})" in existing:
                i += 1
            ds.name = f"{ds.name} ({i})"
        self.datasets.append(ds)
        self.dirty = True
        return ds

    def remove_dataset(self, name: str):
        self.datasets = [d for d in self.datasets if d.name != name]
        self.dirty = True

    # -- plot helpers ------------------------------------------------------
    def plot_names(self) -> list[str]:
        return [p.name for p in self.plots]

    def add_plot(self, spec: PlotSpec) -> PlotSpec:
        existing = set(self.plot_names())
        base = spec.name
        i = 2
        while spec.name in existing:
            spec.name = f"{base} ({i})"
            i += 1
        self.plots.append(spec)
        self.dirty = True
        return spec

    def rename_plot(self, index: int, name: str) -> str:
        """Rename a plot everywhere it is referred to; returns the name kept.

        Composite figures list their plots by name, so renaming only the
        plot made it drop out of every figure it belonged to. A name already
        taken by another plot is made unique, as add_plot does, or two plots
        would answer to it and a figure would show the wrong one.
        """
        if not 0 <= index < len(self.plots):
            return ""
        spec = self.plots[index]
        old = spec.name
        taken = {p.name for i, p in enumerate(self.plots) if i != index}
        new, i = name, 2
        while new in taken:
            new = f"{name} ({i})"
            i += 1
        if new == old:
            return old
        spec.name = new
        for panel in self.panels:
            panel.plots = [new if n == old else n for n in panel.plots]
        self.dirty = True
        return new

    def remove_plot(self, index: int):
        if 0 <= index < len(self.plots):
            removed = self.plots.pop(index)
            for panel in self.panels:
                panel.plots = [n for n in panel.plots if n != removed.name]
            self.dirty = True

    # -- panel helpers -----------------------------------------------------
    def panel_names(self) -> list[str]:
        return [p.name for p in self.panels]

    def add_panel(self, panel: Panel) -> Panel:
        existing = set(self.panel_names())
        base = panel.name
        i = 2
        while panel.name in existing:
            panel.name = f"{base} ({i})"
            i += 1
        self.panels.append(panel)
        self.dirty = True
        return panel

    def remove_panel(self, index: int):
        if 0 <= index < len(self.panels):
            self.panels.pop(index)
            self.dirty = True

    def specs_by_name(self) -> dict:
        return {spec.name: spec for spec in self.plots}

    def frames_by_name(self) -> dict:
        return {ds.name: ds.df for ds in self.datasets}

    # -- persistence -------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "format": FORMAT_VERSION,
            "app": "Plotea",
            "name": self.name,
            "id": self.uid,
            "created": self.created,
            "saved": datetime.now().isoformat(),
            # numbered: two names with the same slug ("Essai 1",
            # "Essai_1") would otherwise write one file over the other
            "datasets": [
                {"name": d.name, "file": f"data/{i:03d}_{_slug(d.name)}.csv",
                 "source": d.source, "sheet": d.sheet, "notes": d.notes,
                 "columns": _kinds(d.df)}
                for i, d in enumerate(self.datasets, start=1)
            ],
            "plots": [p.to_dict() for p in self.plots],
            "panels": [p.to_dict() for p in self.panels],
        }

    def write_to(self, path: str, progress=None) -> str:
        """Write the archive at `path` without claiming it as our own file.

        Separate from save() because a backup copy must not make the project
        believe it has been saved, nor move it to another file.
        `progress(done, total)`, in rows, may raise to call the writing off.
        """
        meta = self.to_json()
        total = sum(len(ds.df) for ds in self.datasets)
        done = 0

        def tell(rows):
            nonlocal done
            done += rows
            progress(done, total)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project.json", json.dumps(
                meta, indent=2, ensure_ascii=False, default=_ordinary))
            for entry, ds in zip(meta["datasets"], self.datasets):
                text = _table_text(ds.df, tell if progress else None)
                zf.writestr(entry["file"], text,
                            compresslevel=1 if len(text) > BIG else None)
        return path

    def save(self, path: str, progress=None) -> str:
        """Write the project, never at the expense of the previous file.

        All or nothing (safefile): written beside the target, forced to
        the disk, read back and checked, and only then moved into place, so
        a full disk, a crash or a power cut leaves the previous file whole.
        The file being replaced is first set aside among the project's
        earlier versions.
        """
        if not path.lower().endswith(EXTENSION):
            path += EXTENSION

        def keep_previous():
            try:
                versions.archive(path, self.uid)
            except Exception as exc:
                # the save is what was asked for: a version that could not
                # be kept is reported, not allowed to stop it
                diagnostics.exception("Version précédente non conservée",
                                      exc)

        write = self.write_to if progress is None else partial(
            self.write_to, progress=progress)
        safefile.write_atomic(path, write,
                              verify=lambda written: self.check(written),
                              before_replace=keep_previous)
        self.path = path
        self.dirty = False
        return path

    def check(self, path: str):
        """Read an archive back and make sure it holds this project.

        Every member's checksum, the description and every table present;
        then, up to CHECK_CELLS values - nearly every project -, each table
        read back with its number of rows and columns: a file that would
        not reopen as it was saved must not replace one that does. Beyond,
        reading everything again would add half the time of the save.
        """
        with zipfile.ZipFile(path) as archive:
            broken = archive.testzip()
            if broken is not None:
                raise OSError(tr("Archive endommagée à l'écriture : {name}"
                                 ).format(name=broken))
            meta = json.loads(archive.read("project.json").decode("utf-8"))
            members = set(archive.namelist())
        absent = [entry["name"] for entry in meta.get("datasets", [])
                  if entry.get("file") not in members]
        if absent or len(meta.get("datasets", [])) != len(self.datasets):
            raise OSError(tr("Table absente du fichier : {name}").format(
                name=", ".join(absent) or "?"))
        if sum(d.df.size for d in self.datasets) > CHECK_CELLS:
            return
        reopened = Project.load(path)

        def shape(df):
            # a table without columns keeps no rows either
            return df.shape if df.shape[1] else (0, 0)
        wrote = [(d.name, shape(d.df)) for d in reopened.datasets]
        meant = [(d.name, shape(d.df)) for d in self.datasets]
        if wrote != meant or len(reopened.plots) != len(self.plots)                 or len(reopened.panels) != len(self.panels):
            raise OSError(tr("Le fichier écrit ne relit pas le projet tel "
                             "qu'il est : enregistrement annulé."))

    @classmethod
    def load(cls, path: str) -> "Project":
        unfit: list[str] = []
        with safefile.open_read(path) as handle, _archive(handle) as zf:
            meta = _description(zf)
            datasets = []
            missing = []
            names = set()
            for number, entry in enumerate(_dicts(meta, "datasets"), 1):
                name = _label(entry.get("name"), tr(
                    "Table {number}").format(number=number), names)
                try:
                    with zf.open(str(entry.get("file"))) as fh:
                        df = _read_table(fh, entry.get("columns"))
                except KeyError:
                    # listed but absent: say so rather than open a project
                    # that silently lacks a table
                    missing.append(name)
                    continue
                datasets.append(Dataset(name, df, *(
                    str(entry.get(key) or "")
                    for key in ("source", "sheet", "notes"))))

        def read(cls, key):
            found, names = [], set()
            for data in _dicts(meta, key):
                said: list[str] = []
                item = cls.from_dict(checked.settings(cls, data, said))
                item.name = _label(item.name, "?", names)
                if said:
                    unfit.append(tr("« {name} » : réglage(s) illisible(s), "
                                    "remis par défaut : {settings}").format(
                                        name=item.name,
                                        settings=", ".join(said)))
                found.append(item)
            return found
        proj = cls(name=str(meta.get("name") or "Projet"), datasets=datasets,
                   plots=read(PlotSpec, "plots"),
                   panels=read(Panel, "panels"),
                   path=path, created=str(meta.get("created") or ""))
        if meta.get("id"):
            proj.uid = str(meta["id"])
        proj.dirty = False
        proj.load_warnings = [
            tr("Table absente du fichier : {name}").format(name=name)
            for name in missing] + unfit
        return proj


class NotAProject(ValueError):
    """A file that is not one of Plotea's projects, said in plain words."""

    def __init__(self, why):
        super().__init__(tr("Ce fichier n'est pas un projet Plotea lisible "
                            "({error}).").format(error=why))


def _archive(handle) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(handle)
    except zipfile.BadZipFile as exc:
        raise NotAProject(exc) from exc


def _description(archive: zipfile.ZipFile) -> dict:
    """project.json, or a refusal that says why."""
    try:
        meta = json.loads(archive.read("project.json").decode("utf-8"))
    except (KeyError, ValueError, RecursionError) as exc:
        raise NotAProject(f"project.json : {type(exc).__name__}") from exc
    if not isinstance(meta, dict):
        raise NotAProject("project.json")
    return meta


def _dicts(meta: dict, key: str) -> list[dict]:
    listed = meta.get(key)
    if listed is None:
        return []
    if not isinstance(listed, list) \
            or not all(isinstance(entry, dict) for entry in listed):
        raise NotAProject(f"project.json : {key}")
    return listed


def _label(name, default: str, taken: set) -> str:
    """A name to call it by, that no other one of the file has: plots,
    tables and figures refer to one another by name."""
    name = name if isinstance(name, str) and name else default
    name = base = name.encode("utf-8", "replace").decode("utf-8")
    number = 2
    while name in taken:
        name = f"{base} ({number})"
        number += 1
    taken.add(name)
    return name


# --------------------------------------------------------------------------
# Style presets: reusable appearance snapshots, stored next to the config
# --------------------------------------------------------------------------
def extract_style(spec: PlotSpec) -> dict:
    data = spec.to_dict()
    return {k: data[k] for k in STYLE_FIELDS if k in data}


def apply_style(spec: PlotSpec, style: dict) -> PlotSpec:
    for k, v in style.items():
        if k in STYLE_FIELDS and hasattr(spec, k):
            setattr(spec, k, v)
    return spec


def config_dir() -> str:
    """Where preferences, presets and the backup copy live.

    PLOTEA_CONFIG_DIR overrides it, which keeps a test run out of the real
    folder and makes a portable installation possible.
    """
    path = os.environ.get("PLOTEA_CONFIG_DIR") or os.path.join(
        os.environ.get("APPDATA") or os.path.expanduser("~/.config"),
        "Plotea")
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# Backup copy: what stands between a power cut and an afternoon of work
# --------------------------------------------------------------------------
RECOVERY = "recuperation"

#: This program's own copy: (its path without extension, the lock on it).
_own: tuple | None = None


def _lock(base: str):
    """The lock on a copy, or None when another program that runs has it.

    The system lets go of it when the program ends, however it ends: a copy
    nobody holds was left by a session that did not end on its own terms.
    """
    handle = open(base + ".lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            handle.close()
            return None
        # a folder on a server that knows no locks: as if it were free
    return handle


def _own_base() -> str:
    """Where this program writes its copy: a place no other one uses, and
    where no copy waits for its owner to say what to do with it."""
    global _own
    folder = config_dir()
    if _own is not None:
        if os.path.dirname(_own[0]) == folder:
            return _own[0]
        _own[1].close()
        _own = None
    number = 1
    while True:
        base = os.path.join(folder, RECOVERY + (
            f"-{number}" if number > 1 else ""))
        if not os.path.exists(base + EXTENSION):
            handle = _lock(base)
            if handle is not None:
                _own = (base, handle)
                return base
        number += 1


def recovery_path() -> str:
    return _own_base() + EXTENSION


def write_recovery(project: Project) -> str:
    """Snapshot `project` beside the configuration, atomically.

    Written to a temporary name and moved into place, so an interruption
    during the write leaves the previous copy intact rather than half of a
    new one. The project keeps its own path and its modified flag: this is a
    safety net, not a save.

    Each window open has a copy of its own: with a single one, the last to
    write replaced the other's, and the first to save erased it.
    """
    base = _own_base()
    safefile.write_atomic(base + EXTENSION, project.write_to)
    safefile.write_text(base + ".json", json.dumps(
        {"name": project.name, "origin": project.path,
         "saved": datetime.now().isoformat(timespec="seconds")},
        ensure_ascii=False, indent=2))
    return base + EXTENSION


def recovery_info() -> dict | None:
    """Describe a backup copy left behind, or None when there is none.

    A copy only survives a session that ended badly: a normal exit, and every
    real save, remove it. This program's own comes first, then the latest of
    those no running program holds.
    """
    folder = config_dir()
    own = _own[0] if _own is not None else ""
    if own and os.path.dirname(own) == folder \
            and os.path.exists(own + EXTENSION):
        return _described(own)
    left = []
    for path in glob.glob(os.path.join(glob.escape(folder),
                                       RECOVERY + "*" + EXTENSION)):
        base = path[:-len(EXTENSION)]
        handle = _lock(base)
        if handle is not None:
            handle.close()
            left.append(base)
    if not left:
        return None
    return _described(max(left, key=lambda base: os.path.getmtime(
        base + EXTENSION)))


def _described(base: str) -> dict:
    info = {"name": "Projet", "origin": "", "saved": ""}
    try:
        with open(base + ".json", encoding="utf-8") as fh:
            info.update(json.load(fh))
    except (OSError, ValueError, TypeError):
        pass                       # the archive alone is enough to recover
    info["path"] = base + EXTENSION
    return info


def adopt_recovery(path: str):
    """The copy just reopened becomes this program's own: replaced as the
    work goes on, and removed once it is saved."""
    global _own
    base = path[:-len(EXTENSION)]
    if os.path.dirname(base) != config_dir() \
            or (_own is not None and _own[0] == base):
        return
    handle = _lock(base)
    if handle is not None:
        if _own is not None:
            _own[1].close()
        _own = (base, handle)


def clear_recovery(path: str = ""):
    """Remove this program's copy, or the one at `path`; never another's."""
    base = path[:-len(EXTENSION)] if path else _own[0] if _own else ""
    if not base:
        return
    for name in (EXTENSION, ".json", EXTENSION + ".part"):
        try:
            os.remove(base + name)
        except OSError:
            pass
    safefile.clear_stale(base + EXTENSION, older_than=0)


def _presets_path() -> str:
    return os.path.join(config_dir(), "presets.json")


def _write_presets(presets: dict):
    path = _presets_path()
    if os.path.exists(path) and _read_presets() is None:
        # unreadable, but someone's work: set aside, not written over
        os.replace(path, os.path.join(config_dir(),
                                      "presets-illisible.json"))
    safefile.write_text(path, json.dumps(presets, indent=2,
                                         ensure_ascii=False))


def _read_presets() -> dict | None:
    """The file as it is, or None when it cannot be read."""
    try:
        with open(_presets_path(), encoding="utf-8") as fh:
            found = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def save_preset(name: str, style: dict):
    _write_presets({**(_read_presets() or {}), name: style})


def load_presets() -> dict:
    """Each style with the settings that can be used, whoever wrote them."""
    return {name: checked.settings(PlotSpec, style, [], nested=True)
            for name, style in (_read_presets() or {}).items()
            if isinstance(style, dict)}


def delete_preset(name: str):
    presets = _read_presets() or {}
    presets.pop(name, None)
    _write_presets(presets)
