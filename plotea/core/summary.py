"""Groups known by their mean, SD (or SEM) and size, without the values.

What a paper prints, or what Prism stores in a "mean, SD, N" table. The
tests that compare means - t, Welch, ANOVA, Tukey, Dunnett, Games-Howell -
use nothing else of a sample than these three numbers: computed from them,
they give the very p-values the values would have given. The others cannot
be had: ranks, normality and outliers need the values, a paired test needs
each subject's difference.

The engine works on samples, so each summary lends it a stand-in: values
made to have exactly this mean, this SD and this size. They are no data,
and nothing but the tests of means may see them.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import t975

#: The tests of `enums.STATS_TEST` that means, SDs and sizes are enough for.
TESTS = ("auto", "student", "welch", "welch_anova", "brown_forsythe",
         "anova_tukey", "dunnett")

#: Above this size a stand-in would weigh more than the comparison is worth.
MAX_N = 200_000

NAN = float("nan")


@dataclass(frozen=True)
class Summary:
    """One group. What was not given, or cannot be derived, is NaN."""

    mean: float
    sd: float = NAN
    sem: float = NAN
    ci95: float = NAN            # half-width
    n: int = 0                   # 0: not known

    @classmethod
    def given(cls, mean: float, error: float, kind: str, n: float
              ) -> "Summary":
        """From the error as it was given, SD, SEM or CI half-width."""
        mean, error = float(mean), float(error)
        size = int(round(n)) if valid_size(n) else 0
        if not np.isfinite(error) or error < 0 or size == 1:
            return cls(mean, n=size)       # one value has no dispersion
        known = {kind: error}
        if size:
            sem = (error if kind == "sem" else error / np.sqrt(size)
                   if kind == "sd" else error / t975(size))
            known = {"sem": float(sem), "sd": float(sem * np.sqrt(size)),
                     "ci95": float(sem * t975(size)), **known}
        return cls(mean, n=size, **known)

    @property
    def testable(self) -> bool:
        return 2 <= self.n <= MAX_N and np.isfinite(self.sd)

    def error(self, kind: str) -> float:
        return getattr(self, kind) if kind in ("sd", "sem", "ci95") else NAN

    def stand_in(self) -> np.ndarray:
        """Values with exactly this mean, SD and size: for tests of means."""
        shape = np.linspace(-1.0, 1.0, self.n)
        return self.mean + self.sd * shape / shape.std(ddof=1)


def valid_size(n: float) -> bool:
    return bool(np.isfinite(n)) and n >= 1 and abs(n - round(n)) < 1e-9


def describe(groups: dict[str, Summary]) -> list[dict]:
    """The descriptive table: what is known, and no median made up."""
    return [{"Groupe": name, "n": s.n or NAN, "Moyenne": s.mean,
             "SD": s.sd, "SEM": s.sem, "IC95 bas": s.mean - s.ci95,
             "IC95 haut": s.mean + s.ci95} for name, s in groups.items()]


# --------------------------------------------------------------------------
# Recognising such a table
# --------------------------------------------------------------------------
_MEAN = {"mean", "moyenne", "moy", "average", "avg"}
_ERRORS = {"sd": {"sd", "ecart type", "std", "std dev", "stdev",
                  "standard deviation"},
           "sem": {"sem", "se", "esm", "erreur type", "erreur standard",
                   "standard error", "std error"}}
_SIZE = {"n", "effectif", "effectifs"}


def _plain(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def guess(df: pd.DataFrame) -> dict:
    """The PlotSpec fields of a table of summaries, or {} for another.

    Only when the names say it and each group has one row: a column called
    "SD" beside replicates must not turn measurements into means.
    """
    numeric = [c for c in df.columns
               if pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_bool_dtype(df[c])]
    names = [c for c in df.columns if c not in numeric]
    plain = {c: _plain(c) for c in numeric}
    kind, error = next(((k, c) for k, words in _ERRORS.items()
                        for c in numeric if plain[c] in words), ("", None))
    if error is None or not names:
        return {}
    size = next((c for c in numeric if plain[c] in _SIZE), None)
    others = [c for c in numeric if c not in (error, size)]
    mean = next((c for c in others if plain[c] in _MEAN),
                others[0] if len(others) == 1 else None)
    if mean is None:
        return {}
    rows = df[df[mean].notna()]
    for factors in (names[:1], names[:2]):
        if len(rows) and rows[factors].notna().all(axis=None) \
                and not rows.duplicated(factors).any():
            return {"summary": True, "group": str(factors[0]),
                    "subgroup": str(factors[1]) if len(factors) > 1 else "",
                    "y": [str(mean)], "summary_err": str(error),
                    "summary_kind": kind,
                    "summary_n": "" if size is None else str(size)}
    return {}
