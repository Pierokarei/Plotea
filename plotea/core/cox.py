"""Cox regression: survival explained by several variables at once.

The hazard of a subject is a baseline shared by all, multiplied by
exp(b1 x1 + b2 x2 + ...): exp(b) is the hazard ratio of a variable, the
others being equal (Cox DR. J R Stat Soc B 1972;34:187-220). The
coefficients maximise the partial likelihood; subjects with the same event
time are handled as Efron does (J Am Stat Assoc 1977;72:557-565), the
default of R's `survival`, which stays accurate with many ties. With strata,
each stratum has its own baseline.

That each ratio holds from start to end is what the model assumes, and what
Grambsch and Therneau's test (Biometrika 1994;81:515-526) examines: does a
coefficient drift with time? It is the score test of `cox.zph` since
version 3 of `survival`, time being read on the Kaplan-Meier scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..i18n import tr

#: Beyond this many categories, a text names subjects rather than groups.
MOST_LEVELS = 12

#: Fewer events than this per coefficient, and the estimates are fragile
#: (Peduzzi P et al. J Clin Epidemiol 1996;49:1373-1379).
EVENTS_PER_COEFFICIENT = 10

#: A concordance takes events x subjects comparisons: none beyond this.
MOST_PAIRS = 4e8


@dataclass
class Term:
    """A variable of the model: one coefficient, or one per category."""
    name: str
    labels: list                    # one per coefficient, "" for a number
    reference: str = ""
    at: list = field(default_factory=list)      # its columns of the matrix


@dataclass
class Fit:
    beta: np.ndarray
    covariance: np.ndarray
    loglik: float
    loglik_null: float
    score_test: float
    proportional: np.ndarray        # score and information of the drift
    drift_information: np.ndarray
    concordance: float
    n: int
    events: int
    infinite: list                  # columns whose coefficient runs away

    @property
    def se(self):
        return np.sqrt(np.diag(self.covariance))

    @property
    def likelihood_ratio(self) -> float:
        return 2 * (self.loglik - self.loglik_null)

    def wald(self, at) -> tuple[float, float]:
        """(chi-square, p) of these coefficients being all zero."""
        block = self.covariance[np.ix_(at, at)]
        stat = float(self.beta[at] @ np.linalg.solve(block, self.beta[at]))
        return stat, float(sps.chi2.sf(stat, len(at)))

    def drift(self, at) -> tuple[float, float]:
        """(chi-square, p): do these coefficients change with time?"""
        block = self.drift_information[np.ix_(at, at)]
        score = self.proportional[at]
        stat = float(score @ np.linalg.pinv(block) @ score)
        return stat, float(sps.chi2.sf(stat, len(at)))


def risk_sets(times, events, strata):
    """What the partial likelihood needs of the times, once for all.

    Subjects in the order of their stratum and of falling times, so that a
    running sum over them is a sum over those still at risk. One row per
    event: the last subject at risk, the first and last of those falling
    together, and the share of them already gone (Efron).
    """
    order = np.lexsort((events, -times, strata))
    t, d, s = times[order], events[order], strata[order]
    new_stratum = np.r_[True, s[1:] != s[:-1]]
    new_time = new_stratum | np.r_[True, t[1:] != t[:-1]]
    starts = np.flatnonzero(new_time)
    ends = np.r_[starts[1:], t.size]
    block = np.cumsum(new_time) - 1
    first_of = np.flatnonzero(new_stratum)[np.cumsum(new_stratum) - 1]
    dead = np.flatnonzero(d)
    tied = np.bincount(block[dead], minlength=starts.size)
    # events come last within a time: rank them from zero
    rank = dead - (ends[block[dead]] - tied[block[dead]])
    gone = rank / tied[block[dead]]
    return {"order": order, "dead": dead, "first": first_of[dead],
            "last": ends[block[dead]], "tie": ends[block[dead]]
            - tied[block[dead]], "gone": gone, "time": t[dead]}


def _sums(values, sets):
    """Efron's sum over the subjects at risk, one row per event."""
    zero = np.zeros((1, *values.shape[1:]))
    total = np.concatenate([zero, np.cumsum(values, axis=0)])
    at_risk = total[sets["last"]] - total[sets["first"]]
    falling = total[sets["last"]] - total[sets["tie"]]
    gone = sets["gone"].reshape(-1, *[1] * (values.ndim - 1))
    return at_risk - gone * falling


def partial_likelihood(x, beta, sets):
    """(log-likelihood, what each event adds to the score, and to the
    information). `x` is in the order of `sets`."""
    eta = x @ beta
    eta = eta - eta.max()
    risk = np.exp(eta)
    s0 = _sums(risk, sets)
    s1 = _sums(risk[:, None] * x, sets)
    s2 = _sums(risk[:, None, None] * x[:, :, None] * x[:, None, :], sets)
    mean = s1 / s0[:, None]
    spread = s2 / s0[:, None, None] - mean[:, :, None] * mean[:, None, :]
    dead = sets["dead"]
    loglik = float(eta[dead].sum() - np.log(s0).sum())
    return loglik, x[dead] - mean, spread


def redundant(information) -> int:
    """The first column the others already say, or -1."""
    scale = np.sqrt(np.clip(np.diag(information), 0, None))
    for k in range(scale.size):
        if scale[k] <= 1e-6:
            return k
        block = information[:k + 1, :k + 1] / np.outer(scale[:k + 1],
                                                       scale[:k + 1])
        if np.linalg.eigvalsh(block)[0] < 1e-9:
            return k
    return -1


@np.errstate(all="ignore")          # a runaway step is found, then halved
def fit(times, events, x, strata=None) -> Fit | int:
    """The coefficients of the columns of `x`; or the index of a column that
    says nothing the others do not."""
    times, x = np.asarray(times, float), np.asarray(x, float)
    events = np.asarray(events, float) > 0
    strata = np.zeros(times.size, int) if strata is None else \
        np.unique(np.asarray(strata), return_inverse=True)[1]
    sets = risk_sets(times, events, strata)
    # centred and scaled: a weight in grams or in tonnes, the same answer
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = ((x - x.mean(axis=0)) / scale)[sets["order"]]

    beta = np.zeros(x.shape[1])
    loglik, scores, spreads = partial_likelihood(z, beta, sets)
    score, information = scores.sum(axis=0), spreads.sum(axis=0)
    null, start = loglik, information
    idle = redundant(information)
    if idle >= 0:
        return idle
    score_test = float(score @ np.linalg.solve(information, score))
    lost = False
    for _ in range(60):
        step = np.linalg.lstsq(information, score, rcond=None)[0]
        step = step * min(1.0, 5 / max(np.abs(step).max(), 1e-300))
        for _ in range(40):                 # never downhill
            found = partial_likelihood(z, beta + step, sets)
            if np.isfinite(found[0]) and found[0] >= loglik - 1e-12:
                break
            step = step / 2
        lost = not np.isfinite(found[0])
        if lost:
            break
        gain, beta = found[0] - loglik, beta + step
        loglik, scores, spreads = found
        score, information = scores.sum(axis=0), spreads.sum(axis=0)
        if abs(gain) < 1e-12 * (1 + abs(loglik)) \
                and np.abs(step).max() < 1e-9:
            break
        if np.abs(beta).max() > 40:
            break
    covariance = np.linalg.pinv(information, hermitian=True)
    # a group without any event: its coefficient grows without end, and
    # what the data say about it fades away
    # (more than 100 standard deviations of uncertainty is no estimate)
    sound = information + 1e-13 * np.diag(np.diag(start))
    left = 1 / np.diag(np.linalg.inv(sound))
    infinite = [k for k in range(beta.size)
                if left[k] < max(1e-6 * start[k, k], 1e-4)]
    if lost and not infinite:
        infinite = [int(np.abs(beta).argmax())]

    scale_of = np.outer(scale, scale)
    drift, spread = _drift(times, events, sets, scores, spreads)
    return Fit(beta / scale, covariance / scale_of, loglik, null, score_test,
               drift * scale, spread * scale_of,
               concordance(times, events, x @ (beta / scale), strata),
               times.size, int(events.sum()), infinite)


def _drift(times, events, sets, scores, spreads):
    """Score and information of coefficients drifting with time, the model
    being fitted: how much later events pull each one its own way."""
    # Kaplan-Meier over all the subjects, just before each event
    at, falls = np.unique(times[events], return_counts=True)
    at_risk = times.size - np.searchsorted(np.sort(times), at, side="left")
    survival = np.r_[1.0, np.cumprod(1 - falls / at_risk)]
    clock = 1 - survival[np.searchsorted(at, sets["time"], side="left")]
    clock = clock - clock.mean()
    score = (clock[:, None] * scores).sum(axis=0)
    once = (clock[:, None, None] * spreads).sum(axis=0)
    twice = (clock[:, None, None] ** 2 * spreads).sum(axis=0)
    total = spreads.sum(axis=0)
    return score, twice - once @ np.linalg.pinv(total, hermitian=True) @ once


def concordance(times, events, risk, strata) -> float:
    """Harrell's C: of two subjects, how often the one at higher risk goes
    first; equal risks count half."""
    dead = np.flatnonzero(events)
    if dead.size * times.size > MOST_PAIRS:
        return float("nan")
    agree = pairs = 0.0
    risk = np.round(risk, 12)
    for part in np.array_split(dead, max(1, dead.size // 500)):
        after = (times[None, :] > times[part][:, None]) | (
            (times[None, :] == times[part][:, None]) & ~events[None, :])
        after &= strata[None, :] == strata[part][:, None]
        ahead = risk[part][:, None] - risk[None, :]
        pairs += after.sum()
        agree += (after & (ahead > 0)).sum() + 0.5 * (after
                                                      & (ahead == 0)).sum()
    return float(agree / pairs) if pairs else float("nan")


# --------------------------------------------------------------------------
# From a table to a model
# --------------------------------------------------------------------------
@dataclass
class Model:
    fit: Fit
    terms: list                     # of Term
    strata: str = ""                # the column of the strata
    left_out: int = 0               # subjects lacking a variable


def variables(spec, columns) -> list[str]:
    """The columns the model takes: the group first, then those ticked. The
    follow-up and the event are what it explains, never what explains."""
    asked = [spec.group, *spec.cox_covariates]
    return [c for c in dict.fromkeys(asked)
            if c and c in columns
            and c not in (spec.cox_strata, spec.x, spec.event_col)]


def _levels(column) -> list[str]:
    return list(dict.fromkeys(column.dropna().astype(str)))


def model(df, times, status, spec) -> tuple[Model | None, list]:
    """(the fitted model, what to say of it): a number enters as it is, a
    text as its categories, each compared with the first one met - or, for
    the group, with the one chosen."""
    names, notes = variables(spec, df.columns), []
    if not names:
        return None, [tr("Régression de Cox : choisissez un groupe ou cochez "
                         "des covariables.")]
    keep = np.isfinite(times) & np.isfinite(status) & (times >= 0)
    known = keep & df[names].notna().all(axis=1).to_numpy()
    strata = None
    if spec.cox_strata in df.columns:
        known &= df[spec.cox_strata].notna().to_numpy()
        strata = df[spec.cox_strata].astype(str)[known]
        if strata.nunique() > MOST_LEVELS:
            return None, [_too_many(spec.cox_strata, strata.nunique())]
    rows = df[known]
    blocks, terms, width = [], [], 0
    for name in names:
        column = rows[name]
        if name != spec.group and pd.api.types.is_numeric_dtype(column) \
                and not pd.api.types.is_bool_dtype(column):
            term = Term(name, [""])
            values = column.to_numpy(dtype=float)[:, None]
        else:
            levels = _levels(column)
            if len(levels) > MOST_LEVELS:
                return None, [_too_many(name, len(levels))]
            if len(levels) < 2:
                return None, [_idle(name)]
            first = spec.cox_reference if name == spec.group \
                and spec.cox_reference in levels else levels[0]
            others = [level for level in levels if level != first]
            term = Term(name, others, first)
            values = np.column_stack([column.astype(str) == level
                                      for level in others]).astype(float)
        term.at = list(range(width, width + values.shape[1]))
        width += values.shape[1]
        terms.append(term)
        blocks.append(values)
    x = np.column_stack(blocks)
    finite = np.isfinite(x).all(axis=1)
    x = x[finite]
    seen = status[known][finite] > 0
    if not seen.any():
        return None, [tr("Régression de Cox : aucun événement parmi les "
                         "sujets dont toutes les variables sont connues.")]
    fitted = fit(times[known][finite], seen, x,
                 None if strata is None else strata[finite])
    if not isinstance(fitted, Fit):
        return None, [_idle(_of_column(terms, fitted).name)]
    if fitted.infinite:
        return None, [tr(
            "Régression de Cox : l'effet de « {name} » n'a pas de valeur "
            "finie, par exemple parce qu'une catégorie n'a aucun événement. "
            "Retirez cette variable ou réunissez des catégories.").format(
                name=_of_column(terms, fitted.infinite[0]).name)]
    left_out = int(keep.sum()) - fitted.n
    if left_out:
        notes.append(tr("Régression de Cox : {count} sujet(s) laissé(s) de "
                        "côté, une variable n'étant pas renseignée.").format(
                            count=left_out))
    if fitted.events < EVENTS_PER_COEFFICIENT * width:
        notes.append(tr(
            "Régression de Cox : {events} événements pour {count} "
            "coefficient(s) ; en dessous de 10 par coefficient, les "
            "estimations sont fragiles.").format(events=fitted.events,
                                                 count=width))
    for term in terms:
        p = fitted.drift(term.at)[1]
        if p < 0.05:
            notes.append(tr(
                "L'effet de « {name} » semble changer avec le temps "
                "(p = {p}) : son rapport de risques n'est qu'une moyenne."
                ).format(name=term.name, p=f"{p:.2g}") + " " + (
                    tr("Vous pouvez stratifier par cette variable.")
                    if term.reference else
                    tr("Vous pouvez la découper en classes et stratifier par "
                       "elles.")))
    return Model(fitted, terms, spec.cox_strata if strata is not None else "",
                 left_out), notes


def _too_many(name: str, count: int) -> str:
    return tr("Régression de Cox : « {name} » a {count} catégories "
              "différentes ; elle semble nommer les sujets plutôt que les "
              "décrire.").format(name=name, count=count)


def _idle(name: str) -> str:
    return tr("Régression de Cox : « {name} » n'apporte rien au modèle ; elle "
              "ne varie pas, ou les autres variables la donnent déjà."
              ).format(name=name)


def _of_column(terms, column: int) -> Term:
    return next(t for t in terms if column in t.at)


def comparison(term: Term, label: str) -> str:
    """What a hazard ratio compares: two categories, or one unit more."""
    if not term.reference:
        return tr("par unité")
    return tr("{a} contre {b}").format(a=label, b=term.reference)


def table(found: Model) -> list[dict]:
    fitted, rows = found.fit, []
    several = any(len(t.at) > 1 for t in found.terms)
    z95 = sps.norm.ppf(0.975)
    for term in found.terms:
        for k, label in zip(term.at, term.labels):
            beta, se = float(fitted.beta[k]), float(fitted.se[k])
            row = {"Variable": term.name,
                   "Comparaison": comparison(term, label),
                   "Rapport de risques": float(np.exp(beta)),
                   "IC95 bas": float(np.exp(beta - z95 * se)),
                   "IC95 haut": float(np.exp(beta + z95 * se)),
                   "p": float(2 * sps.norm.sf(abs(beta / se))),
                   "Coefficient": beta, "Erreur standard": se}
            if several:
                row["p de la variable"] = fitted.wald(term.at)[1]
            row["p (risques proportionnels)"] = fitted.drift(term.at)[1]
            rows.append(row)
    return rows


def summary_line(found: Model) -> str:
    fitted, k = found.fit, found.fit.beta.size
    ratio = fitted.likelihood_ratio
    return tr("Cox : {n} sujets, {events} événements ; modèle p = {p} "
              "(rapport de vraisemblance, khi² = {stat}, {df} ddl) ; "
              "concordance {c} ; risques proportionnels p = {ph}").format(
                  n=fitted.n, events=fitted.events, df=k,
                  p=f"{sps.chi2.sf(ratio, k):.3g}", stat=f"{ratio:.4g}",
                  c=f"{fitted.concordance:.3f}",
                  ph=f"{fitted.drift(list(range(k)))[1]:.3g}")
