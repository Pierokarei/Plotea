"""The mixed model: repeated measures with some of the measures missing.

A repeated-measures ANOVA needs every subject in every condition, and drops
whole the animal that missed one day. The mixed model keeps what it has: the
conditions are fixed effects, the subject a random one, and each measure
weighs what it is worth.

The variances are estimated by restricted maximum likelihood (REML), and the
fixed effects tested by the method of Kenward and Roger (*Biometrics* 1997),
which corrects both the standard errors and the denominator degrees of
freedom for the variances being estimated and not known. When nothing is
missing the result is, to the last digit, the repeated-measures ANOVA.

A variance between subjects may come out negative: it says that two measures
of one subject are less alike than those of two subjects. Holding it at zero
would change the test it belongs to, and the result would no longer be that
of the ANOVA; it is left as it is, and said.
"""
from __future__ import annotations

import itertools

import numpy as np

try:
    from scipy import stats as sps
except ImportError:                                    # pragma: no cover
    sps = None

_STEPS = 200


class NotEstimable(ValueError):
    """The data do not determine the model."""


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class _Blocks:
    """The observations subject by subject, subjects of one size together.

    Two subjects are independent, so nothing larger than one subject's own
    covariance matrix is ever inverted; those of the same size are inverted
    in one call."""

    def __init__(self, y, x, subject, factors):
        order = np.argsort(subject, kind="stable")
        _, start, size = np.unique(subject[order], return_index=True,
                                   return_counts=True)
        self.n, self.p = x.shape
        self.count = len(factors) + 2
        self.parts = []
        for m in np.unique(size):
            rows = np.array([order[a:a + m] for a in start[size == m]])
            shared = [np.ones((len(rows), m, m))]
            for codes in factors:           # same subject and same level
                c = codes[rows]
                shared.append((c[:, :, None] == c[:, None, :]).astype(float))
            shared.append(np.broadcast_to(np.eye(m), (len(rows), m, m)))
            self.parts.append((y[rows], x[rows], shared))

    def solve(self, theta, derivatives=True) -> dict | None:
        """The model for these variances, or None if they are impossible."""
        p, q = self.p, self.count
        a, b, yy, logdet = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
        kept = []
        for y, x, shared in self.parts:
            v = sum(t * g for t, g in zip(theta, shared))
            try:
                chol = np.linalg.cholesky(v)
            except np.linalg.LinAlgError:
                return None
            vi = np.linalg.inv(v)
            logdet += 2 * float(np.log(np.einsum("sii->si", chol)).sum())
            vx = vi @ x
            a += np.einsum("smi,smj->ij", x, vx)
            b += np.einsum("smi,sm->i", vx, y)
            yy += float(np.einsum("sm,smn,sn->", y, vi, y))
            kept.append((y, x, shared, vi, vx))
        try:
            phi = np.linalg.inv(a)
            sign, logdet_a = np.linalg.slogdet(a)
        except np.linalg.LinAlgError:
            return None
        if sign <= 0:
            return None
        beta = phi @ b
        out = {"beta": beta, "phi": phi,
               "loglik": -0.5 * (logdet + logdet_a + yy - b @ beta
                                 + (self.n - p) * np.log(2 * np.pi))}
        if not derivatives:
            return out
        big_p = np.zeros((q, p, p))
        big_q = np.zeros((q, q, p, p))
        trace, traces, quad = np.zeros(q), np.zeros((q, q)), np.zeros(q)
        for y, x, shared, vi, vx in kept:
            wr = np.einsum("smn,sn->sm", vi, y - x @ beta)
            vg = [vi @ g for g in shared]
            gvx = [g @ vx for g in shared]
            for i in range(q):
                trace[i] += float(np.einsum("smm->", vg[i]))
                quad[i] += float(np.einsum("sm,smn,sn->", wr, shared[i], wr))
                big_p[i] -= np.einsum("smi,smj->ij", vx, gvx[i])
                for j in range(q):
                    traces[i, j] += float(np.einsum("smn,snm->", vg[i],
                                                    vg[j]))
                    big_q[i, j] += np.einsum("smi,smn,snj->ij", gvx[i], vi,
                                             gvx[j])
        out.update(_information(phi, big_p, big_q, trace, traces, quad))
        return out


class _Nested:
    """Several measures of each subject, every subject in one group.

    All that they say of the model is in the mean of each subject, in how
    many measures it stands on, and in the scatter around these means. The
    model is that of `_Blocks` to the last digit, without its matrices: a
    thousand cells per animal would make them a thousand by a thousand."""

    count = 2

    def __init__(self, means, x, sizes, within: float):
        self.means, self.x, self.sizes = means, x, sizes
        self.within, self.spare = within, float(np.sum(sizes - 1))
        self.n, self.p = int(np.sum(sizes)), x.shape[1]

    def solve(self, theta, derivatives=True) -> dict | None:
        """The model for these variances, or None if they are impossible."""
        between, noise = theta
        v = between + noise / self.sizes          # variance of each mean
        if noise <= 0 or np.any(v <= 0):
            return None
        x, p = self.x, self.p
        a = x.T @ (x / v[:, None])
        try:
            phi = np.linalg.inv(a)
        except np.linalg.LinAlgError:
            return None
        with np.errstate(all="ignore"):       # variances out of all bounds
            sign, logdet_a = np.linalg.slogdet(a)
        if not (sign > 0 and np.isfinite(logdet_a)):
            return None
        beta = phi @ (x.T @ (self.means / v))
        left = self.means - x @ beta
        out = {"beta": beta, "phi": phi, "loglik": -0.5 * (
            float(np.sum(np.log(self.sizes * v))) + self.spare * np.log(noise)
            + logdet_a + float(np.sum(left ** 2 / v)) + self.within / noise
            + (self.n - p) * np.log(2 * np.pi))}
        if not derivatives:
            return out
        slopes = (np.ones(len(v)), 1 / self.sizes)     # of v, by variance
        big_p = np.zeros((2, p, p))
        big_q = np.zeros((2, 2, p, p))
        trace, traces, quad = np.zeros(2), np.zeros((2, 2)), np.zeros(2)
        for i, gi in enumerate(slopes):
            trace[i] = np.sum(gi / v)
            quad[i] = np.sum(left ** 2 * gi / v ** 2)
            big_p[i] = -x.T @ (x * (gi / v ** 2)[:, None])
            for j, gj in enumerate(slopes):
                traces[i, j] = np.sum(gi * gj / v ** 2)
                big_q[i, j] = x.T @ (x * (gi * gj / v ** 3)[:, None])
        trace[1] += self.spare / noise
        traces[1, 1] += self.spare / noise ** 2
        quad[1] += self.within / noise ** 2
        out.update(_information(phi, big_p, big_q, trace, traces, quad))
        return out


def _information(phi, big_p, big_q, trace, traces, quad) -> dict:
    """Slope and curvature of the restricted likelihood, by variance."""
    q = len(trace)
    score = 0.5 * (quad - trace - np.einsum("ij,kji->k", phi, big_p))
    info = np.zeros((q, q))
    for i in range(q):
        for j in range(q):
            info[i, j] = 0.5 * (
                traces[i, j] - 2 * np.trace(phi @ big_q[i, j])
                + np.trace(phi @ big_p[i] @ phi @ big_p[j]))
    return {"P": big_p, "Q": big_q, "score": score, "info": info}


def _lost(info: np.ndarray) -> bool:
    """Whether some variances cannot be told apart. One may be a million
    times another - a balance against what it weighs - without that."""
    if not np.all(np.isfinite(info)) or not np.all(np.diag(info) > 0):
        return True
    scale = np.sqrt(np.diag(info))
    return bool(np.linalg.cond(info / np.outer(scale, scale)) > 1e12)


def _climb(blocks, theta: np.ndarray):
    """Fisher scoring, never leaving the variances that are possible."""
    now = blocks.solve(theta)
    if now is None:
        return None
    last = np.inf
    for _ in range(_STEPS):
        if _lost(now["info"]):
            raise NotEstimable
        move = np.linalg.solve(now["info"], now["score"])
        # what is left to gain, in units of likelihood: on to the last
        # digit, so that the order of the rows does not show
        gain = float(now["score"] @ move)
        if gain < 1e-26 or (gain < 1e-14 and gain >= last):
            return theta, now
        last = gain
        step = 1.0
        while step > 1e-9:
            new = blocks.solve(theta + step * move)
            if new is not None and new["loglik"] >= now["loglik"] - 1e-12:
                break
            step /= 2
        else:
            return (theta, now) if now["score"] @ move < 1e-8 else None
        theta, now = theta + step * move, new
    return (theta, now) if now["score"] @ move < 1e-8 else None


def fit(y, x, subject, factors=()) -> dict:
    """REML fit of y = X beta + subject + (subject x factor)... + residual.

    `factors` holds one array of codes per factor whose effect varies from
    subject to subject. Returns the fixed effects, their corrected
    covariance and what Kenward-Roger needs; raises NotEstimable.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    _, subject = np.unique(np.asarray(subject), return_inverse=True)
    codes = [np.unique(np.asarray(f), return_inverse=True)[1]
             for f in factors]
    n, p = x.shape
    if n <= p or np.linalg.matrix_rank(x) < p:
        raise NotEstimable
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    left = float(np.sum((y - x @ beta) ** 2)) / (n - p)
    if left <= 1e-20 * max(float(np.mean(y ** 2)), 1e-300):
        raise NotEstimable                       # nothing varies
    # in units of the scatter, so that no tolerance depends on the unit
    unit = float(np.sqrt(left))
    return _estimate(_Blocks(y / unit, x, subject, codes), unit)


def _estimate(blocks, unit: float, floor=None) -> dict:
    """The variances most likely, and the model they make; the measures
    were divided by `unit`. With a `floor` - the best variances when the
    first is held at zero - none may be negative."""
    q, best = blocks.count, None
    if floor is not None:
        best = (floor, blocks.solve(floor))
    for share in (0.5, 0.05, 0.95):
        start = np.full(q, share / (q - 1))
        start[-1] = 1 - share
        try:
            found = _climb(blocks, start)
        except NotEstimable:
            if floor is None:
                raise
            continue
        if found and floor is not None and found[0][0] < 0:
            continue
        if found and (best is None
                      or found[1]["loglik"] > best[1]["loglik"] + 1e-9):
            best = found
    if best is None:
        raise NotEstimable
    theta, state = best
    if _lost(state["info"]) or theta[-1] <= 1e-10:
        raise NotEstimable
    w = np.linalg.inv(state["info"])
    phi, big_p, big_q = state["phi"], state["P"], state["Q"]
    inner = sum(w[i, j] * (big_q[i, j] - big_p[i] @ phi @ big_p[j])
                for i in range(q) for j in range(q))
    adjusted = phi + 2 * phi @ inner @ phi
    return {"beta": state["beta"] * unit, "phi": phi * unit ** 2,
            "adjusted": (adjusted + adjusted.T) / 2 * unit ** 2,
            "variances": theta * unit ** 2, "W": w,
            "P": big_p, "scale": unit ** 2,
            "loglik": state["loglik"] - (blocks.n - blocks.p) * np.log(unit)}


def kenward_roger(model: dict, contrast) -> dict:
    """F test of L beta = 0: {F, df, ddf, p}. Kenward and Roger, 1997."""
    lines = np.atleast_2d(np.asarray(contrast, dtype=float))
    rank = lines.shape[0]
    phi, w = model["phi"] / model["scale"], model["W"]
    middle = lines.T @ np.linalg.inv(lines @ phi @ lines.T) @ lines
    ahead = [middle @ phi @ pi @ phi for pi in model["P"]]
    count = len(ahead)
    a1 = sum(w[i, j] * np.trace(ahead[i]) * np.trace(ahead[j])
             for i in range(count) for j in range(count))
    a2 = sum(w[i, j] * np.trace(ahead[i] @ ahead[j])
             for i in range(count) for j in range(count))
    value = lines @ model["beta"]
    wald = float(value @ np.linalg.solve(
        lines @ model["adjusted"] @ lines.T, value)) / rank
    if rank == 1:
        ddf, scale = 2 / a2, 1.0            # what the general case comes to
    else:
        b = (a1 + 6 * a2) / (2 * rank)
        g = ((rank + 1) * a1 - (rank + 4) * a2) / ((rank + 2) * a2)
        under = 3 * rank + 2 * (1 - g)
        c1, c2, c3 = g / under, (rank - g) / under, (rank + 2 - g) / under
        with np.errstate(all="ignore"):       # undefined for some designs
            mean = 1 / (1 - a2 / rank)
            spread = (2 / rank) * (1 + c1 * b) / ((1 - c2 * b) ** 2
                                                  * (1 - c3 * b))
            rho = spread / (2 * mean ** 2)
            ddf = 4 + (rank + 2) / (rank * rho - 1)
            scale = ddf / (mean * (ddf - 2))
    if not (np.isfinite(ddf) and np.isfinite(scale) and np.isfinite(wald)
            and ddf > 0 and scale > 0 and wald >= 0):
        return {"F": float("nan"), "df": rank, "ddf": float("nan"),
                "p": float("nan")}
    stat = scale * wald
    return {"F": stat, "df": rank, "ddf": float(ddf),
            "p": float(sps.f.sf(stat, rank, ddf))}


def difference(model: dict, line) -> dict:
    """One contrast: {estimate, se, t, ddf, p}."""
    line = np.asarray(line, dtype=float)
    test = kenward_roger(model, line)
    estimate = float(line @ model["beta"])
    se = float(np.sqrt(max(line @ model["adjusted"] @ line, 0.0)))
    return {"estimate": estimate, "se": se, "ddf": test["ddf"],
            "t": estimate / se if se > 0 else float("nan"), "p": test["p"]}


# --------------------------------------------------------------------------
# Sphericity, with holes in the table
# --------------------------------------------------------------------------
def covariance(grid: np.ndarray, groups=None) -> np.ndarray | None:
    """Covariance between conditions, from subjects with holes (EM).

    Each group of subjects has its own means. Without holes it is the usual
    covariance, up to a factor that sphericity does not see. None when two
    conditions are never measured on one subject: nothing tells how they
    vary together.
    """
    grid = np.asarray(grid, dtype=float)
    seen = np.isfinite(grid)
    keep = seen.any(axis=1)
    grid, seen = grid[keep], seen[keep]
    n, k = grid.shape
    labels = np.zeros(n, dtype=int) if groups is None else \
        np.unique(np.asarray(groups)[keep], return_inverse=True)[1]
    together = seen.T.astype(int) @ seen.astype(int)
    if n < 2 or together.min() < 2:
        return None
    means = np.zeros((labels.max() + 1, k))
    for g in range(len(means)):
        inside, known = grid[labels == g], seen[labels == g]
        if not known.any(axis=0).all():
            return None
        means[g] = np.nansum(inside, axis=0) / known.sum(axis=0)
    spread = np.nansum((grid - means[labels]) ** 2, axis=0) / seen.sum(axis=0)
    if not (spread > 0).all():
        return None
    unit = np.sqrt(spread)
    grid, means = grid / unit, means / unit
    sigma = np.eye(k)
    patterns = {}
    for i, row in enumerate(seen):
        patterns.setdefault(row.tobytes(), []).append(i)
    for _ in range(2000):
        filled = grid.copy()
        extra = np.zeros((k, k))
        for rows in patterns.values():
            known = seen[rows[0]]
            if known.all():
                continue
            hidden = ~known
            slope = sigma[np.ix_(hidden, known)] @ np.linalg.pinv(
                sigma[np.ix_(known, known)])
            for i in rows:
                m = means[labels[i]]
                filled[i, hidden] = m[hidden] + slope @ (grid[i, known]
                                                         - m[known])
            extra[np.ix_(hidden, hidden)] += len(rows) * (
                sigma[np.ix_(hidden, hidden)]
                - slope @ sigma[np.ix_(known, hidden)])
        for g in range(len(means)):
            means[g] = filled[labels == g].mean(axis=0)
        gap = filled - means[labels]
        new = (gap.T @ gap + extra) / n
        done = np.abs(new - sigma).max() < 1e-9
        sigma = new
        if done:
            break
    return sigma * np.outer(unit, unit)


def epsilon(cov: np.ndarray) -> float:
    """Greenhouse and Geisser's epsilon of a covariance, in [1/(k-1), 1]."""
    k = len(cov)
    if k < 3:
        return 1.0
    centre = np.eye(k) - 1 / k
    inner = centre @ cov @ centre
    square = float(np.sum(inner ** 2))
    if square <= 0:
        return 1.0
    return float(np.clip(np.trace(inner) ** 2 / ((k - 1) * square),
                         1 / (k - 1), 1.0))


# --------------------------------------------------------------------------
# Designs
# --------------------------------------------------------------------------
def _sum_coding(count: int) -> np.ndarray:
    """Level -> k-1 columns that add up to zero over the levels."""
    return np.vstack([np.eye(count - 1), -np.ones(count - 1)])


def _shape(cells: dict, subjects) -> dict:
    """How many subjects, and how many of them miss a condition."""
    per = {}
    for s in subjects:
        per[s] = per.get(s, 0) + 1
    return {"subjects": len(per), "observations": len(subjects),
            "alone": sum(1 for v in per.values() if v == 1), "per": per}


def _corrected(test: dict, eps: float) -> float:
    if not np.isfinite(test["ddf"]):
        return float("nan")
    return float(sps.f.sf(test["F"], test["df"] * eps, test["ddf"] * eps))


def _finite(cells: dict) -> dict:
    return {key: {str(s): float(v) for s, v in values.items()
                  if np.isfinite(float(v))} for key, values in cells.items()}


def one_factor(paired: dict) -> dict:
    """Conditions measured on the same subjects: {condition: {subject: v}}.

    Returns {effects, variances, means, contrast, ...}; "problem" holds a
    key when the model cannot be fitted.
    """
    cells = {c: v for c, v in _finite(paired).items() if v}
    names = list(cells)
    if len(names) < 2:
        return {"problem": "conditions"}
    y, level, subject = [], [], []
    for i, name in enumerate(names):
        for s, v in cells[name].items():
            y.append(v)
            level.append(i)
            subject.append(s)
    shape = _shape(cells, subject)
    if sum(1 for v in shape["per"].values() if v > 1) < 2:
        return {"problem": "subjects"}
    k = len(names)
    level = np.array(level)
    x = np.column_stack([np.ones(len(y)), _sum_coding(k)[level]])
    try:
        model = fit(y, x, subject)
    except (NotEstimable, np.linalg.LinAlgError):
        return {"problem": "estimate"}
    of = np.column_stack([np.ones(k), _sum_coding(k)])
    test = kenward_roger(model, np.eye(k)[1:])
    people = list(shape["per"])
    grid = np.array([[cells[c].get(s, np.nan) for c in names]
                     for s in people])
    cov = covariance(grid) if k > 2 else None
    eps = epsilon(cov) if cov is not None else None
    if eps is not None:
        test["epsilon"], test["p_gg"] = eps, _corrected(test, eps)
    incomplete = sum(1 for v in shape["per"].values() if v < k)
    return {"problem": "", "model": model, "names": names, "lines": of,
            "effects": [("Conditions", test)],
            "variances": [("Sujets", model["variances"][0]),
                          ("Résidus", model["variances"][-1])],
            "subjects": shape["subjects"], "incomplete": incomplete,
            "observations": len(y), "repeated": "one",
            "sizes": [len(cells[c]) for c in names],
            "observed": [float(np.mean(list(cells[c].values())))
                         for c in names]}


def _pooled(means, x, sizes, within: float) -> float:
    """The variance of the measures if subjects did not differ."""
    root = np.sqrt(sizes)
    beta, *_ = np.linalg.lstsq(x * root[:, None], means * root, rcond=None)
    left = within + float(np.sum(sizes * (means - x @ beta) ** 2))
    return left / float(np.sum(sizes) - x.shape[1])


def nested(groups: dict) -> dict:
    """Several measures of each subject: {group: {subject: measures}}.

    What was treated is the subject: ten cells of one mouse say more of that
    mouse, not of ten mice. The subject is a random effect within its group,
    and a name found in two groups is two subjects.

    Its variance is zero at the least, as in Prism and R: left free, it could
    fall below, until the subject measured most weighed alone for its group.
    """
    held = {}
    for name, subjects in groups.items():
        kept = {s: np.asarray(v, dtype=float) for s, v in subjects.items()}
        kept = {s: v[np.isfinite(v)] for s, v in kept.items()}
        kept = {s: v for s, v in kept.items() if v.size}
        if kept:
            held[name] = kept
    names = list(held)
    if len(names) < 2:
        return {"problem": "groups"}
    if any(len(subjects) < 2 for subjects in held.values()):
        return {"problem": "alone"}
    of = [(i, v) for i, name in enumerate(names) for v in held[name].values()]
    sizes = np.array([v.size for _, v in of], dtype=float)
    if sizes.max() < 2:
        return {"problem": "single"}
    lines = np.column_stack([np.ones(len(names)), _sum_coding(len(names))])
    x = lines[[i for i, _ in of]]
    means = np.array([v.mean() for _, v in of])
    within = float(sum(np.sum((v - v.mean()) ** 2) for _, v in of))
    count = int(sizes.sum())
    size = max(float(np.mean(means ** 2)), 1e-300)
    if within <= 1e-20 * count * size:        # copies, not measures
        return {"problem": "copies"}
    unit = float(np.sqrt(_pooled(means, x, sizes, within)))
    try:
        model = _estimate(
            _Nested(means / unit, x, sizes, within / unit ** 2), unit,
            np.array([0.0, _pooled(means / unit, x, sizes,
                                   within / unit ** 2)]))
    except (NotEstimable, np.linalg.LinAlgError):
        return {"problem": "estimate"}
    test = kenward_roger(model, np.eye(len(names))[1:])
    if not np.isfinite(test["p"]):
        return {"problem": "estimate"}
    between, noise = (float(v) for v in model["variances"])
    return {"problem": "", "model": model, "names": names, "lines": lines,
            "effects": [("Groupes", test)],
            "variances": [("Entre sujets d'un groupe", between),
                          ("Entre mesures d'un sujet", noise)],
            "subjects": len(of), "observations": count,
            "share": between / (between + noise),
            "sizes": [len(held[name]) for name in names],
            "measures": [int(sum(v.size for v in held[name].values()))
                         for name in names],
            "observed": [float(np.mean([v.mean() for v in
                                        held[name].values()]))
                         for name in names]}


def repeated_factor(cells: dict) -> str:
    """Which factor is measured on the same subjects, from their names."""
    first, second = {}, {}
    for (a, b), values in cells.items():
        for s in values:
            first.setdefault(s, set()).add(a)
            second.setdefault(s, set()).add(b)
    over_a = any(len(v) > 1 for v in first.values())
    over_b = any(len(v) > 1 for v in second.values())
    return {(True, True): "both", (True, False): "first",
            (False, True): "second", (False, False): "none"}[over_a, over_b]


def two_factors(cells: dict, name_a: str, name_b: str,
                repeated: str = "auto") -> dict:
    """Two crossed factors, one or both measured on the same subjects.

    `cells` maps (level of A, level of B) to {subject: value}. With one
    repeated factor, a subject belongs to one level of the other, and a
    name found in two levels is two subjects. With both, the effect of each
    factor varies from subject to subject.
    """
    cells = _finite(cells)
    levels_a = list(dict.fromkeys(a for a, _ in cells))
    levels_b = list(dict.fromkeys(b for _, b in cells))
    if len(levels_a) < 2 or len(levels_b) < 2:
        return {"problem": "levels"}
    if any(not cells.get(key) for key in itertools.product(levels_a,
                                                           levels_b)):
        return {"problem": "empty"}
    found = repeated_factor(cells)
    if repeated == "auto":
        repeated = found
    if repeated == "none" or found == "none":
        return {"problem": "independent"}
    y, a_of, b_of, subject = [], [], [], []
    for (a, b), values in cells.items():
        for s, v in values.items():
            y.append(v)
            a_of.append(levels_a.index(a))
            b_of.append(levels_b.index(b))
            subject.append({"both": s, "second": f"{a}\0{s}",
                            "first": f"{b}\0{s}"}[repeated])
    shape = _shape(cells, subject)
    if sum(1 for v in shape["per"].values() if v > 1) < 2:
        return {"problem": "subjects"}
    a_of, b_of = np.array(a_of), np.array(b_of)
    ka, kb = len(levels_a), len(levels_b)
    ca, cb = _sum_coding(ka), _sum_coding(kb)

    def line(i, j):
        return np.concatenate([[1.0], ca[i], cb[j],
                               np.outer(ca[i], cb[j]).ravel()])

    x = np.array([line(i, j) for i, j in zip(a_of, b_of)])
    try:
        model = fit(y, x, subject,
                    (a_of, b_of) if repeated == "both" else ())
    except (NotEstimable, np.linalg.LinAlgError):
        return {"problem": "estimate"}
    eye = np.eye(ka * kb)
    ends = np.cumsum([1, ka - 1, kb - 1, (ka - 1) * (kb - 1)])
    effects = [(title, kenward_roger(model, eye[start:end]))
               for title, start, end in zip(
                   (name_a, name_b, f"{name_a} x {name_b}"), ends, ends[1:])]
    people = list(shape["per"])
    full = {"both": ka * kb, "second": kb, "first": ka}[repeated]
    if repeated != "both":
        # sphericity of the repeated factor, within the groups of the other
        inner = b_of if repeated == "second" else a_of
        outer = a_of if repeated == "second" else b_of
        where = {s: i for i, s in enumerate(people)}
        grid = np.full((len(people), full), np.nan)
        group = np.zeros(len(people), dtype=int)
        for value, s, i, o in zip(y, subject, inner, outer):
            grid[where[s], i], group[where[s]] = value, o
        cov = covariance(grid, group) if full > 2 else None
        if cov is not None:
            eps = epsilon(cov)
            for title, test in effects:
                if title != (name_a if repeated == "second" else name_b):
                    test["epsilon"] = eps
                    test["p_gg"] = _corrected(test, eps)
    variances = [("Sujets", model["variances"][0])]
    if repeated == "both":
        variances += [(f"Sujets x {name_a}", model["variances"][1]),
                      (f"Sujets x {name_b}", model["variances"][2])]
    variances.append(("Résidus", model["variances"][-1]))
    names = list(itertools.product(levels_a, levels_b))
    return {"problem": "", "model": model, "names": names,
            "lines": np.array([line(i, j) for i in range(ka)
                               for j in range(kb)]),
            "effects": effects, "variances": variances,
            "subjects": shape["subjects"],
            "incomplete": sum(1 for v in shape["per"].values() if v < full),
            "observations": len(y), "repeated": repeated,
            "guessed": found,
            "sizes": [len(cells[key]) for key in names],
            "observed": [float(np.mean(list(cells[key].values())))
                         for key in names]}


def compare(result: dict, a, b) -> dict:
    """Difference between two conditions, all the data taking part."""
    names = result["names"]
    lines = result["lines"]
    return difference(result["model"],
                      lines[names.index(a)] - lines[names.index(b)])


def means(result: dict) -> list[dict]:
    """The model's mean of each condition, beside the one observed."""
    out = []
    for name, line, size, seen in zip(result["names"], result["lines"],
                                      result["sizes"], result["observed"]):
        found = difference(result["model"], line)
        half = float(sps.t.ppf(0.975, found["ddf"])) * found["se"] \
            if np.isfinite(found["ddf"]) else float("nan")
        out.append({"name": name, "n": size, "observed": seen,
                    "mean": found["estimate"], "se": found["se"],
                    "low": found["estimate"] - half,
                    "high": found["estimate"] + half})
    return out
