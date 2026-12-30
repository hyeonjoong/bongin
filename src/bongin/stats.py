"""The fixed menu of tests a plan can ask for.

A plan is data, never code. That is what lets the desk run it on sealed rows
without handing those rows to anyone.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

from .table import Table, is_missing, number

NEEDS = {
    "welch": ("outcome", "group", "levels"),
    "mannwhitney": ("outcome", "group", "levels"),
    "fisher": ("outcome", "group", "levels"),
    "paired": ("outcome", "group", "levels", "unit"),
    "spearman": ("outcome", "predictor"),
    "ols": ("outcome", "predictor"),
}
ESTIMATE = {
    "welch": "mean difference",
    "mannwhitney": "probability that the first level is higher",
    "fisher": "difference in proportions",
    "paired": "mean within-unit difference",
    "spearman": "rank correlation",
    "ols": "slope of the predictor",
}
FIELDS = {"question", "test", "outcome", "group", "levels", "unit", "predictor", "covariates", "where", "alternative", "log_outcome"}
OPS = {"==", "!=", "<", "<=", ">", ">=", "in"}
MIN_PER_GROUP = 3
MIN_RANKED = 10


class PlanError(ValueError):
    """The plan cannot be run. The message says what to change."""


def normalize(plan: dict, table: Table, unit: str | None) -> dict:
    """Check a plan against the columns and return it in one canonical form."""
    if not isinstance(plan, dict):
        raise PlanError("A plan is a JSON object.")
    extra = set(plan) - FIELDS
    if extra:
        raise PlanError(f"Unknown field: {', '.join(sorted(extra))}. A plan can have: {', '.join(sorted(FIELDS))}.")
    q = plan.get("question")
    if not isinstance(q, str) or len(q.strip()) < 10:
        raise PlanError("Write the question this test answers in one sentence (at least 10 characters).")
    test = plan.get("test")
    if not isinstance(test, str) or test not in NEEDS:
        raise PlanError(f"test must be one of: {', '.join(NEEDS)}.")
    out = {"question": " ".join(q.split()), "test": test}
    given = dict(plan)
    if test == "paired":
        given.setdefault("unit", unit)
    elif given.get("unit") is not None:
        raise PlanError("Only the paired test takes a unit. Other tests use the unit the desk was sealed with.")
    for f in NEEDS[test]:
        if given.get(f) in (None, "", []):
            raise PlanError(f"The {test} test needs {f}.")
    for f in ("outcome", "group", "predictor", "unit"):
        if f in NEEDS[test]:
            _column(table, given[f])
            out[f] = given[f]
        elif given.get(f) is not None and f != "unit":
            raise PlanError(f"The {test} test does not use {f}.")
    if "levels" in NEEDS[test]:
        lv = given["levels"]
        if not isinstance(lv, list) or len(lv) != 2 or str(lv[0]) == str(lv[1]):
            raise PlanError("levels must name two different values of the group column. The estimate is first minus second.")
        out["levels"] = [str(x) for x in lv]
        have = set(table.col(out["group"]))
        for x in out["levels"]:
            if x not in have:
                raise PlanError(f"{x!r} does not appear in column {out['group']!r}.")
    elif given.get("levels"):
        raise PlanError(f"The {test} test does not use levels.")
    cov = given.get("covariates") or []
    if cov and test != "ols":
        raise PlanError("Only the ols test takes covariates.")
    if test == "ols":
        if not isinstance(cov, list):
            raise PlanError("covariates must be a list of column names.")
        for c in cov:
            _column(table, c)
        if len({out["outcome"], out["predictor"], *cov}) != len(cov) + 2:
            raise PlanError("The outcome, the predictor and the covariates must all be different columns.")
        out["covariates"] = sorted(cov)
    if test in ("spearman",) and out["outcome"] == out["predictor"]:
        raise PlanError("The outcome and the predictor must be different columns.")
    alt = given.get("alternative") or "two-sided"
    if alt not in ("two-sided", "greater", "less"):
        raise PlanError("alternative must be two-sided, greater or less.")
    out["alternative"] = alt
    if given.get("log_outcome") not in (None, True, False):
        raise PlanError("log_outcome must be true or false.")
    if given.get("log_outcome"):
        if test in ("fisher", "mannwhitney", "spearman"):
            raise PlanError(f"log_outcome changes nothing for the {test} test. Leave it out.")
        out["log_outcome"] = True
    where = given.get("where") or []
    if not isinstance(where, list):
        raise PlanError("where must be a list of filters.")
    out["where"] = [_filter(table, w) for w in where]
    return out


def _column(table: Table, name) -> None:
    if not isinstance(name, str) or name not in table:
        raise PlanError(f"There is no column {name!r}. Columns: {', '.join(table.columns)}.")


def _filter(table: Table, w) -> dict:
    if not isinstance(w, dict) or set(w) != {"column", "op", "value"}:
        raise PlanError('Each filter looks like {"column": "age", "op": ">=", "value": 65}.')
    _column(table, w["column"])
    if not isinstance(w["op"], str) or w["op"] not in OPS:
        raise PlanError(f"op must be one of: {', '.join(sorted(OPS))}.")
    v = w["value"]
    if w["op"] == "in":
        if not isinstance(v, list) or not v:
            raise PlanError('The value of an "in" filter is a list.')
        v = sorted({str(x) for x in v})
    elif w["op"] in ("==", "!="):
        v = str(v)
    else:
        v = number(str(v))
        if v is None:
            raise PlanError(f"{w['op']} needs a number.")
    return {"column": w["column"], "op": w["op"], "value": v}


def _same(cell: str, value: str) -> bool:
    if cell == value:
        return True
    a, b = number(cell), number(value)
    return a is not None and a == b


def _keep(cell: str, op: str, value) -> bool:
    if is_missing(cell):
        return False
    if op == "==":
        return _same(cell, value)
    if op == "!=":
        return not _same(cell, value)
    if op == "in":
        return any(_same(cell, x) for x in value)
    x = number(cell)
    if x is None:
        return False
    return {"<": x < value, "<=": x <= value, ">": x > value, ">=": x >= value}[op]


def run(plan: dict, table: Table, unit: str | None = None, categories: list[str] | None = None) -> dict:
    """Run a normalized plan. Raises PlanError when these rows cannot support it.

    ``categories`` names the covariates to treat as categories. Without it the rows decide.
    """
    t = table
    for w in plan["where"]:
        if w["op"] in ("<", "<=", ">", ">="):
            _outcome({"outcome": w["column"]}, t.col(w["column"]))  # "1,200" must not drop out unseen
        t = t.take([_keep(c, w["op"], w["value"]) for c in t.col(w["column"])])
    if plan["test"] == "ols":
        res = _ols(plan, t, unit, categories)
    else:
        res = {"welch": _two, "mannwhitney": _two, "fisher": _two, "paired": _paired, "spearman": _spearman}[plan["test"]](plan, t, unit)
    if not math.isfinite(res["p"]) or not math.isfinite(res["estimate"]):
        raise PlanError("The values do not vary enough for this test.")
    res["estimate_is"] = ESTIMATE[plan["test"]]
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in res.items()}


def _outcome(plan: dict, cells: list[str]) -> list[float | None]:
    bad = next((c for c in cells if not is_missing(c) and number(c) is None), None)
    if bad is not None:
        raise PlanError(f"{plan['outcome']!r} holds {bad!r}, which is not a number.")
    v = [number(c) for c in cells]
    if plan.get("log_outcome"):
        if any(x is not None and x <= 0 for x in v):
            raise PlanError("log_outcome needs values above zero.")
        v = [None if x is None else math.log(x) for x in v]
    return v


def _one_row_per_unit(t: Table, used: list[bool], unit: str | None, test: str) -> None:
    if unit is None:
        return
    ids = [u for u, k in zip(t.col(unit), used, strict=True) if k]
    if len(set(ids)) < len(ids):
        raise PlanError(
            f"Some {unit} values have more than one row, so rows are not independent and {test} would overstate the evidence. "
            "Filter to one row per unit, use the paired test, or use ols, which accounts for repeated rows."
        )


def _ci(est: float, se: float, df: float) -> list[float]:
    h = float(st.t.ppf(0.975, df)) * se
    return [float(est - h), float(est + h)]


def _varies(se: float, *values) -> None:
    """Refuse a standard error that is only rounding: equal decimals do not give exactly zero."""
    if se <= 1e-12 * max(np.abs(v).max() for v in values):
        raise PlanError("The values do not vary enough for this test.")


def _t_p(t: float, df: float, alternative: str) -> float:
    if alternative == "greater":
        return float(st.t.sf(t, df))
    if alternative == "less":
        return float(st.t.cdf(t, df))
    return float(2 * st.t.sf(abs(t), df))


def _two(plan: dict, t: Table, unit: str | None) -> dict:
    y, g = _outcome(plan, t.col(plan["outcome"])), t.col(plan["group"])
    used = [v is not None and c in plan["levels"] for v, c in zip(y, g, strict=True)]
    _one_row_per_unit(t, used, unit, plan["test"])
    a, b = (np.array([v for v, c in zip(y, g, strict=True) if v is not None and c == lv]) for lv in plan["levels"])
    if min(len(a), len(b)) < MIN_PER_GROUP:
        raise PlanError(f"Each group needs at least {MIN_PER_GROUP} values. Here they have {len(a)} and {len(b)}.")
    n = {"n": [len(a), len(b)]}
    if plan["test"] == "welch":
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        est, se = a.mean() - b.mean(), math.sqrt(va + vb)
        _varies(se, a, b)
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        return n | {"estimate": est, "ci95": _ci(est, se, df), "p": _t_p(est / se, df, plan["alternative"])}
    if plan["test"] == "mannwhitney":
        r = st.mannwhitneyu(a, b, alternative=plan["alternative"])
        return n | {"estimate": r.statistic / (len(a) * len(b)), "ci95": None, "p": r.pvalue}
    if not set(np.concatenate([a, b])) <= {0.0, 1.0}:
        raise PlanError("The fisher test needs an outcome coded 0 and 1.")
    x, z = int(a.sum()), int(b.sum())
    p = st.fisher_exact([[x, len(a) - x], [z, len(b) - z]], alternative=plan["alternative"]).pvalue
    pa, pb = x / len(a), z / len(b)
    (la, ua), (lb, ub) = _wilson(x, len(a)), _wilson(z, len(b))
    d = pa - pb
    ci = [d - math.hypot(pa - la, ub - pb), d + math.hypot(ua - pa, pb - lb)]
    return n | {"estimate": d, "ci95": ci, "p": p}


def _wilson(x: int, n: int) -> tuple[float, float]:
    z = float(st.norm.ppf(0.975))
    p, d = x / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def _paired(plan: dict, t: Table, unit: str | None) -> dict:
    y = _outcome(plan, t.col(plan["outcome"]))
    cells: dict[str, dict[str, list[float]]] = {}
    for v, g, u in zip(y, t.col(plan["group"]), t.col(plan["unit"]), strict=True):
        if v is not None and g in plan["levels"] and not is_missing(u):
            cells.setdefault(u, {}).setdefault(g, []).append(v)
    a, b = plan["levels"]
    pairs = [(np.mean(c[a]), np.mean(c[b])) for _, c in sorted(cells.items()) if a in c and b in c]
    if unit and unit != plan["unit"]:
        links = {(u, p) for v, g, u, p in zip(y, t.col(plan["group"]), t.col(unit), t.col(plan["unit"]), strict=True)
                 if v is not None and g in plan["levels"] and a in cells.get(p, {}) and b in cells.get(p, {})}
        if len({u for u, _ in links}) < len(links):
            raise PlanError(f"Some {unit} values are in more than one pair, so the pairs are not independent. Pair by {unit} instead.")
    d = np.array([x - z for x, z in pairs])
    if len(d) < MIN_PER_GROUP:
        raise PlanError(f"The paired test needs at least {MIN_PER_GROUP} units with both levels. Here there are {len(d)}.")
    se = d.std(ddof=1) / math.sqrt(len(d))
    _varies(se, np.array(pairs))
    est, df = d.mean(), len(d) - 1
    return {"n": len(d), "estimate": est, "ci95": _ci(est, se, df), "p": _t_p(est / se, df, plan["alternative"])}


def _spearman(plan: dict, t: Table, unit: str | None) -> dict:
    y, x = _outcome(plan, t.col(plan["outcome"])), _outcome(plan | {"outcome": plan["predictor"]}, t.col(plan["predictor"]))
    used = [a is not None and b is not None for a, b in zip(x, y, strict=True)]
    _one_row_per_unit(t, used, unit, "spearman")
    xs = [a for a, k in zip(x, used, strict=True) if k]
    ys = [a for a, k in zip(y, used, strict=True) if k]
    if len(xs) < MIN_RANKED:  # below this the usual p value is too small
        raise PlanError(f"The spearman test needs at least {MIN_RANKED} complete rows. Here there are {len(xs)}.")
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        raise PlanError("The values do not vary enough for this test.")
    r = st.spearmanr(xs, ys, alternative=plan["alternative"])
    return {"n": len(xs), "estimate": r.statistic, "ci95": None, "p": r.pvalue}


def _ols(plan: dict, t: Table, unit: str | None, categories: list[str] | None = None) -> dict:
    """Least squares with errors that allow unequal variance (HC3), or repeated rows per unit (CR1)."""
    y = _outcome(plan, t.col(plan["outcome"]))
    cols = [plan["predictor"], *plan["covariates"]]
    raw = {c: t.col(c) for c in cols}
    ids = t.col(unit) if unit else [str(i) for i in range(len(t))]
    keep = [i for i in range(len(t)) if y[i] is not None and not is_missing(ids[i]) and all(not is_missing(raw[c][i]) for c in cols)]
    xs, text = [np.ones(len(keep))], []
    for c in cols:
        cells = [raw[c][i] for i in keep]
        nums = [number(v) for v in cells]
        plain = None not in nums
        if categories is not None and c != plan["predictor"]:
            if c not in categories and not plain:
                raise PlanError(f"The covariate {c!r} was numeric in the open rows, but here it holds {cells[nums.index(None)]!r}.")
            plain = c not in categories
        if plain:
            v = np.array(nums, float)
            # Centering changes no slope and keeps large values such as 20261230 accurate.
            xs.append(v - v.mean() if len(v) else v)
        elif c == plan["predictor"]:
            raise PlanError(f"The predictor {c!r} must be numeric. Code two groups as 0 and 1.")
        else:
            text.append(c)
            xs += [np.array([v == lv for v in cells], float) for lv in sorted(set(cells))[1:]]
    X, Y = np.column_stack(xs), np.array([y[i] for i in keep], float)
    n, k = X.shape
    if n < k + 5:
        raise PlanError(f"This model has {k} terms but only {n} complete rows.")
    if np.linalg.matrix_rank(X) < k:
        raise PlanError("Some columns of the model carry the same information. Remove a covariate.")
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ Y
    e = Y - X @ beta
    groups: dict[str, list[int]] = {}
    for j, i in enumerate(keep):
        groups.setdefault(ids[i], []).append(j)
    if len(groups) < n:
        G = len(groups)
        if G < 10:
            raise PlanError(f"Repeated rows need at least 10 units for this model. Here there are {G}.")
        s = np.array([X[j].T @ e[j] for j in groups.values()])
        V, df = bread @ (s.T @ s) @ bread * (G / (G - 1)) * ((n - 1) / (n - k)), G - 1
    else:
        h = np.einsum("ij,jk,ik->i", X, bread, X)
        if h.max() > 1 - 1e-9:
            raise PlanError("One row alone decides part of this model. Remove a covariate.")
        w = X * (e / (1 - h))[:, None]
        V, df = bread @ (w.T @ w) @ bread, n - k
    se = math.sqrt(V[1, 1])
    _varies(se * np.abs(X[:, 1]).max(), Y)
    return {"n": n, "units": len(groups), "estimate": beta[1], "ci95": _ci(beta[1], se, df), "p": _t_p(beta[1] / se, df, plan["alternative"]),
            "categories": text}


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p values, in the order given."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out, top = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = top
    return out
