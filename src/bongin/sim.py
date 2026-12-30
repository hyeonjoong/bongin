"""What the seal buys and what it costs, measured with the same code the desk runs."""

from __future__ import annotations

import numpy as np

from .stats import PlanError, run
from .table import Table

OUTCOMES = ("sleep_min", "latency_min", "awakenings", "mood")


def study(rng, n: int, effect: float) -> Table:
    """Two arms, four outcomes, two background variables. Only the first outcome can carry an effect."""
    arm = np.array(["sound", "control"] * (n // 2))
    y = np.exp(rng.normal(size=(n, len(OUTCOMES))) * 0.3 + 3)
    y[:, 0] *= np.exp(0.3 * effect * (arm == "sound"))
    sex, age = rng.choice(["f", "m"], n), rng.integers(20, 80, n)
    rows = [[a, s, str(g), *(f"{v:.4f}" for v in r)] for a, s, g, r in zip(arm, sex, age, y, strict=True)]
    return Table(["arm", "sex", "age", *OUTCOMES], rows)


def forks() -> list[dict]:
    """The 60 reasonable-looking analyses an eager analyst could try."""
    subsets = [[], [("sex", "==", "f")], [("sex", "==", "m")], [("age", ">=", 50.0)], [("age", "<", 50.0)]]
    out = []
    for y in OUTCOMES:
        for test, log in (("welch", False), ("welch", True), ("mannwhitney", False)):
            for s in subsets:
                out.append({"test": test, "outcome": y, "group": "arm", "levels": ["sound", "control"], "alternative": "two-sided",
                            "log_outcome": log, "where": [dict(zip(("column", "op", "value"), w, strict=True)) for w in s]})
    return out


def _p(plan: dict, t: Table) -> float:
    try:
        return run(plan, t)["p"]
    except PlanError:
        return 1.0


def simulate(sims: int = 200, n: int = 200, effect: float = 0.0, seed: int = 1) -> dict:
    """Share of studies that end in p <= 0.05 when the best-looking of 60 analyses is reported."""
    plans, open_hits, seal_hits = forks(), 0, 0
    for rng in np.random.default_rng(seed).spawn(sims):
        t = study(rng, n, effect)
        open_hits += min(_p(q, t) for q in plans) <= 0.05
        half = rng.permutation(n) < n // 2
        explore, sealed = t.take(half), t.take(~half)
        best = min(plans, key=lambda q: _p(q, explore))
        seal_hits += _p(best, sealed) <= 0.05
    return {"sims": sims, "n": n, "effect": effect, "analyses": len(plans), "no_seal": open_hits / sims, "with_seal": seal_hits / sims}
