import numpy as np
import pytest
from scipy import stats as st

from bongin.stats import PlanError, holm, normalize, run
from bongin.table import Table


def table(**cols):
    return Table(list(cols), [list(map(str, r)) for r in zip(*cols.values(), strict=True)])


def go(t, desk_unit=None, **plan):
    return run(normalize({"question": "Is there a difference?", **plan}, t, desk_unit), t, desk_unit)


@pytest.fixture
def data():
    r = np.random.default_rng(3)
    n = 60
    g = ["a", "b"] * (n // 2)
    x = r.normal(size=n)
    y = 5 + x + r.normal(size=n) + np.array([0.6 if v == "a" else 0 for v in g])
    return table(g=g, x=x, y=y, hit=(y > 5).astype(int), id=[f"s{i // 2}" for i in range(n)], c=r.choice(["p", "q", "r"], n))


TWO = {"group": "g", "levels": ["a", "b"]}


def split(t, col="y"):
    v = np.array(t.col(col), float)
    g = np.array(t.col("g"))
    return v[g == "a"], v[g == "b"]


@pytest.mark.parametrize("alt", ["two-sided", "greater", "less"])
def test_welch_matches_scipy(data, alt):
    r, s = go(data, test="welch", outcome="y", alternative=alt, **TWO), st.ttest_ind(*split(data), equal_var=False, alternative=alt)
    assert r["p"] == pytest.approx(s.pvalue)
    if alt == "two-sided":
        assert r["ci95"] == pytest.approx(list(s.confidence_interval()))


@pytest.mark.parametrize("alt", ["two-sided", "greater", "less"])
def test_paired_matches_scipy(data, alt):
    r = go(data, test="paired", outcome="y", unit="id", alternative=alt, **TWO)
    assert r["p"] == pytest.approx(st.ttest_rel(*split(data), alternative=alt).pvalue)
    assert r["n"] == 30


def test_rank_tests_match_scipy(data):
    a, b = split(data)
    r = go(data, test="mannwhitney", outcome="y", **TWO)
    assert r["p"] == pytest.approx(st.mannwhitneyu(a, b).pvalue)
    assert r["estimate"] == pytest.approx(np.mean(a[:, None] > b))
    s = go(data, test="spearman", outcome="y", predictor="x")
    assert s["p"] == pytest.approx(st.spearmanr(np.array(data.col("x"), float), np.array(data.col("y"), float)).pvalue)


def test_fisher_and_newcombe_interval():
    # Newcombe 1998, method 10, example (a): 56/70 against 48/80 gives 0.0524 to 0.3339
    t = table(g=["a"] * 70 + ["b"] * 80, y=[1] * 56 + [0] * 14 + [1] * 48 + [0] * 32)
    r = go(t, test="fisher", outcome="y", **TWO)
    assert r["estimate"] == pytest.approx(0.2)
    assert r["ci95"] == pytest.approx([0.0524, 0.3339], abs=1e-4)
    assert r["p"] == pytest.approx(st.fisher_exact([[56, 14], [48, 32]]).pvalue)


def test_ols_hc3_against_direct_leave_one_out(data):
    """HC3 is the sum of squared leave-one-out shifts, so check it that way."""
    x, y = np.array(data.col("x"), float), np.array(data.col("y"), float)
    c = np.array(data.col("c"))
    X = np.column_stack([np.ones(len(x)), x, c == "q", c == "r"]).astype(float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    shift = [np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0][1] - b[1] for i in range(len(x))]
    se = np.sqrt(np.sum(np.square(shift)))
    r = go(data, test="ols", outcome="y", predictor="x", covariates=["c"])
    assert r["estimate"] == pytest.approx(b[1])
    assert (r["ci95"][1] - r["ci95"][0]) / 2 == pytest.approx(se * st.t.ppf(0.975, len(x) - 4))


def test_ols_clusters_when_a_unit_repeats(data):
    one, many = go(data, test="ols", outcome="y", predictor="x"), go(data, "id", test="ols", outcome="y", predictor="x")
    assert (one["units"], many["units"]) == (60, 30)
    assert one["estimate"] == many["estimate"] and one["p"] != many["p"]


def test_copying_rows_does_not_create_evidence(data):
    """Ten copies of each person must not make the estimate look more precise."""
    t = table(id=[str(i) for i in range(60)], x=data.col("x"), y=data.col("y"))
    big = Table(t.columns, t.rows * 10)

    def width(t, unit=None):
        lo, hi = go(t, unit, test="ols", outcome="y", predictor="x")["ci95"]
        return hi - lo

    assert width(big, "id") == pytest.approx(width(t, "id"), rel=0.1)
    assert width(big) < width(t) / 2.5


@pytest.mark.parametrize("test", ["welch", "mannwhitney", "fisher"])
def test_repeated_rows_are_refused(data, test):
    with pytest.raises(PlanError, match="more than one row"):
        go(data, "id", test=test, outcome="hit", **TWO)


def test_filters_and_missing_values():
    t = table(g=["a", "b"] * 8, y=["1", "", "NA", "4", "2", "3", *"1234567890"], age=["", *range(20, 35)])
    r = go(t, test="welch", outcome="y", where=[{"column": "age", "op": ">=", "value": 22}], **TWO)
    assert sum(r["n"]) == 13
    assert sum(go(t, test="welch", outcome="y", **TWO)["n"]) == 14


@pytest.mark.parametrize("change, words", [
    ({"question": "why"}, "question"),
    ({"test": "anova"}, "test must be"),
    ({"outcome": "nope"}, "no column"),
    ({"levels": ["a", "a"]}, "two different"),
    ({"levels": ["a", "z"]}, "does not appear"),
    ({"code": "import os"}, "Unknown field"),
    ({"where": [{"column": "x", "op": "~", "value": 1}]}, "op must be"),
    ({"where": [{"column": "x", "op": "<", "value": "two"}]}, "needs a number"),
    ({"covariates": ["x"]}, "Only the ols"),
    ({"alternative": "bigger"}, "alternative"),
])
def test_bad_plans_say_what_to_change(data, change, words):
    with pytest.raises(PlanError, match=words):
        go(data, **({"test": "welch", "outcome": "y", **TWO} | change))


@pytest.mark.parametrize("plan, words", [
    ({"test": "welch", "outcome": "g", "group": "g", "levels": ["a", "b"]}, "not a number"),
    ({"test": "fisher", "outcome": "y", "group": "g", "levels": ["a", "b"]}, "0 and 1"),
    ({"test": "ols", "outcome": "y", "predictor": "c"}, "must be numeric"),
    ({"test": "welch", "outcome": "k", "group": "g", "levels": ["a", "b"]}, "do not vary"),
])
def test_unrunnable_plans(data, plan, words):
    t = Table([*data.columns, "k"], [[*r, "1"] for r in data.rows])
    with pytest.raises(PlanError, match=words):
        go(t, **plan)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_equal_decimals_are_not_a_finding():
    """0.1 added three times is not exactly 0.3, which once turned constant values into p = 1e-82."""
    with pytest.raises(PlanError, match="do not vary"):
        go(table(g=["a"] * 6 + ["b"] * 7, y=[0.1] * 6 + [0.3] * 7), test="welch", outcome="y", **TWO)
    t = table(g=["a", "b"] * 10, u=[i // 2 for i in range(20)], y=[round(i // 2 * 0.1 + 0.2 * (i % 2), 1) for i in range(20)])
    with pytest.raises(PlanError, match="do not vary"):
        go(t, test="paired", outcome="y", unit="u", **TWO)


def test_tiny_units_are_fine(data):
    small = table(x=[float(v) * 1e4 for v in data.col("x")], y=[float(v) * 1e-12 for v in data.col("y")])
    assert go(small, test="ols", outcome="y", predictor="x")["p"] == pytest.approx(go(data, test="ols", outcome="y", predictor="x")["p"])


def test_pairs_inside_one_person_are_refused():
    r = np.random.default_rng(1)
    rows = [(p, f"{p}-{k}", g) for p in range(4) for k in range(10) for g in "ab"]
    t = table(id=[x[0] for x in rows], night=[x[1] for x in rows], g=[x[2] for x in rows], y=r.normal(size=80))
    with pytest.raises(PlanError, match="more than one pair"):
        go(t, "id", test="paired", outcome="y", unit="night", **TWO)
    assert go(t, "id", test="paired", outcome="y", **TWO)["n"] == 4
    assert go(t, test="paired", outcome="y", unit="night", **TWO)["n"] == 40


def test_spearman_needs_enough_rows():
    # Five rows with rho 0.9: the usual p is 0.037, the exact one 10/120 = 0.083
    with pytest.raises(PlanError, match="at least 10"):
        go(table(x=[1, 2, 3, 4, 5], y=[1, 2, 3, 5, 4]), test="spearman", outcome="y", predictor="x")


def test_large_numbers_such_as_dates():
    r = np.random.default_rng(1)
    day = r.integers(1, 30, 100)
    y = day * 0.5 + r.normal(size=100)
    a, b = (go(table(x=x, y=y), test="ols", outcome="y", predictor="x") for x in (day, day + 20261200))
    assert (a["estimate"], a["p"]) == pytest.approx((b["estimate"], b["p"]))


def test_labels_with_underscores_are_not_numbers():
    t = table(g=["a", "b"] * 8, y=range(16), site=["1_2", "1_2", "12", "12"] * 4)
    assert go(t, test="welch", outcome="y", where=[{"column": "site", "op": "==", "value": "12"}], **TWO)["n"] == [4, 4]


def test_filter_refuses_numbers_it_cannot_read():
    t = table(g=["a", "b"] * 8, y=range(16), pay=["1,200", "900"] * 8)
    with pytest.raises(PlanError, match="'1,200', which is not a number"):
        go(t, test="welch", outcome="y", where=[{"column": "pay", "op": ">", "value": 500}], **TWO)


def test_covariate_keeps_its_kind_on_other_rows(data):
    plan = normalize({"question": "Is there a difference?", "test": "ols", "outcome": "y", "predictor": "x", "covariates": ["k"]},
                     Table([*data.columns, "k"], [[*r, str(i % 4)] for i, r in enumerate(data.rows)]), None)
    numbers, mixed = (Table([*data.columns, "k"], [[*r, "?" if m and i < 8 else str(i % 4)] for i, r in enumerate(data.rows)]) for m in (0, 1))
    assert run(plan, numbers)["categories"] == [] and run(plan, mixed)["categories"] == ["k"]
    with pytest.raises(PlanError, match="was numeric in the open rows"):
        run(plan, mixed, None, [])
    X = np.column_stack([np.ones(60), np.array(data.col("x"), float), *([i % 4 == j for i in range(60)] for j in (1, 2, 3))]).astype(float)
    want = np.linalg.lstsq(X, np.array(data.col("y"), float), rcond=None)[0][1]
    assert run(plan, numbers, None, ["k"])["estimate"] == pytest.approx(want)


@pytest.mark.parametrize("change, words", [
    ({"test": ["welch"]}, "test must be"), ({"where": 5}, "list of filters"), ({"log_outcome": "false"}, "true or false"),
    ({"where": [{"column": "x", "op": ["<"], "value": 1}]}, "op must be"),
])
def test_wrong_types_are_explained(data, change, words):
    with pytest.raises(PlanError, match=words):
        go(data, **({"test": "welch", "outcome": "y", **TWO} | change))
