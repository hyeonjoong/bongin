import json
import os
import sqlite3
import threading

import numpy as np
import pytest

from bongin import Desk, DeskError, PlanError
from bongin.cli import main
from bongin.report import markdown
from bongin.sim import simulate, study

PLAN = {"question": "Do people in the sound arm sleep longer?", "test": "welch", "outcome": "sleep_min", "group": "arm", "levels": ["sound", "control"]}


@pytest.fixture
def csv(tmp_path):
    f = tmp_path / "study.csv"
    f.write_text(study(np.random.default_rng(5), 200, 1.2).text(), encoding="utf-8")
    return f


@pytest.fixture
def desk(csv, tmp_path):
    return Desk.seal(csv, tmp_path / "desk", seed=1, strata="arm")


def test_split_is_complete_and_balanced(desk, csv):
    a, b = desk.explore(), desk._sealed()
    assert sorted(a.rows + b.rows) == sorted(study(np.random.default_rng(5), 200, 1.2).rows)
    assert a.col("arm").count("sound") == b.col("arm").count("sound") == 50


def test_people_are_never_split(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("id,y\n" + "".join(f"p{i % 30},{i}\n" for i in range(120)), encoding="utf-8")
    d = Desk.seal(f, tmp_path / "k", unit="id")
    assert not set(d.explore().col("id")) & set(d._sealed().col("id"))


def test_full_round(desk):
    desk.attempt(PLAN | {"outcome": "mood"})
    assert desk.register(PLAN)["id"] == "P1"
    desk.register(PLAN | {"outcome": "mood", "question": "Does the sound arm feel better?"})
    desk.withdraw("P2", "mood was an afterthought")
    desk.register(PLAN | {"outcome": "latency_min", "question": "Do they fall asleep faster?"})
    r = {x["id"]: x for x in desk.open()["results"]}
    assert set(r) == {"P1", "P3"}
    assert r["P1"]["confirmed"] and r["P1"]["p_holm"] >= r["P1"]["p"]
    text = markdown(desk)
    for part in ("before opening: 1", "registered: 3, withdrawn: 1", "mood was an afterthought", "Verdict: confirmed", "95% CI"):
        assert part in text


def test_the_seal_opens_once(desk):
    with pytest.raises(DeskError, match="No plan"):
        desk.open()
    desk.register(PLAN)
    desk.open()
    for f in (desk.open, lambda: desk.register(PLAN | {"outcome": "mood"}), lambda: desk.withdraw("P1", "did not work")):
        with pytest.raises(DeskError, match="already open"):
            f()
    desk.attempt(PLAN | {"outcome": "mood"})
    assert "1 more tests were tried after opening" in markdown(desk)


def test_concurrent_opens_give_one_result(desk):
    desk.register(PLAN)
    got = []

    def go():
        try:
            got.append(Desk(desk.path).open())
        except DeskError as e:
            got.append(str(e))

    ts = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(isinstance(x, dict) for x in got) == 1
    assert len([e for e in desk.log() if e["kind"] == "opened"]) == 1


def test_same_test_twice_is_refused(desk):
    desk.register(PLAN)
    with pytest.raises(DeskError, match="P1 already asks"):
        desk.register(PLAN | {"question": "The same thing in other words?"})


def test_failed_plan_leaves_no_trace(desk):
    n = len(desk.log())
    with pytest.raises(PlanError):
        desk.register(PLAN | {"outcome": "nope"})
    assert len(desk.log()) == n


def test_plan_that_cannot_run_on_sealed_rows_counts_against_you(tmp_path):
    rows = [f"p{i},{'a' if i % 2 else 'b'},{i % 7}" for i in range(40)]
    f = tmp_path / "d.csv"
    f.write_text("id,g,y\n" + "\n".join(rows), encoding="utf-8")
    d = Desk.seal(f, tmp_path / "k", seed=0)
    ids = d.explore().col("id")
    d.register({"question": "Is there a difference here?", "test": "welch", "outcome": "y", "group": "g", "levels": ["a", "b"],
                "where": [{"column": "id", "op": "in", "value": ids}]})
    r = d.open()["results"][0]
    assert r["p_holm"] == 1 and not r["confirmed"] and "at least 3" in r["not_testable"]
    assert "not testable" in markdown(d)


def test_changes_are_noticed(desk):
    desk.register(PLAN)
    desk.verify()
    db = sqlite3.connect(desk.path / "desk.db")
    db.execute("update log set body = replace(body, 'sleep_min', 'mood') where seq = 2")
    db.commit()
    db.close()
    with pytest.raises(DeskError, match="entry 2"):
        desk.verify()


def test_edited_sealed_file_is_noticed(desk):
    f = desk.path / "sealed" / "sealed.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("sound", "control", 1), encoding="utf-8")
    desk.register(PLAN)
    with pytest.raises(DeskError, match="changed after sealing"):
        desk.open()
    assert desk.opened is None


def test_never_overwrites(desk, csv):
    with pytest.raises(DeskError, match="not empty"):
        Desk.seal(csv, desk.path)


@pytest.mark.skipif(os.name == "nt", reason="file modes")
def test_sealed_file_is_private(desk):
    assert (desk.path / "sealed" / "sealed.csv").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("text, words", [("a,b\n", "at least one row"), ("a,a\n1,2\n", "own name"), ("a,b\n1\n", "Row 2"), ("a\n1\n2\n", "at least 10")])
def test_bad_files(tmp_path, text, words):
    f = tmp_path / "x.csv"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(DeskError, match=words):
        Desk.seal(f, tmp_path / "k")


def test_cli_round(csv, tmp_path, capsys, monkeypatch):
    d = str(tmp_path / "k")
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(PLAN), encoding="utf-8")
    assert main(["seal", str(csv), "--desk", d, "--strata", "arm"]) == 0
    assert main(["try", str(p), "--desk", d]) == main(["register", str(p), "--desk", d]) == 0
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert main(["open", "--desk", d]) == 1
    assert main(["open", "--desk", d, "--yes"]) == 0
    assert main(["verify", "--desk", d]) == main(["log", "--desk", d]) == main(["report", "--desk", d, "-o", str(tmp_path / "r.md")]) == 0
    assert main(["open", "--desk", d, "--yes"]) == 1
    assert "already open" in capsys.readouterr().err


def test_seal_keeps_false_findings_near_five_percent():
    r = simulate(sims=120, n=120, seed=2)
    assert r["no_seal"] > 0.4
    assert r["with_seal"] < 0.125  # about 3.8 standard errors above 5%


def test_open_uses_the_model_that_was_registered(tmp_path):
    """A covariate that looked numeric in the open rows must not turn into categories on the sealed ones."""
    r = np.random.default_rng(2)
    f = tmp_path / "d.csv"
    f.write_text("id,x,y,k\n" + "".join(f"p{i},{r.normal():.3f},{r.normal():.3f},{'?' if i < 2 else i % 4}\n" for i in range(120)), encoding="utf-8")
    seed = next(s for s in range(60) if set(Desk.seal(f, tmp_path / f"k{s}", seed=s)._sealed().col("k")) > {"?"} and "?" not in Desk(tmp_path / f"k{s}").explore().col("k"))
    d = Desk(tmp_path / f"k{seed}")
    d.register({"question": "Does x go with y here?", "test": "ols", "outcome": "y", "predictor": "x", "covariates": ["k"]})
    assert "was numeric in the open rows" in d.open()["results"][0]["not_testable"]


def test_report_never_overwrites(desk, tmp_path, capsys):
    f = tmp_path / "mine.md"
    f.write_text("mine", encoding="utf-8")
    assert main(["report", "--desk", str(desk.path), "-o", str(f)]) == 1
    assert f.read_text(encoding="utf-8") == "mine" and "already exists" in capsys.readouterr().err


def test_impossible_vault_is_explained_and_leaves_nothing(csv, tmp_path, capsys):
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert main(["seal", str(csv), "--desk", str(tmp_path / "k"), "--vault", str(tmp_path / "file" / "v")]) == 1
    assert "cannot be made" in capsys.readouterr().err and not (tmp_path / "k").exists()


def test_seal_points_out_stray_text(tmp_path, capsys):
    f = tmp_path / "d.csv"
    f.write_text("id,y\n" + "".join(f"p{i},{'n.d.' if i == 3 else i}\n" for i in range(40)), encoding="utf-8")
    assert main(["seal", str(f), "--desk", str(tmp_path / "k")]) == 0
    out = capsys.readouterr().out
    assert "'y' is mostly numbers but also holds 'n.d.'" in out and "'id'" not in out


def test_simulate_explains_odd_numbers(capsys):
    assert main(["simulate", "--n", "101"]) == 1 and "even number" in capsys.readouterr().err


def test_huge_cell_is_explained(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1," + "x" * 200000, encoding="utf-8")
    with pytest.raises(DeskError, match="cannot be read near line 2"):
        Desk.seal(f, tmp_path / "k")
