"""The desk: split once, explore freely, register plans, open once."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .stats import PlanError, holm, normalize, run
from .table import Table, is_missing

START = "0" * 64


class DeskError(RuntimeError):
    """The desk refused. The message says why."""


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _link(prev: str, ts: str, kind: str, body: str) -> str:
    return hashlib.sha256("\n".join((prev, ts, kind, body)).encode()).hexdigest()


class Desk:
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "desk.db").is_file():
            raise DeskError(f"There is no desk at {self.path}. Make one with: bongin seal DATA.csv --desk {self.path}")

    @classmethod
    def seal(cls, data, path, *, unit=None, strata=None, fraction=0.5, alpha=0.05, vault=None, seed=None) -> Desk:
        """Split ``data`` and put one part out of reach. ``unit`` keeps all rows of a person together."""
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise DeskError(f"{path} already exists and is not empty. A desk is sealed once; choose a new folder.")
        if not 0.2 <= fraction <= 0.8:
            raise DeskError("The sealed fraction must be between 0.2 and 0.8.")
        if not 0 < alpha <= 0.1:
            raise DeskError("alpha must be above 0 and at most 0.1.")
        try:
            t = Table.parse(Path(data).read_text(encoding="utf-8"))
        except (ValueError, OSError) as e:
            raise DeskError(f"{data}: {e}") from e
        for c in (unit, strata):
            if c is not None and c not in t:
                raise DeskError(f"There is no column {c!r}. Columns: {', '.join(t.columns)}.")
        ids = t.col(unit) if unit else [str(i) for i in range(len(t))]
        if unit and any(is_missing(u) for u in ids):
            raise DeskError(f"Column {unit!r} has empty cells, so some rows belong to nobody.")
        stratum: dict[str, str] = {}
        for u, s in zip(ids, t.col(strata) if strata else [""] * len(t), strict=True):
            if stratum.setdefault(u, s) != s:
                raise DeskError(f"{u!r} has more than one value of {strata!r}. Strata must be constant within a unit.")
        rng = np.random.default_rng(secrets.randbits(128) if seed is None else seed)
        closed: set[str] = set()
        for s in sorted(set(stratum.values())):
            members = sorted(u for u, v in stratum.items() if v == s)
            rng.shuffle(members)
            closed.update(members[: round(len(members) * fraction)])
        inside = [u in closed for u in ids]
        sealed, explore = t.take(inside), t.take([not x for x in inside])
        if min(len(closed), len(stratum) - len(closed)) < 10:
            raise DeskError(f"There are only {len(stratum)} units. Each part needs at least 10.")
        vault = Path(vault) if vault else path / "sealed"
        target = vault / "sealed.csv"
        if target.exists():
            raise DeskError(f"{target} already exists. Choose another vault folder.")
        try:
            vault.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise DeskError(f"The folder {e.filename} cannot be made: {e.strerror}. Choose another one.") from e
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8", newline="") as f:
            f.write(sealed.text())
        (path / "explore.csv").write_text(explore.text(), encoding="utf-8", newline="")
        with sqlite3.connect(path / "desk.db") as db:
            db.execute("create table log(seq integer primary key, ts text, kind text, body text, prev text, hash text)")
        db.close()
        desk = cls(path)
        with desk._write() as add:
            add("sealed", {
                "source": Path(data).name, "vault": str(vault.resolve()), "unit": unit, "strata": strata, "alpha": alpha,
                "rows": {"explore": len(explore), "sealed": len(sealed)},
                "units": {"explore": len(stratum) - len(closed), "sealed": len(closed)},
                "sha256": {"explore": explore.sha256(), "sealed": sealed.sha256()},
            })
        return desk

    # The log

    @contextmanager
    def _write(self):
        """One writer at a time. Whatever the block decides is based on the log it holds."""
        db = sqlite3.connect(self.path / "desk.db", timeout=30, isolation_level=None)
        try:
            db.execute("begin immediate")

            def add(kind: str, body: dict) -> str:
                last = db.execute("select seq, hash from log order by seq desc limit 1").fetchone() or (0, START)
                ts, text = datetime.now(UTC).isoformat(timespec="seconds"), _canon(body)
                h = _link(last[1], ts, kind, text)
                db.execute("insert into log values (?,?,?,?,?,?)", (last[0] + 1, ts, kind, text, last[1], h))
                return h

            yield add
            db.execute("commit")
        except BaseException:
            if db.in_transaction:
                db.execute("rollback")
            raise
        finally:
            db.close()

    def log(self) -> list[dict]:
        db = sqlite3.connect(self.path / "desk.db", timeout=30)
        try:
            rows = db.execute("select seq, ts, kind, body, prev, hash from log order by seq").fetchall()
        finally:
            db.close()
        return [{"seq": s, "ts": t, "kind": k, "body": json.loads(b), "prev": p, "hash": h} for s, t, k, b, p, h in rows]

    def verify(self) -> str:
        """Recompute the chain and the data hashes. Returns the last hash."""
        prev = START
        for n, e in enumerate(self.log(), 1):
            if e["seq"] != n or e["prev"] != prev or e["hash"] != _link(prev, e["ts"], e["kind"], _canon(e["body"])):
                raise DeskError(f"The log was changed at entry {n}.")
            prev = e["hash"]
        self.explore()
        self._sealed()
        return prev

    def _find(self, kind: str) -> list[dict]:
        return [e for e in self.log() if e["kind"] == kind]

    @property
    def meta(self) -> dict:
        return self._find("sealed")[0]["body"]

    @property
    def opened(self) -> dict | None:
        return next((e["body"] | {"ts": e["ts"]} for e in self._find("opened")), None)

    def plans(self) -> list[dict]:
        """Registered plans that were not withdrawn, oldest first."""
        gone = {e["body"]["id"] for e in self._find("withdrawn")}
        return [e["body"] | {"ts": e["ts"]} for e in self._find("registered") if e["body"]["id"] not in gone]

    def _load(self, file: Path, part: str) -> Table:
        try:
            t = Table.parse(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise DeskError(f"The {part} data cannot be read: {e}") from e
        if t.sha256() != self.meta["sha256"][part]:
            raise DeskError(f"The {part} data was changed after sealing.")
        return t

    def explore(self) -> Table:
        return self._load(self.path / "explore.csv", "explore")

    def _sealed(self) -> Table:
        return self._load(Path(self.meta["vault"]) / "sealed.csv", "sealed")

    # What an agent does

    def _closed(self) -> None:
        if self.opened:
            raise DeskError("The seal is already open. Anything found from here on is exploratory and needs new data to confirm.")

    def attempt(self, plan: dict) -> dict:
        """Try a test on the open rows. It is logged, so the report can say how many were tried."""
        t, unit = self.explore(), self.meta["unit"]
        plan = normalize(plan, t, unit)
        res = run(plan, t, unit)
        with self._write() as add:
            add("tried", {"plan": plan, "explore": res})
        return res

    def register(self, plan: dict) -> dict:
        """Commit to one test before the seal is opened."""
        t, unit = self.explore(), self.meta["unit"]
        plan = normalize(plan, t, unit)
        res = run(plan, t, unit)
        with self._write() as add:
            self._closed()
            same = next((p["id"] for p in self.plans() if {**p["plan"], "question": ""} == {**plan, "question": ""}), None)
            if same:
                raise DeskError(f"{same} already asks for exactly this test.")
            body = {"id": f"P{len(self._find('registered')) + 1}", "plan": plan, "explore": res}
            add("registered", body)
        return body

    def withdraw(self, plan_id: str, reason: str) -> None:
        if len(reason.strip()) < 5:
            raise DeskError("Say why the plan is withdrawn. The reason goes in the report.")
        with self._write() as add:
            self._closed()
            if plan_id not in {p["id"] for p in self.plans()}:
                raise DeskError(f"There is no registered plan {plan_id}.")
            add("withdrawn", {"id": plan_id, "reason": " ".join(reason.split())})

    # What a person does

    def open(self) -> dict:
        """Run every registered plan on the sealed rows, once, and publish all of them together."""
        with self._write() as add:
            self._closed()
            plans, meta = self.plans(), self.meta
            if not plans:
                raise DeskError("No plan is registered, so there is nothing to open the seal for.")
            t, results = self._sealed(), []
            for p in plans:
                try:
                    r = run(p["plan"], t, meta["unit"], p["explore"].get("categories"))
                except PlanError as e:
                    r = {"p": 1.0, "estimate": None, "not_testable": str(e)}
                results.append({"id": p["id"], **r})
            for r, adj in zip(results, holm([r["p"] for r in results]), strict=True):
                r["p_holm"] = adj
                r["confirmed"] = "not_testable" not in r and adj <= meta["alpha"]
            add("opened", {"results": results})
        return {"results": results}
