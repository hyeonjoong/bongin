from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .desk import Desk, DeskError
from .report import markdown
from .stats import PlanError
from .table import Table


def _plan(text: str) -> dict:
    try:
        return json.loads(sys.stdin.read() if text == "-" else Path(text).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise PlanError(f"The plan could not be read: {e}") from e


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bongin", description="Let agents explore half of your data. Keep the other half sealed until the plan is fixed.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def cmd(name, text, desk=True):
        p = sub.add_parser(name, help=text, description=text)
        if desk:
            p.add_argument("--desk", default="desk", help="the desk folder (default: desk)")
        return p

    p = cmd("seal", "split a CSV file and seal one part")
    p.add_argument("data")
    p.add_argument("--unit", help="column that identifies a person, so all their rows stay together")
    p.add_argument("--strata", help="column to balance across the two parts, such as the study arm")
    p.add_argument("--fraction", type=float, default=0.5, help="share of units to seal (default: 0.5)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--vault", help="folder for the sealed rows, ideally one the agent cannot read")
    p = cmd("try", "run a plan on the open rows (exploratory)")
    p.add_argument("plan", help="JSON file, or - for standard input")
    p = cmd("register", "commit to a plan")
    p.add_argument("plan", help="JSON file, or - for standard input")
    p = cmd("withdraw", "take back a plan before opening")
    p.add_argument("id")
    p.add_argument("--reason", required=True)
    p = cmd("open", "run all registered plans on the sealed rows, once")
    p.add_argument("--yes", action="store_true", help="do not ask")
    p = cmd("report", "write the record in Markdown")
    p.add_argument("-o", "--output")
    cmd("log", "print the log as JSON lines")
    cmd("verify", "check that the log and the data are unchanged")
    p = cmd("serve", "offer the desk to agents over MCP")
    p.add_argument("--http", type=int, metavar="PORT", help="serve over HTTP on this machine instead of standard input and output")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--allow-open", action="store_true", help="let the agent open the seal itself")
    p = cmd("simulate", "measure false findings with and without a seal", desk=False)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--effect", type=float, default=0.0, help="true effect in standard deviations (default: 0)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace") if hasattr(sys.stdout, "reconfigure") else None
    try:
        return run(a)
    except (DeskError, PlanError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def run(a) -> int:
    if a.cmd == "simulate":
        from .sim import simulate

        if a.sims < 1 or a.n < 20 or a.n % 2:
            raise DeskError("simulate needs at least 1 study and an even number of people, 20 or more.")
        r = simulate(a.sims, a.n, a.effect)
        print(f"{r['sims']} simulated studies, {r['n']} people each, true effect {r['effect']:g} SD, {r['analyses']} analyses tried per study")
        print(f"Best analysis on all the data reaches p <= 0.05:        {r['no_seal']:.1%}")
        print(f"Best analysis, then one test on the sealed half:        {r['with_seal']:.1%}")
        return 0
    if a.cmd == "seal":
        d = Desk.seal(a.data, a.desk, unit=a.unit, strata=a.strata, fraction=a.fraction, alpha=a.alpha, vault=a.vault)
        m = d.meta
        print(f"Sealed {m['rows']['sealed']} of {sum(m['rows'].values())} rows ({m['units']['sealed']} of {sum(m['units'].values())} units).")
        print(f"Open rows:   {Path(a.desk) / 'explore.csv'}")
        print(f"Sealed rows: {m['vault']}")
        print(f"Log head:    {d.log()[-1]['hash']}")
        print("Keep the original file and the sealed folder where the agent cannot read them.")
        for c, cell in Table.parse(Path(a.data).read_text(encoding="utf-8")).stray_text().items():
            print(f"Note: column {c!r} is mostly numbers but also holds {cell!r}. A test that needs numbers will refuse it, also after opening. "
                  "If you plan to test it, clean the file and seal it again in a new desk before anyone explores.")
        return 0
    d = Desk(a.desk)
    if a.cmd == "try":
        print(json.dumps(d.attempt(_plan(a.plan)), indent=2, ensure_ascii=False))
    elif a.cmd == "register":
        r = d.register(_plan(a.plan))
        print(f"Registered {r['id']}. On the open rows: estimate {r['explore']['estimate']:.4g}, p = {r['explore']['p']:.3g}.")
    elif a.cmd == "withdraw":
        d.withdraw(a.id, a.reason)
        print(f"Withdrew {a.id}.")
    elif a.cmd == "open":
        plans = d.plans()
        if not a.yes and plans and not d.opened:
            print(f"{len(plans)} registered plans will run on the sealed rows. This happens once.")
            for p in plans:
                print(f"  {p['id']}  {p['plan']['question']}")
            try:
                answer = input("Type open to continue: ")
            except EOFError:
                answer = ""
            if answer.strip().lower() != "open":
                print("The seal stays closed.")
                return 1
        for r in d.open()["results"]:
            print(f"{r['id']}  {'confirmed' if r['confirmed'] else 'not confirmed'}  Holm p = {r['p_holm']:.3g}" + (f"  ({r['not_testable']})" if "not_testable" in r else ""))
    elif a.cmd == "report":
        text = markdown(d)
        if a.output:
            try:
                with open(a.output, "x", encoding="utf-8") as f:
                    f.write(text)
            except FileExistsError as e:
                raise DeskError(f"{a.output} already exists and was not changed. Choose another name.") from e
            print(f"Wrote {a.output}")
        else:
            print(text)
    elif a.cmd == "log":
        for e in d.log():
            print(json.dumps(e, ensure_ascii=False))
    elif a.cmd == "verify":
        print(f"The log and both data files are unchanged. Log head: {d.verify()}")
    elif a.cmd == "serve":
        from .mcp_server import build

        app = build(a.desk, a.allow_open)
        app.run("streamable-http", host=a.host, port=a.http) if a.http else app.run()
    return 0
