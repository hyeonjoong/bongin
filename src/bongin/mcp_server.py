"""The desk as MCP tools. By default an agent can plan but cannot open the seal."""

from __future__ import annotations

from typing import Any

from . import __version__
from .desk import Desk, DeskError
from .report import markdown
from .stats import FIELDS, NEEDS, PlanError

GUIDE = """You are working at a sealed-data desk. Part of the study is open to you and part is sealed.
Explore the open rows as much as you like. When a pattern looks real, register a plan for it: one question, one test.
Plans run on the sealed rows once, all together, and only that result counts as confirmation.
Register the few tests that answer the question. Every extra plan makes the correction stricter for all of them.
Report open-row results as exploratory. Say how many tests you tried."""


def build(path, allow_open: bool = False):
    try:
        from mcp.server import MCPServer
    except ImportError as e:
        raise DeskError('MCP support is not installed. Run: pip install "bongin[mcp]"') from e
    desk = Desk(path)
    app = MCPServer("bongin", instructions=GUIDE, version=__version__, log_level="WARNING")

    def safe(f, *a):
        try:
            return f(*a)
        except (DeskError, PlanError) as e:
            return {"refused": str(e)}

    @app.tool()
    def desk_status() -> dict[str, Any]:
        """Columns of the open rows, the unit of analysis, registered plans, and whether the seal is open."""
        def go():
            m = desk.meta
            return {"rows": m["rows"], "units": m["units"], "unit": m["unit"], "alpha": m["alpha"], "opened": desk.opened is not None,
                    "columns": desk.explore().describe(), "plans": desk.plans(),
                    "plan_fields": sorted(FIELDS), "tests": {k: list(v) for k, v in NEEDS.items()}}
        return safe(go)

    @app.tool()
    def read_open_rows(start: int = 0, limit: int = 200) -> dict[str, Any]:
        """The open rows as CSV text, up to 1000 at a time. Sealed rows are never returned."""
        def go():
            t = desk.explore()
            a, k = max(0, start), max(1, min(limit, 1000))
            t2 = type(t)(t.columns, t.rows[a : a + k])
            return {"total": len(t), "start": a, "csv": t2.text()}
        return safe(go)

    @app.tool()
    def try_test(plan: dict) -> dict[str, Any]:
        """Run a test on the open rows. Exploratory. Each call is counted in the report."""
        return safe(desk.attempt, plan)

    @app.tool()
    def register_plan(plan: dict) -> dict[str, Any]:
        """Commit to one test before the seal is opened. Example:
        {"question": "Do people in the sound arm sleep longer?", "test": "welch", "outcome": "sleep_min",
         "group": "arm", "levels": ["sound", "control"], "where": [{"column": "age", "op": ">=", "value": 50}]}"""
        return safe(desk.register, plan)

    @app.tool()
    def withdraw_plan(plan_id: str, reason: str) -> dict[str, Any]:
        """Take back a plan while the seal is closed. The reason is kept in the report."""
        return safe(lambda: desk.withdraw(plan_id, reason) or {"withdrawn": plan_id})

    @app.tool()
    def read_report() -> str:
        """The full record so far, in Markdown."""
        r = safe(markdown, desk)
        return r if isinstance(r, str) else r["refused"]

    if allow_open:
        @app.tool()
        def open_seal() -> dict[str, Any]:
            """Run every registered plan on the sealed rows. This happens once and cannot be undone."""
            return safe(desk.open)

    return app
