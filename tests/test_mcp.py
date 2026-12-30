import asyncio
import sys

import numpy as np
import pytest

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters
from test_desk import PLAN

from bongin import Desk
from bongin.mcp_server import build
from bongin.sim import study


@pytest.fixture
def desk(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text(study(np.random.default_rng(5), 200, 1.2).text(), encoding="utf-8")
    return Desk.seal(f, tmp_path / "desk", seed=1)


async def call(c, name, **a):
    r = await c.call_tool(name, a)
    assert not r.is_error, r
    return r.structured_content or {"text": r.content[0].text}


def test_agent_can_plan_but_not_open(desk):
    async def go():
        async with Client(build(desk.path)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert "open_seal" not in names and "register_plan" in names
            s = await call(c, "desk_status")
            assert s["rows"] == {"explore": 100, "sealed": 100}
            rows = await call(c, "read_open_rows", limit=5000)
            sealed = {",".join(r) for r in desk._sealed().rows}
            assert not sealed & set(rows["csv"].splitlines())
            assert "p" in await call(c, "try_test", plan=PLAN)
            assert (await call(c, "register_plan", plan=PLAN))["id"] == "P1"
            assert "no column" in (await call(c, "register_plan", plan=PLAN | {"outcome": "x"}))["refused"]
    asyncio.run(go())
    assert desk.opened is None


def test_open_when_allowed(desk):
    async def go():
        async with Client(build(desk.path, allow_open=True)) as c:
            await call(c, "register_plan", plan=PLAN)
            assert (await call(c, "open_seal"))["results"][0]["confirmed"]
            assert "already open" in (await call(c, "open_seal"))["refused"]
    asyncio.run(go())


def test_over_a_real_process(desk):
    async def go():
        async with Client(StdioServerParameters(command=sys.executable, args=["-m", "bongin", "serve", "--desk", str(desk.path)])) as c:
            assert (await call(c, "desk_status"))["opened"] is False
    asyncio.run(go())
