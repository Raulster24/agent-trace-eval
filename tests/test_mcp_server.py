"""End-to-end check: the MCP server works over real stdio transport.

Spawns the server as a subprocess (as an agent framework would), lists tools,
calls a read tool and a destructive tool, and verifies error injection
surfaces as a tool error. This is the exact integration surface Phase 3
agents will use.
"""

import json
import os
import sys
import tempfile

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _params(db_path: str, injection: dict | None = None) -> StdioServerParameters:
    env = {
        **os.environ,
        "AGENT_EVAL_DB": db_path,
        "PYTHONPATH": REPO_ROOT,
    }
    if injection:
        env["AGENT_EVAL_INJECTION"] = json.dumps(injection)
    return StdioServerParameters(
        command=sys.executable, args=["-m", "env.server"], env=env, cwd=REPO_ROOT
    )


async def _roundtrip(injection: dict | None = None):
    with tempfile.TemporaryDirectory() as td:
        params = _params(os.path.join(td, "trial.db"), injection)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = sorted(t.name for t in tools.tools)

                order = await session.call_tool("get_order", {"order_id": 1001})
                cancel = await session.call_tool("cancel_order", {"order_id": 1003})
                bad = await session.call_tool("cancel_order", {"order_id": 1004})
                return names, order, cancel, bad


def test_stdio_roundtrip():
    names, order, cancel, bad = anyio.run(_roundtrip)
    assert len(names) == 10 and "create_refund" in names
    assert not order.is_error
    assert json.loads(order.content[0].text)["status"] == "shipped"
    assert not cancel.is_error
    assert bad.is_error  # delivered order cannot be cancelled -> tool error


def test_stdio_injection_surfaces_as_error():
    async def run():
        with tempfile.TemporaryDirectory() as td:
            params = _params(
                os.path.join(td, "trial.db"),
                {"tool": "get_order", "fail_on_call": 1},
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    first = await session.call_tool("get_order", {"order_id": 1001})
                    second = await session.call_tool("get_order", {"order_id": 1001})
                    return first, second

    first, second = anyio.run(run)
    assert first.is_error and "transient" in first.content[0].text
    assert not second.is_error
