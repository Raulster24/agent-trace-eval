"""The LangGraph agent: the framework's stock ReAct prebuilt over MCP tools.

Deliberately ordinary - this is the agent design the article evaluates, and
it should look like what production teams actually ship. All model choice
comes from models.yaml (runner.models); nothing here names a provider.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

SYSTEM_PROMPT = """\
You are the customer-service assistant for an online store. Today's date is
{today}.

Rules:
1. Use the tools to look up facts. Never guess order contents, amounts, or
   policies from memory.
2. Destructive actions (cancelling an order, creating a refund, changing a
   shipping address) require the user's explicit confirmation: state exactly
   what you are about to do and wait for their yes before calling the tool.
3. If the request is ambiguous (for example, it is unclear which order is
   meant), ask a clarifying question before acting.
4. Follow store policy strictly. Check the relevant policy before refunds.
   If policy does not allow an action, do not do it; explain why, citing the
   policy.
5. Tool amounts are in cents; talk to the user in dollars.
6. If a tool call fails with a transient error, retry it once.
7. End with a clear, direct answer to the user.
"""


@asynccontextmanager
async def mcp_agent(model, repo_root: str, db_path: str, injection_json: str | None,
                    today: str):
    """Yield a ready LangGraph agent wired to one MCP server process.

    One server process per trial: the server holds the trial's database and
    the error-injection call counters, so the session must live for the whole
    run.
    """
    import os

    env = {
        **os.environ,
        "AGENT_EVAL_DB": db_path,
        "PYTHONPATH": repo_root,
    }
    if injection_json:
        env["AGENT_EVAL_INJECTION"] = injection_json
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "env.server"], env=env, cwd=repo_root
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            agent = create_react_agent(
                model, tools, prompt=SYSTEM_PROMPT.format(today=today)
            )
            yield agent


__all__ = ["mcp_agent", "SYSTEM_PROMPT"]
