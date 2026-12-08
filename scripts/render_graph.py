"""Render the real agent's graph to Mermaid, from the constructed agent
itself (not drawn by hand). Writes article/figures/agent_graph.mmd.

Uses the actual MCP server for tools; no LLM call is made, but a model
object is required to build the graph, so ANTHROPIC_API_KEY must be set.
Usage: uv run python scripts/render_graph.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

from scripts.smoke import load_dotenv  # noqa: E402


async def main() -> None:
    load_dotenv()
    from agents.langgraph_agent import mcp_agent
    from runner.core import EVAL_DATE
    from runner.models import make_chat_model

    model = make_chat_model("haiku-5.5")
    with tempfile.TemporaryDirectory() as td:
        async with mcp_agent(model, str(REPO), f"{td}/g.db", None, EVAL_DATE) as agent:
            mermaid = agent.get_graph().draw_mermaid()
    out = REPO / "article" / "figures" / "agent_graph.mmd"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(mermaid, encoding="utf-8")
    print(f"wrote {out}\n")
    print(mermaid)


if __name__ == "__main__":
    asyncio.run(main())
