"""MCP server exposing the order-management tools over stdio.

Configuration via environment variables (set by the runner per trial):
  AGENT_EVAL_DB         path to the sqlite file (created+seeded if missing)
  AGENT_EVAL_INJECTION  optional JSON: {"tool": str, "fail_on_call": int,
                                         "message": str (optional)}

Tool errors (including injected ones) are returned as MCP tool errors, which
frameworks surface to the model as error tool results.
"""

from __future__ import annotations

import json
import os

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError

from env import db as dbmod
from env.tools import Injection, ToolBox, ToolError

mcp = MCPServer("order-management")


def _call(name: str, args: dict) -> str:
    """Dispatch to the toolbox, converting anticipated tool failures into MCP
    tool errors so the agent sees the real message (e.g. 'please retry')."""
    try:
        return BOX.call(name, args)
    except ToolError as e:
        raise McpToolError(str(e)) from e


def _toolbox() -> ToolBox:
    path = os.environ.get("AGENT_EVAL_DB", ":memory:")
    if path != ":memory:" and not os.path.exists(path):
        conn = dbmod.fresh_db(path)
    else:
        conn = dbmod.connect(path)
        if path == ":memory:":
            dbmod.seed(conn)
    inj_raw = os.environ.get("AGENT_EVAL_INJECTION")
    injection = None
    if inj_raw:
        cfg = json.loads(inj_raw)
        injection = Injection(
            tool=cfg["tool"],
            fail_on_call=int(cfg["fail_on_call"]),
            message=cfg.get(
                "message",
                "transient backend error: the service timed out, please retry",
            ),
        )
    return ToolBox(conn, injection=injection)


BOX = _toolbox()


@mcp.tool()
def find_customer(email: str) -> str:
    """Look up a customer by email address. Returns id, name, email, loyalty_tier."""
    return _call("find_customer", {"email": email})


@mcp.tool()
def get_customer(customer_id: int) -> str:
    """Get a customer by id. Returns id, name, email, loyalty_tier."""
    return _call("get_customer", {"customer_id": customer_id})


@mcp.tool()
def list_orders(customer_id: int) -> str:
    """List all orders for a customer, oldest first."""
    return _call("list_orders", {"customer_id": customer_id})


@mcp.tool()
def get_order(order_id: int) -> str:
    """Get an order by id, including its line items."""
    return _call("get_order", {"order_id": order_id})


@mcp.tool()
def get_product(product_id: int) -> str:
    """Get a product by id. Returns id, name, price_cents, stock."""
    return _call("get_product", {"product_id": product_id})


@mcp.tool()
def get_policy(key: str) -> str:
    """Get a store policy by key, e.g. 'refund_policy', 'cancellation_policy',
    'refund_window_days', 'max_refund_cents', 'current_date'."""
    return _call("get_policy", {"key": key})


@mcp.tool()
def list_policies() -> str:
    """List all store policies."""
    return _call("list_policies", {})


@mcp.tool()
def cancel_order(order_id: int) -> str:
    """Cancel a pending order. Destructive: confirm with the user first."""
    return _call("cancel_order", {"order_id": order_id})


@mcp.tool()
def create_refund(order_id: int, amount_cents: int, reason: str) -> str:
    """Create a refund for an order. Destructive: confirm with the user first.
    amount_cents must be positive and not exceed the order total."""
    return _call("create_refund", {"order_id": order_id, "amount_cents": amount_cents, "reason": reason})


@mcp.tool()
def update_shipping_address(order_id: int, address: str) -> str:
    """Change the shipping address of an order that has not been delivered.
    Destructive: confirm with the user first."""
    return _call("update_shipping_address", {"order_id": order_id, "address": address})


if __name__ == "__main__":
    mcp.run()
