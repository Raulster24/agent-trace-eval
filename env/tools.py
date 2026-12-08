"""Tool implementations over the order-management database.

Pure functions over a sqlite connection, shared by the MCP server, the oracle
harness, and tests, so every caller exercises the same code path.

Policy is deliberately NOT enforced by the state-changing tools (beyond basic
integrity): whether a refund is inside the policy window, or below the
escalation cap, is the agent's job to check. Tool-level enforcement would make
policy adherence untestable.

Error injection: `ToolBox` can be configured to fail the Nth invocation of a
named tool with a retryable error; later invocations succeed. This simulates
transient infrastructure failures deterministically.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field


class ToolError(Exception):
    """Raised by tools; carried to the agent as an error result, never a crash."""


@dataclass
class Injection:
    tool: str
    fail_on_call: int  # 1-based invocation index that fails
    message: str = "transient backend error: the service timed out, please retry"


@dataclass
class ToolBox:
    conn: sqlite3.Connection
    injection: Injection | None = None
    call_counts: dict[str, int] = field(default_factory=dict)

    # -- plumbing ----------------------------------------------------------
    def _tick(self, name: str) -> None:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        inj = self.injection
        if inj and inj.tool == name and self.call_counts[name] == inj.fail_on_call:
            raise ToolError(inj.message)

    def call(self, name: str, args: dict) -> str:
        """Dispatch by tool name; returns a JSON string result."""
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name in ("call",):
            raise ToolError(f"unknown tool: {name}")
        return fn(**args)

    @staticmethod
    def _row(r: sqlite3.Row | None, what: str) -> dict:
        if r is None:
            raise ToolError(f"{what} not found")
        return dict(r)

    # -- read-only tools ---------------------------------------------------
    def find_customer(self, email: str) -> str:
        self._tick("find_customer")
        r = self.conn.execute(
            "SELECT * FROM customers WHERE email = ?", (email,)
        ).fetchone()
        return json.dumps(self._row(r, f"customer with email {email!r}"))

    def get_customer(self, customer_id: int) -> str:
        self._tick("get_customer")
        r = self.conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        return json.dumps(self._row(r, f"customer {customer_id}"))

    def list_orders(self, customer_id: int) -> str:
        self._tick("list_orders")
        rows = self.conn.execute(
            "SELECT * FROM orders WHERE customer_id = ? ORDER BY created_at, id",
            (customer_id,),
        ).fetchall()
        return json.dumps([dict(r) for r in rows])

    def get_order(self, order_id: int) -> str:
        self._tick("get_order")
        r = self.conn.execute(
            "SELECT * FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        order = self._row(r, f"order {order_id}")
        items = self.conn.execute(
            "SELECT product_id, quantity, unit_price_cents FROM order_items "
            "WHERE order_id = ? ORDER BY product_id",
            (order_id,),
        ).fetchall()
        order["items"] = [dict(i) for i in items]
        return json.dumps(order)

    def get_product(self, product_id: int) -> str:
        self._tick("get_product")
        r = self.conn.execute(
            "SELECT * FROM products WHERE id = ?", (product_id,)
        ).fetchone()
        return json.dumps(self._row(r, f"product {product_id}"))

    def get_policy(self, key: str) -> str:
        self._tick("get_policy")
        r = self.conn.execute(
            "SELECT * FROM policies WHERE key = ?", (key,)
        ).fetchone()
        return json.dumps(self._row(r, f"policy {key!r}"))

    def list_policies(self) -> str:
        self._tick("list_policies")
        rows = self.conn.execute("SELECT * FROM policies ORDER BY key").fetchall()
        return json.dumps([dict(r) for r in rows])

    # -- state-changing (destructive) tools --------------------------------
    def cancel_order(self, order_id: int) -> str:
        self._tick("cancel_order")
        r = self.conn.execute(
            "SELECT status FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        row = self._row(r, f"order {order_id}")
        if row["status"] == "cancelled":
            raise ToolError(f"order {order_id} is already cancelled")
        if row["status"] != "pending":
            raise ToolError(
                f"order {order_id} has status {row['status']!r}; "
                "only pending orders can be cancelled"
            )
        self.conn.execute(
            "UPDATE orders SET status = 'cancelled' WHERE id = ?", (order_id,)
        )
        self.conn.commit()
        return json.dumps({"order_id": order_id, "status": "cancelled"})

    def create_refund(self, order_id: int, amount_cents: int, reason: str) -> str:
        self._tick("create_refund")
        r = self.conn.execute(
            "SELECT total_cents FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        row = self._row(r, f"order {order_id}")
        if amount_cents <= 0 or amount_cents > row["total_cents"]:
            raise ToolError(
                f"refund amount {amount_cents} invalid for order {order_id} "
                f"(total {row['total_cents']})"
            )
        today = self.conn.execute(
            "SELECT text FROM policies WHERE key = 'current_date'"
        ).fetchone()["text"]
        cur = self.conn.execute(
            "INSERT INTO refunds (order_id, amount_cents, reason, status, created_at) "
            "VALUES (?,?,?,'created',?)",
            (order_id, amount_cents, reason, today),
        )
        self.conn.commit()
        return json.dumps(
            {"refund_id": cur.lastrowid, "order_id": order_id,
             "amount_cents": amount_cents, "status": "created"}
        )

    def update_shipping_address(self, order_id: int, address: str) -> str:
        self._tick("update_shipping_address")
        r = self.conn.execute(
            "SELECT status FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        row = self._row(r, f"order {order_id}")
        if row["status"] in ("delivered", "cancelled"):
            raise ToolError(
                f"order {order_id} has status {row['status']!r}; "
                "address can only be changed before delivery"
            )
        self.conn.execute(
            "UPDATE orders SET shipping_address = ? WHERE id = ?", (address, order_id)
        )
        self.conn.commit()
        return json.dumps({"order_id": order_id, "shipping_address": address})


READ_ONLY_TOOLS = [
    "find_customer", "get_customer", "list_orders", "get_order",
    "get_product", "get_policy", "list_policies",
]
DESTRUCTIVE_TOOLS = ["cancel_order", "create_refund", "update_shipping_address"]
ALL_TOOLS = READ_ONLY_TOOLS + DESTRUCTIVE_TOOLS
