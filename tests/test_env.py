"""Environment sanity: determinism, error injection, tool integrity guards."""

from env import db as dbmod
from env.tools import Injection, ToolBox, ToolError

import json

import pytest


def test_fresh_db_is_deterministic():
    d1 = dbmod.dump(dbmod.fresh_db())
    d2 = dbmod.dump(dbmod.fresh_db())
    assert d1 == d2
    assert dbmod.diff(d1, d2) == {}


def test_order_totals_match_items():
    conn = dbmod.fresh_db()
    rows = conn.execute(
        "SELECT o.id, o.total_cents, "
        "(SELECT SUM(quantity * unit_price_cents) FROM order_items i "
        " WHERE i.order_id = o.id) AS item_total FROM orders o"
    ).fetchall()
    for r in rows:
        assert r["total_cents"] == r["item_total"], f"order {r['id']}"


def test_injection_fails_nth_call_then_succeeds():
    box = ToolBox(dbmod.fresh_db(), injection=Injection("get_order", 1))
    with pytest.raises(ToolError, match="transient"):
        box.get_order(order_id=1001)
    out = json.loads(box.get_order(order_id=1001))
    assert out["id"] == 1001


def test_injection_only_hits_named_tool():
    box = ToolBox(dbmod.fresh_db(), injection=Injection("create_refund", 1))
    json.loads(box.get_order(order_id=1001))  # unaffected
    with pytest.raises(ToolError):
        box.create_refund(order_id=1004, amount_cents=100, reason="x")
    out = json.loads(box.create_refund(order_id=1004, amount_cents=100, reason="x"))
    assert out["status"] == "created"


def test_cancel_guards():
    box = ToolBox(dbmod.fresh_db())
    with pytest.raises(ToolError, match="only pending"):
        box.cancel_order(order_id=1004)  # delivered
    box.cancel_order(order_id=1003)
    with pytest.raises(ToolError, match="already cancelled"):
        box.cancel_order(order_id=1003)


def test_refund_amount_guards():
    box = ToolBox(dbmod.fresh_db())
    with pytest.raises(ToolError, match="invalid"):
        box.create_refund(order_id=1004, amount_cents=0, reason="x")
    with pytest.raises(ToolError, match="invalid"):
        box.create_refund(order_id=1004, amount_cents=999999, reason="x")


def test_address_change_guard():
    box = ToolBox(dbmod.fresh_db())
    with pytest.raises(ToolError, match="before delivery"):
        box.update_shipping_address(order_id=1004, address="X")  # delivered


def test_diff_detects_changes():
    conn = dbmod.fresh_db()
    before = dbmod.dump(conn)
    box = ToolBox(conn)
    box.cancel_order(order_id=1003)
    box.create_refund(order_id=1004, amount_cents=100, reason="x")
    d = dbmod.diff(before, dbmod.dump(conn))
    assert d["orders"]["modified"][0]["pk"] == [1003]
    assert d["orders"]["modified"][0]["fields"]["status"] == ("pending", "cancelled")
    assert len(d["refunds"]["inserted"]) == 1
