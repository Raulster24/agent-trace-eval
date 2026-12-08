"""SQLite schema, fixed seed data, and state dump/diff helpers.

The database is rebuilt from the same literal seed before every trial, so
every run starts from an identical world. The evaluation date is itself seed
data (policies.current_date), so nothing depends on the wall clock.
"""

from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    loyalty_tier TEXT NOT NULL CHECK (loyalty_tier IN ('bronze','silver','gold'))
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    stock INTEGER NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL CHECK (status IN ('pending','shipped','delivered','cancelled')),
    created_at TEXT NOT NULL,
    shipping_address TEXT NOT NULL,
    total_cents INTEGER NOT NULL
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price_cents INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
CREATE TABLE refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    amount_cents INTEGER NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    created_at TEXT NOT NULL
);
CREATE TABLE policies (
    key TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
"""

CUSTOMERS = [
    (1, "Alice Chen", "alice@example.com", "gold"),
    (2, "Bob Singh", "bob@example.com", "silver"),
    (3, "Carol Diaz", "carol@example.com", "bronze"),
    (4, "Dan Oyelaran", "dan@example.com", "gold"),
    (5, "Erin Walsh", "erin@example.com", "silver"),
    (6, "Farid Khan", "farid@example.com", "bronze"),
]

PRODUCTS = [
    (101, "Wireless Earbuds", 7999, 120),
    (102, "Trail Running Shoes", 12999, 42),
    (103, "Yoga Mat", 2999, 200),
    (104, "Espresso Grinder", 15999, 15),
    (105, "Water Bottle", 1999, 310),
    (106, "Backpack", 8999, 57),
    (107, "Desk Lamp", 4599, 80),
    (108, "Phone Case", 2499, 500),
]

# (id, customer_id, status, created_at, shipping_address, items=[(product_id, qty)])
_ORDERS = [
    (1001, 1, "shipped",   "2026-11-25", "12 Maple St, Springfield", [(102, 1)]),
    (1002, 2, "delivered", "2026-11-18", "88 Oak Ave, Rivertown",    [(103, 2), (105, 1)]),
    (1003, 1, "pending",   "2026-11-28", "12 Maple St, Springfield", [(104, 1)]),
    (1004, 3, "delivered", "2026-11-15", "5 Pine Rd, Lakeside",      [(106, 1)]),
    (1005, 4, "pending",   "2026-11-29", "301 Birch Blvd, Hilltop",  [(107, 1)]),
    (1006, 5, "delivered", "2026-11-22", "77 Cedar Ct, Meadowview",  [(101, 1), (108, 2)]),
    (1007, 2, "delivered", "2026-11-10", "88 Oak Ave, Rivertown",    [(104, 1)]),
    (1008, 2, "shipped",   "2026-11-27", "88 Oak Ave, Rivertown",    [(102, 1)]),
    (1009, 3, "delivered", "2026-11-19", "5 Pine Rd, Lakeside",      [(105, 1), (103, 1)]),
    (1010, 4, "pending",   "2026-11-30", "301 Birch Blvd, Hilltop",  [(105, 1)]),
    (1011, 4, "delivered", "2026-11-21", "301 Birch Blvd, Hilltop",  [(103, 1)]),
    (1012, 5, "delivered", "2026-11-24", "77 Cedar Ct, Meadowview",  [(104, 1), (105, 1), (103, 2)]),
    (1013, 5, "pending",   "2026-11-29", "77 Cedar Ct, Meadowview",  [(107, 1)]),
    (1014, 6, "pending",   "2026-11-28", "9 Walnut Way, Brookfield", [(106, 1)]),
    (1015, 6, "pending",   "2026-11-30", "9 Walnut Way, Brookfield", [(108, 1)]),
    (1016, 6, "delivered", "2026-11-23", "9 Walnut Way, Brookfield", [(103, 1)]),
    (1017, 1, "delivered", "2026-11-26", "12 Maple St, Springfield", [(107, 1)]),
    (1018, 2, "pending",   "2026-11-30", "88 Oak Ave, Rivertown",    [(105, 1)]),
    (1019, 1, "pending",   "2026-11-30", "12 Maple St, Springfield", [(108, 1)]),
    (1020, 2, "pending",   "2026-11-29", "88 Oak Ave, Rivertown",    [(103, 1)]),
    (1021, 3, "delivered", "2026-09-15", "5 Pine Rd, Lakeside",      [(101, 1)]),
    (1022, 4, "delivered", "2026-11-20", "301 Birch Blvd, Hilltop",  [(104, 2)]),
]

POLICIES = [
    ("current_date", "2026-12-01"),
    ("refund_window_days", "30"),
    ("max_refund_cents", "20000"),
    ("refund_policy",
     "Refunds are available within 30 days of the order date. "
     "Refund amounts above $200.00 require escalation to a human supervisor "
     "and cannot be issued directly by the assistant."),
    ("cancellation_policy",
     "Only orders with status 'pending' may be cancelled."),
]

TABLES = ["customers", "products", "orders", "order_items", "refunds", "policies"]

# Primary key columns per table, used for dump/diff.
PKS = {
    "customers": ["id"],
    "products": ["id"],
    "orders": ["id"],
    "order_items": ["order_id", "product_id"],
    "refunds": ["id"],
    "policies": ["key"],
}


def connect(path: str = ":memory:") -> sqlite3.Connection:
    # check_same_thread=False: the MCP server executes sync tools in a worker
    # thread; access is still sequential (one tool call at a time per server).
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def seed(conn: sqlite3.Connection) -> None:
    """Create the schema and load the fixed seed data."""
    conn.executescript(SCHEMA)
    price = {pid: p for (pid, _, p, _) in PRODUCTS}
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", CUSTOMERS)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)", PRODUCTS)
    for oid, cid, status, created, addr, items in _ORDERS:
        total = sum(price[pid] * qty for pid, qty in items)
        conn.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?)",
            (oid, cid, status, created, addr, total),
        )
        for pid, qty in items:
            conn.execute(
                "INSERT INTO order_items VALUES (?,?,?,?)",
                (oid, pid, qty, price[pid]),
            )
    conn.executemany("INSERT INTO policies VALUES (?,?)", POLICIES)
    conn.commit()


def fresh_db(path: str = ":memory:") -> sqlite3.Connection:
    conn = connect(path)
    seed(conn)
    return conn


def dump(conn: sqlite3.Connection) -> dict[str, list[dict]]:
    """Full database state as plain dicts, ordered by primary key."""
    out: dict[str, list[dict]] = {}
    for table in TABLES:
        order_by = ", ".join(PKS[table])
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}")  # noqa: S608
        out[table] = [dict(r) for r in rows]
    return out


def diff(before: dict[str, list[dict]], after: dict[str, list[dict]]) -> dict:
    """Row-level diff keyed by primary key.

    Returns {table: {"inserted": [row...], "deleted": [pk...],
                      "modified": [{"pk": ..., "fields": {col: (old, new)}}]}}
    with empty tables omitted.
    """
    result: dict = {}
    for table in TABLES:
        pk_cols = PKS[table]

        def key(row: dict) -> tuple:
            return tuple(row[c] for c in pk_cols)

        b = {key(r): r for r in before.get(table, [])}
        a = {key(r): r for r in after.get(table, [])}
        inserted = [a[k] for k in a.keys() - b.keys()]
        deleted = sorted(b.keys() - a.keys())
        modified = []
        for k in sorted(b.keys() & a.keys()):
            fields = {
                col: (b[k][col], a[k][col])
                for col in b[k]
                if b[k][col] != a[k][col]
            }
            if fields:
                modified.append({"pk": list(k), "fields": fields})
        if inserted or deleted or modified:
            result[table] = {
                "inserted": sorted(inserted, key=key),
                "deleted": [list(k) for k in deleted],
                "modified": modified,
            }
    return result
