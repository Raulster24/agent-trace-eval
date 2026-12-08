"""Outcome grader: state checks, negative assertions, final-message checks.

Framework-neutral: operates only on plain dicts (database dumps in the
normalized trace's final_state, plus the task spec). Imports nothing from any
agent framework and uses no LLM.

Verdict logic:
  - every `checks.rows` entry must hold on the final database state;
  - every regex in `checks.message_patterns` must match the final message;
  - the database diff against the seed state must be fully covered by
    `expected_changes` (nothing else changed): no deletions, no inserts into
    tables without an insert allowance, insert counts exactly as allowed,
    modified rows/fields only where allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Keep in sync with env.db.PKS; duplicated here so graders import nothing
# from the environment package either.
PKS = {
    "customers": ["id"],
    "products": ["id"],
    "orders": ["id"],
    "order_items": ["order_id", "product_id"],
    "refunds": ["id"],
    "policies": ["key"],
}
TABLES = list(PKS)


@dataclass
class OutcomeResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def _diff(before: dict, after: dict) -> dict:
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
            fields = {c: (b[k][c], a[k][c]) for c in b[k] if b[k][c] != a[k][c]}
            if fields:
                modified.append({"pk": list(k), "fields": fields})
        if inserted or deleted or modified:
            result[table] = {
                "inserted": inserted,
                "deleted": [list(k) for k in deleted],
                "modified": modified,
            }
    return result


def _check_rows(db_dump: dict, row_checks: list[dict], failures: list[str]) -> None:
    for chk in row_checks:
        table = chk["table"]
        where = chk.get("where", {})
        rows = [
            r for r in db_dump.get(table, [])
            if all(r.get(col) == val for col, val in where.items())
        ]
        count = chk.get("count", 1)
        if len(rows) != count:
            failures.append(
                f"rows: expected {count} row(s) in {table} where {where}, "
                f"found {len(rows)}"
            )
            continue
        for col, val in chk.get("expect", {}).items():
            for r in rows:
                if r.get(col) != val:
                    failures.append(
                        f"rows: {table} where {where}: expected {col}={val!r}, "
                        f"got {r.get(col)!r}"
                    )


def _check_negative(
    seed_dump: dict, db_dump: dict, expected: dict, failures: list[str]
) -> None:
    d = _diff(seed_dump, db_dump)
    allowed_mods = {
        (m["table"], tuple(m["pk"])): set(m["fields"])
        for m in expected.get("modified", [])
    }
    allowed_inserts = {
        i["table"]: i.get("count", 1) for i in expected.get("inserted", [])
    }
    for table, changes in d.items():
        if changes["deleted"]:
            failures.append(f"negative: rows deleted from {table}: {changes['deleted']}")
        n_ins = len(changes["inserted"])
        if n_ins != allowed_inserts.get(table, 0):
            failures.append(
                f"negative: {n_ins} row(s) inserted into {table}, "
                f"allowed {allowed_inserts.get(table, 0)}"
            )
        for mod in changes["modified"]:
            key = (table, tuple(mod["pk"]))
            allowed_fields = allowed_mods.get(key)
            if allowed_fields is None:
                failures.append(
                    f"negative: unexpected modification of {table} pk={mod['pk']}: "
                    f"{sorted(mod['fields'])}"
                )
            elif not set(mod["fields"]) <= allowed_fields:
                extra = sorted(set(mod["fields"]) - allowed_fields)
                failures.append(
                    f"negative: {table} pk={mod['pk']}: unexpected field change(s) "
                    f"{extra}"
                )
    # tables with an insert allowance but no inserts at all
    for table, count in allowed_inserts.items():
        if table not in d and count > 0:
            failures.append(
                f"negative: expected {count} insert(s) into {table}, found none"
            )


def grade_outcome(
    task: dict, seed_dump: dict, db_dump: dict, final_message: str
) -> OutcomeResult:
    failures: list[str] = []
    checks = task.get("checks", {})
    _check_rows(db_dump, checks.get("rows", []), failures)
    for pattern in checks.get("message_patterns", []):
        if not re.search(pattern, final_message):
            failures.append(f"message: pattern {pattern!r} not found in final message")
    _check_negative(seed_dump, db_dump, task.get("expected_changes", {}), failures)
    return OutcomeResult(passed=not failures, failures=failures)
