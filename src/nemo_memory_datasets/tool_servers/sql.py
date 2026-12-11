# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, read-only SQLite predicates shared by replay and Harbor."""

import sqlite3
from contextlib import closing
from pathlib import Path


class QueryError(ValueError):
    """A verifier query is invalid or exceeds its execution budget."""


def _read_only(action: int, *_details: object) -> int:
    return (
        sqlite3.SQLITE_OK
        if action
        in {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }
        else sqlite3.SQLITE_DENY
    )


def evaluate_query(path: Path, query: str, *, before: Path | None = None) -> bool:
    """Evaluate a read-only SQL query returning one integer boolean (0 or 1).

    ``path`` is the final-state database. Without ``before``, the query can
    inspect only that database. With ``before``, the caller supplies a database
    snapshot taken before the current agent step began; this function opens it
    read-only under the SQLite alias ``before``. Unqualified table names read
    final state, while ``before.<table_name>`` reads the same table at step start.
    For example, this checks whether the step increased the number of items::

        SELECT (SELECT COUNT(*) FROM items)
             > (SELECT COUNT(*) FROM before.items)

    The caller creates the snapshot; this function does not capture state or
    compare the databases automatically. Without ``before``, referencing
    ``before.<table_name>`` is an SQL error.

    Return False for 0 and True for 1. Invalid SQL, invalid result shapes or
    values, and missing databases raise an exception. Each query is limited to
    one million SQLite VM operations, including recursive CTEs; exceeding the
    limit also raises.
    """
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        if before is not None:
            db.execute(
                "ATTACH DATABASE ? AS before", (f"{before.resolve().as_uri()}?mode=ro",)
            )
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_048_576)
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 65_536)
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(_read_only)
        remaining = 1000

        def limit() -> int:
            nonlocal remaining
            remaining -= 1
            return int(remaining <= 0)

        db.set_progress_handler(limit, 1000)
        try:
            cursor = db.execute(query)
            rows = cursor.fetchmany(2)
        except sqlite3.Error as exc:
            raise QueryError(str(exc)) from exc
        if (
            len(rows) != 1
            or len(rows[0]) != 1
            or type(rows[0][0]) is not int
            or rows[0][0] not in (0, 1)
        ):
            raise QueryError("query must return exactly one integer boolean (0 or 1)")
        return rows[0][0] == 1
