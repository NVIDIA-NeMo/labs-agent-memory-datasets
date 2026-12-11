# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable facts across tool operations, snapshots, and SQL check context."""

import asyncio
import sqlite3
from contextlib import closing

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import DatabaseError

from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
    SqliteView,
)
from nemo_memory_datasets.tool_servers.sql import QueryError, evaluate_query
from nemo_memory_datasets.tool_servers.state import snapshot_database
from tests.state_stores import CounterServer, CounterStore


NO_NEW_POSITIVE_COUNTERS = """
    SELECT NOT EXISTS (
        SELECT id FROM positive_counters
        EXCEPT SELECT id FROM before.positive_counters
    )
"""


def test_views_follow_tool_updates_and_keep_before_state_independent(tmp_path):
    path, before = tmp_path / "live.sqlite", tmp_path / "before.sqlite"
    CounterStore.materialize(
        path,
        {"counters": [{"id": 1, "count": 1}, {"id": 2, "count": 0}]},
    )
    snapshot_database(path, before)
    server = CounterServer.from_state_file(path)

    # Updating an included row preserves the set of positive counter IDs.
    asyncio.run(server.app.call_tool("increment", {"counter_id": 1}))
    assert evaluate_query(path, NO_NEW_POSITIVE_COUNTERS, before=before)
    assert evaluate_query(
        path,
        """SELECT
            (SELECT count FROM positive_counters WHERE id = 1) = 2
            AND (SELECT count FROM before.positive_counters WHERE id = 1) = 1
            AND NOT EXISTS (SELECT 1 FROM positive_counters WHERE id = 2)""",
        before=before,
    )

    # Crossing zero adds a row to the current view, while the snapshot stays fixed.
    asyncio.run(server.app.call_tool("increment", {"counter_id": 2}))
    assert not evaluate_query(path, NO_NEW_POSITIVE_COUNTERS, before=before)
    assert evaluate_query(
        path,
        """SELECT
            (SELECT COUNT(*) FROM positive_counters) = 2
            AND (SELECT COUNT(*) FROM before.positive_counters) = 1""",
        before=before,
    )
    with pytest.raises(QueryError, match="not authorized"):
        evaluate_query(
            path,
            "DELETE FROM counters WHERE id IN (SELECT id FROM positive_counters)",
        )


def test_documented_views_expose_executable_schema_without_loading_state():
    definition = McpServerDefinition(
        server=CounterServer, runtime=ContainerImage(image="counters:1")
    )
    schema = definition.verifier_schema
    assert "CREATE TABLE counters" in schema
    assert CounterStore.verifier_views[0].schema_sql() in schema
    assert CounterStore.verifier_views[0].description in schema
    assert [tool.name for tool in CounterServer.list_tool_specs()] == ["increment"]
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema)
        assert db.execute("SELECT * FROM positive_counters").fetchall() == []


@pytest.mark.parametrize(
    "name", ["", "two words", "main.fact", 'fact"', "a; DROP TABLE counters"]
)
def test_view_names_require_one_identifier(name):
    with pytest.raises(ValidationError, match="name"):
        SqliteView(name=name, description="A fact.", query="SELECT 1")


@pytest.mark.parametrize("field", ["description", "query"])
def test_view_requires_documented_query(field):
    values = {"name": "fact", "description": "A fact.", "query": "SELECT 1"}
    values[field] = "  "
    with pytest.raises(ValidationError, match=field):
        SqliteView(**values)


@pytest.mark.parametrize(
    "name,query",
    [
        ("fact", "SELECT missing FROM counters"),
        ("fact", "SELECT * FROM missing"),
        ("fact", "SELECT * FROM fact"),
        ("fact", "not SQL"),
        ("fact", "DELETE FROM counters"),
        ("fact", "SELECT 1; DROP TABLE counters"),
        ("counters", "SELECT 1"),
        ("sqlite_fact", "SELECT 1"),
    ],
)
def test_invalid_view_preserves_existing_database(tmp_path, name, query):
    class InvalidStore(CounterStore):
        verifier_views = (SqliteView(name=name, description="A fact.", query=query),)

    path = tmp_path / "state.sqlite"
    CounterStore.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    original = path.read_bytes()
    with pytest.raises(DatabaseError):
        InvalidStore.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_dependent_views_resolve_after_all_definitions_exist(tmp_path):
    class Store(CounterStore):
        verifier_views = (
            SqliteView(
                name="outer_fact",
                description="A dependent fact.",
                query="SELECT * FROM inner_fact",
            ),
            SqliteView(
                name="inner_fact",
                description="An underlying fact.",
                query="SELECT * FROM counters",
            ),
        )

    path = tmp_path / "state.sqlite"
    Store.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    assert evaluate_query(path, "SELECT COUNT(*) = 1 FROM outer_fact")


def test_duplicate_view_names_fail_materialization(tmp_path):
    class Store(CounterStore):
        verifier_views = CounterStore.verifier_views * 2

    path = tmp_path / "state.sqlite"
    with pytest.raises(DatabaseError, match="already exists"):
        Store.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    assert not path.exists()


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) AS total FROM counters;",
        "SELECT COUNT(*) AS total FROM counters -- current records",
        "WITH facts AS (SELECT * FROM counters) SELECT COUNT(*) AS total FROM facts",
    ],
)
def test_view_sql_handles_quoted_names_and_comments(tmp_path, query):
    class Store(CounterStore):
        verifier_views = (
            SqliteView(
                name="select",
                description="The current number of counters.\nIncludes zero counts.",
                query=query,
            ),
        )

    path = tmp_path / "state.sqlite"
    Store.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    assert evaluate_query(path, 'SELECT total = 1 FROM "select"')
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(Store.schema_sql())
        assert db.execute('SELECT total FROM "select"').fetchone() == (0,)


def test_view_queries_use_the_existing_execution_budget(tmp_path):
    class Store(CounterStore):
        verifier_views = (
            SqliteView(
                name="numbers",
                description="An unbounded sequence of positive integers.",
                query="""WITH RECURSIVE n(value) AS (
                    SELECT 1 UNION ALL SELECT value + 1 FROM n
                ) SELECT value FROM n""",
            ),
        )

    path = tmp_path / "state.sqlite"
    Store.materialize(path, {"counters": [{"id": 1, "count": 0}]})
    with pytest.raises(QueryError, match="interrupted"):
        evaluate_query(path, "SELECT SUM(value) > 0 FROM numbers")
