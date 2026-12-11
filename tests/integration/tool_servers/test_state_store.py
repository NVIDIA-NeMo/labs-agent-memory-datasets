# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transactional sessions, typed seeds, schema isolation, and snapshots."""

import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from pydantic import Field as SeedField, ValidationError
from sqlalchemy import MetaData, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlmodel import Field, SQLModel, select

from nemo_memory_datasets.tool_servers import (
    SqliteSeed,
    SqliteStateStore,
    StateLoadError,
)
from nemo_memory_datasets.tool_servers.state import snapshot_database
from tests.state_stores import Counter, CounterSeed, CounterStore


def seed(count=0):
    return {"counters": [{"id": 1, "count": count}]}


def test_seed_caches_table_layout_per_class_and_validates_each_instance():
    class Seed(CounterSeed):
        pass

    class RenamedSeed(SqliteSeed):
        rows: list[Counter]

    Seed.model_validate(seed(1))
    models = Seed.table_models()
    assert models == {"counters": Counter}
    assert RenamedSeed.table_models() == {"rows": Counter}
    assert Seed.model_validate(seed(2)).counters[0].count == 2
    assert Seed.table_models() is models
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        Seed.model_validate(seed(-1))


def test_typed_store_inherits_its_seed_and_operations(tmp_path):
    class SpecializedStore(CounterStore):
        pass

    assert SpecializedStore.seed_model is CounterSeed
    path = tmp_path / "counter.sqlite"
    SpecializedStore.materialize(path, seed(2))
    store = SpecializedStore.load(path)
    store.increment()
    assert store.count() == 3


def test_independent_connections_preserve_concurrent_updates(tmp_path):
    path = tmp_path / "counter.sqlite"
    CounterStore.materialize(path, seed())
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: CounterStore.load(path).increment(), range(40)))
    assert CounterStore.load(path).count() == 40


def test_constraint_failure_rolls_back_entire_action(tmp_path):
    path = tmp_path / "counter.sqlite"
    CounterStore.materialize(path, seed(1))
    store = CounterStore.load(path)
    with pytest.raises(IntegrityError):
        with store.transaction() as session:
            session.get(Counter, 1).count = 3
            session.flush()
            session.add(Counter(id=2, count=-1))
    assert store.count() == 1
    store.increment()
    assert store.count() == 2


def test_handler_failure_rolls_back_flushed_writes(tmp_path):
    path = tmp_path / "counter.sqlite"
    CounterStore.materialize(path, seed(1))
    store = CounterStore.load(path)
    with pytest.raises(RuntimeError, match="action failed"):
        with store.transaction() as session:
            counter = session.exec(select(Counter).where(Counter.id == 1)).one()
            counter.count = 3
            session.flush()
            raise RuntimeError("action failed")
    assert CounterStore.load(path).count() == 1
    store.increment()
    assert store.count() == 2


def test_read_session_rejects_writes(tmp_path):
    path = tmp_path / "counter.sqlite"
    CounterStore.materialize(path, seed(1))
    store = CounterStore.load(path)
    with pytest.raises(OperationalError, match="readonly"):
        with store.session() as session:
            session.exec(text("UPDATE counters SET count=9"))
    store.increment()
    assert store.count() == 2


def test_snapshot_includes_wal_and_is_independent(tmp_path):
    path, copy = tmp_path / "live.sqlite", tmp_path / "copy.sqlite"
    CounterStore.materialize(path, seed(1))
    store = CounterStore.load(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        with db:
            db.execute("UPDATE counters SET count=2")
        snapshot_database(path, copy)
        assert CounterStore.load(copy).count() == 2
        store.increment()
        assert CounterStore.load(copy).count() == 2
    assert store.count() == 3


@pytest.mark.parametrize("row", [{"id": 1, "count": -1}, Counter(id=1, count=-1)])
@pytest.mark.parametrize("container", [list, tuple, iter])
def test_seed_validates_raw_and_constructed_table_rows(row, container):
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        CounterSeed.model_validate({"counters": container([row])})


def test_invalid_seed_preserves_existing_database(tmp_path):
    path = tmp_path / "counter.sqlite"
    CounterStore.materialize(path, seed(1))
    with pytest.raises(ValidationError):
        CounterStore.materialize(path, seed(-1))
    with pytest.raises(IntegrityError):
        CounterStore.materialize(path, {"counters": [{"id": 1, "count": 3}] * 2})
    assert CounterStore.load(path).count() == 1


def test_materialize_revalidates_a_mutated_seed_without_attaching_its_rows(tmp_path):
    path = tmp_path / "counter.sqlite"
    value = CounterSeed.model_validate(seed(1))
    CounterStore.materialize(path, value)
    value.counters[0].count = -1
    with pytest.raises(ValidationError):
        CounterStore.materialize(path, value)
    assert CounterStore.load(path).count() == 1


def test_validate_seed_checks_constraints_and_cleans_up(tmp_path, monkeypatch):
    # Forces temporary database placement or a connection failure to verify cleanup. Keep this scoped fault-injection exception until the store accepts a connection factory.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    value = CounterSeed.model_validate(seed(1))
    CounterStore.validate_seed(value)
    assert inspect(value.counters[0]).transient
    assert list(tmp_path.iterdir()) == []

    value.counters.append(Counter(id=1, count=2))
    with pytest.raises(ValueError, match="UNIQUE constraint failed: counters.id"):
        CounterStore.validate_seed(value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "failure,expected",
    [(OSError, OSError), (sqlite3.OperationalError, OperationalError)],
)
def test_validate_seed_propagates_operational_errors_and_cleans_up(
    tmp_path, monkeypatch, failure, expected
):
    # Forces temporary database placement or a connection failure to verify cleanup. Keep this scoped fault-injection exception until the store accepts a connection factory.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    paths = []

    def fail_connect(store):
        assert store.path.is_file()
        paths.append(store.path)
        raise failure("database unavailable")

    # Forces temporary database placement or a connection failure to verify cleanup. Keep this scoped fault-injection exception until the store accepts a connection factory.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(CounterStore, "_connect", fail_connect)
    with pytest.raises(expected, match="database unavailable"):
        CounterStore.validate_seed(CounterSeed.model_validate(seed()))
    assert len(paths) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("contents", [None, b"not-sqlite"])
def test_load_rejects_missing_or_invalid_database(tmp_path, contents):
    path = tmp_path / "counter.sqlite"
    if contents is not None:
        path.write_bytes(contents)
    with pytest.raises(StateLoadError):
        CounterStore.load(path)
    if contents is None:
        assert not path.exists()


def test_domains_isolate_table_names(tmp_path):
    class LabeledCounter(SQLModel, table=True):
        metadata = MetaData()
        __tablename__ = "counters"
        id: int = Field(primary_key=True)
        label: str

    class LabeledSeed(SqliteSeed):
        counters: list[LabeledCounter]

    class LabeledStore(SqliteStateStore[LabeledSeed]):
        pass

    path, other = tmp_path / "counter.sqlite", tmp_path / "labels.sqlite"
    CounterStore.materialize(path, seed(1))
    LabeledStore.materialize(other, {"counters": [{"id": 1, "label": "visible"}]})
    assert CounterStore.load(path).count() == 1
    with LabeledStore.load(other).session() as session:
        assert session.get(LabeledCounter, 1).label == "visible"


def test_seed_inserts_foreign_keys_and_creates_empty_tables(tmp_path):
    class Row(SQLModel):
        metadata = MetaData()

    class Parent(Row, table=True):
        id: str = Field(primary_key=True)

    class Child(Row, table=True):
        id: str = Field(primary_key=True)
        parent_id: str = Field(foreign_key="parent.id", index=True)

    class Seed(SqliteSeed):
        children: list[Child] = SeedField(default_factory=list)
        parents: list[Parent]

    class Store(SqliteStateStore[Seed]):
        pass

    path = tmp_path / "relationships.sqlite"
    Store.materialize(path, {"parents": [{"id": "p"}]})
    with Store.load(path).session() as session:
        assert session.exec(select(Child)).all() == []
        indexes = inspect(session.connection()).get_indexes("child")
        assert [index["column_names"] for index in indexes] == [["parent_id"]]
    populated = {"parents": [{"id": "p"}], "children": [{"id": "c", "parent_id": "p"}]}
    Store.validate_seed(populated)
    Store.materialize(path, populated)
    with Store.load(path).session() as session:
        assert session.get(Child, "c").parent_id == "p"
    populated["children"][0]["parent_id"] = "missing"
    with pytest.raises(ValueError, match="foreign keys"):
        Store.validate_seed(populated)
    with pytest.raises(ValueError, match="foreign keys"):
        Store.materialize(path, populated)
    with Store.load(path).session() as session:
        assert session.get(Child, "c").parent_id == "p"
    with pytest.raises(IntegrityError):
        with Store.load(path).transaction() as session:
            session.add(Child(id="invalid", parent_id="missing"))
    ddl = Store.schema_sql()
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(ddl)
        assert db.execute(
            "SELECT count(*) FROM child JOIN parent ON child.parent_id=parent.id"
        ).fetchone() == (0,)


def test_seed_defers_self_references_until_all_rows_exist(tmp_path):
    class Node(SQLModel, table=True):
        metadata = MetaData()
        id: str = Field(primary_key=True)
        parent_id: str | None = Field(default=None, foreign_key="node.id")

    class Seed(SqliteSeed):
        nodes: list[Node]

    class Store(SqliteStateStore[Seed]):
        pass

    path = tmp_path / "graph.sqlite"
    Store.materialize(
        path,
        {
            "nodes": [
                {"id": "a", "parent_id": "b"},
                {"id": "b", "parent_id": "a"},
            ]
        },
    )
    with Store.load(path).session() as session:
        assert session.get(Node, "a").parent_id == "b"
        assert session.get(Node, "b").parent_id == "a"


def test_seed_defers_foreign_keys_across_tables(tmp_path):
    class Row(SQLModel):
        metadata = MetaData()

    class Left(Row, table=True):
        id: str = Field(primary_key=True)
        right_id: str = Field(foreign_key="right.id")

    class Right(Row, table=True):
        id: str = Field(primary_key=True)
        left_id: str = Field(foreign_key="left.id")

    class Seed(SqliteSeed):
        left: list[Left]
        right: list[Right]

    class Store(SqliteStateStore[Seed]):
        pass

    path = tmp_path / "cycle.sqlite"
    Store.materialize(
        path,
        {
            "left": [{"id": "l", "right_id": "r"}],
            "right": [{"id": "r", "left_id": "l"}],
        },
    )
    with Store.load(path).session() as session:
        assert session.get(Left, "l").right_id == "r"
        assert session.get(Right, "r").left_id == "l"


def test_seed_rejects_undeclared_foreign_table():
    class Row(SQLModel):
        metadata = MetaData()

    class Company(Row, table=True):
        id: str = Field(primary_key=True)

    class Case(Row, table=True):
        id: str = Field(primary_key=True)
        company_id: str = Field(foreign_key="company.id")

    class IncompleteSeed(SqliteSeed):
        cases: list[Case]

    with pytest.raises(TypeError, match="declared in the seed"):
        IncompleteSeed.table_models()
