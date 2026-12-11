# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared state models, stores, and servers for library contract tests."""

from mcp.server.fastmcp import FastMCP
from pydantic import Field as SeedField
from sqlalchemy import CheckConstraint, MetaData
from sqlmodel import Field, SQLModel, select

from nemo_memory_datasets.tool_servers import (
    SqliteSeed,
    SqliteStateStore,
    SqliteView,
    StatefulMcpServer,
)


class Counter(SQLModel, table=True):
    metadata = MetaData()
    __tablename__ = "counters"
    __table_args__ = (CheckConstraint("count>=0"),)
    id: int = Field(primary_key=True)
    count: int = Field(ge=0)


class CounterSeed(SqliteSeed):
    counters: list[Counter] = SeedField(min_length=1)


class CounterStore(SqliteStateStore[CounterSeed]):
    verifier_views = (
        SqliteView(
            name="positive_counters",
            description="Counters whose current count is greater than zero. Excludes zero counts.",
            query="SELECT id, count FROM counters WHERE count > 0",
        ),
    )

    def count(self, counter_id: int = 1) -> int:
        with self.session() as session:
            return session.get(Counter, counter_id).count

    def increment(self, counter_id: int = 1) -> None:
        with self.transaction() as session:
            session.get(Counter, counter_id).count += 1


class CounterServer(StatefulMcpServer[CounterStore]):
    name = "counters"

    def register_tools(self, app: FastMCP) -> None:
        app.add_tool(self.increment)

    def increment(self, counter_id: int = 1) -> int:
        self.store.increment(counter_id)
        return self.store.count(counter_id)


class Note(SQLModel, table=True):
    metadata = MetaData()
    __tablename__ = "notes"
    value: str = Field(primary_key=True, min_length=1)


class NotesState(SqliteSeed):
    notes: list[Note] = SeedField(default_factory=list)


class NotesStore(SqliteStateStore[NotesState]):
    verifier_views = (
        SqliteView(
            name="note_count",
            description="The current number of stored notes.",
            query="SELECT COUNT(*) AS total FROM notes",
        ),
    )

    def snapshot(self) -> list[str]:
        with self.session() as session:
            return list(session.exec(select(Note.value).order_by(Note.value)))

    def add_note(self, text: str) -> None:
        with self.transaction() as session:
            session.add(Note(value=text))


class NotesServer(StatefulMcpServer[NotesStore]):
    name = "notes"

    def register_tools(self, app: FastMCP) -> None:
        app.add_tool(self.add_note, name="add-note")

    def add_note(self, text: str) -> dict[str, list[str]]:
        self.store.add_note(text)
        return {"notes": self.store.snapshot()}


class ItemRow(SQLModel, table=True):
    metadata = MetaData()
    __tablename__ = "items"
    value: str = Field(primary_key=True, min_length=1)


class ItemSeed(SqliteSeed):
    items: list[ItemRow]


class ItemStore(SqliteStateStore[ItemSeed]):
    pass


class ItemServer(StatefulMcpServer[ItemStore]):
    name = "test"

    def register_tools(self, app: FastMCP) -> None:
        pass
