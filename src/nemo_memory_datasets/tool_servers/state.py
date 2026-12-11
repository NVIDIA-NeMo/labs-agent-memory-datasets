# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed seeds and database-native transactions for local MCP environments."""

import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import get_original_bases
from typing import ClassVar, Generic, Self, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from sqlalchemy import create_engine, inspect
from sqlalchemy.dialects.sqlite import dialect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateTable, Table
from sqlmodel import SQLModel, Session


class SqliteSeed(BaseModel):
    """Validated initial database contents for a SqliteStateStore.

    Subclass with one list[TableModel] field per SQLModel table, including
    tables that start empty. Use explicit foreign-key IDs and table models
    that share a domain-specific MetaData.

    The validated table layout is cached per seed class. Each seed construction
    validates its row values, including existing SQLModel instances.
    """

    model_config = ConfigDict(
        extra="forbid", validate_default=True, revalidate_instances="always"
    )

    @classmethod
    @cache
    def table_models(cls) -> dict[str, type[SQLModel]]:
        """Cache the validated field-to-table mapping for this seed class."""
        models = {
            name: _table_model(f"{cls.__name__}.{name}", field.annotation)
            for name, field in cls.model_fields.items()
        }
        tables = [inspect(model).local_table for model in models.values()]
        _validate_unique_tables(tables)
        _validate_shared_metadata(tables)
        _validate_foreign_key_targets(tables)
        return models

    @field_validator("*", mode="before")
    @classmethod
    def validate_rows(cls, value: object, info: ValidationInfo) -> object:
        assert info.field_name is not None
        model = cls.table_models()[info.field_name]
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes, Mapping)):
            return value  # Let Pydantic report the field's list-type error.
        # SQLModel table constructors skip validation, including when nested in
        # a Pydantic model. Validate explicitly, also for existing row instances.
        return [model.model_validate(row) for row in value]


def _table_model(field_name: str, annotation: object) -> type[SQLModel]:
    if get_origin(annotation) is not list:
        raise TypeError(f"{field_name} must be a list of table rows")
    model = get_args(annotation)[0]
    if (
        not isinstance(model, type)
        or not issubclass(model, SQLModel)
        or not hasattr(model, "__table__")
    ):
        raise TypeError(f"{field_name} must contain a SQLModel table")
    return model


def _validate_unique_tables(tables: list[Table]) -> None:
    if len(set(tables)) != len(tables):
        raise TypeError("each seed table must have exactly one field")


def _validate_shared_metadata(tables: list[Table]) -> None:
    if len({table.metadata for table in tables}) > 1:
        raise TypeError("seed tables must share one domain's MetaData")


def _validate_foreign_key_targets(tables: list[Table]) -> None:
    tables_by_name = {table.key: table for table in tables}
    for table in tables:
        for foreign_key in table.foreign_keys:
            target = foreign_key.column.table
            if tables_by_name.get(target.key) is not target:
                raise TypeError(
                    "foreign keys must reference tables declared in the seed"
                )


SeedT = TypeVar("SeedT", bound=SqliteSeed)


class SqliteView(BaseModel):
    """A reusable domain fact for private SQL completion checks."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    description: str = Field(min_length=1)
    query: str = Field(min_length=1)

    def schema_sql(self) -> str:
        """Render the documented definition with a quoted SQLite identifier."""
        description = "\n".join(f"-- {line}" for line in self.description.splitlines())
        return f'{description}\nCREATE VIEW "{self.name}" AS\n{self.query.removesuffix(";")}\n;'


class StateLoadError(RuntimeError):
    """The database is missing, corrupt, or contains invalid foreign keys."""


class SqliteStateStore(Generic[SeedT]):
    """Subclass SqliteStateStore[YourSeed]; creation and sessions are shared.

    Runtime state lives only in SQLite. Each session opens a fresh connection;
    write transactions acquire their lock before the business action reads.
    """

    seed_model: type[SeedT]
    verifier_views: ClassVar[tuple[SqliteView, ...]] = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for base in get_original_bases(cls):
            if get_origin(base) is SqliteStateStore:
                cls.seed_model = get_args(base)[0]

    def __init__(self, path: Path) -> None:
        self.path = path
        self._engine = create_engine(
            "sqlite://", creator=self._connect, poolclass=NullPool
        )

    @classmethod
    def _tables(cls) -> list[Table]:
        return [
            inspect(model).local_table
            for model in cls.seed_model.table_models().values()
        ]

    @classmethod
    def validate_seed(cls, seed: object) -> None:
        """Check seed rows against SQLite constraints in a temporary database.

        Reuse materialize() and remove the database on success or failure.
        Constraint violations become ValueError for generation's correction loop;
        operational errors propagate without asking the model to repair them.
        """
        with TemporaryDirectory(prefix="nemo-memory-seed-") as directory:
            try:
                cls.materialize(Path(directory) / "state.sqlite", seed)
            except IntegrityError as exc:
                raise ValueError(
                    f"seed violates database constraints: {exc.orig}"
                ) from exc

    @classmethod
    def materialize(cls, path: str | Path, seed: object) -> None:
        """Create a database from seed rows and atomically publish it at path.

        Validate the seed, create its tables, and insert all rows in one
        transaction with deferred foreign keys.
        Build in a temporary file; replace any existing destination only after
        successful commit and close. Failed input leaves the destination intact.
        """
        seed = cls.seed_model.model_validate(seed)
        with _atomic_database(Path(path)) as temporary:
            store = cls(temporary)
            with store.transaction() as session:
                db = session.connection()
                tables = cls._tables()
                if tables:
                    tables[0].metadata.create_all(db, tables=tables)
                # Deferral permits rows in any order, including cyclic references.
                db.exec_driver_sql("PRAGMA defer_foreign_keys=ON")
                for name in cls.seed_model.model_fields:
                    session.add_all(getattr(seed, name))
                session.flush()
                if db.exec_driver_sql("PRAGMA foreign_key_check").fetchall():
                    raise ValueError("seed contains invalid foreign keys")
                for view in cls.verifier_views:
                    db.exec_driver_sql(view.schema_sql())
                # SQLite defers view resolution until a query is prepared.
                # Resolve every view after creation to permit dependent views.
                for view in cls.verifier_views:
                    db.exec_driver_sql(f'SELECT * FROM "{view.name}" LIMIT 0')

    @classmethod
    def schema_sql(cls) -> str:
        """Render tables and described views for private SQL check generation."""
        return "\n".join(
            [
                str(CreateTable(table).compile(dialect=dialect())).strip() + ";"
                for table in cls._tables()
            ]
            + [view.schema_sql() for view in cls.verifier_views]
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Open an existing database and check SQLite integrity and foreign keys."""
        store = cls(Path(path))
        try:
            with closing(store._connect()) as db:
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("integrity check failed")
                if db.execute("PRAGMA foreign_key_check").fetchall():
                    raise ValueError("invalid foreign keys")
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise StateLoadError(f"invalid state database at {path}: {exc}") from exc
        return store

    def _connect(self) -> sqlite3.Connection:
        # mode=rw prevents accidentally creating an empty database on a bad path.
        db = sqlite3.connect(
            f"{self.path.resolve().as_uri()}?mode=rw",
            uri=True,
            isolation_level=None,
            check_same_thread=False,
        )
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Read a consistent snapshot; SQLite rejects writes in this session."""
        with self._engine.connect() as db:
            db.exec_driver_sql("PRAGMA query_only=ON")
            db.exec_driver_sql("BEGIN")
            with Session(bind=db) as session:
                yield session

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Commit one complete business action, or roll it back on any failure."""
        with self._engine.connect() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            with Session(bind=db, expire_on_commit=False) as session:
                yield session
                session.flush()
                db.commit()


@contextmanager
def _atomic_database(destination: Path) -> Iterator[Path]:
    """Publish a temporary database only after its writer closes successfully."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, suffix=".sqlite", delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_database(source: Path, destination: Path) -> None:
    """Atomically publish a complete SQLite backup, including committed WAL data."""
    if source.resolve() == destination.resolve():
        raise ValueError("snapshot destination must differ from the live database")
    with _atomic_database(destination) as temporary:
        with closing(
            sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
        ) as src:
            with closing(sqlite3.connect(temporary)) as dst:
                src.backup(dst)
