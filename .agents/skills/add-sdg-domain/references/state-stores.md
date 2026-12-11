# Native SQLite state stores

Use this pattern when adding or refactoring a state-backed MCP server. The
example below covers generation, deterministic finalization, SQL queries, and
tool registration using the installed `nemo-memory-datasets` package.

## Model roles

| Model | Responsibility | Convention |
| --- | --- | --- |
| Shared fields | Define common fields once, without creating a table | `<Entity>Base(SQLModel)` |
| Composed content | Group related facts, such as a track's genres or a playlist's members | `<Entity>Details`, only when needed |
| Generation input | Ask the model for content and choices | `<Domain>Generation(BaseModel)` |
| Table row | Define persistent columns, keys, and constraints | Singular entity name with `table=True` |
| Final seed | Contain one `list[Table]` field for every table | `<Domain>Seed(SqliteSeed)` |
| Tool response | Expose a projection or composed result | `<Entity>Result` when its shape differs; otherwise reuse the content shape or serialize a row |

Put a fresh `metadata = MetaData()` and shared validation configuration on a
non-table `<Domain>Model(SQLModel)` base. All that domain's tables inherit it;
separately imported domains can then reuse table names. Use shared non-table
bases for fields reused by generation, tables, or results. Inherit from those
bases, rather than subclassing an already mapped table. Add only the model roles
that have a distinct purpose.

Use Pydantic `Field` for content and collection validation and SQLModel
`Field as ColumnField` for database columns. For a `Literal` stored as text,
use `ColumnField(sa_type=String)` and a SQL `CheckConstraint` for allowed values.
Pydantic validates input fields; SQL constraints enforce database invariants
during seed validation and runtime writes.

## Generation and deterministic finalization

The shared environment stage calls `generate_final_model` with the registered
`generation_model` and the store's inferred `seed_model` as `final_model`.
A distinct seed implements `from_generated(generated)`:

- Ask Data Designer for semantic content, memberships, and temporary reference
  labels when objects must refer to one another. Preserve meaningful business
  identifiers already established by the task; derive opaque database IDs.
- Never put derived UUIDs, URIs, relationship rows, positions, hashes, storage paths,
  or runtime timestamps in the generation schema. Construct them deterministically
  in `from_generated`; use supplied task context instead of the wall clock.
- Keep the transition pure: normalize values, resolve references, and build rows
  without mutating the input or performing the agent's task.
- Reject ambiguous IDs, unknown references, and conflicting choices with an
  actionable `ValueError`. The existing correction loop retries the candidate.
  Do not silently invent or discard semantic choices to make a seed valid.
- Persist ordering only when it has domain meaning. Derive playlist positions
  by enumerating ordered members; sort unordered results by stable keys in SQL.

Before accepting a candidate, the environment stage calls
`Store.validate_seed(seed)` inside `generate_final_model`'s finalizer callback.
It reuses `materialize()` in a temporary database to check SQL constraints, then
removes the database on success or failure. Constraint violations become
`ValueError` feedback for the existing correction loop; filesystem and database
operational errors propagate. Keep this I/O out of `from_generated` and Pydantic
validators.

The exported `tool_state` is the finalized seed; its live database is created
when the environment starts. If all seed fields are appropriate model inputs, omit
`generation_model` and use the seed directly; a second identity model adds no
value. As soon as fields need derivation, introduce the explicit generation
boundary rather than asking the model to fill them.

## Generated refs and SQL IDs

Use one primary key for each stored object. A URI that only wraps that key is
redundant; omit it unless a tool or external service needs it. If needed, derive
it when serializing a response instead of storing another column.

Distinguish business identifiers from database IDs. A ticket number or product
SKU can be meaningful generated content. An opaque UUID is bookkeeping and
belongs to finalization. Use `<Entity>Generation.ref` only when another generated
object needs to refer to that entity; use `<entity>_ref` or `<entity>_refs` for
those links. Nest owned content directly when no cross-reference is needed.
Refs must be unique within each entity collection in one generated environment;
every relationship ref must match a label in the referenced collection. Add a
`Field(description=...)` to every generated `ref`, `<entity>_ref`, and
`<entity>_refs` field so Data Designer sees the guidance in its JSON schema.
For entity refs, give a short label example, the uniqueness scope, and explain
that persistent IDs are derived later. For relationship refs, name the source
collection, require exact label reuse, and describe any ordering, duplicate,
or empty-list rules. Tell the generator to avoid UUIDs and URIs in these fields.
Refs need no UUID format and are discarded after finalization; runtime tools
expose the persistent IDs.

Declare generation-model fields in dependency order: referenced entities first,
then fields that refer to them. Declare entity collections before memberships
or other collections that link to those entities. LLMs commonly emit fields in
schema order; this lets later fields reuse earlier output. Treat ordering as a
generation aid and retain reference validation in `from_generated`.

Resolve relationships in two passes in `from_generated`:

1. Derive persistent IDs from the chosen domain identity. Pass `(ref, row)`
   pairs to `index_by_ref(...)` to build a map that rejects duplicate labels.
2. Pass relationship refs and that map to `resolve_refs(refs, rows_by_ref)`.
   Use the returned rows' IDs in foreign-key columns and association rows.

Both helpers are exported by `nemo_memory_datasets.tool_servers`. They preserve
the finalized objects and report invalid refs with `ValueError`. `resolve_refs`
preserves order and repeated references; enforce restrictions on duplicate
memberships with primary keys or SQL uniqueness constraints.

Keep duplicate-label and unknown-reference checks in finalization because refs
are discarded before insertion. Let SQLite reject duplicate identities and
memberships; do not repeat checks already expressed by SQL constraints in Python.
Keep semantic checks that the schema cannot enforce. Keep the maps local to
finalization; persist only resolved rows. Do not silently drop broken links or
derive an ID for a nonexistent target.

Use `uuid5` with an explicit namespace and stable identity when reproducible
UUIDs are needed. Choose the business fields that uniquely identify an entity
within its scope, and enforce that identity with matching SQL uniqueness
constraints. Renaming temporary labels or reordering input should leave these
IDs unchanged. Hash only the chosen identity fields. Do not recompute an object's
ID when its attributes later change. For domains without a natural
identity, supply a stable environment namespace and reference labels before
finalization. Use random UUIDs only when the resulting IDs are captured and
reused wherever reproducibility is required.

Tasks and SQL checks are currently generated before state. They must select
objects by stable business attributes when finalization creates the UUIDs;
agents discover the actual IDs through tools. Do not rename seed IDs that are
already embedded in task instructions or SQL. If a task must name opaque IDs,
allocate them before task generation and provide the same identity map to both
stages; replacing substrings in generated prose or SQL is not reliable.
SQLModel's UUID columns store 32 hexadecimal characters in SQLite, while tool
JSON uses the usual hyphenated representation. ORM operations handle conversion;
raw SQL should join on stored keys or select by business attributes.

This example generates folders and initially unpublished documents. Folder refs
exist only to connect generated documents to their folders. Finalization creates
UUIDs and foreign keys; runtime tools use the resulting IDs:

```python
from typing import Self
from uuid import NAMESPACE_URL, UUID, uuid5

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CheckConstraint, MetaData, UniqueConstraint
from sqlmodel import SQLModel, Field as ColumnField, select

from nemo_memory_datasets.tool_servers import (
    McpServerDefinition, SqliteSeed, SqliteStateStore, StatefulMcpServer, WheelBuild,
    index_by_ref, resolve_refs,
)


class LibraryModel(SQLModel):
    metadata = MetaData()
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class FolderBase(LibraryModel):
    name: str = Field(min_length=1)


class FolderGeneration(FolderBase):
    ref: str = Field(
        min_length=1,
        description=(
            "A short temporary label, unique within folders (for example, "
            "'folder_1'). Reuse this exact label in documents' folder_ref fields. "
            "Do not generate a UUID or URI; persistent IDs are derived during "
            "finalization."
        ),
    )


class Folder(FolderBase, table=True):
    __tablename__ = "folders"
    __table_args__ = (UniqueConstraint("name"),)
    id: UUID = ColumnField(primary_key=True)


class DocumentBase(LibraryModel):
    title: str = Field(min_length=1)


class DocumentGeneration(DocumentBase):
    folder_ref: str = Field(
        min_length=1,
        description=(
            "Copy the exact ref of this document's parent from folders. "
            "Multiple documents may reference the same folder. Do not invent "
            "a new label or use a UUID or URI."
        ),
    )


class Document(DocumentBase, table=True):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("folder_id", "title"),
        CheckConstraint("published IN (0, 1)"),
    )
    id: UUID = ColumnField(primary_key=True)
    folder_id: UUID = ColumnField(foreign_key="folders.id")
    published: bool = False


class LibraryGeneration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folders: list[FolderGeneration] = Field(min_length=1)
    documents: list[DocumentGeneration] = Field(min_length=1)


class LibrarySeed(SqliteSeed):
    folders: list[Folder]
    documents: list[Document]

    @classmethod
    def from_generated(cls, generated: LibraryGeneration) -> Self:
        folders_by_ref = index_by_ref(
            (folder.ref, Folder(
                id=uuid5(NAMESPACE_URL, f"example-library/folder/{folder.name}"),
                name=folder.name,
            ))
            for folder in generated.folders
        )
        document_folders = resolve_refs(
            (doc.folder_ref for doc in generated.documents), folders_by_ref
        )
        documents = [
            Document(id=uuid5(folder.id, doc.title), folder_id=folder.id, title=doc.title)
            for doc, folder in zip(generated.documents, document_folders)
        ]
        return cls(folders=list(folders_by_ref.values()), documents=documents)


class LibraryStore(SqliteStateStore[LibrarySeed]):
    def list_documents(self) -> list[dict]:
        with self.session() as session:
            return [row.model_dump(mode="json") for row in
                    session.exec(select(Document).order_by(Document.title))]

    def publish_document(self, document_id: UUID) -> dict:
        with self.transaction() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise ValueError("unknown document")
            document.published = True
            return document.model_dump(mode="json")


class LibraryServer(StatefulMcpServer[LibraryStore]):
    name = "library"

    def register_tools(self, app: FastMCP) -> None:
        app.add_tool(self.list_documents)
        app.add_tool(self.publish_document)

    def list_documents(self) -> list[dict]:
        return self.store.list_documents()

    def publish_document(self, document_id: UUID) -> dict:
        return self.store.publish_document(document_id)
```

Tool registration must be independent of runtime state. Register bound server
methods as above; tool discovery uses an unavailable store and rejects access
to it. The server delegates to store methods only when tools execute.

Put `LibraryServer.main()` under a `__main__` guard so the server is runnable
with `python -m`. In the domain module, register
`McpServerDefinition(server=LibraryServer, generation_model=LibraryGeneration,
runtime=WheelBuild(distribution="your-package"))` in `DomainDefinition.mcp_servers`.
Server modules must not import their domain or Data Designer configuration.
Use `state_generation_hint` for semantic constraints the models cannot express.

## Store and runtime ownership

Subclass `SqliteStateStore[YourSeed]` directly. `seed_model` is inferred from the
type argument and inherited by ordinary subclasses; no repeated assignment is
needed. Subclass `StatefulMcpServer[YourStore]` in turn: it infers `store_type`
and types `self.store` as `YourStore`. Domains supply tables, a seed, and
business operations. The shared store owns schema creation, row validation,
insertion, sessions, and atomic publication. It does not need domain-specific
setup or insertion hooks.

Our seed format requires one `list[Table]` field per table, including initially
empty tables declared with `Field(default_factory=list)`. Keeping all tables in
one domain metadata and requiring every foreign-key target in the seed are also
project conventions; SQLModel itself does not require this seed layout.
Use explicit foreign-key IDs, including
compound constraints for relationships such as company eligibility. Foreign keys
must target tables in the seed. `materialize(path, seed)` defers foreign keys,
inserts all rows in one transaction, and checks them before publishing, permitting
cyclic references. Invalid input leaves an existing destination untouched.

Constructing `YourSeed(...)` validates both its collections and their rows via
the inherited `SqliteSeed` validator, which calls `Row.model_validate(...)`.
A plain Pydantic `BaseModel` containing `list[Table]` validates the collection
but SQLModel table rows skip Pydantic field constraints without that explicit
call. Table construction and database insertion also skip those field checks.
Build rows directly in `from_generated` and let the seed validate them; no
intermediate `model_dump()` or per-row validation call is needed there.
Use `Row.model_validate(...)`
for tool-created rows when field validation is required. SQL constraints still
need to enforce invariants on every write, including updates of existing rows.

Use `session()` for a consistent read-only snapshot. Use one `transaction()` for
an entire business action; it locks before reading, commits on success, and rolls
back on failure. Leave commit/rollback to the context manager. Use `flush()` when
a dependent write or response needs pending database values. Serialize results
inside the session and keep no ORM objects or mutable state between tool calls.
Queries should filter, join, sort, and limit in SQL, with bound parameters.
Use SQLModel `Relationship` attributes to read related rows. Eager loading avoids
issuing a query per result: `lazy="joined"` loads collections in one query and
requires `session.exec(statement).unique()`; `lazy="selectin"` uses one extra
query per relationship. Project tool responses while the session is open.
Keep seed rows flat with explicit foreign keys; relationship attributes are
for runtime navigation and are excluded from `model_dump()`.

`load(path)` opens an existing database and checks SQLite integrity and foreign
keys. These are shared-store startup checks, not SQLModel requirements. Package
the seed with matching server code; schema compatibility is the caller's
responsibility.

`materialize()` uses the domain's SQLModel metadata and `create_all()` to create
tables, constraints, and indexes. `schema_sql()` renders table definitions for
prompts that generate SQL outcome checks, using SQLAlchemy's public `CreateTable`
compiler. Those definitions expose columns, keys, and constraints to generation;
they are not the database creation path.

Harbor copies the seed for each trial, keeps live state across steps, and
collects committed SQLite backups for the separate verifier. Tools expose
business actions; the harness owns database paths and snapshot operations.

For memory tasks, keep private user preferences and hidden answers out of
recoverable tool state. Seed prerequisites without already satisfying requested
outcomes. Use SQL outcome predicates and `before` snapshot comparisons for
preservation, rather than comparing entire database files.

## Evidence before finishing

Exercise generation validation through finalization and materialization, then a
real read and mutation on a reloaded store. Verify deterministic derived values,
reference errors, and the domain's important transaction constraints. Check that
`Server.list_tool_specs()` works without loading state. For a new server, also
exercise its MCP transport and normal Harbor conversion. Shared tests already
cover generic rollback, concurrency, schema isolation, and WAL snapshots; domain
tests should focus on business behavior. Inspect the actual generation JSON
schema to ensure every requested field belongs to the generator.
