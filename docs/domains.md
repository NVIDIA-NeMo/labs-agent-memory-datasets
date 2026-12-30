# Build domains

Define scenario inputs, tools, and state for a custom domain. This document describes the contracts; follow the [quickstart tutorial](tutorial.md) for a worked example. Package contributor guidance is in [development](development.md).

- [Design for reuse](#design-for-reuse)
- [Domain contract](#domain-contract)
- [SQLite state stores](#sqlite-state-stores)
- [Troubleshooting](#troubleshooting)

## Design for reuse

Start with [methodology](methodology.md). A good domain gives agents real facts or rules to uncover while doing actual work, and later requests where reusing what they learned pays off. Your tools and state determine what the agent can learn or re-discover—don't describe mechanics in task prompts that the runtime doesn't actually implement.

For each workflow you support, map out what the agent can learn, which interaction reveals it, how long it stays valid, whether it remains recoverable later or becomes unavailable, and what plausible mistake or extra work forgetting it causes. Check whether ordinary records, histories, tool responses, or names already give the answer away, and make sure outcomes can be verified independently across any valid solution path.

## Domain contract

A `DomainDefinition` is the standard interface between your environment and the generation pipeline: it bundles a name, input columns, scenario guidance, optional task and verifier guidance, private environment guidance, and MCP server definitions. The shared pipeline handles the generic workflow for synthesizing multi-step, memory-dependent tasks, while your domain supplies the tools, state, and domain-specific nuance that shape those tasks. See the [example definition](../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py) and [field explanations](tutorial.md#define-and-register-the-domain).

Python callers can pass a domain directly. For CLI lookup, register it in a `DomainRegistry`, install the package, and pass `--domain-module package.registry:DOMAIN_REGISTRY`. The import executes Python code; use a trusted package. Normalize raw inputs before generation and document any [seed fields](generation.md#seed-inputs) used by prompts.

Each `McpServerDefinition` connects the server, its generation model, and its runtime package or image. Keep server imports independent of domain and Data Designer configuration. Tool discovery must work without loading state. See [runtime packaging](evaluation.md#python-api-and-custom-runtimes) and [scoring](evaluation.md#scoring) for the consumer contracts.

## Private environment guidance

`environment_rules` describes runtime behavior that public tool schemas don't expose, and `environment_dynamics_hint` supplies private guidance derived from generated state. Both guide generation and review, while your runtime code must actually implement the rules and public tool outputs must give the agent enough evidence to uncover them.

| Field | Available template inputs | Purpose |
| --- | --- | --- |
| `environment_rules` | None (static text; no Jinja templating) | Private rules describing how the environment operates for scenario, blueprint, and task construction and review, state creation, completion checks, and reference planning. |
| Server `state_generation_hint` | Row inputs, `blueprint`, and `scenario_description`; not `tool_state` | Guidance for that server's initial-state generator. |
| `environment_dynamics_hint` | Row inputs and current `tool_state` | Private guidance for checks and reference planning after state exists. |

`state_generation_hint` and `environment_dynamics_hint` support Data Designer Jinja templates, while `environment_rules` is static text supplied from scenario generation onward. The [greenhouse definition](../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py) describes its transitions in `environment_rules` and reads each generated species' requirements in `environment_dynamics_hint`; see the [quickstart tutorial](tutorial.md#separate-private-guidance-from-public-evidence) for the full public/private boundary.

For a domain with a simulated calendar, sample the initial business date as a domain input. Use the sampled date in the scenario prompt and initial-state guidance. Use the same value to set the calendar during [seed finalization](#generation-and-deterministic-finalization). Define which tool actions advance the date.

Keep hidden rules, exceptions, and answer hints out of public requests (legitimate user choices belong in the step that introduces them). Because the automated disclosure gate catches many leaks but not all of them, inspect generated prompts, tool outputs, and error messages yourself.

The shared workflow runs `scenario -> blueprint -> task -> environment -> verifier` with one `dataset_task` column, so initial-state generation sees the finished task, while `environment_rules` runs before state exists and `environment_dynamics_hint` runs afterward. Regenerate downstream stages whenever you change state or guidance, and verify that the agent can actually infer any private rule from public tool calls.

## SQLite state stores

Use this pattern when adding or refactoring a state-backed MCP server. The linked example covers generation, deterministic finalization, SQL queries, and tool registration using the installed `nemo-memory-datasets` package.

### Authoring, backend, and agent schemas

A domain's Pydantic and SQLModel data models serve three distinct boundaries:

| Boundary | Schema responsibility | Greenhouse example |
| --- | --- | --- |
| Authoring | Simple content and relationships supplied during generation | Species requirements and plants linked by temporary species references. |
| Backend | Persistent SQLite tables, derived identities, constraints, and runtime rules | SQLite species, plant, and observation tables; transactions implement growth. |
| Agent | Information exposed by operational tool schemas, descriptions, results, and errors | Plant identities, current settings, and observed treatment outcomes; no private rule table. |

Reuse a single Pydantic or SQLModel class whenever its fields fit more than one boundary, and explicitly project tool outputs whenever backend tables hold hidden rules. Keep public tool schemas focused on the work agents actually perform, keep generation advice and private rules in authoring context, and preserve normal operational history unless the workflow justifies hiding it.

### Model roles

| Model | Responsibility | Convention |
| --- | --- | --- |
| Shared fields | Define common fields once, without creating a table | `<Entity>Base(SQLModel)` |
| Composed content | Group related facts, such as a track's genres or a playlist's members | `<Entity>Details`, only when needed |
| Generation input | Ask the model for content and choices | `<Domain>Generation(BaseModel)` |
| Table row | Define persistent columns, keys, and constraints | Singular entity name with `table=True` |
| Final seed | Contain one `list[Table]` field for every table | `<Domain>Seed(SqliteSeed)` |
| Tool response | Expose a projection or composed result | `<Entity>Result` when its shape differs; otherwise reuse the content shape or serialize a row |

Put a fresh `metadata = MetaData()` and shared validation configuration on a non-table `<Domain>Model(SQLModel)` base. All that domain's tables inherit it; separately imported domains can then reuse table names. Use shared non-table bases for fields reused by generation, tables, or results. Inherit from those bases, rather than subclassing an already mapped table. Add only the model roles that have a distinct purpose.

Use Pydantic `Field` for content and collection validation and SQLModel `Field as ColumnField` for database columns. For a `Literal` stored as text, use `ColumnField(sa_type=String)` and a SQL `CheckConstraint` for allowed values. Pydantic validates input fields; SQL constraints enforce database invariants during seed validation and runtime writes.

### Generation and deterministic finalization

The environment stage uses the registered `generation_model` to validate model output. When the generation model and the store's seed model differ, the stage calls the seed model's `from_generated(generated)` method to build the seed.

- Ask Data Designer for semantic content, memberships, and temporary reference labels when objects must refer to one another. Preserve meaningful business identifiers already established by the task; derive opaque database IDs.
- Never put derived UUIDs, URIs, relationship rows, positions, hashes, storage paths, or runtime timestamps in the generation schema. Construct them deterministically in `from_generated`; use supplied task context instead of the wall clock.
- Keep the transition pure: normalize values, resolve references, and build rows without mutating the input or performing the agent's task.
- Reject ambiguous IDs, unknown references, and conflicting choices with an actionable `ValueError`. The existing correction loop retries the candidate. Do not silently invent or discard semantic choices to make a seed valid.
- Persist ordering only when it has domain meaning. Derive playlist positions by enumerating ordered members; sort unordered results by stable keys in SQL.

Before accepting a candidate, the environment stage calls `Store.validate_seed(seed)` in its finalizer. The store calls `materialize()` to check SQL constraints in a temporary database. It removes the database on success or failure. Constraint violations become `ValueError` feedback for the correction loop. Filesystem and database operational errors propagate. Keep this I/O out of `from_generated` and Pydantic validators.

The exported `tool_state` is the finalized seed; its live database is created when the environment starts. If all seed fields are appropriate model inputs, omit `generation_model` and use the seed directly; a second identity model adds no value. As soon as fields need derivation, introduce the explicit generation boundary rather than asking the model to fill them.

Use `McpServerDefinition.seed_finalizer_columns` to list the row columns that `from_generated` needs. The environment stage reads those columns even when no prompt references them. Each column name becomes a keyword argument, and its value comes from the current row.

To extend [Alien Greenhouse](tutorial.md#construct-and-persist-state) with a sampled starting tick, add an `initial_tick` input column and let the seed's `from_generated` method accept it as a keyword argument. Use that value to set the greenhouse clock.

```python
McpServerDefinition(
    server=GreenhouseServerWithInitialTick,
    generation_model=GreenhouseGeneration,
    runtime=WheelBuild(distribution="nemo-memory-datasets"),
    seed_finalizer_columns=("initial_tick",),
)
```

If a row has `initial_tick=3`, the environment stage passes that value and the validated model output to the seed finalizer.

```python
seed = GreenhouseSeedWithInitialTick.from_generated(generated, initial_tick=3)
```

### Generated refs and SQL IDs

Keep meaningful business identifiers (such as ticket numbers or SKUs) in your generation model, and leave opaque database UUIDs to `from_generated`. Use one primary key per stored object—don't store a redundant URI column if you can derive it when serializing a tool response.

- **Use temporary refs for cross-references:** Add `ref` on a generated entity and `<entity>_ref` / `<entity>_refs` on objects that link to it (nest owned content directly when no cross-reference is needed). Declare referenced collections before referencing fields so the model can reuse earlier labels in schema order, and add a `Field(description=...)` to each ref field stating a short label example (no UUIDs or URIs), its uniqueness scope, exact reuse, and any ordering or duplicate rules.
- **Resolve refs in two passes in `from_generated`:** First derive each entity's persistent ID and pass `(ref, row)` pairs to `index_by_ref(...)` (rejects duplicate labels); then pass relationship refs and that map to `resolve_refs(refs, rows_by_ref)` to populate foreign keys and association rows (see `GreenhouseSeed.from_generated` in [server.py](../src/nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py)). Both helpers live in `nemo_memory_datasets.tool_servers` and raise `ValueError` on invalid refs—never silently drop broken links. Keep ref maps local to finalization, and let SQL constraints handle duplicate identities or memberships instead of repeating those checks in Python.
- **Derive stable UUIDs:** Use `uuid5` with an explicit namespace and the business fields that uniquely identify an entity (backed by matching SQL uniqueness constraints) so renaming temporary labels or reordering inputs doesn't change IDs, and never recompute an ID when other attributes change. Use random UUIDs only when you capture and reuse them everywhere reproducibility matters.
- **Refer to objects by business attributes in tasks and raw SQL:** Because tasks are generated before state (and SQL checks afterward), select objects by stable business fields and let agents discover opaque IDs through tools; if a task must name an opaque ID, allocate it before task generation rather than rewriting text later. Note also that SQLModel stores UUID columns as 32 hex characters in SQLite while tool JSON uses hyphenated strings, so raw SQL should join on stored keys or filter by business attributes.

#### Example server

[Alien Greenhouse](../examples/alien-greenhouse/README.md) is a simplified tutorial domain used to teach the domain concepts in this guide and the [quickstart tutorial](tutorial.md). Read [server.py](../src/nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py) alongside this guide:

- `GreenhouseGeneration` asks for species, private light requirements, and named plants linked by temporary species references.
- `GreenhouseSeed.from_generated` resolves references and derives stable UUIDs. Plants start as seeds with no observation history.
- `GreenhouseStore` lists plants, changes light, advances the shared greenhouse clock, and reads observations. Growth and observation recording occur in the same transaction.
- `GreenhouseServer` exposes public operations while keeping the species requirements private.

Tool registration must be independent of runtime state. Register bound server methods; tool discovery uses an unavailable store and rejects access to it. The server delegates to store methods only when tools execute. Its [domain definition](../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py) connects the server, generation model, and runtime distribution. Server modules must not import domain or Data Designer configuration.

#### Check agent visibility

To make hidden environment rules discoverable without leaking them, your tools must expose enough operational information for the agent to identify records and observe treatment outcomes. Greenhouse tools expose plant names, species, current settings, and treatment outcomes without exposing the species light-requirement table, letting the agent discover rules through controlled comparisons rather than guessing from opaque IDs.

### Store and runtime ownership

Subclass `SqliteStateStore[YourSeed]` directly. `seed_model` is inferred from the type argument and inherited by ordinary subclasses; no repeated assignment is needed. Subclass `StatefulMcpServer[YourStore]` in turn: it infers `store_type` and types `self.store` as `YourStore`. Domains supply tables, a seed, and business operations. The shared store owns schema creation, row validation, insertion, sessions, and atomic publication. It does not need domain-specific setup or insertion hooks.

Our seed format requires one `list[Table]` field per table, including initially empty tables declared with `Field(default_factory=list)`. Keeping all tables in one domain metadata and requiring every foreign-key target in the seed are also project conventions; SQLModel itself does not require this seed layout. Use explicit foreign-key IDs, including compound constraints for relationships such as company eligibility. Foreign keys must target tables in the seed. `materialize(path, seed)` defers foreign keys, inserts all rows in one transaction, and checks them before publishing, permitting cyclic references. Invalid input leaves an existing destination untouched.

Constructing `YourSeed(...)` validates both its collections and their rows via the inherited `SqliteSeed` validator, which calls `Row.model_validate(...)`. A plain Pydantic `BaseModel` containing `list[Table]` validates the collection but SQLModel table rows skip Pydantic field constraints without that explicit call. Table construction and database insertion also skip those field checks. Build rows directly in `from_generated` and let the seed validate them; no intermediate `model_dump()` or per-row validation call is needed there.

Use `Row.model_validate(...)` for tool-created rows when field validation is required. SQL constraints still need to enforce invariants on every write, including updates of existing rows.

> **SQLite best practices:** Use `session()` for read-only queries and one `transaction()` per business action (let the context manager handle commit and rollback, calling `flush()` only when a later write needs pending values). Filter, join, sort, and limit in SQL with bound parameters, serialize tool responses before the session closes, and never retain ORM objects across tool calls. Keep seed rows flat with explicit foreign keys; if you use SQLModel `Relationship` attributes for runtime navigation, load them eagerly inside the session (`lazy="joined"` with `.unique()`, or `lazy="selectin"`).

`load(path)` opens an existing database and checks SQLite integrity and foreign keys. These are shared-store startup checks, not SQLModel requirements. Package the seed with matching server code; schema compatibility is the caller's responsibility.

`materialize()` uses the domain's SQLModel metadata and `create_all()` to create tables, constraints, and indexes. `schema_sql()` renders table definitions for prompts that generate SQL outcome checks, using SQLAlchemy's public `CreateTable` compiler. Those definitions expose columns, keys, and constraints to generation; they are not the database creation path.

Harbor copies the seed for each trial, keeps live state across steps, and collects committed SQLite backups for the separate verifier. Tools expose business actions; the harness owns database paths and snapshot operations.

Keep private user instructions out of tool records when the intended dependency requires them to be unavailable later. For reconstruction tasks, retain the operational evidence and inspect the easiest valid recovery route. Private backend rules can be stored without exposing them through agent tools. Seed prerequisites without already satisfying requested outcomes. Use SQL outcome predicates and `before` snapshot comparisons for preservation, rather than comparing entire database files.

### Reusable facts for SQL checks

When a domain stores state across multiple related tables, validating final tool state can require large, complex SQL queries. Encoding recurring joins and domain-specific edge cases into SQLite views gives the verifier generation pipeline simpler, distilled summaries of the database state, which improves consistency across generated grading queries.

Register described `SqliteView` objects in a store's `verifier_views` tuple to expose reusable domain facts to private checks. A view must describe a domain fact, not accept task requirements, expected answers, or reference actions as parameters. For example, `GreenhouseStore` identifies current blooms without deciding which plants a task requested:

```python
from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import GreenhouseSeed
from nemo_memory_datasets.tool_servers import SqliteStateStore, SqliteView


class GreenhouseStore(SqliteStateStore[GreenhouseSeed]):
    verifier_views = (
        SqliteView(
            name="blooming_plants",
            description="Current blooming plants with species names and damage. Includes damaged blooms; not growth history or task success.",
            query="""
                SELECT p.id AS plant_id, p.name, s.name AS species_name, p.damage
                FROM plants AS p JOIN species AS s ON s.id = p.species_id
                WHERE p.stage = 'bloom'
            """,
        ),
    )
```

Read the [complete store implementation](../src/nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py), or run the [model-free walkthrough](../examples/alien-greenhouse/README.md#try-the-tools-without-a-model) to inspect the view and evaluate a completion check.

A view name uses ASCII letters, digits, and underscores, starts with a letter or underscore, and cannot conflict with table names, other view names, or SQLite's reserved names. Descriptions and queries must be nonempty. `materialize()` creates all views before validating their references, so views can refer to one another in either declaration order. Invalid definitions fail before an existing database is replaced.

`schema_sql()` includes descriptions as SQL comments and `CREATE VIEW` definitions after the tables. `McpServerDefinition.verifier_schema` supplies them to check generation. Keep descriptions clear about current state, exclusions, and historical limits. Views read current records without separate updates; seeds and SQLite backups preserve their definitions. A check can query final state or `before.<view_name>`; references inside a before-state view resolve against that snapshot. The bounded, read-only evaluator applies to both.

Views are only visible during generation and task verification; agents cannot see how views are defined or query against them. Expose business tools for agent access instead, and let each task's SQL checks decide whether the facts returned by a view satisfy the user's request.

### Evidence before finishing

Exercise generation validation through finalization and materialization, then a real read and mutation on a reloaded store. Verify deterministic derived values, reference errors, and the domain's important transaction constraints. Check that `Server.list_tool_specs()` works without loading state. For a new server, also exercise its MCP transport and normal Harbor conversion. Shared tests already cover generic rollback, concurrency, schema isolation, and WAL snapshots; domain tests should focus on business behavior. Inspect the actual generation JSON schema to ensure every requested field belongs to the generator.

See the [alien-greenhouse integration tests](../tests/integration/test_alien_greenhouse_example.py) for a worked example (`uv run --frozen pytest tests/integration/test_alien_greenhouse_example.py` after [installing development dependencies](development.md#run-tests)), and review generated candidates separately using the [candidate review checklist](methodology.md#review-candidates-before-benchmarking).

## Troubleshooting

Start with the CLI error and the path it reports. Keep the complete run directory while investigating; deleting it removes intermediate results and evidence.

| Symptom | Check | Next action |
| --- | --- | --- |
| Unknown custom domain | Importability of the registry package | Install the package in the active environment and pass `--domain-module package.registry:DOMAIN_REGISTRY`. |
| Tool discovery fails with an unavailable store error | `register_tools()` and server initialization | Register bound server methods without accessing `self.store` during discovery; delegate to the store only inside tool calls. |
| Seed validation fails with `ValueError` on references | `index_by_ref` / `resolve_refs` calls and `Field(description=...)` | Ensure referenced collections appear before referencing collections in the generation model and describe exact ref reuse in field descriptions. |
| Seed column collides with `input_columns` | Domain `input_columns` vs. seed file keys | Remove seed-backed fields from `input_columns` and reference them directly in `scenario_prompt` (see [seed inputs](generation.md#seed-inputs)). |
