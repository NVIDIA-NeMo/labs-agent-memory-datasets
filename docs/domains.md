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

For a domain with a simulated calendar, sample the initial business date as a domain input, reference it in your scenario prompt and initial-state guidance, use the same value to initialize the calendar during [seed finalization](#generation-and-deterministic-finalization), and specify which tool actions advance the date.

Keep hidden rules, exceptions, and answer hints out of public requests (legitimate user choices belong in the step that introduces them). Because the automated disclosure gate catches many leaks but not all of them, inspect generated prompts, tool outputs, and error messages yourself.

The workflow runs sequentially as `scenario -> blueprint -> task -> environment -> verifier`, so initial-state generation sees the finished task. Template inputs depend on when each guidance field runs:

- **`environment_rules`** runs from `blueprint` onward: `blueprint`, `task`, `environment`, and `verifier`. It can reference sampled inputs and `scenario_description`. It cannot reference `blueprint`, `dataset_task`, `tool_state`, or `verifier`, because those columns do not exist when the field first runs.
- **`environment_dynamics_hint`** runs only in `verifier`, after the `environment` stage creates `tool_state`. Use Jinja templates here to include generated state in completion checks and reference planning.

Regenerate downstream stages whenever you change state or guidance, and confirm that the agent can infer every private rule from public tool calls.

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

Define a `<Domain>Model(SQLModel)` schema base with its own `metadata = MetaData()` and shared validation settings. All tables in your domain inherit this base, so separately imported domains can safely reuse table names. When generation models, tables, or tool results share fields, inherit from shared non-table base classes rather than subclassing a mapped table. Only add model roles that serve a distinct purpose.

Use Pydantic `Field` for content and collection validation and SQLModel `Field as ColumnField` for database columns (storing a `Literal` as text with `ColumnField(sa_type=String)` plus a SQL `CheckConstraint` for allowed values). Pydantic validates input fields, while SQL constraints enforce database invariants during seed validation and runtime writes.

### Generation and deterministic finalization

The environment stage validates model output with your registered `generation_model`; whenever that differs from the store's seed model, it calls the seed model's `from_generated(generated)` method to build the seed:

- Ask Data Designer for semantic content, memberships, and temporary reference labels when objects must refer to one another. Preserve meaningful business identifiers already named in the task; derive opaque database IDs.
- Never put derived UUIDs, URIs, relationship rows, positions, hashes, storage paths, or runtime timestamps in the generation schema. Construct them deterministically in `from_generated`; use supplied task context instead of the wall clock.
- Keep the transition pure: normalize values, resolve references, and build rows without mutating the input or performing the agent's task.
- Reject ambiguous IDs, unknown references, and conflicting choices with an actionable `ValueError`. The existing correction loop retries the candidate. Do not silently invent or discard semantic choices to make a seed valid.
- Persist ordering only when it has domain meaning. Derive playlist positions by enumerating ordered members; sort unordered results by stable keys in SQL.

Before accepting a candidate, the environment stage's finalizer calls `Store.validate_seed(seed)`, which runs `materialize()` against a temporary SQLite database (removed on success or failure) to check SQL constraints. Constraint violations turn into `ValueError` feedback for the correction loop while filesystem and database errors propagate—keep this I/O out of `from_generated` and Pydantic validators.

The exported `tool_state` is the finalized seed, and its live database is created when the environment starts. If all seed fields are already suitable model inputs, omit `generation_model` and use the seed directly; add a separate generation model as soon as any fields need deterministic derivation.

When `from_generated` needs extra row columns, list them in `McpServerDefinition.seed_finalizer_columns` so the environment stage passes each column name and row value as a keyword argument even if no prompt references it.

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

Keep tool registration independent of runtime state: register bound server methods and delegate to `self.store` only when tools execute. Tool discovery runs against an unavailable store that rejects access. Connect the server, generation model, and runtime distribution in your [domain definition](../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py). Keep server modules free of domain or Data Designer imports to avoid circular dependencies and keep evaluation runtimes independent of generation-only code.

#### Check agent visibility

To make hidden environment rules discoverable without leaking them, your tools must expose enough operational information for the agent to identify records and observe treatment outcomes. Greenhouse tools expose plant names, species, current settings, and treatment outcomes without exposing the species light-requirement table, letting the agent discover rules through controlled comparisons rather than guessing from opaque IDs.

### Store and runtime ownership

Subclass `SqliteStateStore[YourSeed]` directly and `StatefulMcpServer[YourStore]` in turn—both infer `seed_model` and `store_type` from the type argument (and type `self.store` as `YourStore`) with no repeated boilerplate. Your domain supplies the tables, seed model, and business operations, while the shared store handles schema creation, row validation, insertion, sessions, and atomic publication without needing custom setup hooks.

Each seed follows two project conventions beyond plain SQLModel. Declare one `list[Table]` field per table, with all tables sharing the domain metadata; use `Field(default_factory=list)` for initially empty tables. Keep every foreign-key target inside the seed, using explicit foreign-key IDs and compound constraints where needed. `materialize(path, seed)` builds the database in a temporary file and inserts all rows in one transaction with deferred foreign keys. Table order does not matter, and cyclic foreign-key references work as long as every target row exists in the seed. The store moves the file into place at `path` only after all constraints pass, leaving any existing database untouched on invalid input.

Constructing `YourSeed(...)` validates both its collections and every row via the inherited `SqliteSeed` validator, which runs `Row.model_validate(...)`—something plain `BaseModel` containers, table constructors, and database inserts skip on SQLModel table rows. Build rows directly in `from_generated` and let the seed validate them without redundant `model_dump()` or per-row validation calls; call `Row.model_validate(...)` explicitly only for tool-created rows that need Pydantic field checks, and rely on SQL constraints to enforce invariants on every write and update.

<Note>

**SQLite best practices:** Use `session()` for read-only queries and one `transaction()` per business action (let the context manager handle commit and rollback, calling `flush()` only when a later write needs pending values). Filter, join, sort, and limit in SQL with bound parameters, serialize tool responses before the session closes, and never retain ORM objects across tool calls. Keep seed rows flat with explicit foreign keys; if you use SQLModel `Relationship` attributes for runtime navigation, load them eagerly inside the session (`lazy="joined"` with `.unique()`, or `lazy="selectin"`).

</Note>

`load(path)` opens an existing database and runs shared-store integrity and foreign-key checks at startup—package seeds with matching server code, since schema compatibility is your responsibility. `materialize()` creates tables, constraints, and indexes via SQLModel metadata (`create_all()`), whereas `schema_sql()` uses SQLAlchemy's `CreateTable` compiler solely to render columns, keys, and constraints into SQL-check generation prompts.

Harbor copies the seed for each trial, preserves live state across steps, and collects committed SQLite backups for the separate verifier, so your tools only expose business actions while the harness owns database paths and snapshots. When designing what goes into tool state:

- Keep private user instructions out of tool records when the dependency relies on them being unavailable later.
- Keep normal operational evidence intact for reconstruction tasks, and check the easiest valid recovery route.
- Store private backend rules in tables that agent tools don't expose.
- Seed prerequisites without already satisfying the requested outcomes, and prefer SQL outcome predicates and `before` snapshot comparisons over whole-database equality.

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

View names must start with an ASCII letter or underscore, contain only ASCII letters, digits, and underscores, and avoid conflicts with table names, other views, or reserved SQLite names; both descriptions and queries must be nonempty. Because `materialize()` creates all views before validating their references, views can reference each other in any declaration order, and invalid definitions fail before replacing an existing database.

`schema_sql()` appends view descriptions as SQL comments alongside `CREATE VIEW` definitions, which `McpServerDefinition.verifier_schema` passes to check generation—keep descriptions explicit about current state, exclusions, and missing history. Because views read live records and are preserved in seeds and SQLite backups, checks can query either final state or `before.<view_name>` (where references resolve against the earlier snapshot) through the same read-only evaluator.

Views are only visible during generation and task verification; agents cannot see how views are defined or query against them. Expose business tools for agent access instead, and let each task's SQL checks decide whether the facts returned by a view satisfy the user's request.

### Evidence before finishing

Before wrapping up a new or updated domain, focus your tests on domain business behavior (shared tests already cover generic rollback, concurrency, schema isolation, and WAL snapshots):

- **Seed lifecycle:** Exercise generation validation through `from_generated` and `materialize()`, then run real reads and mutations against a reloaded store.
- **Invariants and errors:** Verify deterministic derived values, invalid reference errors, and key transaction constraints.
- **Server boundaries:** Confirm `Server.list_tool_specs()` works without loading state, inspect the generated JSON schema so every requested field belongs to the generator, and—for a new server—test its MCP transport and Harbor conversion.

See the [alien-greenhouse integration tests](../tests/integration/test_alien_greenhouse_example.py) for a worked example (`uv run --frozen pytest tests/integration/test_alien_greenhouse_example.py` after [installing development dependencies](development.md#run-tests)), and review generated candidates separately using the [candidate review checklist](methodology.md#review-candidates-before-benchmarking).

## Troubleshooting

Start with the CLI error and the path it reports. Keep the complete run directory while investigating; deleting it removes intermediate results and evidence.

| Symptom | Check | Next action |
| --- | --- | --- |
| Unknown custom domain | Importability of the registry package | Install the package in the active environment and pass `--domain-module package.registry:DOMAIN_REGISTRY`. |
| Tool discovery fails with an unavailable store error | `register_tools()` and server initialization | Register bound server methods without accessing `self.store` during discovery; delegate to the store only inside tool calls. |
| Seed validation fails with `ValueError` on references | `index_by_ref` / `resolve_refs` calls and `Field(description=...)` | Ensure referenced collections appear before referencing collections in the generation model and describe exact ref reuse in field descriptions. |
| Seed column collides with `input_columns` | Domain `input_columns` vs. seed file keys | Remove seed-backed fields from `input_columns` and reference them directly in `scenario_prompt` (see [seed inputs](generation.md#seed-inputs)). |
