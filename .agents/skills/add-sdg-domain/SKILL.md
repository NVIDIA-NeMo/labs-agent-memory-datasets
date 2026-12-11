---
name: add-sdg-domain
description: Add or refine a nemo-memory-datasets domain, including scenario samplers, the scenario prompt, and runtime MCP tools.
---

# Add SDG Domain

Add a domain by defining the columns and prompt used to generate realistic
scenario descriptions. Scenario generation is the flexible boundary: a domain
chooses its Data Designer columns and how they become scenario context. The
downstream task and initial-state stages have a shared structure, with optional
domain-specific generation hints for additional instructions.

Use the target project's Python environment with `nemo-memory-datasets` and
Data Designer installed.

Before designing state and tools, read "Designing domains" and "Benefit, recoverability, and evidence" in [Design meaningful memory tasks](../../../docs/methodology.md). They define what a domain must support for memory tasks to be meaningful.

## Domain Contract

A domain owns:

- Native Data Designer column configs that define useful axes of variation.
- A Jinja prompt that uses its generated columns and documented seed fields.
- A direct `DomainDefinition` under a stable kebab-case name.
- An optional task-generation hint that augments the task blueprint and
  task-step prompts.
- An optional `verifier_generation_hint` for completion checks. Put scoring
  rules, verifier schema details, and SQL examples in this field. Keep business
  outcomes, tool limits, and request instructions in `task_generation_hint`.
- MCP server definitions exposing the domain environment, with optional
  server-specific initial-state generation guidance.

Create an importable package, such as `your_domains`, with
`domains/<slug>/domain.py` and adjacent runtime tools. Use the public
`DomainDefinition` contract below.

## Shared Pipeline Context

The pipeline adds these shared columns before the domain's own
`input_columns`:

- `input_id`
- `stressor_template`
- `memory_dependency_source`
- `n_task_steps`

Do not redeclare them. They can be referenced in the domain `scenario_prompt`.
The shared blueprint prompt interprets the stressor automatically, and the
shared scenario wrapper already includes the dependency source's value and
meaning. The global execution model and scenario-level output contract also
wrap the domain prompt automatically. Registered MCP tool definitions are
supplied to downstream generation and quality gates.

## Minimal Structure

Start with the complete server example in
[Native SQLite state stores](references/state-stores.md), saved as
`your_domains/domains/example/tool_servers/server.py`. Bind that server in the
domain definition:

```python
import data_designer.config as dd

from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.tool_servers import McpServerDefinition, WheelBuild
from your_domains.domains.example.tool_servers.server import LibraryGeneration, LibraryServer

NAME = "example-domain"

_input_columns = (
    dd.SamplerColumnConfig(
        name="scenario_kind",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(values=["alpha", "beta"]),
    ),
)

SCENARIO_PROMPT = """\
## Domain: Example

Describe a realistic **{{ scenario_kind }}** goal, how it evolves conceptually
across sessions, and the kind of facts or decisions later work must remember.
"""


example_domain = DomainDefinition(
    name=NAME,
    input_columns=_input_columns,
    scenario_prompt=SCENARIO_PROMPT,
    task_generation_hint=(
        "Make later tasks depend on facts established by earlier tasks."
    ),
    mcp_servers=(
        McpServerDefinition(
            server=LibraryServer,
            generation_model=LibraryGeneration,
            runtime=WheelBuild(distribution="your-domains"),
        ),
    ),
)
```

Save the definition in `your_domains/domains/example/domain.py` and register
it in `your_domains/registry.py`:

```python
from nemo_memory_datasets.domains import DomainRegistry
from your_domains.domains.example.domain import example_domain

DOMAIN_REGISTRY = DomainRegistry()
DOMAIN_REGISTRY.register(example_domain)
```

Install your package in the target environment and reference its registry with
`--domain-module your_domains.registry:DOMAIN_REGISTRY`. Python callers may pass
the domain object directly to `GenerationConfig`.

If the prompt uses seed data, document the normalized fields it expects. Python
callers may provide any native Data Designer `SeedSourceT`; the CLI accepts CSV,
Parquet, JSON, and JSONL through `dd.LocalFileSeedSource`. Keep raw-format
parsing and domain-specific normalization outside datagen. An in-memory
`dd.DataFrameSeedSource` is useful within Python, but it cannot be serialized to
Data Designer YAML or JSON configs; prefer normalized Parquet or JSONL for a
portable handoff.

## Scenario Design

- Give each sampler one clear axis of variation.
- Use concrete values and enough choices to produce meaningful diversity.
- Use every Jinja variable in the prompt.
- Describe a scenario, not exact task instructions.
- Make the memory dependency explicit: later work should be harder without
  facts, decisions, or techniques established earlier.
- Prefer information supplied by an earlier user but absent from authoritative
  tool state, or insights that require substantial multi-step investigation to
  reconstruct.
- Keep domain guidance broad enough to support the pipeline's varied dependency
  sources.
- Do not use current resource contents, membership, status, or configuration as
  memory dependencies when a later agent can recover them with a straightforward
  tool lookup.
- Leave concrete names, identifiers, paths, state, user messages, and expected
  actions to the downstream blueprint, task, and environment stages.

To inspect available Data Designer column types and sampler parameter classes,
run:

```bash
uv run data-designer agent types
```

## Runtime Tools

Every domain exposes its environment through MCP tools. When adding or
refactoring the server, read
[Native SQLite state stores](references/state-stores.md). For generated
relationships, use short `ref` labels with `<entity>_ref` / `<entity>_refs` links,
then resolve them into persistent IDs and foreign keys in `Seed.from_generated()`.
See [Generated refs and SQL IDs](references/state-stores.md#generated-refs-and-sql-ids)
for the model fields, validation rules, and complete example. The reference also
covers the shared store lifecycle and verification.

Put domain-specific servers in `domains/<slug>/tool_servers/`; put servers shared
by domains in the package's top-level `tool_servers/` namespace. Bind the server
and its deployment through `McpServerDefinition` on `DomainDefinition.mcp_servers`.
Task generation discovers tool specifications without loading runtime state.
After seed finalization, verifier generation receives the finalized `tool_state`
payload and verifier schemas; temporary generation refs have already become the
stored relational IDs. Pass the same domain to generation, qualification, and
Harbor conversion.
Supply the `nemo-memory-datasets` wheel with `--wheel` for SQL verification,
alongside any domain runtime wheels. The verifier installs this dependency and
imports the shared SQL evaluator.

## Verification

Run these in the target project's environment, substituting its registry module
and source/test paths:

```bash
nemo-memory-datasets list-domains \
  --domain-module your_domains.registry:DOMAIN_REGISTRY
python -m pytest tests -q
ruff check src/your_domains tests
```

Confirm that the domain appears, every prompt variable has a corresponding
column or seed field, and runtime tools pass the checks in the bundled
state-store reference.

When validating generated candidates for the domain, run standalone `qualify`
on a small generated dataset directory before conversion. Build the domain
runtime wheel and the `nemo-memory-datasets` verifier wheel, then run:

```bash
nemo-memory-datasets qualify <candidate-dataset-directory> \
  --domain-module your_domains.registry:DOMAIN_REGISTRY \
  --domain <domain> \
  --output-dir <qualification-output> \
  --wheel <nemo-memory-datasets-wheel>.whl \
  --wheel <your-domains-wheel>.whl
```

This requires Docker and Docker Compose. For response checks, add
`--judge-model-config <judge-setup.yaml>` using an OpenAI-compatible provider;
SQL-only checks need no judge setup. Qualification replays each oracle in order,
requiring outcomes to change from false to true and invariants to hold at each
step's start and end. Memory probes do not affect acceptance. Inspect rejected
rows and private evidence in the separate output directory, then convert its
`dataset/` directory to package accepted candidates. If no rows pass, qualification
fails; inspect the evidence and stop before conversion. Qualification checks the
generated assertions; review their coverage and memory dependency separately.
