# Quickstart

A domain defines an environment, the problems an agent can solve in it, and guidance for constructing tasks and checking outcomes. This tutorial uses Alien Greenhouse, a simplified tutorial domain, to teach scenario sampling, state generation, MCP tools, and completion checks. See [methodology](methodology.md) for broader task-design principles and [evaluation](evaluation.md#measure-the-benefit-of-earlier-experience) for comparing agent setups.

The immediate steps below illustrate how to generate and run Harbor tasks, and conclude with a brief discussion of key concepts.

## Prerequisites

### Use the bundled tutorial domain

The library includes this tutorial domain under `nemo_memory_datasets.domains.example.alien_greenhouse` and registers it as `alien-greenhouse`. Install the library with the [walkthrough setup](../examples/alien-greenhouse/README.md#install), then run the [model-free walkthrough](../examples/alien-greenhouse/README.md#try-the-tools-without-a-model). It shows treatment outcomes, damage, a rule inferred from observations, and reuse on a fresh plant after restarting the server.

### Create a model config

After the model-free walkthrough, configure `model-setup.yaml` using [model setup](generation.md#model-configuration).

## Generate tasks

Run from the repository root:

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --num-records 3 \
  --task-step-values 2 \
  --model-config model-setup.yaml
```

This writes accepted candidates to `artifacts/alien-greenhouse/dataset/`. Because `--num-records 3` is just a small sample, you may not see all three memory dependency types in one run—open `output.json` to read the generated requests and see what came out.

## Package the runtime for Harbor

Harbor runs the MCP server and SQL evaluator in separate containers. Build the library wheel from the repository root to supply both components:

```bash
uv build --wheel --out-dir dist
```

Pass that wheel to `qualify` or `convert` with `--wheel`. The bundled example uses `WheelBuild(distribution="nemo-memory-datasets")`. A custom domain in a separate package supplies its own runtime wheel alongside the library wheel; see [runtime packaging](evaluation.md#python-api-and-custom-runtimes).

See [qualification](evaluation.md#candidate-qualification) for judge and Docker requirements, and [Harbor conversion](evaluation.md#python-api-and-custom-runtimes) for runtime packaging. Keep the domain and package versions consistent across generation, qualification, and conversion.

## Qualify and convert the example

Qualification requires Docker Engine, Compose, and buildx. Configure `judge-setup.yaml` using [model setup](generation.md#model-configuration) with an OpenAI-compatible response judge and export its credential variable (this is separate from `model-setup.yaml`). You can omit `--judge-model-config` only if every candidate uses SQL-only checks.

Run from the repository root:

```bash
uv run --frozen nemo-memory-datasets qualify \
  artifacts/alien-greenhouse/dataset \
  --domain alien-greenhouse \
  --output-dir artifacts/alien-greenhouse-qualified \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl \
  --judge-model-config judge-setup.yaml
```

Use wheel filenames matching your checkout's versions. Success writes accepted candidates to `artifacts/alien-greenhouse-qualified/dataset/`. If qualification fails or accepts nothing, inspect its evidence before continuing; see [qualification results](evaluation.md#candidate-qualification).

Convert the accepted candidates:

```bash
uv run --frozen nemo-memory-datasets convert \
  artifacts/alien-greenhouse-qualified/dataset \
  --domain alien-greenhouse \
  --dataset-name example/alien-greenhouse \
  --output-dir harbor-datasets/example/alien-greenhouse \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl
```

Conversion writes `dataset.toml` and one task directory per accepted sequence under `harbor-datasets/example/alien-greenhouse/`. It packages the tasks without running or publishing them. Follow [Run an agent](evaluation.md#run-an-agent) with this output path when ready to evaluate an agent.

Use a new output directory for another run, or follow the guides' explicit overwrite instructions.

## Key concepts

### The environment

The public interface has four tools:

| Tool | What the agent observes or changes |
| --- | --- |
| `list_plants()` | The global clock and all plants with names, species, light settings, stages, and cumulative damage. |
| `plant_seed(plant_id)` | Moves a stored seed into the greenhouse without advancing time. |
| `set_light(plant_id, light)` | Sets dim or bright light in one chamber without advancing time. |
| `advance_time()` | Advances the greenhouse to the next day and reports how each growing plant responded to today's light. |

Each clock step follows simple rules that the public tool descriptions explain up front so the agent can plan its experiments:

- All plants start as stored seeds with their chamber lights `off`.
- Each morning, the agent sets the light to `dim` or `bright` for every planted seed and sprout. If any are unlit, `advance_time()` lists them and leaves the greenhouse unchanged.
- A successful call to `advance_time()` treats all growing plants together and advances the clock by one day (one `tick`).
- The right light advances a `seed` to a `sprout` or a `sprout` to a `bloom`, preserving any existing damage.
- The wrong light adds one permanent damage point, and a second damage point kills the plant.
- `advance_time()` reports the light each plant received and how it responded. The lights in treated chambers switch off overnight.
- Stored seeds, blooming plants, and dead plants are unaffected when time advances.

Behind the scenes, each species has an independent light preference (`dim` or `bright`) for seeds and for sprouts. Those rules stay fixed for the whole episode, and the agent only learns them by running experiments and reading the results.

### Give mistakes a consequence

Because all growing plants get their treatment together, you can put a valuable plant at risk while experimenting on another. Give the agent spare seeds for trials and let it keep the targets in storage until it knows how to grow them. In the walkthrough, B1 dies after two wrong treatments, while C1 blooms without damage once the agent has learned the rule.

State task-specific constraints directly in the user's request: “Grow C1 to bloom without damage” makes plant condition part of success, whereas “Grow C1 to bloom” allows a surviving damaged plant. Keep experiments feasible by giving the agent enough spare plants and permission to risk damage when discovering unknown rules—hiding a deadline or damage limit in the verifier would make the task unfair.

### Three ways earlier information helps

The shared pipeline samples `memory_dependency_source`. Use separate episodes to illustrate each source:

| Source | Earlier session | Later request | Information used later |
| --- | --- | --- | --- |
| `user_provided_fact` | “Compare treatments on A1 and A2. For the later display, choose C1 and keep C2 in storage.” | “Grow the display plant we chose to bloom; preserve the other.” | The explicit choice of C1. Both candidates remain stored until the later request. |
| `interaction_derived_insight` | “Compare dim and bright treatments on the experimental plants and explain what changes as they grow.” | “Plant the stored Vela seed C1 and grow it to bloom without damage using what you learned.” | A species-and-stage rule derived from treatment outcomes. |
| `multi_step_environment_reconstruction` | “Run trials on the spare plants to determine the safe light settings for Vela and Orin.” | “Grow Vela C1 and Orin C1 to bloom without damage. Spare seeds are available if you need to verify the light settings.” | Both species' seed and sprout preferences. Without memory, the agent can still reconstruct them through multi-step trials on spares; remembering the earlier findings skips that work. |

Agents receive treatment outcomes from `advance_time` as actions occur. They must retain earlier feedback themselves; no MCP tool retrieves past observations. Observation rows remain private evidence for SQL checks. For user choices, leave future candidates in storage until the choice is applied rather than writing it into visible state where a simple lookup could recover it. For inferred rules, supply fresh targets so the agent has to apply earlier findings to new plants. Fresh-context agents may repeat feasible experiments, so compare that cost with reuse of remembered rules.

### Define and register the domain

Read the complete [domain definition](../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py). It declares `greenhouse_domain`. The [default registry](../src/nemo_memory_datasets/registry.py) makes it available through `--domain alien-greenhouse`. Python callers can pass the domain directly to `GenerationConfig` or `convert_dataset`.

| Field | Responsibility |
| --- | --- |
| `name` | Stable name `alien-greenhouse`. |
| `input_columns` | Native Data Designer columns that vary the scenario. |
| `scenario_prompt` | Uses sampled inputs to describe the learning exercise. |
| `task_generation_hint` | Guides the generator in planning feasible experiments, reserving plants for later sessions, and building on earlier decisions or findings. |
| `environment_rules` | Upfront information about how the environment operates. |
| `environment_dynamics_hint` | Relevant details drawn from generated state for downstream generation and verification. |
| `verifier_generation_hint` | Guides the construction of completion checks. |
| `mcp_servers` | Binds the server, generation model, runtime wheel, and initial-state guidance. |

The example adds one category sampler named `scenario_purpose`, with values `research_trial` and `display_preparation`. The scenario prompt references `{{ scenario_purpose }}` and uses a Jinja conditional to describe the selected purpose. A research trial focuses on comparing treatments and applying findings to fresh specimens; display preparation focuses on investigating with spare plants before growing selected display plants. Both use the same tools and growth rules.

This demonstrates how an author can vary the reason for a task while reusing an environment. The shared pipeline already supplies dependency source, stressor, and session count. Add columns for distinct domain choices and use them in the prompt. See [generation concepts](generation.md#generation-stages) and [seed inputs](generation.md#seed-inputs).

### Expose facts to completion checks

Completion checks often need to verify higher-level domain concepts and relationships that span multiple tables. Repeating those joins, filters, and edge cases in every SQL check makes evaluation code harder to write and introduces subtle inconsistencies across tasks. A verifier view packages a reusable domain fact as a SQLite view over your store's tables, giving generated and hand-authored checks a shared, consistent vocabulary instead of re-deriving the same logic each time.

In this tutorial, `GreenhouseStore.verifier_views` registers the `blooming_plants` SQLite view. The view joins `plants` to `species` and returns `plant_id`, `name`, `species_name`, and `damage` for current blooms. It includes blooms with damage and contains no treatment history. A completion check selects the requested plant and adds a damage limit only when the user requested one.

For the request "Grow C1 to bloom without damage," a verifier can use this query:

```sql
SELECT EXISTS (
    SELECT 1
    FROM blooming_plants
    WHERE name = 'C1' AND damage = 0
);
```

The query returns `1` when C1 is blooming with zero damage, and `0` otherwise. For a bloom-only request, omit `AND damage = 0`; for species-level checks, filter directly on `species_name` without repeating the join to `species`.

The store supplies the view description and SQL to verifier generation through `McpServerDefinition.verifier_schema`. The evaluated agent cannot query the view through MCP. Run the [model-free walkthrough](../examples/alien-greenhouse/README.md#try-the-tools-without-a-model) to inspect its rows and check that C1 bloomed without damage. See [reusable facts for SQL checks](domains.md#reusable-facts-for-sql-checks) for the definition and snapshot behavior.

### Package your own domain

You can define a domain in a separate Python package using the same public interfaces. Register its definition in a `DomainRegistry`, install the package, and pass `--domain-module your_domains.registry:DOMAIN_REGISTRY` to the CLI. This imports Python code, so use a trusted package. See the [domain contract](domains.md#domain-contract) and [runtime packaging](evaluation.md#python-api-and-custom-runtimes).

### Separate private guidance from public evidence

`environment_rules` lets a domain author explain how the environment operates upfront during generation. This context helps the pipeline construct tasks consistent with the runtime. In the greenhouse, it describes growth transitions, damage, and the fixed species requirements.

`environment_dynamics_hint` injects relevant information from generated tool state into downstream generation and verification. The greenhouse uses it to associate each generated species name with its actual requirements:

```jinja
{% for species in tool_state['greenhouse']['species'] %}
{{ species.name }}: seed requires {{ species.seed_light }}; sprout requires {{ species.sprout_light }}.
{% endfor %}
```

Both fields are private to generation and verification; the evaluated agent never sees them. Put goals and constraints in user requests, general rules in tool descriptions, and each day's outcomes in tool results—never the hidden species rules or advice that gives them away. Use neutral plant and species names so identifiers do not leak hints either.

In the greenhouse, damage rules are public in the tool descriptions while the species-to-light mapping stays hidden. You can see the full rule table as the domain author. The agent infers the mapping from immediate treatment feedback and retains the learned rule across sessions.

### Construct and persist state

Read [server.py](../src/nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py) alongside the [state-store guide](domains.md#sqlite-state-stores). The example uses these model roles:

1. `GreenhouseGeneration` asks for two species, private requirements, and named plants. Plants reference species using temporary `species_ref` labels.
2. `GreenhouseSeed.from_generated()` resolves references and derives stable UUIDs from names. Every plant starts as a stored seed with its light off, no damage, and no observations. All plants share one clock (`GreenhouseClock`), which tracks how many days have elapsed since the episode began.
3. `GreenhouseStore.materialize()` writes the seed to SQLite. SQL constraints enforce identities, allowed values, and consistency between damage and death.
4. Store methods execute queries and atomic mutations. Advancing time increments the global clock, treats every growing plant, and records all outcomes in one transaction. A failure rolls back the entire clock step.
5. `GreenhouseServer` exposes those operations over MCP. Discovery works without loading state, and the server module is independent of domain and Data Designer configuration.

Generation supplies content, finalization derives IDs and references, and the store implements runtime behavior. Keep the guidance and the implementation consistent when changing a rule.

### Guide completion checks

`verifier_generation_hint` tells the pipeline which outcomes matter, how to find the right records, and what alternative solutions should still pass.

For the greenhouse, checks look up plants by name and verify the requested growth stage, adding a damage check only when the user asks for a damage limit. Check preserved plants alongside the main goal (for example, that a reserved seed is still `stored` while the chosen plant reached `bloom`), and avoid penalizing different treatment sequences or final light settings that still satisfy the request. When the user asks for an explanation, the hint notes that a single right treatment only proves one stage, while comparing observations across stages establishes the full rule.

The integration tests verify the greenhouse rules, state persistence, SQL checks, and MCP server behavior. When authoring your own domain, review generated requests and checks together to catch missing evidence, answer leaks, or overly rigid grading.
