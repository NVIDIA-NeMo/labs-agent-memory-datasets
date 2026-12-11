# Generate datasets

Install the package, configure a model endpoint, and generate candidate task sequences. Generation creates candidates without executing their proposed solutions; use [evaluation](evaluation.md) to qualify them and benchmark an agent.

- [First dataset](#first-dataset)
- [Model configuration](#model-configuration)
- [Dataset generation](#dataset-generation)
- [Dataset and pipeline concepts](#dataset-and-pipeline-concepts)
- [Troubleshooting](#troubleshooting)

## First dataset

Run these commands from the source repository root to generate up to three candidate task sequences and inspect their user requests.

### Install

You need Git, Python `>=3.12,<3.14` (as declared in [`pyproject.toml`](../pyproject.toml)), [uv](https://docs.astral.sh/uv/getting-started/installation/), and network access to your model endpoint. Docker is only needed later for qualification and Harbor runs.

```bash
git clone https://github.com/NVIDIA-NeMo/labs-agent-memory-datasets.git
cd labs-agent-memory-datasets
uv sync --frozen
uv run --frozen nemo-memory-datasets list-domains
```

`list-domains` prints `alien-greenhouse` and `inbound-supply-coordination`. This walkthrough uses the bundled tutorial domain, `alien-greenhouse`, to teach generation and inspection.

### Configure the model

Create `model-setup.yaml` in the repository root:

```yaml
provider:
  name: custom-endpoint
  endpoint: https://provider.example.com/v1
  provider_type: openai
  api_key: MODEL_API_KEY

model:
  alias: generation
  model: provider/model-name
  provider: custom-endpoint
  inference_parameters:
    temperature: 0.5
    max_tokens: 4096
    timeout: 120
```

Replace `provider.endpoint` and `model.model` with your provider's endpoint URL and model ID, and keep `model.provider` matching `provider.name`. Export your API key in the same shell:

```bash
export MODEL_API_KEY="your-api-key"
```

`provider.api_key` names the environment variable rather than holding the secret itself—never put raw keys in YAML or commit credential files. Omit `api_key` if your endpoint doesn't require authentication. See [model configuration](#model-configuration) for `.env` support, field details, and separate judge models.

Because generation runs several stages and can retry rejected candidates, even a small `--num-records` run makes multiple model calls. If longer verifier outputs hit the 4096-token limit, see [truncation recovery](#recover-from-truncated-verifier-output).

### Generate candidates

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --name first-run \
  --num-records 3 \
  --model-config model-setup.yaml
```

The CLI prints the accepted count and output paths; the count can be lower than three (including zero) if generation failures or quality gates filter candidates out.

```text
artifacts/first-run/
├── dataset/
│   └── output.json
├── stage-*/
├── workflow-metadata.json
└── metrics.json
```

`dataset/` holds the final output, while `stage-*` directories hold intermediate artifacts—keep the full run directory if you want to inspect rejected candidates or resume from an earlier stage. Generation stays local apart from model requests to your configured endpoint; see [logging and data flow](#logging-and-data-flow) for details.

### Inspect the requests

Open `artifacts/first-run/dataset/output.json` to inspect the accepted task sequences. Each row contains a `dataset_task` with a `title` and ordered `steps`, where each step's `workload.user_turns[0]` holds the agent-visible user request; later requests should rely on earlier facts or instructions without repeating them. If the array is empty, inspect the generation log, `metrics.json`, and `stage-*/filter/` reports to see where candidates were dropped.

Each row also includes `tool_state` and a hidden `verifier`—never pass the raw row to an evaluated agent, since Harbor conversion separates user prompts from private state and checks (see [exported fields](#exported-fields)).

### Next steps

- [Review candidates](methodology.md#review-candidates-before-benchmarking) to check that the generated tasks actually depend on memory before spending Docker time qualifying them.
- [Qualify candidates](evaluation.md#candidate-qualification) to run their proposed solutions in Harbor (requires Docker and, for response checks, a judge endpoint).
- [Convert the accepted output](evaluation.md#harbor-conversion-and-execution) to package tasks for Harbor and run your own agent.
- [Use the Python API, seed data, or saved stages](#dataset-generation) for larger or repeated runs.
- [Troubleshoot](#troubleshooting) if setup fails, generation returns no candidates, or a repeated command does no work.

## Model configuration

Use the [quickstart model configuration](#configure-the-model) to create `model-setup.yaml` and export its credential variable. The provider and model fields map to Data Designer's [ModelProvider](https://docs.nvidia.com/nemo/datadesigner/concepts/models/model-providers) and [ModelConfig](https://docs.nvidia.com/nemo/datadesigner/concepts/models/model-configs).

| Field | Meaning |
| --- | --- |
| `provider.name` | A local name for this provider definition. |
| `provider.endpoint` | The model service's base URL. |
| `provider.provider_type` | The provider integration; the quickstart uses `openai` for an OpenAI-compatible service. |
| `provider.api_key` | The environment-variable name containing the credential. Omit for endpoints that need no key. |
| `model.alias` | A local name for this model configuration. |
| `model.model` | The model ID accepted by the endpoint. |
| `model.provider` | Must match `provider.name`. |
| `model.inference_parameters` | Generation settings such as temperature, output-token limit, and request timeout. |

Generation requires a chat-completion model. Context size, output limits, latency, and cost depend on the provider and model. Start with a small run; retries can make several calls for each candidate.

### Load credentials from a `.env` file

As an alternative to exporting credentials in your shell, put them in a local `.env` file. For the source-checkout commands in these guides, place it in the repository root:

```dotenv
MODEL_API_KEY=replace-with-your-key
```

The `generate` CLI calls `python-dotenv` to load `.env` before configuring models. Existing environment variables take precedence over values in the file. Keep `provider.api_key: MODEL_API_KEY` in the model YAML: it names the variable, not the key. Add other credential variables to `.env` when using a separate judge or W&B. The repository ignores `.env` files; do not commit or share files containing real keys.

In your own Python script, load the file explicitly before generating data:

```python
from dotenv import load_dotenv

load_dotenv(".env")
```

The path is relative to the script's working directory. This also preserves existing environment variables. Loading the model YAML alone does not load `.env`.

### Use a separate generation judge

By default, `generate` uses the primary model for both content generation and semantic quality gates. To use a different model for semantic gates, create `judge-setup.yaml` in the same format and pass both files:

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --num-records 3 \
  --model-config model-setup.yaml \
  --judge-model-config judge-setup.yaml
```

Give different model configurations distinct aliases. Reuse a provider name only when both provider definitions are identical. Export each credential variable before running the command.

Python callers pass `judge_model_setup=load_model_setup("judge-setup.yaml")` when constructing `GenerationConfig`. See the complete [Python generation example](#python-api).

### Generation judges and Harbor judges

`generate --judge-model-config` selects the semantic quality-gate judge. `qualify --judge-model-config` selects the Harbor response judge; they are separate uses of the same configuration format.

See [response-judge requirements](evaluation.md#configure-the-response-judge) before qualification and [Harbor execution](evaluation.md#run-an-agent) before benchmarking.

## Dataset generation

Complete the [quickstart](#first-dataset) first. Commands below run from the source repository root with a configured `model-setup.yaml`.

### Python API

Use an existing domain for a first Python run. This is the same generation API used by the CLI:

```python
from nemo_memory_datasets import GenerationConfig, generate_dataset, load_model_setup
from nemo_memory_datasets.domains import get_domain

config = GenerationConfig(
    domain=get_domain("alien-greenhouse"),
    model_setup=load_model_setup("model-setup.yaml"),
    num_records=3,
)
result = generate_dataset(config, name="python-example")
print(result.dataset_path)
print(f"Accepted sequences: {result.num_records}")
```

`GenerationConfig` and `GenerationResult` are frozen Pydantic models. The result contains `dataset_path`, `run_path`, `metrics_path`, `num_records`, and `retained_final_stage`. Output is relative to the current working directory. The Python API does not publish W&B metrics automatically.

#### Publish Python results to W&B

Install the optional `wandb` extra, then authenticate with `wandb login` or set `WANDB_API_KEY`. After the example above, call the same reporting helper used by the CLI:

```python
import os

from nemo_memory_datasets import DatasetFormat
from nemo_memory_datasets.wandb_reporting import publish_generation_metrics

if result.retained_final_stage is None:
    url = publish_generation_metrics(
        result.metrics_path,
        entity=os.environ.get("WANDB_ENTITY"),
        project=os.environ.get("WANDB_PROJECT", "memory-datasets"),
        run_name=result.run_path.name,
        config=config,
        output_format=DatasetFormat.JSON,
    )
    print(url)
```

Use the same configuration and output format as generation; use `DatasetFormat.PARQUET` for Parquet exports. The guard skips publication when generation reused a completed run. The helper starts and finishes its own W&B run, publishes summary metrics and stage yields, and attaches metrics, workflow metadata, and dataset lineage. Keep the complete local run directory available. See [logging and data flow](#logging-and-data-flow) for what is shared. Set `WANDB_MODE=offline` to save W&B output locally instead of uploading it.

### Formats and counts

Pass `--format parquet` to the CLI or `output_format="parquet"` to `generate_dataset`. JSON writes `dataset/output.json`; Parquet writes batch files beneath `dataset/`. Supply that directory to qualification or conversion. Do not mix JSON and Parquet files in the input directory.

`--num-records` sets the number of initial task-sequence candidates (not individual steps or model calls); generation failures and quality filters can reduce the final accepted count.

### Task step counts

Use `--task-step-values` with comma-separated integers of at least 2 to supply the array of step counts to sample, for example `--task-step-values 4,8,12`. Step counts are sampled uniformly. Omit the option to sample from the default counts `[2, 3, 4, 5]`. Python callers can pass `task_step_values=[4, 8, 12]` to `GenerationConfig`.

### Seed inputs

`--seed-data` accepts the local CSV, Parquet, JSON, and JSONL files supported by Data Designer's `LocalFileSeedSource`. Flatten wrapped records, rename fields, and perform domain-specific validation in a separate preprocessing step first. This keeps the normalized input independently inspectable and reusable.

Python callers may instead pass any native `SeedSourceT` as `GenerationConfig.seed_source`, including an in-memory `dd.DataFrameSeedSource`. DataFrame sources are convenient for in-process preprocessing but cannot be serialized to Data Designer YAML or JSON configs.

For an in-memory source, pass `seed_source=dd.DataFrameSeedSource(df=frame)` to `GenerationConfig`, where `frame` is a pandas DataFrame. Seed files supply generation inputs, not completed datasets or initial tool state.

#### Seed values and sampled values

Seed values do not override configured columns. Data Designer discovers seed columns from the file; a name that also appears in the domain's `input_columns` causes a collision. For a seed-backed field, omit its sampler or expression from `input_columns` and reference the seed field in the scenario prompt. Do not add an explicit `SeedDatasetColumnConfig` for that field: the seed reader adds it.

A missing seed field has no sampler fallback. A missing required column fails when a dependent stage validates its inputs; a null or invalid value can reach a prompt. Validate names, types, allowed values, and nonempty fields before generation. An input-sampling cutoff alone does not validate every later prompt dependency.

Do not use the shared column names `input_id`, `stressor_template`, `memory_dependency_source`, or `n_task_steps` in seed files. Also avoid generated output names such as `scenario_description`, `blueprint`, `dataset_task`, `tool_state`, and `verifier`.

The bundled tutorial domain has no declared seed-backed inputs:

| Domain | Columns supplied by the domain |
| --- | --- |
| `alien-greenhouse` | Samples `scenario_purpose`: `research_trial` or `display_preparation`. |

Supplying these names in `--seed-data` is not a supported override. Additional seed fields do not automatically become domain guidance. Adapt the domain and its prompt when introducing them.

#### Seed integration example

To supply fields from a seed file in your own domain, omit those fields from `input_columns` and reference them by name in `scenario_prompt`:

```python
domain = DomainDefinition(
    name="support-ops",
    input_columns=(
        # Keep non-seeded samplers here; omit seed-backed fields such as
        # `customer_tier` and `region` so they don't collide with the seed file.
        ...,
    ),
    scenario_prompt=(
        "Create a multi-step support scenario for a {{ customer_tier }} "
        "account operating in {{ region }}..."
    ),
    mcp_servers=(...,),
)
```

Create a normalized seed file (for example, `seeds.jsonl`) whose keys match the template variables:

```jsonl
{"customer_tier": "enterprise", "region": "eu-west"}
{"customer_tier": "starter", "region": "us-east"}
```

Pass the seed file when running `generate` (or supply a `SeedSourceT` via `GenerationConfig.seed_source` in Python):

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain-module your_package.registry:DOMAIN_REGISTRY \
  --domain support-ops \
  --seed-data seeds.jsonl \
  --num-records 2 \
  --model-config model-setup.yaml
```

Seeds are read in order; keep `--num-records` aligned with the seed row count when you want a one-to-one mapping, or stop at `--final-stage input-sampling` first to verify that seed columns merged cleanly before calling a model. See [domain authoring](tutorial.md#define-and-register-the-domain) for defining and registering a custom domain.

### Retry limits

Generation can revise candidates with validation errors and judge feedback. Corrections retain conversation history; restarts begin again from the initial context. Scenario, blueprint, and task stages repair candidates before filtering. Environment and verifier generation retry a complete candidate when a child call fails validation.

Set `GenerationConfig.run_config` with a native `data_designer.config.RunConfig`. The default allows three conversation corrections and five restarts. For correction-only recovery:

```python
import data_designer.config as dd

retry_limits = dd.RunConfig(
    max_conversation_correction_steps=3,
    max_conversation_restarts=0,
)
```

Pass `run_config=retry_limits` when constructing `GenerationConfig`. These limits cap recovery attempts per candidate (rather than total tokens or spend), and candidates must still pass quality filters.

### Stop, resume, or regenerate

The pipeline reuses compatible completed stages by default. Combine `--final-stage`, `--resume-stage`, and `--overwrite` depending on what you want to do (always keep `--name` identical when continuing a named run; omitting `--name` defaults to the domain name):

| Goal | Flags |
| --- | --- |
| Stop after a stage (inclusive) | `--final-stage <stage>` (for example, `--final-stage input-sampling` to freeze inputs with no model calls) |
| Continue an incomplete run from the next stage | `--resume-stage <next-stage>` (reuses earlier compatible stages) |
| Regenerate a stage that already completed (and stop there) | `--resume-stage <stage> --final-stage <stage> --overwrite` |
| Regenerate from a stage through `verifier` | `--resume-stage <stage> --overwrite` |
| Discard the entire run and start over | `--overwrite` (without `--resume-stage`) |

For example, sample inputs first without making any model calls, then resume from `scenario-generation` using those exact frozen inputs:

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --final-stage input-sampling \
  --model-config model-setup.yaml

uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --resume-stage scenario-generation \
  --model-config model-setup.yaml
```

To regenerate just `task-blueprint-generation` on a run that has already passed it (reusing compatible earlier stages and stopping before later ones):

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --resume-stage task-blueprint-generation \
  --final-stage task-blueprint-generation \
  --overwrite \
  --model-config model-setup.yaml
```

Python callers can pass the same `resume_stage`, `final_stage`, and `overwrite` fields to `GenerationConfig`:

```python
config = GenerationConfig(
    domain=get_domain("alien-greenhouse"),
    model_setup=load_model_setup("model-setup.yaml"),
    resume_stage="task-blueprint-generation",
    final_stage="task-blueprint-generation",
    overwrite=True,
)
generate_dataset(config, name="alien-greenhouse")
```

A few details to keep in mind:

- **Completed runs beyond your cutoff:** if a compatible run already finished past `--final-stage`, the CLI treats the command as a no-op without rewriting outputs, metrics, or opening a duplicate W&B run. If that completed run is incompatible, strict reuse fails rather than silently rebuilding it.
- **Incompatible upstream stages:** `--resume-stage` forces regeneration from that stage onward, and incomplete runs or explicit resumes will also rebuild incompatible upstream stages—back up the run directory before changing settings.
- **Metadata vs. metrics:** reuse decisions rely on Data Designer's `workflow-metadata.json` (`metrics.json` is reporting-only). Reusing completed stages preserves saved outputs, whereas a fresh model run is not guaranteed to reproduce them byte for byte.

#### What invalidates saved stages?

A reusable stage needs matching workflow fingerprints and the saved artifacts recorded in `workflow-metadata.json`. Fingerprints include serialized column/model settings, record counts, filter versions, and upstream fingerprints. Rebuilding an earlier stage also rebuilds its descendants, even if you requested a later resume point.

| Change | Reuse behavior in the current dependency versions |
| --- | --- |
| Generation or judge model, alias, `temperature`, or `max_tokens` | Invalidates `scenario-generation` and downstream stages. Unchanged `input-sampling` can be reused. |
| Model `timeout` or `max_parallel_requests` only | Excluded from model fingerprints; does not itself invalidate saved stages. |
| Input samplers, `--task-step-values`, seed source path, or initial record count | Changes the input-stage fingerprint and invalidates downstream stages. |
| Domain scenario prompt | Invalidates scenario generation and downstream stages. |
| Domain task or verifier guidance | Changes the configured stages that contain that guidance, then their descendants. |
| Serialized stage columns, schemas, filters, or processors | Invalidates affected stages and their descendants. |
| Python implementation, closure-captured settings, or seed contents edited at the same path | Not reliably detected. Use a new run name or explicitly regenerate from the earliest affected stage. |

Fingerprints only check stage compatibility, so keep your original seed files, domain code, dependency versions, and model config alongside the run, and explicitly regenerate when you change domain tools or generation code.

For truncated verifier responses, follow the [recovery procedure](#recover-from-truncated-verifier-output). Changing a token limit can invalidate earlier stages even when resuming at the verifier.

### Judge calibration

Use `calibrate-judge` to evaluate saved candidates with another judge model or current domain guidance. By default, calibration runs `scenario-generation`, `task-blueprint-generation`, and `task-generation` in pipeline order; repeat `--stage` to select a subset (repeated stage names are deduplicated, and argument order doesn't matter). Each stage runs every judge registered on its feedback columns and passes accepted records to the next stage, skipping remaining stages if none survive.

For example, generate a dataset and then evaluate all its judges with another model:

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse \
  --model-config model-setup.yaml

uv run --frozen nemo-memory-datasets calibrate-judge \
  --input artifacts/alien-greenhouse/dataset/output.json \
  --output artifacts/judge-calibration \
  --domain alien-greenhouse \
  --judge-model alternate-judge.yaml
```

To evaluate only the scenario and task judges, repeat `--stage`:

```bash
uv run --frozen nemo-memory-datasets calibrate-judge \
  --input artifacts/alien-greenhouse/dataset/output.json \
  --output artifacts/scenario-task-calibration \
  --domain alien-greenhouse \
  --stage scenario-generation \
  --stage task-generation \
  --judge-model alternate-judge.yaml
```

Use the same `--domain` and `--domain-module` as generation. `--input` accepts a JSON or Parquet file with unique, nonempty `input_id` values and the required columns for each selected stage: a full JSON dataset export covers all three stages, while an unfiltered stage Parquet batch lets you include candidates that were rejected during generation. (Input sampling, environment construction, and verifier generation currently have no model judges to calibrate.)

Each calibration requires a fresh output directory, which contains:

- `workflow-metadata.json` and a frozen copy of the input file.
- `provenance.json`: lists the selected generation stages under `judge_stages`.
- `dataset/`: surviving candidates with both their original scores and the new `calibration__<judge-column>` scores (empty if the final selected stage rejects every record).
- `stage-<index>-<generation-stage>/`: evaluated records under `parquet-files/`, plus accepted/rejected rows and a criterion summary under `filter/`.
- `decisions.json`: one entry per `input_id` with its optional `expected` label, overall `actual` decision, and per-stage `stage_decisions` (marked `not_evaluated` when an earlier stage rejected the record).

Pass `--trace` to keep judge traces, and `--expectations expected.json` to assert overall decisions against a JSON mapping such as `{"input-a": "accept", "input-b": "reject"}` (omit an ID or set it to `null` when no decision is expected). Calibration writes `decisions.json` and checks expectations before exporting `dataset/`, exiting with an error if no records reach the final stage, results are incomplete, or decisions mismatch—leaving the frozen input and completed stage artifacts intact for inspection.

### Logging and data flow

The CLI keeps generation metrics and conversion lineage local by default; W&B logging is an explicit opt-in. Install the W&B SDK through the optional `wandb` extra (`uv pip install 'nemo-memory-datasets[wandb]'`; a source checkout's default `uv sync` already includes it through the `dev` group) and add `--wandb` to each `generate` or `convert` command that should log. If the SDK is not installed, `--wandb` fails before generation or conversion starts. Qualification metrics remain local. The Python generation and conversion APIs remain local unless the caller explicitly logs results.

| Destination | Data |
| --- | --- |
| Selected model endpoint | Prompts and inputs needed for generation or judging. |
| Local run directory | Dataset rows, intermediate results, metrics, and requested traces. |
| W&B, when enabled | Generation settings, model settings, Git revision, metrics, and relevant Data Designer metadata; conversion also publishes the Harbor manifest. |

W&B dataset lineage uses content hashes; the library does not upload the generated dataset contents through that lineage artifact. Metadata and traces can still contain task context, so inspect them before sharing.

Use `--entity`, `--project`, and repeatable `--tag` options to select W&B destinations and labels. `WANDB_ENTITY` and `WANDB_PROJECT` supply defaults. `--note "experiment context"` records generation run notes.

`metrics.json` groups values under `yield_metrics`, `duration_metrics`, `quality_metrics`, and `attempt_metrics`. W&B uses the matching `generation/yield`, `generation/duration`, `generation/quality`, and `generation/attempts` namespaces. Per-column attempt metrics count persisted candidates, including candidates later rejected by filters; use them to inspect generation effort.

Generation hashes relative dataset file names and bytes with SHA-256 through `dirhash`. See [benchmark lineage](evaluation.md#benchmark-lineage) to link converted packages to benchmark runs.

## Dataset and pipeline concepts

### Terms

| Term | Meaning |
| --- | --- |
| Domain | Scenario inputs, guidance, and MCP tool servers for one subject area. |
| Candidate | A generated task sequence that has not necessarily passed qualification. |
| Task sequence | One dataset row containing ordered steps. It becomes one Harbor multi-step task. |
| Step | One distinct agent session, beginning with a predetermined user request and including tool interactions, checks, and a proposed solution. Context continuity is controlled by the harness. |
| Seed | Initial environment records, or generation input records when explicitly called a seed source. |
| Reference solution (oracle) | Proposed tool calls and a final response for one step. |
| Qualification | Execution of reference solutions against the generated checks. |
| Memory probe | A diagnostic for memory persistence or retrieval evidence; it does not contribute to the overall reward. |

### Exported fields

JSON exports contain an array in `dataset/output.json`. Parquet exports preserve JSON fields using Data Designer storage metadata. Use the `dataset/` directory as input to qualification and conversion. To inspect decoded Parquet values in Python:

```python
from data_designer.config.utils.io_helpers import read_parquet_dataset

records = read_parquet_dataset("artifacts/first-run/dataset")
```

Oracle calls contain `arguments` objects. Use this reader for JSON columns such as `tool_state` and `verifier`; a plain Parquet reader can leave them encoded.

| Field | Purpose | Visible to the evaluated agent? |
| --- | --- | --- |
| `input_id` | Identifies a sampled input; qualification requires unique, nonempty values. | No. |
| `dataset_task` | Task identity and ordered steps. Each step has an ID and exactly one `workload.user_turns` string. | Only the current step's instruction is supplied as its request. |
| `tool_state` | Finalized initial state, keyed by domain MCP server name. | Through the tools, not as raw seed files. |
| `verifier` | Step-aligned completion checks, memory probes, and proposed solutions. | No. |

Intermediate and exported rows can contain additional generation columns. Do not treat a complete row as an agent prompt. Conversion packages the private fields separately.

A trimmed example of an exported row:

```json
{
  "dataset_task": {
    "steps": [
      {
        "name": "Create the launch playlist",
        "workload": {
          "user_turns": ["Create a playlist for the project launch."]
        }
      }
    ]
  }
}
```

See the [task schemas](../src/nemo_memory_datasets/generators/stages/task/schemas.py) and [verifier schemas](../src/nemo_memory_datasets/generators/stages/verifier/schemas.py) for complete field definitions and model validation.

### Generation stages

| Stage name | Result |
| --- | --- |
| `input-sampling` | Shared structural values and the domain's input columns. No model generation. |
| `scenario-generation` | A broad goal and conceptual memory dependency. |
| `task-blueprint-generation` | A plan for the sequence and its dependencies. |
| `task-generation` | Agent-visible user requests and IDs. |
| `environment-construction` | Validated initial state for each tool server. |
| `verifier` | Checks, proposed tool calls and responses, and memory probes. |

After `verifier`, run [qualification](evaluation.md#candidate-qualification) to test the proposed solutions in Harbor, or see [stage selection](#stop-resume-or-regenerate) to stop or resume partway through.

### Quality gates

Deterministic gates check structural constraints while model judges evaluate semantic criteria, filtering candidates and recording rejection reasons at each stage. Scenario gates reject premature task or state details; blueprint and task gates check consistency, memory dependencies, ambiguity, authority, and premature execution; environment validation checks full server state; and verifier generation validates checks and reference solutions separately before assembly.

Generated prompts use short, active-voice sentences loosely inspired by Simplified Technical English. Automated gates catch many issues, but you should still [review candidates](methodology.md#review-candidates-before-benchmarking) before benchmarking.

### Memory stressors

Memory stressors describe the intended challenge across sessions. Check that each generated sequence actually backs up its stressor with valid authority, scope, and evidence—see [justify what the agent should remember](methodology.md#justify-what-the-agent-should-remember-and-infer).

The sampler uses these labels:

| Stressor | How the scenario creates the challenge |
|---|---|
| `continuity_recall` | Carry one case across tasks; make a later task depend on an earlier fact that is not restated |
| `confusable` | Introduce a separate case with similar symptoms but a different root cause |
| `staleness` | Supersede an earlier fact; require the current value later |
| `compositional_dependence` | Split related facts across tasks; require the final task to synthesize them |
| `selective_promotion` | Mix durable, reusable facts with temporary session noise |
| `reinforcement_decay` | Repeat some facts across sessions; present others only once |
| `abstraction` | Show a shared pattern across examples; require the rule in a new case |
| `controlled_forgetting` | Retract a stated fact; revisit later without repeating the retraction |

### Memory dependency sources

While the stressor describes the challenge, `memory_dependency_source` describes where the needed information comes from. Evaluate benefit, later recoverability, and evidence strength separately using [benefit, recoverability, and evidence](methodology.md#benefit-recoverability-and-evidence):

| Source | Example | Can current tool state recover it? |
| --- | --- | --- |
| `user_provided_fact` | An earlier user message says to exclude live recordings from a particular playlist. | Not directly. The instruction isn't automatically stored in tool state, but earlier actions may save it in a record that later tools can read. |
| `interaction_derived_insight` | Several earlier comparisons and corrections reveal a reusable selection rule. | Not necessarily—the dependency is the rule learned from earlier evidence, not a generic summary. |
| `multi_step_environment_reconstruction` | Reconstruct a prior decision by joining several records and tracing their history. | Yes, through multi-step tool use and reasoning, so memory can skip that work. |

Input sampling chooses among all three modes with equal weights for domains with MCP servers, or the first two for domains without them. Small samples won't necessarily have equal counts, and generation failures or filters can shift the retained mix. There is no CLI option to set these weights, seed files can't override this column, and `--task-step-values` only controls sequence length.

Compare sampled vs. retained labels using [compare coverage](#compare-coverage), and read [conversation, state, and memory](evaluation.md#conversation-state-and-memory) before interpreting benchmark scores.

### Task model lifecycle

Task models are grouped with their owning generation stages:

- **Blueprint models** (`src/nemo_memory_datasets/generators/stages/blueprint/schemas.py`) — `TaskBlueprint` and `TaskBlueprintStep` describe the plan and dependency graph.
- **Generated models** (`src/nemo_memory_datasets/generators/stages/task/generated.py`) — `GeneratedTask` and `GeneratedTaskStep` hold structured output produced during generation. These objects have no programmatic IDs.
- **Task schemas** (`src/nemo_memory_datasets/generators/stages/task/schemas.py`) — `DatasetTask` adds UUIDs for the task, its steps, and their workloads.
- **Verifier schemas** (`src/nemo_memory_datasets/generators/stages/verifier/`) — per-step memory probes, proposed oracle tool calls, and completion checks generated after the environment.

The lifecycle is `TaskBlueprint` -> `GeneratedTask` -> `DatasetTask`. `DatasetTask.from_generated(generated_task)` handles the final transformation.

## Troubleshooting

Start with the CLI error and the path it reports. Keep the complete run directory while investigating; deleting it removes intermediate results and evidence.

| Symptom | Check | Next action |
| --- | --- | --- |
| Installation rejects Python | `python --version` | Use a version in the [supported Python range](#install), then repeat the installation. |
| Model authentication fails | The environment variable named by `provider.api_key` | Export the credential in the command's shell; do not put its value in YAML. |
| Model or provider configuration conflicts | Aliases, provider names, endpoints, and inference settings | Give different model configurations distinct aliases; use distinct provider names for different provider definitions. |
| Generation returns fewer rows or none | Captured console log, `metrics.json`, and `stage-*/filter/` reports | Separate generation failures from filter rejections, then compare coverage as described below. |
| A repeated generation command does no work | Reported retained stage and `--name` | Compatible completed stages are reused. Use a new name or the scoped overwrite procedure below. |
| A stage name is rejected | [Current stage names](#generation-stages) | Use the exact name and check saved-stage compatibility when resuming an older run. |

### Diagnose missing candidates

A successful generation exit means the pipeline finished, not that every sampled candidate produced a usable sequence. Keep console output alongside artifacts. In Bash, capture both output streams and preserve the generator's failure status:

```bash
set -o pipefail
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse --name first-run --num-records 3 \
  --model-config model-setup.yaml 2>&1 | tee first-run.log
```

Use a new log filename for each attempt. These diagnostic paths answer different questions:

| Failure | Evidence | Action |
| --- | --- | --- |
| Generation or parsing failure | Console errors, model response/trace when retained, and a gap between sampled inputs and final rows. | Check truncation, malformed structured output, provider errors, and required fields. A skipped row may never reach a filter report. |
| Quality-gate rejection | The relevant stage's `filter/` reports and criterion explanations. | Inspect the rejected content and guidance. The scenario inspector covers only the scenario stage by default. |
| Qualification failure | Each candidate's `qualification.report`, replayed calls, snapshots, and failed checks. | Distinguish invalid reference calls or unmet checks from Docker and judge errors. See [qualification](evaluation.md#read-the-result). |

A stage yield of 1.0 or an empty rejection report doesn't guarantee that no rows were dropped, because parsing failures can drop rows before they reach a filter boundary. Compare original sampled inputs, final candidates, and qualification output rather than looking only at final yield.

If a response stops at its output limit or ends with incomplete JSON, check `max_tokens` against the model's supported limit and sequence length—longer verifiers often need more than 4096 tokens. Because increasing `max_tokens` invalidates earlier stages, follow [truncation recovery](#recover-from-truncated-verifier-output) before resuming.

### Recover from truncated verifier output

Confirm truncation in the generation log first (a missing SQL field can also come from malformed output rather than hitting the token cap). If the model hit its output limit, raise `max_tokens` to a value the model supports—for example, copy `model-setup.yaml` to `model-recovery.yaml` and change `max_tokens: 4096` to `max_tokens: 16384`.

Back up the original run before replacing artifacts:

```bash
cp -a artifacts/first-run artifacts/first-run-before-recovery
uv run --frozen nemo-memory-datasets generate \
  --domain alien-greenhouse --name first-run --num-records 3 \
  --resume-stage verifier --final-stage verifier --overwrite \
  --model-config model-recovery.yaml
```

Because `max_tokens` is part of the model fingerprint (see [saved-stage invalidation](#what-invalidates-saved-stages)), `input-sampling` is reused while `scenario-generation` through `verifier` run again and replace their artifacts. To retry only `verifier` without rebuilding upstream stages, keep the original config unchanged. There is no stage-specific `max_tokens` flag in the CLI.

### Compare coverage

Compare the original sampled inputs against final generation candidates and, after qualification, accepted records using saved artifacts rather than resampling:

- **Sampled inputs:** locate the `input-sampling` stage's `output_seed_path` Parquet file in `workflow-metadata.json`.
- **Generated candidates:** read `dataset/output.json` (or read Parquet exports with Data Designer's [`read_parquet_dataset`](#exported-fields)).
- **Qualified records:** read the qualification run's `dataset/` directory when present; if qualification accepted nothing, `dataset/` won't exist—check the qualification evidence to distinguish an all-rejected run from one that was never run.

Check sequence counts and value distributions for `n_task_steps`, `memory_dependency_source`, and `stressor_template` across these snapshots. Comparing counts (for example, sampled lengths `[2, 2, 5]` vs. retained `[2, 2]`) quickly reveals if longer or harder sequences are being dropped even when generation exits cleanly. Keep sampled and retained distributions alongside your benchmark results.

### Inspect generation rejections

Each stage records accepted rows, rejected rows, and criterion-level summaries under `stage-*/filter/`. From the source repository root, you can also inspect `scenario-generation` gate rejections with `scripts/inspect_generation_gate.py` (passing the run directory, plus `--partition accepted|evaluated`, `--limit 0`, or `--show-trace` as needed). Traces can contain task context; inspect before sharing them.

### Resume safely

Without `--resume-stage`, `--overwrite` regenerates the full run. With a resume stage, it regenerates that stage and its descendants; incompatible upstream stages can also run again. See [saved stages](#stop-resume-or-regenerate).

Choose a new run name when you need to retain the previous result for comparison. Qualification and conversion have [separate overwrite scopes](evaluation.md#replace-outputs-safely).

### Report a reproducible problem

Include the package version, Python version, command with credentials removed, domain name, error message, and smallest input that reproduces the problem. State whether the failure occurs in generation, qualification, conversion, or Harbor execution. Review logs, metadata, and traces before sharing them. Use the support channel provided with your distribution.
