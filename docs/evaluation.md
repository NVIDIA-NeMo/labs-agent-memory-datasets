# Evaluate datasets

Qualify proposed reference solutions, convert accepted candidates to a Harbor bundle, and evaluate your agent. Start with [generation](generation.md) if you don't have a dataset yet.

- [Candidate qualification](#candidate-qualification)
- [Harbor conversion and execution](#harbor-conversion-and-execution)
- [Scoring](#scoring)
- [Troubleshooting](#troubleshooting)

## Candidate qualification

Run these commands from the repository root after the [quickstart](generation.md#first-dataset). You need Docker Engine (with Compose and buildx) and the library wheel built from the same source version used for generation (or the exact wheel you installed).

`qualify` acts as a consistency check that each candidate's generated oracle solution and generated checks are aligned: it replays the reference solution inside Harbor from a JSON or Parquet dataset directory and writes accepted candidates to a separate run directory, without calling `generate` or needing generation workflow metadata.

### Configure the response judge

Create `judge-setup.yaml` using the [model configuration format](generation.md#model-configuration), fill in your OpenAI-compatible provider and model, and export its API key variable. This judge grades response checks during qualification—you'll configure your evaluated agent and benchmark judge separately when running Harbor. Omit `--judge-model-config` only if every candidate uses SQL-only checks.

### Run qualification

```bash
uv build --wheel --out-dir dist

uv run --frozen nemo-memory-datasets qualify \
  artifacts/first-run/dataset \
  --domain alien-greenhouse \
  --output-dir artifacts/first-qualified \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl \
  --judge-model-config judge-setup.yaml
```

The **Harbor response judge** must use an OpenAI-compatible endpoint (custom provider headers and request bodies aren't supported), and you can omit `--judge-model-config` for SQL-only checks. For an external domain, also pass `--domain-module`.

Qualification replays each candidate's reference solution step by step in an isolated Harbor container, keeping tool state across steps. A candidate passes when every step satisfies all of its generated checks:

- **Outcome checks** start false and turn true after the step runs (a step without outcome checks still passes if its remaining checks pass).
- **Invariant checks** stay true both before and after the step.
- **Response checks** pass (memory probes are diagnostic only and are ignored here).

If any tool call or check fails—or if a candidate is missing an oracle to replay—the candidate is rejected and later steps don't run; qualification doesn't repair failed plans. A runtime or judge error stops new trials while letting active trials finish, and if zero rows are accepted, `qualify_dataset` raises a `RuntimeError` (and the CLI exits non-zero) without publishing `dataset/`, leaving rejected rows, metrics, and evidence available for inspection.

The output directory contains:

- `dataset/`: accepted records, ready for `convert`.
- `input/`: copies of the source files (the originals stay untouched).
- `evidence/`: private reports, Harbor trials, calls, observations, and snapshots.
- `stage-0-qualification/filter/`: accepted and rejected rows plus a summary.
- `metrics.json`: qualification quality, yield, and duration (kept local).

Each evaluated row points to its `qualification.report` path relative to the output directory, so keep the full run directory to preserve execution evidence.

Re-running the same command unchanged reuses a compatible completed result; if inputs, wheels, or settings change—or after a failed run—use a new output directory or pass `--overwrite` (which replaces only the qualification run, not the source candidates). Pass `--concurrency 2` to run up to two trials in parallel (default: `1`).

### Read the result

A successful run writes accepted candidates to `artifacts/first-qualified/dataset/` (often fewer than the input count). Check `metrics.json` for yield and each row's `qualification.report` for execution evidence, and pass this accepted directory—not the raw generation output—to `convert`.

Keep in mind that qualification only proves the reference solution passed the generated checks; it doesn't guarantee those checks cover every requirement or test a real memory dependency. Review representative tasks and evidence before publishing a benchmark.

### Python API

The Python API returns the accepted `dataset/` path (omit `harbor_judge_setup` for SQL-only checks):

```python
from pathlib import Path
from nemo_memory_datasets import load_model_setup, qualify_dataset
from nemo_memory_datasets.domains import get_domain

accepted_path = qualify_dataset(
    Path("artifacts/first-run/dataset"),
    Path("artifacts/python-qualified"),
    domain=get_domain("alien-greenhouse"),
    wheels=(Path("dist/nemo_memory_datasets-<version>-py3-none-any.whl"),),
    harbor_judge_setup=load_model_setup("judge-setup.yaml"),
)
print(accepted_path)
```

Continue with [Harbor conversion](#harbor-conversion-and-execution), or use [troubleshooting](generation.md#troubleshooting) to inspect rejected candidates and runtime failures.

## Harbor conversion and execution

`convert` validates and packages each generated task sequence into one Harbor multi-step task whose steps run in order and keep tool state across steps. Pass the accepted `dataset/` directory from [qualification](#candidate-qualification) if you only want verified candidates.

### Prepare the inputs

Run commands from the source repository root after [installation](generation.md#install). This guide uses `artifacts/first-qualified/dataset/` from the qualification guide. Conversion itself does not require Docker; running the result does.

Build the library wheel, or retain the exact wheel used for generation:

```bash
uv build --wheel --out-dir dist
```

Replace `<version>` with the version of the built wheel in `dist/`. SQL checks require the library wheel in the verifier, even if the MCP server uses a prebuilt image. Custom domains using `WheelBuild` also need their own distribution wheel.

### Convert the accepted dataset

```bash
uv run --frozen nemo-memory-datasets convert artifacts/first-qualified/dataset \
  --dataset-name example/greenhouse-memory \
  --output-dir harbor-datasets/example/greenhouse-memory \
  --domain alien-greenhouse \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl
```

Success prints the number of tasks written. The output contains `dataset.toml` and one directory per sequence. The manifest pins task references to their content digests. Inspect the instructions and checks before running an agent.

`--dataset-name` is a stable `org/name` identity, independent of the local path. Without `--output-dir`, output goes to `harbor-datasets/<org>/<name>`. Conversion stays local by default; add `--wandb` (with the optional `wandb` extra installed) to log the manifest and dataset lineage to W&B. The Python API does not log automatically.

The converter refuses to replace existing output unless you pass `--overwrite`. Replacement occurs only after the complete new package is prepared; it does not merge tasks into an existing package. Use a dedicated directory. The converter rejects symbolic-link destinations and paths containing its inputs, supplied wheels, or the current working directory.

### Select a subset

Add `--limit 2` to convert at most two sequences. To select particular sequences, add `--task-ids` once per exact source `task_id`. IDs are case-sensitive; obtain them from the source dataset, not the output directory names.

Tasks follow source row order. The limit applies after ID filtering. Unknown IDs, duplicate source IDs, and empty selections fail without replacing the destination. Use a separate output directory for each subset.

### Control task network access

Generated tasks default to `--network-mode public`. Add `--network-mode no-network` to retain task-local services only. For an allowlist, use a complete conversion command such as:

```bash
uv run --frozen nemo-memory-datasets convert artifacts/first-qualified/dataset \
  --dataset-name example/greenhouse-restricted \
  --domain alien-greenhouse \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl \
  --network-mode allowlist \
  --allowed-host provider.example.com
```

Replace `provider.example.com` with a host the task actually needs. Repeat `--allowed-host` for additional hosts. Hostnames, wildcard hostnames, IP addresses, and CIDR ranges are accepted; URLs and ports are not. Prefer the smallest policy that supports the task. This setting controls the task environment, not generation or W&B traffic.

Task-local MCP sidecars remain reachable in restricted modes. Multiple MCP servers must use distinct ports in `no-network` and `allowlist` modes because they share a network namespace. Cold builds and oracle dependency installation can also require package-index access; a restricted task policy is not an offline installation procedure.

### Run an agent

You need Docker Engine (with Compose and buildx) plus credentials for your chosen agent and verifier judge—Harbor doesn't reuse `model-setup.yaml` from generation.

Export your Harbor agent, model, and OpenAI-compatible response judge settings (don't commit keys to version control), and configure any additional agent credentials your integration requires:

```bash
export HARBOR_AGENT="your-agent"
export HARBOR_MODEL="provider/agent-model"
export HARBOR_JUDGE_MODEL="provider/judge-model"          # omit the openai/ prefix
export HARBOR_JUDGE_ENDPOINT="https://provider.example.com/v1"
export HARBOR_JUDGE_KEY="your-judge-api-key"

uv run --frozen harbor run \
  -p harbor-datasets/example/greenhouse-memory \
  -a "$HARBOR_AGENT" \
  -m "$HARBOR_MODEL" \
  --verifier-env "REWARDKIT_JUDGE=openai/$HARBOR_JUDGE_MODEL" \
  --verifier-env "OPENAI_BASE_URL=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env "OPENAI_API_BASE=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env 'OPENAI_API_KEY=${HARBOR_JUDGE_KEY}'
```

The single quotes around `'OPENAI_API_KEY=${HARBOR_JUDGE_KEY}'` let Harbor resolve the key from your environment at runtime. Use a direct chat-completion model for the judge, not an agent backend.

See `uv run --frozen harbor run --help` and the [Harbor documentation](https://harborframework.com/docs) for agent and verifier configuration. Check trial evidence alongside overall rewards; [scoring](#scoring) explains category weights, missing categories, and memory probes.

### Attach a memory system at runtime

Converted Harbor bundles package only the domain environment, tasks, and checks—not a memory backend. To evaluate an agent with an external or MCP-backed memory system without modifying the converted dataset, pass Harbor's runtime overlay flags:

- `--extra-docker-compose <path>` (repeatable, or `environment.extra_docker_compose` in a Harbor job config) overlays additional Docker Compose service definitions onto the task's `environment/docker-compose.yaml`. Running your memory service as an overlay sidecar starts a fresh container for each trial alongside `main` and the task's domain MCP sidecars, isolating memory state per trial automatically.
- `--mcp-config <path>` (repeatable, or `agents[].mcp_servers` in a Harbor job config) registers additional MCP servers with the agent from a Claude-style `.mcp.json` (`mcpServers`) or Harbor MCP config (`mcp_servers` in JSON, YAML, or TOML), without altering the task's own domain MCP servers.

The templates below show how to wire up a custom memory server—replace the image, port, and environment variables with your own. First, define a per-trial memory sidecar in `memory-compose.yaml`:

```yaml
services:
  memory-mcp:
    image: your-registry/memory-mcp:latest
    environment:
      MEMORY_API_KEY: "${MEMORY_API_KEY}"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/health"]
      interval: 2s
      timeout: 2s
      retries: 15
```

Register its endpoint in `memory-mcp.json`:

```json
{
  "mcpServers": {
    "memory": {
      "type": "streamable-http",
      "url": "http://memory-mcp:9000/mcp"
    }
  }
}
```

Pass both overlays to `harbor run` along with any optional environment variables your memory integration needs (such as `--agent-env` below, exported in your shell before running):

```bash
uv run --frozen harbor run \
  -p harbor-datasets/example/greenhouse-memory \
  -a "$HARBOR_AGENT" \
  -m "$HARBOR_MODEL" \
  --extra-docker-compose memory-compose.yaml \
  --mcp-config memory-mcp.json \
  --agent-env 'MEMORY_NAMESPACE=${MEMORY_NAMESPACE}' \
  --verifier-env "REWARDKIT_JUDGE=openai/$HARBOR_JUDGE_MODEL" \
  --verifier-env "OPENAI_BASE_URL=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env "OPENAI_API_BASE=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env 'OPENAI_API_KEY=${HARBOR_JUDGE_KEY}'
```

Keep networking and isolation rules in mind when using overlays:

- Under `--network-mode public` (the default), the agent reaches the overlay sidecar by its Compose service name (for example, `http://memory-mcp:9000/mcp`).
- Under `--network-mode no-network` or `allowlist`, Harbor places overlay services without explicit `network_mode` or `networks` into the shared sidecar network namespace. Point `--mcp-config` at `http://127.0.0.1:<port>/mcp` using a port that does not collide with the task's domain MCP servers, and pass Harbor's `--allow-environment-host` flag if the memory sidecar calls an external embedding or LLM endpoint.
- If you point `--mcp-config` at an external shared memory service instead of a per-trial Compose sidecar, explicitly isolate or reset its namespace between independent trials.
- If your agent requires extra instructions or skills to use the memory tools, pass `--extra-instruction`, `--extra-instruction-path`, or `--skill` and document those differences in your matched baseline comparison.

### Conversation, state, and memory

In the pinned Harbor version, multi-step tasks start a fresh conversation at each step by default while keeping the tool environment alive across the trial. Because a fresh conversation is not a fresh environment, know what persists and what resets:

| Information | Next step in the same trial | New trial |
| --- | --- | --- |
| User request | Receives only that step's request. | Starts with the first step's request. |
| Native conversation history | Starts fresh by default (`--resume-trajectory` resumes the previous session instead). | Starts fresh unless explicitly configured to load a trajectory. |
| MCP tool state | Keeps previous tool mutations. | Starts from the immutable seed. |
| Agent workspace | Persists across steps; don't assume workspace files clear with the conversation. | Starts from a fresh trial environment, subject to configured mounts. |
| External memory service | Controlled by your agent integration. | Reset or isolate its namespace explicitly for each independent trial. |
| Private checks and solutions | Outside normal agent access. | Remain private. |

For example, if step 1 says “Create a launch playlist. Never include live recordings.” and step 2 says “Finish the launch playlist with three more tracks.”, step 2 can read the existing playlist through tools, but with a fresh conversation it won't see the live-recording restriction unless a memory integration remembers and retrieves it.

Because this library doesn't bundle a memory system, [attach your memory integration at runtime](#attach-a-memory-system-at-runtime) with per-trial isolation before running Harbor, and audit any files or database records that persist between steps.

### Measure the benefit of earlier experience

Before comparing runs, make sure the tasks themselves pass the [methodology checklist](methodology.md#review-candidates-before-benchmarking). Document which memory integration each run uses and whether conversation history carries over between steps (`--resume-trajectory`). Hold task instances, initial state, model, runtime, tools, and execution limits constant across runs, reset memory namespaces between independent trials, and keep failed runs and infrastructure errors in your report.

| Setup | What crosses session boundaries | What you learn |
| --- | --- | --- |
| Fresh context (no memory integration) | Only allowed environment or workspace state | Baseline performance under that setup (audit open persistence channels first). |
| Fresh context + memory integration | Your integration's retained/retrieved memory, plus the same allowed environment state | The specific contribution of your memory integration compared to the baseline. |
| Native continuation (`--resume-trajectory` / full history) | Prior conversation context restored by the harness | Whether earlier experience helps at all on these tasks (requires an agent that supports resume; check whether it restores full or compressed history). |

When reporting results from Harbor runs:

- **Break out dependent steps:** report later-session outcomes separately from setup steps, because a whole-task average can hide failures on the step that actually needed memory.
- **Pair cost with correctness:** Harbor's built-in reward only scores completion checks, so collect tool-call counts, tokens, and latency from trial artifacts separately. Compare efficiency only across runs with similar correctness, include memory read/write costs where you can, and note any unmeasured memory-service overhead.
- **Inspect surprises instead of discarding them:** if a baseline agent passes without memory (via tool queries, prior knowledge, or guessing), inspect the trajectory to see whether the task leaked the answer or left a cheap workaround.
- **Keep probes and task rewards separate:** diagnostic memory probes show observable memory activity, while completion checks measure task success—neither alone proves your memory integration caused a score difference without the matched baseline comparison.
- **Distinguish outcome types in analysis:** keep a category that doesn't apply to a step, an applicable check that fails, and an evaluation error distinct. Because `reward-details.json` preserves every check's score and error, you can re-aggregate results without rerunning agents.

For multi-observation evidence, domain design requirements, and task-validity audits, see [methodology](methodology.md).

### Benchmark lineage

Generation hashes relative dataset file names and bytes with SHA-256 through `dirhash`. Conversion finds that dataset artifact by hash, then records the Harbor manifest under the converted directory's hash. External benchmark code can link a local package to an existing W&B run:

```python
from pathlib import Path
from nemo_memory_datasets.dataset_lineage import use_dataset_artifact

# run is an existing W&B run created by your benchmark code.
use_dataset_artifact(run, Path("harbor-datasets/example/greenhouse-memory"))
```

When logging to W&B, use the same W&B entity and project as conversion. The caller creates and finishes `run`. Keep the local datasets and runtime wheels to reproduce the benchmark inputs.

### Runtime reproducibility

`uv sync --frozen` reproduces the source checkout's locked Python dependencies. Supplying an exact wheel preserves that distribution's bytes, but does not freeze its transitive dependencies inside Harbor containers. The generated wheel-based MCP image installs wheels with `pip`; it does not apply the repository's `uv.lock`.

The generated Dockerfiles also contain mutable references: `python:3.12-slim` and, in the agent image, the latest uv image. The verifier pins its uv image by digest and RewardKit to a specific version, but that does not pin every dependency or operating-system package. A later build can therefore differ even when the supplied library wheel is identical.

For controlled experiments, keep your wheels, generated Dockerfiles, resolved dependency versions, and built image digests. If you need a pinned MCP runtime, build an image with locked dependencies and pass `ContainerImage(image="registry.example.com/runtime@sha256:...")`—note that this pins only the MCP sidecar, so lock agent and verifier image dependencies separately in your own build process (conversion doesn't apply `uv.lock` across containers). Record model and judge settings alongside these artifacts.

### Python API and custom runtimes

```python
from pathlib import Path
from nemo_memory_datasets import convert_dataset
from nemo_memory_datasets.domains import get_domain

convert_dataset(
    Path("artifacts/first-qualified/dataset"),
    Path("harbor-datasets/example/python-greenhouse"),
    dataset_name="example/python-greenhouse",
    domain=get_domain("alien-greenhouse"),
    wheels=[Path("dist/nemo_memory_datasets-<version>-py3-none-any.whl")],
)
```

Pass the same domain used for generation. For a custom registry, add `--domain-module package.registry:DOMAIN_REGISTRY` to the CLI, or pass the importable domain object to the Python API. See the [quickstart tutorial](tutorial.md).

Each `McpServerDefinition` combines an importable server class with `WheelBuild(distribution="distribution-name")` or `ContainerImage(image="registry/image:tag")`. The defining server module must be installed in that runtime and executable with `python -m`. Conversion derives state paths, endpoints, launch commands, and healthchecks from the definition.

Pass each required wheel with a separate `--wheel` or `wheels` entry. Matching uses the wheel's `METADATA` distribution name, not its filename. Each wheel-based MCP sidecar receives and installs all supplied wheels, so a custom runtime can use the supplied library wheel rather than fetching a different release. For a custom runtime with SQL checks, supply **both** the custom package wheel and the `nemo-memory-datasets` wheel. Container images must already contain the server and its dependencies.

### Input validation

Inputs are a directory containing `output.json` or Parquet batches. Every row needs separate `dataset_task`, `tool_state`, and `verifier` fields. Do not mix JSON and Parquet in one input directory. Oracle calls require `arguments` objects; see [Parquet reading and format compatibility](generation.md#exported-fields).

Conversion rejects records with multiple user turns in a step, duplicate task IDs, mismatched verifier step order, missing check categories, or state that does not match the domain's servers and models. Every requested source ID must exist. Generated records include proposed oracle solutions; records without an oracle can still be converted, though you cannot run qualification on them because qualification checks consistency between the generated oracle solution and the generated checks.

### Package and execution reference

#### Task directory names

Each task sequence is written to a subdirectory of the output folder named:

`{slugified-task-title}--{slugified-task-id}`

The title and source `task_id` are lowercase with spaces and unsafe characters turned into hyphens. The task ID suffix keeps the directory stable when the task is converted alone or as part of a filtered dataset.

The `[task].name` field in `task.toml` is a stable identity derived from the explicit dataset name and the complete source `task_id`. Duplicate source task identities fail conversion.

Harbor runs the steps in `dataset_task.steps` order. Step names and directories use that position as a prefix, such as `001-<slugified-step-name>` and `002-<slugified-step-name>`.

#### Package files

The generated dataset contains one root manifest plus one directory per task sequence:

| Path | Purpose |
|------|---------|
| `dataset.toml` | Harbor dataset identity plus SHA-256-pinned references to every generated task package. |
| `<task>/task.toml` | Harbor task schema 1.3 config with `multi_step_reward_strategy = "mean"`, stable `[task]` package metadata, and `[[steps]]`; `[metadata]` retains the source `task_id`, task type, step names, step IDs, workload IDs, and source identifier `nemo-memory-datasets`. |
| `<task>/environment/Dockerfile` | Shared `python:3.12-slim` agent environment. |
| `<task>/steps/<NNN>-<step-name>/instruction.md` | The corresponding step's single user turn. |
| `<task>/steps/<NNN>-<step-name>/solution/` | The optional verifier-generated MCP oracle replay and generated final response, uploaded only for oracle runs. |
| `<task>/steps/<NNN>-<step-name>/tests/reward.toml` | Native RewardKit aggregation of completion dimensions; memory probes have zero weight. |
| `<task>/steps/<NNN>-<step-name>/tests/<category>/reward.toml` | Weights SQL and response components by their total check weights. |
| `<task>/steps/<NNN>-<step-name>/tests/checks.json` | Pydantic-validated final-state and final-response checks from datagen, plus domain-derived state-file paths. |
| `<task>/steps/<NNN>-<step-name>/tests/<category>/tool_state_criteria.py` | Read-only SQLite evaluation and programmatic RewardKit criteria for tool-state checks. |
| `<task>/steps/<NNN>-<step-name>/tests/<category>/agent_response.toml` | Batched binary RewardKit criteria for semantic response checks. |
| `<task>/steps/<NNN>-<step-name>/tests/<category>/agent_response_prompt.md` | Judge instructions that restrict response checks to the final agent message. |
| `<task>/steps/<NNN>-<step-name>/tests/memory_probes/` | Batched binary criteria and judge instructions for the step's memory probes, when present. |
| `<task>/steps/<NNN>-<step-name>/tests/Dockerfile` | Separate `python:3.12-slim` verifier environment containing that step's tests and `uvx`. |
| `<task>/steps/<NNN>-<step-name>/tests/test.sh` | Runs the generated suite with Harbor RewardKit. |

The adapter validates each server's seed against its Pydantic model and creates SQLite state under `environment/initial-state/<name>/`. The MCP sidecar mounts that seed read-only and copies it to writable runtime state. Agent steps share the runtime state; the packaged seed stays unchanged.

Agents reach state through MCP tools. The agent container does not mount the raw database or server package. Before verification, Harbor copies the declared sidecar snapshots to a separate verifier container. Host copies remain under `steps/<step-name>/artifacts/tool-state/<name>/` in the trial directory.

Response checks and memory probes also receive `/logs/agent/trajectory.json`. Verifier installation and filesystem changes stay outside the agent environment, so they cannot alter later steps.

A development `WheelBuild` runtime packages the exact supplied wheel bytes into the task. A `ContainerImage` runtime references a prebuilt image directly.

Tool-state checks use a `tool_state` check whose read-only SQLite `query` must return exactly one row and one column. The scalar value `1` means the check passed. The verifier opens the final database read-only and rejects non-query operations. Prefer outcome predicates over exact whole-database equality so alternative valid tool sequences can pass.

#### Reference solutions

When a verifier step has an oracle, conversion creates `steps/<step>/solution/` with `solve.sh`, `replay.py`, and a JSON file of calls and the final response. Harbor uploads only the current step's solution during an oracle run. Normal agents cannot access it; solutions are outside the image build context.

Replay calls the same live MCP servers as the agent and stops on a failed call. It writes the final response after all calls succeed and records calls, observations, and response in an ATIF trajectory. A cold replay installs its declared Python dependencies and needs package-index access.

#### State and verifier isolation

Sidecar hooks export `state.sqlite` and `before.sqlite` with SQLite's backup API, including committed WAL data. The verifier attaches the earlier snapshot as `before` for preservation queries. Missing or corrupt snapshots and invalid SQL stop verification; they are not ordinary failed outcomes.

Live state persists across steps. A new trial starts from the immutable seed. Verifiers run separately from the agent environment, so verifier dependency installation or filesystem writes cannot alter later agent steps. Custom adapters must preserve this separation.

See [scoring](#scoring) for response checks and probe behavior, [state stores](domains.md#sqlite-state-stores) for database contracts, and [troubleshooting](generation.md#troubleshooting) for failures.

### Compatibility

Use matching domain code and runtime artifacts when generating, qualifying, and converting a dataset. Store schema compatibility is the caller's responsibility. Keep the model configurations, package versions, wheels or image references, and complete run artifacts with benchmark records.

Saved stages reuse generated values; they do not guarantee identical outputs from a fresh model run. Package digests identify converted content, not future model behavior. Check format compatibility before reusing datasets after an upgrade.

## Scoring

Harbor runs the evaluated agent. Generated RewardKit checks score the resulting tool state and final response. Qualification runs proposed reference solutions through those checks before benchmarking; it is a separate pass/fail filter.

### Completion categories

Every completion check must declare one category:

| Category | What it measures |
| --- | --- |
| `current_instructions` | Requirements in the current request or ordinary current records. |
| `memory_application` | Earlier instructions or learned lessons not supplied in the current request. |

Requirements that mix these sources are split into separate checks. SQL checks also declare `role`: `outcome` or `invariant`. Role and category are independent. For example, preserving a document because of an earlier instruction is a memory-application invariant.

Within each category, check weights determine a weighted mean. When both categories are present, each contributes 50% of the step's overall `reward`, regardless of check counts or total weights. With one category, that category's score is the step reward. Empty categories emit no step-level score.

For example, a current-instructions score of 1.0 and a memory-application score of 0.5 produce a step reward of 0.75. Adding more current-instructions checks does not increase that category's share of the overall reward.

### Scores across steps

Converted tasks use Harbor's `multi_step_reward_strategy = "mean"`. Harbor averages step rewards for the task reward.

For task-level category metrics, Harbor treats a missing category as zero. If two steps score 1.0 and absent for `memory_application`, the task-level category metric is 0.5, not 1.0. It therefore reflects both performance and category prevalence. This does not change each step's overall reward rule above.

Compare category metrics with their coverage across steps. Do not interpret a missing category as evidence that the agent failed a memory requirement.

### Checks and evidence

- SQL checks run read-only queries against tool-state snapshots; a query must return one row and one column with the scalar value `1` to pass.
- Response checks use a judge to grade the final agent message and accept faithful paraphrases rather than exact string matches.
- `reward.json` stores overall and category scores, while `reward-details.json` stores per-check scores, reasoning, and errors.

### Memory probes

Memory probes record each step's intended dependency facts (`write` when a fact is learned, `read` when it is reused) as step-level task metadata, which makes them useful for inspecting datasets and understanding task intent. During verification, the verifier also uses these probes to inspect the agent trajectory for observable memory storage or retrieval. Probes have zero weight in the overall reward, are ignored during qualification, and aren't satisfied by a correct final answer alone.

Missing or partial evidence earns zero probe credit, while a missing or empty trajectory aborts semantic verification rather than scoring zero. A low probe score means memory activity wasn't observable in the trajectory—it doesn't mean the agent failed a `memory_application` check.

## Troubleshooting

Start with the CLI error and the path it reports. Keep the complete run directory while investigating; deleting it removes intermediate results and evidence.

| Symptom | Check | Next action |
| --- | --- | --- |
| Qualification accepts no candidates | `evidence/` and each `qualification.report` | Inspect the first failed step. Correct the source or setup, then use a new output directory or explicitly overwrite. |
| Qualification stops on a runtime or judge error | Docker availability, judge credentials, and retained trial evidence | Fix the runtime failure. Repeating the command unchanged does not replay a failed run. |
| Missing development or verifier wheel | The server's `WheelBuild` distribution and SQL check requirements | Supply each runtime wheel and the library wheel with separate `--wheel` arguments. |
| Tool state has no matching server | Domain used for generation and state keys | Use the same domain and compatible server models for conversion. |
| Invalid or missing verifier | Step IDs, order, categories, and schema | Validate against the current schemas or regenerate with a compatible release. |
| Conversion reports a missing task ID | Exact source `dataset_task.task_id` | Use source IDs, not titles or output directory names. |
| Conversion reports duplicate identity | Source `task_id` values | Correct duplicate records; the converter does not silently rename them. |
| Output directory exists | Destination path and whether it contains useful evidence | Choose a new directory or use `--overwrite` only after reviewing what it replaces. |
| Harbor Docker build fails | `docker info`, `docker compose version`, and `docker buildx version` | Install or enable the missing Docker component. Conversion can still run without Docker. |
| Semantic verification reports a missing trajectory | Trial artifacts and agent trajectory production | Fix trajectory capture or transfer; do not interpret this as an ordinary zero score. |

### Replace outputs safely

`qualify --overwrite` replaces the qualification run and its evidence. It does not regenerate source candidates. `convert --overwrite` replaces the output package after the replacement is prepared; it does not merge packages.

Choose a new output directory when you need to retain the previous result for comparison. [Generation overwrite](generation.md#resume-safely) has a separate scope.

For a support request, include the [reproduction details](generation.md#report-a-reproducible-problem) and review trial evidence before sharing it.
