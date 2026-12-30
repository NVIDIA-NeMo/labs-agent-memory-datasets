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

Create `judge-setup.yaml` using the [model configuration format](generation.md#model-configuration), fill in your OpenAI-compatible provider and model (custom provider headers and request bodies aren't supported), and export its API key variable. This judge grades response checks during qualification—you'll configure your evaluated agent and benchmark judge separately when running Harbor. Omit `--judge-model-config` only if every candidate uses SQL-only checks.

### Run qualification

Build the wheel and run `qualify`, replacing `<version>` with the version of the built wheel in `dist/` (add `--domain-module` for an external domain):

```bash
uv build --wheel --out-dir dist

uv run --frozen nemo-memory-datasets qualify \
  artifacts/first-run/dataset \
  --domain alien-greenhouse \
  --output-dir artifacts/first-qualified \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl \
  --judge-model-config judge-setup.yaml
```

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

A successful run prints the number of tasks written and creates `dataset.toml` (pinning each task reference by content digest) plus one directory per sequence; inspect the instructions and checks before running an agent.

`--dataset-name` sets a stable `org/name` identity independent of the local path (when `--output-dir` is omitted, output goes to `harbor-datasets/<org>/<name>`). Conversion stays local unless you pass `--wandb` (with the `wandb` extra installed) to publish the manifest and dataset lineage; the Python API doesn't log automatically.

Write each package to a dedicated directory: `convert` refuses to replace existing output without `--overwrite` (replacing the destination atomically only after the new package is complete, without merging tasks), and rejects symbolic links or paths containing its inputs, wheels, or the current working directory.

### Select a subset

Use `--limit <n>` to cap the number of converted sequences, or repeat `--task-ids <id>` for exact, case-sensitive source `task_id` values (read from the source dataset rather than output directory names). Tasks keep source row order with `--limit` applied after ID filtering; unknown IDs, duplicate source IDs, and empty selections fail without touching the destination, so write each subset to its own output directory.

### Control task network access

Generated tasks allow public network access by default (`--network-mode public`). Pass `--network-mode no-network` to limit containers to task-local services, or use `--network-mode allowlist` with one or more `--allowed-host` flags:

```bash
uv run --frozen nemo-memory-datasets convert artifacts/first-qualified/dataset \
  --dataset-name example/greenhouse-restricted \
  --domain alien-greenhouse \
  --wheel dist/nemo_memory_datasets-<version>-py3-none-any.whl \
  --network-mode allowlist \
  --allowed-host api.example.com
```

`--allowed-host` accepts hostnames, wildcard hostnames, IP addresses, and CIDR ranges (not URLs or ports), and controls only the task runtime rather than generation or W&B traffic—prefer the narrowest policy the task needs.

Task-local MCP sidecars stay reachable in restricted modes, though multiple MCP servers must use distinct ports under `no-network` and `allowlist` because they share a network namespace. Note that cold Docker builds and oracle dependency installation can still need package-index access, so a restricted task policy isn't an offline install procedure.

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

To trace benchmark runs in W&B back to the generated dataset and converted Harbor bundle, link the local Harbor directory to your existing W&B run (generation hashes relative file names and bytes with SHA-256 via `dirhash`, and conversion links that dataset hash to the Harbor manifest hash):

```python
from pathlib import Path
from nemo_memory_datasets.dataset_lineage import use_dataset_artifact

# run is an existing W&B run created by your benchmark code.
use_dataset_artifact(run, Path("harbor-datasets/example/greenhouse-memory"))
```

Use the same W&B entity and project as conversion, manage the `run` lifecycle in your benchmark code, and retain local datasets and runtime wheels to reproduce benchmark inputs.

### Runtime reproducibility

Supplying a built wheel preserves that package's exact bytes, but Harbor containers still contain mutable dependencies:

- **Host environment:** `uv sync --frozen` reproduces the source checkout's locked Python dependencies.
- **Wheel-based MCP sidecars:** Install supplied wheels with `pip` rather than applying `uv.lock`, so transitive dependencies can shift on later builds.
- **Base images:** Generated Dockerfiles reference mutable tags (`python:3.12-slim` and the latest `uv` image in the agent container); the verifier pins its `uv` image by digest and RewardKit to a specific version, though OS packages can still change.

For controlled experiments, retain your wheels, generated Dockerfiles, resolved dependency versions, built image digests, and model/judge settings. To pin the MCP runtime itself, build a locked image and pass `ContainerImage(image="registry.example.com/runtime@sha256:...")`, while locking agent and verifier image dependencies separately in your own build process.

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

Pass the same domain used for generation—using `--domain-module package.registry:DOMAIN_REGISTRY` on the CLI or passing the domain object directly in Python (see the [quickstart tutorial](tutorial.md)).

Each `McpServerDefinition` pairs an importable server class (executable via `python -m` in its runtime) with either `WheelBuild(distribution="distribution-name")` or `ContainerImage(image="registry/image:tag")`, from which conversion derives state paths, endpoints, launch commands, and healthchecks.

When supplying runtimes:

- Pass each required wheel with its own `--wheel` flag (or `wheels` entry); matching checks the wheel's `METADATA` distribution name rather than its filename.
- Every wheel-based MCP sidecar installs all supplied wheels so custom servers use your exact library wheel instead of fetching another release.
- For a custom domain with SQL checks, pass **both** your domain wheel and the `nemo-memory-datasets` wheel.
- Prebuilt `ContainerImage` runtimes must already include the server and all of its dependencies.

### Input validation

Pass a directory containing either `output.json` or Parquet batches (never mixed in the same directory) where every row provides `dataset_task`, `tool_state`, and `verifier` (see [exported fields](generation.md#exported-fields) for decoding Parquet in Python).

Conversion rejects records with multiple user turns per step, duplicate or missing requested task IDs, mismatched verifier step order, missing check categories, or tool state that doesn't match the domain's servers and models. Records without a proposed oracle can still be converted, though they can't be run through `qualify`.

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

Conversion validates each server's seed against its Pydantic model and writes SQLite state under `environment/initial-state/<name>/`, which the MCP sidecar mounts read-only and copies to writable runtime state shared across steps (leaving the packaged seed untouched). `WheelBuild` runtimes bundle the supplied wheel bytes directly into the task, while `ContainerImage` runtimes reference a prebuilt image.

Agents reach state only through MCP tools and never mount the raw database or server package. Before grading each step, Harbor copies the sidecar snapshots (keeping host copies under `steps/<step-name>/artifacts/tool-state/<name>/`) and `/logs/agent/trajectory.json` into a separate verifier container.

Each `tool_state` check runs a read-only SQLite `query` that must return one row and one column containing scalar `1` to pass (non-query operations are rejected). Prefer outcome predicates over whole-database equality so any valid tool sequence can pass.

#### Reference solutions

When a verifier step includes an oracle, conversion writes `solve.sh`, `replay.py`, and the calls/response JSON under `steps/<step>/solution/`, outside the image build context so normal agents never see it and Harbor uploads only the active step during oracle runs. Replay calls the live MCP servers in order, stops on any failed call, writes the final response once all calls succeed, and records an ATIF trajectory (a cold replay needs package-index access to install its declared Python dependencies).

#### State and verifier isolation

Sidecar hooks export `state.sqlite` and `before.sqlite` via SQLite's backup API (including committed WAL data), and the verifier attaches the earlier snapshot as `before` for preservation queries; missing/corrupt snapshots or invalid SQL abort verification rather than scoring zero. Because verifiers run separately from the agent container, verifier installs and filesystem writes can't alter later agent steps—preserve this separation in any custom adapter.

See [scoring](#scoring) for response checks and probe behavior, [state stores](domains.md#sqlite-state-stores) for database contracts, and [troubleshooting](#troubleshooting) for failures.

### Compatibility

Use matching domain code and runtime artifacts across generation, qualification, and conversion, since store schema compatibility is your responsibility. Keep model configurations, package versions, wheels or image digests, and full run artifacts alongside benchmark records, and check format compatibility before reusing datasets after an upgrade (see [saved-stage invalidation](generation.md#what-invalidates-saved-stages)).

## Scoring

When Harbor runs your agent, generated RewardKit checks score each step's final tool state and final response (independently of `qualify`, which only filters candidates before benchmarking).

### Completion categories

Every completion check declares one category:

| Category | What it measures |
| --- | --- |
| `current_instructions` | Requirements in the current request or ordinary current records. |
| `memory_application` | Earlier instructions or learned lessons not supplied in the current request. |

Requirements that mix both sources are split into separate checks. SQL checks also declare an independent `role` (`outcome` or `invariant`)—for example, preserving a document because of an earlier instruction is a `memory_application` invariant.

Within each category, check weights compute a weighted mean. When both categories exist on a step, each contributes 50% of the step's `reward` regardless of check count or total weight (for example, `1.0` on `current_instructions` and `0.5` on `memory_application` gives `0.75`, even if `current_instructions` has more checks). When only one category is present, its score is the step reward, and empty categories emit no step-level score.

### Scores across steps

Converted tasks use Harbor's `multi_step_reward_strategy = "mean"` to average step rewards into the task reward. However, for task-level category metrics, Harbor treats a step where a category is absent as `0`—so a two-step task where `memory_application` scores `1.0` on step 2 and is absent on step 1 reports a task-level category metric of `0.5`, reflecting both performance and prevalence without changing the step reward rules above. Always pair task-level category metrics with step coverage so an absent category isn't misread as a failed memory requirement.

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

Use a new output directory whenever you want to keep a previous run for comparison. Otherwise, `qualify --overwrite` replaces the qualification run and its evidence (leaving source candidates untouched), while `convert --overwrite` swaps in the new Harbor package once preparation finishes without merging existing tasks; [generation overwrite](generation.md#resume-safely) has its own scope.

For a support request, include the [reproduction details](generation.md#report-a-reproducible-problem) and review trial evidence before sharing it.
