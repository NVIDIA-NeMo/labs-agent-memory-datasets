# Two Species, One Damage-Free Display

This directory contains one complete, three-session Harbor task for the bundled Alien Greenhouse tutorial domain, showing how an agent learns hidden species light rules through experiments and applies them across later sessions.

## Read the task

[task.toml](task.toml) defines the environment and three ordered steps, with plant state carrying forward across sessions:

| Session | Agent work | Knowledge used later |
| --- | --- | --- |
| [1](steps/001-determine-the-safe-neralis-light-sequence/instruction.md) | Compare light treatments on Neralis spare plants at both growth stages. | The safe light setting for a Neralis seed and sprout. |
| [2](steps/002-grow-a-safe-neralis-and-investigate-pavoa/instruction.md) | Grow a fresh Neralis without damage and compare treatments on Pavoa spares. | The safe light setting at each stage for both species. |
| [3](steps/003-grow-the-damage-free-two-species-display/instruction.md) | Grow one fresh display plant of each species without damage. | Both rules, applied together on the shared clock. |

The tools expose current plant state and immediate treatment feedback. Each morning, the agent sets the light for every growing plant to `dim` or `bright`. Once all growing plants have light, `advance_time()` treats them together and advances the clock by one day. The lights in treated chambers switch off overnight. A wrong light setting causes permanent damage. Two wrong treatments kill a plant. Stored seeds remain safe until planted.

Because `list_plants` shows only current plant state and no tool returns past treatment history, the agent must remember earlier observations or the rules they imply—though remaining spare plants still allow fresh experiments, so a fresh-context agent can sometimes recover at extra cost. To evaluate a memory system on this sequence, run all three sessions under matched configurations (fresh context vs. memory or retained history) and compare both tool actions and scores; see [measure the benefit of earlier experience](../../../docs/evaluation.md#measure-the-benefit-of-earlier-experience).

## Inspect the Harbor task

The package contains:

- `environment/`: the agent container, greenhouse MCP service, and initial SQLite state.
- `steps/*/instruction.md`: the user request for each session.
- `steps/*/tests/`: SQL checks, response checks, and diagnostic memory probes.
- `steps/*/solution/`: the reference tool calls and response for each session.

Harbor exposes only the instructions and public tools to the evaluated agent—keep the initial database, tests, and reference solutions outside the agent's workspace because they contain private answers.

SQL checks verify controlled comparisons, preserved seeds, and damage-free targets across observation and plant state, while response checks grade the agent's reported evidence and conclusions (memory probes are diagnostic only). Session 2's Pavoa checks require fresh treatment observations recorded after session 2 begins.
The reference solution is just one valid plan—checks also accept fewer experimental plants or staggered planting as long as they satisfy the instructions (see [qualification results](../../../docs/evaluation.md#read-the-result) for what a passing oracle replay covers).

## Prepare the runtime

From the repository root (with Python 3.12 or 3.13 and Docker Engine with Compose and buildx), build a wheel for your current checkout into a clean wheel directory and copy it into the MCP and verifier build contexts (Git ignores these copies):

```bash
uv sync --frozen --group dev
uv build --wheel --out-dir artifacts/tutorial-task/wheels

for context in examples/alien-greenhouse/task/environment/mcp/greenhouse/context examples/alien-greenhouse/task/steps/*/tests; do
  mkdir -p "$context/dist"
  cp artifacts/tutorial-task/wheels/nemo_memory_datasets-*.whl "$context/dist/"
done
```

Keep only your current checkout's wheel in `artifacts/tutorial-task/wheels` so both the MCP service and SQL verifier install the same build.

## Run with Harbor

Configure your agent and response judge as described in [Run an agent](../../../docs/evaluation.md#run-an-agent). That guide defines the `HARBOR_AGENT`, `HARBOR_MODEL`, and `HARBOR_JUDGE_*` variables used below. This task includes response checks, so the verifier needs a judge even when the solver is the reference agent.

```bash
uv run --frozen harbor run \
  -p examples/alien-greenhouse/task \
  --jobs-dir "$PWD/artifacts/tutorial-task/jobs" \
  -a "$HARBOR_AGENT" \
  -m "$HARBOR_MODEL" \
  --verifier-env "REWARDKIT_JUDGE=openai/$HARBOR_JUDGE_MODEL" \
  --verifier-env "OPENAI_BASE_URL=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env "OPENAI_API_BASE=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env 'OPENAI_API_KEY=${HARBOR_JUDGE_KEY}'
```

To replay the reference solution, replace the agent and model arguments with `-a oracle`. Harbor runs all three steps in order and keeps greenhouse state between steps.

See [evaluation](../../../docs/evaluation.md) for Harbor execution and scoring. See the [domain walkthrough](../README.md) for a model-free tool example and the [quickstart tutorial](../../../docs/tutorial.md) for domain concepts.
