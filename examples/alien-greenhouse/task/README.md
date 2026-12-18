# Two Species, One Damage-Free Display

This directory contains one complete, three-session Harbor task for the bundled tutorial domain. It teaches how an agent can learn private environment rules through experiments and apply those rules in later sessions.

The plants and their behavior are fictional. This simplified domain teaches task design, persistent tool state, and memory use.

## Read the task

[task.toml](task.toml) defines the environment and three ordered steps. Each session continues from the preceding session's plant state.

| Session | Agent work | Knowledge used later |
| --- | --- | --- |
| [1](steps/001-determine-the-safe-neralis-light-sequence/instruction.md) | Compare light treatments on Neralis spare plants at both growth stages. | The safe light setting for a Neralis seed and sprout. |
| [2](steps/002-grow-a-safe-neralis-and-investigate-pavoa/instruction.md) | Grow a fresh Neralis without damage and compare treatments on Pavoa spares. | The safe light setting at each stage for both species. |
| [3](steps/003-grow-the-damage-free-two-species-display/instruction.md) | Grow one fresh display plant of each species without damage. | Both rules, applied together on the shared clock. |

The tools expose current plant state and immediate treatment feedback. Each morning, the agent sets the light for every growing plant to `dim` or `bright`. Once all growing plants have light, `advance_time()` treats them together and advances the clock by one day. The lights in treated chambers switch off overnight. A wrong light setting causes permanent damage. Two wrong treatments kill a plant. Stored seeds remain safe until planted.

An agent can inspect current plants with `list_plants`, but no tool returns past treatment history. Current state does not contain the complete sequence of experiments. The agent must retain the observations or the rules that those observations support. Remaining spare plants can permit new experiments, so fresh context does not guarantee failure.

When evaluating memory, run the complete sequence in each configuration. Let each agent produce its own experiment history. Compare fresh context with retained context or an explicit memory system. Keep other settings equal and inspect tool actions as well as scores. A persistent workspace can provide another route to retain information.

## Inspect the Harbor task

The package contains:

- `environment/`: the agent container, greenhouse MCP service, and initial SQLite state.
- `steps/*/instruction.md`: the user request for each session.
- `steps/*/tests/`: SQL checks, response checks, and diagnostic memory probes.
- `steps/*/solution/`: the reference tool calls and response for each session.

The initial database, tests, and reference solutions contain private answers. Harbor gives the evaluated agent the instructions and public tools. Keep private files outside the agent's workspace.

SQL checks inspect treatment observations and plant state. They check controlled comparisons, stored plants, and damage-free targets. Response checks grade the agent's reported evidence and conclusions. Memory probes describe the knowledge to retain; they are diagnostic.

Session-two Pavoa checks require new treatment observations after that session's start; earlier experiments do not satisfy the comparison requirements.

The reference solution is one valid plan. The checks also accept fewer experimental plants and staggered planting when those plans satisfy the instructions. A successful reference replay does not prove that every valid plan passes or that an agent needs memory to succeed.

## Prepare the runtime

Run these commands from the repository root. Use Python 3.12 or 3.13 and Docker Engine with Compose and buildx. Build the library wheel from this checkout and copy it into the generated Docker build contexts. Git ignores these wheel copies.

```bash
uv sync --frozen --group dev
uv build --wheel --out-dir artifacts/tutorial-task/wheels

for context in examples/alien-greenhouse/task/environment/mcp/greenhouse/context examples/alien-greenhouse/task/steps/*/tests; do
  mkdir -p "$context/dist"
  cp artifacts/tutorial-task/wheels/nemo_memory_datasets-*.whl "$context/dist/"
done
```

Use a wheel directory that contains only the wheel for your current source version. The MCP service and SQL verifier use the same wheel.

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
