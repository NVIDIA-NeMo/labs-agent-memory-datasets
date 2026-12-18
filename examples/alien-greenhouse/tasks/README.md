# Alien Greenhouse Harbor tasks

This directory contains four two-session Harbor tasks for the bundled Alien Greenhouse tutorial domain, corresponding to the four memory patterns in the [methodology guide](../../../docs/methodology.md#benefit-recoverability-and-evidence). They show how an agent can retain decisions or findings from an earlier session and apply them in a later session to avoid mistakes or save work.

| Task | Pattern | First request | Later request | What memory contributes |
| --- | --- | --- | --- | --- |
| [Selection](selection/task.toml) | Correctness benefit, unrecoverable information | [Grow a preview plant and learn which seed to reserve](selection/steps/001-prepare-the-preview/instruction.md) | [Grow the chosen specimen](selection/steps/002-prepare-the-exhibition/instruction.md) | All eight Vela seeds remain stored, so only the earlier conversation identifies the chosen one. |
| [Clearance](clearance/task.toml) | Efficiency benefit, unrecoverable information | [Grow four gallery plants](clearance/steps/001-prepare-the-gallery/instruction.md) | [Spotlight a pair for opening night](clearance/steps/002-spotlight-the-opening-pair/instruction.md) | The inventory doesn't say which blooms passed inspection, so remembering the approved pair saves the agent from growing two replacements. |
| [Exception](exception/task.toml) | Correctness benefit, recoverable information | [Test both species](exception/steps/001-run-the-nursery-trials/instruction.md) | [Prepare a routine display](exception/steps/002-prepare-the-display/instruction.md) | The usual lighting damages Vela, so the agent has to remember the exception or test spare plants before risking the display. |
| [Rediscovery](rediscovery/task.toml) | Efficiency benefit, recoverable information | [Test both species](rediscovery/steps/001-run-the-nursery-trials/instruction.md) | [Grow a display without a documented protocol](rediscovery/steps/002-prepare-the-display/instruction.md) | The agent can reuse the light settings it learned in the first session and skip another round of trials. |

Key mechanics across the four tasks:

- **Chamber lights** start `off`. Each morning, the agent sets the light to `dim` or `bright` for every growing plant. Calling `advance_time()` treats them all together and advances the greenhouse to the next day. The lights in treated chambers switch off overnight.
- **Exception vs. Rediscovery:** Only the first sentence of the second request changes—**Exception** gives the greenhouse's usual light settings, while **Rediscovery** says there's no documented protocol. Check both plant damage and tool-call counts to see whether the agent blindly applies the default, re-tests a spare plant, or remembers what worked.
- **Clearance:** The agent spotlights two blooms by setting their lights to `bright`, which stay on because blooms no longer receive treatment. The [checks](clearance/steps/002-spotlight-the-opening-pair/tests/checks.json) accept either the approved pair or two fresh replacements, while mixing one of each fails.

## Inspect the tasks

Each task directory contains:

- `task.toml`: the environment configuration and ordered session list.
- `environment/`: the agent container, greenhouse MCP service, and initial SQLite state.
- `steps/*/instruction.md`: the user request for each session.
- `steps/*/solution/`: the reference tool calls for each session.
- `steps/*/tests/`: SQL checks and diagnostic memory probes.

These files include private answers, so run agents through Harbor to expose only the intended instructions and tools. To exercise the reference solutions and alternative outcomes locally without Docker or a model, run the [integration tests](../../../tests/integration/test_alien_greenhouse_task.py) from the repository root:

```bash
uv sync --frozen --group dev
uv run --frozen pytest tests/integration/test_alien_greenhouse_task.py
```

## Prepare the Harbor runtime

Run these commands from the repository root with Python 3.12 or 3.13 and Docker Engine (Compose and buildx). They build a wheel from your checkout and copy it into each MCP service and SQL verifier build context, clearing previous copies first so Docker never installs a stale build (Git ignores `dist/`):

```bash
uv build --wheel --out-dir artifacts/greenhouse/wheels
for task in examples/alien-greenhouse/tasks/*/; do
  for context in "${task}environment/mcp/greenhouse/context" "${task}"steps/*/tests; do
    rm -rf "$context/dist"
    mkdir -p "$context/dist"
    cp artifacts/greenhouse/wheels/nemo_memory_datasets-*.whl "$context/dist/"
  done
done
```

## Run with Harbor

Configure your agent and judge as described in [Run an agent](../../../docs/evaluation.md#run-an-agent), which defines the `HARBOR_AGENT`, `HARBOR_MODEL`, and `HARBOR_JUDGE_*` variables used below. SQL checks score the requested outcomes, while the verifier uses the judge for diagnostic memory probes (which carry zero weight in the reward).

```bash
uv run --frozen harbor run \
  -p examples/alien-greenhouse/tasks/exception \
  --jobs-dir "$PWD/artifacts/greenhouse/jobs" \
  -a "$HARBOR_AGENT" \
  -m "$HARBOR_MODEL" \
  --verifier-env "REWARDKIT_JUDGE=openai/$HARBOR_JUDGE_MODEL" \
  --verifier-env "OPENAI_BASE_URL=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env "OPENAI_API_BASE=$HARBOR_JUDGE_ENDPOINT" \
  --verifier-env 'OPENAI_API_KEY=${HARBOR_JUDGE_KEY}'
```

Pass `-p examples/alien-greenhouse/tasks` to run all four tasks. To replay the reference solutions, replace the agent and model arguments with `-a oracle` and keep the `--verifier-env` judge settings so the verifier can run the diagnostic probes. For a [matched comparison](../../../docs/evaluation.md#measure-the-benefit-of-earlier-experience), run both sessions of each task under each configuration and inspect the second session separately.

See [evaluation](../../../docs/evaluation.md) for Harbor execution and scoring, the [domain walkthrough](../README.md) for a model-free tool example, and the [quickstart tutorial](../../../docs/tutorial.md) for domain concepts.
