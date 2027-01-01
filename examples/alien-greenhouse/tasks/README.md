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
- **Exception vs. Rediscovery:** Only the first sentence of the second request changes. **Exception** gives the greenhouse's usual light settings, while **Rediscovery** says there's no documented protocol. Compare plant damage and tool-call counts, then inspect the actions to see whether the agent follows the standard settings, repeats the trials, or applies the earlier findings directly.
- **Clearance:** The agent spotlights two blooms by setting their lights to `bright`. Because blooms no longer receive treatment, their lights stay on overnight. The [checks](clearance/steps/002-spotlight-the-opening-pair/tests/checks.json) award full credit for spotlighting the approved pair or both fresh replacements. An unapproved pair or a mix of existing and fresh blooms earns no credit. Compare tool calls across successful runs to see how much work remembering the approval saves.

The second session starts with the greenhouse as the agent left it. In Selection, Exception, and Rediscovery, the requested plants must reach bloom during that session. The agent can finish growing a sprout from the first session. In Clearance, the agent can reuse existing blooms, but it must spotlight both plants during the second session.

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

Use Python 3.12 or 3.13 and Docker Engine with Compose and buildx. From the repository root, build the wheel in a fresh directory and replace the wheel in each MCP service and SQL verifier build context.

```bash
wheel_dir=$(mktemp -d)
uv build --wheel --out-dir "$wheel_dir"
for task in examples/alien-greenhouse/tasks/*/; do
  for context in "${task}environment/mcp/greenhouse/context" "${task}"steps/*/tests; do
    mkdir -p "$context/dist"
    find "$context/dist" -name 'nemo_memory_datasets-*.whl' -type f -delete
    cp "$wheel_dir"/nemo_memory_datasets-*.whl "$context/dist/"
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

## Second-session results

How much does remembering the first session help? We ran all four tasks with GPT-5.5 in OpenCode 1.19.6 using Harbor 0.24.0. Both configurations kept the greenhouse state from the first session. **No Memory** started a fresh conversation for the second session. **ICL** (in-context learning) continued the original conversation.

The table shows the second session of the first three trials for each task and configuration. All 24 first sessions earned full credit.

| Task | Expected benefit | Configuration | Success | Reward | Tool calls | Input (uncached) | Input (cached) | Output |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exception | Correctness | No Memory | 0/3 | 0.00 | 17.3 | 15,479 | 118,613 | 1,061 |
| Exception | Correctness | ICL | 3/3 | 1.00 | 9.0 | 11,715 | 88,235 | 520 |
| Rediscovery | Efficiency | No Memory | 3/3 | 1.00 | 20.0 | 17,548 | 135,851 | 1,091 |
| Rediscovery | Efficiency | ICL | 3/3 | 1.00 | 9.7 | 12,471 | 75,093 | 591 |
| Selection | Correctness | No Memory | 0/3 | 0.50 | 7.0 | 7,886 | 56,320 | 369 |
| Selection | Correctness | ICL | 3/3 | 1.00 | 7.0 | 9,116 | 76,928 | 384 |
| Clearance | Efficiency | No Memory | 3/3 | 1.00 | 12.0 | 10,793 | 86,869 | 720 |
| Clearance | Efficiency | ICL | 3/3 | 1.00 | 4.0 | 9,265 | 37,205 | 300 |

*Success* counts trials that earned full credit. *Reward*, *Tool calls*, and token counts are arithmetic means across the three trials in each row. Token counts are rounded to the nearest integer. *Input (uncached)* excludes cache hits, and *Output* excludes separately reported reasoning tokens.

- **Correctness.** With conversation history, the agent earned full credit in every Exception and Selection trial. With a fresh conversation, Vela C1 died in all three Exception trials. In Selection, the agent grew an undamaged Vela C1 each time but earned only half credit because the user had chosen Vela C3.
- **Efficiency.** Both configurations earned full credit in every Rediscovery and Clearance trial. With conversation history, the agent used 52% fewer tool calls on average in Rediscovery and 67% fewer in Clearance. In Clearance, the agent could spotlight the approved pair immediately. With a fresh conversation, it grew both replacements every time.
