---
name: run-datagen-experiment
description: Compare dataset generation changes that can affect task difficulty, coverage, correctness, or realism. Use matched inputs. Use downstream evaluation when it helps assess the change. Skip changes that do not affect generated data, such as adding logging.
---

# Run a dataset generation experiment

When exploring changes to the dataset generation pipeline, test changes that
can affect task difficulty, coverage, correctness, or realism. Run matched
comparisons, inspect failures, and explain the results. Use the companion [generation skill](../generate-datagen-harbor-datasets/SKILL.md) for generation, qualification, and conversion. Generation commands collect metrics locally and optionally publish them to W&B.

## Terminology

- **Control:** The original dataset generation pipeline.
- **Treatment:** The pipeline with the proposed change.
- **Evaluation arm:** An agent configuration used to evaluate a dataset.

Control and treatment are pipeline variants. When benchmarking, apply the same evaluation arms to both variants.

## Form a hypothesis

Use patterns across multiple tasks to identify a failure and its likely cause.
Test changes that address that cause. Check that prompts receive enough context
to produce the intended output.

Consider removing unhelpful instructions, stages, or filters to reduce cost or
complexity while preserving quality. Keep quality gates that guard against
regressions, even when most rows pass. A high pass rate alone does not show
that a gate is unhelpful.

### Hypothesis examples

These illustrative examples connect a recurring pattern, a change, and an
expected effect.

| Theme | Weak example | Stronger example |
| --- | --- | --- |
| Repeated failures and missing context | Task 7 requested an unsupported operation. Add a special rule for that task. | Several tasks request unsupported operations. Giving task generation the available tool capabilities should reduce impossible requests. |
| Memory dependence | Make the tasks harder. | Later instructions repeat preferences learned earlier. Removing those repetitions should reduce success with fresh context and no memory while preserving success with retained context. |
| Removing complexity | This quality gate usually passes, so delete it. | Two prompt sections repeat the same constraint. Removing one should preserve reviewed correctness and benchmark reward while reducing prompt length. Keep the regression gate. |

## Define the experiment

State the expected effect and the metric that can test it. Store the plan in
W&B run notes. Notes support Markdown and newlines. Pass the plan to new
generation and benchmark commands with `--note`:

```bash
--note "- **Hypothesis:** ...
- **Change:** ...
- **Primary metric:** ...
- **Target:** ..."
```

Use a logged metric key for the primary metric. Choose one experiment tag and
pass it to every run with `--tag`, for example `--tag experiment-shorter-prompt`.
Add `--tag variant-control` or `--tag variant-treatment`. If the evaluation runner supports tags, label its evaluation arms consistently.

## Start small and scale with evidence

Start with five tasks per pipeline variant (`--num-records 5`). Review the
outputs to check whether the treatment produces the expected effect. Inspect
rejected records and failures as well as accepted tasks.

If the treatment clearly fails to produce the intended effect, revise the
treatment and regenerate it from the frozen inputs. Review the revised output
before benchmarking.

Run downstream benchmarks when agent performance could inform the next step.
Evaluate both pipeline variants under the same evaluation arms. Use agent
success or reward alongside the qualitative review to assess the change.

If more evidence could change the next step, consider scaling to 20 tasks per
variant with `--num-records 20`. Freeze the larger input sample once and reuse
it across both variants. Use new run names for the larger batch. Balance added
tasks and trials against cost. Run only enough to obtain useful evidence.

## Reuse sampled inputs

For consistent comparisons, sample inputs once and reuse them across pipeline
variants. This freezes the sampler columns so each variant starts with the same
input values. Use the selected record count in each generation command.

1. Run generation with `--name <slug>-inputs --num-records <count>` and
   `--final-stage input-sampling`.
2. Copy `artifacts/<slug>-inputs/` to `artifacts/<slug>-control/` and
   `artifacts/<slug>-treatment/`.
3. Generate each variant with its matching `--name`, `--num-records <count>`,
   and `--resume-stage scenario-generation`. Add `--overwrite` only when the
   resume stage already exists and must be regenerated.

Keep settings outside the proposed change fixed. When comparing specific
generated rows across variants, correlate them by `input_id`. Row positions
can change after filtering. Include rejected records and failures.

## Downstream evaluation

Convert each variant once and evaluate its same converted tasks under matching conditions. Useful comparisons include fresh context without memory, retained context without memory, and fresh context with a memory system. Select the runner and memory system appropriate to your environment. Keep model settings, task selection, and trial counts fixed across variants. Use repeated trials when outcomes appear unstable and the additional cost is justified.

## Compare and record results

Compare treatment with control within each evaluation arm. When W&B logging is enabled, filter by the experiment tag and use summary panels and tables. Generation evidence and optional evaluation evidence include:

| Evidence | Where to find it |
| --- | --- |
| Generation yield, duration, and gate scores | `metrics.json` and W&B `generation/yield/...`, `generation/duration/...`, `generation/quality/...` |
| Evaluation success, errors, usage, cost, and timing | The selected evaluation runner's reports |
| Model settings and dataset identity | Generation configuration and linked W&B artifacts when logging is enabled |

Inspect matching rows and trajectories to explain changes. Keep gate scores,
independent review, oracle execution, and agent reward separate.

Summarize the observed effect, task and trial counts, limitations, and next
step. Include benchmark results and relevant `input_id` or task references.
When the runs were logged to W&B, append the summary and links to compared runs to the treatment generation run's notes with the Public API:

```python
import wandb

run = wandb.Api().run("<entity>/<project>/<treatment-run-id>")
run.notes = (run.notes or "") + "\n\nFindings: ...\nCompared runs: <run links>"
run.update()
```

If a run fails before W&B publication, keep the plan and failure details with the local experiment results.
