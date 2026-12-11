---
name: generate-datagen-harbor-datasets
description: Use when generating NeMo Agent Memory datasets, qualifying existing candidates with nemo-memory-datasets qualify, or converting datagen JSON or Parquet exports to Harbor dataset format before benchmark execution.
---

# Generate Harbor Datasets For Agent Memory Benchmarking

Generate synthetic data, qualify candidate solutions, and convert accepted rows
to Harbor dataset format. For existing candidates, start at qualification; no
generation run or generation model setup is needed.

## Model Setup Prerequisite

Choose the explicit provider-and-model YAML passed to `--model-config` before
generation. Use a caller-supplied setup for the selected provider endpoint. The same schema
applies to every setup; `provider.api_key` names the environment variable that
contains the credential when the endpoint requires one.

Read `provider.api_key` from the selected setup. If it names an environment
variable, verify that variable is set without printing its value. If it is
missing, pause and ask the user to obtain credentials from the endpoint owner
and set that exact variable. Never ask the user to paste a key into the
conversation, and never print its value.

## W&B tags

Use tags to filter related generation runs. Reuse existing experiment
tags when continuing work. Otherwise, choose tags from the known task context.

| Purpose | Tag | When to use |
|---|---|---|
| Experiment | `experiment-<slug>` | Multiple runs belong to one comparison. |
| Semantic domain | `<domain>` | Use the registered domain, such as `alien-greenhouse`. |
| Role or variant | `baseline`, `candidate`, `smoke`, `diagnostic`, or `variant-<slug>` | The task defines that role or variant. |

Use lowercase tags with hyphens between words. Pass each tag with a separate
`--tag` option to generation. For example:

```text
--tag experiment-config-provenance --tag alien-greenhouse --tag baseline
```

Keep the shared experiment and domain tags across related runs. Use the
appropriate role or variant for each run. Infer tags from the task when possible;
ask only when the experiment association or variant is unclear.

Use `--note "<context>"` for the purpose, changed setting, or interpretation of a run. W&B logging is opt-in: install the `wandb` extra and add `--wandb` to log a run.

Generation and conversion link datasets through content hashes in W&B artifacts; use the
same W&B entity and project for generation, conversion, and benchmarking.

## Workflow

1. Discover the available inputs:

   ```bash
   uv run nemo-memory-datasets list-domains
   uv run nemo-memory-datasets generate --help
   uv run nemo-memory-datasets qualify --help
   ```

   If a domain registry is provided by another installed Python module,
   reference it with `--domain-module`:

   ```bash
   uv run nemo-memory-datasets list-domains \
     --domain-module <python.module>:<registry_attribute>
   ```

   Confirm the domain, record count, model setup, publishable Harbor dataset
   identity (`org/name`), and output location. Datagen exports `dataset_task`
   rows that `nemo-memory-datasets convert` turns into Harbor multi-step tasks.
   Each generated step has exactly one user turn, which becomes its Harbor
   instruction.

2. Generate a small JSON preview first:

   ```bash
   uv run nemo-memory-datasets generate \
     --domain <domain> \
     --num-records 1 \
     --model-config <model-setup.yaml>
   ```

   Reference the same external registry when generating its domain:

   ```bash
   uv run nemo-memory-datasets generate \
     --domain-module <python.module>:<registry_attribute> \
     --domain <domain> \
     --num-records 1 \
     --model-config <model-setup.yaml>
   ```

   For iterative generation, choose a stable run name and stop at a concrete
   stage with `--final-stage`:

   ```bash
   uv run nemo-memory-datasets generate \
     --domain <domain> \
     --name <run-name> \
     --num-records 1 \
     --final-stage scenario-generation \
     --no-overwrite \
     --model-config <model-setup.yaml>

   uv run nemo-memory-datasets generate \
     --domain <domain> \
     --name <run-name> \
     --num-records 1 \
     --final-stage task-blueprint-generation \
     --no-overwrite \
     --model-config <model-setup.yaml>
   ```

   The second command reuses compatible completed stages and continues through
   the later final stage. `--no-overwrite` is the default; if the requested
   final stage is earlier than the latest completed stage, the later completed
   stage, packaged dataset, and yield summary are preserved and the command
   reports a no-op. No stage is deleted without `--overwrite`. To regenerate
   the requested stage while preserving compatible earlier stages, pass
   `--overwrite --resume-stage <stage-name>` with the same `--final-stage`
   value. `--overwrite` is the required regeneration signal and
   `--resume-stage` scopes it; compatible earlier stages remain available.
   Without `--resume-stage`, `--overwrite` discards the existing generated
   stages and restarts through the requested final stage.

   The default JSON output is written to
   `artifacts/<domain>/dataset/output.json`. For Parquet output, add
   `--format parquet`; both formats preserve ordered `stage-*` artifacts in the
   run directory. The command prints the dataset directory; use that directory
   as `<datagen-output>` in step 4. Skip the JSON-only inspection in step 3 for
   Parquet output.

3. Inspect the generated rows before conversion:

   ```bash
   jq '.[] | {
     title: .dataset_task.title,
     steps: [.dataset_task.steps[] | {
       name,
       user_turns: .workload.user_turns
     }],
     tool_state: (.tool_state | with_entries(.value |= keys)),
     verifier: [.verifier.steps[] | {
       step_id,
       memory_probes,
       oracle: (.oracle | {calls, response}),
       checks: [.checks[] | {type, description}]
     }]
   }' artifacts/<domain>/dataset/output.json
   ```

   Review the task instructions, checks, memory probes, and tool state for a
   coherent scenario.

4. For candidate validation before benchmarking or publication, run standalone
   `qualify` using [Candidate qualification](references/qualification.md).
   It takes the generated dataset directory and writes accepted Parquet rows to
   `<qualification-output>/dataset/`. Use that directory as `<datagen-output>`
   for conversion. If no rows pass, `qualify` fails without publishing a dataset;
   inspect rejected rows and evidence before rerunning. `convert` does not
   enforce qualification.
   For an explicit conversion-only request, convert the supplied input directly.

5. Convert the packaged dataset directory containing `output.json` or Parquet
   files to Harbor dataset format:

   ```bash
   uv run nemo-memory-datasets convert <datagen-output> \
     --dataset-name <org>/<dataset> \
     --output-dir /tmp/<harbor-dataset>
   ```

   When the rows contain tool state for a registered domain, pass the same
   domain to the adapter. For a development `WheelBuild`, build and supply the
   exact wheel containing the MCP server:

   ```bash
   uv build --wheel --package <package> --out-dir /tmp/<wheels>

   uv run nemo-memory-datasets convert <datagen-output> \
     --dataset-name <org>/<dataset> \
     --output-dir /tmp/<harbor-dataset> \
     --domain <domain> \
     --wheel /tmp/<wheels>/<wheel-file>.whl
   ```

   The domain's importable `McpServerDefinition` objects define both the state
   models used during generation and the runtimes Harbor packages. The adapter
   matches each supplied wheel's `METADATA` name to its `WheelBuild` declaration
   and embeds the wheel unchanged. Use `ContainerImage` when the server uses a
   prebuilt image. Final published tasks should install released packages from
   their package registry or reference a prebuilt image rather than embedding a
   development wheel in every task.

   For a domain provided by an external registry, reference the same registry
   when converting:

   ```bash
   uv run nemo-memory-datasets convert <datagen-output> \
     --dataset-name <org>/<dataset> \
     --output-dir /tmp/<harbor-dataset> \
     --domain <domain> \
     --domain-module <python.module>:<registry_attribute> \
     --wheel /path/to/<domain-wheel>.whl
   ```

   Programmatic callers can instead pass the domain object directly with
   `convert_dataset(..., dataset_name="org/dataset", domain=custom_domain,
   wheels=[Path("/path/to/domain.whl")])`.

   The output directory must not already exist unless replacement is deliberate;
   pass `--overwrite` only after inspecting the target. Use repeatable
   `--task-ids` and then `--limit` only to create a physically smaller dataset
   package; missing IDs fail conversion.

6. Inspect the result:

   ```bash
   find /tmp/<harbor-dataset> -type f | sort
   ```

   Confirm that `nemo-memory-datasets convert` reports the expected task count
   and the root contains `dataset.toml`. Each task must contain `task.toml`,
   `environment/Dockerfile`, and one ordered child under `steps/` per source
   step. Each step must contain `instruction.md` and its generated RewardKit
   tests. Tool-backed tasks must also contain the MCP Compose definition and
   initial state files. Each step with a verifier oracle also contains a hidden
   `solution/` directory with `solve.sh` and the generated MCP replay manifest.
   Run these with `agent=oracle memory=none` to exercise the proposed plan
   against the normal verifier. This does not replace qualification's checks
   of outcomes and invariants at step start and step end.

7. Use the converted dataset with your Harbor installation. See the [Harbor conversion guide](../../../docs/evaluation.md#harbor-conversion-and-execution) for task layout, runtime requirements, and validation.
