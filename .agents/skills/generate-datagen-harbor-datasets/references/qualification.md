# Candidate qualification

Use `nemo-memory-datasets qualify` on an existing dataset directory containing
either `output.json` or Parquet files, not a single file or a generation run
root. It does not regenerate candidates or require generation workflow metadata.
Rows need unique nonempty `input_id` values, `dataset_task` with `task_id`,
`tool_state`, and `verifier`. Candidates without oracle solutions cannot pass.

## Run

Docker must be running and Docker Compose available. Select the same domain and
external `--domain-module` registry used for generation. Supply the
`nemo-memory-datasets` wheel and a wheel for every domain runtime declared with
`WheelBuild`, even if another server uses a prebuilt image. Build development
wheels from the code being validated, or use the exact released wheels under
test. Pass each wheel with its own `--wheel` option.

```bash
uv build --wheel --package nemo-memory-datasets --out-dir /tmp/nemo-wheels

uv run nemo-memory-datasets qualify <candidate-dataset-directory> \
  --domain <domain> \
  --output-dir <qualification-output> \
  --wheel /tmp/nemo-wheels/<nemo-memory-datasets-wheel>.whl
```

For an external domain, add `--domain-module <python.module>:<registry_attribute>`
and its runtime wheels. If any candidate has response checks, also pass
`--judge-model-config <judge-setup.yaml>`. This selects the Harbor response judge,
not a generation model. The setup must use an OpenAI-compatible provider without
custom headers or request bodies. Check the environment variable named by
`provider.api_key` without printing its value. SQL-only checks need no judge
setup. Keep the setup and wheels outside the output directory.

Choose a separate output directory outside the input directory; it must not
contain the input either. `--concurrency` limits active Harbor trials and defaults
to one. Qualification metrics stay local; this command has no W&B tag or logging
options.

## Interpret the result

Each candidate runs in an isolated environment, with steps in order and state
retained across steps. Every outcome must be false at that step's start and true
at its end; invariants must hold at both points. Ordinary response checks must
also pass. Memory probes do not affect acceptance, and untested state changes
do not cause rejection. Passing only establishes that the generated checks pass;
review their coverage separately.

A failed call or check rejects the candidate and skips its remaining steps.
Qualification does not repair plans or replace rejected rows. If no rows are
accepted, it raises an error and the CLI exits with failure without publishing a
dataset. Stop before conversion and inspect rejected rows, metrics, and evidence.
A runtime or judge error stops new trials and prevents an accepted dataset from
being published; active trials may finish and their evidence remains available.

- `dataset/` contains accepted Parquet records ready for `convert`. It is published
  only when at least one row is accepted.
- `input/` preserves copies of the source files; the originals stay unchanged.
- `stage-0-qualification/filter/` contains accepted/rejected rows and their summary.
- `metrics.json` records yield, quality, and duration.
- `evidence/` contains private reports, trials, calls, observations, and snapshots.
  Each row's `qualification.report` is relative to the qualification output root.

Keep the full run directory for diagnosis. Convert `dataset/` with the same domain
and wheels; the private task packages under `evidence/` are not publication
artifacts. Conversion does not filter candidates based on qualification status.

Repeating an unchanged command reuses a compatible completed result. A run with
no accepted rows reports the same error without replaying candidates. Changed
inputs, wheels, or settings require a new output directory or `--overwrite`.
An incomplete or failed run also requires an explicit rerun. Inspect the target
before using `--overwrite`: it replaces that qualification run and its evidence,
without regenerating source candidates.
