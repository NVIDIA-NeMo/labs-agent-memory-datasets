# Dataset viewer

A read-only React and TypeScript web application for inspecting generation runs, exploring tasks, reviewing judge feedback and traces, and examining memory dependencies and initial state. It uses Recharts for aggregate analytics, React Flow and Dagre for the dependency graph, Mantine for UI controls, Zod for schema parsing, and Hyparquet for reading Parquet files directly in the browser.

## Run locally

Prerequisites: `uv`, Node.js 22+, and npm.

For your first start, run these commands from the repository root:

```bash
uv sync --frozen
cd applications/dataset-viewer
npm ci
npm run dev -- --port 5200 --strictPort
```

Keep that terminal running and open [http://127.0.0.1:5200/](http://127.0.0.1:5200/). The viewer loads an example dataset (**The Atlas launch**) by default.

For subsequent starts, run from the repository root:

```bash
cd applications/dataset-viewer
npm run dev -- --port 5200 --strictPort
```

Stop the server with **Ctrl+C** in its terminal. Always run on port 5200 with `--strictPort` so an occupied port fails loudly instead of silently choosing another URL (ports 5198 and 5199 are used by the Playwright test suites). If port 5200 is already in use, stop the earlier server and retry.

While developing the UI, Vite hot-reloads React components and CSS automatically and polls for file changes so edits are detected even where native filesystem watchers are unreliable. Changes to `vite.config.ts` and its imported TypeScript backend modules restart Vite automatically; changes to environment variables or the Python backend (`bridge.py` and `viewer_environment.py`) require a manual restart.

## Open datasets and generation runs

Use **Open dataset** in the top bar to open local data in either the local dev server or a hosted static build—no server restart or `DATASET_PATH` configuration is required:

- **Open file…** opens an individual JSON or Parquet file, including a final dataset or an intermediate/rejected stage batch.
- **Open run folder…** opens a generation run directory to load its published dataset (`dataset/output.json` or all sorted `dataset/*.parquet` batches), recorded metrics, and stage artifacts together.
- **Which dataset should I open?** opens a quick guide with concrete file and folder examples and buttons to launch either picker.

To open a dataset or run directory automatically when starting the local dev server, set `DATASET_PATH` (relative paths resolve from `applications/dataset-viewer`, and mounted paths may live outside the repository):

```bash
DATASET_PATH=../../artifacts/my-run npm run dev -- --port 5200 --strictPort
```

`DATASET_PATH` accepts a JSON file, a Parquet file, or a run directory. Reopen a run (or reload if mounted) after generation advances to pick up updated files and metrics. The viewer never modifies files on disk.

### Parquet files

Parquet loading supports nested records and common compression codecs, including Zstandard and Snappy. Integers outside JavaScript's safe integer range are preserved as exact decimal strings rather than rounded numbers.

Parquet files written by Data Designer 0.10 may include a `data_designer.json_storage` metadata contract. The viewer decodes declared JSON-encoded columns and nested fields before inspection while continuing to support legacy object-valued state. Malformed encoded JSON fails with its column and row location. Older Parquet datasets whose earlier writes already introduced null-valued keys or lost state must be regenerated, as decoding cannot recover lost values.

## Explore datasets and generation runs

The viewer uses a unified read-only navigation model with two top-level modes—**Overview** and **Tasks**—plus a full-width **Task Detail** inspector. Run folders with recorded metrics open on **Overview**, multi-row standalone files open on **Tasks**, and single-row datasets open directly on **Task Detail**.

### Overview dashboard

The **Overview** mode surfaces dataset- and run-level aggregate statistics with interactive drill-down into **Tasks**:

- **KPI strip**: summarizes run inputs, accepted yield percentage, discarded count, elapsed run duration (active vs. reused), trace coverage, and qualification outcomes.
- **Pipeline funnel and stage yield**: charts stage-by-stage survival and displays recorded input, forwarded, rejected, and duration metrics from `metrics.json` (with fallback support for legacy `yield-summary.json` and `workflow-metadata.json`). Click any rejection count to jump straight to that stage's discarded rows.
- **Quality gate and judge diagnostics**: aggregates pass rates and average scores per judge criterion from `metrics.json` `quality_metrics.gates` (or computed across loaded rows when run-level gate summaries are absent). Click any criterion pill to filter **Tasks** by that exact gate-qualified criterion.
- **Generation attempts**: reports average attempts per column and recorded row coverage from `attempt_metrics` (falling back to loaded-row averages when absent).
- **Task structure and sampled-input survivorship**: profiles step counts, canonical facts, recalls per fact, checks per step, tool-state vs. response check split, and acceptance survivorship across sampled core and domain facets. Click any facet value to filter **Tasks** to that value.
- **Run metadata and source files**: expand at the bottom of **Overview** to inspect individual stage batches, accepted/rejected Parquet files, filter summaries, and raw metadata JSON.

### Tasks explorer and filtering

The **Tasks** table combines accepted rows with stage rejections when opening a run folder. Whenever accepted rows exist, discarded rows are filtered out by default (with a quick chip showing how many discarded rows are hidden and a one-click toggle to show all). Filter rows by search text, **Row status** (**Accepted**, **Discarded**, **Pending**, **All**), **Rejection stage**, gate-qualified **Judge criterion** (failed, passed, or any score), **Retries**, **Traces**, **Qualification**, and dynamically discovered sampled-input facets, and sort by row order, title, steps, facts, attempts, or status.

### Full-width task inspector, judge feedback, and traces

Clicking any row opens a full-width **Task Detail** view with **← Tasks** navigation, **← Prev / Next →** paging (`[` and `]` shortcuts), a clickable pipeline stage ribbon, and focused sub-tabs:

- **Overview & Steps**: displays rejection alerts (when discarded), sampled inputs, scenario narrative, an interactive left-to-right **Fact-flow graph** (or keyboard-accessible **Dependency matrix** toggle), and a step storyboard pairing the step sequence rail (including blueprint-only, verifier-only, and unmatched verifier steps) with each step's user instruction, memory flow badges, inline judge mentions, and progressive-disclosure accordions for blueprint brief, completion checks, memory probes, and oracle reference calls. External Markdown images are blocked and rendered as alt text.
- **Initial State**: renders collection tables grouped by server with search, pagination, nested values, and explicit empty-collection labels.
- **Judge Feedback**: surfaces complete stage-by-stage judge scorecards (scores, thresholds, full reasoning, and clickable **Jump to Step N** links) for both accepted and discarded rows, alongside retry indicators and direct links to generation and judge traces.
- **Qualification**: appears when qualification metadata or replay evidence (`evidence/candidate-*/report.json`) is present.
- **Raw JSON**: displays the underlying row fields and row-level attempt counts.
- **Traces side panel**: click **Traces (N)** in the task header (or trace buttons in **Judge Feedback** or a step card) to open a non-modal side panel while keeping the storyboard independently scrollable and interactive. The panel discovers all `*__trace` and `*__reasoning_content` columns, groups multi-attempt retry loops, highlights correction turns, pretty-prints JSON payloads with copy actions, and includes **Raw message** and **Raw trace** views.

## Static browser builds

Both hosted static builds and local dev builds support opening JSON/Parquet files and run folders, exploring Overview analytics and Tasks filters, and inspecting task graphs, initial state, judge feedback, qualification reports, and traces—with no backend required. Mounting a path via `DATASET_PATH` requires the local Vite dev server.

To build and preview a static bundle locally from `applications/dataset-viewer`:

```bash
VITE_BASE_PATH=./ npm run build
npx vite preview
```

Deploy the entire `dist/` directory, including `LICENSE` and `THIRD-PARTY-NOTICES.txt`. The build copies the repository license and generates notices from installed package versions, using upstream license files plus the documented [supplemental license texts](third-party-licenses/README.md) for packages that omit them.

## Validation and development

See [Testing the dataset viewer](TESTING.md) for test levels, assertion guidelines, and dependency boundaries. From the repository root (with dev dependencies installed via `uv sync --frozen --group dev`):

```bash
uv run --frozen pytest --no-cov --import-mode=prepend -q applications/dataset-viewer/test_viewer_environment.py
cd applications/dataset-viewer
npm test
npm run build
npx playwright install chromium
npm run test:e2e
npm run test:static
```

- `test_viewer_environment.py` covers custom registry discovery, renamed server keys, ambiguous schemas, missing initial state, and explicit tool selections.
- `npm test` covers schema parsing, Parquet and run-folder loading, judge scorecards, facets, filtering, traces, combined run-entry loading, and local API routes.
- `npm run test:e2e` and `npm run test:static` exercise browser workflows including Overview drill-downs, Tasks filtering, read-only task inspection, dependency graph and matrix navigation, initial state pagination, judge feedback, and non-modal trace inspection.

The local dev server binds to loopback (`127.0.0.1`) and is intended as a local inspection tool.
