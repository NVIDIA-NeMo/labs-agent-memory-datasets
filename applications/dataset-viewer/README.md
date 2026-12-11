# Dataset viewer

A React and TypeScript web application for inspecting generation runs and editing generated task datasets. It uses React Flow and Dagre for the dependency graph, Mantine for forms and dialogs, Zod for browser-side validation, and Hyparquet for reading Parquet files directly in the browser.

## Run locally

Prerequisites: `uv`, Node.js 22+, and npm.

For your first start, run these commands from the repository root:

```bash
uv sync --frozen
cd applications/dataset-viewer
npm ci
npm run dev -- --port 5200 --strictPort
```

Keep that terminal running and open [http://127.0.0.1:5200/](http://127.0.0.1:5200/). The viewer loads an editable example dataset (**The Atlas launch**) by default.

For subsequent starts, run from the repository root:

```bash
cd applications/dataset-viewer
npm run dev -- --port 5200 --strictPort
```

Stop the server with **Ctrl+C** in its terminal. Always run on port 5200 with `--strictPort` so an occupied port fails loudly instead of silently choosing another URL (ports 5198 and 5199 are used by the Playwright test suites). If port 5200 is already in use, stop the earlier server and retry.

While developing the UI, Vite hot-reloads React components and CSS automatically and polls for file changes so edits are detected even where native filesystem watchers are unreliable. Changes to `vite.config.ts` and its imported TypeScript backend modules restart Vite automatically; changes to environment variables or the Python backend (`bridge.py` and `viewer_environment.py`) require a manual restart.

## Open and save datasets

Use **Open dataset** in the top bar to open local data in either the local dev server or a hosted static build—no server restart or `DATASET_PATH` configuration is required:

- **Open file…** opens an individual JSON or Parquet file, including a final dataset or an intermediate/rejected stage batch.
- **Open run folder…** opens a generation run directory to load its published dataset (`dataset/output.json` or all sorted `dataset/*.parquet` batches), recorded metrics, and stage artifacts together.
- **Which dataset should I open?** opens a quick guide with concrete file and folder examples and buttons to launch either picker.

To open a dataset or run directory automatically when starting the local dev server, set `DATASET_PATH` (relative paths resolve from `applications/dataset-viewer`, and mounted paths may live outside the repository):

```bash
DATASET_PATH=../../artifacts/my-run npm run dev -- --port 5200 --strictPort
```

`DATASET_PATH` accepts a JSON file, a Parquet file, or a run directory. Reopen a run (or reload if mounted) after generation advances to pick up updated files and metrics.

### JSON saving, exports, and recovery

Editable JSON datasets may be a single task object, an array of rows, or a `{ "rows": [...] }` envelope. The viewer preserves the original wrapper shape and any unknown row metadata. Each editable row requires both `blueprint` and `dataset_task`.

- **Save dataset** writes edits directly back to the original JSON file using the browser's File System Access API (in both local and hosted builds). Before writing, the viewer checks edited tasks with browser-side validation rules, verifies that the target file matches what you opened and has not changed on disk, and verifies the written contents afterward. The browser may ask you to grant write permission or reselect the original JSON file, then reuses that file handle for later saves in the same tab. Saving from the UI does not call backend Python validation.
- **Download JSON** exports the current editor contents as a `.edited.json` copy whenever direct browser saving is unavailable, when editing a read-only Parquet dataset, or when saving an incomplete draft.
- **Abandon all changes** restores every task to the last opened or saved version after confirmation, clearing undo/redo history, unapplied JSON form fields, and recovered pending edits without modifying the file on disk.

The top bar shows the opened dataset name consistently across both views. The action toolbar at the top of **View & Edit Dataset** shows **Unsaved edits**, **Saved**, or **Source not linked** next to **Save dataset**, including when the Inspector is collapsed.

Pending edits are saved in tab-local `sessionStorage` so they recover after a page reload whenever browser storage is available. You may need to grant native file write permission again after reloading.

### Parquet files

Parquet loading supports nested records and common compression codecs, including Zstandard and Snappy. Parquet sources stay read-only in place—the original file is never modified, and edits export through **Download JSON**. Integers outside JavaScript's safe integer range are exported as exact decimal strings rather than rounded numbers.

Parquet files written by Data Designer 0.10 may include a `data_designer.json_storage` metadata contract. The viewer decodes declared JSON-encoded columns and nested fields before inspection and editing so JSON downloads contain logical values, while continuing to support legacy object-valued state. Malformed encoded JSON fails with its column and row location. Older Parquet datasets whose earlier writes already introduced null-valued keys or lost state must be regenerated, as decoding cannot recover lost values.

## View and edit datasets

The **View & Edit Dataset** tab lets you edit tasks visually and manage their tool environment.

- **Fact flow graph**: teal nodes are task steps and amber nodes are canonical memory facts. Arrows represent **establishes** and **recalls**, so each shared fact appears once.
- **Inspector**: select a step to read its formatted instruction, completion checks, memory probes, and reference solution. Select a fact to read its text, the step where it is established, and the steps where it is recalled; click any step reference to jump to it. Blueprint summaries and key details remain in **Generation Pipeline Details**.
- **Editing fields**: click **Edit** in the Inspector header to change a step's name, instruction, or checks, or a fact's text, writer, and readers. Text edits stage immediately; JSON fields (**Checks JSON** and **Initial state**) are committed with their **Apply** buttons. Click **Read view** to return to the formatted display.
- **Memory dependencies**: drag the right port of a step or fact to a later step, or click **+ Memory dependency**, to reuse an existing fact from that writer or define a new one. Removing a reader removes that edge; deleting a fact removes all of its edges.
- **Step sequence**: reorder steps in the left sidebar independently of graph layout. Reordering preserves step and workload IDs, keeps verifiers aligned, remaps fact step indices, and preserves existing step metadata (such as timestamps in older exports). To move a reader before its writer, update the dependencies first.
- **Adding and removing steps**: click **+ Add step** and supply a name, instruction, summary, at least one earlier memory fact, and at least two completion checks. The viewer creates IDs, blueprint briefs, and memory probes together. Removing a step also removes its verifier entry, facts it establishes, and references to those facts (at least two steps must remain, and undo restores the removal).
- **Undo and redo**: covers graph, environment, and instruction edits. **Cmd/Ctrl+Z** and **Shift+Cmd/Ctrl+Z** work outside text fields, while text fields keep native undo.

Blueprint references and memory probes stay synchronized with canonical facts. Existing probe descriptions may paraphrase facts; validation checks their IDs and read/write roles without requiring identical wording. Existing checks, oracle calls, earlier generation outputs, and quality scores are preserved as historical data—edits do not rerun generation, regenerate checks, or replay oracles, so review modified tasks before running them. Use the Python package separately for full package-level validation.

### Task environment and domain discovery

The **Task environment** tab selects registered MCP servers and individual tools shared across all steps (tool discovery requires the local dev server). Newly enabled servers require valid initial state—expand **State JSON schema** to author it. Disabling a server retains its seed data so you can undo or re-enable it later. Checks and oracle calls referencing disabled servers or tools must be updated; a step's existing oracle can be cleared in the step Inspector.

Task environment selections are stored as viewer metadata (`dataset_task.environment`); the Harbor converter and MCP runtime do not currently enforce them.

By default, the viewer discovers MCP server definitions from all registered domains and uses each task's `tool_state` keys as its default active servers (explicit `dataset_task.environment` selections take precedence, and a task with neither starts with no selected servers). You can open datasets from different domains in the same session.

Use these `VIEWER_` environment variables to customize discovery:

- `VIEWER_DOMAIN_MODULE=your_package.registry:DOMAIN_REGISTRY` loads a custom domain registry.
- `VIEWER_DOMAIN=your-domain-name` restricts discovery to one domain (also required if two domains register colliding server names) and uses its servers as defaults for tasks without state.
- `VIEWER_SERVER_MAP='{"old-instance":"registered-server"}'` maps older or renamed `tool_state` keys to registered server names when schema matching is ambiguous. When a renamed key matches exactly one registered seed schema, the viewer resolves it automatically while preserving the original key and data on save. Unknown or invalid state requires loading its registry or fixing the state; always confirm that schema-matched tools still have the intended behavior for historical datasets.
- `VIEWER_PYTHON` overrides the default repository `.venv/bin/python` used by the Python bridge.

## Inspect generation runs

The **Generation Pipeline Details** tab provides read-only inspection of generation runs, stage outputs, quality gates, and traces. Opening partial rows (including scenario-only and rejected candidates) or a source with no editor-compatible final rows opens directly in **Generation Pipeline Details** with **View & Edit Dataset** disabled; incomplete rows are never silently dropped or replaced with example data.

Switching to **Generation Pipeline Details** preserves pending edits, undo/redo history, and unapplied Inspector fields in **View & Edit Dataset**. When opening a run folder, only the published dataset loads into the editor—selecting a stage artifact never replaces it. Standalone files containing editor-compatible rows can also be edited in **View & Edit Dataset**.

### Yield metrics and generation attempts

- **Stage yield**: displays recorded overall and per-stage yield, input, forwarded, and rejected counts, and stage durations from `metrics.json` (with fallback support for legacy `yield-summary.json` and `workflow-metadata.json`). Missing metrics are shown as unavailable and are never inferred from an accepted-only file. Click a red rejection count in the stage table to filter directly to that stage's rejected rows.
- **Generation attempts**: shows average attempts per column and how many rows have recorded counts. Runs with `attempt_metrics` in `metrics.json` use that run-level report, counting each column at its first stage including persisted rejected candidates. Older runs and standalone files show averages for the loaded rows with that scope labeled. Row filters do not change these averages.
- **Row attempts**: shows each column's attempt count for the selected row, even when traces are absent. Trace modals also display the producing column's count (named server or oracle traces share their parent column's count). Counts come from `<column>__attempts` and include initial generation, corrections, and restarts; missing or invalid values are marked unavailable and excluded from averages.

### Synthesized rows, content tabs, and traces

Opening a run combines published rows with rejected candidates from every stage. Runs without a packaged `dataset/` show their latest stage output and recorded rejections without marking rows that lack a recorded outcome as successful. Filter rows by **Row status** (**All**, **Successful**, **Rejected**) and **Rejection stage**. Rejected rows show the rejecting stage, failed criteria, scores, and explanations above the content.

Content tabs display green checks for accepted content, red crosses for rejected content, and gray dashes when no outcome is recorded. **All row fields** retains the original row JSON for debugging.

- **Scenario**: renders scenario text as Markdown.
- **Blueprint**: displays numbered step briefs, key details, and the facts each step establishes or recalls, alongside a **Memory dependencies** panel linking each fact to its writer and reader steps. Steps referenced in a blueprint rejection are highlighted with the judge's explanation and jump buttons.
- **Task**: displays numbered steps and user instructions. Steps referenced in a task rejection are highlighted with the judge's explanation; use **Jump to step** to navigate directly to them.
- **Initial state**: shows collection tables grouped by server with search and pagination, including fields across every record, keeping nested values visible in table cells, and explicitly labeling empty collections.
- **Verifier**: summarizes completion checks, memory probes, and oracle calls by step. Select a step to inspect its instruction, expected response checks, tool-state queries, store/recall probes, ordered reference calls and arguments, and reference response. Missing or unmatched step entries and malformed oracle argument JSON are called out explicitly.

Each content tab shows **View traces** when matching `__trace` columns are present (generate datasets with `--trace` to retain pipeline traces; the viewer only shows traces stored in the opened artifact). Single-trace tabs display the conversation directly, while multi-trace tabs provide sub-tabs for generation, judges, environment servers, checks, and per-step oracles. Messages appear in recorded order with roles, content, reasoning, tool calls, and tool results; system and user prompts start collapsed and expand when clicked. Each conversation identifies its source column and includes **Raw message** and **Raw trace** views for inspecting original data, unsupported content blocks, and empty or malformed traces. Trace inspection also works for partial rows that contain traces without component output.

Expand **Run metadata and source files** at the bottom of the view to inspect individual stage batches, accepted/rejected Parquet files, filter summaries, and raw metadata JSON.

## LLM-assisted step drafting

To enable LLM-assisted drafting in **+ Add step**, supply a model-setup YAML with an OpenAI-compatible provider endpoint, model name, and an environment-variable name in `provider.api_key` (see [model configuration](../../docs/generation.md#model-configuration)). From `applications/dataset-viewer`:

```bash
VIEWER_MODEL_CONFIG=/absolute/path/model.yaml npm run dev -- --port 5200 --strictPort
```

Export the credential environment variable named in your YAML before starting, and keep secrets out of YAML files and `VITE_` variables. Relative `VIEWER_MODEL_CONFIG` paths resolve from the repository root. Edits to the YAML file take effect on the next request; restart the server after changing environment variables.

Sampling settings, token limits, timeouts, provider headers, and `extra_body` are forwarded to the provider, while the viewer supplies the drafting prompt and JSON response format. If `VIEWER_MODEL_CONFIG` is unset, `VIEWER_LLM_BASE_URL`, `VIEWER_LLM_MODEL`, and `VIEWER_LLM_API_KEY` (falling back to `NGC_INFERENCE_API_KEY`) work as fallback settings; `VIEWER_MODEL_CONFIG` takes precedence.

In **+ Add step**, select at least one earlier memory fact, write the step instruction, and click **Help draft metadata with LLM**. Only that explicit action sends the instruction, preceding step instructions, selected facts, and enabled tool inventory to the configured provider. The proposal fills the editable form fields so you can review and refine them before clicking **Review complete · insert step**. Malformed responses are rejected, and drafting never invents oracle calls, SQL, or initial state.

## Static browser builds

Both hosted static builds and local dev builds support opening JSON/Parquet files and run folders, inspecting generation runs and traces, editing graphs, undo/redo, in-place browser file saves, and **Download JSON** exports. MCP tool catalog discovery and `DATASET_PATH` mounting require the local Vite dev server and Python environment. LLM drafting is enabled whenever `/api/capabilities` reports a configured provider, independently of build mode; static deployments without that API keep all manual authoring features available.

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
- `npm test` covers graph edits, schema validation, Parquet and run-folder loading, draft recovery, save conflict handling, and local API routes (including Python validation and the LLM provider boundary).
- `npm run test:e2e` and `npm run test:static` exercise browser workflows including graph editing, export, undo/redo, step reordering, task environments, generation and trace inspection, LLM draft review, pending-edit recovery, and repeated in-place saves.

The local dev server binds to loopback (`127.0.0.1`) and is intended as a local authoring tool.
