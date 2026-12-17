# Test the dataset viewer

Use this guide when testing `applications/dataset-viewer`. Keep the existing file layout and make sure every test shows which user behavior it protects—treat test counts and coverage percentages as diagnostics rather than targets.

## Test levels

| Tests | Purpose | Real dependencies |
| --- | --- | --- |
| `src/*.test.ts` | Check edits, parsing, metadata, recovery, and file operations | Application functions and schemas; small browser API substitutes where needed |
| `datasetFiles.test.ts`, `generationFiles.test.ts` | Check saved data and generation artifacts | Temporary files, JSON, and compressed Parquet |
| `server.test.ts` | Check HTTP routes, Python validation, and provider requests | Local HTTP server, Python bridge, files, and model setup files; replace provider HTTP calls |
| `test_viewer_environment.py` | Check server registration, state, and tool selection | Registry objects and seed schemas; a separate process checks a real registry module import |
| `e2e/viewer.spec.ts`, `e2e/generation.spec.ts` | Check user actions in the browser | Development server, React components, files, and Python bridge; replace LLM responses in the draft review test |
| `e2e/static.spec.ts` | Check the hosted application | Production build under a URL subpath, browser imports, exports, and Parquet; no backend |

## Assertions

- Check the result of each important edit. For example, insert a step, export JSON, and compare its instruction, summary, key details, checks, and memory references.
- Compare saved data with expected data. Check that a failed save preserves the original file and the source snapshot when the operation has not committed.
- Give metadata a distinct value for each object. After a reorder, check that it stays with the same step or fact ID. Counts alone cannot detect misplaced metadata.
- Use the application validator as an extra check. Also compare explicit expected values: the validator can accept an internally consistent result with incorrect content.
- Find browser controls by role or label where possible. Use CSS selectors only where a graph or layout test needs them.
- Check prompt inputs and required request fields. Do not fix incidental prompt prose in an assertion. Keep the lowercase `json` check required by the provider.
- Combine duplicate checks when one assertion proves both results. Do not remove a test only because it is short.

## Dependency boundaries

Pass test registries to `registered_servers` instead of replacing private registry globals or `sys.modules` entries, and keep a separate test for the default path that imports a real registry module.

Keep local parsing, graph edits, validation, serialization, and artifact handling real, replacing only external provider calls and unavailable browser APIs at their public boundary (without adding an injectable parameter to every internal helper), and restore any global or environment changes after each test.

The native file helper replaces the OS file picker—buffering writes until `close()`, discarding pending data on `abort()`, and writing real files on success—while unit tests cover rejected writes, close failures, denied permissions, and mismatched saved content. Because these substitutes can't exercise the browser's native permission dialog or OS file guarantees, check those manually when changing native file access.

Browser tests don't call a live model; they verify the request and review flow rather than generated text quality.

## Run checks

Use Node.js 22 or later. Install the Python project from the repository root and run the viewer suites:

```bash
uv sync --frozen --group dev
uv run --frozen pytest --no-cov --import-mode=prepend -q applications/dataset-viewer/test_viewer_environment.py
cd applications/dataset-viewer
npm ci
npm test
npm run build
npx playwright install chromium
npm run test:static
npm run test:e2e
```

The dataset viewer CI workflow runs the Python, TypeScript (checked during `npm run build`), production-browser, and development-browser suites on pull requests and pushes to `main` whenever `applications/dataset-viewer/`, `src/`, `pyproject.toml`, `uv.lock`, or the workflow changes (since the local backend imports the Python package), and always runs both viewer jobs on manual dispatch. Run all viewer suites locally when changing shared data or save behavior.

A separate CI job scans `package-lock.json` (including development dependencies) with Trivy and fails on any reported vulnerability. To run the same scan locally from the repository root after installing Trivy:

```bash
trivy fs --scanners vuln --include-dev-deps --exit-code 1 --disable-telemetry applications/dataset-viewer/package-lock.json
```

For a focused test edit, run its test file first, then introduce a temporary defect in the protected code (such as an incorrect summary or bypassed saved-file verification) to confirm the test fails for the expected reason before restoring the code. Note that mutation check in your pull request rather than keeping a meta-test.
