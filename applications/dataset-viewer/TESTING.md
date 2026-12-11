# Test the dataset viewer

This guide applies to `applications/dataset-viewer`. Tests must show which user behavior they protect. Keep the existing file layout. A test count or coverage percentage does not show whether the assertions detect a defect.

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

Pass test registries to `registered_servers`. Do not replace private registry globals or entries in `sys.modules`. Keep a separate test for the default path that imports a real registry module.

Keep local parsing, graph edits, validation, serialization, and artifact handling real. Replace external provider calls and unavailable browser APIs at their public boundary. Restore global and environment changes after each test. Do not add an injectable parameter for each internal helper.

The native file helper replaces the operating system picker. It buffers writes until `close()` and discards pending data on `abort()`. Its successful saves use real files. Unit tests cover rejected writes, close failures, denied permission, and incorrect saved content. These substitutes do not test the browser's native permission dialog or operating system file guarantees. Check those manually when changing native file access.

The browser tests do not call a live model. They test the request and review flow, not the quality of generated text.

## Run checks

Use Node.js 22 or later. Install the Python project from the repository root:

```sh
uv sync --frozen --group dev
uv run python -m pytest --no-cov --import-mode=prepend -q applications/dataset-viewer/test_viewer_environment.py
cd applications/dataset-viewer
npm ci
npm test
npm run build
npx playwright install chromium
npm run test:static
npm run test:e2e
```

The dataset viewer workflow runs on pull requests and pushes to `main` when files in `applications/dataset-viewer/` or `src/`, `pyproject.toml`, `uv.lock`, or the viewer workflow change. Python source and dependency changes are included because the local backend imports the package. Manual workflow dispatch always runs both viewer jobs.

A separate CI job scans `package-lock.json` with Trivy 0.76.2, including development dependencies, and fails on any reported vulnerability. To run the same scan locally from the repository root after installing Trivy:

```sh
trivy fs --scanners vuln --include-dev-deps --exit-code 1 --disable-telemetry applications/dataset-viewer/package-lock.json
```

The viewer CI job runs the Python, TypeScript, production-browser, and development-browser suites. The build also checks TypeScript. Run all viewer suites when changing shared data or save behavior.

For a focused test edit, first run its test file. Then make a temporary defect in the protected code and confirm that the test fails for the expected reason. For example, insert an incorrect summary or bypass saved-file verification. Restore the code after the check. Record the defect and result in the merge request; do not keep a second test that only checks the first test.
