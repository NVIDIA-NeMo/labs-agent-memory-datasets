# Test the dataset viewer

This guide applies to `applications/dataset-viewer`. Tests must show which user behavior they protect. Keep the existing file layout. A test count or coverage percentage does not show whether the assertions detect a defect.

## Test levels

| Tests | Purpose | Real dependencies |
| --- | --- | --- |
| `src/*.test.ts` | Check parsing, metrics, judges, facets, filters, traces, and run-entry loading | Application functions and schemas; small substitutes where needed |
| `datasetFiles.test.ts`, `generationFiles.test.ts` | Check dataset files and generation artifacts | Temporary files, JSON, and compressed Parquet |
| `server.test.ts` | Check HTTP routes, Python validation, and provider requests | Local HTTP server, Python bridge, files, and model setup files; replace provider HTTP calls |
| `test_viewer_environment.py` | Check server registration, state, and tool selection | Registry objects and seed schemas; a separate process checks a real registry module import |
| `e2e/viewer.spec.ts`, `e2e/generation.spec.ts`, `e2e/inspector.spec.ts`, `e2e/traces.spec.ts` | Check user actions in the browser | Development server, React components, JSON, and compressed Parquet fixtures |
| `e2e/static.spec.ts` | Check the hosted application | Production build under a URL subpath, browser file and run-folder imports, and Parquet; no backend |

## Assertions

- Verify observable behavior across Overview, Tasks, Task Detail, Judge Feedback, Initial State, and Traces.
- Check gate-qualified filtering, progressive disclosure, keyboard accessibility, and edge rows (partial, rejected, verifier-only, and state-only rows).
- Find browser controls by role or label where possible. Use CSS selectors only where a graph or layout test needs them.
- Combine duplicate checks when one assertion proves both results. Do not remove a test only because it is short.

## Dependency boundaries

Pass test registries to `registered_servers`. Do not replace private registry globals or entries in `sys.modules`. Keep a separate test for the default path that imports a real registry module.

Keep local parsing, validation, serialization, and artifact handling real. Replace unavailable browser APIs at their public boundary. Restore global and environment changes after each test. Do not add an injectable parameter for each internal helper.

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

The viewer CI job runs the Python, TypeScript, production-browser, and development-browser suites. The build also checks TypeScript. Run all viewer suites when changing shared data or inspection behavior.
