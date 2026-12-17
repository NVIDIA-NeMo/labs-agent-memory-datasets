# Develop the package

Use this guide when changing `nemo-memory-datasets` itself. For custom domain and tool-server contracts, see [domains](domains.md). Read the [contribution requirements](../CONTRIBUTING.md) before submitting changes, and follow the [documentation style guide](style-guide.md) when adding or editing documentation.

This strategy applies to `nemo-memory-datasets`. Paths below are relative to this repository root.

Tests must show which behavior they protect. Use explicit dependencies to control external effects. Keep validation, serialization, and local artifact handling real when those operations are the subject of the test.

- [Test types](#test-types)
- [Dependency rules](#dependency-rules)
- [Assertions and fixtures](#assertions-and-fixtures)
- [Run tests](#run-tests)
- [Review and enforcement](#review-and-enforcement)
- [Semantic evaluations](#semantic-evaluations)

## Test types

| Type | Purpose | Dependencies |
| --- | --- | --- |
| Unit | Check one decision or cohesive behavior. | Use explicit inputs and small injected collaborators. Do not use network services or launch processes. |
| Integration | Check that components work together. | Use real temporary files, databases, parsers, SDK contracts, or generated artifacts. Replace external services at their boundary. |
| End-to-end or evaluation | Check a deployed workflow or the quality of generated content. | Use Docker, model inference, or live services only in an explicit job. |

A contract test is an integration test that checks compatibility with a downstream consumer, such as loading a generated task in Harbor. Classify tests by their behavior and dependencies rather than how many functions they call—a test can exercise several local helpers and still be a unit test.

Organize Python tests under `tests/unit/`, `tests/integration/`, and `tests/e2e/` (with reusable input files under `tests/fixtures/`). Because CI selects suites strictly by directory, split any module that mixes test types, place shared fixtures in the nearest `conftest.py`, and avoid per-test type markers.

```text
tests/
├── unit/
│   └── test_schemas.py
├── integration/
│   └── test_generation_api.py
├── e2e/
│   └── test_qualification_docker.py
└── fixtures/
```

For example, a test that checks one schema constraint belongs in `unit/`, a test that creates and reloads a dataset belongs in `integration/`, and a test that launches Docker belongs in `e2e/`.

## Dependency rules

- Construct production dependencies at the public entry point. Pass them to the code that uses them.
- Use a callable for one operation. Use a small typed protocol when a collaborator has several operations.
- Inject external clients, workflow execution, and process launch. Pass paths and settings as values.
- Do not add a dependency container or an injectable parameter for every internal helper.
- Do not patch implementation details in new unit tests. Do not replace modules in `sys.modules` to satisfy imports.
- In boundary tests, a scoped environment change or fault injection can be useful. Restore all changed state. Record the reason for any implementation patch exception.
- CLI integration tests may use reusable, function-scoped patch fixtures for workflow execution and publication. Keep parsing, domain/model loading, and artifact handling real when those operations are under test. Patch the command module's binding, use `autospec=True`, and restore it after each test. Environment-loader patches are limited to checking call order. This exception keeps CLI command functions independent of test configuration.
- Test doubles must accept the real arguments and return realistic results. Prefer a small explicit fake to a permissive mock tree. Check the real interface in a contract test when drift would matter.
- Keep one integration check for production wiring after an injection refactor.

### Dependency example

Both examples check the same behavior: publishing a summary sends its text and returns the delivery receipt. The `summaries` and `delivery` modules below are illustrative.

Bad: `publish_summary` imports its dependency, so the test must replace the module's `send` binding. The test knows where that dependency is stored and mutates shared module state.

```python
# summaries.py
from delivery import send


def publish_summary(summary):
    return send({"text": summary})


# test_summaries.py
from summaries import publish_summary


def test_publish_summary_sends_the_summary(monkeypatch):
    sent = []

    def send(payload):
        sent.append(payload)
        return "receipt-123"

    monkeypatch.setattr("summaries.send", send)
    receipt = publish_summary("3 tasks completed")

    assert sent == [{"text": "3 tasks completed"}]
    assert receipt == "receipt-123"
```

Good: pass the same send callable explicitly. The test uses the same input and assertions without replacing a module binding. Production supplies the real client's method at the entry point.

```python
# summaries.py
def publish_summary(summary, *, send):
    return send({"text": summary})


# test_summaries.py
from summaries import publish_summary


def test_publish_summary_sends_the_summary():
    sent = []

    def send(payload):
        sent.append(payload)
        return "receipt-123"

    receipt = publish_summary("3 tasks completed", send=send)

    assert sent == [{"text": "3 tasks completed"}]
    assert receipt == "receipt-123"
```

For dataset generation, inject workflow execution but keep cleanup and packaging real. Put that filesystem test in `tests/integration/` and check the saved rows and retained files.

## Assertions and fixtures

Tests verify code correctness rather than model behavior. Assert return values, persisted state, helpful errors, or required calls on an external boundary: round-trip tests should check all relevant fields, cleanup tests should check both retained and removed files, and failure tests should check the resulting state after the error.

Keep fixture builders local until multiple suites need them, use the smallest valid input for each case, and avoid large default fixtures with hidden options. Write real JSON, Parquet, or SQLite files whenever the test claims that format works.

Delete tests that only repeat constants, count unrelated assets, or assert that removed code stays deleted, while keeping broader tests that cover real integration or recovery behavior. Treat coverage and test counts as diagnostics rather than targets.

### Assertion example

Bad: checking that the reloaded object exists does not detect lost fields.

```python
def test_round_trip(task):
    restored = DatasetTask.model_validate_json(task.model_dump_json())

    assert restored
```

Good: compare all relevant data. Use an ordered task with distinct user turns so the test can detect a serialization loss.

```python
def test_round_trip(task):
    restored = DatasetTask.model_validate_json(task.model_dump_json())

    assert restored == task
```

A cleanup test should create both a file to keep and a stale file to remove, run the real cleanup, then check both paths.

### Prompt tests

Run the stage with a fake or autospecced external `ModelClient`. Keep Data Designer's renderer, response recipes, serialization, and validators real. Capture the requests sent to the client to check what the generator and judge receive.

- Compare complete relevant context in its intended section, including supplied scenarios, blueprints, tasks, state, and rendered guidance. Build expected values from test inputs, independently of the production prompt formatter.
- Decode structured sections and compare dictionaries or lists. Use JSON parsing for JSON and `ast.literal_eval` for Python literals. Normalize MCP tool payloads to `mcp.types.Tool` and compare the complete registered tool specifications, including argument schemas.
- Check generator, judge, and retry requests separately when applicable. Verify that each stage receives the correct guidance and that retries receive the expected feedback.
- Include supplied values that contain literal Jinja text, such as `{{ literal_note }}`, and check that rendering preserves those values. A blanket assertion that no Jinja markers remain would reject valid data.
- Locate structured context with an explicit label and use the data format to find its end. Do not infer data boundaries from blank lines or appended response-format instructions. Keep extraction helpers small. Share helpers used by multiple modules in `tests/prompt_helpers.py`; keep stage-specific helpers local.

Do not freeze prompt prose unless the exact text is a contract. A heading or short schema fragment alone does not prove that the complete context reaches the model. Keep workflow assembly tests focused on stage configuration, column dependencies, models, and filters.

Use [semantic evaluations](#semantic-evaluations) to assess whether models follow the instructions and produce good output.

## Run tests

Use Python 3.12 or 3.13. From the repository root, install the locked dependencies and run this library's offline tests:

```sh
uv sync --frozen --group dev
uv run --no-sync pytest tests/unit tests/integration
```

Pass either directory for a focused run. To avoid coverage output during diagnosis, use `uv run --no-sync pytest --no-cov <path>`.

Run Docker qualification explicitly from the repository root after configuring Docker and building the library wheel. The wheel includes the bundled tutorial domain and SQL evaluator.

`NEMO_QUALIFICATION_WHEEL` supplies the wheel path and enables Docker trials. If the variable is unset, pytest skips the Docker test. Set the variable to the wheel file produced by the build command:

```sh
uv build --wheel --out-dir dist
NEMO_QUALIFICATION_WHEEL=/absolute/path/to/nemo_memory_datasets.whl \
uv run --no-sync pytest tests/e2e
```

Model-backed evaluations require an explicit run with their dependencies configured. Generated Harbor task verifiers run through Harbor. Neither belongs in the default offline suite.

## Review and enforcement

When adding or changing a test, state what defect it catches and verify its scope, dependency boundary, assertions, state isolation, and CI directory. Preserve coverage of meaningful behavior during refactors.

CI runs `tests/unit/` and `tests/integration/` as separate jobs on every pull request, dumping thread stacks if a test hangs for 60 seconds, timing out after 20 minutes, and archiving JUnit reports.

Semgrep rules in `.semgrep/rules/` enforce repository conventions in both pre-commit and CI:

- **What is checked:** SPDX headers in Python, TypeScript, TSX, and application HTML and CSS, plus test directory layout, implementation patches, and process-state mutations in unit tests.
- **Autofix:** The `semgrep` pre-commit hook runs `semgrep scan` with `--autofix` enabled (`uv run --frozen pre-commit run semgrep --all-files`), automatically fixing supported issues in place—such as inserting missing required SPDX headers—while flagging existing license notices or incomplete SPDX metadata for manual review. When the hook modifies files, review the diff and rerun it to confirm a clean pass.
- **Rule tests:** The `semgrep-tests` hook (`uv run --frozen pre-commit run semgrep-tests --all-files`) validates the rules and their expected autofix output against the fixtures in `.semgrep/tests/`.
- **Scan scope:** `.semgrepignore` overrides Semgrep's default test exclusions so `tests/` is scanned, while excluding `.semgrep/` from the main scan so intentionally invalid rule fixtures only run under `semgrep --test`.

Existing integration boundary exceptions use `# nosemgrep: test-implementation-patch` directly above the affected call with a comment explaining why; any new suppression needs a clear reason and review, and should be removed once the patch is gone. Don't suppress violations in unit tests—pass settings and collaborators explicitly instead. Scoped environment changes are allowed in integration tests.

Because Semgrep catches common pytest, `unittest.mock`, and `pytest-mock` patch forms statically rather than proving a test has no side effects, still review renamed helpers, direct global assignments, and pytest collection changes carefully. Inline suppressions are reviewed in place with no separate exception registry.

For high-risk behavior, run a targeted mutation check—for example, temporarily drop serialized checks and verify the round-trip test fails—and note the check in your pull request rather than keeping a meta-test.

## Semantic evaluations

Offline tests validate schemas, prompt inputs, and gate decisions against fixed judge scores; they don't measure judge accuracy or generated task quality. Use the calibration workflow with labeled cases for semantic evaluation, recording the model setup, case set, expected labels, and observed decisions separately from pytest results. Static examples in `tests/fixtures/` are compatibility fixtures, not semantic quality benchmarks.
