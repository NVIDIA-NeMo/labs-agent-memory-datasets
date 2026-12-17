# Agents

## Repository

This repository is a standalone `uv` project for `nemo-memory-datasets`, a Python library and CLI for synthetic stateful dataset generation, MCP tool servers, and Harbor conversion.

- `src/nemo_memory_datasets/`: package implementation and bundled resources.
- `tests/`: unit tests, contract tests, and fixtures.
- `applications/dataset-viewer/`: dataset viewer; see its README and TESTING.md. To start it, run `uv sync --frozen` from the repository root, then run `npm ci` and `npm run dev -- --port 5200 --strictPort` from the application directory. Open `http://127.0.0.1:5200/` and keep the server running while using the viewer.
- `scripts/`: development and inspection utilities.
- `.agents/skills/`: reusable agent skills for domain authoring, Data Designer, generation, qualification, conversion, matched generation experiments, and documentation editing. Read the relevant `SKILL.md` before using its workflow.
- `README.md` and `docs/`: usage and authoring documentation.
- `fern/`: Fern documentation site configuration that publishes `docs/`; read `fern/README.md` before previewing, checking, or changing the site, its navigation (`docs/index.yml`), or the docs workflows.

## Working Style

- Keep changes focused and preserve unrelated work. Prefer the smallest implementation that proves the intended behavior.
- Follow [the documentation style guide](docs/style-guide.md) when writing or editing documentation. Keep prose paragraphs on one source line in Markdown files and prompt strings. Preserve line breaks that define paragraphs, lists, tables, code blocks, or required output structure.
- Aim for fewer than 1,200 added lines per pull request. Treat 2,000+ added lines as a signal to split independently mergeable work.
- Do not retain tests whose only purpose is asserting that removed fields or behavior remain deleted; use those checks temporarily while making a change.
- Verify changes with concrete evidence and report what was run.
- Never commit secrets or incidental generated artifacts. Use caller-supplied model configuration and provider-neutral examples.
- Create a feature branch before changing files. Keep commits focused and independently reviewable. Do not push branches or open pull requests without explicit user authorization for that action.

## Development and Validation

Run commands from this repository's root:

```bash
uv sync --frozen --group dev
uv run --frozen pre-commit run --all-files
uv run --no-sync pytest
uv build
```

Run checks appropriate to the change. Documentation-only changes generally need link and content review rather than a full test run. Keep `uv.lock` consistent with `pyproject.toml`; run `uv lock` when dependencies or dependency groups change. GitHub Actions tests Python 3.12 and 3.13. Docker qualification is opt-in through `NEMO_QUALIFICATION_WHEEL`; model-backed runs require an explicitly selected provider configuration and credentials.

## Testing

Follow [the testing strategy](docs/development.md) for this library. Use explicit dependencies at external boundaries. New unit tests must not patch implementation details. Test observable behavior, restore changed state, and keep local integration checks for production wiring.

## Domain Authoring

Put simplified tutorial domains for teaching under `src/nemo_memory_datasets/domains/example/<slug>/` and other bundled domains under `src/nemo_memory_datasets/domains/<slug>/`. Register their definitions in `nemo_memory_datasets.registry:DOMAIN_REGISTRY`. Keep domain-specific MCP servers in the domain's adjacent `tool_servers/` package; put reusable servers in `src/nemo_memory_datasets/tool_servers/`.

A domain exports a `DomainDefinition` containing input columns, scenario guidance, and MCP server definitions, with task and verifier guidance when needed. Keep domain-specific behavior in the domain; the shared generation pipeline owns the common task shape and workflow. Keep raw seed parsing and normalization separate from generation, and document normalized seed fields.

Custom packages may expose their own `DomainRegistry` through an explicit `--domain-module package.registry:DOMAIN_REGISTRY` reference. Read `docs/tutorial.md` for the worked example, `docs/domains.md` for domain and state-store contracts, and `docs/evaluation.md` for conversion contracts before changing these interfaces. Add focused domain and tool tests alongside changes.

## Release Notes

Load the [github-release skill](.agents/skills/github-release/SKILL.md) when drafting release notes or preparing or publishing a GitHub release.

## Network Access

Data generation and model-backed verification use the provider endpoint explicitly selected by the caller's model or judge configuration. Use its configured environment-variable name for credentials and never hard-code credentials in model configuration files. W&B logging is opt-in through the `wandb` extra and `--wandb`; when enabled it may call `https://api.wandb.ai` and `https://wandb.ai`. Generated tasks may use task-specific public websites when `allow_internet = true`.
