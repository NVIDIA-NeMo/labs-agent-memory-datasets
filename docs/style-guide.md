# Documentation style guide

Write documentation for `nemo-memory-datasets` the way an engineer explains a tool to a teammate: direct, concrete, and focused on what the reader is trying to do. Use this guide alongside [package development](development.md) and the [Fern site README](../fern/README.md) whenever you add or edit documentation.

- [Voice and tone](#voice-and-tone)
- [Caveats, disclaimers, and repetition](#caveats-disclaimers-and-repetition)
- [Structure and scannability](#structure-and-scannability)
- [Code, examples, and quickstarts](#code-examples-and-quickstarts)
- [Open-source durability and repository hygiene](#open-source-durability-and-repository-hygiene)
- [Markdown and Fern formatting](#markdown-and-fern-formatting)
- [Pre-PR review checklist](#pre-pr-review-checklist)

## Voice and tone

- **Use plain developer language in second person (`you`).** Prefer concrete verbs (`remember`, `reuse`, `check`, `compare`, `leak`, `skip`, `replay`) over academic or compliance phrasing (`establish`, `consequential dependency`, `substantive work`, `recognizable new invocation`, `defensible opportunity`, `account for other persistence channels`).
- **Lead with the goal or motivation.** Explain *why* a concept or feature exists before showing its API or rules. Avoid opening a section with a defensive hook or jumping straight into mechanics without context.
- **Keep prose natural, not staccato.** Vary sentence length and connect related ideas with normal transitions (`because`, `so`, `unless`, `while`). Stacking six short, flat declarative sentences of equal weight makes core behavior blend into edge cases.
- **State visibility and ownership directly.** Name who can see or do what rather than relying on abstract noun phrases.

### Before and after examples

| Pattern | Avoid | Prefer |
| --- | --- | --- |
| Academic phrasing | "A memory task should create a defensible opportunity for earlier experience to improve later work. The benefit may be a better outcome or less work to reach a comparable outcome." | "A good memory task gives the agent something worth remembering: a fact, preference, or finding from an earlier session that either leads to a better answer later or saves real work." |
| Abstract ownership | "Views belong to private verifier context. Register business tools for agent access." | "Views are only visible during generation and task verification; agents cannot see how views are defined or query against them. Expose business tools for agent access instead." |
| Defensive opening | "Passing seed validation isn't enough—your tools also have to expose enough information for the agent to identify records..." | "To make hidden environment rules discoverable without leaking them, your tools must expose enough operational information for the agent to identify records and observe treatment outcomes." |
| Unexplained boundary | "Keep domain-specific behavior in the domain; the shared pipeline owns task generation." | "A `DomainDefinition` is the standard interface between your environment and the generation pipeline... The shared pipeline handles the generic workflow for synthesizing multi-step, memory-dependent tasks, while your domain supplies the tools, state, and domain-specific nuance that shape those tasks." |

## Caveats, disclaimers, and repetition

- **Drop "X, not Y" and "does not prove" disclaimers for obvious non-misconceptions.** Don't warn readers that a conceptual table doesn't add CLI flags, that `provider.example.com` is a placeholder, or that `uv` downloads third-party packages with their own licenses. Don't add a `Limit` column to an overview table just to hedge every command.
- **State real caveats once, where a reader would actually get tripped up.** Give each recurring warning one canonical home and link to it instead of repeating it across guides (for example: generation doesn't execute solutions; qualification only checks generated assertions; a fresh conversation is not a fresh environment; tutorial domains are learning aids).
- **Avoid out-of-place notes about third-party tools.** Don't insert unrelated disclaimers about upstream tools (such as Data Designer's telemetry policy inside a W&B flag section) or document upstream workflows that aren't part of this package's contract (such as `harbor publish`). Link to upstream documentation instead.

## Structure and scannability

- **Lead with the main behavior, then list details.** When a paragraph covers a workflow plus several rules or edge cases, open with one clear summary sentence and move the conditions into bullets:
  - *Avoid:* "Qualification runs each candidate in an isolated Harbor environment. Steps run in order and retain state. Every outcome check must be false at step start and true at step end. Invariant checks must pass at both points. All ordinary response checks must also pass. Memory probes do not affect qualification."
  - *Prefer:* "Qualification replays each candidate's reference solution step by step in an isolated Harbor container, keeping tool state across steps. A candidate passes if every step satisfies all of its generated checks:" followed by concise bullets for **Outcome checks**, **Invariant checks**, and **Response checks**.
- **Use sub-bullets for paired contrasts.** When comparing *Weak* vs. *Strong* examples (or similar pairs), nest them as sub-bullets under a bold topic line instead of packing both into one long bullet.
- **Prefer concrete examples over stacked abstract matrices.** Use tables for scannable references (like flag-to-goal mappings or schema boundaries), not for stacking multiple conceptual frameworks back to back. Two or three concrete examples teach design principles faster than four abstract tables.
- **Use callouts for secondary best practices.** If technical tips (such as SQLite session and transaction hygiene) are useful but break the flow of a contract section, condense them into a short callout—or cut them.
- **Keep every paragraph on-topic for its heading.** If a test command or checklist belongs under verification rather than visibility, move it there.
- **Introduce concepts before referencing them.** Define the domain contract and clarify which Pydantic or SQLModel models are involved before explaining how schemas map across authoring, backend, and agent boundaries.
- **Break dense wrap-up paragraphs into distinct actions.** When closing a workflow with multiple follow-ups (logging rejection reasons, checking filtering skew, running a matched comparison), give each step its own short paragraph rather than chaining them with dashes and "neither...nor" clauses.

## Code, examples, and quickstarts

- **Keep quickstarts unobstructed.** Don't interrupt a first-run walkthrough with a multi-point methodology audit; link to the methodology guide instead.
- **Use idiomatic, copy-paste-ready shell snippets.** Show `export MODEL_API_KEY=...` (with a brief reminder not to commit keys) instead of multi-line interactive `read -rp` or `read -rsp` prompts. Keep CLI invocations consistent (`uv run --frozen ...`).
- **Use realistic, high-signal examples.** When illustrating core concepts in `README.md` or the methodology guide, pick realistic scenarios (like a chat-only release exception or cross-system incident triage) rather than trivial toy cases.
- **Use focused snippets for targeted integration points.** If you are showing one specific pattern (like omitting seed-backed fields from `input_columns`), show a short, intentionally incomplete snippet focused on that pattern rather than a hacky end-to-end workaround (such as `PYTHONPATH=.` plus `model_copy` patching a bundled domain).
- **Avoid throw-away inspection scripts.** Don't fill guides with ad-hoc `json` or `pandas` inspection snippets. Explain which output files and fields to check, or point readers to the dataset viewer when that workflow applies.
- **Don't over-document standard Python mechanics.** Skip obvious explanations such as noting that an `if __name__ == "__main__":` guard makes a file runnable with `python -m`.
- **Cover real integration boundaries.** Document how users connect their own components to this package's outputs (such as attaching a memory system at runtime in Harbor with `--extra-docker-compose` and `--mcp-config`), clearly marking template values they should replace.

## Open-source durability and repository hygiene

- **Never hardcode transient version numbers in examples.** Use placeholders like `dist/nemo_memory_datasets-<version>-py3-none-any.whl` and tell readers to substitute the built wheel version, so guides don't go stale on every release.
- **Leave out internal or pre-OSS migration notes.** Don't add warnings about legacy pre-release formats (such as old JSON-string oracle arguments or deprecated check schemas) that open-source users will never encounter.
- **Preserve standard repository links and follow the release process.** Keep [CONTRIBUTING.md](../CONTRIBUTING.md) referenced in `README.md` and follow the [GitHub release skill](../.agents/skills/github-release/SKILL.md) when drafting release notes for material user-facing documentation additions or reorganizations. Contributor-only updates do not need a release-note entry.

## Markdown and Fern formatting

- **Keep each prose paragraph and list item on one source line.** Do not hard-wrap paragraphs or bullets mid-sentence. Preserve line breaks only where they define paragraphs, lists, tables, or code blocks.
- **Use relative links.** Link between docs pages with relative `.md` paths (for example, `[methodology](methodology.md)`) and to repository files outside `docs/` with relative paths (for example, `../CONTRIBUTING.md`). CI rewrites non-`docs/` links for Fern automatically.
- **Follow Fern publishing requirements.** Register any new published page in `docs/index.yml`, keep angle-bracket placeholders like `<version>` inside backticks so MDX parses cleanly, and use Fern components such as `<Note>` instead of GitHub alert syntax, which does not render on the site. See the [Fern site README](../fern/README.md) for preview and validation commands.

## Pre-PR review checklist

Before requesting review on a documentation pull request, check that:

1. Opening paragraphs explain what the reader gets or why a mechanism exists, without defensive disclaimers.
2. No paragraph is a wall of identical-length staccato sentences; multi-part rules use bullets or compact tables.
3. Every caveat appears once in its canonical guide and is linked elsewhere only when needed.
4. Examples use `<version>` placeholders (no hardcoded dev versions), clean `export` commands, and no throw-away Python scripts or internal migration notes.
5. Every section matches its heading, prose paragraphs and bullets stay on single source lines, and new pages or links pass `fern check` and `fern docs md check`.
