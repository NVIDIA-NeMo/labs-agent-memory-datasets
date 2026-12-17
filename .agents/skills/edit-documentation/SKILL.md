---
name: edit-documentation
description: Write, edit, or review documentation in this repository with a consistent developer voice, clear structure, and valid Fern Markdown. Use when drafting new docs, revising guides or READMEs, or auditing documentation pull requests.
---

# Edit documentation

Follow [docs/style-guide.md](../../../docs/style-guide.md) as the canonical style reference whenever you add, revise, or review Markdown documentation in this repository. When editing pages published under `docs/` or changing site navigation, also read [fern/README.md](../../../fern/README.md).

## Before editing

1. Identify the canonical guide for the topic so you add information in one place and link from elsewhere instead of repeating caveats across guides.
2. Read the surrounding sections of the target file to match existing terminology, headings, and CLI flags (for example, `uv run --frozen ...`).
3. Check whether the change introduces a concept that depends on an earlier section—introduce contracts and model types before referencing them.

## Drafting and revising

Apply the rules in [docs/style-guide.md](../../../docs/style-guide.md) while writing:

- **Voice:** Write directly in second person (`you`) using plain developer verbs (`remember`, `reuse`, `check`, `compare`, `leak`, `skip`, `replay`). Lead each section with the goal or motivation before diving into API details.
- **Structure:** Start paragraphs with the main behavior, connect related ideas with natural transitions, and move multi-part rules or edge cases into bullets or compact tables. Use nested sub-bullets for paired contrasts (such as *Weak* vs. *Strong* examples) and short callouts for secondary best practices.
- **Examples:** Keep quickstarts unobstructed. Use realistic scenarios, clean `export` shell snippets, `<version>` placeholders instead of hardcoded wheel versions, and focused snippets for targeted integration points. Avoid throw-away Python inspection scripts, obvious Python-mechanic explanations, and upstream tool workflows outside this package's contract.
- **Formatting:** Keep every prose paragraph and list item on one source line—never hard-wrap prose mid-sentence. Use relative `.md` links between `docs/` pages and relative `../` paths to repository files outside `docs/`. Wrap angle-bracket placeholders like `<version>` in backticks for MDX safety, and use Fern components like `<Note>` instead of GitHub alert syntax.

## Self-audit for "agent speak"

Before finishing a documentation edit or reviewing a docs PR, scan the diff specifically for these recurring LLM writing habits and fix them:

1. **Defensive "X, not Y" / "does not prove" disclaimers:** Delete hedges for misconceptions no reasonable developer would hold (such as clarifying that a conceptual table doesn't add CLI flags or that `provider.example.com` is a placeholder).
2. **Staccato prose:** Rewrite paragraphs that stack 5+ short, identical-weight declarative sentences by combining related clauses or turning conditions into a bullet list.
3. **Academic or compliance phrasing:** Replace terms like *establish*, *consequential dependency*, *substantive work*, *defensible opportunity*, or *comparable outcomes* with direct engineering language.
4. **Abstract matrices instead of examples:** Replace stacked conceptual tables with 2–3 concrete examples when teaching design principles.
5. **Cross-guide repetition:** Keep each caveat in its canonical guide and link to it instead of restating it across multiple files.
6. **Over-cautious boilerplate:** Remove multi-line interactive `read -rp` / `read -rsp` env-var prompts, mid-quickstart review audits, internal pre-OSS migration notes, and unrelated third-party license or telemetry disclaimers.

## Navigation, release notes, and verification

- **Fern navigation:** Add any new published `docs/*.md` page to `docs/index.yml` so Fern builds it and validates links to it. Never run `scripts/pin_docs_links.py` on a working tree you plan to commit.
- **Release notes:** Follow the [GitHub release skill](../github-release/SKILL.md) when drafting release notes for material user-facing documentation additions or reorganizations. Skip release notes for typo fixes, formatting cleanups, and contributor-only docs.
- **Checks:** Verify all modified Markdown links and anchors resolve, confirm prose paragraphs and list items remain single-line, and run:

```bash
uv run --frozen pre-commit run --all-files
```

If the pinned Fern CLI is installed locally, also run `fern check` and `fern docs md check` from the repository root.
