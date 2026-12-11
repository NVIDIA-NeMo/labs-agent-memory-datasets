# Documentation site

This directory holds the Fern configuration for the documentation site. The pages themselves are the Markdown files in `docs/`, and `docs/index.yml` defines the navigation. The site is configured to publish to `docs.nvidia.com/nemotron-labs/memory-datasets` using the NVIDIA global theme.

## Preview locally

Install Node.js 22 and the Fern CLI at the version pinned in `fern.config.json`, then run Fern from the repository root.

```bash
npm install -g "fern-api@$(jq -er .version fern/fern.config.json)"
fern check
fern docs md check
fern docs dev
```

`fern docs dev` serves the site at `http://localhost:3000/nemotron-labs/memory-datasets`. Links to repository files outside `docs/` open empty pages locally, because the pinning step only runs in CI. It renders without the NVIDIA theme unless you are logged in with `fern login` or `FERN_TOKEN` is set. `fern check` needs no login.

Restart `fern docs dev` after editing a page that other pages link to. Hot reload can leave links to that page unresolved until the server restarts.

## Writing pages

- Link between pages with relative `.md` paths so the links work on GitHub and on the site.
- Link to repository files outside `docs/` with relative paths such as `../examples/README.md`, so the links follow the tag or commit being browsed on GitHub. Fern cannot resolve them, so the preview, staging, and publish workflows run `scripts/pin_docs_links.py` on the CI checkout to rewrite them as absolute GitHub URLs pinned to the revision being built (the release tag when publishing). The script edits files in place, so never run it on a working tree you plan to commit.
- Add new pages to `docs/index.yml`. Fern builds only pages that navigation lists.
- Use Fern components such as `<Note>` instead of GitHub alert syntax, which does not render.

## Continuous integration

| Workflow | Trigger | Result |
| --- | --- | --- |
| `check-docs.yml` | Pull requests and default-branch pushes | Validates configuration, MDX, and links. Runs without secrets, so it also covers fork pull requests. |
| `preview-docs.yml` | Pull requests from this repository that change docs | Publishes a preview and comments its URL. Skipped for forks. |
| `cleanup-docs-preview.yml` | Pull request close | Deletes that pull request's preview. |
| `staging-docs.yml` | Default-branch pushes that change docs | Updates a shared staging preview. |
| `publish-docs.yml` | Tags like `v0.1.0` or `docs-v0.1.0-1` | Validates, then publishes to production through the `production` environment. |

Preview, staging, and publish need the `DOCS_FERN_TOKEN` secret (an organization secret shared across NVIDIA-NeMo repositories). Prerelease tags such as `v0.1.0.dev1` do not publish the documentation.

Fern previews are web-accessible. Confirm the content is cleared for public release before enabling previews or publishing.
