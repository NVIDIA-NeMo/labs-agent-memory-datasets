---
name: github-release
description: Draft release notes or prepare or publish a GitHub release for nemo-memory-datasets.
---

# GitHub Release

## Draft the release notes

1. Identify the release commit and the previous release tag or published commit. Review every commit in that range. For the first release, review all history through the release commit.
2. Read the descriptions and diffs of the merged pull requests included in the release. For a commit with no associated pull request, read its commit message and diff.
3. Group related, user-facing changes into concise bullets. Describe what users can do, what behavior changed, and what they must do to upgrade. Link to relevant pull requests when available. Skip internal changes with no effect on users.

Use the version as the release title, such as `v0.1.0`. Use this Markdown format for the body. Omit sections with no entries.

```markdown
## Highlights

- <Key changes to capabilities, APIs, CLI behavior, or dataset formats.>

## Fixes

- <User-visible failures or incorrect results that the release fixes.>

## Compatibility and upgrade steps

- <Breaking changes, new installation or dependency requirements, and actions users must take.>
```

## Prepare and publish the release

1. In the version bump pull request, update the version in `pyproject.toml`, refresh `uv.lock`, and update versioned installation instructions.
2. After the pull request merges, identify the commit that landed the version bump on `main`. Build the distribution from that commit and validate it in a clean environment.
3. When authorized to publish, create the release tag on that exact commit on `main`. Publish the notes in [GitHub Releases](https://github.com/NVIDIA-NeMo/labs-agent-memory-datasets/releases) for that tag.
