# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rewrite documentation links to repository files as absolute GitHub URLs pinned to a ref.

The guides link to repository files with relative paths such as ``../examples/README.md``.
Those links work when the guides are browsed on GitHub at any tag or commit, but the Fern site cannot resolve them.
The Fern workflows run this script on the CI checkout before building, so the published links point at the exact tag or commit being built.
Run it only on a throwaway checkout, because it edits the files in place.
"""

from __future__ import annotations

import argparse
import posixpath
import re
from pathlib import Path

# A Markdown link destination that leaves the current directory, with an optional fragment.
_LINK = re.compile(r"\]\((?P<path>\.\./[^)\s#]*)(?P<fragment>#[^)\s]*)?\)")


def pin_links(text: str, *, repo: str, ref: str, source_dir: str) -> str:
    """Return ``text`` with links that climb out of ``source_dir`` pinned to ``ref``.

    ``source_dir`` is the directory of the file that contains the links, relative to the repository root.
    Links that stay inside the documentation, point to other sites, or only name a fragment are left alone.
    """

    def replace(match: re.Match[str]) -> str:
        target = posixpath.normpath(posixpath.join(source_dir, match["path"]))
        if target == ".." or target.startswith("../"):
            raise ValueError(
                f"Link {match['path']!r} in {source_dir!r} leaves the repository."
            )
        fragment = match["fragment"] or ""
        return f"](https://github.com/{repo}/blob/{ref}/{target}{fragment})"

    return _LINK.sub(replace, text)


def pin_tree(docs_dir: Path, *, repo: str, ref: str, root: Path) -> list[Path]:
    """Pin the links in every Markdown file under ``docs_dir`` and return the files that changed."""
    changed = []
    for path in sorted(docs_dir.rglob("*.md")):
        source_dir = path.parent.resolve().relative_to(root.resolve()).as_posix()
        original = path.read_text(encoding="utf-8")
        pinned = pin_links(original, repo=repo, ref=ref, source_dir=source_dir)
        if pinned != original:
            path.write_text(pinned, encoding="utf-8")
            changed.append(path)
    return changed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo", required=True, help="GitHub repository as owner/name."
    )
    parser.add_argument(
        "--ref", required=True, help="Tag, branch, or commit SHA to pin links to."
    )
    parser.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="Documentation directory."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        parser.error("--repo must look like owner/name.")
    if not re.fullmatch(r"[\w./-]+", args.ref):
        parser.error("--ref may contain only letters, digits, '.', '_', '-', and '/'.")
    changed = pin_tree(args.docs_dir, repo=args.repo, ref=args.ref, root=args.root)
    print(f"Pinned repository links to {args.ref} in {len(changed)} file(s).")


if __name__ == "__main__":
    main()
