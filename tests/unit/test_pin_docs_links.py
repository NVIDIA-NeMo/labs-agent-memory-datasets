# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for pinning documentation links to repository files."""

from pathlib import Path

import pytest

from scripts.pin_docs_links import main, pin_links, pin_tree

REPO = "NVIDIA-NeMo/labs-agent-memory-datasets"


def test_pin_links_rewrites_only_links_that_leave_the_docs_directory() -> None:
    text = (
        "[example](../examples/greenhouse/README.md#install) "
        "[license](../LICENSE) "
        "[guide](domains.md#contracts) "
        "[sibling](./tutorial.md) "
        "[anchor](#top) "
        "[site](https://example.com/../x)"
    )

    pinned = pin_links(text, repo=REPO, ref="v0.1.0", source_dir="docs")

    base = f"https://github.com/{REPO}/blob/v0.1.0"
    assert pinned == (
        f"[example]({base}/examples/greenhouse/README.md#install) "
        f"[license]({base}/LICENSE) "
        "[guide](domains.md#contracts) "
        "[sibling](./tutorial.md) "
        "[anchor](#top) "
        "[site](https://example.com/../x)"
    )


def test_pin_links_resolves_relative_to_the_file_directory() -> None:
    pinned = pin_links(
        "[code](../../src/pkg/mod.py)",
        repo=REPO,
        ref="abc123",
        source_dir="docs/guides",
    )

    assert pinned == f"[code](https://github.com/{REPO}/blob/abc123/src/pkg/mod.py)"


def test_pin_links_rejects_links_that_leave_the_repository() -> None:
    with pytest.raises(ValueError, match="leaves the repository"):
        pin_links("[out](../../outside.md)", repo=REPO, ref="main", source_dir="docs")


def test_pin_tree_edits_markdown_files_and_reports_the_changed_ones(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("[license](../LICENSE)\n", encoding="utf-8")
    (docs / "b.md").write_text("[a](a.md)\n", encoding="utf-8")

    changed = pin_tree(docs, repo=REPO, ref="main", root=tmp_path)

    assert changed == [docs / "a.md"]
    assert (docs / "a.md").read_text(
        encoding="utf-8"
    ) == f"[license](https://github.com/{REPO}/blob/main/LICENSE)\n"
    assert (docs / "b.md").read_text(encoding="utf-8") == "[a](a.md)\n"


def test_main_rejects_a_ref_that_could_alter_the_url(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--repo",
                REPO,
                "--ref",
                "main) [x](evil",
                "--docs-dir",
                str(tmp_path),
                "--root",
                str(tmp_path),
            ]
        )
