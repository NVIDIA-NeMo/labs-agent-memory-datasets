# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated refs connect to finalized values without changing their identity."""

import pytest

from nemo_memory_datasets.tool_servers import index_by_ref, resolve_refs


def test_refs_resolve_finalized_objects_in_requested_order():
    first, second = object(), object()
    rows = index_by_ref(iter([("a", first), ("b", second)]))
    assert resolve_refs(iter(["b", "a", "b"]), rows) == [second, first, second]
    assert resolve_refs([], rows) == []


def test_duplicate_labels_report_the_ambiguous_ref():
    with pytest.raises(ValueError, match="duplicate ref: 'a'"):
        index_by_ref([("a", object()), ("a", object())])


def test_unknown_links_report_the_missing_ref():
    with pytest.raises(ValueError, match="unknown ref: 'missing'"):
        resolve_refs(["missing"], {"known": object()})
