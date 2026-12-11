# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve temporary generation references during seed finalization."""

from collections.abc import Iterable, Mapping
from typing import TypeVar

ValueT = TypeVar("ValueT")


def index_by_ref(entries: Iterable[tuple[str, ValueT]]) -> dict[str, ValueT]:
    """Index finalized values by generated ref, rejecting duplicate labels.

    Callers construct the values and choose their persistent identities.
    """
    values = {}
    for ref, value in entries:
        if ref in values:
            raise ValueError(f"duplicate ref: {ref!r}")
        values[ref] = value
    return values


def resolve_refs(refs: Iterable[str], values: Mapping[str, ValueT]) -> list[ValueT]:
    """Resolve generated links, preserving order and repeated references.

    Unknown refs raise ValueError for the generation correction loop. Domains
    enforce any additional membership or identity constraints.
    """
    try:
        return [values[ref] for ref in refs]
    except KeyError as exc:
        raise ValueError(f"unknown ref: {exc.args[0]!r}") from exc
