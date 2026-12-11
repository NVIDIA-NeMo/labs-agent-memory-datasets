# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Columns for the reusable sampled-input stage."""

import data_designer.config as dd
from data_designer.config.column_types import ColumnConfigT

from nemo_memory_datasets.constants import INPUT_ID_COLUMN
from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
    STRESSOR_DESCRIPTIONS,
)


def input_columns(
    *, domain: DomainDefinition, task_step_values: list[int] | None = None
) -> tuple[ColumnConfigT, ...]:
    """Return shared structural columns followed by domain-owned columns."""
    dependency_sources: list[str | int | float] = list(
        MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS
    )
    if not domain.mcp_servers:
        dependency_sources.remove("multi_step_environment_reconstruction")

    shared_columns = (
        dd.SamplerColumnConfig(
            name=INPUT_ID_COLUMN,
            sampler_type=dd.SamplerType.UUID,
            params=dd.UUIDSamplerParams(prefix="input-"),
        ),
        dd.SamplerColumnConfig(
            name="stressor_template",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(STRESSOR_DESCRIPTIONS)),
        ),
        dd.SamplerColumnConfig(
            name="memory_dependency_source",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=dependency_sources),
        ),
        dd.SamplerColumnConfig(
            name="n_task_steps",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(
                values=task_step_values
                if task_step_values is not None
                else [2, 3, 4, 5],
            ),
        ),
    )
    return (*shared_columns, *domain.input_columns)
