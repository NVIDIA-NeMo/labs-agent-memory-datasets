# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small wrapper for configured Data Designer workflow stages."""

from __future__ import annotations

import data_designer.config as dd
from pydantic import BaseModel, ConfigDict, Field, field_validator

_DOTTED_COLUMN_PATH_PATTERN = r"^[^.\s]+(?:\.[^.\s]+)*$"


class StageFilterCriterion(BaseModel):
    """Declarative row-filter criterion evaluated at a stage boundary.

    The name provides a stable identity for summaries and metrics. The path
    defaults to the name. Set it only to address a field in a structured column.
    The optional explanation can vary by row.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(
        min_length=1,
        description="Stable criterion name used in filter summaries and metrics.",
    )
    path: str = Field(
        default_factory=lambda data: data["name"],
        validate_default=True,
        min_length=1,
        pattern=_DOTTED_COLUMN_PATH_PATTERN,
        description="Score path, defaulting to the criterion name.",
    )
    min_score: float = Field(
        strict=True,
        allow_inf_nan=False,
        description="Inclusive minimum value required for acceptance.",
    )
    explanation_path: str | None = Field(
        default=None,
        min_length=1,
        pattern=_DOTTED_COLUMN_PATH_PATTERN,
        description="Optional path to a row-specific rejection explanation.",
    )


class Stage(BaseModel):
    """A configured Data Designer stage ready to add to a workflow."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        frozen=True,
    )

    name: str = Field(min_length=1)
    builder: dd.DataDesignerConfigBuilder
    filter_criteria: tuple[StageFilterCriterion, ...] = Field(
        default=(),
        description=(
            "Ordered all-of filters evaluated together after the stage; every "
            "failure is retained for audit."
        ),
    )

    @field_validator("filter_criteria")
    @classmethod
    def validate_unique_filter_criterion_names(
        cls,
        criteria: tuple[StageFilterCriterion, ...],
    ) -> tuple[StageFilterCriterion, ...]:
        """Require unique filter criterion names within the stage."""
        names = tuple(criterion.name for criterion in criteria)
        if len(names) != len(set(names)):
            raise ValueError("Filter criterion names must be unique within a stage.")
        return criteria
