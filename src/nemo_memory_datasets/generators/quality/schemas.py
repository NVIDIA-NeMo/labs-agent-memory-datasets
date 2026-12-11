# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality-gate configuration schemas."""

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Self


class BinaryJudgeCriterion(BaseModel):
    """One required pass/fail dimension in an LLM judge rubric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    description: str = Field(min_length=1)
    fail_description: str = Field(min_length=1)
    pass_description: str = Field(min_length=1)


class BinaryJudgeRubric(BaseModel):
    """An all-of rubric for filtering generated candidates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    criteria: tuple[BinaryJudgeCriterion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_criterion_names(self) -> Self:
        names = [criterion.name for criterion in self.criteria]
        if len(names) != len(set(names)):
            raise ValueError("Binary judge criterion names must be unique.")
        return self
