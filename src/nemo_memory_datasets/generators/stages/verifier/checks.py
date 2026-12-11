# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed task-outcome checks produced by the verifier stage."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


RewardKitIdentifier = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$"),
]


class CheckBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: RewardKitIdentifier
    description: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0)
    category: Literal["current_instructions", "memory_application"] = Field(
        description=(
            "Use current_instructions for requirements available in the current request or ordinary current records. "
            "Use memory_application to assess adherence to earlier instructions "
            "or learned lessons not supplied in the current request. "
            "The two groups are scored separately."
        ),
    )


class ToolStateCheck(CheckBase):
    type: Literal["tool_state"]
    server: str = Field(
        min_length=1,
        description="Named tool state whose final SQLite database this check evaluates.",
    )
    role: Literal["outcome", "invariant"] = Field(
        default="outcome",
        description=(
            "Use outcome for a change that the task must produce. "
            "Use invariant for a condition that must hold before and after the task."
        ),
    )
    query: str = Field(
        min_length=1,
        description=(
            "Read-only SQLite query that must return exactly one row and one column; "
            "the scalar value 1 means the check passed."
        ),
    )


class AgentResponseIncludesCheck(CheckBase):
    type: Literal["agent_response_includes"]
    key_detail: str = Field(min_length=1)


Check = Annotated[
    ToolStateCheck | AgentResponseIncludesCheck,
    Field(discriminator="type"),
]


class ToolStateFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str = Field(min_length=1)
    path: str = Field(min_length=1)


class CheckSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state_files: list[ToolStateFile] = Field(default_factory=list)
    checks: list[Check] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_suite(self) -> "CheckSuite":
        check_ids = [check.check_id for check in self.checks]
        if len(check_ids) != len(set(check_ids)):
            raise ValueError("check IDs must be unique")
        server_names = [state_file.server for state_file in self.state_files]
        if len(server_names) != len(set(server_names)):
            raise ValueError("tool state file server names must be unique")
        unknown = {
            check.server for check in self.checks if isinstance(check, ToolStateCheck)
        } - set(server_names)
        if unknown:
            raise ValueError(
                "tool state checks reference unknown servers: "
                + ", ".join(sorted(unknown))
            )
        return self
