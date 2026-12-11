# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reports saved during candidate qualification."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StepReport(BaseModel):
    """Step outcome and the evidence available so far."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step_id: str | None = None
    status: Literal["not_run", "accepted", "rejected", "error"] | None = None
    reason: str | None = None
    artifacts: str | None = None
    replay: dict[str, Any] | None = None
    checks: list[dict[str, Any]] = Field(default_factory=list)
    scores: list[dict[str, Any]] = Field(default_factory=list)
    error: str | dict[str, Any] | None = None


class CandidateReport(BaseModel):
    """Candidate outcome and reports for its steps."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    input_id: str
    task_id: str
    status: Literal["not_run", "running", "accepted", "rejected", "error"] | None = None
    reason: str | None = None
    steps: list[StepReport] = Field(default_factory=list)
    trial: str | None = None
    error: str | None = None
