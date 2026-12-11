# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier artifacts generated after an MCP environment is finalized."""

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from nemo_memory_datasets.generators.stages.verifier.checks import Check
from nemo_memory_datasets.generators.stages.verifier.probes import MemoryProbe


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(description="Literal MCP argument object.")


class Oracle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calls: list[ToolCall] = Field(min_length=1, max_length=24)
    response: str = Field(min_length=1)


class VerifierStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1)
    memory_probes: list[MemoryProbe] = Field(default_factory=list)
    oracle: Oracle | None = None
    checks: list[Check] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_identifiers(self) -> "VerifierStep":
        probe_ids = [probe.probe_id for probe in self.memory_probes]
        if len(probe_ids) != len(set(probe_ids)):
            raise ValueError("memory probe IDs must be unique per step")
        check_ids = [check.check_id for check in self.checks]
        if len(check_ids) != len(set(check_ids)):
            raise ValueError("check IDs must be unique per step")
        return self


class Verifier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[VerifierStep] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_step_ids(self) -> "Verifier":
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("verifier step IDs must be unique")
        return self
