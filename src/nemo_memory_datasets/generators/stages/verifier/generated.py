# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generation-facing verifier models."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nemo_memory_datasets.generators.stages.verifier.checks import Check


class ProposedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str = Field(
        min_length=1,
        description="Registered MCP server that provides the tool.",
    )
    tool: str = Field(
        min_length=1,
        description="Registered MCP tool to call.",
    )
    arguments: dict[str, Any] = Field(
        description="Literal argument object matching the tool's input schema.",
    )


class GeneratedOracle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calls: list[ProposedToolCall] = Field(
        min_length=1,
        max_length=24,
        description=(
            "Ordered MCP tool calls sufficient to complete the requested step."
        ),
    )

    response: str = Field(
        min_length=1,
        description="Final user-facing response after the oracle calls succeed.",
    )


class GeneratedVerifierStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1)
    checks: list[Check] = Field(min_length=2)


class GeneratedVerifier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[GeneratedVerifierStep] = Field(min_length=1)
