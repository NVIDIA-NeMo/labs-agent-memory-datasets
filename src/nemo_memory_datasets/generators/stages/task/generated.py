# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared generated-output schemas."""

from pydantic import BaseModel, Field


class GeneratedTaskStep(BaseModel):
    """One agent-visible task step before authoritative IDs are added."""

    name: str = Field(
        min_length=1,
        description="Short descriptive name for this task step.",
    )
    user_turns: list[str] = Field(
        min_length=1,
        max_length=1,
        description=(
            "Exactly one natural user request that starts a fresh agent session. "
            "The message may contain paragraph breaks and Markdown."
        ),
    )


class GeneratedTask(BaseModel):
    """Model-generated task steps before authoritative dataset fields are added."""

    steps: list[GeneratedTaskStep] = Field(
        description="Ordered generated task steps.",
    )
