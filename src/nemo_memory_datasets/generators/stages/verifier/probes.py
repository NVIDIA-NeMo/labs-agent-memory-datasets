# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-probe models produced by the verifier stage."""

from typing import Literal

from pydantic import BaseModel, Field

from nemo_memory_datasets.generators.stages.verifier.checks import (
    RewardKitIdentifier,
)
from nemo_memory_datasets.memory_concepts import MEMORY_FACT_DESCRIPTION


class MemoryProbe(BaseModel):
    probe_id: RewardKitIdentifier = Field(
        description="Unique probe identifier, e.g. 'p1-gc-thrash-pattern'.",
    )
    expected_in: Literal["write", "read"] = Field(
        description="'write' if this knowledge should be stored during this step, 'read' if it should be retrieved.",
    )
    description: str = Field(
        description=MEMORY_FACT_DESCRIPTION,
    )
