# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP-backed environment generation stage."""

from nemo_memory_datasets.generators.stages.environment.generation import (
    ENVIRONMENT_STAGE_NAME,
    build_environment_stage,
)

__all__ = [
    "ENVIRONMENT_STAGE_NAME",
    "build_environment_stage",
]
