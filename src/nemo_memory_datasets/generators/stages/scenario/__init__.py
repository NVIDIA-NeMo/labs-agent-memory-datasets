# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard scenario-generation stage."""

from nemo_memory_datasets.generators.stages.scenario.generation import (
    SCENARIO_STAGE_NAME,
    build_scenario_stage,
)

__all__ = [
    "SCENARIO_STAGE_NAME",
    "build_scenario_stage",
]
