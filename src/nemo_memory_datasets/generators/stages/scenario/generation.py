# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario generation with validation and judge feedback."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.quality import binary_judge_filter_criteria
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.scenario.columns import (
    build_scenario_column,
    build_scenario_judge_feedback,
)

SCENARIO_STAGE_NAME = "scenario-generation"


def build_scenario_stage(config: GenerationConfig) -> Stage:
    """Build the scenario stage from the shared generation configuration."""
    judge = build_scenario_judge_feedback(config)
    builder = dd.DataDesignerConfigBuilder(model_configs=config.model_configs)
    builder.add_column(build_scenario_column(config, judge=judge))
    return Stage(
        name=SCENARIO_STAGE_NAME,
        builder=builder,
        filter_criteria=binary_judge_filter_criteria(judge),
    )
