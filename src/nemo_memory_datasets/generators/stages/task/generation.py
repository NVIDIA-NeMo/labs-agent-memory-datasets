# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task generation with finalization and native semantic feedback."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.quality import binary_judge_filter_criteria
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.task.columns import (
    build_task_column,
    build_task_judge_feedback,
)

TASK_STAGE_NAME = "task-generation"


def build_task_stage(config: GenerationConfig) -> Stage:
    """Build the task stage from the shared generation configuration."""
    judge = build_task_judge_feedback(config)
    builder = dd.DataDesignerConfigBuilder(model_configs=config.model_configs)
    builder.add_column(build_task_column(config, judge=judge))
    return Stage(
        name=TASK_STAGE_NAME,
        builder=builder,
        filter_criteria=binary_judge_filter_criteria(judge),
    )
