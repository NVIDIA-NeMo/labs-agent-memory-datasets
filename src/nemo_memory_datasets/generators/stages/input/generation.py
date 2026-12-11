# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable sampled-input stage construction."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.input.columns import input_columns

INPUT_STAGE_NAME = "input-sampling"


def build_input_stage(config: GenerationConfig) -> Stage:
    """Build the first workflow stage from sampled and supplied input values."""
    builder = dd.DataDesignerConfigBuilder()
    if config.seed_source is not None:
        builder.with_seed_dataset(
            config.seed_source,
            sampling_strategy=dd.SamplingStrategy.ORDERED,
        )
    for column in input_columns(
        domain=config.domain, task_step_values=config.task_step_values
    ):
        builder.add_column(column)
    return Stage(name=INPUT_STAGE_NAME, builder=builder)
