# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment stage construction."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.environment.columns import (
    build_environment_column,
)

ENVIRONMENT_STAGE_NAME = "environment-construction"


def build_environment_stage(config: GenerationConfig) -> Stage:
    """Build the environment stage from the shared generation configuration."""
    builder = dd.DataDesignerConfigBuilder(model_configs=[config.model])
    builder.add_column(build_environment_column(config))
    return Stage(name=ENVIRONMENT_STAGE_NAME, builder=builder)
