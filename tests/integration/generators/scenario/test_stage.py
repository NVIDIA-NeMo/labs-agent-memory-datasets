# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario stage configuration tests."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import SCENARIO_DESCRIPTION_COLUMN
from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.generators.stages.base import StageFilterCriterion
from nemo_memory_datasets.generators.stages.scenario import build_scenario_stage
from nemo_memory_datasets.generators.stages.scenario.quality import (
    SCENARIO_SEMANTIC_QUALITY_COLUMN,
    SCENARIO_SEMANTIC_QUALITY_RUBRIC,
)


def test_scenario_stage_configures_generation_and_quality_gate(stage_model_setup):
    domain = DomainDefinition(
        name="support",
        input_columns=(),
        scenario_prompt="Build a scenario from {{ title }}. Preserve the seed's intent.",
    )
    stage = build_scenario_stage(
        GenerationConfig(
            domain=domain, include_trace=True, model_setup=stage_model_setup
        )
    )

    assert stage.name == "scenario-generation"
    column = stage.builder.get_column_config(SCENARIO_DESCRIPTION_COLUMN)
    assert isinstance(column, dd.CustomColumnConfig)
    assert {"title", "memory_dependency_source", "stressor_template"} <= set(
        column.required_columns
    )
    assert (
        column.generator_params.generation.model_alias == stage_model_setup.model.alias
    )
    assert column.generator_params.generation.with_trace == dd.TraceType.ALL_MESSAGES

    quality_column = column.generator_params.judges[0].column
    assert isinstance(quality_column, dd.LLMJudgeColumnConfig)
    assert [score.name for score in quality_column.scores] == [
        criterion.name for criterion in SCENARIO_SEMANTIC_QUALITY_RUBRIC.criteria
    ]
    assert quality_column.with_trace == dd.TraceType.ALL_MESSAGES
    assert stage.filter_criteria == tuple(
        StageFilterCriterion(
            name=criterion.name,
            path=f"{SCENARIO_SEMANTIC_QUALITY_COLUMN}.{criterion.name}.score",
            min_score=1.0,
            explanation_path=(
                f"{SCENARIO_SEMANTIC_QUALITY_COLUMN}.{criterion.name}.reasoning"
            ),
        )
        for criterion in SCENARIO_SEMANTIC_QUALITY_RUBRIC.criteria
    )
