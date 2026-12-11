# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single assembly layer for the standard generation workflow."""

from data_designer.interface import (
    CompositeWorkflow,
    DataDesigner,
)

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.filtering import (
    make_stage_filter_callback,
    filter_criteria_version,
)
from nemo_memory_datasets.generators.stages.base import Stage
from nemo_memory_datasets.generators.stages.blueprint import build_blueprint_stage
from nemo_memory_datasets.generators.stages.environment import build_environment_stage
from nemo_memory_datasets.generators.stages.input import build_input_stage
from nemo_memory_datasets.generators.stages.scenario import build_scenario_stage
from nemo_memory_datasets.generators.stages.task import build_task_stage
from nemo_memory_datasets.generators.stages.verifier import build_verifier_stage


def build_generation_workflow(
    data_designer: DataDesigner, config: GenerationConfig, *, name: str
) -> CompositeWorkflow:
    """Construct the pipeline stages from one shared configuration."""
    if not config.domain.mcp_servers:
        raise ValueError("generation requires a domain with at least one MCP server")
    stages = [
        build_input_stage(config),
        build_scenario_stage(config),
        build_blueprint_stage(config),
        build_task_stage(config),
        build_environment_stage(config),
        build_verifier_stage(config),
    ]
    workflow = data_designer.compose_workflow(name=name)
    for index, workflow_stage in enumerate(stages):
        workflow.add_stage(
            workflow_stage.name,
            workflow_stage.builder,
            num_records=config.num_records if index == 0 else None,
            **_filter_kwargs(workflow_stage),
        )
    return workflow


def _filter_kwargs(stage: Stage) -> dict:
    if not stage.filter_criteria:
        return {}
    return {
        "on_success": make_stage_filter_callback(
            stage_name=stage.name,
            criteria=stage.filter_criteria,
        ),
        "on_success_version": filter_criteria_version(stage.filter_criteria),
    }
