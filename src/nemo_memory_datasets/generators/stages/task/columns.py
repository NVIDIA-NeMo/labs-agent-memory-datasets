# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer columns for task generation."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import (
    BLUEPRINT_COLUMN,
    DATASET_TASK_COLUMN,
)
from nemo_memory_datasets.generators import (
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
)
from nemo_memory_datasets.generators.quality import build_binary_judge_feedback
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task.generated import GeneratedTask
from nemo_memory_datasets.generators.stages.task.prompts import build_task_prompt
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_GUIDANCE,
    TASK_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.prompts import (
    GLOBAL_EXECUTION_MODEL,
    format_mcp_tool_servers,
    format_prompt_literal,
    private_guidance_prompt,
)


def build_task_column(
    config: GenerationConfig, *, judge: JudgeFeedback
) -> dd.CustomColumnConfig:
    """Generate, finalize, and judge one complete task sequence."""
    return LLMStructuredColumnWithFeedback(
        name=DATASET_TASK_COLUMN,
        model_alias=config.model.alias,
        prompt=build_task_prompt(
            blueprint_json="{{ blueprint }}",
            scenario_description="{{ scenario_description }}",
            mcp_tool_specs=format_prompt_literal(
                format_mcp_tool_servers(config.domain.mcp_servers, as_json=True)
            ),
            task_generation_hint=(
                format_prompt_literal(config.domain.task_generation_hint)
                if config.domain.task_generation_hint
                else None
            ),
            private_context=private_guidance_prompt(config.domain.environment_rules),
        ),
        generation_schema=GeneratedTask,
        finalizer=_finalize_task,
        finalizer_required_columns=[BLUEPRINT_COLUMN],
        judges=[judge],
        run_config=config.run_config,
        with_trace=dd.TraceType.ALL_MESSAGES
        if config.include_trace
        else dd.TraceType.NONE,
    )


def _finalize_task(generated: GeneratedTask, context: dict) -> DatasetTask:
    blueprint = TaskBlueprint.model_validate(context[BLUEPRINT_COLUMN])
    if len(generated.steps) != len(blueprint.step_briefs):
        raise ValueError(
            f"expected {len(blueprint.step_briefs)} task steps, got {len(generated.steps)}"
        )
    return DatasetTask.from_generated(
        generated,
        title=blueprint.title,
        description=blueprint.description,
        stressors=blueprint.stressors,
    )


def build_task_judge_feedback(config: GenerationConfig) -> JudgeFeedback:
    """Build the task-to-blueprint semantic judge and its passing criteria."""
    sections = [
        ("Blueprint", f"{{{{ {BLUEPRINT_COLUMN} }}}}"),
        ("Generated task", f"{{{{ {DATASET_TASK_COLUMN} }}}}"),
        (
            "MCP tool definitions and semantics",
            format_prompt_literal(
                format_mcp_tool_servers(config.domain.mcp_servers, as_json=True)
            ),
        ),
        ("Global Execution Model", GLOBAL_EXECUTION_MODEL),
    ]
    if config.domain.task_generation_hint:
        sections.append(
            ("Domain task-generation guidance", config.domain.task_generation_hint)
        )
    guidance = private_guidance_prompt(config.domain.environment_rules)
    if guidance:
        sections.append(("Private environment guidance", guidance))
    sections.append(("Additional guidance", TASK_SEMANTIC_QUALITY_GUIDANCE))
    return build_binary_judge_feedback(
        model_alias=config.judge_model.alias,
        judge_prompt_sections=sections,
        rubric=TASK_SEMANTIC_QUALITY_RUBRIC,
        with_trace=(
            dd.TraceType.ALL_MESSAGES if config.include_trace else dd.TraceType.NONE
        ),
    )
