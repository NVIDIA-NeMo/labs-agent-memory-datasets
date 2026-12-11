# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer columns for task-blueprint generation."""

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import BLUEPRINT_COLUMN, SCENARIO_DESCRIPTION_COLUMN
from nemo_memory_datasets.generators import (
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
)
from nemo_memory_datasets.generators.quality import build_binary_judge_feedback
from nemo_memory_datasets.generators.stages.blueprint.prompts import (
    TASK_BLUEPRINT_PROMPT,
    TASK_BLUEPRINT_QUALITY_GUIDANCE,
)
from nemo_memory_datasets.generators.stages.blueprint.quality import (
    TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.prompts import (
    GLOBAL_EXECUTION_MODEL,
    format_memory_dependency_source_description_lookup,
    format_mcp_tool_servers,
    format_prompt_literal,
    format_prompt_section,
    private_guidance_prompt,
)


def build_blueprint_column(
    config: GenerationConfig, *, judge: JudgeFeedback
) -> dd.CustomColumnConfig:
    """Add blueprint generation with validation and judge feedback."""
    prompt_sections = [
        TASK_BLUEPRINT_PROMPT,
        format_prompt_section("Scenario", f"{{{{ {SCENARIO_DESCRIPTION_COLUMN} }}}}"),
        format_prompt_section(
            "MCP tool definitions and semantics",
            format_prompt_literal(
                format_mcp_tool_servers(config.domain.mcp_servers, as_json=True)
            ),
        ),
    ]
    if config.domain.environment_rules:
        prompt_sections.append(
            format_prompt_section(
                "Private runtime rules",
                private_guidance_prompt(config.domain.environment_rules),
            )
        )
    if config.domain.task_generation_hint:
        prompt_sections.append(
            format_prompt_section(
                "Domain task-generation guidance",
                config.domain.task_generation_hint,
            )
        )

    return LLMStructuredColumnWithFeedback(
        name=BLUEPRINT_COLUMN,
        model_alias=config.model.alias,
        generation_schema=TaskBlueprint,
        prompt="\n\n".join(prompt_sections),
        with_trace=dd.TraceType.ALL_MESSAGES
        if config.include_trace
        else dd.TraceType.NONE,
        extract_reasoning_content=True,
        judges=[judge],
        run_config=config.run_config,
    )


def build_blueprint_judge_feedback(
    config: GenerationConfig,
) -> JudgeFeedback:
    """Build the native blueprint judge and its acceptance rules."""
    private_sections = (
        [
            (
                "Private runtime rules",
                private_guidance_prompt(config.domain.environment_rules),
            )
        ]
        if config.domain.environment_rules
        else []
    )
    judge = build_binary_judge_feedback(
        model_alias=config.judge_model.alias,
        judge_prompt_sections=[
            ("Scenario", f"{{{{ {SCENARIO_DESCRIPTION_COLUMN} }}}}"),
            ("Sampled stressor", "{{ stressor_template }}"),
            (
                "Sampled memory dependency source",
                "{{ memory_dependency_source }}: "
                f"{format_memory_dependency_source_description_lookup()}",
            ),
            ("Blueprint", f"{{{{ {BLUEPRINT_COLUMN} }}}}"),
            (
                "MCP tool definitions and semantics",
                format_prompt_literal(
                    format_mcp_tool_servers(config.domain.mcp_servers, as_json=True)
                ),
            ),
            *private_sections,
            ("Global Execution Model", GLOBAL_EXECUTION_MODEL),
            ("Additional guidance", TASK_BLUEPRINT_QUALITY_GUIDANCE),
        ],
        rubric=TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
        with_trace=(
            dd.TraceType.ALL_MESSAGES if config.include_trace else dd.TraceType.NONE
        ),
    )
    return judge
