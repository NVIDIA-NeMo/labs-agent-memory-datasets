# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer columns for scenario generation."""

import data_designer.config as dd
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from pydantic import BaseModel, Field, RootModel

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import SCENARIO_DESCRIPTION_COLUMN
from nemo_memory_datasets.generators import (
    JudgeFeedback,
    LLMStructuredColumnWithFeedback,
)
from nemo_memory_datasets.generators.quality import build_binary_judge_feedback
from nemo_memory_datasets.generators.stages.scenario.prompts import (
    build_scenario_prompt,
)
from nemo_memory_datasets.generators.stages.scenario.quality import (
    SCENARIO_LEVEL_ABSTRACTION_GUIDANCE,
    SCENARIO_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.prompts import (
    GLOBAL_EXECUTION_MODEL,
    format_memory_dependency_source_description_lookup,
    format_mcp_tool_servers,
    format_prompt_literal,
    format_stressor_description_lookup,
    private_guidance_prompt,
)


class GeneratedScenario(BaseModel):
    description: str = Field(min_length=1)


def _scenario_text(generated: BaseModel, context: dict) -> BaseModel:
    return RootModel[str](GeneratedScenario.model_validate(generated).description)


def build_scenario_column(
    config: GenerationConfig, *, judge: JudgeFeedback
) -> dd.CustomColumnConfig:
    """Add the generated scenario description."""
    return LLMStructuredColumnWithFeedback(
        name=SCENARIO_DESCRIPTION_COLUMN,
        model_alias=config.model.alias,
        prompt=build_scenario_prompt(
            config.domain.scenario_prompt,
            environment_rules=config.domain.environment_rules,
        ),
        generation_schema=GeneratedScenario,
        with_trace=dd.TraceType.ALL_MESSAGES
        if config.include_trace
        else dd.TraceType.NONE,
        judges=[judge],
        finalizer=_scenario_text,
        run_config=config.run_config,
    )


def build_scenario_judge_feedback(
    config: GenerationConfig,
) -> JudgeFeedback:
    """Build the native scenario judge and its acceptance rules."""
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
    return build_binary_judge_feedback(
        model_alias=config.judge_model.alias,
        judge_prompt_sections=[
            ("Sampled scenario constraints", _sampled_constraints_prompt(config)),
            ("Generated scenario", f"{{{{ {SCENARIO_DESCRIPTION_COLUMN} }}}}"),
            (
                "MCP tool definitions and semantics",
                format_prompt_literal(
                    format_mcp_tool_servers(config.domain.mcp_servers, as_json=True)
                ),
            ),
            *private_sections,
            ("Global Execution Model", GLOBAL_EXECUTION_MODEL),
            ("Gate guidance", SCENARIO_LEVEL_ABSTRACTION_GUIDANCE),
        ],
        rubric=SCENARIO_SEMANTIC_QUALITY_RUBRIC,
        with_trace=(
            dd.TraceType.ALL_MESSAGES if config.include_trace else dd.TraceType.NONE
        ),
    )


def _sampled_constraints_prompt(config: GenerationConfig) -> str:
    """Reference each relevant scenario input for Data Designer to render."""
    column_names = _collect_sampled_column_names(config)

    data_designer_references = [
        f"- {column_name}: {{{{ {column_name} }}}}"
        for column_name in sorted(column_names)
    ]
    if "stressor_template" in column_names:
        data_designer_references.append(
            f"- stressor_description: {format_stressor_description_lookup()}"
        )
    data_designer_references.append(
        "- memory_dependency_source_description: "
        f"{format_memory_dependency_source_description_lookup()}"
    )

    return (
        "\n".join(data_designer_references)
        if data_designer_references
        else "No scenario constraints were sampled."
    )


def _collect_sampled_column_names(config: GenerationConfig) -> set[str]:
    """Collect input columns for the scenario judge's faithfulness evaluation."""
    column_names = extract_keywords_from_jinja2_template(config.domain.scenario_prompt)
    for column in config.domain.input_columns:
        column_names.add(column.name)
        column_names.update(getattr(column, "side_effect_columns", ()))
    column_names.update(
        {
            "stressor_template",
            "memory_dependency_source",
        }
    )
    return column_names
