# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable generation helpers for task-specific tool state."""

from data_designer.engine.models.facade import ModelFacade
from pydantic import BaseModel

from nemo_memory_datasets.generators import (
    Conversation,
    Trace,
    generate_structured,
)
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.prompts import (
    format_mcp_tool_servers,
    format_prompt_literal,
    format_prompt_section,
)
from nemo_memory_datasets.tool_servers import McpServerDefinition


async def generate_tool_state(
    *,
    model: ModelFacade,
    task: DatasetTask,
    blueprint: TaskBlueprint,
    scenario_description: str,
    definition: McpServerDefinition,
    row: dict,
    feedback: str = "",
    conversation: Conversation | None = None,
    environment_rules: str = "",
) -> tuple[BaseModel, Trace]:
    """Make one structured call and validate its finalized database seed."""
    generation_model = definition.generation_model or definition.seed_model
    finalize = None
    if generation_model is not definition.seed_model:
        finalize = getattr(definition.seed_model, "from_generated", None)
        if not callable(finalize):
            raise TypeError(
                f"{definition.seed_model.__name__} must define from_generated() when "
                "generation_model and seed_model differ"
            )

    def finalize_state(generated: BaseModel, context: dict) -> BaseModel:
        seed = finalize(generated, **context) if finalize is not None else generated
        definition.server.store_type.validate_seed(seed)
        return seed

    return await generate_structured(
        name=f"{definition.name}_state",
        row=row,
        models={model.model_alias: model},
        model_alias=model.model_alias,
        conversation=conversation,
        prompt=_build_tool_state_prompt(
            blueprint=blueprint,
            task=task,
            scenario_description=scenario_description,
            definition=definition,
            generation_model_name=generation_model.__name__,
            environment_rules=environment_rules,
        ),
        generation_schema=generation_model,
        feedback=feedback,
        finalizer=finalize_state,
        finalizer_required_columns=list(definition.seed_finalizer_columns),
    )


def _build_tool_state_prompt(
    *,
    blueprint: TaskBlueprint,
    task: DatasetTask,
    scenario_description: str,
    definition: McpServerDefinition,
    generation_model_name: str,
    environment_rules: str = "",
) -> str:
    prompt = f"""\
Generate initial state for the {definition.name!r} tool.

The state must validate as {generation_model_name}. Make it coherent with the
scenario, blueprint, dataset task, and registered tool behavior, including the
user-visible goals, initial catalog/data, and mutable user-owned state that the
tools may update.

Treat the result as the snapshot immediately before the first task step starts.
Include prerequisites needed to execute the task, but do not perform the task
itself. Do not include any state change or outcome that a task step asks the
agent to produce. Leave changes expected from tool calls unapplied so later
steps observe only changes the agent actually makes.

Keep information meant to depend on prior conversation out of seed names, IDs,
descriptions, ordering and unrelated fields. Do not encode a future choice or
target association indirectly. Preserve facts needed for the sampled dependency
source: reconstruction tasks still need their operational evidence, and future
choices need legitimate candidate records. Do not seed future task history.

Scenario:
{scenario_description}

Task blueprint:
{blueprint.model_dump_json(indent=2)}

Dataset task:
{task.model_dump_json(indent=2)}
"""
    sections = [format_prompt_literal(prompt.rstrip())]
    if environment_rules:
        sections.append(
            format_prompt_section("Private runtime rules", environment_rules)
        )
    sections.append(
        format_prompt_literal(
            f"Registered MCP tools:\n{format_mcp_tool_servers((definition,), as_json=True)}"
        )
    )
    if definition.state_generation_hint:
        sections.append(
            format_prompt_section(
                "Additional domain guidance", definition.state_generation_hint
            )
        )
    return "\n\n".join(sections)
