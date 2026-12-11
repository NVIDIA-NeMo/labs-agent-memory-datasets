# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Custom generation of a complete MCP environment."""

import asyncio

import data_designer.config as dd
from pydantic import RootModel

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import (
    BLUEPRINT_COLUMN,
    DATASET_TASK_COLUMN,
    SCENARIO_DESCRIPTION_COLUMN,
    TOOL_STATE_COLUMN,
)
from nemo_memory_datasets.generators import CustomColumnWithFeedback
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.environment.tool_state import (
    generate_tool_state,
)
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.prompts import private_guidance_prompt, template_inputs


def build_environment_column(config: GenerationConfig) -> dd.CustomColumnConfig:
    """Generate validated server states within one complete-candidate retry budget."""
    definitions = config.domain.mcp_servers
    rules = private_guidance_prompt(config.domain.environment_rules)

    async def generate(row, models, feedback, *, conversations):
        task = DatasetTask.model_validate(row[DATASET_TASK_COLUMN])
        blueprint = TaskBlueprint.model_validate(row[BLUEPRINT_COLUMN])
        tasks = [
            asyncio.create_task(
                generate_tool_state(
                    model=models[config.model.alias],
                    task=task,
                    blueprint=blueprint,
                    scenario_description=row[SCENARIO_DESCRIPTION_COLUMN],
                    definition=definition,
                    feedback=feedback,
                    conversation=conversations[definition.name],
                    row=row,
                    environment_rules=rules,
                )
            )
            for definition in definitions
        ]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            # Join sibling calls before a retry reuses their conversations.
            for child in tasks:
                child.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        states, histories = {}, {}
        for definition, (state, trace) in zip(definitions, results, strict=True):
            states[definition.name] = state.model_dump(mode="json")
            histories[definition.name] = trace
        return RootModel[dict[str, dict]](states), histories

    return CustomColumnWithFeedback(
        name=TOOL_STATE_COLUMN,
        storage_encoding="json",
        generation_function=generate,
        with_conversations=True,
        required_columns=[
            BLUEPRINT_COLUMN,
            DATASET_TASK_COLUMN,
            SCENARIO_DESCRIPTION_COLUMN,
            *(
                column
                for definition in definitions
                for column in definition.seed_finalizer_columns
            ),
            *template_inputs(
                config.domain.environment_rules,
                *(definition.state_generation_hint for definition in definitions),
            ),
        ],
        model_aliases=[config.model.alias],
        run_config=config.run_config,
        with_trace=dd.TraceType.ALL_MESSAGES
        if config.include_trace
        else dd.TraceType.NONE,
        trace_names=[definition.name for definition in definitions],
    )
