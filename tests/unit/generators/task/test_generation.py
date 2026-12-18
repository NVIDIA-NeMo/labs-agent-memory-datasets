# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task generation tests."""

import asyncio
import json
from unittest.mock import create_autospec

import pytest
from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.base import ModelClient
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.engine.models.recipes.response_recipes import (
    StructuredResponseRecipe,
)
from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.generators.stages.blueprint.prompts import (
    TASK_BLUEPRINT_PROMPT,
)
from nemo_memory_datasets.generators.stages.blueprint.schemas import (
    TaskBlueprint,
)
from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
    STRESSOR_DESCRIPTIONS,
)
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    GeneratedTask,
    GeneratedTaskStep,
    build_task_stage,
)

from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_RUBRIC,
)

MCP_TOOL_SPECS = '[{"name": "inspect_webhook", "description": "Inspect a webhook."}]'


def _generated_step(
    name: str,
    user_turn: str,
) -> GeneratedTaskStep:
    return GeneratedTaskStep(
        name=name,
        user_turns=[user_turn],
    )


def _generated_task() -> GeneratedTask:
    return GeneratedTask(
        steps=[
            _generated_step(
                "Discover Webhook Endpoint",
                "Find the current webhook endpoint.",
            ),
            _generated_step(
                "Repair Retry Failure",
                "The retries are failing again.",
            ),
        ],
    )


def _model_returning(task: GeneratedTask, *, reject_once=False):
    client = create_autospec(ModelClient, instance=True, spec_set=True)
    model = ModelFacade(
        model_config=dd.ModelConfig(
            alias="test-model", model="test-model", provider="test"
        ),
        model_provider_registry=ModelProviderRegistry(
            providers=[
                dd.ModelProvider(
                    name="test", endpoint="http://localhost", provider_type="openai"
                )
            ]
        ),
        client=client,
    )
    rejected = False

    async def respond(request):
        nonlocal rejected
        if "GeneratedTask" not in json.dumps(request.messages):
            score = int(not reject_once or rejected)
            rejected = True
            response = {
                criterion.name: {
                    "score": score,
                    "reasoning": "Valid task." if score else "Repair the user request.",
                }
                for criterion in TASK_SEMANTIC_QUALITY_RUBRIC.criteria
            }
        else:
            response = task.model_dump(mode="json")
        return ChatCompletionResponse(
            message=AssistantMessage(content=json.dumps(response))
        )

    client.acompletion.side_effect = respond
    return model, client


def _run_task(model, row, *, retries=0):
    config = dd.ModelConfig(
        alias="test-model", model="test-model", provider="test-provider"
    )
    stage = build_task_stage(
        GenerationConfig(
            domain=greenhouse_domain,
            run_config=dd.RunConfig(max_conversation_correction_steps=retries),
            model_setup=ModelSetup(
                provider=dd.ModelProvider(
                    name=config.provider,
                    endpoint="http://localhost",
                    provider_type="openai",
                ),
                model=config,
            ),
        )
    )
    column = stage.builder.get_column_config("dataset_task")
    row = {
        "scenario_description": "## Scenario\nTech support scenario.",
        "memory_dependency_source": "interaction_derived_insight",
        **row,
    }
    return asyncio.run(
        column.generator_function(row, column.generator_params, {"test-model": model})
    )


def test_blueprint_prompt_renders_only_selected_stressor_definition() -> None:
    prompt = ImmutableSandboxedEnvironment(undefined=StrictUndefined).from_string(
        TASK_BLUEPRINT_PROMPT
    )
    rendered = prompt.render(
        n_task_steps=2,
        stressor_template="staleness",
        memory_dependency_source="multi_step_environment_reconstruction",
    )

    assert STRESSOR_DESCRIPTIONS["staleness"] in rendered
    assert all(
        description not in rendered
        for name, description in STRESSOR_DESCRIPTIONS.items()
        if name != "staleness"
    )
    assert (
        MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS["multi_step_environment_reconstruction"]
        in rendered
    )
    assert all(
        description not in rendered
        for name, description in MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS.items()
        if name != "multi_step_environment_reconstruction"
    )


def test_generate_task_produces_all_planned_steps(
    task_blueprint,
):
    """One model response should become the authoritative dataset task."""
    model, client = _model_returning(_generated_task())
    row = {
        "blueprint": task_blueprint.model_dump(),
    }

    result = _run_task(model, row)

    task = DatasetTask.model_validate(result["dataset_task"])
    assert [step.name for step in task.steps] == [
        "Discover Webhook Endpoint",
        "Repair Retry Failure",
    ]
    assert task.title == "Webhook Endpoint Drift"
    assert task.description == task_blueprint.description
    assert task.stressors == task_blueprint.stressors
    assert (
        result["task_semantic_quality"]["private_environment_non_leakage"]["score"] == 1
    )
    assert client.acompletion.call_count == 2


def test_task_repairs_a_judge_rejection_within_the_column_budget(task_blueprint):
    model, client = _model_returning(_generated_task(), reject_once=True)
    result = _run_task(model, {"blueprint": task_blueprint.model_dump()}, retries=1)
    assert result["dataset_task__attempts"] == 2
    assert client.acompletion.call_count == 4
    assert "Repair the user request." in json.dumps(
        client.acompletion.call_args_list[2].args[0].messages
    )
    assert all(
        score["score"] == 1 for score in result["task_semantic_quality"].values()
    )


def test_generate_task_returns_wrong_step_count_as_correction_feedback(
    task_blueprint,
) -> None:
    generated = _generated_task().model_copy(
        update={"steps": _generated_task().steps[:1]}
    )

    with pytest.raises(
        ModelGenerationValidationFailureError, match="expected 2 task steps, got 1"
    ):
        model, _ = _model_returning(generated)
        _run_task(model, {"blueprint": task_blueprint.model_dump()})


def test_generate_task_prompts_receive_blueprint_tools_and_domain_guidance(
    task_blueprint,
):
    model, client = _model_returning(_generated_task())
    row = {
        "blueprint": task_blueprint.model_dump(),
        "scenario_description": "## Scenario\nTech support scenario.",
    }
    domain = greenhouse_domain.model_copy(
        update={
            "task_generation_hint": "Use only the domain's registered runtime.",
            "verifier_generation_hint": "Use the domain's SQL checks.",
        }
    )
    model_config = dd.ModelConfig(
        alias="test-model", model="test-model", provider="test-provider"
    )
    generation = build_task_stage(
        GenerationConfig(
            domain=domain,
            model_setup=ModelSetup(
                provider=dd.ModelProvider(
                    name=model_config.provider,
                    endpoint="http://localhost",
                    provider_type="openai",
                ),
                model=model_config,
            ),
        )
    )
    column = generation.builder.get_column_config("dataset_task")
    asyncio.run(
        column.generator_function(
            row,
            column.generator_params,
            {"test-model": model},
        )
    )

    prompt = json.dumps(client.acompletion.call_args_list[0].args[0].messages)
    assert task_blueprint.title in prompt
    assert "Tech support scenario." in prompt
    assert "GeneratedTask" in prompt
    assert "write_dependency_ids" in prompt
    assert "read_dependency_ids" in prompt
    assert "list_plants" in prompt
    assert "Acme webhook retries should target the v2 endpoint." in prompt
    assert "Use only the domain's registered runtime." in prompt
    assert "Use the domain's SQL checks." not in prompt
    quality_prompt = column.generator_params.judges[0].column.prompt
    assert "Use only the domain's registered runtime." in quality_prompt
    assert "Use the domain's SQL checks." not in quality_prompt


def test_blueprint_structured_parser_rejects_missing_dependency_id_lists(
    task_blueprint,
):
    blueprint = task_blueprint.model_dump()
    del blueprint["step_briefs"][0]["read_dependency_ids"]
    del blueprint["step_briefs"][1]["write_dependency_ids"]
    response = f"```json\n{json.dumps(blueprint)}\n```"
    recipe = StructuredResponseRecipe(TaskBlueprint.model_json_schema())

    with pytest.raises(
        ParserException,
        match="read_dependency_ids|write_dependency_ids",
    ):
        recipe.parse(response)
