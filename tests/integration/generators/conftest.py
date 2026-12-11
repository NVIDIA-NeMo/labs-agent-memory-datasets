# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for generation stage tests."""

import json
from unittest.mock import create_autospec

import data_designer.config as dd
import pytest
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.base import ModelClient
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.engine.models.facade import ModelFacade

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
)
from tests.state_stores import NotesServer


@pytest.fixture
def notes_definition():
    return McpServerDefinition(
        server=NotesServer,
        runtime=ContainerImage(image="example:latest"),
        state_generation_hint="Begin on {{ initial_business_date }}. Use {{ delay_days }} days. Follow {{ blueprint.title }}. Scenario: {{ scenario_description }}.\n\nKeep runtime records available.",
    )


@pytest.fixture
def notes_config(notes_definition, stage_model_setup):
    return GenerationConfig(
        domain=DomainDefinition(
            name="notes",
            input_columns=(),
            scenario_prompt="Describe a {{ scenario_kind }} record review.\n\n{{ record_note }}",
            task_generation_hint="TASK-HINT: review the supplied notes.",
            verifier_generation_hint="VERIFIER-HINT: check requested note changes.",
            environment_rules="PRIVATE-RULE: processing takes {{ delay_days }} days. Routine records bypass the processing delay. The agent must infer this behavior from history. Scenario: {{ scenario_description }}.",
            environment_dynamics_hint=(
                '{% for note in tool_state["notes"]["notes"] %}'
                "{{ note.value }}"
                "{% endfor %}"
            ),
            mcp_servers=(notes_definition,),
        ),
        model_setup=stage_model_setup,
        run_config=dd.RunConfig(
            max_conversation_correction_steps=1, max_conversation_restarts=0
        ),
        include_trace=True,
    )


@pytest.fixture
def notes_row(task_blueprint):
    blueprint = task_blueprint.model_dump(mode="json")
    return {
        "scenario_kind": "service-audit",
        "record_note": "Keep {{ literal_note }}.\n\n### Supplied heading\n\nReview this detail.",
        "scenario_description": "Review {{ processing }} history across sessions.",
        "blueprint": blueprint,
        "initial_business_date": "2026-01-05",
        "delay_days": 4,
        "n_task_steps": 2,
        "stressor_template": "continuity_recall",
        "memory_dependency_source": "user_provided_fact",
        "tool_state": {
            "notes": {
                "notes": [
                    {
                        "value": "Sample: 4 days. PRIVATE-RAW-STATE {{ literal_note }}",
                    }
                ]
            }
        },
    }


@pytest.fixture
def expected_runtime_rules(notes_row):
    return (
        f"PRIVATE-RULE: processing takes {notes_row['delay_days']} days. "
        "Routine records bypass the processing delay. "
        "The agent must infer this behavior from history. "
        f"Scenario: {notes_row['scenario_description']}."
    )


@pytest.fixture
def make_model():
    """Build a real model facade backed by explicit fake completion responses."""

    def build(model_setup, responses):
        client = create_autospec(ModelClient, instance=True, spec_set=True)
        client.acompletion.side_effect = (
            responses
            if callable(responses)
            else [
                ChatCompletionResponse(
                    message=AssistantMessage(content=json.dumps(response))
                )
                for response in responses
            ]
        )
        return ModelFacade(
            model_config=model_setup.model,
            model_provider_registry=ModelProviderRegistry(
                providers=[model_setup.provider]
            ),
            client=client,
        ), client

    return build


@pytest.fixture
def stage_model_setup():
    """Use one test model for stages with a fake completion client."""
    provider = dd.ModelProvider(
        name="test-provider",
        endpoint="https://example.invalid/v1",
        provider_type="openai",
    )
    return ModelSetup(
        provider=provider,
        model=dd.ModelConfig(
            alias="test-model", model="test-model", provider=provider.name
        ),
    )
