# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier generation and prompt tests."""

import json
from copy import deepcopy

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pandas as pd
import pyarrow.parquet as pq
import pytest
from data_designer.config.utils.storage_encoding import encode_storage_table
from data_designer.config.utils.storage_schema import JsonStoragePlan
from data_designer.engine.models.clients.adapters.openai_compatible import (
    OpenAICompatibleClient,
)
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.interface import DataDesigner

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask
from nemo_memory_datasets.generators.stages.verifier import Verifier
from nemo_memory_datasets.generators.stages.verifier.generated import (
    GeneratedOracle,
    GeneratedVerifier,
    ProposedToolCall,
)
from nemo_memory_datasets.generators.stages.verifier.generation import (
    build_verifier_stage,
)
from nemo_memory_datasets.model_setup import ModelSetup
from tests.integration.generators.stage_helpers import (
    assert_notes_tools,
    run_column,
)
from tests.prompt_helpers import json_after, literal_after, section, user_prompt


@pytest.mark.parametrize(
    ("verifier_hint", "failure"),
    [(hint, None) for hint in [None, "", "VERIFIER-GENERATION-ONLY"]]
    + [(None, failure) for failure in ["checks", "calls", "response"]],
)
def test_verifier_generation_builds_complete_oracles(
    tmp_path, monkeypatch, verifier_hint, failure, greenhouse_state
):
    write_probe = {
        "probe_id": "plant-choice",
        "expected_in": "write",
        "description": "The user chose plant A1.",
    }
    read_probe = {**write_probe, "expected_in": "read"}
    generated_verifier = GeneratedVerifier.model_validate(
        {
            "steps": [
                {
                    "step_id": "step-1",
                    "checks": [
                        {
                            "category": "current_instructions",
                            "type": "tool_state",
                            "check_id": "saved-a",
                            "description": "Plant A1 has bright light.",
                            "server": "greenhouse",
                            "query": "SELECT EXISTS (SELECT 1 FROM plants WHERE name='A1' AND light='bright')",
                        },
                        {
                            "category": "current_instructions",
                            "type": "agent_response_includes",
                            "check_id": "names-a",
                            "description": "The response names plant A1.",
                            "key_detail": "plant A1",
                        },
                    ],
                },
                {
                    "step_id": "step-2",
                    "checks": [
                        {
                            "type": "tool_state",
                            "check_id": "queued-a",
                            "category": "memory_application",
                            "description": "Plant A1 is planted.",
                            "server": "greenhouse",
                            "query": "SELECT EXISTS (SELECT 1 FROM plants WHERE name='A1' AND stage='seed')",
                        },
                        {
                            "category": "current_instructions",
                            "type": "agent_response_includes",
                            "check_id": "confirms-a",
                            "description": "The response confirms plant A1.",
                            "key_detail": "plant A1",
                        },
                    ],
                },
            ]
        }
    )
    responses = [generated_verifier]
    responses.extend(
        GeneratedOracle(
            calls=[
                ProposedToolCall(
                    server="greenhouse",
                    tool="list_plants",
                    arguments={},
                ),
                ProposedToolCall(
                    server="greenhouse",
                    tool="set_light",
                    arguments={
                        "plant_id": greenhouse_state["plants"][0]["id"],
                        "light": "bright",
                    },
                ),
            ],
            response=response,
        )
        for response in ["Plant A1 was selected.", "Plant A1 now has bright light."]
    )
    responses = [response.model_dump(mode="json") for response in responses]
    expected_oracles = responses[1:]
    if failure == "checks":
        invalid = deepcopy(responses[0])
        invalid["steps"][0]["step_id"] = "unknown"
        responses.insert(0, invalid)
    elif failure in {"calls", "response"}:
        invalid = deepcopy(responses[2])
        if failure == "calls":
            invalid["calls"][1]["arguments"]["plant_id"] = 42
        else:
            del invalid["response"]
        responses[2:2] = [invalid, responses[1]]
    responses = iter(responses)

    requests = []

    async def respond(client, request):
        requests.append(request)
        return ChatCompletionResponse(
            message=AssistantMessage(content=json.dumps(next(responses)))
        )

    # DataDesigner constructs clients internally; replace the provider boundary.
    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(OpenAICompatibleClient, "acompletion", respond)
    model_config = dd.ModelConfig(
        alias="test-model",
        model="test-model",
        provider="test-provider",
        skip_health_check=True,
        inference_parameters=dd.ChatCompletionInferenceParams(),
    )
    domain = greenhouse_domain.model_copy(
        update={
            "task_generation_hint": "TASK-GENERATION-ONLY",
            "verifier_generation_hint": verifier_hint,
        }
    )
    stage = build_verifier_stage(
        GenerationConfig(
            domain=domain,
            run_config=dd.RunConfig(max_conversation_correction_steps=1),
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
    row = {
        "blueprint": {
            "title": "Remember a plant",
            "description": "Choose a plant and use that choice later.",
            "stressors": ["continuity_recall"],
            "dependencies": [
                {
                    "dependency_id": "plant-choice",
                    "fact": "The user chose plant A1.",
                    "written_in_step_index": 1,
                    "read_in_step_indices": [2],
                }
            ],
            "step_briefs": [
                {
                    "summary": "Choose a plant.",
                    "key_details": ["Plant A1 is selected."],
                    "write_dependency_ids": ["plant-choice"],
                    "read_dependency_ids": [],
                },
                {
                    "summary": "Use the chosen plant.",
                    "key_details": ["The choice is not restated."],
                    "write_dependency_ids": [],
                    "read_dependency_ids": ["plant-choice"],
                },
            ],
        },
        "dataset_task": {
            "task_id": "task-1",
            "title": "Remember a plant",
            "description": "Choose a plant and use that choice later.",
            "stressors": ["continuity_recall"],
            "steps": [
                {
                    "step_id": "step-1",
                    "name": "Choose",
                    "workload": {
                        "workload_id": "workload-1",
                        "user_turns": ["Help me choose a plant."],
                    },
                },
                {
                    "step_id": "step-2",
                    "name": "Use",
                    "workload": {
                        "workload_id": "workload-2",
                        "user_turns": ["Set my choice to bright light."],
                    },
                },
            ],
        },
        "tool_state": {"greenhouse": greenhouse_state},
    }
    # Numeric species names are ordinary state data.
    row["tool_state"]["greenhouse"]["species"][0]["name"] = "1989"

    seed = tmp_path / "seed.parquet"
    # Match the preceding environment stage's declared Parquet representation.
    pq.write_table(
        encode_storage_table(
            pd.DataFrame([row]), JsonStoragePlan(columns={"tool_state": [[]]})
        ),
        seed,
    )
    stage.builder.with_seed_dataset(dd.LocalFileSeedSource(path=str(seed)))
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[
            dd.ModelProvider(
                name="test-provider",
                endpoint="http://localhost",
                provider_type="openai",
            )
        ],
    )
    workflow = designer.compose_workflow(name="verifier")
    workflow.add_stage(stage.name, stage.builder, num_records=1)
    result = workflow.run().load_dataset().iloc[0]
    verifier = Verifier.model_validate(result["verifier"])
    assert result["verifier"] == verifier.model_dump(mode="json")
    assert result["verifier_checks"] == generated_verifier.model_dump(mode="json")
    assert result["verifier_oracles"] == [
        step.oracle.model_dump(mode="json") for step in verifier.steps
    ]
    assert [
        [probe.model_dump(mode="json") for probe in step.memory_probes]
        for step in verifier.steps
    ] == [
        [write_probe],
        [read_probe],
    ]
    assert all(
        step.oracle is not None
        and step.oracle.calls[0].tool == "list_plants"
        and step.oracle.calls[0].arguments == {}
        and step.oracle.calls[1].arguments
        == {"plant_id": greenhouse_state["plants"][0]["id"], "light": "bright"}
        for step in verifier.steps
    )
    assert [step.oracle.response for step in verifier.steps if step.oracle] == [
        "Plant A1 was selected.",
        "Plant A1 now has bright light.",
    ]
    # Each retry retains the original context in its first user message.
    check_requests = [
        request for request in requests if "## Task steps" in user_prompt(request)
    ]
    oracle_requests = [
        request
        for request in requests
        if "## Current-step intent" in user_prompt(request)
    ]
    assert len(check_requests) == (2 if failure == "checks" else 1)
    assert len(oracle_requests) == (4 if failure in {"calls", "response"} else 2)
    assert result["verifier_checks__attempts"] == len(check_requests)
    assert result["verifier_oracles__attempts"] == (
        2 if failure in {"calls", "response"} else 1
    )

    for request in check_requests:
        prompt = user_prompt(request)
        assert (
            json_after(prompt, "<response_schema>\n")
            == GeneratedVerifier.model_json_schema()
        )
        if verifier_hint:
            assert section(prompt, "Domain verifier guidance") == verifier_hint
        else:
            assert "## Domain verifier guidance\n\n" not in prompt

    for index, request in enumerate(oracle_requests):
        step_index = index % len(row["dataset_task"]["steps"])
        brief = row["blueprint"]["step_briefs"][step_index]
        direction = "write" if step_index == 0 else "read"
        prompt = user_prompt(request)
        assert (
            json_after(prompt, "## Finalized initial MCP tool state\n\n")
            == row["tool_state"]
        )
        assert json_after(prompt, "## Current-step intent\n\n") == {
            "summary": brief["summary"],
            "details": brief["key_details"],
            "dependencies": [
                {
                    "dependency_id": "plant-choice",
                    "expected_in": direction,
                    "fact": row["blueprint"]["dependencies"][0]["fact"],
                }
            ],
        }
        assert json_after(prompt, "## Expected memory probes\n\n") == [
            {
                "probe_id": "plant-choice",
                "expected_in": direction,
                "description": row["blueprint"]["dependencies"][0]["fact"],
            }
        ]
        assert json_after(prompt, "## Prior planned steps\n\n") == [
            {
                "request": row["dataset_task"]["steps"][previous]["workload"][
                    "user_turns"
                ],
                **expected_oracles[previous],
            }
            for previous in range(step_index)
        ]
        assert (
            json_after(prompt, "<response_schema>\n")
            == GeneratedOracle.model_json_schema()
        )
        assert "VERIFIER-GENERATION-ONLY" not in prompt
        assert "TASK-GENERATION-ONLY" not in prompt

    if failure == "checks":
        assert "generated verifier step IDs must match task order" in user_prompt(
            check_requests[1], -1
        )
    elif failure in {"calls", "response"}:
        feedback = user_prompt(oracle_requests[2], -1)
        assert "Validation feedback" in feedback
        assert ("arguments.plant_id" if failure == "calls" else "response") in feedback


def test_private_context_reaches_checks_and_reference_planning(
    make_model,
    notes_config,
    notes_row,
    generated_task,
    expected_runtime_rules,
    notes_definition,
):
    stage = build_verifier_stage(notes_config)
    checks = stage.builder.get_column_config("verifier_checks")
    assert {"blueprint", "dataset_task", "tool_state"} <= set(checks.required_columns)
    assert "scenario_description" not in checks.required_columns
    oracles_column = stage.builder.get_column_config("verifier_oracles")
    assert "scenario_description" not in oracles_column.required_columns
    assert "delay_days" not in oracles_column.required_columns
    task = DatasetTask.from_generated(
        generated_task,
        title="Review records",
        description="Review timing.",
        stressors=[],
    )
    notes_row["dataset_task"] = task.model_dump(mode="json")
    generated_checks = {
        "steps": [
            {
                "step_id": step.step_id,
                "checks": [
                    {
                        "type": "agent_response_includes",
                        "category": "current_instructions",
                        "check_id": name,
                        "description": description,
                        "key_detail": description,
                    }
                    for name, description in (
                        ("record", "Name the record."),
                        ("timing", "Explain the timing."),
                    )
                ],
            }
            for step in task.steps
        ]
    }
    model, client = make_model(notes_config.model_setup, [generated_checks])
    result = run_column(checks, notes_row, {model.model_alias: model})
    notes_row["verifier_checks"] = result["verifier_checks"]
    prompt = user_prompt(client.acompletion.call_args.args[0])
    assert (
        literal_after(prompt, "## Task steps\n\n") == notes_row["dataset_task"]["steps"]
    )
    assert literal_after(prompt, "## Task blueprint\n\n") == notes_row["blueprint"]
    assert (
        literal_after(prompt, "## Finalized initial MCP tool state\n\n")
        == notes_row["tool_state"]
    )
    assert json_after(prompt, "## SQLite verifier schemas\n\n") == {
        "notes": notes_definition.verifier_schema
    }
    assert section(prompt, "Domain verifier guidance") == (
        notes_config.domain.verifier_generation_hint
    )
    assert notes_config.domain.task_generation_hint not in prompt
    context = section(prompt, "Private construction context")
    assert expected_runtime_rules in context
    previous_note = notes_row["tool_state"]["notes"]["notes"][0]["value"]
    assert previous_note in context

    # Reference planning reads changed state, even if earlier checks used old guidance.
    notes_row["tool_state"]["notes"]["notes"][0]["value"] = (
        "Sample: 2 days. PRIVATE-RAW-STATE {{ literal_note }}"
    )
    oracles = [
        {
            "calls": [
                {
                    "server": "notes",
                    "tool": "add-note",
                    "arguments": {"text": f"Reviewed step {index}."},
                }
            ],
            "response": "Reviewed.",
        }
        for index in range(1, len(task.steps) + 1)
    ]
    model, client = make_model(notes_config.model_setup, oracles)
    run_column(
        stage.builder.get_column_config("verifier_oracles"),
        notes_row,
        {model.model_alias: model},
    )
    assert client.acompletion.await_count == len(task.steps)
    for index, call in enumerate(client.acompletion.call_args_list):
        prompt = user_prompt(call.args[0])
        assert_notes_tools(json_after(prompt, "## Available MCP tool servers\n\n"))
        assert (
            json_after(prompt, "## Finalized initial MCP tool state\n\n")
            == notes_row["tool_state"]
        )
        assert (
            json_after(prompt, "## User request\n\n")
            == notes_row["dataset_task"]["steps"][index]["workload"]["user_turns"]
        )
        assert (
            json_after(prompt, "## Generated completion checks\n\n")
            == notes_row["verifier_checks"]["steps"][index]["checks"]
        )
        context = section(prompt, "Private construction context")
        assert expected_runtime_rules in context
        assert notes_row["tool_state"]["notes"]["notes"][0]["value"] in context
        assert previous_note not in context
