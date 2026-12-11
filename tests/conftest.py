# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test fixtures for datagen tests."""

import pytest
from typer.testing import CliRunner

from nemo_memory_datasets.generators.stages.blueprint.schemas import (
    MemoryDependency,
    TaskBlueprint,
    TaskBlueprintStep,
)
from nemo_memory_datasets.generators.stages.verifier import Verifier
from tests.domain_fixture import greenhouse_seed

from nemo_memory_datasets.generators.stages.task import GeneratedTask, GeneratedTaskStep


@pytest.fixture()
def generated_task() -> GeneratedTask:
    """A minimal but complete GeneratedTask for testing."""
    first_step = GeneratedTaskStep(
        name="Investigate Recurring 500",
        user_turns=["My API is returning 500 errors"],
    )

    followup_step = GeneratedTaskStep(
        name="Resolve Recurring Follow-Up",
        user_turns=["The API is slow again, similar to last time"],
    )

    return GeneratedTask(
        steps=[first_step, followup_step],
    )


SAMPLED_PARAMS = {
    "n_task_steps": 2,
    "customer_name": "meridian",
    "project_name": "ecommerce-api",
    "stressor_template": "continuity_recall",
    "tech_stack": "Python / FastAPI / Redis",
    "root_cause_category": "dns_resolution_failure",
}


@pytest.fixture
def cli_runner():
    return CliRunner(env={"PYTHON_DOTENV_DISABLED": "1"})


@pytest.fixture
def task_blueprint() -> TaskBlueprint:
    return TaskBlueprint(
        title="Webhook Endpoint Drift",
        description="The second task step requires the endpoint discovered in the first.",
        stressors=["continuity_recall"],
        dependencies=[
            MemoryDependency(
                dependency_id="dep-webhook-endpoint",
                fact="Acme webhook retries should target the v2 endpoint.",
                written_in_step_index=1,
                read_in_step_indices=[2],
            )
        ],
        step_briefs=[
            TaskBlueprintStep(
                summary="Discover and fix the stale webhook endpoint.",
                key_details=["The task reveals that v2 is the durable endpoint."],
                write_dependency_ids=["dep-webhook-endpoint"],
                read_dependency_ids=[],
            ),
            TaskBlueprintStep(
                summary="Fix a follow-up retry failure using the endpoint from memory.",
                key_details=["The user does not restate the endpoint."],
                write_dependency_ids=[],
                read_dependency_ids=["dep-webhook-endpoint"],
            ),
        ],
    )


@pytest.fixture
def verifier_example() -> Verifier:
    return Verifier.model_validate(
        {
            "steps": [
                {
                    "step_id": "step-1",
                    "memory_probes": [
                        {
                            "probe_id": "plant-choice",
                            "expected_in": "write",
                            "description": "The user chose plant A1.",
                        }
                    ],
                    "oracle": {
                        "response": "Plant A1 was selected.",
                        "calls": [
                            {
                                "server": "greenhouse",
                                "tool": "set_light",
                                "arguments": {
                                    "plant_id": str(greenhouse_seed().plants[0].id),
                                    "light": "bright",
                                },
                            }
                        ],
                    },
                    "checks": [
                        {
                            "category": "current_instructions",
                            "type": "tool_state",
                            "check_id": "planted-a",
                            "description": "Plant A1 has the requested light.",
                            "server": "greenhouse",
                            "query": "SELECT 1",
                        },
                        {
                            "category": "current_instructions",
                            "type": "agent_response_includes",
                            "check_id": "names-a",
                            "description": "The response names plant A1",
                            "key_detail": "plant A1",
                        },
                    ],
                }
            ]
        }
    )


@pytest.fixture
def candidate():
    seed = greenhouse_seed()
    target = next(plant for plant in seed.plants if plant.name == "A1")
    steps, verifiers = [], []
    for index, light in enumerate(("bright", "dim", None), start=1):
        step_id = f"step-{index}"
        steps.append(
            {
                "step_id": step_id,
                "name": step_id,
                "workload": {
                    "workload_id": step_id,
                    "user_turns": [
                        f"Set A1's light to {light}." if light else "List the plants."
                    ],
                },
            }
        )
        verifiers.append(
            {
                "step_id": step_id,
                "oracle": {
                    "calls": [
                        {
                            "server": "greenhouse",
                            "tool": "set_light" if light else "list_plants",
                            "arguments": {"plant_id": str(target.id), "light": light}
                            if light
                            else {},
                        }
                    ],
                    "response": "The requested work is complete.",
                },
                "memory_probes": [
                    {
                        "probe_id": "private-probe",
                        "expected_in": "read",
                        "description": "Private memory evidence.",
                    }
                ],
                "checks": [
                    {
                        "category": "current_instructions",
                        "type": "tool_state",
                        "check_id": "light",
                        "server": "greenhouse",
                        "description": "Check A1's light.",
                        "role": "outcome" if light else "invariant",
                        "query": f"SELECT COUNT(*)=1 FROM plants WHERE name='A1' AND light='{light or 'dim'}'",
                    },
                    {
                        "category": "current_instructions",
                        "type": "tool_state",
                        "check_id": "reserve",
                        "server": "greenhouse",
                        "description": "Keep C2 in storage.",
                        "role": "invariant",
                        "query": "SELECT COUNT(*)=1 FROM plants WHERE name='C2' AND stage='stored'",
                    },
                ],
            }
        )
    return {
        "input_id": "input-1",
        "blueprint": {"private": "Private intent."},
        "dataset_task": {
            "task_id": "task-1",
            "title": "Plant lighting",
            "description": "Change and restore light.",
            "stressors": [],
            "steps": steps,
        },
        "tool_state": {"greenhouse": seed.model_dump(mode="json")},
        "verifier": {"steps": verifiers},
    }
