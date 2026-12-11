# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier check validation tests."""

from copy import deepcopy

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.verifier import Verifier
from nemo_memory_datasets.generators.stages.verifier.checks import ToolStateCheck
from nemo_memory_datasets.generators.stages.verifier.generated import (
    GeneratedVerifier,
)
from nemo_memory_datasets.generators.stages.verifier.generation import (
    _finalize_checks,
)


@pytest.mark.parametrize("category", ["current_instructions", "memory_application"])
@pytest.mark.parametrize("role", ["outcome", "invariant"])
def test_check_category_is_independent_of_role(category, role):
    check = ToolStateCheck(
        type="tool_state",
        check_id="light",
        description="The plant has the requested light.",
        category=category,
        role=role,
        server="greenhouse",
        query="SELECT 1",
    )
    assert check.category == category
    assert check.role == role
    assert check.model_dump(mode="json")["role"] == role


@pytest.mark.parametrize("check_index", [0, 1])
@pytest.mark.parametrize("category", [{}, {"category": None}, {"category": "unknown"}])
def test_check_requires_an_explicit_valid_category(
    verifier_example, check_index, category
):
    payload = verifier_example.model_dump(mode="json")
    check = payload["steps"][0]["checks"][check_index]
    del check["category"]
    check.update(category)
    with pytest.raises(ValidationError, match="category"):
        Verifier.model_validate(payload)


def _generated_verifier(
    *, step_id: str = "step-1", server: str = "greenhouse", query: str
) -> GeneratedVerifier:
    return GeneratedVerifier.model_validate(
        {
            "steps": [
                {
                    "step_id": step_id,
                    "checks": [
                        {
                            "category": "current_instructions",
                            "type": "tool_state",
                            "check_id": "state-check",
                            "description": "The requested state change exists.",
                            "server": server,
                            "query": query,
                        },
                        {
                            "category": "current_instructions",
                            "type": "agent_response_includes",
                            "check_id": "response-check",
                            "description": "The response confirms the change.",
                            "key_detail": "confirmed",
                        },
                    ],
                }
            ]
        }
    )


def _check_context(generated: GeneratedVerifier, state: dict) -> dict:
    return {
        "dataset_task": {
            "task_id": "greenhouse-task",
            "title": "Update plant lighting",
            "description": "Change the light setting.",
            "stressors": [],
            "steps": [
                {
                    "step_id": step.step_id,
                    "name": "Update plant lighting",
                    "workload": {
                        "workload_id": f"workload-{index}",
                        "user_turns": ["Update my plant lighting."],
                    },
                }
                for index, step in enumerate(generated.steps)
            ],
        },
        "tool_state": {"greenhouse": state},
    }


def test_check_validation_accepts_false_initial_outcome(greenhouse_state):
    generated = _generated_verifier(
        query=(
            "SELECT (SELECT tick FROM greenhouse_clock) "
            "> (SELECT tick FROM before.greenhouse_clock)"
        )
    )
    _finalize_checks(
        generated,
        _check_context(generated, greenhouse_state),
        domain=greenhouse_domain,
    )


def test_check_validation_allows_later_outcome_that_is_true_initially(greenhouse_state):
    state = deepcopy(greenhouse_state)
    state["plants"][0]["light"] = "bright"
    generated = _generated_verifier(
        step_id="dim-light",
        query="SELECT COUNT(*)=1 FROM plants WHERE name='A1' AND light='dim'",
    )
    generated.steps.extend(
        _generated_verifier(
            step_id="restore-light",
            query="SELECT COUNT(*)=1 FROM plants WHERE name='A1' AND light='bright'",
        ).steps
    )

    _finalize_checks(
        generated,
        _check_context(generated, state),
        domain=greenhouse_domain,
    )


@pytest.mark.parametrize(
    ("generated", "message"),
    [
        (
            _generated_verifier(server="missing", query="SELECT 0"),
            "unknown MCP server",
        ),
        (
            _generated_verifier(query="SELECT * FROM missing"),
            "no such table",
        ),
        (
            _generated_verifier(query="SELECT EXISTS (SELECT 1 FROM plants)"),
            "already passes on initial state",
        ),
    ],
)
def test_check_validation_rejects_invalid_generation(
    greenhouse_state, generated, message
):
    with pytest.raises(ValueError, match=message):
        _finalize_checks(
            generated,
            _check_context(generated, greenhouse_state),
            domain=greenhouse_domain,
        )
