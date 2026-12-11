# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task outcome-check schema tests."""

from typing import Any

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.verifier.checks import CheckSuite
from nemo_memory_datasets.generators.stages.verifier.schemas import VerifierStep


def _step_with_check(check: dict[str, object]) -> dict[str, Any]:
    return {
        "step_id": "step-1",
        "memory_probes": [],
        "oracle": {
            "response": "Plant A1 was selected.",
            "calls": [
                {
                    "server": "greenhouse",
                    "tool": "list_plants",
                    "arguments": {},
                }
            ],
        },
        "checks": [
            check,
            {
                "category": "current_instructions",
                "check_id": "response-summary",
                "type": "agent_response_includes",
                "description": "The response summarizes the outcome.",
                "key_detail": "The requested update was completed.",
            },
        ],
    }


@pytest.mark.parametrize(
    "check",
    [
        {
            "category": "current_instructions",
            "check_id": "plant-updated",
            "type": "tool_state",
            "description": "The plant has the requested light.",
            "server": "greenhouse",
            "query": (
                "SELECT EXISTS (SELECT 1 FROM plants WHERE name='A1' AND light='bright')"
            ),
        },
        {
            "category": "current_instructions",
            "check_id": "response-confirms",
            "type": "agent_response_includes",
            "description": "The response confirms the update.",
            "key_detail": "A1 now has bright light.",
        },
    ],
)
def test_verifier_step_parses_typed_outcome_checks(
    check: dict[str, object],
) -> None:
    step = VerifierStep.model_validate(_step_with_check(check))

    assert step.checks[0].type == check["type"]
    assert step.checks[0].weight == 1.0


def test_verifier_step_preserves_check_weight() -> None:
    step = VerifierStep.model_validate(
        _step_with_check(
            {
                "category": "current_instructions",
                "check_id": "response-confirms",
                "type": "agent_response_includes",
                "description": "The response confirms the update.",
                "key_detail": "A1 now has bright light.",
                "weight": 2.5,
            }
        )
    )

    assert step.checks[0].weight == 2.5


def test_verifier_step_requires_at_least_two_checks() -> None:
    payload = _step_with_check(
        {
            "category": "current_instructions",
            "check_id": "response-confirms",
            "type": "agent_response_includes",
            "description": "The response confirms the update.",
            "key_detail": "A1 now has bright light.",
        }
    )
    payload["checks"] = payload["checks"][:1]

    with pytest.raises(ValidationError, match="at least 2"):
        VerifierStep.model_validate(payload)


@pytest.mark.parametrize("weight", [0, -1])
def test_verifier_step_rejects_non_positive_check_weight(weight: float) -> None:
    with pytest.raises(ValidationError):
        VerifierStep.model_validate(
            _step_with_check(
                {
                    "category": "current_instructions",
                    "check_id": "response-confirms",
                    "type": "agent_response_includes",
                    "description": "The response confirms the update.",
                    "key_detail": "A1 now has bright light.",
                    "weight": weight,
                }
            )
        )


@pytest.mark.parametrize("check_id", ["response: confirms", "x" * 65])
def test_verifier_step_rejects_rewardkit_incompatible_check_id(
    check_id: str,
) -> None:
    with pytest.raises(ValidationError):
        VerifierStep.model_validate(
            _step_with_check(
                {
                    "category": "current_instructions",
                    "check_id": check_id,
                    "type": "agent_response_includes",
                    "description": "The response confirms the update.",
                    "key_detail": "The update was completed.",
                }
            )
        )


def test_check_suite_rejects_unknown_tool_state_server() -> None:
    with pytest.raises(ValidationError, match="unknown servers: greenhouse"):
        CheckSuite.model_validate(
            {
                "checks": [
                    {
                        "category": "current_instructions",
                        "check_id": "plant-updated",
                        "type": "tool_state",
                        "description": "The plant has the requested light.",
                        "server": "greenhouse",
                        "query": (
                            "SELECT EXISTS (SELECT 1 FROM plants WHERE name='A1' AND light='bright')"
                        ),
                    }
                ]
            }
        )


def test_check_suite_rejects_duplicate_check_ids() -> None:
    with pytest.raises(ValidationError, match="check IDs must be unique"):
        CheckSuite.model_validate(
            {
                "checks": [
                    {
                        "category": "current_instructions",
                        "check_id": "response-detail",
                        "type": "agent_response_includes",
                        "description": "The response confirms the update.",
                        "key_detail": "The plant light was updated.",
                    },
                    {
                        "category": "current_instructions",
                        "check_id": "response-detail",
                        "type": "agent_response_includes",
                        "description": "The response names the plant.",
                        "key_detail": "The plant is named A1.",
                    },
                ]
            }
        )
