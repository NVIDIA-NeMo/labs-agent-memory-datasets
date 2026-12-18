# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier unit tests using fake tool schemas and state, with no runnable domain."""

from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment
import numpy as np
import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.verifier import Oracle, ToolCall, Verifier
from nemo_memory_datasets.generators.stages.verifier.generated import (
    GeneratedOracle,
    ProposedToolCall,
)
from nemo_memory_datasets.generators.stages.verifier.generation import (
    _finalize_oracle,
    _probes,
)
from nemo_memory_datasets.generators.stages.verifier.prompts import _prompt
from tests.prompt_helpers import json_after


@pytest.fixture
def fake_tool_specs():
    return {
        "fake_server": {
            "fake_tool": {
                "name": "fake_tool",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "first_id": {"type": "string", "format": "uuid"},
                        "second_id": {"type": "string", "format": "uuid"},
                        "choice": {
                            "type": "string",
                            "enum": ["fake-choice-a", "fake-choice-b"],
                        },
                    },
                    "required": ["first_id", "second_id", "choice"],
                    "additionalProperties": False,
                },
            }
        }
    }


@pytest.fixture
def fake_oracle():
    return GeneratedOracle(
        response="Fake response.",
        calls=[
            ProposedToolCall(
                server="fake_server",
                tool="fake_tool",
                arguments={
                    "first_id": "00000000-0000-0000-0000-000000000001",
                    "second_id": "00000000-0000-0000-0000-000000000002",
                    "choice": "fake-choice-a",
                },
            )
        ],
    )


def test_verifier_allows_omitted_oracle():
    restored = Verifier.model_validate(
        {
            "steps": [
                {
                    "step_id": "fake-step",
                    "checks": [
                        {
                            "type": "agent_response_includes",
                            "check_id": f"fake-check-{index}",
                            "description": "Fake check.",
                            "category": "current_instructions",
                            "key_detail": f"fake-value-{index}",
                        }
                        for index in range(2)
                    ],
                }
            ]
        }
    )

    assert restored.steps[0].oracle is None


def test_oracle_requires_response():
    with pytest.raises(ValidationError, match="response"):
        Oracle.model_validate(
            {"calls": [{"server": "fake_server", "tool": "fake_tool", "arguments": {}}]}
        )


@pytest.mark.parametrize(
    "value", [None, ["fake-value-1", "fake-value-2"]], ids=["null", "array"]
)
def test_tool_call_preserves_json_arguments(value):
    # ToolCall stores literal JSON; finalization checks tool-specific arguments.
    arguments = {"value": value}
    call = ToolCall.model_validate(
        {
            "server": "fake_server",
            "tool": "fake_tool",
            "arguments": arguments,
        }
    )

    assert call.arguments == arguments
    assert ToolCall.model_validate_json(call.model_dump_json()).arguments == arguments


def test_prompt_serializes_complete_numpy_backed_state():
    fake_items = np.array(
        [{"id": f"fake-item-{index}"} for index in range(1_100)], dtype=object
    )

    prompt = _prompt(
        "Generate a fake oracle.",
        {"Tool state": {"fake_server": {"items": fake_items}}},
    )
    rendered = (
        ImmutableSandboxedEnvironment(undefined=StrictUndefined)
        .from_string(prompt)
        .render()
    )

    assert json_after(rendered, "## Tool state\n\n") == {
        "fake_server": {"items": fake_items.tolist()}
    }


def test_probes_are_constructed_from_blueprint_dependencies():
    intent = {
        "dependencies": [
            {
                "dependency_id": "fake-dependency",
                "expected_in": "read",
                "fact": "The selected value is fake-value.",
            }
        ]
    }
    assert [probe.model_dump() for probe in _probes(intent)] == [
        {
            "probe_id": "fake-dependency",
            "expected_in": "read",
            "description": "The selected value is fake-value.",
        }
    ]


def test_oracle_finalization_preserves_calls_and_response(fake_oracle, fake_tool_specs):
    expected = fake_oracle.model_dump(mode="json")

    oracle = _finalize_oracle(fake_oracle, fake_tool_specs)

    assert oracle.model_dump(mode="json") == expected


def test_oracle_finalization_rejects_unknown_tools(fake_oracle, fake_tool_specs):
    fake_oracle.calls[0].tool = "missing_fake_tool"

    with pytest.raises(ValueError, match="unknown oracle MCP tool"):
        _finalize_oracle(fake_oracle, fake_tool_specs)


def test_oracle_finalization_validates_arguments_against_tool_schema(
    fake_oracle, fake_tool_specs
):
    fake_oracle.calls[0].arguments.update(
        {"first_id": "not-a-uuid", "second_id": "also-not-a-uuid"}
    )

    with pytest.raises(ValueError) as exc_info:
        _finalize_oracle(fake_oracle, fake_tool_specs)

    message = str(exc_info.value)
    assert "invalid oracle arguments for fake_server.fake_tool" in message
    assert "arguments.first_id: 'not-a-uuid' is not a 'uuid'" in message
    assert "arguments.second_id: 'also-not-a-uuid' is not a 'uuid'" in message


def test_oracle_finalization_rejects_invalid_tool_choice(fake_oracle, fake_tool_specs):
    fake_oracle.calls[0].arguments["choice"] = "invalid-fake-choice"

    with pytest.raises(
        ValueError, match="arguments.choice: 'invalid-fake-choice' is not one of"
    ):
        _finalize_oracle(fake_oracle, fake_tool_specs)
