# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blueprint schema tests."""

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.blueprint.schemas import (
    MemoryDependency,
    TaskBlueprint,
    TaskBlueprintStep,
)
from nemo_memory_datasets.generators.stages.verifier.generation import _intents, _probes


def _task_blueprint_kwargs() -> dict:
    return {
        "title": "Recurring Webhook Drift",
        "description": (
            "Task steps depend on state established by earlier task steps."
        ),
        "stressors": ["continuity_recall"],
        "dependencies": [
            {
                "dependency_id": "dep-webhook-endpoint",
                "fact": (
                    "Acme webhooks should use the v2 endpoint discovered in the "
                    "first task."
                ),
                "written_in_step_index": 1,
                "read_in_step_indices": [2],
            }
        ],
        "step_briefs": [
            {
                "summary": "Find and fix the stale webhook endpoint.",
                "key_details": [
                    "The durable endpoint fact is discovered through the task."
                ],
                "write_dependency_ids": ["dep-webhook-endpoint"],
                "read_dependency_ids": [],
            },
            {
                "summary": (
                    "Handle a follow-up webhook failure without restating the endpoint."
                ),
                "key_details": ["The task requires the endpoint from step one."],
                "write_dependency_ids": [],
                "read_dependency_ids": ["dep-webhook-endpoint"],
            },
        ],
    }


def test_task_blueprint_validates_dependency_order():
    """Task blueprints should accept forward write/read dependencies."""
    blueprint = TaskBlueprint(**_task_blueprint_kwargs())

    assert blueprint.step_briefs[1].read_dependency_ids == ["dep-webhook-endpoint"]


def test_task_step_brief_requires_dependency_id_lists():
    """Dependency ID lists must be present so structured outputs emit [] explicitly."""
    schema = TaskBlueprintStep.model_json_schema()

    assert set(schema["required"]) >= {
        "write_dependency_ids",
        "read_dependency_ids",
    }
    with pytest.raises(ValidationError, match="write_dependency_ids"):
        TaskBlueprintStep(
            summary="First task.",
            key_details=["First task details."],
        )


def test_task_blueprint_rejects_unknown_dependency_id():
    """Task blueprints should reject references to missing dependencies."""
    with pytest.raises(ValidationError, match="unknown dependency") as exc_info:
        TaskBlueprint(
            title="Broken",
            description="Broken dependency references should fail.",
            stressors=["continuity_recall"],
            dependencies=[],
            step_briefs=[
                TaskBlueprintStep(
                    summary="First task.",
                    key_details=["First task details."],
                    write_dependency_ids=["missing"],
                    read_dependency_ids=[],
                ),
                TaskBlueprintStep(
                    summary="Second task.",
                    key_details=["Second task details."],
                    write_dependency_ids=[],
                    read_dependency_ids=["missing"],
                ),
            ],
        )
    assert exc_info.value.errors()[0]["type"] == "unknown_dependency_reference"


def test_task_blueprint_rejects_first_step_reads():
    """The first task step should not read from this task's memory."""
    with pytest.raises(
        ValidationError, match="first task step must not read"
    ) as exc_info:
        TaskBlueprint(
            title="Broken",
            description="The first task cannot depend on memory from this task.",
            stressors=["continuity_recall"],
            dependencies=[
                MemoryDependency(
                    dependency_id="dep-root-cause",
                    fact="The root cause was discovered earlier.",
                    written_in_step_index=1,
                    read_in_step_indices=[2],
                )
            ],
            step_briefs=[
                TaskBlueprintStep(
                    summary="First task.",
                    key_details=["First task details."],
                    write_dependency_ids=["dep-root-cause"],
                    read_dependency_ids=["dep-root-cause"],
                ),
                TaskBlueprintStep(
                    summary="Second task.",
                    key_details=["Second task details."],
                    write_dependency_ids=[],
                    read_dependency_ids=["dep-root-cause"],
                ),
            ],
        )
    assert exc_info.value.errors()[0]["type"] == "invalid_first_step_dependencies"


def test_task_blueprint_accepts_interwoven_long_sequence():
    """Delayed recall and independent work can surround several fact introductions."""
    kwargs = _task_blueprint_kwargs()
    kwargs["dependencies"] = [
        {
            "dependency_id": dependency_id,
            "fact": fact,
            "written_in_step_index": writer,
            "read_in_step_indices": readers,
        }
        for dependency_id, fact, writer, readers in (
            ("plan-a", "Assign Plan A incidents to Maya.", 2, [7, 15]),
            ("plan-b", "Use the Gold SLA for Plan B incidents.", 5, [7, 12]),
            ("plan-c", "Assign Plan C incidents to Lee.", 7, [18]),
        )
    ]
    kwargs["step_briefs"] = [
        {
            "summary": f"Greenhouse work in session {index}.",
            "key_details": ["Make two authorized incident changes."],
            "write_dependency_ids": [
                dep["dependency_id"]
                for dep in kwargs["dependencies"]
                if dep["written_in_step_index"] == index
            ],
            "read_dependency_ids": [
                dep["dependency_id"]
                for dep in kwargs["dependencies"]
                if index in dep["read_in_step_indices"]
            ],
        }
        for index in range(1, 21)
    ]
    blueprint = TaskBlueprint(**kwargs)
    assert len(blueprint.step_briefs) == 20
    assert blueprint.step_briefs[0].write_dependency_ids == []
    assert blueprint.step_briefs[1].read_dependency_ids == []
    assert blueprint.step_briefs[6].read_dependency_ids == ["plan-a", "plan-b"]
    assert blueprint.step_briefs[6].write_dependency_ids == ["plan-c"]
    assert blueprint.step_briefs[19].read_dependency_ids == []
    intents = _intents(blueprint)
    assert _probes(intents[0]) == []
    assert _probes(intents[19]) == []
    assert {(probe.probe_id, probe.expected_in) for probe in _probes(intents[6])} == {
        ("plan-a", "read"),
        ("plan-b", "read"),
        ("plan-c", "write"),
    }


def test_task_blueprint_requires_cross_step_memory():
    kwargs = _task_blueprint_kwargs()
    kwargs["dependencies"] = []
    for brief in kwargs["step_briefs"]:
        brief["write_dependency_ids"] = []
        brief["read_dependency_ids"] = []

    with pytest.raises(
        ValidationError, match="cross-step memory dependency"
    ) as exc_info:
        TaskBlueprint(**kwargs)
    assert exc_info.value.errors()[0]["type"] == "missing_memory_dependency"


@pytest.mark.parametrize("reader", [0, 1, 4])
def test_task_blueprint_requires_recall_strictly_after_establishment(reader):
    kwargs = _task_blueprint_kwargs()
    kwargs["dependencies"][0]["read_in_step_indices"] = [reader]
    with pytest.raises(ValidationError) as exc_info:
        TaskBlueprint(**kwargs)
    assert exc_info.value.errors()[0]["type"] == "dependency_step_index_out_of_range"


def test_task_blueprint_rejects_extra_writer_reference():
    """Step write_dependency_ids should match declared writers exactly."""
    kwargs = _task_blueprint_kwargs()
    kwargs["step_briefs"][1]["write_dependency_ids"] = ["dep-webhook-endpoint"]

    with pytest.raises(
        ValidationError,
        match="step 2 write_dependency_ids must match",
    ) as exc_info:
        TaskBlueprint(**kwargs)
    assert exc_info.value.errors()[0]["type"] == "write_dependency_mismatch"


def test_task_blueprint_rejects_extra_reader_reference():
    """Step read_dependency_ids should match declared readers exactly."""
    kwargs = _task_blueprint_kwargs()
    kwargs["step_briefs"].append(
        {
            "summary": "Handle another follow-up without restating the endpoint.",
            "key_details": ["The user again assumes the endpoint is remembered."],
            "write_dependency_ids": [],
            "read_dependency_ids": ["dep-webhook-endpoint"],
        }
    )

    with pytest.raises(
        ValidationError,
        match="step 3 read_dependency_ids must match",
    ) as exc_info:
        TaskBlueprint(**kwargs)
    assert exc_info.value.errors()[0]["type"] == "read_dependency_mismatch"


def test_task_blueprint_uses_stable_graph_error_codes():
    cases = []

    too_few_steps = _task_blueprint_kwargs()
    too_few_steps["step_briefs"] = too_few_steps["step_briefs"][:1]
    cases.append((too_few_steps, "too_few_task_steps"))

    duplicate_dependency = _task_blueprint_kwargs()
    duplicate_dependency["dependencies"].append(
        duplicate_dependency["dependencies"][0].copy()
    )
    cases.append((duplicate_dependency, "duplicate_dependency_id"))

    invalid_writer = _task_blueprint_kwargs()
    invalid_writer["dependencies"][0]["written_in_step_index"] = 3
    cases.append((invalid_writer, "dependency_step_index_out_of_range"))

    unread_dependency = _task_blueprint_kwargs()
    unread_dependency["dependencies"][0]["read_in_step_indices"] = []
    cases.append((unread_dependency, "dependency_without_later_reader"))

    for kwargs, expected_code in cases:
        with pytest.raises(ValidationError) as exc_info:
            TaskBlueprint(**kwargs)
        assert exc_info.value.errors()[0]["type"] == expected_code
