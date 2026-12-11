# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persisted task schema tests."""

from uuid import UUID

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.task.generated import (
    GeneratedTask,
)
from nemo_memory_datasets.generators.stages.task.schemas import (
    DatasetTask,
    StepWorkload,
)


def _finalize_task(task: GeneratedTask) -> DatasetTask:
    return DatasetTask.from_generated(
        task,
        title="The Recurring 500",
        description="Database timeouts cause repeated 500 errors.",
        stressors=["continuity_recall"],
    )


def test_dataset_task_has_uuid(generated_task: GeneratedTask):
    dataset = _finalize_task(generated_task)
    for identifier in [
        dataset.task_id,
        dataset.steps[0].step_id,
        dataset.steps[0].workload.workload_id,
    ]:
        assert UUID(identifier).version == 4


def test_dataset_preserves_execution_only_metadata(generated_task: GeneratedTask):
    dataset = _finalize_task(generated_task)

    assert dataset.title == "The Recurring 500"
    assert dataset.stressors == ["continuity_recall"]
    assert [step.name for step in dataset.steps] == [
        "Investigate Recurring 500",
        "Resolve Recurring Follow-Up",
    ]


@pytest.mark.parametrize(
    ("user_turns", "error_type"),
    [
        ([], "too_short"),
        (["First request.", "Second request."], "too_long"),
    ],
)
def test_persisted_step_workload_requires_exactly_one_user_turn(
    generated_task: GeneratedTask,
    user_turns: list[str],
    error_type: str,
):
    raw_workload = _finalize_task(generated_task).steps[0].workload.model_dump()
    raw_workload["user_turns"] = user_turns

    with pytest.raises(ValidationError) as exc_info:
        StepWorkload.model_validate(raw_workload)

    assert exc_info.value.errors()[0]["loc"] == ("user_turns",)
    assert exc_info.value.errors()[0]["type"] == error_type


def test_roundtrip_model_dump_and_reload(generated_task: GeneratedTask):
    """JSON persistence must preserve all task data."""
    dataset = _finalize_task(generated_task)

    reloaded = DatasetTask.model_validate_json(dataset.model_dump_json())

    assert reloaded == dataset


def test_dataset_task_ids_are_unique(generated_task: GeneratedTask):
    """Each from_generated call should produce unique IDs."""
    t1 = _finalize_task(generated_task)
    t2 = _finalize_task(generated_task)
    assert t1.task_id != t2.task_id
    assert t1.steps[0].step_id != t2.steps[0].step_id
    assert t1.steps[0].workload.workload_id != t2.steps[0].workload.workload_id
