# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schemas for planning a generated task sequence."""

from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from nemo_memory_datasets.memory_concepts import (
    MEMORY_FACT_DESCRIPTION,
    STRESSOR_TYPE,
)


class MemoryDependency(BaseModel):
    """A durable fact written by one task and read by later tasks."""

    dependency_id: str = Field(
        description="Stable dependency identifier, e.g. 'dep-webhook-v2-endpoint'.",
    )
    fact: str = Field(
        description=MEMORY_FACT_DESCRIPTION,
    )
    written_in_step_index: int = Field(
        description="1-based index of the task where the agent first learns this fact.",
    )
    read_in_step_indices: list[int] = Field(
        description="1-based indices of later tasks that require this fact.",
    )


class TaskBlueprintStep(BaseModel):
    """Lightweight plan for one task in a blueprint."""

    summary: str = Field(
        description="2-3 sentence description of what happens in this task.",
    )
    key_details: list[str] = Field(
        description="Specific things that must appear in the generated task.",
    )
    write_dependency_ids: list[str] = Field(
        description=(
            "Dependency IDs from dependencies that this task reveals and should "
            "write to memory. Required; use an empty list when none apply."
        ),
    )
    read_dependency_ids: list[str] = Field(
        description=(
            "Dependency IDs from dependencies that this task requires from prior "
            "memory. Required; use an empty list when none apply."
        ),
    )


class TaskBlueprint(BaseModel):
    """Plan for an ordered task sequence with explicit memory dependencies."""

    title: str = Field(
        description="Short evocative name, e.g. 'The Recurring Webhook Drift'.",
    )
    description: str = Field(
        description="2-3 sentence summary of the scenario and which later tasks require memory.",
    )
    stressors: list[STRESSOR_TYPE] = Field(
        description="Memory stressors this task sequence exercises. Must include the sampled stressor_template.",
    )
    dependencies: list[MemoryDependency] = Field(
        description="At least one durable fact written by a task and needed by later tasks.",
    )
    step_briefs: list[TaskBlueprintStep] = Field(
        description="One brief per task, in order. There must be at least two tasks.",
    )

    @model_validator(mode="after")
    def _validate_dependency_graph(self) -> "TaskBlueprint":
        """Keep dependency metadata and per-step references in lockstep."""
        if len(self.step_briefs) < 2:
            raise PydanticCustomError(
                "too_few_task_steps",
                "A task blueprint requires at least two steps",
            )

        step_count = len(self.step_briefs)
        dependency_ids = {dependency.dependency_id for dependency in self.dependencies}
        if len(dependency_ids) != len(self.dependencies):
            raise PydanticCustomError(
                "duplicate_dependency_id",
                "Task dependency IDs must be unique",
            )

        first = self.step_briefs[0]
        if first.read_dependency_ids:
            raise PydanticCustomError(
                "invalid_first_step_dependencies",
                "first task step must not read prior state",
            )

        expected_writes_by_step: dict[int, set[str]] = {
            step_index: set() for step_index in range(1, step_count + 1)
        }
        expected_reads_by_step: dict[int, set[str]] = {
            step_index: set() for step_index in range(1, step_count + 1)
        }
        for dependency in self.dependencies:
            writer = dependency.written_in_step_index
            if writer < 1 or writer > step_count:
                raise PydanticCustomError(
                    "dependency_step_index_out_of_range",
                    f"dependency {dependency.dependency_id!r} has writer outside step range",
                )
            expected_writes_by_step[writer].add(dependency.dependency_id)

            if not dependency.read_in_step_indices:
                raise PydanticCustomError(
                    "dependency_without_later_reader",
                    f"dependency {dependency.dependency_id!r} must be read by a later step",
                )
            for reader in dependency.read_in_step_indices:
                if reader <= writer or reader > step_count:
                    raise PydanticCustomError(
                        "dependency_step_index_out_of_range",
                        f"dependency {dependency.dependency_id!r} has invalid reader step {reader}",
                    )
                expected_reads_by_step[reader].add(dependency.dependency_id)

        for step_index, brief in enumerate(self.step_briefs, start=1):
            for dependency_id in brief.write_dependency_ids + brief.read_dependency_ids:
                if dependency_id not in dependency_ids:
                    raise PydanticCustomError(
                        "unknown_dependency_reference",
                        f"step {step_index} references unknown dependency {dependency_id!r}",
                    )
            write_ids = set(brief.write_dependency_ids)
            if write_ids != expected_writes_by_step[step_index]:
                raise PydanticCustomError(
                    "write_dependency_mismatch",
                    f"step {step_index} write_dependency_ids must match dependencies written_in_step_index",
                )

            read_ids = set(brief.read_dependency_ids)
            if read_ids != expected_reads_by_step[step_index]:
                raise PydanticCustomError(
                    "read_dependency_mismatch",
                    f"step {step_index} read_dependency_ids must match dependency read_in_step_indices",
                )

        if not self.dependencies:
            raise PydanticCustomError(
                "missing_memory_dependency",
                "A task blueprint requires at least one cross-step memory dependency",
            )

        return self
