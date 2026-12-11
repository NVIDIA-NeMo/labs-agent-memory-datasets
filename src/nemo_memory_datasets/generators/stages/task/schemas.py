# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final output schemas with UUIDs."""

from collections.abc import Sequence
from uuid import uuid4

from pydantic import BaseModel, Field

from nemo_memory_datasets.generators.stages.task.generated import (
    GeneratedTask,
    GeneratedTaskStep,
)


class StepWorkload(BaseModel):
    workload_id: str
    user_turns: list[str] = Field(min_length=1, max_length=1)


class DatasetTaskStep(BaseModel):
    step_id: str
    name: str = Field(min_length=1)
    workload: StepWorkload

    @classmethod
    def from_generated(
        cls,
        step: GeneratedTaskStep,
    ) -> "DatasetTaskStep":
        return cls(
            step_id=str(uuid4()),
            name=step.name,
            workload=StepWorkload(workload_id=str(uuid4()), user_turns=step.user_turns),
        )


class DatasetTask(BaseModel):
    task_id: str
    title: str
    description: str
    stressors: list[str]
    steps: list[DatasetTaskStep]

    @classmethod
    def from_generated(
        cls,
        task: GeneratedTask,
        *,
        title: str,
        description: str,
        stressors: Sequence[str],
    ) -> "DatasetTask":
        return cls(
            task_id=str(uuid4()),
            title=title,
            description=description,
            stressors=list(stressors),
            steps=[DatasetTaskStep.from_generated(step) for step in task.steps],
        )
