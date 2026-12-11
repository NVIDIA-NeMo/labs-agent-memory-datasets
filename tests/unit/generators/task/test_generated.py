# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated task schema tests."""

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.stages.task.generated import (
    GeneratedTask,
    GeneratedTaskStep,
)


@pytest.mark.parametrize(
    ("user_turns", "error_type"),
    [
        ([], "too_short"),
        (["First request.", "Second request."], "too_long"),
    ],
)
def test_generated_task_step_requires_exactly_one_user_turn(
    generated_task: GeneratedTask,
    user_turns: list[str],
    error_type: str,
):
    raw_step = generated_task.steps[0].model_dump()
    raw_step["user_turns"] = user_turns

    with pytest.raises(ValidationError) as exc_info:
        GeneratedTaskStep.model_validate(raw_step)

    assert exc_info.value.errors()[0]["loc"] == ("user_turns",)
    assert exc_info.value.errors()[0]["type"] == error_type
