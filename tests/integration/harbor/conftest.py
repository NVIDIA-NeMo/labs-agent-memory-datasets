# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for memory-dataset Harbor adapter tests."""

import pytest

from nemo_memory_datasets.generators.stages.task import GeneratedTask, GeneratedTaskStep


@pytest.fixture(scope="module")
def generated_task() -> GeneratedTask:
    """Minimal generated task."""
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
