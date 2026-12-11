# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check fixture schema and cross-artifact compatibility, not semantic quality."""

import json
from pathlib import Path

from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint
from nemo_memory_datasets.generators.stages.task import DatasetTask
from nemo_memory_datasets.generators.stages.verifier import Verifier


def test_example_artifacts_have_matching_steps_and_dependency_probes():
    path = (
        Path(__file__).resolve().parents[3] / "fixtures" / "task_blueprint_quality.json"
    )
    for row in json.loads(path.read_text()):
        blueprint = TaskBlueprint.model_validate(row["blueprint"])
        task = DatasetTask.model_validate(row["dataset_task"])
        verifier = Verifier.model_validate(row["verifier"])
        for brief, step, checks in zip(
            blueprint.step_briefs, task.steps, verifier.steps, strict=True
        ):
            assert checks.step_id == step.step_id
            for direction, expected in [
                ("write", brief.write_dependency_ids),
                ("read", brief.read_dependency_ids),
            ]:
                assert {
                    probe.probe_id
                    for probe in checks.memory_probes
                    if probe.expected_in == direction
                } == set(expected)
