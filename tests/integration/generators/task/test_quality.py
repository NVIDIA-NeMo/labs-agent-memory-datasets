# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check gate decisions with fixed scores; judge semantics need calibration."""

import pandas as pd
import pytest

from nemo_memory_datasets.generators.filtering import (
    apply_stage_filter,
    REJECTED_FILE_NAME,
)
from nemo_memory_datasets.generators.quality import (
    binary_judge_filter_criteria,
    build_binary_judge_feedback,
)
from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.blueprint.quality import (
    TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
)


@pytest.mark.parametrize(
    "rubric",
    [TASK_SEMANTIC_QUALITY_RUBRIC, TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC],
    ids=["task", "blueprint"],
)
def test_each_required_judge_score_can_reject_a_candidate(tmp_path, rubric):
    criteria = binary_judge_filter_criteria(
        build_binary_judge_feedback(
            model_alias="judge",
            rubric=rubric,
            judge_prompt_sections=[("Candidate", "{{ candidate }}")],
        )
    )
    rows = []
    for failed in [None, *(criterion.name for criterion in rubric.criteria)]:
        rows.append(
            {
                "candidate": failed or "pass",
                rubric.name: {
                    criterion.name: {
                        "score": int(criterion.name != failed),
                        "reasoning": "fixed score",
                    }
                    for criterion in rubric.criteria
                },
            }
        )
    final_path = tmp_path / "parquet-files"
    final_path.mkdir()
    pd.DataFrame(rows).to_parquet(final_path / "batch_00000.parquet", index=False)

    accepted = apply_stage_filter(
        stage_dataset_path=tmp_path, stage_name="quality", criteria=criteria
    )

    assert pd.read_parquet(accepted)["candidate"].tolist() == ["pass"]
    rejected = pd.read_parquet(accepted.parent / REJECTED_FILE_NAME)
    assert rejected["candidate"].tolist() == [
        criterion.name for criterion in rubric.criteria
    ]
