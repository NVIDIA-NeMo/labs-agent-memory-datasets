# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer quality-gate builders."""

from collections.abc import Sequence

import data_designer.config as dd
from nemo_memory_datasets.generators.structured_column import JudgeFeedback

from nemo_memory_datasets.generators.quality.schemas import BinaryJudgeRubric
from nemo_memory_datasets.generators.stages.base import StageFilterCriterion
from nemo_memory_datasets.prompts import format_prompt_section


def _build_binary_judge_prompt(
    judge_prompt_sections: Sequence[tuple[str, str]],
) -> str:
    sections = [
        format_prompt_section(
            "Task",
            """Judge whether this generated candidate should remain in the dataset.
Score every rubric criterion independently using the response schema. Select 1
only when the complete pass condition is satisfied; otherwise select 0. Strength
in one criterion cannot compensate for failure in another.""",
        ),
        *(
            format_prompt_section(label, template)
            for label, template in judge_prompt_sections
        ),
    ]
    return "\n\n".join(sections)


def build_binary_judge_feedback(
    *,
    model_alias: str,
    judge_prompt_sections: Sequence[tuple[str, str]],
    rubric: BinaryJudgeRubric,
    with_trace: dd.TraceType = dd.TraceType.NONE,
) -> JudgeFeedback:
    """Build a native binary judge with the rubric's acceptance rules."""
    if not judge_prompt_sections:
        raise ValueError("A binary LLM judge requires at least one prompt section.")

    return JudgeFeedback(
        column=dd.LLMJudgeColumnConfig(
            name=rubric.name,
            model_alias=model_alias,
            prompt=_build_binary_judge_prompt(judge_prompt_sections),
            scores=[
                dd.Score(
                    name=criterion.name,
                    description=criterion.description,
                    options={
                        0: criterion.fail_description,
                        1: criterion.pass_description,
                    },
                )
                for criterion in rubric.criteria
            ],
            with_trace=with_trace,
        ),
        min_scores={criterion.name: 1 for criterion in rubric.criteria},
    )


def binary_judge_filter_criteria(
    judge: JudgeFeedback,
) -> tuple[StageFilterCriterion, ...]:
    """Filter the final scores using the binary judge's acceptance rules."""
    return tuple(
        StageFilterCriterion(
            name=name,
            path=f"{judge.column.name}.{name}.score",
            min_score=minimum,
            explanation_path=f"{judge.column.name}.{name}.reasoning",
        )
        for name, minimum in judge.min_scores.items()
    )
