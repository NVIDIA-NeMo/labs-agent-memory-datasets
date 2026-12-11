# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for reusable quality-gate column builders."""

import data_designer.config as dd
import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.quality import (
    BinaryJudgeCriterion,
    BinaryJudgeRubric,
    build_binary_judge_feedback,
    binary_judge_filter_criteria,
)
from nemo_memory_datasets.generators.stages.base import StageFilterCriterion


def _rubric() -> BinaryJudgeRubric:
    return BinaryJudgeRubric(
        name="scenario_quality",
        criteria=(
            BinaryJudgeCriterion(
                name="memory_relevance",
                description="Whether later work requires durable earlier facts.",
                fail_description="Every step can be solved independently.",
                pass_description="Later work materially requires earlier facts.",
            ),
            BinaryJudgeCriterion(
                name="coherence",
                description="Whether the scenario is coherent and actionable.",
                fail_description="The scenario is contradictory or unusable.",
                pass_description="The scenario is coherent and actionable.",
            ),
        ),
    )


def test_binary_judge_feedback_builds_column_and_nested_filters():
    judge = build_binary_judge_feedback(
        model_alias="judge",
        judge_prompt_sections=[
            ("Scenario", "{{ scenario_description }}"),
            (
                "Additional guidance",
                "Do not reward benchmark terminology by itself.",
            ),
        ],
        rubric=_rubric(),
    )

    column = judge.column
    filters = binary_judge_filter_criteria(judge)
    assert isinstance(column, dd.LLMJudgeColumnConfig)
    assert [(score.name, score.options) for score in column.scores] == [
        (
            "memory_relevance",
            {
                0: "Every step can be solved independently.",
                1: "Later work materially requires earlier facts.",
            },
        ),
        (
            "coherence",
            {
                0: "The scenario is contradictory or unusable.",
                1: "The scenario is coherent and actionable.",
            },
        ),
    ]
    assert "{{ scenario_description }}" in column.prompt
    assert "Do not reward benchmark terminology" in column.prompt
    assert filters == (
        StageFilterCriterion(
            name="memory_relevance",
            path="scenario_quality.memory_relevance.score",
            min_score=1.0,
            explanation_path="scenario_quality.memory_relevance.reasoning",
        ),
        StageFilterCriterion(
            name="coherence",
            path="scenario_quality.coherence.score",
            min_score=1.0,
            explanation_path="scenario_quality.coherence.reasoning",
        ),
    )


def test_binary_llm_judge_rubric_rejects_duplicate_criterion_names():
    criterion = _rubric().criteria[0]

    with pytest.raises(ValidationError, match="criterion names must be unique"):
        BinaryJudgeRubric(
            name="invalid",
            criteria=(criterion, criterion),
        )


def test_binary_judge_feedback_requires_a_prompt_section():
    with pytest.raises(ValueError, match="at least one prompt section"):
        build_binary_judge_feedback(
            model_alias="judge",
            judge_prompt_sections=[],
            rubric=_rubric(),
        )
