# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task generation and retry tests."""

import pytest

from nemo_memory_datasets.generators.stages.task import build_task_stage
from tests.integration.generators.stage_helpers import (
    assert_notes_tools,
    passing_scores,
    run_column,
)
from tests.prompt_helpers import json_after, literal_after, section, user_prompt


@pytest.mark.parametrize(
    ("disclosure", "reasoning"),
    [
        (
            "Processing takes 4 days.",
            "PRIVATE-REVIEW: The request reveals that processing takes 4 days. Remove that hidden value from user_turns.",
        ),
        (
            "Do not apply the processing delay to routine records.",
            "PRIVATE-REVIEW: The request reveals that routine records bypass the processing delay. Remove that hidden exception from user_turns.",
        ),
    ],
    ids=["hidden-value", "hidden-exception"],
)
def test_task_repairs_private_information_leaks_with_detailed_feedback(
    make_model,
    notes_config,
    notes_row,
    generated_task,
    disclosure,
    reasoning,
    expected_runtime_rules,
):
    stage = build_task_stage(notes_config)
    column = stage.builder.get_column_config("dataset_task")
    leaked = generated_task.model_dump()
    leaked["steps"][0]["user_turns"][0] += f" {disclosure}"
    rejected = passing_scores(column)
    rejected["private_environment_non_leakage"] = {
        "score": 0,
        "reasoning": reasoning,
    }
    responses = [
        leaked,
        rejected,
        generated_task.model_dump(),
        passing_scores(column),
    ]
    model, client = make_model(notes_config.model_setup, responses)
    result = run_column(column, notes_row, {model.model_alias: model})
    assert result["dataset_task__attempts"] == 2
    for index in (0, 2):
        prompt = user_prompt(client.acompletion.call_args_list[index].args[0])
        assert (
            literal_after(prompt, "## Task sequence blueprint\n\n")
            == notes_row["blueprint"]
        )
        assert section(prompt, "Scenario") == notes_row["scenario_description"]
        assert_notes_tools(json_after(prompt, "## Available MCP tools\n\n"))
        context = section(prompt, "Private environment guidance")
        assert expected_runtime_rules in context
        assert notes_row["tool_state"]["notes"]["notes"][0]["value"] not in context
        assert section(prompt, "Domain task-generation guidance") == (
            notes_config.domain.task_generation_hint
        )
        assert notes_config.domain.verifier_generation_hint not in prompt
    retry = user_prompt(client.acompletion.call_args_list[2].args[0], message_index=-1)
    assert reasoning in retry
    for index in (1, 3):
        review = user_prompt(client.acompletion.call_args_list[index].args[0])
        assert literal_after(review, "## Blueprint\n\n") == notes_row["blueprint"]
        assert_notes_tools(
            json_after(review, "## MCP tool definitions and semantics\n\n")
        )
        assert expected_runtime_rules in section(review, "Private environment guidance")
        assert section(review, "Domain task-generation guidance") == (
            notes_config.domain.task_generation_hint
        )
        assert notes_config.domain.verifier_generation_hint not in review
    rejected_task = literal_after(
        user_prompt(client.acompletion.call_args_list[1].args[0]),
        "## Generated task\n\n",
    )
    assert [step["workload"]["user_turns"] for step in rejected_task["steps"]] == [
        step["user_turns"] for step in leaked["steps"]
    ]
    accepted_task = literal_after(
        user_prompt(client.acompletion.call_args_list[3].args[0]),
        "## Generated task\n\n",
    )
    assert accepted_task == result["dataset_task"]
    assert (
        result["task_semantic_quality"]["private_environment_non_leakage"]["score"] == 1
    )
    assert [
        step["workload"]["user_turns"] for step in result["dataset_task"]["steps"]
    ] == [step.user_turns for step in generated_task.steps]


@pytest.mark.parametrize(
    ("source", "expected_branch", "excluded_branch"),
    [
        (
            "user_provided_fact",
            "State the user choice explicitly.",
            "Let the agent infer the rule from feedback.",
        ),
        (
            "interaction_derived_insight",
            "Let the agent infer the rule from feedback.",
            "State the user choice explicitly.",
        ),
    ],
)
def test_task_column_and_judge_render_jinja_in_task_generation_hint(
    make_model,
    notes_config,
    notes_row,
    generated_task,
    source,
    expected_branch,
    excluded_branch,
):
    hint = (
        "Delay window: {{ delay_days }} days. "
        "{% if memory_dependency_source == 'user_provided_fact' %}"
        "State the user choice explicitly."
        "{% elif memory_dependency_source == 'interaction_derived_insight' %}"
        "Let the agent infer the rule from feedback."
        "{% endif %}"
    )
    config = notes_config.model_copy(
        update={
            "domain": notes_config.domain.model_copy(
                update={"task_generation_hint": hint}
            )
        }
    )
    row = {**notes_row, "memory_dependency_source": source}
    stage = build_task_stage(config)
    column = stage.builder.get_column_config("dataset_task")
    model, client = make_model(
        config.model_setup, [generated_task.model_dump(), passing_scores(column)]
    )

    run_column(column, row, {model.model_alias: model})

    expected = f"Delay window: {row['delay_days']} days. {expected_branch}"
    assert len(client.acompletion.call_args_list) == 2
    for call in client.acompletion.call_args_list:
        guidance = section(user_prompt(call.args[0]), "Domain task-generation guidance")
        assert guidance == expected
        assert excluded_branch not in guidance
        assert "{%" not in guidance
        assert "{{" not in guidance
