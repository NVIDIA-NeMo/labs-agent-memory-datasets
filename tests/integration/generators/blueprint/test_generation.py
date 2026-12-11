# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blueprint generation and prompt tests."""

from nemo_memory_datasets.generators.stages.blueprint import build_blueprint_stage
from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
)
from tests.integration.generators.stage_helpers import (
    assert_notes_tools,
    passing_scores,
    run_column,
)
from tests.prompt_helpers import json_after, literal_after, section, user_prompt


def test_blueprint_requests_receive_rendered_context(
    make_model, notes_config, notes_row, expected_runtime_rules
):
    stage = build_blueprint_stage(notes_config)
    column = stage.builder.get_column_config("blueprint")
    model, client = make_model(
        notes_config.model_setup, [notes_row["blueprint"], passing_scores(column)]
    )
    result = run_column(column, notes_row, {model.model_alias: model})
    assert result["blueprint"] == notes_row["blueprint"]
    for call in client.acompletion.call_args_list:
        prompt = user_prompt(call.args[0])
        assert section(prompt, "Scenario") == notes_row["scenario_description"]
        assert_notes_tools(
            json_after(prompt, "## MCP tool definitions and semantics\n\n")
        )
        context = section(prompt, "Private runtime rules")
        assert expected_runtime_rules in context
        assert notes_row["tool_state"]["notes"]["notes"][0]["value"] not in context
        assert notes_config.domain.verifier_generation_hint not in prompt

    writer = user_prompt(client.acompletion.call_args_list[0].args[0])
    assert section(writer, "Domain task-generation guidance").split("\n\n", 1)[0] == (
        notes_config.domain.task_generation_hint
    )
    judge = user_prompt(client.acompletion.call_args_list[1].args[0])
    assert literal_after(judge, "## Blueprint\n\n") == notes_row["blueprint"]
    assert section(judge, "Sampled stressor") == notes_row["stressor_template"]
    source = notes_row["memory_dependency_source"]
    assert section(judge, "Sampled memory dependency source") == (
        f"{source}: {MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS[source]}"
    )
