# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario generation and prompt tests."""

from mcp.types import Tool

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.constants import SCENARIO_DESCRIPTION_COLUMN
from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.generators.stages.scenario import build_scenario_stage
from nemo_memory_datasets.generators.stages.scenario.prompts import (
    SCENARIO_GENERATION_BACKGROUND,
    SCENARIO_GENERATION_INSTRUCTIONS,
)
from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
    STRESSOR_DESCRIPTIONS,
)
from nemo_memory_datasets.prompts import GLOBAL_EXECUTION_MODEL
from nemo_memory_datasets.tool_servers import ContainerImage, McpServerDefinition
from tests.integration.generators.stage_helpers import (
    assert_notes_tools,
    passing_scores,
    run_column,
)
from tests.prompt_helpers import json_after, section, user_prompt
from tests.state_stores import ItemServer


def _scenario_prompts(make_model, stage_model_setup, domain, **seed):
    column = build_scenario_stage(
        GenerationConfig(domain=domain, model_setup=stage_model_setup)
    ).builder.get_column_config(SCENARIO_DESCRIPTION_COLUMN)
    description = "Investigate a recurring login failure."
    model, client = make_model(
        stage_model_setup,
        responses=[{"description": description}, passing_scores(column)],
    )
    row = {
        "memory_dependency_source": "user_provided_fact",
        "stressor_template": "staleness",
        **seed,
    }
    result = run_column(column, row, {model.model_alias: model})
    assert result[SCENARIO_DESCRIPTION_COLUMN] == description
    writer, judge = client.acompletion.call_args_list
    return user_prompt(writer.args[0]), user_prompt(judge.args[0]), description


def test_scenario_writer_and_judge_receive_seed_context(make_model, stage_model_setup):
    title = "Login failure {{ ticket_id }}"
    domain = DomainDefinition(
        name="support",
        input_columns=(),
        scenario_prompt="Build a scenario from {{ title }}. Preserve the seed's intent.",
    )
    writer, judge, description = _scenario_prompts(
        make_model, stage_model_setup, domain, title=title
    )

    domain_guidance = f"Build a scenario from {title}. Preserve the seed's intent."
    source = "user_provided_fact"
    source_description = MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS[source]
    assert section(writer, "Background") == SCENARIO_GENERATION_BACKGROUND.strip()
    assert section(writer, "Global Execution Model") == GLOBAL_EXECUTION_MODEL.strip()
    assert section(writer, "Domain scenario guidance") == domain_guidance
    assert "## Private runtime rules" not in writer
    dependency_guidance = section(writer, f"Memory dependency source: {source}")
    assert f"Use **{source}** as the primary source" in dependency_guidance
    assert source_description in dependency_guidance
    assert SCENARIO_GENERATION_INSTRUCTIONS.strip() in section(
        writer, "Scenario-level output contract"
    )

    assert section(judge, "Generated scenario") == description
    assert section(judge, "Global Execution Model") == GLOBAL_EXECUTION_MODEL.strip()
    assert "## Private runtime rules" not in judge
    assert "Build a scenario from" not in judge
    constraints = section(judge, "Sampled scenario constraints").splitlines()
    assert f"- title: {title}" in constraints
    assert f"- memory_dependency_source: {source}" in constraints
    assert (
        f"- memory_dependency_source_description: {source_description}" in constraints
    )
    assert "- stressor_template: staleness" in constraints
    assert (
        f"- stressor_description: {STRESSOR_DESCRIPTIONS['staleness']}" in constraints
    )
    assert json_after(judge, "## MCP tool definitions and semantics\n\n") == {}
    assert (
        "dependency_source_alignment"
        in json_after(judge, "<response_schema>\n")["required"]
    )


def test_scenario_semantic_gate_receives_registered_mcp_semantics(
    make_model, stage_model_setup
):
    domain = greenhouse_domain
    writer, judge, _ = _scenario_prompts(
        make_model,
        stage_model_setup,
        domain,
        scenario_purpose="research_trial",
    )

    assert domain.environment_rules in section(writer, "Private runtime rules")
    assert domain.environment_rules in section(judge, "Private runtime rules")
    tools = json_after(judge, "## MCP tool definitions and semantics\n\n")
    assert set(tools) == {"greenhouse"}
    assert [Tool.model_validate(tool) for tool in tools["greenhouse"]] == (
        domain.mcp_servers[0].server.list_tool_specs()
    )


def test_scenario_semantic_gate_reports_when_registered_server_has_no_tools(
    make_model, stage_model_setup
):
    domain = DomainDefinition(
        name="empty-tools",
        input_columns=(),
        scenario_prompt="Describe a broad goal.",
        mcp_servers=(
            McpServerDefinition(
                server=ItemServer, runtime=ContainerImage(image="example:latest")
            ),
        ),
    )
    _, judge, _ = _scenario_prompts(make_model, stage_model_setup, domain)

    assert json_after(judge, "## MCP tool definitions and semantics\n\n") == {
        ItemServer.name: []
    }


def test_scenario_requests_receive_rendered_context(
    make_model, notes_config, notes_row, expected_runtime_rules
):
    notes_row["scenario_description"] += (
        "\n\n### Supplied heading\n\nKeep the complete scenario."
    )
    column = build_scenario_stage(notes_config).builder.get_column_config(
        "scenario_description"
    )
    model, client = make_model(
        notes_config.model_setup,
        [{"description": notes_row["scenario_description"]}, passing_scores(column)],
    )
    result = run_column(column, dict(notes_row), {model.model_alias: model})
    assert result["scenario_description"] == notes_row["scenario_description"]

    writer = user_prompt(client.acompletion.call_args_list[0].args[0])
    assert section(writer, "Domain scenario guidance") == (
        f"Describe a {notes_row['scenario_kind']} record review.\n\n{notes_row['record_note']}"
    )
    assert expected_runtime_rules in section(writer, "Private runtime rules")

    judge = user_prompt(client.acompletion.call_args_list[1].args[0])
    assert section(judge, "Generated scenario") == notes_row["scenario_description"]
    assert expected_runtime_rules in section(judge, "Private runtime rules")

    source = notes_row["memory_dependency_source"]
    stressor = notes_row["stressor_template"]
    constraints = section(judge, "Sampled scenario constraints")
    expected_constraints = {
        "memory_dependency_source": source,
        "record_note": notes_row["record_note"],
        "scenario_kind": notes_row["scenario_kind"],
        "stressor_template": stressor,
        "stressor_description": STRESSOR_DESCRIPTIONS[stressor],
        "memory_dependency_source_description": MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS[
            source
        ],
    }
    for name, value in expected_constraints.items():
        assert f"\n- {name}: {value}\n" in f"\n{constraints}\n"

    tools = json_after(judge, "## MCP tool definitions and semantics\n\n")
    assert_notes_tools(tools)


def test_scenario_preserves_raw_blocks_in_environment_rules(
    make_model, stage_model_setup
):
    rules = "The tool prints {% raw %}{{ record_id }}{% endraw %}."
    domain = DomainDefinition(
        name="support",
        input_columns=(),
        scenario_prompt="Build a scenario for {{ title }}.",
        environment_rules=rules,
    )
    writer, judge, _ = _scenario_prompts(
        make_model, stage_model_setup, domain, title="Login audit"
    )

    assert section(writer, "Domain scenario guidance") == (
        "Build a scenario for Login audit."
    )
    assert rules in section(writer, "Private runtime rules")
    assert rules in section(judge, "Private runtime rules")
