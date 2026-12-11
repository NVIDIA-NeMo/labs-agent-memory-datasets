# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment generation and tool-state tests."""

import asyncio
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from typing import Self
from uuid import UUID

import data_designer.config as dd
import numpy as np
import pytest
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)
from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseClock,
    GreenhouseGeneration,
    GreenhouseSeed,
    GreenhouseServer,
    GreenhouseStore,
)
from nemo_memory_datasets.domains.inbound_supply_coordination.domain import (
    inbound_supply_coordination_domain,
)
from nemo_memory_datasets.generators.stages.environment import build_environment_stage
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    GeneratedTask,
    GeneratedTaskStep,
)
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
    SqliteSeed,
    SqliteStateStore,
    StatefulMcpServer,
)
from tests.domain_fixture import greenhouse_generation
from tests.integration.generators.stage_helpers import (
    assert_notes_tools,
    run_column,
)
from tests.prompt_helpers import json_after, section, user_prompt
from tests.state_stores import ItemRow


class ExampleToolState(SqliteSeed):
    """Small schema used to exercise the reusable ToolState path."""

    known_items: list[ItemRow] = Field(min_length=1)


class ExampleGeneratedState(BaseModel):
    supplied_items: list[str] = Field(min_length=1)


class ExampleFinalState(SqliteSeed):
    known_items: list[ItemRow] = Field(min_length=1)

    @classmethod
    def from_generated(cls, generated: ExampleGeneratedState) -> Self:
        return cls(
            known_items=[
                ItemRow(value=value)
                for value in [*generated.supplied_items, "runtime-owned"]
            ]
        )


class ExampleServerStore(SqliteStateStore[ExampleToolState]):
    pass


class ExampleServer(StatefulMcpServer[ExampleServerStore]):
    name = "example"

    def register_tools(self, app: FastMCP) -> None:
        pass


class FinalizedExampleServerStore(SqliteStateStore[ExampleFinalState]):
    pass


class FinalizedExampleServer(StatefulMcpServer[FinalizedExampleServerStore]):
    name = "finalized-example"

    def register_tools(self, app: FastMCP) -> None:
        pass


def _task() -> GeneratedTask:
    return GeneratedTask(
        steps=[
            GeneratedTaskStep(
                name="Find candidates",
                user_turns=["Inspect the spare plants."],
            )
        ],
    )


def _dataset_task() -> DatasetTask:
    return DatasetTask.from_generated(
        _task(),
        title="Plan plant treatments",
        description="The user wants to investigate treatments and grow fresh plants later.",
        stressors=["continuity_recall"],
    )


def _environment_row() -> dict:
    return {
        "blueprint": {
            "title": "Plan plant treatments",
            "description": "Choose a plant and use that choice later.",
            "stressors": ["continuity_recall"],
            "dependencies": [
                {
                    "dependency_id": "plant-choice",
                    "fact": "The user chose plant A1.",
                    "written_in_step_index": 1,
                    "read_in_step_indices": [2],
                }
            ],
            "step_briefs": [
                {
                    "summary": "Choose a plant.",
                    "key_details": ["Inspect the spare plants."],
                    "write_dependency_ids": ["plant-choice"],
                    "read_dependency_ids": [],
                },
                {
                    "summary": "Use the chosen plant.",
                    "key_details": ["The choice is not restated."],
                    "write_dependency_ids": [],
                    "read_dependency_ids": ["plant-choice"],
                },
            ],
        },
        "dataset_task": _dataset_task().model_dump(),
    }


def _generate(
    make_model,
    stage_model_setup,
    definition,
    responses,
    *,
    row=None,
    retries=1,
    include_trace=False,
):
    model, client = make_model(stage_model_setup, responses)
    definitions = (
        (definition,) if isinstance(definition, McpServerDefinition) else definition
    )
    domain = greenhouse_domain.model_copy(update={"mcp_servers": definitions})
    stage = build_environment_stage(
        GenerationConfig(
            domain=domain,
            include_trace=include_trace,
            run_config=dd.RunConfig(
                max_conversation_correction_steps=retries, max_conversation_restarts=0
            ),
            model_setup=stage_model_setup,
        )
    )
    column = stage.builder.get_column_config("tool_state")
    source = {
        "scenario_description": "The user wants to grow the chosen plant.",
        **(row or _environment_row()),
    }
    result = run_column(column, source, {model.model_alias: model})
    return result, client


def test_environment_runs_servers_concurrently_and_joins_them_before_retry(
    make_model, stage_model_setup
):
    definitions = tuple(
        McpServerDefinition(
            server=server, runtime=ContainerImage(image="example:latest")
        )
        for server in (ExampleServer, FinalizedExampleServer)
    )
    calls = {definition.name: 0 for definition in definitions}
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def respond(request):
        prompt = json.dumps(request.messages)
        name = "finalized-example" if "finalized-example" in prompt else "example"
        calls[name] += 1
        if calls[name] == 1:
            if name == definitions[0].name:
                await asyncio.wait_for(started.wait(), timeout=2)
                return ChatCompletionResponse(message=AssistantMessage(content="{}"))
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        assert cancelled.is_set()
        return ChatCompletionResponse(
            message=AssistantMessage(
                content=json.dumps({"known_items": [{"value": name}]})
            )
        )

    row, _ = _generate(
        make_model, stage_model_setup, definitions, respond, include_trace=True
    )
    assert calls == {definition.name: 2 for definition in definitions}
    assert row["tool_state__attempts"] == 2
    for definition in definitions:
        assert row["tool_state"][definition.name] == {
            "known_items": [{"value": definition.name}]
        }
        trace = row[f"tool_state__{definition.name}__trace"]
        assert (
            json.loads(trace[-1]["content"][0]["text"])
            == row["tool_state"][definition.name]
        )


def test_environment_retries_all_servers_after_a_late_failure(
    make_model, stage_model_setup
):
    definitions = (
        McpServerDefinition(
            server=ExampleServer, runtime=ContainerImage(image="example:latest")
        ),
        McpServerDefinition(
            server=FinalizedExampleServer,
            runtime=ContainerImage(image="example:latest"),
            generation_model=ExampleGeneratedState,
        ),
    )
    result, client = _generate(
        make_model,
        stage_model_setup,
        definitions,
        [
            {"known_items": [{"value": "before-retry"}]},
            {"supplied_items": ["runtime-owned"]},
            {"known_items": [{"value": "after-retry"}]},
            {"supplied_items": ["candidate"]},
        ],
        include_trace=True,
    )
    assert client.acompletion.call_count == 4
    assert result["tool_state__attempts"] == 2
    assert result["tool_state"] == {
        "example": {"known_items": [{"value": "after-retry"}]},
        "finalized-example": {
            "known_items": [{"value": "candidate"}, {"value": "runtime-owned"}]
        },
    }
    retry = client.acompletion.call_args_list[2].args[0]
    assert "UNIQUE constraint failed" in user_prompt(retry, message_index=-1)
    assert (
        "after-retry" in result["tool_state__example__trace"][-1]["content"][0]["text"]
    )


def test_generate_tool_state_uses_registered_pydantic_schema(
    make_model, stage_model_setup
):
    definition = McpServerDefinition(
        server=ExampleServer,
        runtime=ContainerImage(image="example:latest"),
        state_generation_hint="Include state the example server can mutate.",
    )
    source = _environment_row()
    source["dataset_task"]["steps"][0]["workload"]["user_turns"] = np.array(
        ["Find {{ literal_track }}.\n\n## User heading\n\nKeep the complete request."],
        dtype=object,
    )
    expected_task = deepcopy(source["dataset_task"])
    expected_task["steps"][0]["workload"]["user_turns"] = expected_task["steps"][0][
        "workload"
    ]["user_turns"].tolist()
    row, client = _generate(
        make_model,
        stage_model_setup,
        definition,
        [{"known_items": [{"value": "rainy-night jazz"}]}],
        row=source,
    )
    assert "tool_state" not in source
    assert row["tool_state"] == {
        "example": {"known_items": [{"value": "rainy-night jazz"}]}
    }
    prompt = user_prompt(client.acompletion.call_args.args[0])
    assert json_after(prompt, "Dataset task:\n") == expected_task
    assert (
        json_after(prompt, "<response_schema>\n")
        == ExampleToolState.model_json_schema()
    )


def test_generate_tool_state_finalizes_registered_generation_schema(
    make_model, stage_model_setup
):
    definition = McpServerDefinition(
        server=FinalizedExampleServer,
        runtime=ContainerImage(image="example:latest"),
        generation_model=ExampleGeneratedState,
    )
    row, client = _generate(
        make_model, stage_model_setup, definition, [{"supplied_items": ["candidate"]}]
    )
    assert row["tool_state"] == {
        "finalized-example": {
            "known_items": [{"value": "candidate"}, {"value": "runtime-owned"}]
        }
    }
    prompt = user_prompt(client.acompletion.call_args.args[0])
    assert (
        json_after(prompt, "<response_schema>\n")
        == ExampleGeneratedState.model_json_schema()
    )


def test_environment_passes_finalizer_only_row_input(make_model, stage_model_setup):
    class GreenhouseSeedWithInitialTick(GreenhouseSeed):
        @classmethod
        def from_generated(
            cls, generated: GreenhouseGeneration, *, initial_tick: int
        ) -> Self:
            seed = super().from_generated(generated)
            seed.clock = [GreenhouseClock(tick=initial_tick)]
            return seed

    class GreenhouseStoreWithInitialTick(
        GreenhouseStore, SqliteStateStore[GreenhouseSeedWithInitialTick]
    ):
        pass

    class GreenhouseServerWithInitialTick(
        GreenhouseServer, StatefulMcpServer[GreenhouseStoreWithInitialTick]
    ):
        pass

    [greenhouse_server] = greenhouse_domain.mcp_servers
    definition = McpServerDefinition(
        server=GreenhouseServerWithInitialTick,
        runtime=greenhouse_server.runtime,
        generation_model=GreenhouseGeneration,
        seed_finalizer_columns=("initial_tick",),
    )
    domain = greenhouse_domain.model_copy(update={"mcp_servers": (definition,)})
    stage = build_environment_stage(
        GenerationConfig(domain=domain, model_setup=stage_model_setup)
    )
    column = stage.builder.get_column_config("tool_state")
    assert "initial_tick" in column.required_columns

    steps = ["Observe how Vela responds to dim light.", "Apply the finding to A1."]
    source = {
        "blueprint": {
            "title": "Study Vela growth",
            "description": "Use a treatment observation to guide later care.",
            "stressors": ["continuity_recall"],
            "dependencies": [
                {
                    "dependency_id": "vela-light",
                    "fact": "Vela seedlings need dim light.",
                    "written_in_step_index": 1,
                    "read_in_step_indices": [2],
                }
            ],
            "step_briefs": [
                {
                    "summary": steps[0],
                    "key_details": [],
                    "write_dependency_ids": ["vela-light"],
                    "read_dependency_ids": [],
                },
                {
                    "summary": steps[1],
                    "key_details": [],
                    "write_dependency_ids": [],
                    "read_dependency_ids": ["vela-light"],
                },
            ],
        },
        "dataset_task": DatasetTask.from_generated(
            GeneratedTask(
                steps=[
                    GeneratedTaskStep(name=step, user_turns=[step]) for step in steps
                ]
            ),
            title="Study Vela growth",
            description="Apply an earlier treatment observation.",
            stressors=["continuity_recall"],
        ).model_dump(),
        "scenario_description": "Compare treatments in a greenhouse.",
        "initial_tick": 3,
    }
    generated = greenhouse_generation().model_dump(mode="json")
    inputs = {name: source[name] for name in column.required_columns}
    model, _ = make_model(stage_model_setup, [generated])
    result = run_column(column, inputs, {model.model_alias: model})
    assert result["tool_state"]["greenhouse"]["clock"] == [{"id": 1, "tick": 3}]


def test_supply_calendar_uses_sampled_business_date(make_model, stage_model_setup):
    generated = {
        "today": "2026-10-31",
        "vendors": [{"ref": "vendor_a", "name": "Alder Manufacturing"}],
        "sites": [
            {
                "ref": "site_a",
                "name": "North Campus",
                "address": "18 Market Road",
                "purchasing_entrance": "Reception",
                "freight_entrance": "Dock C",
            }
        ],
        "orders": [
            {
                "reference": "PO-101",
                "purpose": "Refill stock",
                "due_on": "2026-11-06",
                "vendor_ref": "vendor_a",
                "site_ref": "site_a",
                "lines": [
                    {
                        "sku": "FRAME",
                        "ordered_units": 2,
                        "reported_ready_units": 2,
                        "vendor_ready_on": "2026-11-01",
                        "supply_mode": "stock",
                    }
                ],
            }
        ],
    }
    model, _ = make_model(stage_model_setup, [generated])
    stage = build_environment_stage(
        GenerationConfig(
            domain=inbound_supply_coordination_domain, model_setup=stage_model_setup
        )
    )
    source = {
        **_environment_row(),
        "scenario_description": "Replenish stock starting on November 1, 2026.",
        "initial_business_date": "2026-11-01",
    }
    column = stage.builder.get_column_config("tool_state")
    result = run_column(column, source, {model.model_alias: model})

    assert result["tool_state"]["inbound-supply"]["calendar"] == [
        {"id": 1, "today": "2026-11-01"}
    ]


@pytest.mark.parametrize("separate_generation_model", [False, True])
def test_generate_tool_state_corrects_database_constraint_errors(
    make_model,
    stage_model_setup,
    separate_generation_model,
):
    definition = McpServerDefinition(
        server=FinalizedExampleServer if separate_generation_model else ExampleServer,
        runtime=ContainerImage(image="example:latest"),
        generation_model=ExampleGeneratedState if separate_generation_model else None,
    )
    invalid = (
        {"supplied_items": ["runtime-owned"]}
        if separate_generation_model
        else {"known_items": [{"value": "candidate"}] * 2}
    )
    valid = (
        {"supplied_items": ["candidate"]}
        if separate_generation_model
        else {"known_items": [{"value": "candidate"}]}
    )
    row, client = _generate(make_model, stage_model_setup, definition, [invalid, valid])
    expected = [{"value": "candidate"}]
    if separate_generation_model:
        expected.append({"value": "runtime-owned"})
    assert row["tool_state"][definition.name] == {"known_items": expected}
    assert row["tool_state__attempts"] == client.acompletion.call_count == 2
    retry = client.acompletion.call_args.args[0]
    assert "UNIQUE constraint failed: items.value" in user_prompt(
        retry, message_index=-1
    )


@pytest.mark.parametrize("generated_state", [{}, {"known_items": []}])
def test_generate_tool_state_rejects_invalid_model_output(
    make_model, stage_model_setup, generated_state
):
    definition = McpServerDefinition(
        server=ExampleServer, runtime=ContainerImage(image="example:latest")
    )
    with pytest.raises(ModelGenerationValidationFailureError, match="known_items"):
        _generate(
            make_model, stage_model_setup, definition, [generated_state], retries=0
        )


def test_generate_greenhouse_state_finalizes_before_export(
    make_model, stage_model_setup, tmp_path
):
    generated = greenhouse_generation().model_dump(mode="json")
    invalid = deepcopy(generated)
    invalid["plants"][0]["species_ref"] = "missing"
    definition = greenhouse_domain.mcp_servers[0]
    row, client = _generate(
        make_model, stage_model_setup, definition, [invalid, generated]
    )
    retry = client.acompletion.call_args.args[0]
    assert (
        json_after(user_prompt(retry), "<response_schema>\n")
        == GreenhouseGeneration.model_json_schema()
    )
    assert "unknown ref: 'missing'" in user_prompt(retry, message_index=-1)
    assert row["tool_state__attempts"] == 2
    seed = row["tool_state"]["greenhouse"]
    species_id = UUID(seed["species"][0]["id"])
    target = seed["plants"][0]
    assert species_id.version == UUID(target["id"]).version == 5
    assert UUID(target["species_id"]) == species_id
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, seed)
    with closing(sqlite3.connect(path)) as database:
        assert database.execute(
            "SELECT p.name, s.name, p.stage FROM plants p JOIN species s ON s.id=p.species_id ORDER BY p.name"
        ).fetchall() == [
            ("A1", "Vela", "stored"),
            ("A2", "Vela", "stored"),
            ("B1", "Orin", "stored"),
            ("C1", "Vela", "stored"),
            ("C2", "Vela", "stored"),
        ]


def test_state_creation_receives_rendered_context(
    make_model, notes_config, notes_row, generated_task, expected_runtime_rules
):
    environment = build_environment_stage(notes_config).builder.get_column_config(
        "tool_state"
    )
    notes_row["dataset_task"] = DatasetTask.from_generated(
        generated_task,
        title="Review records",
        description="Inspect processing dates.",
        stressors=[],
    ).model_dump(mode="json")
    assert "dataset_task" in environment.required_columns
    assert "delay_days" in environment.required_columns
    model, client = make_model(
        notes_config.model_setup, [notes_row["tool_state"]["notes"]]
    )
    result = run_column(environment, notes_row, {model.model_alias: model})
    assert result["tool_state"] == notes_row["tool_state"]
    prompt = user_prompt(client.acompletion.call_args.args[0])
    assert json_after(prompt, "Task blueprint:\n") == notes_row["blueprint"]
    assert json_after(prompt, "Dataset task:\n") == notes_row["dataset_task"]
    assert_notes_tools(json_after(prompt, "Registered MCP tools:\n"))
    assert expected_runtime_rules in section(prompt, "Private runtime rules")
    assert f"Scenario:\n{notes_row['scenario_description']}\n\n" in prompt
    expected_hint = (
        f"Begin on {notes_row['initial_business_date']}. Use {notes_row['delay_days']} days. "
        f"Follow {notes_row['blueprint']['title']}. Scenario: {notes_row['scenario_description']}."
        "\n\nKeep runtime records available."
    )
    assert expected_hint in section(prompt, "Additional domain guidance")
