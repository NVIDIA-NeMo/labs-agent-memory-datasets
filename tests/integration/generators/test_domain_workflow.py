# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain-driven workflow assembly tests."""

from pathlib import Path

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pytest
from pydantic import ValidationError
from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.generators.stages.blueprint.schemas import TaskBlueprint

from nemo_memory_datasets.domains import (
    DomainDefinition,
)
from nemo_memory_datasets.generators.stages.blueprint import (
    TASK_BLUEPRINT_STAGE_NAME,
    build_blueprint_stage,
)
from nemo_memory_datasets.generators.stages.blueprint.quality import (
    TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN,
    TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.base import Stage, StageFilterCriterion
from nemo_memory_datasets.generators.stages.environment import build_environment_stage
from nemo_memory_datasets.generators.stages.input import (
    INPUT_STAGE_NAME,
    build_input_stage,
)
from nemo_memory_datasets.generators.stages.scenario import build_scenario_stage
from nemo_memory_datasets.generators.stages.scenario.quality import (
    SCENARIO_SEMANTIC_QUALITY_COLUMN,
)
from nemo_memory_datasets.generators.stages.task import build_task_stage
from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_COLUMN,
    TASK_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.workflow import build_generation_workflow
from nemo_memory_datasets.constants import (
    INPUT_ID_COLUMN,
    SCENARIO_DESCRIPTION_COLUMN,
)
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
)
from tests.state_stores import NotesServer


TEST_MODEL = dd.ModelConfig(
    alias="test-model",
    model="test-model",
    provider="test-provider",
    inference_parameters=dd.ChatCompletionInferenceParams(),
)
JUDGE_MODEL = dd.ModelConfig(
    alias="judge-model",
    model="judge-model",
    provider="judge-provider",
    inference_parameters=dd.ChatCompletionInferenceParams(),
)

TEST_MODEL_SETUP = ModelSetup(
    provider=dd.ModelProvider(
        name=TEST_MODEL.provider, endpoint="http://localhost", provider_type="openai"
    ),
    model=TEST_MODEL,
)
JUDGE_MODEL_SETUP = ModelSetup(
    provider=dd.ModelProvider(
        name=JUDGE_MODEL.provider, endpoint="http://localhost", provider_type="openai"
    ),
    model=JUDGE_MODEL,
)

TEST_DOMAIN = DomainDefinition(
    name="test-domain",
    input_columns=(
        dd.SamplerColumnConfig(
            name="scenario_kind",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=["example"]),
        ),
    ),
    scenario_prompt="Build a {{ scenario_kind }} support scenario.",
    mcp_servers=(
        McpServerDefinition(
            server=NotesServer,
            runtime=ContainerImage(image="example:test"),
        ),
    ),
    environment_rules="Processing uses fixed runtime rules.",
    environment_dynamics_hint="{{ tool_state }}",
)


class _RecordedStage:
    def __init__(
        self,
        *,
        name: str,
        config_builder: dd.DataDesignerConfigBuilder,
        num_records: int | None,
        on_success=None,
        on_success_version: str | None = None,
    ) -> None:
        self.name = name
        self.config_builder = config_builder
        self.num_records = num_records
        self.on_success = on_success
        self.on_success_version = on_success_version


class _RecordingWorkflow:
    def __init__(self, *, name: str) -> None:
        self.name = name
        self.stages: list[_RecordedStage] = []

    def add_stage(
        self,
        name: str,
        config_builder: dd.DataDesignerConfigBuilder,
        num_records: int | None = None,
        on_success=None,
        on_success_version: str | None = None,
    ):
        self.stages.append(
            _RecordedStage(
                name=name,
                config_builder=config_builder,
                num_records=num_records,
                on_success=on_success,
                on_success_version=on_success_version,
            )
        )
        return self


class _FakeDataDesigner:
    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = artifact_path

    def compose_workflow(self, *, name: str) -> _RecordingWorkflow:
        return _RecordingWorkflow(name=name)


def _builder_with_columns(*column_names: str) -> dd.DataDesignerConfigBuilder:
    builder = dd.DataDesignerConfigBuilder()
    for column_name in column_names:
        builder.add_column(
            dd.SamplerColumnConfig(
                name=column_name,
                sampler_type=dd.SamplerType.CATEGORY,
                params=dd.CategorySamplerParams(values=["example"]),
            )
        )
    return builder


def _builder_column_names(builder: dd.DataDesignerConfigBuilder) -> set[str]:
    names = set()
    for column in builder.get_column_configs():
        names.add(column.name)
        names.update(getattr(column, "side_effect_columns", ()))
    return names


def _stage_column_names(stage: Stage) -> set[str]:
    return _builder_column_names(stage.builder)


def test_greenhouse_domain_registers_mcp_server():
    from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
        GreenhouseServer,
        GreenhouseSeed,
        GreenhouseGeneration,
    )
    from nemo_memory_datasets import WheelBuild

    (definition,) = greenhouse_domain.mcp_servers
    assert definition.name == "greenhouse"
    assert definition.server is GreenhouseServer
    assert definition.seed_model is GreenhouseSeed
    assert definition.generation_model is GreenhouseGeneration
    assert definition.runtime == WheelBuild(distribution="nemo-memory-datasets")


def test_domain_definition_rejects_duplicate_mcp_server_names():
    domain = TEST_DOMAIN
    definition = domain.mcp_servers[0]

    with pytest.raises(ValueError, match="duplicate MCP server names"):
        DomainDefinition(
            **domain.model_dump(exclude={"mcp_servers"}),
            mcp_servers=(definition, definition),
        )


def test_domain_builds_scenario_generation_stage():
    sequence = build_scenario_stage(
        GenerationConfig(domain=TEST_DOMAIN, model_setup=TEST_MODEL_SETUP)
    )

    generation_stage = sequence
    assert generation_stage.name == "scenario-generation"
    column = generation_stage.builder.get_column_config(SCENARIO_DESCRIPTION_COLUMN)
    assert "scenario_kind" in column.required_columns


def test_domain_columns_share_the_reusable_input_stage():
    domain = TEST_DOMAIN.model_copy(
        update={
            "input_columns": (
                dd.SamplerColumnConfig(
                    name="workflow_family",
                    sampler_type=dd.SamplerType.CATEGORY,
                    params=dd.CategorySamplerParams(values=["support"]),
                ),
                dd.ExpressionColumnConfig(
                    name="workflow_guidance",
                    expr="Handle the {{ workflow_family }} workflow.",
                    dtype="str",
                ),
            )
        }
    )
    stage = build_input_stage(
        GenerationConfig(domain=domain, model_setup=TEST_MODEL_SETUP)
    )
    column_names = [column.name for column in stage.builder.get_column_configs()]

    assert stage.name == INPUT_STAGE_NAME
    assert {
        INPUT_ID_COLUMN,
        "n_task_steps",
        "stressor_template",
        "memory_dependency_source",
        "workflow_family",
        "workflow_guidance",
    } <= _stage_column_names(stage)
    assert column_names[-2:] == ["workflow_family", "workflow_guidance"]


def test_blueprint_stage_builds_from_domain():
    sequence = build_blueprint_stage(
        GenerationConfig(domain=TEST_DOMAIN, model_setup=TEST_MODEL_SETUP)
    )

    assert isinstance(sequence, Stage)
    blueprint_stage = sequence
    assert blueprint_stage.name == TASK_BLUEPRINT_STAGE_NAME
    column = blueprint_stage.builder.get_column_config("blueprint")
    assert isinstance(column, dd.CustomColumnConfig)
    assert column.generator_params.generation_model is TaskBlueprint
    quality_column = (
        blueprint_stage.builder.get_column_config("blueprint")
        .generator_params.judges[0]
        .column
    )
    assert isinstance(quality_column, dd.LLMJudgeColumnConfig)
    assert [(score.name, set(score.options)) for score in quality_column.scores] == [
        (criterion.name, {0, 1})
        for criterion in TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC.criteria
    ]
    assert blueprint_stage.filter_criteria == tuple(
        StageFilterCriterion(
            name=criterion.name,
            path=f"{TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN}.{criterion.name}.score",
            min_score=1.0,
            explanation_path=(
                f"{TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN}.{criterion.name}.reasoning"
            ),
        )
        for criterion in TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC.criteria
    )


def test_task_generation_does_not_generate_tool_state():
    domain = TEST_DOMAIN

    task_stage = build_task_stage(
        GenerationConfig(
            domain=domain,
            model_setup=TEST_MODEL_SETUP,
            judge_model_setup=JUDGE_MODEL_SETUP,
        )
    )

    generation_stage = quality_stage = task_stage
    task_column = generation_stage.builder.get_column_config("dataset_task")
    assert set(task_column.required_columns) == {
        "blueprint",
        SCENARIO_DESCRIPTION_COLUMN,
    }
    assert "tool_state" not in _stage_column_names(generation_stage)
    quality_column = task_column.generator_params.judges[0].column
    assert quality_column.model_alias == JUDGE_MODEL.alias
    assert [criterion.path for criterion in quality_stage.filter_criteria] == [
        f"{TASK_SEMANTIC_QUALITY_COLUMN}.{criterion.name}.score"
        for criterion in TASK_SEMANTIC_QUALITY_RUBRIC.criteria
    ]


def test_environment_stage_adds_tool_state():
    domain = TEST_DOMAIN

    stage = build_environment_stage(
        GenerationConfig(domain=domain, model_setup=TEST_MODEL_SETUP)
    )

    assert stage.name == "environment-construction"
    tool_state_column = stage.builder.get_column_config("tool_state")
    assert set(tool_state_column.required_columns) == {
        "blueprint",
        "dataset_task",
        SCENARIO_DESCRIPTION_COLUMN,
    }
    assert "dataset_task" not in _stage_column_names(stage)


def test_stage_model_uses_native_pydantic_constraints():
    builder = _builder_with_columns("example")

    with pytest.raises(ValidationError) as name_error:
        Stage(name="", builder=builder)
    assert name_error.value.errors()[0]["type"] == "string_too_short"

    with pytest.raises(ValidationError) as extra_error:
        Stage(name="example", builder=builder, unexpected=True)  # type: ignore[call-arg]
    assert extra_error.value.errors()[0]["type"] == "extra_forbidden"

    stage = Stage(name="example", builder=builder)
    with pytest.raises(ValidationError) as frozen_error:
        stage.name = "changed"
    assert frozen_error.value.errors()[0]["type"] == "frozen_instance"


@pytest.mark.parametrize("task_step_values", [None, [2], [4, 8, 12]])
def test_workflow_composes_domain_and_task_stages(tmp_path, task_step_values):
    workflow = build_generation_workflow(
        _FakeDataDesigner(tmp_path),
        name="test-domain",
        config=GenerationConfig(
            domain=TEST_DOMAIN,
            num_records=7,
            task_step_values=task_step_values,
            model_setup=TEST_MODEL_SETUP,
        ),
    )

    assert workflow.name == "test-domain"
    assert [stage.name for stage in workflow.stages] == [
        INPUT_STAGE_NAME,
        "scenario-generation",
        TASK_BLUEPRINT_STAGE_NAME,
        "task-generation",
        "environment-construction",
        "verifier",
    ]
    assert workflow.stages[0].num_records == 7
    assert all(stage.num_records is None for stage in workflow.stages[1:])
    assert [callable(stage.on_success) for stage in workflow.stages] == [
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    for stage, rubric in zip(
        workflow.stages[2:4],
        [TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC, TASK_SEMANTIC_QUALITY_RUBRIC],
        strict=True,
    ):
        assert all(
            criterion.name in stage.on_success_version for criterion in rubric.criteria
        )

    input_columns = _builder_column_names(workflow.stages[0].config_builder)
    scenario_quality_columns = _stage_column_names(
        Stage(name="scenario", builder=workflow.stages[1].config_builder)
    )
    blueprint_columns = _stage_column_names(
        Stage(name="blueprint", builder=workflow.stages[2].config_builder)
    )
    task_columns = _stage_column_names(
        Stage(name="task", builder=workflow.stages[3].config_builder)
    )
    assert INPUT_ID_COLUMN in input_columns
    assert "scenario_kind" in input_columns
    step_count = workflow.stages[0].config_builder.get_column_config("n_task_steps")
    assert step_count.params.values == (
        task_step_values if task_step_values is not None else [2, 3, 4, 5]
    )
    assert step_count.params.weights is None
    assert SCENARIO_SEMANTIC_QUALITY_COLUMN in scenario_quality_columns
    assert "blueprint" in blueprint_columns
    assert TASK_BLUEPRINT_SEMANTIC_QUALITY_COLUMN in blueprint_columns
    assert "blueprint" not in task_columns
    assert "dataset_task" in task_columns
    assert TASK_SEMANTIC_QUALITY_COLUMN in task_columns


def test_workflow_uses_explicit_model_for_every_llm_judge(tmp_path):
    workflow = build_generation_workflow(
        _FakeDataDesigner(tmp_path),
        name="test-domain",
        config=GenerationConfig(
            domain=TEST_DOMAIN,
            model_setup=TEST_MODEL_SETUP,
            judge_model_setup=JUDGE_MODEL_SETUP,
        ),
    )

    columns = {
        column.name: column
        for stage in workflow.stages
        for column in stage.config_builder.get_column_configs()
    }
    for name in (SCENARIO_DESCRIPTION_COLUMN, "blueprint", "dataset_task"):
        params = columns[name].generator_params
        assert params.generation.model_alias == TEST_MODEL.alias
        assert params.judges[0].column.model_alias == JUDGE_MODEL.alias


def test_workflow_assembly_adds_environment_and_verifier_for_mcp_domain(tmp_path):
    workflow = build_generation_workflow(
        _FakeDataDesigner(tmp_path),
        name="test-domain",
        config=GenerationConfig(domain=TEST_DOMAIN, model_setup=TEST_MODEL_SETUP),
    )

    assert [stage.name for stage in workflow.stages][-2:] == [
        "environment-construction",
        "verifier",
    ]
    assert "tool_state" in _builder_column_names(workflow.stages[-2].config_builder)
    assert "verifier" in _builder_column_names(workflow.stages[-1].config_builder)
    assert workflow.stages[-1].on_success is None
