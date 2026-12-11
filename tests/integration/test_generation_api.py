# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the public explicit-domain generation API."""

from pathlib import Path

import pandas as pd

import data_designer.config as dd
from data_designer.interface import DataDesigner, ResumeMode, WorkflowMetadata
from mcp.server.fastmcp import FastMCP
import pytest
from pydantic import BaseModel, ValidationError

import nemo_memory_datasets as datasets
import nemo_memory_datasets.generation as generation
from nemo_memory_datasets.generators.run_artifacts import (
    WORKFLOW_METADATA_FILE_NAME,
)
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets import (
    ContainerImage,
    DatasetFormat,
    DomainDefinition,
    GenerationConfig,
    GenerationMetrics,
    GenerationResult,
    McpServerDefinition,
    generate_dataset,
)
from nemo_memory_datasets.tool_servers import (
    StatefulMcpServer,
    SqliteSeed,
    SqliteStateStore,
)

from tests.state_stores import ItemRow


TEST_PROVIDER = dd.ModelProvider(
    name="custom-provider",
    endpoint="https://models.example.test/v1",
    provider_type="openai",
    api_key="CUSTOM_MODEL_API_KEY",
)
TEST_MODEL = dd.ModelConfig(
    alias="custom-model",
    model="custom/test-model",
    provider=TEST_PROVIDER.name,
    inference_parameters=dd.ChatCompletionInferenceParams(
        temperature=0.5,
        max_tokens=4096,
        timeout=120,
    ),
)
TEST_MODEL_SETUP = ModelSetup(provider=TEST_PROVIDER, model=TEST_MODEL)
JUDGE_PROVIDER = dd.ModelProvider(
    name="judge-provider",
    endpoint="https://judges.example.test/v1",
    provider_type="openai",
    api_key="JUDGE_MODEL_API_KEY",
)
JUDGE_MODEL = dd.ModelConfig(
    alias="judge-model",
    model="custom/judge-model",
    provider=JUDGE_PROVIDER.name,
    inference_parameters=dd.ChatCompletionInferenceParams(
        temperature=0.0,
        max_tokens=2048,
        timeout=120,
    ),
)
JUDGE_MODEL_SETUP = ModelSetup(provider=JUDGE_PROVIDER, model=JUDGE_MODEL)


class CustomState(SqliteSeed):
    records: list[ItemRow]


class CustomServerStore(SqliteStateStore[CustomState]):
    pass


class CustomServer(StatefulMcpServer[CustomServerStore]):
    name = "custom"

    def register_tools(self, app: FastMCP) -> None:
        pass


def _custom_domain() -> DomainDefinition:
    return DomainDefinition(
        name="custom-domain",
        input_columns=(),
        scenario_prompt="Generate a custom scenario grounded in custom data.",
        task_generation_hint="Require the agent to use the custom tools.",
        mcp_servers=(
            McpServerDefinition(
                server=CustomServer,
                runtime=ContainerImage(image="custom/server:latest"),
            ),
        ),
    )


def _write_workflow_metadata(run_path: Path, stages: list[tuple[str, str]]) -> None:
    run_path.mkdir(parents=True, exist_ok=True)
    stage_metadata: list[dict[str, object]] = []
    for index, (name, status) in enumerate(stages):
        metadata: dict[str, object] = {
            "status": status,
            "index": index,
            "name": name,
            "stage_dir": f"stage-{index}-{name}",
            "depends_on": [],
            "allow_empty": False,
            "on_success_version": None,
            "output_processors": [],
            "output": "output",
            "sampling_strategy": "record",
            "selection_strategy": None,
            "fingerprint": f"fingerprint-{index}",
            "num_records_requested": 1,
            "seeded_from_stage": None,
            "seed_path": None,
            "config": {},
        }
        if status in {"completed", "completed_empty"}:
            output_records = 1 if status == "completed" else 0
            metadata.update(
                {
                    "num_records_actual": output_records,
                    "output_records": output_records,
                    "output_seed_path": f"stage-{index}-{name}/parquet-files",
                    "callback_output_path": None,
                    "output_processor_output_path": None,
                    "duration_sec": 1.0,
                }
            )
        stage_metadata.append(metadata)
    workflow_metadata = WorkflowMetadata.model_validate(
        {
            "name": run_path.name,
            "library_version": "0.9.3",
            "stages": stage_metadata,
        }
    )
    (run_path / WORKFLOW_METADATA_FILE_NAME).write_text(
        workflow_metadata.model_dump_json(indent=2),
        encoding="utf-8",
    )


def test_model_providers_includes_a_distinct_judge_provider():
    assert _config(judge_model_setup=JUDGE_MODEL_SETUP).model_providers == [
        TEST_PROVIDER,
        JUDGE_PROVIDER,
    ]


def test_generation_config_rejects_conflicting_provider_definitions():
    conflicting_provider = TEST_PROVIDER.model_copy(
        update={"endpoint": "https://other.example.test/v1"}
    )
    conflicting_setup = ModelSetup(
        provider=conflicting_provider,
        model=JUDGE_MODEL.model_copy(update={"provider": conflicting_provider.name}),
    )

    with pytest.raises(ValidationError, match="provider 'custom-provider'.*distinct"):
        GenerationConfig(
            domain=_custom_domain(),
            model_setup=TEST_MODEL_SETUP,
            judge_model_setup=conflicting_setup,
        )


def test_generation_config_reuses_an_identical_judge_provider():
    shared_provider_judge_setup = ModelSetup(
        provider=TEST_PROVIDER,
        model=JUDGE_MODEL.model_copy(update={"provider": TEST_PROVIDER.name}),
    )
    config = GenerationConfig(
        domain=_custom_domain(),
        model_setup=TEST_MODEL_SETUP,
        judge_model_setup=shared_provider_judge_setup,
    )
    assert config.model_providers == [TEST_PROVIDER]
    assert config.model_configs == [TEST_MODEL, shared_provider_judge_setup.model]


@pytest.mark.parametrize("status", ["running", "failed"])
def test_existing_final_stage_does_not_treat_partial_stage_as_complete(
    tmp_path, status
):
    run_path = tmp_path / "artifacts" / "custom-run"
    _write_workflow_metadata(
        run_path,
        [
            ("scenario-generation", "completed"),
            ("task-blueprint-generation", status),
        ],
    )

    assert (
        generation._existing_final_stage_if_target_satisfied(
            run_path, "task-blueprint-generation"
        )
        is None
    )


def test_existing_final_stage_uses_completed_prefix_before_partial_stage(
    tmp_path,
):
    run_path = tmp_path / "artifacts" / "custom-run"
    _write_workflow_metadata(
        run_path,
        [
            ("scenario-generation", "completed"),
            ("task-blueprint-generation", "completed_empty"),
            ("task-generation", "failed"),
        ],
    )

    assert (
        generation._existing_final_stage_if_target_satisfied(
            run_path, "task-blueprint-generation"
        )
        == "task-blueprint-generation"
    )


def test_existing_final_stage_ignores_invalid_workflow_metadata(tmp_path):
    run_path = tmp_path / "artifacts" / "custom-run"
    run_path.mkdir(parents=True)
    (run_path / WORKFLOW_METADATA_FILE_NAME).write_text(
        '{"name":"custom-run","stages":[{"name":"verifier","status":"completed"}]}',
        encoding="utf-8",
    )

    assert (
        generation._existing_final_stage_if_target_satisfied(run_path, "verifier")
        is None
    )


@pytest.mark.parametrize("num_records", [0, -1, True, 1.5, "1"])
def test_generation_config_requires_a_strict_positive_integer_record_count(
    num_records,
):
    with pytest.raises(ValidationError):
        GenerationConfig(
            domain=_custom_domain(),
            model_setup=TEST_MODEL_SETUP,
            num_records=num_records,
        )


def test_generation_config_accepts_a_native_seed_source(tmp_path):
    seed_path = tmp_path / "seed.jsonl"
    seed_path.write_text('{"case": "example"}\n', encoding="utf-8")
    seed_source = dd.LocalFileSeedSource(path=str(seed_path))
    config = GenerationConfig(
        domain=_custom_domain(),
        model_setup=TEST_MODEL_SETUP,
        seed_source=seed_source,
    )

    assert config.seed_source is seed_source


def test_generation_contracts_are_frozen_pydantic_models(tmp_path):
    config = GenerationConfig(
        domain=_custom_domain(),
        model_setup=TEST_MODEL_SETUP,
        final_stage="task-generation",
    )
    result = GenerationResult(
        dataset_path=tmp_path / "dataset",
        run_path=tmp_path,
        metrics_path=tmp_path / "metrics.json",
        num_records=3,
    )

    assert isinstance(config, BaseModel)
    assert config.run_config.max_conversation_correction_steps == 3
    assert isinstance(result, BaseModel)
    assert config.model_dump(exclude={"domain", "model_setup"}) == {
        "judge_model_setup": None,
        "run_config": config.run_config.model_dump(),
        "num_records": 3,
        "task_step_values": None,
        "seed_source": None,
        "include_trace": False,
        "resume_stage": None,
        "final_stage": "task-generation",
        "overwrite": False,
    }
    assert result.model_dump(mode="json") == {
        "dataset_path": str(tmp_path / "dataset"),
        "run_path": str(tmp_path),
        "metrics_path": str(tmp_path / "metrics.json"),
        "num_records": 3,
        "retained_final_stage": None,
    }
    for model, field, value in (
        (config, "overwrite", True),
        (result, "num_records", 4),
    ):
        with pytest.raises(ValidationError, match="Instance is frozen"):
            setattr(model, field, value)


def test_public_package_exports_generation_contracts():
    assert datasets.DatasetFormat is DatasetFormat
    assert datasets.GenerationConfig is GenerationConfig
    assert datasets.GenerationMetrics is GenerationMetrics
    assert datasets.GenerationResult is GenerationResult
    assert datasets.DomainDefinition is DomainDefinition
    assert datasets.generate_dataset is generate_dataset


def test_custom_domain_carries_an_importable_server_class():
    mcp_server = McpServerDefinition(
        server=CustomServer,
        runtime=ContainerImage(image="custom/server:latest"),
    )
    domain = DomainDefinition(
        name="custom-tools",
        input_columns=(),
        scenario_prompt="Generate a custom scenario.",
        mcp_servers=(mcp_server,),
    )

    assert domain.mcp_servers == (mcp_server,)
    assert mcp_server.server is CustomServer
    assert mcp_server.name == "custom"
    assert mcp_server.seed_model is CustomState


@pytest.mark.parametrize("values", [[], [1], [4, 1], [0], [-1], [True], [1.5], ["2"]])
def test_generation_config_rejects_invalid_task_step_values(values):
    with pytest.raises(ValidationError, match="task_step_values"):
        GenerationConfig(
            domain=_custom_domain(),
            model_setup=TEST_MODEL_SETUP,
            task_step_values=values,
        )


@pytest.mark.parametrize(
    "judge_setup", [None, TEST_MODEL_SETUP.model_copy(deep=True), JUDGE_MODEL_SETUP]
)
def test_generation_config_resolves_model_definitions(judge_setup):
    config = GenerationConfig(
        domain=_custom_domain(),
        model_setup=TEST_MODEL_SETUP,
        judge_model_setup=judge_setup,
    )
    selected = judge_setup or TEST_MODEL_SETUP
    assert config.model is TEST_MODEL
    assert config.judge_setup is selected
    assert config.judge_model is selected.model
    assert config.model_configs == (
        [TEST_MODEL] if selected.model == TEST_MODEL else [TEST_MODEL, JUDGE_MODEL]
    )
    assert config.model_providers == (
        [TEST_PROVIDER]
        if selected.provider == TEST_PROVIDER
        else [TEST_PROVIDER, JUDGE_PROVIDER]
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"model": "another-model"},
        {"provider": "another-provider"},
        {"inference_parameters": dd.ChatCompletionInferenceParams(temperature=0.7)},
    ],
)
def test_generation_config_rejects_conflicting_model_aliases(updates):
    judge = TEST_MODEL.model_copy(update=updates)
    provider = TEST_PROVIDER.model_copy(update={"name": judge.provider})
    with pytest.raises(ValueError, match="conflicting definitions"):
        GenerationConfig(
            domain=_custom_domain(),
            model_setup=TEST_MODEL_SETUP,
            judge_model_setup=ModelSetup(provider=provider, model=judge),
        )


class RecordingWorkflow:
    """Use a real offline workflow and record its execution options."""

    def __init__(self, run_path, num_records=2):
        self.calls = []
        self.workflow = DataDesigner(artifact_path=run_path.parent).compose_workflow(
            name=run_path.name
        )
        for index, name in enumerate(
            ("scenario-generation", "task-blueprint-semantic-gate", "verifier")
        ):
            builder = dd.DataDesignerConfigBuilder()
            builder.add_column(
                dd.ExpressionColumnConfig(
                    name=f"value_{index}", expr="kept", dtype="str"
                )
            )
            self.workflow.add_stage(
                name, builder, num_records=num_records if index == 0 else None
            )

    def run(self, *, resume, targets, rerun_from):
        self.calls.append((resume, targets, rerun_from))
        return self.workflow.run(resume=resume, targets=targets, rerun_from=rerun_from)


class MustNotRun:
    def run(self, *, resume, targets, rerun_from):
        pytest.fail("Invalid input reached workflow execution")


def _config(**kwargs):
    return GenerationConfig(
        domain=_custom_domain(), model_setup=TEST_MODEL_SETUP, **kwargs
    )


@pytest.mark.parametrize("output_format", list(DatasetFormat))
def test_generation_packages_real_rows_and_metrics(tmp_path, output_format):
    run_path = tmp_path / "custom-run"
    run_path.mkdir()
    (run_path / "notes.txt").write_text("keep me")
    stale = run_path / "dataset" / "old.json"
    stale.parent.mkdir()
    stale.write_text("stale")
    workflow = RecordingWorkflow(run_path)

    result = generation._generate_dataset(
        _config(overwrite=True),
        run_path=run_path,
        workflow=workflow,
        output_format=output_format,
    )

    if output_format is DatasetFormat.JSON:
        rows = pd.read_json(result.dataset_path / "output.json")
    else:
        rows = pd.read_parquet(result.dataset_path)
    assert (
        rows.to_dict(orient="records")
        == [{"value_0": "kept", "value_1": "kept", "value_2": "kept"}] * 2
    )
    assert result.num_records == 2
    assert (
        GenerationMetrics.load(
            result.metrics_path
        ).yield_metrics.overall.forwarded_count
        == 2
    )
    assert (run_path / "notes.txt").read_text() == "keep me"
    assert not stale.exists()
    assert workflow.calls == [(ResumeMode.NEVER, "verifier", None)]


@pytest.mark.parametrize("final_stage", [None, "scenario-generation"])
def test_completed_generation_preserves_all_packaged_bytes(tmp_path, final_stage):
    run_path = tmp_path / "custom-run"
    workflow = RecordingWorkflow(run_path)
    first = generation._generate_dataset(
        _config(), run_path=run_path, workflow=workflow
    )
    paths = [first.dataset_path / "output.json", first.metrics_path]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}

    result = generation._generate_dataset(
        _config(final_stage=final_stage),
        run_path=run_path,
        workflow=workflow,
    )

    assert result.retained_final_stage == "verifier"
    assert result.num_records == 2
    assert before == {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths
    }
    assert workflow.calls[-1] == (ResumeMode.ALWAYS, "verifier", None)


@pytest.mark.parametrize("overwrite", [False, True])
def test_resume_preserves_earlier_stages_and_prunes_stale_output(tmp_path, overwrite):
    run_path = tmp_path / "custom-run"
    workflow = RecordingWorkflow(run_path)
    generation._generate_dataset(
        _config(
            final_stage="task-blueprint-semantic-gate"
            if overwrite
            else "scenario-generation"
        ),
        run_path=run_path,
        workflow=workflow,
    )
    earlier = run_path / "stage-0-scenario-generation"
    before = {
        p.relative_to(earlier): p.read_bytes() for p in earlier.rglob("*.parquet")
    }
    assert before
    stale = run_path / "stage-9-stale"
    stale.mkdir()
    (stale / "output.json").write_text("stale")

    result = generation._generate_dataset(
        _config(
            final_stage="task-blueprint-semantic-gate",
            resume_stage="task-blueprint-semantic-gate",
            overwrite=overwrite,
        ),
        run_path=run_path,
        workflow=workflow,
    )

    assert workflow.calls[-1] == (
        ResumeMode.IF_POSSIBLE,
        "task-blueprint-semantic-gate",
        "task-blueprint-semantic-gate",
    )
    assert before == {
        p.relative_to(earlier): p.read_bytes() for p in earlier.rglob("*.parquet")
    }
    assert stale.exists() is (not overwrite)
    assert result.retained_final_stage is None
    metrics = GenerationMetrics.load(result.metrics_path)
    assert [stage.execution for stage in metrics.duration_metrics.stages] == [
        "reused",
        "active",
    ]


@pytest.mark.parametrize(
    "status", ["running", "failed", "completed", "completed_empty"]
)
def test_resume_requires_overwrite_before_execution(tmp_path, status):
    _write_workflow_metadata(
        tmp_path,
        [
            ("scenario-generation", "completed"),
            ("task-blueprint-semantic-gate", status),
        ],
    )
    with pytest.raises(ValueError, match="requires overwrite=True"):
        generation._generate_dataset(
            _config(resume_stage="task-blueprint-semantic-gate"),
            run_path=tmp_path,
            workflow=MustNotRun(),
        )


def test_invalid_format_preserves_existing_run(tmp_path):
    marker = tmp_path / "dataset" / "notes.txt"
    marker.parent.mkdir()
    marker.write_text("keep me")
    with pytest.raises(ValueError, match="csv"):
        generation._generate_dataset(
            _config(overwrite=True),
            run_path=tmp_path,
            workflow=MustNotRun(),
            output_format="csv",
        )
    assert marker.read_text() == "keep me"


def test_public_generation_wires_production_input_stage(tmp_path, monkeypatch):
    # The public entry point owns the current directory. Execute only the offline input stage.
    monkeypatch.chdir(tmp_path)
    result = generate_dataset(
        _config(num_records=2, final_stage="input-sampling"), name="public-run"
    )
    rows = pd.read_json(result.dataset_path / "output.json")
    assert len(rows) == result.num_records == 2
    assert result.run_path == tmp_path / "artifacts" / "public-run"
    assert rows["input_id"].nunique() == 2


def test_missing_workflow_output_fails_before_packaging(tmp_path):
    class EmptyResults:
        def load_dataset(self):
            return None

    class EmptyWorkflow:
        def run(self, *, resume, targets, rerun_from):
            return EmptyResults()

    with pytest.raises(ValueError, match="Generation did not return a dataset"):
        generation._generate_dataset(
            _config(), run_path=tmp_path, workflow=EmptyWorkflow()
        )
    assert list(tmp_path.iterdir()) == []
