# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for stage-boundary candidate filtering."""

from __future__ import annotations

import json
from pathlib import Path

import data_designer.config as dd
import pandas as pd
import pytest
from data_designer.interface import DataDesigner, WorkflowMetadata
from data_designer.interface.errors import DataDesignerWorkflowError
from pydantic import ValidationError

from nemo_memory_datasets.generators.filtering import (
    ACCEPTED_FILE_NAME,
    CANDIDATE_REJECTION_CRITERIA_COLUMN,
    CANDIDATE_REJECTION_DETAIL_COLUMN,
    CANDIDATE_REJECTION_REASON_COLUMN,
    CANDIDATE_REJECTION_STAGE_COLUMN,
    CriterionEvaluation,
    CriterionMetrics,
    FilterCriterionSummary,
    FilterSummary,
    GateMetrics,
    REJECTED_FILE_NAME,
    FILTER_FOLDER_NAME,
    SUMMARY_FILE_NAME,
    apply_stage_filter,
)
from nemo_memory_datasets.generators.stages.base import Stage, StageFilterCriterion
from nemo_memory_datasets.generators.run_artifacts import (
    WORKFLOW_METADATA_FILE_NAME,
    write_metrics,
)
from nemo_memory_datasets.generators.workflow import _filter_kwargs
from nemo_memory_datasets.constants import INPUT_ID_COLUMN, SCENARIO_DESCRIPTION_COLUMN


def test_apply_stage_filter_writes_accepted_and_rejected_artifacts(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame(
            [
                {"id": "keep-a", "quality_score": 1.0},
                {"id": "reject-a", "quality_score": 0.25},
                {"id": "keep-b", "quality_score": 0.75},
            ]
        ),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="task-generation",
        criteria=(
            StageFilterCriterion(
                name="quality_score",
                min_score=0.75,
            ),
        ),
    )

    filter_path = stage_path / FILTER_FOLDER_NAME
    assert accepted_path == filter_path / ACCEPTED_FILE_NAME

    accepted = pd.read_parquet(accepted_path)
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    summary = json.loads((filter_path / SUMMARY_FILE_NAME).read_text())

    assert accepted.to_dict(orient="records") == [
        {"id": "keep-a", "quality_score": 1.0},
        {"id": "keep-b", "quality_score": 0.75},
    ]
    assert rejected["id"].to_list() == ["reject-a"]
    assert rejected[CANDIDATE_REJECTION_STAGE_COLUMN].to_list() == ["task-generation"]
    assert rejected[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == ["quality_score"]
    assert rejected[CANDIDATE_REJECTION_DETAIL_COLUMN].to_list() == [None]
    assert json.loads(rejected[CANDIDATE_REJECTION_CRITERIA_COLUMN].iloc[0]) == [
        {
            "name": "quality_score",
            "column": "quality_score",
            "score": 0.25,
            "min_score": 0.75,
        }
    ]
    assert summary["evaluated_count"] == 3
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 1
    assert summary["reason_counts"] == {"quality_score": 1}
    assert summary["criteria"] == [
        {
            "name": "quality_score",
            "path": "quality_score",
            "min_score": 0.75,
            "explanation_path": None,
            "passed_count": 2,
            "failed_count": 1,
            "invalid_count": 0,
            "average_score": 2 / 3,
        }
    ]


def test_apply_stage_filter_treats_boolean_as_score(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame(
            [
                {"id": "keep", "is_valid": True},
                {"id": "reject", "is_valid": False},
            ]
        ),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="scenario-generation",
        criteria=(
            StageFilterCriterion(
                name="schema_validation",
                path="is_valid",
                min_score=1.0,
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    filter_path = stage_path / FILTER_FOLDER_NAME
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)

    assert accepted["id"].to_list() == ["keep"]
    assert rejected["id"].to_list() == ["reject"]
    assert rejected[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == [
        "schema_validation"
    ]
    assert rejected[CANDIDATE_REJECTION_DETAIL_COLUMN].to_list() == [None]


def test_apply_stage_filter_uses_criterion_name_and_row_explanation(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame(
            [
                {
                    "id": "keep",
                    "is_valid": True,
                    "validation_detail": None,
                },
                {
                    "id": "reject",
                    "is_valid": False,
                    "validation_detail": "step 2 reads the wrong dependency",
                },
            ]
        ),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="task-blueprint-generation",
        criteria=(
            StageFilterCriterion(
                name="blueprint_validation",
                path="is_valid",
                min_score=1.0,
                explanation_path="validation_detail",
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    filter_path = stage_path / FILTER_FOLDER_NAME
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    summary = json.loads((filter_path / SUMMARY_FILE_NAME).read_text())
    evaluation = json.loads(rejected[CANDIDATE_REJECTION_CRITERIA_COLUMN].iloc[0])[0]

    assert accepted["id"].to_list() == ["keep"]
    assert rejected[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == [
        "blueprint_validation"
    ]
    assert rejected[CANDIDATE_REJECTION_DETAIL_COLUMN].to_list() == [
        "step 2 reads the wrong dependency"
    ]
    assert evaluation["name"] == "blueprint_validation"
    assert evaluation["explanation"] == "step 2 reads the wrong dependency"
    assert summary["reason_counts"] == {"blueprint_validation": 1}


def test_apply_stage_filter_reads_structured_column_paths(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame(
            [
                {
                    "id": "keep",
                    "judge": {
                        "memory_relevance": {
                            "score": 1,
                            "reasoning": "Later work requires prior facts.",
                        }
                    },
                },
                {
                    "id": "reject",
                    "judge": {
                        "memory_relevance": {
                            "score": 0,
                            "reasoning": "Every step can be solved independently.",
                        }
                    },
                },
            ]
        ),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="scenario-quality",
        criteria=(
            StageFilterCriterion(
                name="memory_relevance",
                path="judge.memory_relevance.score",
                min_score=1.0,
                explanation_path="judge.memory_relevance.reasoning",
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    filter_path = stage_path / FILTER_FOLDER_NAME
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    evaluation = json.loads(rejected[CANDIDATE_REJECTION_CRITERIA_COLUMN].iloc[0])[0]

    assert accepted["id"].to_list() == ["keep"]
    assert rejected["id"].to_list() == ["reject"]
    assert evaluation == {
        "name": "memory_relevance",
        "column": "judge.memory_relevance.score",
        "explanation": "Every step can be solved independently.",
        "min_score": 1.0,
        "score": 0.0,
    }


def test_apply_stage_filter_requires_criteria(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame([{"id": "row", "quality_score": 1.0}]),
    )

    with pytest.raises(ValueError, match="at least one criterion"):
        apply_stage_filter(
            stage_dataset_path=stage_path,
            stage_name="scenario-generation",
            criteria=(),
        )


@pytest.mark.parametrize(
    ("min_score", "error_type"),
    [
        ("0.5", "float_type"),
        (None, "float_type"),
        (True, "float_type"),
        (float("nan"), "finite_number"),
        (float("inf"), "finite_number"),
    ],
)
def test_stage_filter_criterion_requires_finite_numeric_threshold(
    min_score, error_type
):
    with pytest.raises(ValidationError) as exc_info:
        StageFilterCriterion(name="quality_score", min_score=min_score)

    assert exc_info.value.errors()[0]["type"] == error_type


def test_stage_filter_criterion_allows_negative_threshold():
    criterion = StageFilterCriterion(name="quality_score", min_score=-1.0)

    assert criterion.min_score == -1.0
    assert criterion.path == criterion.name


def test_stage_filter_criterion_requires_valid_dot_delimited_path():
    with pytest.raises(ValidationError) as exc_info:
        StageFilterCriterion(name="quality_score", path="quality..score", min_score=0.0)

    assert exc_info.value.errors()[0]["type"] == "string_pattern_mismatch"


@pytest.mark.parametrize(
    "model",
    [
        StageFilterCriterion,
        CriterionEvaluation,
        CriterionMetrics,
        GateMetrics,
        FilterCriterionSummary,
        FilterSummary,
    ],
)
def test_stage_filter_models_describe_every_field(model):
    properties = model.model_json_schema()["properties"]

    assert all("description" in field for field in properties.values())


def test_stage_requires_unique_filter_criterion_names():
    criterion = StageFilterCriterion(name="quality_score", min_score=0.5)

    with pytest.raises(ValidationError, match="criterion names must be unique"):
        Stage(
            name="task-generation",
            builder=dd.DataDesignerConfigBuilder(),
            filter_criteria=(criterion, criterion),
        )


def test_filter_criterion_summary_derives_evaluated_count():
    summary = FilterCriterionSummary(
        name="quality_score",
        path="quality_score",
        min_score=0.75,
        passed_count=2,
        failed_count=1,
        invalid_count=1,
        average_score=0.75,
    )

    assert summary.evaluated_count == 4
    assert "evaluated_count" not in summary.model_dump(mode="json")


def test_apply_stage_filter_rejects_when_any_criterion_fails(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame(
            [
                {"id": "keep", "score_a": 0.8, "score_b": 0.9},
                {"id": "reject-a", "score_a": 0.4, "score_b": 0.9},
                {"id": "reject-b", "score_a": 0.8, "score_b": 0.2},
                {"id": "reject-both", "score_a": 0.4, "score_b": 0.2},
            ]
        ),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="task-generation",
        criteria=(
            StageFilterCriterion(
                name="score_a",
                min_score=0.5,
            ),
            StageFilterCriterion(
                name="score_b",
                min_score=0.5,
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    filter_path = stage_path / FILTER_FOLDER_NAME
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    summary = json.loads((filter_path / SUMMARY_FILE_NAME).read_text())

    assert accepted["id"].to_list() == ["keep"]
    assert rejected["id"].to_list() == ["reject-a", "reject-b", "reject-both"]
    assert rejected[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == [
        "score_a",
        "score_b",
        "score_a;score_b",
    ]
    assert [
        {
            key: criterion[key]
            for key in (
                "path",
                "passed_count",
                "failed_count",
                "invalid_count",
                "average_score",
            )
        }
        for criterion in summary["criteria"]
    ] == [
        {
            "path": "score_a",
            "passed_count": 2,
            "failed_count": 2,
            "invalid_count": 0,
            "average_score": pytest.approx(0.6),
        },
        {
            "path": "score_b",
            "passed_count": 2,
            "failed_count": 2,
            "invalid_count": 0,
            "average_score": pytest.approx(0.55),
        },
    ]


def test_apply_stage_filter_fails_on_missing_criterion_column(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame([{"id": "row", "quality_score": 1.0}]),
    )

    with pytest.raises(DataDesignerWorkflowError, match="missing column"):
        apply_stage_filter(
            stage_dataset_path=stage_path,
            stage_name="task-generation",
            criteria=(
                StageFilterCriterion(
                    name="missing_score",
                    min_score=0.5,
                ),
            ),
        )


@pytest.mark.parametrize(
    "malformed_score",
    [{"score": 1.0}, None, float("inf")],
    ids=["non-scalar", "missing", "non-finite"],
)
def test_apply_stage_filter_audits_malformed_score_value(tmp_path, malformed_score):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame([{"id": "row", "quality_score": malformed_score}]),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="task-generation",
        criteria=(
            StageFilterCriterion(
                name="quality_score",
                min_score=0.5,
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    filter_path = stage_path / FILTER_FOLDER_NAME
    rejected = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    criterion = json.loads(rejected[CANDIDATE_REJECTION_CRITERIA_COLUMN].iloc[0])[0]
    summary = json.loads((filter_path / SUMMARY_FILE_NAME).read_text())

    assert accepted.empty
    assert rejected["id"].to_list() == ["row"]
    assert rejected[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == ["quality_score"]
    assert criterion["score"] is None
    assert criterion["name"] == "quality_score"
    assert criterion["error"] in rejected[CANDIDATE_REJECTION_DETAIL_COLUMN].iloc[0]
    assert summary["criteria"][0]["passed_count"] == 0
    assert summary["criteria"][0]["failed_count"] == 0
    assert summary["criteria"][0]["invalid_count"] == 1
    assert summary["criteria"][0]["average_score"] is None


def test_apply_stage_filter_identifies_non_mapping_path_segment(tmp_path):
    stage_path = _write_stage_dataset(
        tmp_path,
        pd.DataFrame([{"id": "row", "quality": "malformed"}]),
    )

    accepted_path = apply_stage_filter(
        stage_dataset_path=stage_path,
        stage_name="task-generation",
        criteria=(
            StageFilterCriterion(
                name="quality_score",
                path="quality.score",
                min_score=0.5,
            ),
        ),
    )

    accepted = pd.read_parquet(accepted_path)
    rejected = pd.read_parquet(stage_path / FILTER_FOLDER_NAME / REJECTED_FILE_NAME)
    criterion = json.loads(rejected[CANDIDATE_REJECTION_CRITERIA_COLUMN].iloc[0])[0]

    assert accepted.empty
    assert "traverses a non-mapping value" in criterion["error"]


def test_stage_filter_filters_downstream_workflow_seed(tmp_path):
    workflow = _build_seeded_filter_workflow(
        tmp_path,
        pd.DataFrame(
            [
                {
                    "seed_scenario_description": "keep one",
                    "seed_quality_score": 1.0,
                },
                {
                    "seed_scenario_description": "reject one",
                    "seed_quality_score": 0.25,
                },
                {
                    "seed_scenario_description": "keep two",
                    "seed_quality_score": 0.75,
                },
            ]
        ),
    )

    results = workflow.run()
    final_df = results.load_dataset()
    metrics_path = write_metrics(
        results=results,
        path=tmp_path / "new" / "artifact-directory" / "metrics.json",
        workflow_metadata=WorkflowMetadata.model_validate_json(
            (tmp_path / "seeded-filter-smoke" / WORKFLOW_METADATA_FILE_NAME).read_text(
                encoding="utf-8"
            )
        ),
        resume_stage=None,
    )
    scenario_output_path = results.get_stage_output_path("scenario-generation")
    filter_path = scenario_output_path.parent
    rejected_df = pd.read_parquet(filter_path / REJECTED_FILE_NAME)
    summary = json.loads((filter_path / SUMMARY_FILE_NAME).read_text())

    assert scenario_output_path.name == ACCEPTED_FILE_NAME
    assert final_df[SCENARIO_DESCRIPTION_COLUMN].to_list() == ["keep one", "keep two"]
    assert final_df["dataset_task"].to_list() == [
        {"source": "keep one"},
        {"source": "keep two"},
    ]
    assert rejected_df[SCENARIO_DESCRIPTION_COLUMN].to_list() == ["reject one"]
    assert rejected_df[CANDIDATE_REJECTION_REASON_COLUMN].to_list() == ["quality_score"]
    assert summary["evaluated_count"] == 3
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 1
    metrics = json.loads(metrics_path.read_text())
    assert metrics["workflow_name"] == "seeded-filter-smoke"
    assert metrics["yield_metrics"]["overall"] == {
        "input_count": 3,
        "forwarded_count": 2,
        "rejected_count": 1,
        "yield_rate": 2 / 3,
    }
    assert metrics["duration_metrics"]["overall"]["active_sec"] == pytest.approx(
        sum(stage["duration_sec"] for stage in metrics["duration_metrics"]["stages"])
    )
    assert metrics["duration_metrics"]["overall"]["reused_sec"] == 0
    assert metrics["duration_metrics"]["overall"]["total_sec"] == pytest.approx(
        metrics["duration_metrics"]["overall"]["active_sec"]
    )
    assert [stage["execution"] for stage in metrics["duration_metrics"]["stages"]] == [
        "active",
        "active",
        "active",
        "active",
        "active",
        "active",
    ]
    assert [stage["stage"] for stage in metrics["duration_metrics"]["stages"]] == [
        stage["stage"] for stage in metrics["yield_metrics"]["stages"]
    ]
    assert metrics["quality_metrics"] == {
        "gates": [
            {
                "gate": "scenario-generation",
                "evaluated_count": 3,
                "accepted_count": 2,
                "rejected_count": 1,
                "criteria": [
                    {
                        "criterion": "quality_score",
                        "evaluated_count": 3,
                        "passed_count": 2,
                        "failed_count": 1,
                        "invalid_count": 0,
                        "average_score": 2 / 3,
                    }
                ],
            }
        ]
    }
    assert metrics["yield_metrics"]["stages"] == [
        {
            "stage": "input-sampling",
            "input_count": 3,
            "forwarded_count": 3,
            "rejected_count": 0,
            "yield_rate": 1.0,
        },
        {
            "stage": "scenario-generation",
            "input_count": 3,
            "forwarded_count": 2,
            "rejected_count": 1,
            "yield_rate": 2 / 3,
        },
        {
            "stage": "task-blueprint-generation",
            "input_count": 2,
            "forwarded_count": 2,
            "rejected_count": 0,
            "yield_rate": 1.0,
        },
        {
            "stage": "task-generation",
            "input_count": 2,
            "forwarded_count": 2,
            "rejected_count": 0,
            "yield_rate": 1.0,
        },
        {
            "stage": "environment-construction",
            "input_count": 2,
            "forwarded_count": 2,
            "rejected_count": 0,
            "yield_rate": 1.0,
        },
        {
            "stage": "verifier",
            "input_count": 2,
            "forwarded_count": 2,
            "rejected_count": 0,
            "yield_rate": 1.0,
        },
    ]


def test_stage_filter_fails_workflow_when_all_rows_rejected(tmp_path):
    workflow = _build_seeded_filter_workflow(
        tmp_path,
        pd.DataFrame(
            [
                {
                    "seed_scenario_description": "reject one",
                    "seed_quality_score": 0.25,
                },
                {
                    "seed_scenario_description": "reject two",
                    "seed_quality_score": 0.0,
                },
            ]
        ),
    )

    with pytest.raises(DataDesignerWorkflowError, match="produced an empty output"):
        workflow.run()


def _write_stage_dataset(tmp_path: Path, df: pd.DataFrame) -> Path:
    stage_path = tmp_path / "stage-0-example"
    final_path = stage_path / "parquet-files"
    final_path.mkdir(parents=True)
    df.to_parquet(final_path / "batch_00000.parquet", index=False)
    return stage_path


def _build_seeded_filter_workflow(tmp_path: Path, seed_df: pd.DataFrame):
    seed_path = tmp_path / "seed.parquet"
    seed_df.to_parquet(seed_path, index=False)

    input_builder = dd.DataDesignerConfigBuilder().with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed_path)),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    input_builder.add_column(
        dd.SamplerColumnConfig(
            name=INPUT_ID_COLUMN,
            sampler_type=dd.SamplerType.UUID,
            params=dd.UUIDSamplerParams(prefix="input-"),
        )
    )

    scenario_builder = dd.DataDesignerConfigBuilder()
    scenario_builder.add_column(
        dd.ExpressionColumnConfig(
            name=SCENARIO_DESCRIPTION_COLUMN,
            expr="{{ seed_scenario_description }}",
            dtype="str",
        )
    )
    scenario_builder.add_column(
        dd.ExpressionColumnConfig(
            name="quality_score",
            expr="{{ seed_quality_score }}",
            dtype="float",
        )
    )

    @dd.custom_column_generator(required_columns=[SCENARIO_DESCRIPTION_COLUMN])
    def _make_dataset_task(row: dict, generator_params: None) -> dict:
        row["dataset_task"] = {"source": row[SCENARIO_DESCRIPTION_COLUMN]}
        return row

    task_builder = dd.DataDesignerConfigBuilder()
    task_builder.add_column(
        dd.CustomColumnConfig(
            name="dataset_task",
            generator_function=_make_dataset_task,
        )
    )
    blueprint_builder = dd.DataDesignerConfigBuilder()
    blueprint_builder.add_column(
        dd.ExpressionColumnConfig(
            name="blueprint",
            expr="{{ seed_scenario_description }}",
            dtype="str",
        )
    )

    @dd.custom_column_generator(required_columns=["dataset_task"])
    def _make_tool_state(row: dict, generator_params: None) -> dict:
        row["tool_state"] = {"test": "state"}
        return row

    @dd.custom_column_generator(required_columns=["tool_state"])
    def _make_verifier(row: dict, generator_params: None) -> dict:
        row["verifier"] = {"steps": ["fixture"]}
        return row

    environment_builder = dd.DataDesignerConfigBuilder()
    environment_builder.add_column(
        dd.CustomColumnConfig(
            name="tool_state",
            generator_function=_make_tool_state,
        )
    )
    verifier_builder = dd.DataDesignerConfigBuilder()
    verifier_builder.add_column(
        dd.CustomColumnConfig(name="verifier", generator_function=_make_verifier)
    )

    workflow = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[
            dd.ModelProvider(
                name="noop", endpoint="http://localhost", provider_type="openai"
            )
        ],
        mcp_providers=[],
    ).compose_workflow(name="seeded-filter-smoke")
    stages = [
        Stage(name="input-sampling", builder=input_builder),
        Stage(
            name="scenario-generation",
            builder=scenario_builder,
            filter_criteria=(
                StageFilterCriterion(name="quality_score", min_score=0.75),
            ),
        ),
        Stage(name="task-blueprint-generation", builder=blueprint_builder),
        Stage(name="task-generation", builder=task_builder),
        Stage(name="environment-construction", builder=environment_builder),
        Stage(name="verifier", builder=verifier_builder),
    ]
    for index, stage in enumerate(stages):
        workflow.add_stage(
            stage.name,
            stage.builder,
            num_records=len(seed_df) if index == 0 else None,
            **_filter_kwargs(stage),
        )
    return workflow
