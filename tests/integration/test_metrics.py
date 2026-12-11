# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generation metric assembly."""

from typing import cast

from data_designer.interface import (
    CompletedWorkflowStageMetadata,
    CompositeWorkflowResults,
    RunningWorkflowStageMetadata,
    SkippedWorkflowStageMetadata,
    WorkflowMetadata,
    WorkflowStageMetadata,
)
import pytest
from pydantic import ValidationError

from nemo_memory_datasets.generators.filtering import (
    FilterCriterionSummary,
    FilterSummary,
)
from nemo_memory_datasets.metrics import (
    DurationMetric,
    DurationMetrics,
    GenerationMetrics,
    QualityCriterionMetric,
    QualityGateMetric,
    QualityMetrics,
    YieldMetric,
    YieldMetrics,
    build_duration_metrics,
    build_quality_metrics,
    build_yield_metrics,
)


class _StageResult:
    def __init__(self, record_count: int) -> None:
        self.record_count = record_count

    def count_records(self) -> int:
        return self.record_count


class _WorkflowResults:
    def __init__(self) -> None:
        self._stages = {
            "scenario-generation": _StageResult(10),
            "task-generation": _StageResult(8),
        }
        self._output_counts = {
            "scenario-generation": 8,
            "task-generation": 6,
        }

    def items(self):
        return self._stages.items()

    def count_stage_output_records(self, stage_name: str) -> int:
        return self._output_counts[stage_name]


def _workflow_metadata(
    *stages: WorkflowStageMetadata,
) -> WorkflowMetadata:
    return WorkflowMetadata(
        name="example",
        library_version="0.9.3",
        stages=list(stages),
    )


def _completed_stage(
    index: int,
    name: str,
    duration_sec: float,
    *,
    empty: bool = False,
) -> CompletedWorkflowStageMetadata:
    return CompletedWorkflowStageMetadata(
        status="completed_empty" if empty else "completed",
        index=index,
        name=name,
        stage_dir=f"stage-{index}-{name}",
        depends_on=[],
        allow_empty=False,
        on_success_version=None,
        output_processors=[],
        output="output",
        sampling_strategy="record",
        selection_strategy=None,
        fingerprint=f"fingerprint-{index}",
        num_records_requested=1,
        seeded_from_stage=None,
        seed_path=None,
        config={},
        num_records_actual=1,
        output_records=1,
        output_seed_path=f"stage-{index}-{name}/parquet-files",
        callback_output_path=None,
        output_processor_output_path=None,
        duration_sec=duration_sec,
    )


def _skipped_stage(index: int, name: str) -> SkippedWorkflowStageMetadata:
    return SkippedWorkflowStageMetadata(
        status="skipped_empty_upstream",
        index=index,
        name=name,
        stage_dir=f"stage-{index}-{name}",
        depends_on=[],
        allow_empty=False,
        on_success_version=None,
        output_processors=[],
        output="output",
        sampling_strategy="record",
        selection_strategy=None,
        upstream_stage="previous-stage",
    )


def _running_stage(index: int, name: str) -> RunningWorkflowStageMetadata:
    return RunningWorkflowStageMetadata(
        status="running",
        index=index,
        name=name,
        stage_dir=f"stage-{index}-{name}",
        depends_on=[],
        allow_empty=False,
        on_success_version=None,
        output_processors=[],
        output="output",
        sampling_strategy="record",
        selection_strategy=None,
        fingerprint=f"fingerprint-{index}",
        num_records_requested=1,
        seeded_from_stage=None,
        seed_path=None,
        config={},
    )


def test_build_yield_metrics_returns_overall_and_per_stage_yield() -> None:
    overall_yield, stage_yield = build_yield_metrics(
        cast(CompositeWorkflowResults, _WorkflowResults())
    )

    assert overall_yield.model_dump() == {
        "input_count": 10,
        "forwarded_count": 6,
        "rejected_count": 4,
        "yield_rate": 0.6,
    }
    assert [stage.model_dump() for stage in stage_yield] == [
        {
            "stage": "scenario-generation",
            "input_count": 10,
            "forwarded_count": 8,
            "rejected_count": 2,
            "yield_rate": 0.8,
        },
        {
            "stage": "task-generation",
            "input_count": 8,
            "forwarded_count": 6,
            "rejected_count": 2,
            "yield_rate": 0.75,
        },
    ]


def test_build_duration_metrics_classifies_stages_from_resume_boundary() -> None:
    metadata = _workflow_metadata(
        _completed_stage(0, "scenario-generation", 1.25),
        _completed_stage(1, "task-generation", 2.5, empty=True),
        _skipped_stage(2, "verifier"),
    )

    overall_duration, stage_duration = build_duration_metrics(
        metadata,
        resume_stage="task-generation",
    )

    assert overall_duration.model_dump() == {
        "active_sec": 2.5,
        "reused_sec": 1.25,
        "total_sec": 3.75,
    }
    assert [metric.model_dump() for metric in stage_duration] == [
        {
            "stage": "scenario-generation",
            "duration_sec": 1.25,
            "execution": "reused",
        },
        {
            "stage": "task-generation",
            "duration_sec": 2.5,
            "execution": "active",
        },
        {"stage": "verifier", "duration_sec": 0.0, "execution": "skipped"},
    ]


def test_build_duration_metrics_classifies_fresh_stages_as_active() -> None:
    metadata = _workflow_metadata(
        _completed_stage(0, "scenario-generation", 1.25),
        _completed_stage(1, "task-generation", 2.5),
    )

    overall_duration, stage_duration = build_duration_metrics(
        metadata, resume_stage=None
    )

    assert overall_duration.model_dump() == {
        "active_sec": 3.75,
        "reused_sec": 0.0,
        "total_sec": 3.75,
    }
    assert [metric.execution for metric in stage_duration] == ["active", "active"]


def test_build_duration_metrics_rejects_unknown_resume_stage() -> None:
    metadata = _workflow_metadata(_completed_stage(0, "scenario-generation", 1.25))

    with pytest.raises(ValueError, match="absent from workflow metadata"):
        build_duration_metrics(metadata, resume_stage="task-generation")


def test_build_duration_metrics_rejects_incomplete_stage() -> None:
    metadata = _workflow_metadata(_running_stage(0, "scenario-generation"))

    with pytest.raises(ValueError, match="is not complete"):
        build_duration_metrics(metadata, resume_stage=None)


def test_build_quality_metrics_uses_stage_and_criterion_names(tmp_path) -> None:
    filter_path = tmp_path / "stage-0-task-generation" / "filter"
    filter_path.mkdir(parents=True)
    summary = FilterSummary(
        stage_name="task-generation",
        accepted_count=3,
        rejected_count=4,
        criteria=(
            FilterCriterionSummary(
                name="blueprint_alignment",
                path="task_semantic_quality.blueprint_alignment.score",
                min_score=0.7,
                passed_count=5,
                failed_count=2,
                invalid_count=0,
                average_score=0.76,
            ),
            FilterCriterionSummary(
                name="scope_and_authorization",
                path="task_semantic_quality.scope_and_authorization.score",
                min_score=0.7,
                passed_count=4,
                failed_count=2,
                invalid_count=1,
                average_score=0.65,
            ),
        ),
        reason_counts={"blueprint_alignment": 2, "scope_and_authorization": 3},
    )
    (filter_path / "summary.json").write_text(
        summary.model_dump_json(),
        encoding="utf-8",
    )

    class Results:
        def items(self):
            return {"task-generation": _StageResult(7)}.items()

        def get_stage_output_path(self, _stage_name: str):
            return filter_path / "accepted.parquet"

    metrics = build_quality_metrics(cast(CompositeWorkflowResults, Results()))

    assert metrics.model_dump(mode="json") == {
        "gates": [
            {
                "gate": "task-generation",
                "evaluated_count": 7,
                "accepted_count": 3,
                "rejected_count": 4,
                "criteria": [
                    {
                        "criterion": "blueprint_alignment",
                        "evaluated_count": 7,
                        "passed_count": 5,
                        "failed_count": 2,
                        "invalid_count": 0,
                        "average_score": 0.76,
                    },
                    {
                        "criterion": "scope_and_authorization",
                        "evaluated_count": 7,
                        "passed_count": 4,
                        "failed_count": 2,
                        "invalid_count": 1,
                        "average_score": 0.65,
                    },
                ],
            }
        ]
    }


@pytest.mark.parametrize(
    "model",
    [QualityMetrics, QualityGateMetric, QualityCriterionMetric],
)
def test_quality_metric_models_describe_every_field(model) -> None:
    properties = model.model_json_schema(mode="serialization")["properties"]

    assert all("description" in field for field in properties.values())


def test_quality_metric_models_require_unique_names() -> None:
    criterion = QualityCriterionMetric(
        criterion="coherence",
        passed_count=1,
        failed_count=0,
        invalid_count=0,
        average_score=1.0,
    )
    with pytest.raises(ValidationError, match="criterion names must be unique"):
        QualityGateMetric(
            gate="task_quality",
            accepted_count=1,
            rejected_count=0,
            criteria=(criterion, criterion),
        )

    gate = QualityGateMetric(
        gate="task_quality",
        accepted_count=1,
        rejected_count=0,
        criteria=(criterion,),
    )
    with pytest.raises(ValidationError, match="gate names must be unique"):
        QualityMetrics(gates=(gate, gate))


def test_generation_metrics_requires_yield_stages() -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        GenerationMetrics(
            workflow_name="example",
            yield_metrics=YieldMetrics(
                overall=YieldMetric(
                    input_count=0,
                    forwarded_count=0,
                    rejected_count=0,
                ),
                stages=(),
            ),
            duration_metrics=DurationMetrics(
                overall=DurationMetric(active_sec=0, reused_sec=0),
                stages=(),
            ),
            quality_metrics=QualityMetrics(),
        )
