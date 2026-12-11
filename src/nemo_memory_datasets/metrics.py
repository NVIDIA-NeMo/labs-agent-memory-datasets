# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset generation metrics."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Self, TypeAlias

from data_designer.interface import (
    CompletedWorkflowStageMetadata,
    CompositeWorkflowResults,
    SkippedStageResult,
    SkippedWorkflowStageMetadata,
    WorkflowMetadata,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    computed_field,
    model_validator,
)
import pyarrow.compute as pc
import pyarrow.dataset as ds

from nemo_memory_datasets.generators.filtering import (
    CriterionMetrics,
    FilterSummary,
    GateMetrics,
    SUMMARY_FILE_NAME,
)


class YieldMetric(BaseModel):
    """End-to-end record flow through the reported workflow."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    input_count: NonNegativeInt
    forwarded_count: NonNegativeInt
    rejected_count: NonNegativeInt

    @computed_field
    @property
    def yield_rate(self) -> float | None:
        """Return the fraction of input records forwarded by the stage."""
        return self.forwarded_count / self.input_count if self.input_count else None


class StageYieldMetric(YieldMetric):
    """Record flow through one workflow stage."""

    stage: str


class YieldMetrics(BaseModel):
    """Overall and per-stage record flow metrics."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    overall: YieldMetric
    stages: tuple[StageYieldMetric, ...] = Field(min_length=1)


StageExecution: TypeAlias = Literal["active", "reused", "skipped"]


class DurationMetric(BaseModel):
    """Aggregate active, reused, and total workflow duration."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    active_sec: NonNegativeFloat
    reused_sec: NonNegativeFloat

    @computed_field
    @property
    def total_sec(self) -> float:
        """Return the total active and reused duration."""
        return self.active_sec + self.reused_sec


class StageDurationMetric(BaseModel):
    """Recorded duration and execution classification for one workflow stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    duration_sec: NonNegativeFloat
    execution: StageExecution


class QualityCriterionMetric(CriterionMetrics):
    """Aggregate results for one quality-gate criterion."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    criterion: str = Field(
        min_length=1,
        description="Stable name of the evaluated criterion.",
    )

    @computed_field(description="Number of rows evaluated against this criterion.")
    @property
    def evaluated_count(self) -> int:
        """Return the total number of evaluated rows."""
        return super().evaluated_count


class QualityGateMetric(GateMetrics):
    """Aggregate results for one quality gate and its criteria."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    gate: str = Field(min_length=1, description="Stable name of the quality gate.")
    criteria: tuple[QualityCriterionMetric, ...] = Field(
        min_length=1, description="Aggregate results for each gate criterion."
    )

    @classmethod
    def from_summary(cls, summary: FilterSummary) -> Self:
        """Build one quality gate from a persisted filter summary."""
        return cls(
            gate=summary.stage_name,
            accepted_count=summary.accepted_count,
            rejected_count=summary.rejected_count,
            criteria=tuple(
                QualityCriterionMetric.model_validate(
                    criterion_summary.model_dump()
                    | {"criterion": criterion_summary.name}
                )
                for criterion_summary in summary.criteria
            ),
        )

    @model_validator(mode="after")
    def validate_unique_criteria(self) -> Self:
        """Require unique criterion names within the quality gate."""
        names = tuple(criterion.criterion for criterion in self.criteria)
        if len(names) != len(set(names)):
            raise ValueError(
                f"Quality criterion names must be unique in gate {self.gate!r}."
            )
        return self


class QualityMetrics(BaseModel):
    """Quality metrics grouped by gate."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    gates: tuple[QualityGateMetric, ...] = Field(
        default=(),
        description="Aggregate results for each quality gate.",
    )

    @classmethod
    def from_summaries(cls, summaries: Iterable[FilterSummary]) -> Self:
        """Build quality metrics from persisted filter summaries."""
        return cls(
            gates=tuple(
                QualityGateMetric.from_summary(summary) for summary in summaries
            )
        )

    @model_validator(mode="after")
    def validate_unique_gates(self) -> Self:
        """Require unique quality gate names."""
        names = tuple(gate.gate for gate in self.gates)
        if len(names) != len(set(names)):
            raise ValueError("Quality gate names must be unique.")
        return self


class DurationMetrics(BaseModel):
    """Overall and per-stage workflow duration metrics."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    overall: DurationMetric
    stages: tuple[StageDurationMetric, ...]


class ColumnAttemptMetric(BaseModel):
    """Attempts recorded for a generation column in its first stage snapshot."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    stage: str
    column: str
    row_count: NonNegativeInt
    total_attempts: NonNegativeInt

    @computed_field
    @property
    def average_attempts(self) -> float | None:
        """Average attempts per persisted row."""
        return self.total_attempts / self.row_count if self.row_count else None


class AttemptMetrics(BaseModel):
    """Per-column attempts, including persisted candidates later rejected."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    columns: tuple[ColumnAttemptMetric, ...] = ()


class GenerationMetrics(BaseModel):
    """Machine-readable metrics for one packaged generation run."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    workflow_name: str
    yield_metrics: YieldMetrics
    duration_metrics: DurationMetrics
    quality_metrics: QualityMetrics
    attempt_metrics: AttemptMetrics = Field(default_factory=AttemptMetrics)

    @classmethod
    def load(cls, path: Path) -> GenerationMetrics:
        """Load and validate a metrics file."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def build_wandb_summary(self) -> dict[str, int | float | str | None]:
        """Flatten generation metrics into stable W&B summary keys."""
        overall = self.yield_metrics.overall
        summary: dict[str, int | float | str | None] = {
            "generation/yield/overall/input_count": overall.input_count,
            "generation/yield/overall/forwarded_count": overall.forwarded_count,
            "generation/yield/overall/rejected_count": overall.rejected_count,
            "generation/yield/overall/rate": overall.yield_rate,
        }
        for stage in self.yield_metrics.stages:
            prefix = f"generation/yield/stages/{stage.stage}"
            summary.update(
                {
                    f"{prefix}/input_count": stage.input_count,
                    f"{prefix}/forwarded_count": stage.forwarded_count,
                    f"{prefix}/rejected_count": stage.rejected_count,
                    f"{prefix}/yield_rate": stage.yield_rate,
                }
            )
        duration_overall = self.duration_metrics.overall
        summary.update(
            {
                "generation/duration/active_sec": duration_overall.active_sec,
                "generation/duration/reused_sec": duration_overall.reused_sec,
                "generation/duration/total_sec": duration_overall.total_sec,
            }
        )
        for stage in self.duration_metrics.stages:
            prefix = f"generation/duration/stages/{stage.stage}"
            summary[f"{prefix}/duration_sec"] = stage.duration_sec
            summary[f"{prefix}/execution"] = stage.execution
        for column in self.attempt_metrics.columns:
            prefix = f"generation/attempts/columns/{column.column}"
            summary.update(
                {
                    f"{prefix}/row_count": column.row_count,
                    f"{prefix}/total_attempts": column.total_attempts,
                    f"{prefix}/average_attempts": column.average_attempts,
                }
            )
        for gate in self.quality_metrics.gates:
            gate_prefix = f"generation/quality/gates/{gate.gate}"
            summary.update(
                {
                    f"{gate_prefix}/evaluated_count": gate.evaluated_count,
                    f"{gate_prefix}/accepted_count": gate.accepted_count,
                    f"{gate_prefix}/rejected_count": gate.rejected_count,
                }
            )
            for criterion in gate.criteria:
                criterion_prefix = f"{gate_prefix}/criteria/{criterion.criterion}"
                summary.update(
                    {
                        f"{criterion_prefix}/evaluated_count": (
                            criterion.evaluated_count
                        ),
                        f"{criterion_prefix}/passed_count": criterion.passed_count,
                        f"{criterion_prefix}/failed_count": criterion.failed_count,
                        f"{criterion_prefix}/invalid_count": criterion.invalid_count,
                        f"{criterion_prefix}/average_score": criterion.average_score,
                    }
                )
        return summary


def build_yield_metrics(
    results: CompositeWorkflowResults,
) -> tuple[YieldMetric, tuple[StageYieldMetric, ...]]:
    """Build overall and per-stage yield from workflow results."""
    stages = []
    for stage_name, result in results.items():
        if isinstance(result, SkippedStageResult):
            input_rows = forwarded_rows = 0
        else:
            input_rows = result.count_records()
            forwarded_rows = results.count_stage_output_records(stage_name)
        stages.append(
            StageYieldMetric(
                stage=stage_name,
                input_count=input_rows,
                forwarded_count=forwarded_rows,
                rejected_count=input_rows - forwarded_rows,
            )
        )

    stage_yield = tuple(stages)
    overall_input = stage_yield[0].input_count if stage_yield else 0
    overall_forwarded = stage_yield[-1].forwarded_count if stage_yield else 0
    overall_yield = YieldMetric(
        input_count=overall_input,
        forwarded_count=overall_forwarded,
        rejected_count=overall_input - overall_forwarded,
    )
    return overall_yield, stage_yield


def build_duration_metrics(
    metadata: WorkflowMetadata,
    *,
    resume_stage: str | None,
) -> tuple[DurationMetric, tuple[StageDurationMetric, ...]]:
    """Build overall and stage durations using the requested resume boundary."""
    resume_started = resume_stage is None
    stages = []
    for stage in metadata.stages:
        if stage.name == resume_stage:
            resume_started = True
        if isinstance(stage, SkippedWorkflowStageMetadata):
            duration_sec = 0.0
            execution: StageExecution = "skipped"
        elif isinstance(stage, CompletedWorkflowStageMetadata):
            duration_sec = stage.duration_sec
            execution = "active" if resume_started else "reused"
        else:
            raise ValueError(
                f"Workflow stage {stage.name!r} is not complete: {stage.status!r}."
            )
        stages.append(
            StageDurationMetric(
                stage=stage.name,
                duration_sec=duration_sec,
                execution=execution,
            )
        )
    if not resume_started:
        raise ValueError(
            f"Resume stage {resume_stage!r} is absent from workflow metadata."
        )
    stage_metrics = tuple(stages)
    overall = DurationMetric(
        active_sec=sum(
            stage.duration_sec for stage in stage_metrics if stage.execution == "active"
        ),
        reused_sec=sum(
            stage.duration_sec for stage in stage_metrics if stage.execution == "reused"
        ),
    )
    return overall, stage_metrics


def build_quality_metrics(
    results: CompositeWorkflowResults,
) -> QualityMetrics:
    """Build quality-gate metrics from persisted stage-filter summaries."""
    summaries = []
    for stage_name, result in results.items():
        if isinstance(result, SkippedStageResult):
            continue
        output_path = results.get_stage_output_path(stage_name)
        summary_path = output_path.parent / SUMMARY_FILE_NAME
        if not summary_path.is_file():
            continue

        summary = FilterSummary.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )
        if summary.stage_name != stage_name:
            raise ValueError(
                "Filter summary stage does not match workflow results: "
                f"{summary.stage_name!r} != {stage_name!r}."
            )
        summaries.append(summary)
    return QualityMetrics.from_summaries(summaries)


def build_attempt_metrics(results: CompositeWorkflowResults) -> AttemptMetrics:
    """Read each attempt column once, before later stages filter or repeat it."""
    seen: set[str] = set()
    metrics = []
    for stage_name, result in results.items():
        if isinstance(result, SkippedStageResult):
            continue
        dataset = ds.dataset(
            result.artifact_storage.final_dataset_path, format="parquet"
        )
        columns = [
            name
            for name in dataset.schema.names
            if name.endswith("__attempts") and name not in seen
        ]
        if not columns:
            continue
        table = dataset.to_table(columns=columns)
        for name in columns:
            attempts = table[name]
            metrics.append(
                ColumnAttemptMetric(
                    stage=stage_name,
                    column=name.removesuffix("__attempts"),
                    row_count=table.num_rows,
                    total_attempts=pc.sum(attempts, min_count=0).as_py(),
                )
            )
        seen.update(columns)
    return AttemptMetrics(columns=tuple(metrics))
