# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage-boundary candidate filtering for generation workflows."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_encoding import (
    encode_storage_table,
    read_dataframe_storage_plan,
)
from data_designer.interface.errors import DataDesignerWorkflowError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    computed_field,
)

from nemo_memory_datasets.generators.stages.base import StageFilterCriterion

FINAL_DATASET_FOLDER_NAME = "parquet-files"
FILTER_FOLDER_NAME = "filter"
ACCEPTED_FILE_NAME = "accepted.parquet"
REJECTED_FILE_NAME = "rejected.parquet"
SUMMARY_FILE_NAME = "summary.json"

CANDIDATE_REJECTION_STAGE_COLUMN = "candidate_rejection_stage"
CANDIDATE_REJECTION_REASON_COLUMN = "candidate_rejection_reason"
CANDIDATE_REJECTION_DETAIL_COLUMN = "candidate_rejection_detail"
CANDIDATE_REJECTION_CRITERIA_COLUMN = "candidate_rejection_criteria"
REJECTION_WARNING_FRACTION = 0.5

logger = logging.getLogger(__name__)


class CriterionEvaluation(BaseModel):
    """Serializable result of applying one filter criterion to one candidate row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(description="Stable criterion identity.")
    column: str = Field(description="Dot-delimited path of the evaluated score.")
    score: FiniteFloat | None = Field(
        description="Resolved score, or null when the score is invalid."
    )
    min_score: FiniteFloat = Field(
        description="Inclusive score threshold configured for the criterion."
    )
    error: str | None = Field(
        default=None,
        description="Score validation error, present only for an invalid score.",
    )
    explanation: str | None = Field(
        default=None,
        description="Row-specific explanation, when configured and available.",
    )

    @property
    def rejected(self) -> bool:
        """Return whether this criterion rejects the candidate row."""
        return self.score is None or self.score < self.min_score


class CriterionMetrics(BaseModel):
    """Aggregate outcomes for one evaluated criterion."""

    model_config = ConfigDict(frozen=True)

    passed_count: NonNegativeInt = Field(
        description="Number of rows with a valid score at or above the threshold."
    )
    failed_count: NonNegativeInt = Field(
        description="Number of rows with a valid score below the threshold."
    )
    invalid_count: NonNegativeInt = Field(
        description="Number of rows whose score could not be evaluated."
    )
    average_score: FiniteFloat | None = Field(
        description="Mean of valid scores, or null when no valid score exists."
    )

    @property
    def evaluated_count(self) -> int:
        """Return the number of rows evaluated against this criterion."""
        return self.passed_count + self.failed_count + self.invalid_count


class GateMetrics(BaseModel):
    """Aggregate outcomes for one evaluated quality gate."""

    model_config = ConfigDict(frozen=True)

    accepted_count: NonNegativeInt = Field(
        description="Number of rows accepted by every gate criterion.",
    )
    rejected_count: NonNegativeInt = Field(
        description="Number of rows rejected by at least one gate criterion.",
    )

    @computed_field(description="Number of rows evaluated by this gate.")
    @property
    def evaluated_count(self) -> int:
        """Return the number of rows evaluated by this gate."""
        return self.accepted_count + self.rejected_count


class FilterCriterionSummary(StageFilterCriterion, CriterionMetrics):
    """Configuration and results for one stage-filter criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FilterSummary(GateMetrics):
    """Persisted results for one stage filter."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    stage_name: str = Field(
        min_length=1,
        description="Workflow stage that applied the filter.",
    )
    criteria: tuple[FilterCriterionSummary, ...] = Field(
        min_length=1,
        description="Configuration and aggregate results for each criterion.",
    )
    reason_counts: dict[str, NonNegativeInt] = Field(
        description="Number of failures for each criterion name."
    )

    @computed_field
    @property
    def rejected_fraction(self) -> float:
        """Return the fraction of input rows rejected by the filter."""
        return (
            self.rejected_count / self.evaluated_count if self.evaluated_count else 0.0
        )


def make_stage_filter_callback(
    *,
    stage_name: str,
    criteria: tuple[StageFilterCriterion, ...],
):
    """Return a Data Designer ``on_success`` callback for stage filtering."""

    def _callback(stage_dataset_path: Path) -> Path:
        return apply_stage_filter(
            stage_dataset_path=stage_dataset_path,
            stage_name=stage_name,
            criteria=criteria,
        )

    return _callback


def filter_criteria_version(
    criteria: tuple[StageFilterCriterion, ...],
) -> str:
    """Return a stable version string for workflow fingerprinting."""
    payload = [criterion.model_dump(mode="json") for criterion in criteria]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def apply_stage_filter(
    *,
    stage_dataset_path: Path,
    stage_name: str,
    criteria: tuple[StageFilterCriterion, ...],
) -> Path:
    """Filter a stage output, persist audit artifacts, and return accepted rows."""
    if not criteria:
        raise ValueError("Stage filtering requires at least one criterion.")

    final_dataset_path = stage_dataset_path / FINAL_DATASET_FOLDER_NAME
    df = read_parquet_dataset(final_dataset_path)
    storage_plan = read_dataframe_storage_plan(df)
    _validate_criterion_columns(df, stage_name=stage_name, criteria=criteria)

    row_evaluations = [
        _evaluate_row(row, stage_name=stage_name, criteria=criteria)
        for row in df.to_dict(orient="records")
    ]
    rejections_by_row = [
        tuple(evaluation for evaluation in row if evaluation.rejected)
        for row in row_evaluations
    ]
    rejected_mask = [bool(rejections) for rejections in rejections_by_row]
    accepted_df = df.loc[[not rejected for rejected in rejected_mask]].copy()
    rejected_df = df.loc[rejected_mask].copy()

    rejected_df = _add_rejection_metadata(
        rejected_df,
        stage_name=stage_name,
        row_evaluations=[rejections for rejections in rejections_by_row if rejections],
    )

    filter_path = stage_dataset_path / FILTER_FOLDER_NAME
    filter_path.mkdir(parents=True, exist_ok=True)
    accepted_path = filter_path / ACCEPTED_FILE_NAME
    rejected_path = filter_path / REJECTED_FILE_NAME
    summary_path = filter_path / SUMMARY_FILE_NAME

    # Retain DD's encoding contract for downstream stages and standalone readers.
    for frame, path in ((accepted_df, accepted_path), (rejected_df, rejected_path)):
        table = encode_storage_table(frame, storage_plan)
        # Pandas cannot reload nested Arrow extension dtype names from its own
        # metadata. The Arrow schema and DD contract fully describe these rows.
        metadata = {
            key: value
            for key, value in (table.schema.metadata or {}).items()
            if key != b"pandas"
        }
        pq.write_table(table.replace_schema_metadata(metadata), path)
    summary = _build_summary(
        stage_name=stage_name,
        criteria=criteria,
        row_evaluations=row_evaluations,
    )
    summary_path.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _log_summary(summary)
    return accepted_path


def _validate_criterion_columns(
    df: pd.DataFrame,
    *,
    stage_name: str,
    criteria: tuple[StageFilterCriterion, ...],
) -> None:
    referenced_paths = (
        referenced_path
        for criterion in criteria
        for referenced_path in (
            criterion.path,
            criterion.explanation_path,
        )
        if referenced_path is not None
    )
    referenced_columns = {
        referenced_path.partition(".")[0] for referenced_path in referenced_paths
    }
    missing_columns = sorted(referenced_columns - set(df.columns))
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise DataDesignerWorkflowError(
            f"Stage {stage_name!r} filter criteria reference missing column(s): {missing}"
        )


def _evaluate_row(
    row: dict[str, Any],
    *,
    stage_name: str,
    criteria: tuple[StageFilterCriterion, ...],
) -> tuple[CriterionEvaluation, ...]:
    """Evaluate one row and preserve the configured criterion order."""
    evaluations: list[CriterionEvaluation] = []
    for criterion in criteria:
        path = criterion.path
        try:
            value = _resolve_path(
                row,
                criterion.path,
                stage_name=stage_name,
            )
            score = _coerce_score(
                value,
                stage_name=stage_name,
                path=path,
            )
        except DataDesignerWorkflowError as exc:
            evaluations.append(
                CriterionEvaluation(
                    name=criterion.name,
                    column=path,
                    score=None,
                    min_score=criterion.min_score,
                    error=str(exc),
                )
            )
            continue

        rejected = score < criterion.min_score
        evaluations.append(
            CriterionEvaluation(
                name=criterion.name,
                column=path,
                score=score,
                min_score=criterion.min_score,
                explanation=(
                    _optional_row_text(row, criterion.explanation_path)
                    if rejected
                    else None
                ),
            )
        )
    return tuple(evaluations)


def _optional_row_text(row: dict[str, Any], path: str | None) -> str | None:
    if path is None:
        return None
    try:
        value = _resolve_path(row, path)
    except DataDesignerWorkflowError:
        return None
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        return None
    return str(value).strip() or None


def _resolve_path(
    row: Mapping[str, Any],
    path: str,
    *,
    stage_name: str | None = None,
) -> Any:
    value: Any = row
    stage = f"Stage {stage_name!r} " if stage_name is not None else ""
    for segment in path.split("."):
        if not isinstance(value, Mapping):
            raise DataDesignerWorkflowError(
                f"{stage}filter criterion path {path!r} traverses a non-mapping value."
            )
        if segment not in value:
            raise DataDesignerWorkflowError(
                f"{stage}filter criterion path {path!r} is missing."
            )
        value = value[segment]
    return value


def _coerce_score(value: Any, *, stage_name: str, path: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0

    if not pd.api.types.is_scalar(value):
        raise DataDesignerWorkflowError(
            f"Stage {stage_name!r} filter criterion path {path!r} "
            f"contains non-scalar score value {value!r}."
        )
    if pd.isna(value):
        raise DataDesignerWorkflowError(
            f"Stage {stage_name!r} filter criterion path {path!r} "
            "contains a missing score value."
        )

    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise DataDesignerWorkflowError(
            f"Stage {stage_name!r} filter criterion path {path!r} "
            f"contains non-scalar score value {value!r}."
        ) from exc

    if not math.isfinite(score):
        raise DataDesignerWorkflowError(
            f"Stage {stage_name!r} filter criterion path {path!r} "
            f"contains non-finite score value {value!r}."
        )
    return score


def _add_rejection_metadata(
    rejected_df: pd.DataFrame,
    *,
    stage_name: str,
    row_evaluations: list[tuple[CriterionEvaluation, ...]],
) -> pd.DataFrame:
    if rejected_df.empty:
        rejected_df = rejected_df.copy()
        rejected_df[CANDIDATE_REJECTION_STAGE_COLUMN] = pd.Series(dtype="object")
        rejected_df[CANDIDATE_REJECTION_REASON_COLUMN] = pd.Series(dtype="object")
        rejected_df[CANDIDATE_REJECTION_DETAIL_COLUMN] = pd.Series(dtype="object")
        rejected_df[CANDIDATE_REJECTION_CRITERIA_COLUMN] = pd.Series(dtype="object")
        return rejected_df

    reasons = [
        ";".join(evaluation.name for evaluation in evaluations)
        for evaluations in row_evaluations
    ]
    details = [
        "; ".join(
            explanation
            for evaluation in evaluations
            if (explanation := _evaluation_explanation(evaluation)) is not None
        )
        or None
        for evaluations in row_evaluations
    ]

    rejected_df = rejected_df.copy()
    rejected_df[CANDIDATE_REJECTION_STAGE_COLUMN] = stage_name
    rejected_df[CANDIDATE_REJECTION_REASON_COLUMN] = reasons
    rejected_df[CANDIDATE_REJECTION_DETAIL_COLUMN] = details
    rejected_df[CANDIDATE_REJECTION_CRITERIA_COLUMN] = [
        json.dumps(
            [
                evaluation.model_dump(mode="json", exclude_defaults=True)
                for evaluation in evaluations
            ],
            sort_keys=True,
        )
        for evaluations in row_evaluations
    ]
    return rejected_df


def _evaluation_explanation(evaluation: CriterionEvaluation) -> str | None:
    if evaluation.error is not None:
        return evaluation.error
    return evaluation.explanation


def _build_summary(
    *,
    stage_name: str,
    criteria: tuple[StageFilterCriterion, ...],
    row_evaluations: list[tuple[CriterionEvaluation, ...]],
) -> FilterSummary:
    reason_counts: Counter[str] = Counter(
        evaluation.name
        for evaluations in row_evaluations
        for evaluation in evaluations
        if evaluation.rejected
    )

    evaluated_count = len(row_evaluations)
    rejected_count = sum(
        any(evaluation.rejected for evaluation in evaluations)
        for evaluations in row_evaluations
    )

    criterion_summaries = []
    for criterion_index, criterion in enumerate(criteria):
        evaluations = [row[criterion_index] for row in row_evaluations]
        valid_scores = [
            evaluation.score
            for evaluation in evaluations
            if evaluation.score is not None
        ]
        criterion_summaries.append(
            FilterCriterionSummary(
                **criterion.model_dump(),
                passed_count=sum(not evaluation.rejected for evaluation in evaluations),
                failed_count=sum(
                    evaluation.rejected and evaluation.score is not None
                    for evaluation in evaluations
                ),
                invalid_count=sum(
                    evaluation.score is None for evaluation in evaluations
                ),
                average_score=(
                    sum(valid_scores) / len(valid_scores) if valid_scores else None
                ),
            )
        )

    return FilterSummary(
        stage_name=stage_name,
        criteria=tuple(criterion_summaries),
        accepted_count=evaluated_count - rejected_count,
        rejected_count=rejected_count,
        reason_counts=dict(sorted(reason_counts.items())),
    )


def _log_summary(summary: FilterSummary) -> None:
    logger.info(
        "Stage %r rejected %s of %s candidate row(s).",
        summary.stage_name,
        summary.rejected_count,
        summary.evaluated_count,
    )
    if summary.evaluated_count and (
        summary.rejected_fraction >= REJECTION_WARNING_FRACTION
    ):
        logger.warning(
            "Stage %r rejected %.1f%% of candidate rows.",
            summary.stage_name,
            summary.rejected_fraction * 100,
        )
