# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package Data Designer create-mode artifacts into a stable run layout."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from data_designer.interface import (
    CompositeWorkflowResults,
    WorkflowMetadata,
)
from pydantic import ValidationError

from nemo_memory_datasets.metrics import (
    DurationMetrics,
    GenerationMetrics,
    YieldMetrics,
    build_attempt_metrics,
    build_duration_metrics,
    build_quality_metrics,
    build_yield_metrics,
)

DATASET_FOLDER_NAME = "dataset"
DATASET_JSON_FILE_NAME = "output.json"
SNAPSHOTS_FOLDER_NAME = "snapshots"
WORKFLOW_METADATA_FILE_NAME = "workflow-metadata.json"
METRICS_FILE_NAME = "metrics.json"


class DatasetFormat(str, Enum):
    JSON = "json"
    PARQUET = "parquet"


@dataclass(frozen=True)
class PackagedRun:
    """Paths written for a packaged generation run."""

    run_path: Path
    dataset_path: Path


def write_metrics(
    *,
    results: CompositeWorkflowResults,
    path: Path,
    workflow_metadata: WorkflowMetadata,
    resume_stage: str | None,
) -> Path:
    """Write generation metrics from completed workflow artifacts."""
    overall_yield, stage_yield = build_yield_metrics(results)
    overall_duration, stage_duration = build_duration_metrics(
        workflow_metadata,
        resume_stage=resume_stage,
    )
    quality = build_quality_metrics(results)
    metrics = GenerationMetrics(
        workflow_name=results.name,
        yield_metrics=YieldMetrics(overall=overall_yield, stages=stage_yield),
        duration_metrics=DurationMetrics(
            overall=overall_duration,
            stages=stage_duration,
        ),
        quality_metrics=quality,
        attempt_metrics=build_attempt_metrics(results),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def prepare_run(run_path: Path) -> None:
    """Remove generated outputs from an earlier run with the same name."""
    if not run_path.exists():
        return

    for path in (
        run_path / DATASET_FOLDER_NAME,
        run_path / SNAPSHOTS_FOLDER_NAME,
        run_path / WORKFLOW_METADATA_FILE_NAME,
        run_path / METRICS_FILE_NAME,
        *run_path.glob("stage-*"),
    ):
        _remove_generated_path(path)


def remove_untracked_stage_artifacts(run_path: Path) -> None:
    """Remove stage directories omitted from current workflow metadata."""
    try:
        metadata = WorkflowMetadata.model_validate_json(
            (run_path / WORKFLOW_METADATA_FILE_NAME).read_text(encoding="utf-8")
        )
        tracked_stage_dirs = {stage.stage_dir for stage in metadata.stages}
    except (OSError, ValidationError) as exc:
        raise ValueError(
            "Cannot prune stages without valid workflow metadata."
        ) from exc

    for path in run_path.glob("stage-*"):
        if path.name not in tracked_stage_dirs:
            _remove_generated_path(path)


def package_run(
    results: CompositeWorkflowResults,
    *,
    run_path: Path,
    metrics_path: Path,
    dataset_format: DatasetFormat,
    json_dataset: Any | None = None,
) -> PackagedRun:
    """Expose the final dataset alongside Data Designer stage artifacts."""
    run_path = run_path.resolve()
    final_source = Path(
        results.get_stage_output_path(results.final_stage_name)
    ).resolve()
    _require_descendant(final_source, run_path)
    if not final_source.exists():
        raise ValueError(f"Final dataset path does not exist: {final_source}")

    metrics = GenerationMetrics.load(metrics_path)
    if metrics.workflow_name != results.name:
        raise ValueError(
            "Metrics workflow does not match generation results: "
            f"{metrics.workflow_name!r} != {results.name!r}."
        )
    final_metrics_stage = metrics.yield_metrics.stages[-1].stage
    if final_metrics_stage != results.final_stage_name:
        raise ValueError(
            "The final metrics stage does not match generation results: "
            f"{final_metrics_stage!r} != {results.final_stage_name!r}."
        )
    dataset_path = run_path / DATASET_FOLDER_NAME
    _remove_generated_path(dataset_path)

    if dataset_format is DatasetFormat.JSON:
        dataset = json_dataset if json_dataset is not None else results.load_dataset()
        if dataset is None:
            raise ValueError("Generation did not return a dataset.")
        dataset_path.mkdir(parents=True)
        dataset.to_json(dataset_path / DATASET_JSON_FILE_NAME, orient="records")
    else:
        _copy_dataset(final_source, dataset_path)

    return PackagedRun(
        run_path=run_path,
        dataset_path=dataset_path,
    )


def _remove_generated_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _require_descendant(path: Path, parent: Path) -> None:
    try:
        path.relative_to(parent)
    except ValueError as exc:
        raise ValueError(f"Artifact path {path} is outside run path {parent}.") from exc


def _copy_dataset(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, destination)
        return
    destination.mkdir(parents=True)
    shutil.copy2(source, destination / source.name)
