# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public Python API for explicit-domain dataset generation."""

from pathlib import Path
from typing import Protocol

from data_designer.interface import (
    CompositeWorkflow,
    CompositeWorkflowResults,
    DataDesigner,
    ResumeMode,
    WorkflowMetadata,
    WorkflowStageMetadata,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
)

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.generators.run_artifacts import (
    DATASET_FOLDER_NAME,
    DatasetFormat,
    METRICS_FILE_NAME,
    WORKFLOW_METADATA_FILE_NAME,
    package_run,
    prepare_run,
    remove_untracked_stage_artifacts,
    write_metrics,
)
from nemo_memory_datasets.generators.stages.verifier import VERIFIER_STAGE_NAME
from nemo_memory_datasets.generators.workflow import build_generation_workflow
from nemo_memory_datasets.model_setup import ModelSetup, load_model_setup
from nemo_memory_datasets.tool_servers import McpServerDefinition


_COMPLETED_WORKFLOW_STAGE_STATUSES = frozenset({"completed", "completed_empty"})


class GenerationResult(BaseModel):
    """Portable outputs and any retained final stage from one invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_path: Path
    run_path: Path
    metrics_path: Path
    num_records: int
    retained_final_stage: str | None = None


def generate_dataset(
    config: GenerationConfig,
    *,
    name: str | None = None,
    output_format: DatasetFormat | str = DatasetFormat.JSON,
) -> GenerationResult:
    """Generate a packaged JSON or Parquet dataset run."""
    dataset_format = DatasetFormat(output_format)
    run_name = name if name is not None else config.domain.name
    artifact_path = Path.cwd() / "artifacts"
    workflow = _create_workflow(config, name=run_name, artifact_path=artifact_path)
    return _generate_dataset(
        config,
        run_path=artifact_path / run_name,
        workflow=workflow,
        output_format=dataset_format,
    )


class _Workflow(Protocol):
    def run(
        self,
        *,
        resume: ResumeMode,
        targets: str,
        rerun_from: str | None,
    ) -> CompositeWorkflowResults: ...


def _create_workflow(
    config: GenerationConfig, *, name: str, artifact_path: Path
) -> CompositeWorkflow:
    """Construct the production workflow at the external execution boundary."""
    designer = DataDesigner(
        model_providers=config.model_providers, artifact_path=artifact_path
    )
    designer.set_run_config(config.run_config)
    return build_generation_workflow(designer, config=config, name=name)


def _generate_dataset(
    config: GenerationConfig,
    *,
    run_path: Path,
    workflow: _Workflow,
    output_format: DatasetFormat | str = DatasetFormat.JSON,
) -> GenerationResult:
    """Run a supplied workflow and preserve the local artifact contract."""
    dataset_format = DatasetFormat(output_format)
    if config.resume_stage is not None and not config.overwrite:
        _validate_resume_without_overwrite(run_path, config.resume_stage)
    start_fresh = config.overwrite and config.resume_stage is None
    if start_fresh:
        prepare_run(run_path)

    existing_final_stage = None
    if not config.overwrite and config.resume_stage is None:
        requested_final_stage = config.final_stage or _workflow_end_stage()
        existing_final_stage = _existing_final_stage_if_target_satisfied(
            run_path, requested_final_stage
        )

    if start_fresh:
        resume_mode = ResumeMode.NEVER
    elif existing_final_stage is not None:
        resume_mode = ResumeMode.ALWAYS
    else:
        resume_mode = ResumeMode.IF_POSSIBLE
    results = workflow.run(
        resume=resume_mode,
        targets=existing_final_stage or config.final_stage or _workflow_end_stage(),
        rerun_from=config.resume_stage,
    )
    if existing_final_stage is not None:
        return _retained_run_result(results, run_path, existing_final_stage)

    metrics_path = run_path / METRICS_FILE_NAME
    json_dataset = (
        results.load_dataset() if dataset_format is DatasetFormat.JSON else None
    )
    if dataset_format is DatasetFormat.JSON and json_dataset is None:
        raise ValueError("Generation did not return a dataset.")
    workflow_metadata = WorkflowMetadata.model_validate_json(
        (run_path / WORKFLOW_METADATA_FILE_NAME).read_text(encoding="utf-8")
    )
    metrics_path = write_metrics(
        results=results,
        path=metrics_path,
        workflow_metadata=workflow_metadata,
        resume_stage=config.resume_stage,
    )
    num_records = results.count_stage_output_records(results.final_stage_name)
    packaged_run = package_run(
        results,
        run_path=run_path,
        metrics_path=metrics_path,
        dataset_format=dataset_format,
        json_dataset=json_dataset,
    )
    if config.overwrite and config.resume_stage is not None:
        remove_untracked_stage_artifacts(run_path)
    return GenerationResult(
        dataset_path=packaged_run.dataset_path,
        run_path=packaged_run.run_path,
        metrics_path=metrics_path,
        num_records=num_records,
    )


def _existing_final_stage_if_target_satisfied(
    run_path: Path, requested_final_stage: str
) -> str | None:
    """Return the existing final stage when it already satisfies the request."""
    completed_stages = []
    for stage in _read_workflow_stages(run_path):
        if stage.status not in _COMPLETED_WORKFLOW_STAGE_STATUSES:
            break
        completed_stages.append(stage.name)
    if requested_final_stage not in completed_stages:
        return None
    return completed_stages[-1]


def _validate_resume_without_overwrite(run_path: Path, resume_stage: str) -> None:
    """Reject a no-overwrite resume that would replace an existing stage."""
    for stage in _read_workflow_stages(run_path):
        if stage.name == resume_stage:
            raise ValueError(
                f"resume_stage {resume_stage!r} requires overwrite=True because "
                "the existing run has already reached that stage."
            )


def _retained_run_result(
    results: CompositeWorkflowResults,
    run_path: Path,
    existing_final_stage: str,
) -> GenerationResult:
    """Return existing packaged artifacts after strict resume validation."""
    dataset_path = run_path / DATASET_FOLDER_NAME
    metrics_path = run_path / METRICS_FILE_NAME
    if not dataset_path.is_dir() or not metrics_path.is_file():
        raise ValueError(
            "Cannot preserve the completed run because its packaged dataset "
            "or metrics are missing. Pass overwrite=True to regenerate it."
        )
    return GenerationResult(
        dataset_path=dataset_path,
        run_path=run_path,
        metrics_path=metrics_path,
        num_records=results.count_stage_output_records(results.final_stage_name),
        retained_final_stage=existing_final_stage,
    )


def _workflow_end_stage() -> str:
    """Return the final stage used when no explicit target is supplied."""
    return VERIFIER_STAGE_NAME


def _read_workflow_stages(run_path: Path) -> list[WorkflowStageMetadata]:
    try:
        metadata = WorkflowMetadata.model_validate_json(
            (run_path / WORKFLOW_METADATA_FILE_NAME).read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        return []
    if metadata.name != run_path.name:
        return []
    return metadata.stages


__all__ = [
    "DatasetFormat",
    "DomainDefinition",
    "GenerationConfig",
    "GenerationResult",
    "ModelSetup",
    "McpServerDefinition",
    "generate_dataset",
    "load_model_setup",
]
