# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a saved generation metrics report to Weights & Biases."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from nemo_memory_datasets.dataset_lineage import log_generated_dataset_artifact
from nemo_memory_datasets.metrics import GenerationMetrics

if TYPE_CHECKING:
    from nemo_memory_datasets.config import GenerationConfig
    from nemo_memory_datasets.generators.run_artifacts import DatasetFormat
    from nemo_memory_datasets.model_setup import ModelSetup

WANDB_MISSING_MESSAGE = (
    "W&B logging requires the optional wandb dependency. Install it with "
    "`uv pip install 'nemo-memory-datasets[wandb]'` or omit --wandb."
)


def require_wandb(enabled: bool) -> bool:
    """Typer callback that rejects --wandb before work starts if the SDK is absent."""
    if enabled and importlib.util.find_spec("wandb") is None:
        raise typer.BadParameter(WANDB_MISSING_MESSAGE)
    return enabled


def _build_wandb_config(
    config: GenerationConfig,
    *,
    workflow_name: str,
    output_format: DatasetFormat,
) -> dict[str, Any]:
    """Select generation metadata that is useful and safe to store in W&B."""
    judge_setup = config.judge_setup

    def model_setup(setup: ModelSetup) -> dict[str, Any]:
        return {
            "provider": setup.provider.model_dump(
                mode="json", include={"name", "endpoint", "provider_type"}
            ),
            "model": setup.model.model_dump(mode="json"),
        }

    return {
        "domain": config.domain.name,
        "workflow_name": workflow_name,
        "requested_records": config.num_records,
        "output_format": output_format.value,
        "final_stage": config.final_stage,
        "resume_stage": config.resume_stage,
        "overwrite": config.overwrite,
        "include_trace": config.include_trace,
        "generation_model_alias": config.model_setup.model.alias,
        "generation_model": config.model_setup.model.model,
        "judge_model_alias": judge_setup.model.alias,
        "judge_model": judge_setup.model.model,
        "generation_model_setup": model_setup(config.model_setup),
        "judge_model_setup": model_setup(judge_setup),
    }


def publish_generation_metrics(
    metrics_path: Path,
    *,
    entity: str | None,
    project: str | None,
    run_name: str,
    config: GenerationConfig,
    output_format: DatasetFormat,
    tags: list[str] | None = None,
    notes: str | None = None,
) -> str | None:
    """Publish one validated local metrics report and return the W&B URL."""
    import wandb

    metrics = GenerationMetrics.load(metrics_path)
    init_kwargs: dict[str, Any] = {
        "name": run_name,
        "job_type": "dataset-generation",
        "config": _build_wandb_config(
            config,
            workflow_name=run_name,
            output_format=output_format,
        ),
    }
    if entity is not None:
        init_kwargs["entity"] = entity
    if project is not None:
        init_kwargs["project"] = project
    if tags:
        init_kwargs["tags"] = tags
    if notes is not None:
        init_kwargs["notes"] = notes
    run = wandb.init(**init_kwargs)
    if run is None:
        raise RuntimeError("wandb.init() returned None")

    try:
        for key, value in metrics.build_wandb_summary().items():
            run.summary[key] = value

        stage_table = wandb.Table(
            columns=[
                "stage",
                "input_count",
                "forwarded_count",
                "rejected_count",
                "yield_rate",
            ]
        )
        for stage in metrics.yield_metrics.stages:
            stage_table.add_data(
                stage.stage,
                stage.input_count,
                stage.forwarded_count,
                stage.rejected_count,
                stage.yield_rate,
            )

        run.log({"generation/yield/stages": stage_table})

        artifact_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", run_name).strip("-.")
        artifact = wandb.Artifact(
            name=f"{artifact_name or 'generation'}-metrics",
            type="dataset-generation-metrics",
        )
        artifact.add_file(str(metrics_path), name="metrics.json")
        run.log_artifact(artifact)
        workflow = wandb.Artifact(
            name=f"{artifact_name or 'generation'}-workflow",
            type="dataset-generation-workflow",
        )
        workflow.add_file(
            str(metrics_path.parent / "workflow-metadata.json"),
            name="workflow-metadata.json",
        )
        run.log_artifact(workflow)
        log_generated_dataset_artifact(run, metrics_path.parent / "dataset")
    except Exception as exc:
        run.finish(exit_code=1)
        raise RuntimeError(
            f"Failed to publish generation metrics to W&B: {exc}"
        ) from exc

    url = getattr(run, "url", None)
    run.finish()
    return str(url) if url else None
