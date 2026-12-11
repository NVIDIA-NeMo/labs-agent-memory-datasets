# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attempt metrics from persisted generation stages."""

from pathlib import Path

import data_designer.config as dd
from data_designer.interface import (
    CompositeWorkflow,
    DataDesigner,
    WorkflowMetadata,
)
import pandas as pd

from nemo_memory_datasets.generators.run_artifacts import write_metrics
from nemo_memory_datasets.generators.stages.base import Stage, StageFilterCriterion
from nemo_memory_datasets.generators.workflow import _filter_kwargs
from nemo_memory_datasets.metrics import GenerationMetrics


def test_attempt_metrics_include_rejected_candidates_once(tmp_path):
    seed = tmp_path / "seed.parquet"
    pd.DataFrame(
        {
            "scenario_description__attempts": [1, 5, 2, 1],
            "score": [1, 0, 1, 1],
        }
    ).to_parquet(seed, index=False)
    workflow = _build_attempt_workflow(tmp_path, seed)

    results = workflow.run()
    path = write_metrics(
        results=results,
        path=tmp_path / "attempt-counts" / "metrics.json",
        workflow_metadata=WorkflowMetadata.model_validate_json(
            (tmp_path / "attempt-counts" / "workflow-metadata.json").read_text()
        ),
        resume_stage="task",
    )
    metrics = GenerationMetrics.load(path)

    columns = {metric.column: metric for metric in metrics.attempt_metrics.columns}
    assert len(columns) == len(metrics.attempt_metrics.columns) == 2
    assert columns["scenario_description"].model_dump() == {
        "stage": "scenario",
        "column": "scenario_description",
        "row_count": 4,
        "total_attempts": 9,
        "average_attempts": 9 / 4,
    }
    assert columns["dataset_task"].model_dump() == {
        "stage": "task",
        "column": "dataset_task",
        "row_count": 3,
        "total_attempts": 6,
        "average_attempts": 2.0,
    }

    summary = metrics.build_wandb_summary()
    prefix = "generation/attempts/columns/scenario_description"
    assert summary[f"{prefix}/average_attempts"] == 9 / 4
    assert summary[f"{prefix}/total_attempts"] == 9
    assert summary[f"{prefix}/row_count"] == 4


def _build_attempt_workflow(artifact_path: Path, seed_path: Path) -> CompositeWorkflow:
    scenario = dd.DataDesignerConfigBuilder().with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed_path))
    )
    scenario.add_column(
        dd.ExpressionColumnConfig(
            name="scenario_description", expr="A scenario", dtype="str"
        )
    )
    task = dd.DataDesignerConfigBuilder()
    task.add_column(
        dd.ExpressionColumnConfig(name="dataset_task__attempts", expr="2", dtype="int")
    )
    workflow = DataDesigner(
        artifact_path=artifact_path,
        model_providers=[
            dd.ModelProvider(
                name="noop", endpoint="http://localhost", provider_type="openai"
            )
        ],
        mcp_providers=[],
    ).compose_workflow(name="attempt-counts")
    stage = Stage(
        name="scenario",
        builder=scenario,
        filter_criteria=(StageFilterCriterion(name="score", min_score=0.5),),
    )
    workflow.add_stage(
        stage.name, stage.builder, num_records=4, **_filter_kwargs(stage)
    )
    workflow.add_stage("task", task)
    return workflow
