# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for create-mode run artifact packaging."""

import json
from pathlib import Path

from data_designer.interface import WorkflowMetadata
from data_designer.config.utils.io_helpers import read_parquet_dataset
import pandas as pd
import pytest

from nemo_memory_datasets.generators.run_artifacts import (
    DatasetFormat,
    package_run,
    remove_untracked_stage_artifacts,
)


class FakeResults:
    name = "example"
    final_stage_name = "task-generation"

    def __init__(self, outputs: dict[str, Path]) -> None:
        self.outputs = outputs

    def get_stage_output_path(self, stage_name: str) -> Path:
        return self.outputs[stage_name]

    def load_dataset(self):
        return read_parquet_dataset(self.outputs[self.final_stage_name])


def test_package_run_rejects_metrics_for_a_different_final_stage(tmp_path):
    run_path = tmp_path / "example"
    final_output = run_path / "stage-0-task-generation" / "parquet-files"
    final_output.mkdir(parents=True)
    metrics_path = run_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "workflow_name": FakeResults.name,
                "yield_metrics": {
                    "overall": {
                        "input_count": 1,
                        "forwarded_count": 1,
                        "rejected_count": 0,
                        "yield_rate": 1.0,
                    },
                    "stages": [
                        {
                            "stage": "scenario-generation",
                            "input_count": 1,
                            "forwarded_count": 1,
                            "rejected_count": 0,
                            "yield_rate": 1.0,
                        }
                    ],
                },
                "duration_metrics": {
                    "overall": {
                        "active_sec": 0,
                        "reused_sec": 0,
                        "total_sec": 0,
                    },
                    "stages": [],
                },
                "quality_metrics": {"gates": []},
            }
        ),
        encoding="utf-8",
    )

    existing = run_path / "dataset" / "keep.json"
    existing.parent.mkdir()
    existing.write_text('[{"keep": true}]', encoding="utf-8")
    before = {
        path.relative_to(run_path): path.read_bytes()
        for path in run_path.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError, match="final metrics stage"):
        package_run(
            FakeResults({FakeResults.final_stage_name: final_output}),  # type: ignore[arg-type]
            run_path=run_path,
            metrics_path=metrics_path,
            dataset_format=DatasetFormat.JSON,
        )

    assert {
        path.relative_to(run_path): path.read_bytes()
        for path in run_path.rglob("*")
        if path.is_file()
    } == before


def test_remove_untracked_stage_artifacts_removes_downstream_stages(tmp_path):
    run_path = tmp_path / "example"
    tracked = {
        "stage-0-scenario-generation",
        "stage-1-task-blueprint-generation",
    }
    stale = {
        "stage-2-task-blueprint-semantic-gate",
        "stage-3-task-generation",
    }
    for stage_dir in tracked | stale:
        (run_path / stage_dir).mkdir(parents=True)
    metadata = WorkflowMetadata.model_validate(
        {
            "name": run_path.name,
            "library_version": "0.9.3",
            "stages": [
                {
                    "status": "skipped_empty_upstream",
                    "index": index,
                    "name": stage_dir,
                    "stage_dir": stage_dir,
                    "depends_on": [],
                    "allow_empty": False,
                    "on_success_version": None,
                    "output_processors": [],
                    "output": "output",
                    "sampling_strategy": "record",
                    "selection_strategy": None,
                    "upstream_stage": "input",
                }
                for index, stage_dir in enumerate(sorted(tracked))
            ],
        }
    )
    (run_path / "workflow-metadata.json").write_text(
        metadata.model_dump_json(indent=2),
        encoding="utf-8",
    )

    remove_untracked_stage_artifacts(run_path)

    assert all((run_path / stage_dir).is_dir() for stage_dir in tracked)
    assert all(not (run_path / stage_dir).exists() for stage_dir in stale)


def test_remove_untracked_stage_artifacts_rejects_invalid_metadata(tmp_path):
    run_path = tmp_path / "example"
    run_path.mkdir()
    (run_path / "workflow-metadata.json").write_text(
        json.dumps({"name": run_path.name, "stages": [{"stage_dir": "stage-0"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="valid workflow metadata"):
        remove_untracked_stage_artifacts(run_path)


def test_package_parquet_run_writes_dataset_and_preserves_stages(tmp_path):
    run_path = tmp_path / "example"
    scenario_path = run_path / "stage-0-scenario-generation"
    task_path = run_path / "stage-1-task-generation"
    scenario_output = scenario_path / "parquet-files"
    task_output = task_path / "parquet-files"
    scenario_output.mkdir(parents=True)
    task_output.mkdir(parents=True)
    pd.DataFrame([{"scenario_description": "Review saved notes."}]).to_parquet(
        scenario_output / "batch_00000.parquet", index=False
    )
    expected = [
        {
            "dataset_task": {
                "title": "Review notes",
                "steps": [{"user_turns": ["Read {{ note }}."]}],
            }
        }
    ]
    pd.DataFrame(expected).to_parquet(task_output / "batch_00000.parquet", index=False)
    source_bytes = (task_output / "batch_00000.parquet").read_bytes()
    (task_path / "builder_config.json").write_text("{}\n", encoding="utf-8")

    workflow_metadata_path = run_path / "workflow-metadata.json"
    workflow_metadata_path.write_text(
        json.dumps(
            {
                "stages": [
                    {"output_seed_path": str(scenario_output)},
                    {"output_seed_path": str(task_output)},
                ]
            }
        ),
        encoding="utf-8",
    )
    metrics_path = run_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "workflow_name": FakeResults.name,
                "yield_metrics": {
                    "overall": {
                        "input_count": 5,
                        "forwarded_count": 4,
                        "rejected_count": 1,
                        "yield_rate": 0.8,
                    },
                    "stages": [
                        {
                            "stage": "scenario-generation",
                            "input_count": 5,
                            "forwarded_count": 5,
                            "rejected_count": 0,
                            "yield_rate": 1.0,
                        },
                        {
                            "stage": "task-generation",
                            "input_count": 5,
                            "forwarded_count": 4,
                            "rejected_count": 1,
                            "yield_rate": 0.8,
                        },
                    ],
                },
                "duration_metrics": {
                    "overall": {
                        "active_sec": 0,
                        "reused_sec": 0,
                        "total_sec": 0,
                    },
                    "stages": [],
                },
                "quality_metrics": {"gates": []},
            }
        ),
        encoding="utf-8",
    )
    results = FakeResults(
        {
            "scenario-generation": scenario_output,
            "task-generation": task_output,
        }
    )

    packaged = package_run(
        results,  # type: ignore[arg-type]
        run_path=run_path,
        metrics_path=metrics_path,
        dataset_format=DatasetFormat.PARQUET,
    )

    assert packaged.run_path == run_path
    assert packaged.dataset_path == run_path / "dataset"
    assert (packaged.dataset_path / "batch_00000.parquet").read_bytes() == source_bytes
    assert (
        json.loads(
            read_parquet_dataset(packaged.dataset_path).to_json(orient="records")
        )
        == expected
    )
    assert scenario_path.exists()
    assert task_path.exists()

    workflow_metadata = json.loads(workflow_metadata_path.read_text(encoding="utf-8"))
    assert workflow_metadata["stages"][0]["output_seed_path"] == str(scenario_output)
    assert workflow_metadata["stages"][1]["output_seed_path"] == str(task_output)


def test_package_json_run_writes_dataset_and_preserves_stage(tmp_path):
    run_path = tmp_path / "example"
    stage_path = run_path / "stage-0-task-generation"
    stage_output = stage_path / "parquet-files"
    stage_output.mkdir(parents=True)
    expected = [
        {
            "dataset_task": {
                "title": "Review notes",
                "steps": [{"user_turns": ["Read {{ note }}."]}],
            }
        }
    ]
    pd.DataFrame(expected).to_parquet(stage_output / "batch_00000.parquet", index=False)
    source_bytes = (stage_output / "batch_00000.parquet").read_bytes()
    metrics_path = run_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "workflow_name": FakeResults.name,
                "yield_metrics": {
                    "overall": {
                        "input_count": 1,
                        "forwarded_count": 1,
                        "rejected_count": 0,
                        "yield_rate": 1.0,
                    },
                    "stages": [
                        {
                            "stage": "task-generation",
                            "input_count": 1,
                            "forwarded_count": 1,
                            "rejected_count": 0,
                            "yield_rate": 1.0,
                        }
                    ],
                },
                "duration_metrics": {
                    "overall": {
                        "active_sec": 0,
                        "reused_sec": 0,
                        "total_sec": 0,
                    },
                    "stages": [],
                },
                "quality_metrics": {"gates": []},
            }
        ),
        encoding="utf-8",
    )
    results = FakeResults({"task-generation": stage_output})

    packaged = package_run(
        results,  # type: ignore[arg-type]
        run_path=run_path,
        metrics_path=metrics_path,
        dataset_format=DatasetFormat.JSON,
    )

    assert packaged.dataset_path == run_path / "dataset"
    assert (
        json.loads((packaged.dataset_path / "output.json").read_text(encoding="utf-8"))
        == expected
    )
    assert (stage_output / "batch_00000.parquet").read_bytes() == source_bytes
    assert stage_path.exists()
