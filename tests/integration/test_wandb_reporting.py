# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for publishing canonical generation metrics to W&B."""

import json
from unittest.mock import Mock

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import wandb
from dirhash import dirhash

from nemo_memory_datasets import DatasetFormat
from nemo_memory_datasets.metrics import GenerationMetrics
from nemo_memory_datasets.wandb_reporting import _build_wandb_config
from nemo_memory_datasets.wandb_reporting import publish_generation_metrics
from nemo_memory_datasets.generation import GenerationConfig
from nemo_memory_datasets.model_setup import ModelSetup


def _metrics() -> GenerationMetrics:
    return GenerationMetrics.model_validate(
        {
            "workflow_name": "example/run",
            "yield_metrics": {
                "overall": {
                    "input_count": 10,
                    "forwarded_count": 6,
                    "rejected_count": 4,
                    "yield_rate": 0.6,
                },
                "stages": [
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
                ],
            },
            "duration_metrics": {
                "overall": {
                    "active_sec": 4.5,
                    "reused_sec": 3.0,
                    "total_sec": 7.5,
                },
                "stages": [
                    {
                        "stage": "scenario-generation",
                        "duration_sec": 3.0,
                        "execution": "reused",
                    },
                    {
                        "stage": "task-generation",
                        "duration_sec": 4.5,
                        "execution": "active",
                    },
                ],
            },
            "quality_metrics": {
                "gates": [
                    {
                        "gate": "scenario-semantic-gate",
                        "accepted_count": 8,
                        "rejected_count": 2,
                        "criteria": [
                            {
                                "criterion": "broad_user_goal",
                                "passed_count": 8,
                                "failed_count": 1,
                                "invalid_count": 1,
                                "average_score": 0.84,
                            }
                        ],
                    }
                ]
            },
        }
    )


def test_generation_metrics_builds_stable_wandb_summary_keys():
    summary = _metrics().build_wandb_summary()

    assert summary["generation/yield/overall/rate"] == 0.6
    assert summary["generation/yield/stages/scenario-generation/yield_rate"] == 0.8
    assert summary["generation/duration/active_sec"] == 4.5
    assert summary["generation/duration/reused_sec"] == 3.0
    assert summary["generation/duration/total_sec"] == 7.5
    assert summary["generation/duration/stages/task-generation/duration_sec"] == 4.5
    assert summary["generation/duration/stages/task-generation/execution"] == "active"
    quality_prefix = "generation/quality/gates/scenario-semantic-gate"
    assert summary[f"{quality_prefix}/evaluated_count"] == 10
    assert summary[f"{quality_prefix}/accepted_count"] == 8
    assert summary[f"{quality_prefix}/rejected_count"] == 2
    criterion_prefix = f"{quality_prefix}/criteria/broad_user_goal"
    assert summary[f"{criterion_prefix}/evaluated_count"] == 10
    assert summary[f"{criterion_prefix}/passed_count"] == 8
    assert summary[f"{criterion_prefix}/failed_count"] == 1
    assert summary[f"{criterion_prefix}/invalid_count"] == 1
    assert summary[f"{criterion_prefix}/average_score"] == 0.84


def test_generation_metrics_loads_serialized_computed_fields(tmp_path):
    expected = _metrics()
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(expected.model_dump_json(), encoding="utf-8")

    loaded = GenerationMetrics.load(metrics_path)

    assert loaded == expected


def test_build_wandb_config_selects_generation_metadata():
    config = _config()
    logged = _build_wandb_config(
        config, workflow_name="example-run", output_format=DatasetFormat.JSON
    )
    assert logged["include_trace"] is True
    assert logged["generation_model_setup"][
        "model"
    ] == config.model_setup.model.model_dump(mode="json")
    assert (
        logged["judge_model_setup"]["model"]["inference_parameters"]["temperature"]
        == 0.2
    )
    assert logged["generation_model_setup"]["provider"] == {
        "name": "test",
        "endpoint": "https://example.test/v1",
        "provider_type": "openai",
    }
    assert "PRIVATE_TEST_CREDENTIAL" not in json.dumps(logged)
    assert "private-header" not in json.dumps(logged)


def _config():
    provider = dd.ModelProvider(
        name="test",
        endpoint="https://example.test/v1",
        provider_type="openai",
        api_key="PRIVATE_TEST_CREDENTIAL",
        extra_headers={"Authorization": "private-header"},
    )
    return GenerationConfig(
        domain=greenhouse_domain,
        num_records=10,
        final_stage="task-generation",
        include_trace=True,
        model_setup=ModelSetup(
            provider=provider,
            model=dd.ModelConfig(
                alias="generation",
                model="example/generation",
                provider="test",
                inference_parameters=dd.ChatCompletionInferenceParams(
                    max_tokens=1234, timeout=60
                ),
            ),
        ),
        judge_model_setup=ModelSetup(
            provider=provider,
            model=dd.ModelConfig(
                alias="judge",
                model="example/judge",
                provider="test",
                inference_parameters=dd.ChatCompletionInferenceParams(temperature=0.2),
            ),
        ),
    )


def test_publish_generation_uploads_metrics_workflow_and_dataset(tmp_path, monkeypatch):
    run = Mock(spec=wandb.Run, summary={})
    # Replaces W&B session creation to inspect real local artifact uploads without a service. Add a client boundary in reporting.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    monkeypatch.setenv("WANDB_DATA_DIR", str(tmp_path / "wandb-data"))
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(_metrics().model_dump_json())
    (tmp_path / "workflow-metadata.json").write_text('{"stages": []}')
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "output.json").write_text("[]")
    publish_generation_metrics(
        metrics_path,
        entity="team",
        project="project",
        run_name="example/run",
        config=_config(),
        output_format=DatasetFormat.JSON,
        notes="Test the retained task checks.",
        tags=["issue-228", "smoke"],
    )
    assert wandb.init.call_args.kwargs["notes"] == "Test the retained task checks."
    assert run.summary == _metrics().build_wandb_summary()
    outputs = [call.args[0] for call in run.log_artifact.call_args_list]
    assert [artifact.type for artifact in outputs] == [
        "dataset-generation-metrics",
        "dataset-generation-workflow",
        "dataset",
    ]
    assert list(outputs[1].manifest.entries) == ["workflow-metadata.json"]
    digest = dirhash(tmp_path / "dataset", "sha256")
    assert outputs[2].name == f"generated-dataset-{digest}"
    assert not outputs[2].manifest.entries
    run.finish.assert_called_once_with()
