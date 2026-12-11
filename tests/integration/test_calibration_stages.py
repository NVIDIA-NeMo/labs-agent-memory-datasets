# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibrate each shared judge against saved candidates without generation."""

import json
import logging
from pathlib import Path

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pandas as pd
import pytest
from pytest_httpserver import HTTPServer
from typer.testing import CliRunner
import yaml
from werkzeug.wrappers import Request, Response

from nemo_memory_datasets.calibration import (
    QualityStage,
    _build_calibration_workflow,
    _save_results,
    run_calibration,
)
from nemo_memory_datasets.cli import app
from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.stages.blueprint.quality import (
    TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.scenario.quality import (
    SCENARIO_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.generators.stages.scenario.columns import (
    build_scenario_judge_feedback,
)
from nemo_memory_datasets.generators.stages.task import build_task_stage
from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_RUBRIC,
)
from nemo_memory_datasets.model_setup import ModelSetup

type JudgeScores = dict[tuple[str, str], dict[str, int] | None]

RUBRICS = {
    QualityStage.SCENARIO: SCENARIO_SEMANTIC_QUALITY_RUBRIC,
    QualityStage.BLUEPRINT: TASK_BLUEPRINT_SEMANTIC_QUALITY_RUBRIC,
    QualityStage.TASK: TASK_SEMANTIC_QUALITY_RUBRIC,
}


@pytest.fixture
def judge_endpoint(httpserver: HTTPServer):
    """Serve scores by judge and candidate; None simulates an HTTP failure."""

    requests: list[tuple[Request, Response]] = []

    def respond(request: Request, *, scores: JudgeScores) -> Response:
        selected = scores[_judge_request_key(request)]
        if selected is None:
            return Response(
                "Test judge endpoint failed, no scores provided during setup",
                status=400,
            )
        response = {
            name: {"score": score, "reasoning": "Test-provided mock scores"}
            for name, score in selected.items()
        }
        return Response(
            json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(response),
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ),
            content_type="application/json",
        )

    def configure(scores: JudgeScores):
        def record_completion(request: Request) -> Response:
            response = respond(request, scores=scores)
            requests.append((request, response))
            return response

        httpserver.expect_request(
            "/v1/chat/completions", method="POST"
        ).respond_with_handler(record_completion)
        setup = ModelSetup(
            provider=dd.ModelProvider(
                name="alternate-provider",
                endpoint=httpserver.url_for("/v1"),
                provider_type="openai",
            ),
            model=dd.ModelConfig(
                alias="alternate-judge",
                model="alternate-model",
                provider="alternate-provider",
                skip_health_check=True,
            ),
        )
        return setup, requests

    return configure


@pytest.fixture
def saved_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "input_id": key,
                "scenario_purpose": "research_trial",
                "memory_dependency_source": "user_provided_fact",
                "stressor_template": "continuity_recall",
                "scenario_description": f"Saved scenario case-{key}",
                "blueprint": {"title": f"Saved blueprint case-{key}"},
                "dataset_task": {"task_id": key, "steps": [{"name": "Inspect"}]},
                **{
                    rubric.name: {
                        criterion.name: {"score": 1, "reasoning": "Original judge"}
                        for criterion in rubric.criteria
                    }
                    for rubric in RUBRICS.values()
                },
            }
            for key in ("a", "b", "c")
        ]
    )


def _judge_request_key(request: Request) -> tuple[str, str]:
    """Identify a judge and candidate from rubric names and fixture markers."""
    body = json.dumps(request.get_json())
    rubric = next(
        rubric
        for rubric in RUBRICS.values()
        if all(criterion.name in body for criterion in rubric.criteria)
    )
    input_id = next(key for key in ("a", "b", "c") if f"case-{key}" in body)
    return rubric.name, input_id


@pytest.mark.parametrize(
    ("requested_stages", "expected_stages"),
    [
        ([QualityStage.SCENARIO], [QualityStage.SCENARIO]),
        ([QualityStage.BLUEPRINT], [QualityStage.BLUEPRINT]),
        ([QualityStage.TASK], [QualityStage.TASK]),
        ([], [QualityStage.SCENARIO, QualityStage.BLUEPRINT, QualityStage.TASK]),
        (
            [QualityStage.SCENARIO, QualityStage.TASK],
            [QualityStage.SCENARIO, QualityStage.TASK],
        ),
        (
            [QualityStage.TASK, QualityStage.SCENARIO, QualityStage.TASK],
            [QualityStage.SCENARIO, QualityStage.TASK],
        ),
    ],
    ids=["scenario", "blueprint", "task", "default-all", "subset", "duplicate-stage"],
)
@pytest.mark.parametrize("input_format", ["json", "parquet"])
@pytest.mark.parametrize(
    ("score", "decision"), [(1, "accept"), (0, "reject")], ids=["accept", "reject"]
)
def test_cli_preserves_candidates_and_compares_a_different_judge(
    tmp_path: Path,
    judge_endpoint,
    saved_candidates: pd.DataFrame,
    requested_stages: list[QualityStage],
    expected_stages: list[QualityStage],
    input_format: str,
    score: int,
    decision: str,
) -> None:
    judge_scores = {
        criterion.name: 1
        for stage in expected_stages
        for criterion in RUBRICS[stage].criteria
    }
    for stage in expected_stages:
        judge_scores[RUBRICS[stage].criteria[0].name] = score
    scores_by_request = {
        (RUBRICS[stage].name, input_id): {
            criterion.name: judge_scores[criterion.name]
            for criterion in RUBRICS[stage].criteria
        }
        for stage in expected_stages
        for input_id in saved_candidates["input_id"]
    }
    setup, requests = judge_endpoint(scores_by_request)
    model_path = tmp_path / "judge.yaml"
    model_path.write_text(yaml.safe_dump(setup.model_dump(mode="json")))
    source = tmp_path / f"candidates.{input_format}"
    if input_format == "json":
        saved_candidates.to_json(source, orient="records")
    else:
        saved_candidates.to_parquet(source, index=False)
    original = source.read_bytes()
    output = tmp_path / "calibration"
    result = CliRunner(env={"PYTHON_DOTENV_DISABLED": "1"}).invoke(
        app,
        [
            "calibrate-judge",
            "--input",
            str(source),
            "--output",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--judge-model",
            str(model_path),
            "--trace",
            *[
                argument
                for stage in requested_stages
                for argument in ("--stage", stage.value)
            ],
        ],
    )

    # Selected stages run once in pipeline order and stop when no records remain.
    final_stage_skipped = score == 0 and len(expected_stages) > 1
    assert result.exit_code == (1 if final_stage_skipped else 0), result.output + str(
        result.exception
    )
    executed_stages = expected_stages if score else expected_stages[:1]
    assert len(requests) == len(saved_candidates) * len(executed_stages)
    assert {request.get_json()["model"] for request, _response in requests} == {
        setup.model.model
    }
    metadata = json.loads((output / "workflow-metadata.json").read_text())
    assert [entry["name"] for entry in metadata["stages"]] == [
        stage.value for stage in expected_stages
    ]
    assert [entry["status"] for entry in metadata["stages"]] == (
        ["completed"] * len(expected_stages)
        if score
        else ["completed_empty"]
        + ["skipped_empty_upstream"] * (len(expected_stages) - 1)
    )
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["judge_stages"] == [stage.value for stage in expected_stages]

    # The frozen copy preserves input bytes even if the final stage is skipped.
    assert source.read_bytes() == original
    assert (output / "input" / source.name).read_bytes() == original

    # Each executed stage retains evaluated records, original scores, and new traces.
    for index, stage in enumerate(executed_stages):
        stage_path = output / f"stage-{index}-{stage.value}"
        evaluated = pd.read_parquet(stage_path / "parquet-files")
        assert json.loads(
            evaluated[saved_candidates.columns].to_json(orient="records")
        ) == json.loads(saved_candidates.to_json(orient="records"))
        rubric = RUBRICS[stage]
        column = f"calibration__{rubric.name}"
        assert [
            entry["name"] for entry in metadata["stages"][index]["config"]["columns"]
        ] == [column]
        expected_scores = {
            criterion.name: judge_scores[criterion.name]
            for criterion in rubric.criteria
        }
        scores = evaluated.set_index("input_id")[column]
        assert {
            key: {name: result["score"] for name, result in value.items()}
            for key, value in scores.items()
        } == {
            "a": expected_scores,
            "b": expected_scores,
            "c": expected_scores,
        }
        assert f"{column}__trace" in evaluated.columns
        summary = json.loads((stage_path / "filter/summary.json").read_text())
        assert summary["stage_name"] == stage.value
        assert summary["accepted_count"] == (len(saved_candidates) if score else 0)
        assert summary["rejected_count"] == (0 if score else len(saved_candidates))
        assert {criterion["name"] for criterion in summary["criteria"]} == {
            f"{rubric.name}.{criterion.name}" for criterion in rubric.criteria
        }

    # Decisions remain available even when the final stage is skipped.
    decisions = json.loads((output / "decisions.json").read_text())
    assert decisions == [
        {
            "input_id": key,
            "expected": None,
            "actual": decision,
            "stage_decisions": {
                stage.value: decision if stage in executed_stages else "not_evaluated"
                for stage in expected_stages
            },
        }
        for key in ("a", "b", "c")
    ]

    # A skipped final stage reports an error after saving its decision report.
    if final_stage_skipped:
        assert (
            f"stage {expected_stages[0].value!r} accepted no records" in result.output
        )
        assert f"final stage {expected_stages[-1].value!r} was skipped" in result.output
        assert f"Inspect {output}" in result.output
        assert "decisions.json" in result.output
        return

    # A completed final stage exports its survivors, including an empty accepted set.
    survivors = pd.read_parquet(output / "dataset")
    assert json.loads(
        survivors[saved_candidates.columns].to_json(orient="records")
    ) == (json.loads(saved_candidates.to_json(orient="records")) if score else [])


def test_stage_filters_pass_only_survivors_to_later_judges(
    tmp_path: Path,
    judge_endpoint,
    saved_candidates: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="nemo_memory_datasets.generators.filtering")
    stages = [QualityStage.SCENARIO, QualityStage.TASK]
    scores_by_request = {
        (RUBRICS[stage].name, input_id): {
            criterion.name: 1 for criterion in RUBRICS[stage].criteria
        }
        for stage in stages
        for input_id in saved_candidates["input_id"]
    }
    scores_by_request[RUBRICS[QualityStage.SCENARIO].name, "b"][
        RUBRICS[QualityStage.SCENARIO].criteria[0].name
    ] = 0
    scores_by_request[RUBRICS[QualityStage.TASK].name, "a"][
        RUBRICS[QualityStage.TASK].criteria[0].name
    ] = 0
    setup, requests = judge_endpoint(scores_by_request)
    source = tmp_path / "candidates.json"
    saved_candidates.to_json(source, orient="records")
    expectations = tmp_path / "expectations.json"
    expectations.write_text(json.dumps({"a": "reject", "b": "reject", "c": "accept"}))

    output = run_calibration(
        input_path=source,
        output_path=tmp_path / "calibration",
        domain=greenhouse_domain,
        judge_setup=setup,
        stage_names=[stage.value for stage in stages],
        expectations_path=expectations,
    )

    # The task judge receives only candidates accepted by the scenario judge.
    assert len(requests) == 5
    assert {_judge_request_key(request) for request, _response in requests} == {
        (RUBRICS[stage].name, key)
        for stage, keys in [(QualityStage.SCENARIO, "abc"), (QualityStage.TASK, "ac")]
        for key in keys
    }
    assert pd.read_parquet(output / "dataset")["input_id"].tolist() == ["c"]

    # Each stage retains its evaluated records, survivors, and rejection reasons.
    for index, stage, evaluated_ids, accepted_ids, rejected_id in [
        (0, QualityStage.SCENARIO, ["a", "b", "c"], ["a", "c"], "b"),
        (1, QualityStage.TASK, ["a", "c"], ["c"], "a"),
    ]:
        stage_path = output / f"stage-{index}-{stage.value}"
        assert (
            pd.read_parquet(stage_path / "parquet-files")["input_id"].tolist()
            == evaluated_ids
        )
        assert (
            pd.read_parquet(stage_path / "filter/accepted.parquet")["input_id"].tolist()
            == accepted_ids
        )
        rejected = pd.read_parquet(stage_path / "filter/rejected.parquet").set_index(
            "input_id"
        )
        rubric = RUBRICS[stage]
        assert rejected["candidate_rejection_reason"].to_dict() == {
            rejected_id: f"{rubric.name}.{rubric.criteria[0].name}"
        }
        summary = json.loads((stage_path / "filter/summary.json").read_text())
        assert summary["evaluated_count"] == len(evaluated_ids)
        assert summary["accepted_count"] == len(accepted_ids)
        assert summary["rejected_count"] == 1

    # Decisions distinguish rejection from stages that never evaluated a record.
    decisions = json.loads((output / "decisions.json").read_text())
    assert decisions == [
        {
            "input_id": "a",
            "expected": "reject",
            "actual": "reject",
            "stage_decisions": {
                "scenario-generation": "accept",
                "task-generation": "reject",
            },
        },
        {
            "input_id": "b",
            "expected": "reject",
            "actual": "reject",
            "stage_decisions": {
                "scenario-generation": "reject",
                "task-generation": "not_evaluated",
            },
        },
        {
            "input_id": "c",
            "expected": "accept",
            "actual": "accept",
            "stage_decisions": {
                "scenario-generation": "accept",
                "task-generation": "accept",
            },
        },
    ]

    # Each stage logs rejection counts for the records that reached it.
    assert {
        "Stage 'scenario-generation' rejected 1 of 3 candidate row(s).",
        "Stage 'task-generation' rejected 1 of 2 candidate row(s).",
    } <= set(caplog.messages)


def test_each_stage_filters_before_the_next_stage_runs(
    tmp_path: Path, judge_endpoint, saved_candidates: pd.DataFrame
) -> None:
    reached = {
        QualityStage.SCENARIO: "abc",
        QualityStage.BLUEPRINT: "bc",
        QualityStage.TASK: "c",
    }
    scores_by_request = {
        (RUBRICS[stage].name, input_id): {
            criterion.name: 1 for criterion in RUBRICS[stage].criteria
        }
        for stage, input_ids in reached.items()
        for input_id in input_ids
    }
    for stage, rejected_id in zip(reached, "abc", strict=True):
        scores_by_request[RUBRICS[stage].name, rejected_id][
            RUBRICS[stage].criteria[0].name
        ] = 0
    setup, requests = judge_endpoint(scores_by_request)
    source = tmp_path / "candidates.json"
    saved_candidates.to_json(source, orient="records")

    output = run_calibration(
        input_path=source,
        output_path=tmp_path / "calibration",
        domain=greenhouse_domain,
        judge_setup=setup,
    )

    # Each successive judge receives only the previous stage's survivors.
    assert len(requests) == 6
    assert {_judge_request_key(request) for request, _response in requests} == set(
        scores_by_request
    )
    metadata = json.loads((output / "workflow-metadata.json").read_text())
    assert [stage["num_records_actual"] for stage in metadata["stages"]] == [3, 2, 1]
    assert [stage["output_records"] for stage in metadata["stages"]] == [2, 1, 0]
    assert pd.read_parquet(output / "dataset").empty

    # The report records where each input stopped in scenario, blueprint, task order.
    decisions = json.loads((output / "decisions.json").read_text())
    assert [row["input_id"] for row in decisions] == ["a", "b", "c"]
    assert [row["actual"] for row in decisions] == ["reject", "reject", "reject"]
    assert [list(row["stage_decisions"].values()) for row in decisions] == [
        ["reject", "not_evaluated", "not_evaluated"],
        ["accept", "reject", "not_evaluated"],
        ["accept", "accept", "reject"],
    ]


@pytest.mark.parametrize("failed_stage", [QualityStage.SCENARIO, QualityStage.TASK])
def test_judge_failure_preserves_available_calibration_results(
    tmp_path: Path,
    judge_endpoint,
    saved_candidates: pd.DataFrame,
    failed_stage: QualityStage,
) -> None:
    stages = [QualityStage.SCENARIO, QualityStage.TASK]
    scores_by_request = {
        (RUBRICS[stage].name, input_id): {
            criterion.name: 1 for criterion in RUBRICS[stage].criteria
        }
        for stage in stages
        for input_id in saved_candidates["input_id"]
    }
    scores_by_request[RUBRICS[failed_stage].name, "b"] = None
    setup, requests = judge_endpoint(scores_by_request)
    source = tmp_path / "candidates.json"
    saved_candidates.to_json(source, orient="records")
    original = source.read_bytes()
    output = tmp_path / "calibration"

    with pytest.raises(ValueError, match="Incomplete calibration"):
        run_calibration(
            input_path=source,
            output_path=output,
            domain=greenhouse_domain,
            judge_setup=setup,
            stage_names=[stage.value for stage in stages],
        )

    # A failed HTTP judge call reports incomplete calibration and preserves input bytes.
    assert any(response.status_code == 400 for _request, response in requests)
    assert source.read_bytes() == original
    assert (output / "input" / source.name).read_bytes() == original

    # Native stage artifacts retain successful candidates and their complete scores.
    evaluated = pd.read_parquet(output / "stage-1-task-generation/parquet-files")
    assert set(evaluated["input_id"]) == {"a", "c"}
    successful = saved_candidates[saved_candidates["input_id"].isin(["a", "c"])]
    assert json.loads(
        evaluated[successful.columns].sort_values("input_id").to_json(orient="records")
    ) == json.loads(successful.to_json(orient="records"))
    for stage in stages:
        rubric = RUBRICS[stage]
        expected_scores = {
            criterion.name: {"score": 1, "reasoning": "Test-provided mock scores"}
            for criterion in rubric.criteria
        }
        assert (
            evaluated[f"calibration__{rubric.name}"].tolist() == [expected_scores] * 2
        )

    # Incomplete calibration does not publish a decisions file for the full input.
    assert not (output / "decisions.json").exists()


@pytest.mark.parametrize(
    ("expected", "error", "message"),
    [
        ("accept", OSError, "directory"),
        ("reject", ValueError, "Regression: 1 unexpected decisions"),
    ],
    ids=["export-failure", "expectation-mismatch"],
)
def test_decisions_and_expectations_precede_export(
    tmp_path: Path,
    judge_endpoint,
    saved_candidates: pd.DataFrame,
    expected: str,
    error: type[Exception],
    message: str,
) -> None:
    rubric = TASK_SEMANTIC_QUALITY_RUBRIC
    setup, requests = judge_endpoint(
        {(rubric.name, "a"): {criterion.name: 1 for criterion in rubric.criteria}}
    )
    source = tmp_path / "candidates.json"
    saved_candidates.iloc[:1].to_json(source, orient="records")
    output = tmp_path / "calibration"
    stage = build_task_stage(
        GenerationConfig(domain=greenhouse_domain, model_setup=setup)
    )
    workflow = _build_calibration_workflow(
        stages=[stage],
        frozen_input=source,
        output_path=output,
        judge_setup=setup,
        num_records=1,
    )
    results = workflow.run()
    # A directory at the export's file path causes a real filesystem failure.
    (output / "dataset").mkdir()

    with pytest.raises(error, match=message):
        _save_results(
            results=results,
            stages=[stage],
            input_ids=["a"],
            expectations={"a": expected},
            output_path=output,
        )

    # The report survives both failures and records the expected and actual decisions.
    assert len(requests) == 1
    assert json.loads((output / "decisions.json").read_text()) == [
        {
            "input_id": "a",
            "expected": expected,
            "actual": "accept",
            "stage_decisions": {"task-generation": "accept"},
        }
    ]
    assert results.load_stage_output(stage.name)["input_id"].tolist() == ["a"]


def test_calibration_discovers_multiple_judges_registered_on_one_stage(
    tmp_path: Path, judge_endpoint, saved_candidates: pd.DataFrame
) -> None:
    rubrics = [TASK_SEMANTIC_QUALITY_RUBRIC, SCENARIO_SEMANTIC_QUALITY_RUBRIC]
    scores_by_request = {
        (rubric.name, input_id): {criterion.name: 1 for criterion in rubric.criteria}
        for rubric in rubrics
        for input_id in saved_candidates["input_id"]
    }
    scores_by_request[rubrics[0].name, "a"][rubrics[0].criteria[0].name] = 0
    scores_by_request[rubrics[1].name, "b"][rubrics[1].criteria[0].name] = 0
    setup, requests = judge_endpoint(scores_by_request)
    config = GenerationConfig(domain=greenhouse_domain, model_setup=setup)
    stage = build_task_stage(config)
    stage.builder.get_column_config("dataset_task").generator_params.judges.append(
        build_scenario_judge_feedback(config)
    )
    original_config = stage.builder.build().model_dump()
    source = tmp_path / "candidates.json"
    saved_candidates.to_json(source, orient="records")
    output = tmp_path / "calibration"

    workflow = _build_calibration_workflow(
        stages=[stage],
        frozen_input=source,
        output_path=output,
        judge_setup=setup,
        num_records=len(saved_candidates),
    )
    results = workflow.run()
    _save_results(
        results=results,
        stages=[stage],
        input_ids=saved_candidates["input_id"].tolist(),
        expectations={"a": "reject", "b": "reject", "c": "accept"},
        output_path=output,
    )

    # Both registered judges score every candidate before the stage filter runs.
    assert len(requests) == 2 * len(saved_candidates)
    metadata = json.loads((output / "workflow-metadata.json").read_text())
    assert [entry["name"] for entry in metadata["stages"]] == ["task-generation"]
    assert [
        column["name"] for column in metadata["stages"][0]["config"]["columns"]
    ] == [f"calibration__{rubric.name}" for rubric in rubrics]

    # Extracting judge columns preserves the source configuration and original scores.
    assert stage.builder.build().model_dump() == original_config
    evaluated = pd.read_parquet(output / "stage-0-task-generation/parquet-files")
    pd.testing.assert_frame_equal(
        evaluated[saved_candidates.columns], saved_candidates, check_dtype=False
    )

    # Either judge can reject a candidate within the same source stage.
    decisions = json.loads((output / "decisions.json").read_text())
    assert decisions == [
        {
            "input_id": input_id,
            "expected": decision,
            "actual": decision,
            "stage_decisions": {"task-generation": decision},
        }
        for input_id, decision in [("a", "reject"), ("b", "reject"), ("c", "accept")]
    ]
    summary = json.loads(
        (output / "stage-0-task-generation/filter/summary.json").read_text()
    )
    assert summary["accepted_count"] == 1
    assert summary["rejected_count"] == 2
    assert summary["reason_counts"] == {
        f"{rubric.name}.{rubric.criteria[0].name}": 1 for rubric in rubrics
    }
