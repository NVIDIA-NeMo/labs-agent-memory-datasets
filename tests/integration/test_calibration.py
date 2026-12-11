# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline calibration checks with the real workflow, parser, and filter."""

import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pandas as pd
import pytest
from data_designer.engine.models.clients.adapters.openai_compatible import (
    OpenAICompatibleClient,
)
from data_designer.engine.models.clients.types import (
    AssistantMessage,
    ChatCompletionResponse,
)
from typer.testing import CliRunner

import nemo_memory_datasets.calibration as calibration
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.calibration import _save_results, run_calibration
from nemo_memory_datasets.cli import app
from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.generators.stages.task import build_task_stage
from nemo_memory_datasets.generators.stages.task.quality import (
    TASK_SEMANTIC_QUALITY_RUBRIC,
)


DOMAIN = greenhouse_domain.model_copy(
    update={"task_generation_hint": "CURRENT_GUIDANCE"}
)
SETUP = ModelSetup(
    provider=dd.ModelProvider(
        name="test-provider",
        endpoint="https://example.invalid/v1",
        provider_type="openai",
        api_key="TEST_JUDGE_API_KEY",
    ),
    model=dd.ModelConfig(
        alias="test-judge",
        model="test-model",
        provider="test-provider",
        skip_health_check=True,
    ),
)


def _input_records():
    return [
        {
            "input_id": key,
            "blueprint": {"title": f"case-{key}"},
            "dataset_task": {"task_id": key, "steps": [{"name": "Inspect"}]},
            "task_semantic_quality": {
                criterion.name: {"score": 1, "reasoning": "Cached score."}
                for criterion in TASK_SEMANTIC_QUALITY_RUBRIC.criteria
            },
        }
        for key in ("a", "b", "c")
    ]


@pytest.fixture
def input_path(tmp_path: Path) -> Path:
    source = tmp_path / "input.json"
    source.write_text(json.dumps(_input_records()))
    return source


@pytest.fixture
def judge_prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    prompts = []

    async def respond(client, request):
        prompt = "\n".join(
            block["text"]
            for message in request.messages
            for block in message["content"]
        )
        prompts.append(prompt)
        if "DROP_ONE" in prompt and "case-b" in prompt:
            raise ValueError("Controlled model failure")
        score = (
            1
            if "ACCEPT_ALL" in prompt
            else int("REJECT_ALL" not in prompt and "case-b" not in prompt)
        )
        response = {
            criterion.name: {"score": score, "reasoning": "Controlled test result"}
            for criterion in TASK_SEMANTIC_QUALITY_RUBRIC.criteria
        }
        return ChatCompletionResponse(
            message=AssistantMessage(content=json.dumps(response))
        )

    monkeypatch.setenv("TEST_JUDGE_API_KEY", "test-only")
    # DataDesigner constructs clients internally; replace the provider boundary.
    # Offline model boundary: fixed responses exercise real generation, repair, filtering, and serialization without inference requests. Replace with an explicit client seam if this boundary is refactored.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(OpenAICompatibleClient, "acompletion", respond)
    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(calibration, "load_model_setup", lambda _path: SETUP)
    return prompts


@pytest.mark.parametrize(
    ("guidance", "use_expectations", "exit_code", "decision_b", "input_format"),
    [
        ("CURRENT_GUIDANCE", False, 0, "reject", "json"),
        ("CURRENT_GUIDANCE", True, 0, "reject", "parquet"),
        ("REJECT_ALL", True, 1, "reject", "json"),
        ("ACCEPT_ALL", True, 1, "accept", "json"),
        ("REJECT_ALL", False, 0, "reject", "json"),
        ("DROP_ONE", True, 1, None, "json"),
    ],
    ids=[
        "unlabeled",
        "matched",
        "regression",
        "false-accept",
        "all-rejected",
        "incomplete",
    ],
)
def test_cli_runs_shared_stage_and_checks_optional_expectations(
    tmp_path: Path,
    input_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge_prompts: list[str],
    guidance: str,
    use_expectations: bool,
    exit_code: int,
    decision_b: str | None,
    input_format: str,
) -> None:
    domain = DOMAIN.model_copy(update={"task_generation_hint": guidance})
    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(calibration, "get_domain", lambda _name: domain)

    if input_format == "parquet":
        input_path = tmp_path / "input.parquet"
        pd.DataFrame(_input_records()).to_parquet(input_path, index=False)
    original = input_path.read_bytes()
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps({"a": "accept", "b": "reject", "c": None}))
    output = tmp_path / "calibration"
    args = [
        "calibrate-judge",
        "--input",
        str(input_path),
        "--output",
        str(output),
        "--domain",
        domain.name,
        "--judge-model",
        str(input_path),
        "--stage",
        "task-generation",
    ]
    if use_expectations:
        args += ["--expectations", str(expected)]
    result = CliRunner().invoke(app, args)

    assert result.exit_code == exit_code, result.output + str(result.exception)
    assert input_path.read_bytes() == original
    assert (output / "input" / input_path.name).read_bytes() == original
    metadata = json.loads((output / "workflow-metadata.json").read_text())
    assert [stage["name"] for stage in metadata["stages"]] == ["task-generation"]
    assert len(judge_prompts) == 3
    assert all(guidance in prompt for prompt in judge_prompts)
    if guidance == "DROP_ONE":
        assert "Incomplete calibration" in result.output
    else:
        evaluated = pd.read_parquet(
            output / "stage-0-task-generation/parquet-files"
        ).set_index("input_id")
        assert all(
            value == _input_records()[0]["task_semantic_quality"]
            for value in evaluated["task_semantic_quality"]
        )
        criterion = TASK_SEMANTIC_QUALITY_RUBRIC.criteria[0].name
        assert evaluated.loc["b", "calibration__task_semantic_quality"][criterion][
            "score"
        ] == int(decision_b == "accept")
        decisions = json.loads((output / "decisions.json").read_text())
        assert [row["input_id"] for row in decisions] == ["a", "b", "c"]
        assert decisions[1]["actual"] == decision_b
        assert decisions[2]["expected"] is None
        if exit_code:
            assert "Regression: 1 unexpected decisions" in result.output
        else:
            assert "Calibration saved to" in result.output
    with pytest.raises(FileExistsError):
        run_calibration(
            input_path=input_path, output_path=output, domain=domain, judge_setup=SETUP
        )


def test_calibration_without_tools_does_not_build_other_stages(
    tmp_path: Path,
    input_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge_prompts: list[str],
) -> None:
    def unexpected_stage(*args, **kwargs):
        raise AssertionError("Environment and verifier construction is not needed")

    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        "nemo_memory_datasets.generators.workflow.build_environment_stage",
        unexpected_stage,
    )
    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        "nemo_memory_datasets.generators.workflow.build_verifier_stage",
        unexpected_stage,
    )
    run_calibration(
        input_path=input_path,
        output_path=tmp_path / "no-tools",
        domain=DOMAIN.model_copy(update={"mcp_servers": ()}),
        judge_setup=SETUP,
        stage_names=["task-generation"],
    )
    assert len(judge_prompts) == 3


def test_calibration_preserves_greenhouse_reference(
    tmp_path: Path, judge_prompts: list[str]
) -> None:
    source = Path(__file__).resolve().parents[1] / "fixtures/greenhouse.json"
    source_bytes = source.read_bytes()
    output = tmp_path / "greenhouse"
    run_calibration(
        input_path=source,
        output_path=output,
        domain=DOMAIN,
        judge_setup=SETUP,
        stage_names=["task-generation"],
        expectations_path=source.with_name("greenhouse.expectations.json"),
    )
    assert len(judge_prompts) == 1
    assert source.read_bytes() == source_bytes
    assert (output / "input" / source.name).read_bytes() == source_bytes
    evaluated = pd.read_parquet(output / "stage-0-task-generation/parquet-files")
    seed = pd.read_json(source)
    assert evaluated[seed.columns].to_json() == seed.to_json()


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "dirty"])
def test_provenance_records_checkout_state_before_output_creation(
    tmp_path: Path,
    input_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirty: bool,
) -> None:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "--quiet")
    git("add", "input.json")
    git(
        "-c",
        "user.name=Calibration test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "--quiet",
        "-m",
        "Test input",
    )
    revision = git("rev-parse", "HEAD")
    assert git("status", "--porcelain") == ""
    if dirty:
        input_path.write_text(input_path.read_text() + "\n")
    output = tmp_path / "calibration-output"
    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(calibration, "__file__", str(tmp_path / "calibration.py"))
    designer = MagicMock()
    designer.return_value.compose_workflow.return_value.run.side_effect = RuntimeError(
        "Stop before model calls"
    )
    # Legacy calibration wiring test. Replace model and stage patches with an injected calibration runner; keep labeled-case evaluation separate.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(calibration, "DataDesigner", designer)
    with pytest.raises(RuntimeError, match="Stop before model calls"):
        run_calibration(
            input_path=input_path, output_path=output, domain=DOMAIN, judge_setup=SETUP
        )
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["repository_revision"] == revision
    assert provenance["repository_dirty"] is dirty
    assert "?? calibration-output/" in git("status", "--porcelain")


@pytest.mark.parametrize(
    "evaluated_ids",
    [["a", "a", "c"], ["a", "b", "unknown"]],
    ids=["duplicate", "unknown"],
)
def test_result_check_rejects_wrong_ids_even_when_the_count_matches(
    tmp_path: Path, evaluated_ids: list[str]
) -> None:
    results = MagicMock()
    results["task-generation"].load_dataset.return_value = pd.DataFrame(
        {"input_id": evaluated_ids}
    )
    with pytest.raises(ValueError, match="Incomplete calibration"):
        _save_results(
            results=results,
            stages=[
                build_task_stage(GenerationConfig(domain=DOMAIN, model_setup=SETUP))
            ],
            input_ids=["a", "b", "c"],
            expectations={},
            output_path=tmp_path,
        )
    results.load_stage_output.assert_not_called()
    assert not (tmp_path / "decisions.json").exists()


@pytest.mark.parametrize(
    "labels",
    [{"missing-id": "accept"}, {"a": "maybe"}],
    ids=["unknown-id", "invalid-label"],
)
def test_invalid_expectations_fail_before_creating_output(
    tmp_path: Path, input_path: Path, labels: dict[str, str]
) -> None:
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(labels))
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_calibration(
            input_path=input_path,
            output_path=output,
            domain=DOMAIN,
            judge_setup=SETUP,
            expectations_path=expected,
        )
    assert not output.exists()


def test_duplicate_input_ids_fail_before_creating_output(
    tmp_path: Path, input_path: Path
) -> None:
    input_path.write_text(json.dumps([_input_records()[0]] * 2))
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="unique"):
        run_calibration(
            input_path=input_path, output_path=output, domain=DOMAIN, judge_setup=SETUP
        )
    assert not output.exists()


def test_empty_input_fails_before_creating_output(
    tmp_path: Path, input_path: Path
) -> None:
    input_path.write_text("[]")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="input dataset contains no records"):
        run_calibration(
            input_path=input_path, output_path=output, domain=DOMAIN, judge_setup=SETUP
        )
    assert not output.exists()


@pytest.mark.parametrize("input_id", ["", None, 1], ids=["blank", "null", "number"])
def test_input_ids_must_be_nonempty_strings(
    tmp_path: Path, input_path: Path, input_id: str | int | None
) -> None:
    input_path.write_text(json.dumps([_input_records()[0] | {"input_id": input_id}]))
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="unique, nonempty input_id"):
        run_calibration(
            input_path=input_path, output_path=output, domain=DOMAIN, judge_setup=SETUP
        )
    assert not output.exists()
