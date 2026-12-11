# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused selection, output, and CLI contract tests for Harbor conversion."""

import json
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from harbor.models.task.task import Task
from typer.testing import CliRunner
from wandb.errors import CommError

from nemo_memory_datasets.domains import DomainDefinition, DomainRegistry
from nemo_memory_datasets.generators.stages.verifier.checks import (
    AgentResponseIncludesCheck,
    Check,
)
from nemo_memory_datasets.cli import app
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    DatasetTaskStep,
    StepWorkload,
)
from nemo_memory_datasets.harbor.adapter import (
    AdapterError,
    convert_dataset as _convert_dataset,
)
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
)


from tests.state_stores import ItemServer


_DATASET_NAME = "partner/cli-contract"


@pytest.fixture
def mock_publish_dataset_artifact():
    # Scoped CLI boundary fixture: replace workflow execution or publication while exercising real argument parsing, validation, and output. Environment-loader patches verify invocation ordering.
    # nosemgrep: test-implementation-patch
    with patch(
        "nemo_memory_datasets.harbor.cli.publish_dataset_artifact", autospec=True
    ) as action:
        action.return_value = "https://wandb.example.test/conversion"
        yield action


_DOMAIN = DomainDefinition(
    name="harbor-cli-test",
    input_columns=(),
    scenario_prompt="Test.",
    mcp_servers=(
        McpServerDefinition(
            server=ItemServer,
            runtime=ContainerImage(image="test:1"),
        ),
    ),
)
_DOMAIN_REGISTRY = DomainRegistry()
_DOMAIN_REGISTRY.register(_DOMAIN)


def convert_dataset(input_path: Path, output_path: Path, **options: Any) -> list[Path]:
    options.setdefault("domain", _DOMAIN)
    return _convert_dataset(input_path, output_path, **options)


def _task(
    task_id: str,
    *,
    with_checks: bool = True,
) -> DatasetTask:
    checks: list[Check] = (
        [
            AgentResponseIncludesCheck(
                category="current_instructions",
                check_id="request-complete",
                type="agent_response_includes",
                description="The response confirms completion.",
                key_detail="The requested change was completed.",
            ),
            AgentResponseIncludesCheck(
                category="current_instructions",
                check_id="request-summary",
                type="agent_response_includes",
                description="The response summarizes completion.",
                key_detail="The change is complete.",
            ),
        ]
        if with_checks
        else []
    )
    task = DatasetTask(
        task_id=task_id,
        title="Contract Task",
        description="A minimal task for the Harbor conversion contract.",
        stressors=[],
        steps=[
            DatasetTaskStep(
                step_id=f"step-{task_id}",
                name="Complete Request",
                workload=StepWorkload(
                    workload_id=f"workload-{task_id}",
                    user_turns=["Complete the requested change."],
                ),
            )
        ],
    )
    object.__setattr__(task, "_test_checks", checks)
    return task


def _write_export(path: Path, tasks: Collection[DatasetTask]) -> Path:
    dataset_path = path.with_suffix("")
    dataset_path.mkdir()
    (dataset_path / "output.json").write_text(
        json.dumps(
            [
                {
                    "dataset_task": task.model_dump(mode="json"),
                    "tool_state": {"test": {"items": []}},
                    "verifier": {
                        "steps": [
                            {
                                "step_id": step.step_id,
                                "memory_probes": [],
                                "oracle": {
                                    "response": "The requested change was completed.",
                                    "calls": [
                                        {
                                            "server": "test",
                                            "tool": "fixture-tool",
                                            "arguments": {},
                                        }
                                    ],
                                },
                                "checks": [
                                    check.model_dump(mode="json")
                                    for check in getattr(task, "_test_checks")
                                ],
                            }
                            for step in task.steps
                        ]
                    },
                }
                for task in tasks
            ]
        ),
        encoding="utf-8",
    )
    return dataset_path


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_selection_is_exact_and_case_sensitive(tmp_path: Path) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        [_task("Task"), _task("task")],
    )

    [selected] = convert_dataset(
        input_path,
        tmp_path / "selected",
        dataset_name=_DATASET_NAME,
        task_ids=["Task"],
    )

    assert selected.name.endswith("-task")
    with pytest.raises(AdapterError, match="Requested task IDs were not found: 'TASK'"):
        convert_dataset(
            input_path,
            tmp_path / "missing",
            dataset_name=_DATASET_NAME,
            task_ids=["TASK"],
        )
    assert not (tmp_path / "missing").exists()


def test_duplicate_ids_are_rejected_before_limit(tmp_path: Path) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        [_task("duplicate"), _task("duplicate")],
    )

    with pytest.raises(AdapterError, match="Source task IDs must be unique"):
        convert_dataset(
            input_path,
            tmp_path / "dataset",
            dataset_name=_DATASET_NAME,
            limit=1,
        )


def test_limit_follows_filter_and_source_row_order(tmp_path: Path) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        [
            _task("late"),
            _task("outside-filter"),
            _task("zulu"),
            _task("alpha"),
        ],
    )

    paths = convert_dataset(
        input_path,
        tmp_path / "dataset",
        dataset_name=_DATASET_NAME,
        task_ids=["alpha", "zulu", "late"],
        limit=2,
    )

    assert [path.name.rsplit("-", 1)[-1] for path in paths] == [
        "late",
        "zulu",
    ]


def test_empty_input_is_rejected(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [])

    with pytest.raises(AdapterError, match="No dataset tasks matched"):
        convert_dataset(
            input_path,
            tmp_path / "dataset",
            dataset_name=_DATASET_NAME,
        )
    assert not (tmp_path / "dataset").exists()


def test_api_rejects_empty_selection_and_invalid_limit(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [_task("task")])

    with pytest.raises(AdapterError, match="task_ids must be None or contain"):
        convert_dataset(
            input_path,
            tmp_path / "empty-selection",
            dataset_name=_DATASET_NAME,
            task_ids=[],
        )
    for limit in (0, -1, True):
        with pytest.raises(AdapterError, match="limit must be a positive integer"):
            convert_dataset(
                input_path,
                tmp_path / f"invalid-limit-{limit}",
                dataset_name=_DATASET_NAME,
                limit=limit,
            )


def test_task_directory_identity_is_independent_of_selection(tmp_path: Path) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        [_task("first"), _task("selected")],
    )

    all_paths = convert_dataset(
        input_path,
        tmp_path / "all",
        dataset_name=_DATASET_NAME,
    )
    [selected_path] = convert_dataset(
        input_path,
        tmp_path / "selected",
        dataset_name=_DATASET_NAME,
        task_ids=["selected"],
    )

    assert selected_path.name.endswith("-selected")
    all_selected_path = next(
        path for path in all_paths if path.name.endswith("-selected")
    )
    assert selected_path.name == all_selected_path.name
    assert _files(selected_path) == _files(all_selected_path)


def test_existing_output_is_refused_and_preserved(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [_task("new")])
    output_dir = tmp_path / "dataset"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.txt"
    sentinel.write_text("keep me", encoding="utf-8")

    with pytest.raises(AdapterError, match="already exists"):
        convert_dataset(
            input_path,
            output_dir,
            dataset_name=_DATASET_NAME,
        )

    assert _files(output_dir) == {"sentinel.txt": b"keep me"}


def test_overwrite_refuses_symlink_output_and_preserves_target(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [_task("new")])
    target = tmp_path / "target"
    target.mkdir()
    sentinel = target / "sentinel.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    output_path = tmp_path / "dataset"
    output_path.symlink_to(target, target_is_directory=True)

    with pytest.raises(AdapterError, match="symbolic link"):
        convert_dataset(
            input_path,
            output_path,
            dataset_name=_DATASET_NAME,
            overwrite=True,
        )

    assert output_path.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep me"


def test_overwrite_preserves_output_during_preparation_and_prunes_old_content(
    tmp_path: Path,
) -> None:
    first_input = _write_export(tmp_path / "first.json", [_task("first")])
    invalid_input = _write_export(
        tmp_path / "invalid.json",
        [_task("invalid", with_checks=False)],
    )
    replacement_input = _write_export(
        tmp_path / "replacement.json",
        [_task("replacement")],
    )
    output_dir = tmp_path / "dataset"
    [first_path] = convert_dataset(
        first_input,
        output_dir,
        dataset_name=_DATASET_NAME,
    )
    stale = output_dir / "stale.txt"
    stale.write_text("remove me", encoding="utf-8")
    original_files = _files(output_dir)

    with pytest.raises(AdapterError, match="invalid verifier"):
        convert_dataset(
            invalid_input,
            output_dir,
            dataset_name=_DATASET_NAME,
            overwrite=True,
        )
    assert _files(output_dir) == original_files

    [replacement_path] = convert_dataset(
        replacement_input,
        output_dir,
        dataset_name=_DATASET_NAME,
        overwrite=True,
    )
    assert not first_path.exists()
    assert not stale.exists()
    assert set(output_dir.iterdir()) == {
        output_dir / "dataset.toml",
        replacement_path,
    }


def test_cli_exposes_standard_harbor_adapter_options() -> None:
    result = CliRunner().invoke(app, ["convert", "--help"])

    assert result.exit_code == 0, result.output
    for option in ("--output-dir", "--overwrite", "--limit", "--task-ids"):
        assert option in result.output


def test_cli_forwards_selection_and_uses_dataset_default_output(
    tmp_path: Path,
    cli_runner,
    mock_publish_dataset_artifact,
) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        [
            _task("Task"),
            _task("followup"),
            _task("unused"),
        ],
    )

    with cli_runner.isolated_filesystem(temp_dir=tmp_path) as working_dir:
        output = Path(working_dir) / "harbor-datasets/partner/cli-contract"
        output.mkdir(parents=True)
        stale = output / "stale.txt"
        stale.write_text("replace me")
        result = cli_runner.invoke(
            app,
            [
                "convert",
                str(input_path),
                "--dataset-name",
                _DATASET_NAME,
                "--domain",
                _DOMAIN.name,
                "--domain-module",
                f"{__name__}:_DOMAIN_REGISTRY",
                "--task-ids",
                "Task",
                "--task-id",
                "followup",
                "--task-id",
                "unused",
                "--limit",
                "2",
                "--overwrite",
                "--entity",
                "test-entity",
                "--project",
                "test-project",
                "--wandb",
            ],
        )

    assert result.exit_code == 0, result.output
    assert not stale.exists()
    tasks = [Task(path) for path in output.iterdir() if path.is_dir()]
    assert {task.config.metadata["task_id"] for task in tasks} == {"Task", "followup"}
    mock_publish_dataset_artifact.assert_called_once()
    args, options = mock_publish_dataset_artifact.call_args
    assert args == (output,)
    assert options["source"] == input_path
    assert options["entity"] == "test-entity"
    assert options["project"] == "test-project"
    assert options["config"]["task_ids"] == ["Task", "followup", "unused"]
    assert options["config"]["limit"] == 2
    assert options["config"]["overwrite"] is True
    assert "W&B run: https://wandb.example.test/conversion" in result.output


def test_cli_reports_wandb_publication_error(
    tmp_path, cli_runner, mock_publish_dataset_artifact
):
    input_path = _write_export(tmp_path / "input.json", [_task("Task")])
    output_dir = tmp_path / "converted"
    mock_publish_dataset_artifact.side_effect = CommError("W&B unavailable")

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            _DOMAIN.name,
            "--domain-module",
            f"{__name__}:_DOMAIN_REGISTRY",
            "--output-dir",
            str(output_dir),
            "--wandb",
        ],
    )

    assert result.exit_code == 1
    assert "W&B unavailable" in result.output
    assert (output_dir / "dataset.toml").is_file()
    assert isinstance(result.exception, SystemExit)
    mock_publish_dataset_artifact.assert_called_once()
    [task_dir] = [path for path in output_dir.iterdir() if path.is_dir()]
    assert Task(task_dir).config.metadata["task_id"] == "Task"


@pytest.mark.parametrize("output_flag", ["--output-dir", "-o"])
def test_cli_accepts_output_directory_aliases(
    output_flag: str, tmp_path: Path, cli_runner
) -> None:
    input_path = _write_export(tmp_path / "input.json", [_task("Task")])
    output_dir = tmp_path / "custom-output"

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            _DOMAIN.name,
            "--domain-module",
            f"{__name__}:_DOMAIN_REGISTRY",
            output_flag,
            str(output_dir),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "dataset.toml").is_file()
    [task_dir] = [path for path in output_dir.iterdir() if path.is_dir()]
    assert Task(task_dir).config.metadata["task_id"] == "Task"


def test_cli_skips_publication_by_default(
    tmp_path, cli_runner, mock_publish_dataset_artifact
):
    input_path = _write_export(tmp_path / "input.json", [_task("Task")])
    output_dir = tmp_path / "converted"

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            _DOMAIN.name,
            "--domain-module",
            f"{__name__}:_DOMAIN_REGISTRY",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    [task_dir] = [path for path in output_dir.iterdir() if path.is_dir()]
    assert Task(task_dir).config.metadata["task_id"] == "Task"
    mock_publish_dataset_artifact.assert_not_called()


def test_cli_converts_without_wandb_sdk(tmp_path, cli_runner, monkeypatch):
    input_path = _write_export(tmp_path / "input.json", [_task("Task")])
    output_dir = tmp_path / "converted"
    # Simulate an installation without the optional wandb extra.
    # nosemgrep: test-implementation-patch
    monkeypatch.setitem(sys.modules, "wandb", None)

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            _DOMAIN.name,
            "--domain-module",
            f"{__name__}:_DOMAIN_REGISTRY",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "dataset.toml").is_file()


def test_cli_rejects_wandb_without_sdk_before_conversion(
    tmp_path, cli_runner, monkeypatch
):
    input_path = _write_export(tmp_path / "input.json", [_task("Task")])
    output_dir = tmp_path / "converted"
    # Simulate an installation without the optional wandb extra.
    # nosemgrep: test-implementation-patch
    monkeypatch.setitem(sys.modules, "wandb", None)

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            _DOMAIN.name,
            "--domain-module",
            f"{__name__}:_DOMAIN_REGISTRY",
            "--output-dir",
            str(output_dir),
            "--wandb",
        ],
    )

    assert result.exit_code == 2
    assert "nemo-memory-datasets[wandb]" in result.output
    assert not output_dir.exists()


def test_cli_rejects_symlink_output_and_preserves_target(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [_task("new")])
    target = tmp_path / "target"
    target.mkdir()
    sentinel = target / "sentinel.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    output_dir = tmp_path / "dataset"
    output_dir.symlink_to(target, target_is_directory=True)

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--domain",
            "alien-greenhouse",
            "--output-dir",
            str(output_dir),
            "--overwrite",
        ],
    )

    assert result.exit_code == 1
    assert "symbolic link" in result.output
    assert output_dir.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep me"


def test_cli_rejects_non_positive_limit(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", [])

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(input_path),
            "--dataset-name",
            _DATASET_NAME,
            "--limit",
            "0",
        ],
    )

    assert result.exit_code == 2
    assert "--limit" in result.output
