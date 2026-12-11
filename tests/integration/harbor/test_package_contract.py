# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishing-contract tests for generated Harbor datasets."""

import json
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
from harbor.models.dataset.manifest import DatasetManifest
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.generators.stages.verifier.checks import (
    AgentResponseIncludesCheck,
)
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    DatasetTaskStep,
    StepWorkload,
)
from nemo_memory_datasets.harbor import adapter as adapter_module
from nemo_memory_datasets.harbor.adapter import (
    AdapterError,
    convert_dataset as _convert_dataset,
)
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
)


from tests.state_stores import ItemServer


_DATASET_NAME = "partner/memory-suite"


_DOMAIN = DomainDefinition(
    name="harbor-package-test",
    input_columns=(),
    scenario_prompt="Test.",
    mcp_servers=(
        McpServerDefinition(
            server=ItemServer,
            runtime=ContainerImage(image="test:1"),
        ),
    ),
)


def convert_dataset(input_path: Path, output_path: Path, **options) -> list[Path]:
    options.setdefault("domain", _DOMAIN)
    return _convert_dataset(input_path, output_path, **options)


def _task(
    task_id: str = "contract-task",
    *,
    title: str = "Publishing Contract",
) -> DatasetTask:
    return DatasetTask(
        task_id=task_id,
        title=title,
        description="A minimal task used to verify the Harbor package contract.",
        stressors=["continuity_recall"],
        steps=[
            DatasetTaskStep(
                step_id="complete-request",
                name="Complete Request",
                workload=StepWorkload(
                    workload_id="complete-request-workload",
                    user_turns=["Complete the requested change."],
                ),
            )
        ],
    )


def _write_export(path: Path, *tasks: DatasetTask) -> Path:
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
                                    AgentResponseIncludesCheck(
                                        category="current_instructions",
                                        check_id="c-request-complete",
                                        type="agent_response_includes",
                                        description="The response confirms completion.",
                                        key_detail="The requested change was completed.",
                                    ).model_dump(mode="json"),
                                    AgentResponseIncludesCheck(
                                        category="current_instructions",
                                        check_id="c-request-summary",
                                        type="agent_response_includes",
                                        description="The response summarizes completion.",
                                        key_detail="The change is complete.",
                                    ).model_dump(mode="json"),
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


def _convert(input_path: Path, output_path: Path) -> list[Path]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return convert_dataset(
            input_path,
            output_path,
            dataset_name=_DATASET_NAME,
        )


def _files_by_relative_path(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_sentinel_survives(
    input_path: Path,
    output_path: Path,
    action: Callable[[], object],
) -> None:
    sentinel = output_path / "sentinel.txt"
    output_path.mkdir()
    sentinel.write_text("keep me", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(AdapterError):
            action()

    assert input_path.exists()
    assert _files_by_relative_path(output_path) == {"sentinel.txt": b"keep me"}


def test_generated_dataset_matches_harbor_publishing_contract(tmp_path: Path) -> None:
    source_task = _task()
    input_path = _write_export(tmp_path / "input.json", source_task)
    output_path = tmp_path / "dataset"

    [task_dir] = _convert(input_path, output_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        task = Task(task_dir)
        manifest = DatasetManifest.from_toml_file(output_path / "dataset.toml")

    raw_config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    expected_name = "partner/memory-suite-contract-task"

    assert raw_config["schema_version"] == "1.3"
    assert raw_config["multi_step_reward_strategy"] == "mean"
    assert "version" not in raw_config
    assert "multi_step_reward_mode" not in raw_config
    assert raw_config["task"]["name"] == expected_name
    assert task.name == expected_name
    assert task.config.task is not None
    assert task.config.task.name == expected_name

    assert manifest.dataset.name == _DATASET_NAME
    assert len(manifest.tasks) == 1
    digest, _ = Packager.compute_content_hash(task_dir)
    assert manifest.tasks[0].name == task.name
    assert manifest.tasks[0].digest == f"sha256:{digest}"


def test_repeated_conversions_are_byte_for_byte_identical(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", _task())
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"

    first_paths = _convert(input_path, first_output)
    second_paths = _convert(input_path, second_output)

    assert [path.name for path in first_paths] == [path.name for path in second_paths]
    assert _files_by_relative_path(first_output) == _files_by_relative_path(
        second_output
    )


def test_invalid_dataset_name_does_not_replace_existing_output(tmp_path: Path) -> None:
    input_path = _write_export(tmp_path / "input.json", _task())
    output_path = tmp_path / "dataset"

    _assert_sentinel_survives(
        input_path,
        output_path,
        lambda: convert_dataset(
            input_path,
            output_path,
            dataset_name="missing-organization",
        ),
    )


def test_duplicate_source_task_id_does_not_replace_existing_output(
    tmp_path: Path,
) -> None:
    input_path = _write_export(
        tmp_path / "input.json",
        _task("duplicate-task", title="First"),
        _task("duplicate-task", title="Second"),
    )
    output_path = tmp_path / "dataset"

    _assert_sentinel_survives(
        input_path,
        output_path,
        lambda: convert_dataset(
            input_path,
            output_path,
            dataset_name=_DATASET_NAME,
            overwrite=True,
        ),
    )


def test_unknown_task_config_root_key_does_not_replace_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = _write_export(tmp_path / "input.json", _task())
    output_path = tmp_path / "dataset"
    read_template = adapter_module._read_template

    def read_template_with_unknown_root_key(name: str) -> str:
        template = read_template(name)
        if name == "task.toml.j2":
            return "unknown_root_key = true\n" + template
        return template

    # Injects an invalid consumer template to verify that failed conversion preserves existing output. Keep this scoped fault-injection exception.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        adapter_module,
        "_read_template",
        read_template_with_unknown_root_key,
    )
    _assert_sentinel_survives(
        input_path,
        output_path,
        lambda: convert_dataset(
            input_path,
            output_path,
            dataset_name=_DATASET_NAME,
            overwrite=True,
        ),
    )
