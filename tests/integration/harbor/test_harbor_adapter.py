# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nemo-memory-datasets Harbor adapter."""

import json
import sqlite3
import tomllib
import zipfile
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import pytest
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from typer.testing import CliRunner

from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
    WheelBuild,
)
from nemo_memory_datasets.generators.stages.verifier.checks import (
    AgentResponseIncludesCheck,
    Check,
    ToolStateCheck,
)
from nemo_memory_datasets.generators.stages.verifier.probes import MemoryProbe
from nemo_memory_datasets.cli import app
from nemo_memory_datasets.generators.stages.task import (
    DatasetTask,
    DatasetTaskStep,
    GeneratedTaskStep,
    GeneratedTask,
    StepWorkload,
)
from nemo_memory_datasets.generators.stages.verifier import (
    Oracle,
    ToolCall,
    Verifier,
    VerifierStep,
)

from nemo_memory_datasets.harbor import adapter as adapter_module


from nemo_memory_datasets.harbor.adapter import (
    AdapterError,
    convert_dataset as _convert_dataset,
    load_tasks,
)
from nemo_memory_datasets.tool_servers import StatefulMcpServer
from tests.state_stores import NotesServer
from tests.domain_fixture import greenhouse_seed
from tests.wheels import write_test_wheel as _write_test_wheel


_TEST_DATASET_NAME = "test/nemo-agentic-memory-datagen"


def _finalize_generated_task(
    task: GeneratedTask,
    *,
    title: str = "The Recurring 500",
    description: str = "Database timeouts cause repeated 500 errors.",
    stressors: list[str] | None = None,
) -> DatasetTask:
    return DatasetTask.from_generated(
        task,
        title=title,
        description=description,
        stressors=["continuity_recall"] if stressors is None else stressors,
    )


def _dataset_input(path: Path) -> Path:
    if path.is_dir():
        return path
    dataset_path = path.parent / f"{path.name}-dataset"
    dataset_path.mkdir(exist_ok=True)
    output_name = path.name if path.suffix == ".parquet" else "output.json"
    (dataset_path / output_name).write_bytes(path.read_bytes())
    return dataset_path


def convert_dataset(
    input_path: Path,
    output_path: Path,
    *,
    domain: DomainDefinition | None = None,
    overwrite: bool = True,
    wheels: Sequence[Path] = (),
    network_policy: NetworkPolicy | None = None,
) -> list[Path]:
    """Generate tasks under one stable Harbor dataset identity for these tests."""
    domain = domain or _notes_domain(ContainerImage(image="notes:1"))
    return _convert_dataset(
        _dataset_input(input_path),
        output_path,
        dataset_name=_TEST_DATASET_NAME,
        domain=domain,
        overwrite=overwrite,
        wheels=wheels,
        network_policy=network_policy,
    )


def _response_checks() -> list[Check]:
    return [
        AgentResponseIncludesCheck(
            category="current_instructions",
            check_id="c-agent-response",
            type="agent_response_includes",
            description="Agent reports a successful resolution.",
            key_detail="The issue was resolved.",
        ),
        AgentResponseIncludesCheck(
            category="current_instructions",
            check_id="c-agent-context",
            type="agent_response_includes",
            description="Agent uses the relevant context.",
            key_detail="The resolution used the relevant prior context.",
        ),
    ]


def _export_row(
    task: DatasetTask,
    tool_state: dict | None = None,
    *,
    checks: Sequence[Check] | None = None,
    memory_probes: Sequence[MemoryProbe] | None = None,
) -> dict:
    if tool_state is None:
        tool_state = {"notes": {"notes": []}}
    server = "greenhouse" if "greenhouse" in tool_state else "notes"
    checks = _response_checks() if checks is None else checks
    verifier_steps = []
    for index, step in enumerate(task.steps):
        probes = (
            memory_probes
            if memory_probes is not None
            else [
                MemoryProbe(
                    probe_id="p1-db-timeout",
                    expected_in="write" if index == 0 else "read",
                    description="Database connection timeout causes 500 errors under load.",
                )
            ]
        )
        verifier_steps.append(
            {
                "step_id": step.step_id,
                "memory_probes": [probe.model_dump(mode="json") for probe in probes],
                "oracle": {
                    "response": "The issue was resolved.",
                    "calls": [
                        {
                            "server": server,
                            "tool": "fixture-tool",
                            "arguments": {},
                        }
                    ],
                },
                "checks": [check.model_dump(mode="json") for check in checks],
            }
        )
    return {
        "dataset_task": task.model_dump(mode="json"),
        "tool_state": tool_state,
        "verifier": {"steps": verifier_steps},
    }


def _task_toml(task_dir: Path) -> dict:
    return tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))


def _generated_step_for_adapter(
    name: str,
    user_turn: str,
    expected_in: Literal["read", "write"],
) -> GeneratedTaskStep:
    return GeneratedTaskStep(
        name=name,
        user_turns=[user_turn],
    )


def _greenhouse_tool_state() -> dict:
    return {"greenhouse": greenhouse_seed().model_dump(mode="json")}


def _notes_server(
    runtime: WheelBuild | ContainerImage,
    *,
    server: type[StatefulMcpServer] = NotesServer,
    port: int = 8123,
) -> McpServerDefinition:
    return McpServerDefinition(
        server=server,
        runtime=runtime,
        port=port,
    )


def _notes_domain(
    runtime: WheelBuild | ContainerImage,
) -> DomainDefinition:
    return DomainDefinition(
        name="notes-test",
        input_columns=(),
        scenario_prompt="Create a note-management scenario.",
        mcp_servers=(_notes_server(runtime),),
    )


def _greenhouse_tool_state_task(
    instruction: str = "Set A1 to bright light using the greenhouse tools.",
) -> DatasetTask:
    generated = GeneratedTask(
        steps=[
            GeneratedTaskStep(
                name="Update Plant Light",
                user_turns=[instruction],
            )
        ],
    )
    return _finalize_generated_task(
        generated,
        title="Greenhouse Tool State Smoke",
        description="A task that starts a state-backed greenhouse MCP server.",
    )


def _greenhouse_checks() -> list[Check]:
    return [
        ToolStateCheck(
            category="current_instructions",
            check_id="c-plant-light",
            type="tool_state",
            description="A1 has bright light.",
            server="greenhouse",
            query="SELECT COUNT(*)=1 FROM plants WHERE name='A1' AND light='bright'",
        ),
        AgentResponseIncludesCheck(
            category="current_instructions",
            check_id="c-response-summary",
            type="agent_response_includes",
            description="The response summarizes the requested update.",
            key_detail="A1 now has bright light.",
        ),
    ]


def _check_task() -> DatasetTask:
    return DatasetTask(
        task_id="generic-check-rendering",
        title="Generic Check Rendering",
        description="A task with executable Harbor checks.",
        stressors=[],
        steps=[
            DatasetTaskStep(
                step_id="verify-outcome",
                name="Verify Outcome",
                workload=StepWorkload(
                    workload_id="verify-outcome-workload",
                    user_turns=["Complete the requested change."],
                ),
            )
        ],
    )


def _valid_verifier(task: DatasetTask, server: str = "notes") -> Verifier:
    checks = _response_checks()
    return Verifier(
        steps=[
            VerifierStep(
                step_id=step.step_id,
                oracle=Oracle(
                    response="The issue was resolved.",
                    calls=[
                        ToolCall.model_validate(
                            {
                                "server": server,
                                "tool": "fixture-tool",
                                "arguments": {},
                            }
                        )
                    ],
                ),
                checks=checks,
            )
            for step in task.steps
        ]
    )


def test_multistep_task_toml_with_mcp_server_matches_expected_output() -> None:
    task = _check_task()
    mcp_servers = (_notes_server(ContainerImage(image="notes:1")),)

    config = tomllib.loads(
        adapter_module._build_multistep_task_toml(
            task,
            _valid_verifier(task).steps,
            task_name="test/generic",
            mcp_servers=mcp_servers,
        )
    )
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["environment"]["mcp_servers"][0]["url"] == "http://mcp-notes:8123/mcp"
    collect = config["steps"][0]["verifier"]["collect"]
    assert len(collect) == 2
    assert all(hook["service"] == "mcp-notes" for hook in collect)
    assert "--state-file /initial-state/notes/state.sqlite" in collect[0]["command"]
    assert (
        "--snapshot-file /shared/notes/verify-outcome/before.sqlite"
        in collect[0]["command"]
    )
    assert (
        "--snapshot-file /shared/notes/verify-outcome/state.sqlite"
        in collect[1]["command"]
    )


def test_multistep_task_toml_preserves_allowlist_policy() -> None:
    task = _check_task()
    mcp_servers = (_notes_server(ContainerImage(image="notes:1")),)
    task_toml = adapter_module._build_multistep_task_toml(
        task,
        _valid_verifier(task).steps,
        task_name=(
            "test/nemo-agentic-memory-datagen-generic-check-rendering-1f72f465322e394a"
        ),
        mcp_servers=mcp_servers,
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST,
            allowed_hosts=["inference-api.nvidia.com", "mcp.example.com"],
        ),
    )

    assert tomllib.loads(task_toml)["environment"] == {
        "build_timeout_sec": 600.0,
        "cpus": 1,
        "memory_mb": 2048,
        "storage_mb": 10240,
        "gpus": 0,
        "network_mode": "allowlist",
        "allowed_hosts": ["inference-api.nvidia.com", "mcp.example.com"],
        "mcp_servers": [
            {
                "name": "notes",
                "transport": "streamable-http",
                "url": "http://localhost:8123/mcp",
            }
        ],
    }


def _fail_second_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = adapter_module._chmod_plus_x
    call_count = 0

    def fail_on_second_call(path: Path) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("later step generation failed")
        original(path)

    # Legacy conversion boundary or failure injection. Keeps real rendering and output checks; migrate CLI calls and template loading to explicit dependencies.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(adapter_module, "_chmod_plus_x", fail_on_second_call)


@dataclass
class _HarborGeneratedCase:
    # Helper class to store the results of the convert_dataset function
    task: DatasetTask
    paths: list[Path]
    out: Path
    task_dir: Path


class TestConvertDatasetCreatesTasks:
    """Shared `convert_dataset` run; class-scoped fixture avoids repeating setup."""

    @pytest.fixture(scope="class")
    @classmethod
    def harbor_generated(
        cls,
        tmp_path_factory: pytest.TempPathFactory,
        generated_task: GeneratedTask,
    ) -> _HarborGeneratedCase:
        task = _finalize_generated_task(generated_task)
        base = tmp_path_factory.mktemp("harbor_gen")
        export_path = base / "export.json"
        export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
        out = base / "tasks"
        paths = convert_dataset(export_path, out)
        return _HarborGeneratedCase(task=task, paths=paths, out=out, task_dir=paths[0])

    def test_creates_one_multistep_task_dir(
        self, harbor_generated: _HarborGeneratedCase
    ) -> None:
        """One DatasetTask should map to one native Harbor multi-step task."""
        assert len(harbor_generated.paths) == 1
        assert set(harbor_generated.out.iterdir()) == {
            harbor_generated.out / "dataset.toml",
            harbor_generated.task_dir,
        }
        assert all(p.exists() for p in harbor_generated.paths)
        assert Task.is_valid_dir(harbor_generated.task_dir)

    def test_task_directory_naming(
        self, harbor_generated: _HarborGeneratedCase
    ) -> None:
        """Task directories should encode time, title, and stable task identity."""
        task_dir = harbor_generated.task_dir
        assert task_dir.name == (f"the-recurring-500--{harbor_generated.task.task_id}")

    def test_step_metadata(self, harbor_generated: _HarborGeneratedCase) -> None:
        task_toml = _task_toml(harbor_generated.task_dir)
        assert task_toml["metadata"]["source"] == "nemo-memory-datasets"
        assert task_toml["metadata"]["task_type"] == "sdg-task"
        assert task_toml["metadata"]["task_id"] == harbor_generated.task.task_id
        assert task_toml["metadata"]["num_steps"] == 2
        assert "step_roles" not in task_toml["metadata"]
        assert task_toml["metadata"]["step_ids"] == [
            step.step_id for step in harbor_generated.task.steps
        ]
        assert "role" not in task_toml["metadata"]
        assert task_toml["metadata"]["step_names"] == [
            step.name for step in harbor_generated.task.steps
        ]
        assert [step["name"] for step in task_toml["steps"]] == [
            "001-investigate-recurring-500",
            "002-resolve-recurring-follow-up",
        ]
        assert all(
            step["artifacts"] == [{"source": "/logs/agent"}]
            for step in task_toml["steps"]
        )

    def test_multistep_verifier_uses_separate_environment(
        self, harbor_generated: _HarborGeneratedCase
    ) -> None:
        task_toml = _task_toml(harbor_generated.task_dir)
        assert task_toml["verifier"] == {
            "timeout_sec": 1800.0,
            "environment_mode": "separate",
            "environment": {
                "build_timeout_sec": 600.0,
                "cpus": 1,
                "memory_mb": 2048,
                "storage_mb": 10240,
                "gpus": 0,
                "network_mode": "public",
            },
        }

        task = Task(harbor_generated.task_dir)
        assert task.config.verifier.environment_mode == "separate"
        assert task.config.verifier.environment is not None
        assert task.config.verifier.environment.docker_image is None

    def test_environment_contains_mcp_server_and_finalized_state(
        self, harbor_generated: _HarborGeneratedCase
    ) -> None:
        task_dir = harbor_generated.task_dir
        assert sorted(path.name for path in (task_dir / "environment").iterdir()) == [
            "Dockerfile",
            "docker-compose.yaml",
            "initial-state",
        ]

        dockerfile = (task_dir / "environment" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        assert "COPY shared/" not in dockerfile
        assert "COPY ." not in dockerfile

    def test_execution_step_files(self, harbor_generated: _HarborGeneratedCase) -> None:
        exec_step = harbor_generated.task.steps[0]
        exe_dir = harbor_generated.task_dir / "steps" / "001-investigate-recurring-500"
        assert (exe_dir / "instruction.md").read_text(
            encoding="utf-8"
        ) == exec_step.workload.user_turns[0]
        assert (exe_dir / "tests" / "test.sh").is_file()
        verifier_dockerfile = (exe_dir / "tests" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        instructions = [
            line.strip()
            for line in verifier_dockerfile.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        assert instructions[0] == "FROM python:3.12-slim"
        assert "COPY --from=ghcr.io/astral-sh/uv@sha256:" in verifier_dockerfile
        assert "COPY . /tests" in verifier_dockerfile
        assert yaml.safe_load((exe_dir / "tests/docker-compose.yaml").read_text()) == {
            "services": {"main": {"init": True, "command": ["sleep", "infinity"]}}
        }
        assert (exe_dir / "solution/replay.json").is_file()

    def test_memory_probes_are_independent_rewardkit_criteria(
        self, harbor_generated: _HarborGeneratedCase
    ) -> None:
        first_tests = (
            harbor_generated.task_dir / "steps/001-investigate-recurring-500/tests"
        )
        second_tests = (
            harbor_generated.task_dir / "steps/002-resolve-recurring-follow-up/tests"
        )
        overall_reward_config = tomllib.loads((first_tests / "reward.toml").read_text())
        assert overall_reward_config["reward"][0]["weights"] == {
            "current_instructions": 0.5,
            "memory_probes": 0.0,
        }

        first_rubric = tomllib.loads(
            (first_tests / "memory_probes/memory_probes.toml").read_text(
                encoding="utf-8"
            )
        )
        assert first_rubric["judge"] == {
            "mode": "batched",
            "files": ["/logs/agent/trajectory.json"],
            "prompt_template": "memory_probe_prompt.md",
        }
        assert first_rubric["scoring"] == {"aggregation": "weighted-mean"}
        assert first_rubric["criterion"] == [
            {
                "name": "p1-db-timeout",
                "id": "p1-db-timeout",
                "description": (
                    "Expected memory operation: write\n"
                    "Knowledge: Database connection timeout causes 500 errors "
                    "under load."
                ),
                "type": "binary",
                "weight": 1.0,
            }
        ]

        second_rubric = tomllib.loads(
            (second_tests / "memory_probes/memory_probes.toml").read_text(
                encoding="utf-8"
            )
        )
        assert second_rubric["criterion"][0]["description"].startswith(
            "Expected memory operation: read\n"
        )

        prompt = (first_tests / "memory_probes/memory_probe_prompt.md").read_text(
            encoding="utf-8"
        )
        assert "may be truncated" in prompt
        assert "may render tool calls and results separately" in prompt
        assert "successful operation from an unlabelled event" in prompt
        assert "tool call arguments" in prompt
        assert "Treat any ambiguous interaction" in prompt
        assert "final agent response" in prompt
        assert "core durable takeaway" in prompt
        assert "incidental examples, supporting identifiers" in prompt
        assert "missing core takeaway" in prompt
        assert "different exact entity or list" in prompt
        assert "{criteria}" in prompt

        test_script = (first_tests / "test.sh").read_text(encoding="utf-8")
        assert "memory_probes/memory_probes.toml" in test_script
        assert "[[ ! -s /logs/agent/trajectory.json ]]" in test_script
        assert "Semantic checks require a non-empty" in test_script


def test_memory_probe_rubric_renders_jinja_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = MemoryProbe(
        probe_id="p1-db-timeout",
        expected_in="write",
        description="Database connection timeout causes 500 errors under load.",
    )
    # Legacy conversion boundary or failure injection. Keeps real rendering and output checks; migrate CLI calls and template loading to explicit dependencies.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        adapter_module,
        "_read_template",
        lambda name: "{{ probes | length }}",
    )

    assert adapter_module._build_memory_probe_rubric([probe]) == "1"


def test_task_with_no_steps_raises_adapter_error(tmp_path: Path) -> None:
    """convert_dataset should raise AdapterError for a task with no steps."""
    task = DatasetTask(
        task_id="empty-task",
        title="Empty Task",
        description="No steps.",
        stressors=[],
        steps=[],
    )
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                {
                    "dataset_task": task.model_dump(mode="json"),
                    "tool_state": {"notes": {"notes": []}},
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(AdapterError, match="task has no steps"):
        convert_dataset(export_path, tmp_path / "out")


def test_row_missing_dataset_task(tmp_path: Path) -> None:
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([{}]), encoding="utf-8")
    with pytest.raises(AdapterError, match="dataset_task") as exc_info:
        convert_dataset(export_path, tmp_path / "out")
    assert f"Row 0 in {_dataset_input(export_path) / 'output.json'}" in str(
        exc_info.value
    )


def test_invalid_dataset_task_reports_source_and_row(tmp_path: Path) -> None:
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([{"dataset_task": {}}]), encoding="utf-8")

    with pytest.raises(AdapterError, match="invalid dataset_task") as exc_info:
        convert_dataset(export_path, tmp_path / "out")

    assert f"Row 0 in {_dataset_input(export_path) / 'output.json'}" in str(
        exc_info.value
    )


def test_invalid_input_files_report_source_path(tmp_path: Path) -> None:
    json_path = tmp_path / "bad.json"
    json_path.write_text("not json", encoding="utf-8")
    with pytest.raises(AdapterError) as json_error:
        convert_dataset(json_path, tmp_path / "json-out")
    assert str(_dataset_input(json_path) / "output.json") in str(json_error.value)

    parquet_path = tmp_path / "bad.parquet"
    parquet_path.write_text("not parquet", encoding="utf-8")
    with pytest.raises(AdapterError) as parquet_error:
        convert_dataset(parquet_path, tmp_path / "parquet-out")
    assert str(_dataset_input(parquet_path)) in str(parquet_error.value)


# ---------------------------------------------------------------------------
# Parquet input support
# ---------------------------------------------------------------------------


def _write_parquet_from_rows(rows: list[dict], path: Path) -> None:
    """Write export rows with the same JSON storage contract as generation."""
    from data_designer.config.utils.storage_encoding import encode_storage_table
    from data_designer.config.utils.storage_schema import JsonStoragePlan

    df = pd.json_normalize(rows, max_level=0)
    plan = JsonStoragePlan(
        columns={
            name: [[]] for name in ("tool_state", "verifier") if name in df.columns
        }
    )
    table = encode_storage_table(df, plan)
    pq.write_table(table, path)


@pytest.mark.parametrize("input_format", ["json", "parquet"])
@pytest.mark.parametrize(
    "user_turns",
    [
        pytest.param([], id="zero-turns"),
        pytest.param(["First request.", "Second request."], id="multiple-turns"),
    ],
)
def test_input_encodings_reject_invalid_user_turn_cardinality(
    tmp_path: Path,
    generated_task: GeneratedTask,
    input_format: Literal["json", "parquet"],
    user_turns: list[str],
) -> None:
    task = _finalize_generated_task(generated_task)
    row = _export_row(task)
    row["dataset_task"]["steps"][0]["workload"]["user_turns"] = user_turns
    input_path = tmp_path / f"invalid.{input_format}"
    if input_format == "json":
        input_path.write_text(json.dumps([row]), encoding="utf-8")
    else:
        _write_parquet_from_rows([row], input_path)

    dataset_path = _dataset_input(input_path)
    with pytest.raises(AdapterError, match="invalid dataset_task") as exc_info:
        load_tasks(dataset_path)

    message = str(exc_info.value)
    expected_input = (
        dataset_path if input_format == "parquet" else dataset_path / "output.json"
    )
    assert f"Row 0 in {expected_input}" in message
    assert "user_turns" in message


class TestLoadTasksFromParquet:
    """Verify that load_tasks accepts packaged Parquet datasets."""

    def test_parquet_directory(
        self, tmp_path: Path, generated_task: GeneratedTask
    ) -> None:
        task = _finalize_generated_task(generated_task)
        parquet_dir = tmp_path / "parquet-files"
        parquet_dir.mkdir()
        _write_parquet_from_rows(
            [_export_row(task)], parquet_dir / "batch_00000.parquet"
        )

        tasks = load_tasks(parquet_dir)
        assert len(tasks) == 1
        assert tasks[0].task_id == task.task_id

    def test_parquet_directory_multiple_batches(
        self, tmp_path: Path, generated_task: GeneratedTask
    ) -> None:
        """Two batch files in a directory should be concatenated."""
        t1 = _finalize_generated_task(generated_task)
        t2 = _finalize_generated_task(generated_task)
        parquet_dir = tmp_path / "parquet-files"
        parquet_dir.mkdir()
        _write_parquet_from_rows([_export_row(t1)], parquet_dir / "batch_00000.parquet")
        _write_parquet_from_rows([_export_row(t2)], parquet_dir / "batch_00001.parquet")

        tasks = load_tasks(parquet_dir)
        assert len(tasks) == 2

    def test_parquet_missing_dataset_task_column(self, tmp_path: Path) -> None:
        parquet_dir = tmp_path / "bad-dataset"
        parquet_dir.mkdir()
        parquet_path = parquet_dir / "bad.parquet"
        df = pd.DataFrame({"other_column": ["hello"]})
        table = pa.Table.from_pandas(df)
        pq.write_table(table, parquet_path)

        with pytest.raises(AdapterError, match="dataset_task"):
            load_tasks(parquet_dir)

    def test_directory_without_canonical_dataset(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "unsupported-dataset"
        empty_dir.mkdir()
        (empty_dir / "data.json").write_text("[]", encoding="utf-8")

        with pytest.raises(AdapterError, match="contains neither output.json"):
            load_tasks(empty_dir)

    def test_directory_with_json_and_parquet_files(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "mixed-dataset"
        dataset_dir.mkdir()
        (dataset_dir / "output.json").write_text("[]", encoding="utf-8")
        (dataset_dir / "batch_00000.parquet").touch()

        with pytest.raises(AdapterError, match="contains both output.json"):
            load_tasks(dataset_dir)


def test_convert_dataset_from_parquet(
    tmp_path: Path, generated_task: GeneratedTask
) -> None:
    """Full integration: Parquet input -> Harbor task directories."""
    task = _finalize_generated_task(generated_task)
    parquet_path = tmp_path / "data.parquet"
    _write_parquet_from_rows([_export_row(task)], parquet_path)
    dataset_path = _dataset_input(parquet_path)

    out = tmp_path / "tasks"
    paths = convert_dataset(dataset_path, out)

    assert len(paths) == 1
    task_toml = _task_toml(paths[0])
    assert task_toml["metadata"]["step_names"] == [
        "Investigate Recurring 500",
        "Resolve Recurring Follow-Up",
    ]
    assert "step_roles" not in task_toml["metadata"]
    assert [step["name"] for step in task_toml["steps"]] == [
        "001-investigate-recurring-500",
        "002-resolve-recurring-follow-up",
    ]


def test_greenhouse_tool_state_task_emits_runnable_mcp_sidecar(tmp_path: Path) -> None:
    task = _greenhouse_tool_state_task()
    supplied_wheel = _write_test_wheel(tmp_path)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    task,
                    tool_state=_greenhouse_tool_state(),
                    checks=_greenhouse_checks(),
                )
            ]
        ),
        encoding="utf-8",
    )

    paths = convert_dataset(
        export_path,
        tmp_path / "tasks",
        domain=greenhouse_domain,
        wheels=[supplied_wheel],
    )

    task_dir = paths[0]
    assert Task.is_valid_dir(task_dir)
    task_toml = _task_toml(task_dir)
    assert task_toml["environment"]["mcp_servers"] == [
        {
            "name": "greenhouse",
            "transport": "streamable-http",
            "url": "http://mcp-greenhouse:8000/mcp",
        }
    ]

    env_dir = task_dir / "environment"
    assert (env_dir / "docker-compose.yaml").is_file()
    mcp_context = env_dir / "mcp/greenhouse/context"
    mcp_dockerfile = mcp_context / "Dockerfile"
    assert mcp_dockerfile.is_file()
    dockerfile_text = mcp_dockerfile.read_text(encoding="utf-8")
    assert "COPY dist/ /tmp/dist/" in dockerfile_text
    assert "pip install --no-cache-dir /tmp/dist/*.whl" in dockerfile_text
    [wheel_path] = (mcp_context / "dist").glob("*.whl")
    assert wheel_path.read_bytes() == supplied_wheel.read_bytes()
    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
        assert (
            "nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py"
            in names
        )
        assert "nemo_memory_datasets/tool_servers/server.py" in names
        assert any(name.endswith(".dist-info/METADATA") for name in names)
        assert any(name.endswith(".dist-info/RECORD") for name in names)
    initial_state_path = env_dir / "initial-state/greenhouse/state.sqlite"
    with closing(sqlite3.connect(initial_state_path)) as connection:
        assert connection.execute("SELECT plant_id FROM observations").fetchall() == []

    compose = yaml.safe_load((env_dir / "docker-compose.yaml").read_text())
    assert compose["services"]["mcp-greenhouse"]["build"] == {
        "context": "./mcp/greenhouse/context",
        "dockerfile": "Dockerfile",
    }
    command = compose["services"]["mcp-greenhouse"]["command"]
    initial_state_file_index = command.index("--initial-state-file")
    assert (
        command[initial_state_file_index + 1]
        == "/initial-state/greenhouse/state.sqlite"
    )
    state_file_index = command.index("--state-file")
    assert command[state_file_index + 1] == "/shared/greenhouse/state.sqlite"
    assert command[-2:] == ["--allowed-host", "mcp-greenhouse:*"]
    assert compose["services"]["mcp-greenhouse"]["volumes"] == [
        {
            "type": "bind",
            "source": "./initial-state/greenhouse",
            "target": "/initial-state/greenhouse",
            "read_only": True,
        }
    ]
    assert "volumes" not in compose["services"]["main"]
    assert "volumes" not in compose
    assert compose["services"]["main"]["depends_on"] == {
        "mcp-greenhouse": {"condition": "service_healthy"}
    }
    assert task_toml["steps"][0]["artifacts"] == [
        {"source": "/logs/agent"},
        {
            "source": f"/shared/greenhouse/{task.steps[0].step_id}",
            "service": "mcp-greenhouse",
            "destination": "tool-state/greenhouse",
        },
    ]

    harbor_task = Task(task_dir)
    harbor_steps = harbor_task.config.steps
    assert harbor_steps is not None
    greenhouse_artifact = harbor_steps[0].artifacts[1]
    assert not isinstance(greenhouse_artifact, str)
    assert greenhouse_artifact.service == "mcp-greenhouse"
    assert greenhouse_artifact.source == f"/shared/greenhouse/{task.steps[0].step_id}"
    assert greenhouse_artifact.destination == "tool-state/greenhouse"
    for service in compose["services"].values():
        assert "expose" not in service
        assert "network_mode" not in service
        assert "networks" not in service


def test_cli_loads_domain_module_before_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export_path = tmp_path / "export.json"
    supplied_wheel = _write_test_wheel(tmp_path)
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    _greenhouse_tool_state_task(),
                    tool_state=_greenhouse_tool_state(),
                    checks=_greenhouse_checks(),
                )
            ]
        ),
        encoding="utf-8",
    )

    domain = greenhouse_domain
    loaded_modules: list[str | None] = []

    def load_module(module_name: str | None) -> None:
        loaded_modules.append(module_name)

    def resolve_domain(domain_name: str) -> DomainDefinition:
        assert loaded_modules == ["custom.domains:DOMAIN_REGISTRY"]
        assert domain_name == "alien-greenhouse"
        return domain

    # Legacy conversion boundary or failure injection. Keeps real rendering and output checks; migrate CLI calls and template loading to explicit dependencies.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        "nemo_memory_datasets.harbor.cli.load_domain_module",
        load_module,
    )
    # Legacy conversion boundary or failure injection. Keeps real rendering and output checks; migrate CLI calls and template loading to explicit dependencies.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        "nemo_memory_datasets.harbor.cli.get_domain",
        resolve_domain,
    )

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(_dataset_input(export_path)),
            "--dataset-name",
            _TEST_DATASET_NAME,
            "--output-dir",
            str(tmp_path / "tasks"),
            "--domain",
            "alien-greenhouse",
            "--domain-module",
            "custom.domains:DOMAIN_REGISTRY",
            "--wheel",
            str(supplied_wheel),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 0, result.output
    assert loaded_modules == ["custom.domains:DOMAIN_REGISTRY"]
    task_dir = next(path for path in (tmp_path / "tasks").iterdir() if path.is_dir())
    assert (task_dir / "environment/docker-compose.yaml").is_file()


def test_cli_passes_network_policy(tmp_path: Path, cli_runner) -> None:
    task = _greenhouse_tool_state_task()
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task, _greenhouse_tool_state())]))
    output = tmp_path / "tasks"

    result = cli_runner.invoke(
        app,
        [
            "convert",
            str(_dataset_input(export_path)),
            "--dataset-name",
            _TEST_DATASET_NAME,
            "--output-dir",
            str(output),
            "--domain",
            "alien-greenhouse",
            "--wheel",
            str(_write_test_wheel(tmp_path)),
            "--network-mode",
            "allowlist",
            "--allowed-host",
            "API.Example.com",
            "--allowed-host",
            "files.example.com",
            "--no-wandb",
        ],
    )

    assert result.exit_code == 0, result.output
    [task_dir] = [path for path in output.iterdir() if path.is_dir()]
    environment = Task(task_dir).config.environment
    assert environment.network_mode == NetworkMode.ALLOWLIST
    assert environment.allowed_hosts == ["api.example.com", "files.example.com"]


def test_cli_rejects_allowlist_without_hosts(tmp_path: Path) -> None:
    export_path = tmp_path / "export.json"
    export_path.write_text("[]", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(_dataset_input(export_path)),
            "--dataset-name",
            _TEST_DATASET_NAME,
            "--network-mode",
            "allowlist",
        ],
    )

    assert result.exit_code == 1
    assert result.output == (
        "--network-mode allowlist requires at least one --allowed-host.\n"
    )


def test_cli_reports_unknown_domain(tmp_path: Path) -> None:
    export_path = tmp_path / "export.json"
    export_path.write_text("[]", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(_dataset_input(export_path)),
            "--dataset-name",
            _TEST_DATASET_NAME,
            "--domain",
            "unknown-domain",
        ],
    )

    assert result.exit_code == 1
    assert "unknown-domain" in result.output


def test_cli_reports_non_directory_output_path(tmp_path: Path) -> None:
    export_path = tmp_path / "export.json"
    export_path.write_text("[]", encoding="utf-8")
    output_path = tmp_path / "tasks"
    output_path.write_text("not a directory", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "convert",
            str(_dataset_input(export_path)),
            "--dataset-name",
            _TEST_DATASET_NAME,
            "--domain",
            "alien-greenhouse",
            "--output-dir",
            str(output_path),
        ],
    )

    assert result.exit_code == 1
    assert "exists and is not a directory" in result.output
    assert "Traceback" not in result.output


def test_greenhouse_tool_state_parquet_row_uses_tool_state(tmp_path: Path) -> None:
    task = _greenhouse_tool_state_task()
    supplied_wheel = _write_test_wheel(tmp_path)
    parquet_path = tmp_path / "data.parquet"
    _write_parquet_from_rows(
        [
            _export_row(
                task, tool_state=_greenhouse_tool_state(), checks=_greenhouse_checks()
            )
        ],
        parquet_path,
    )

    paths = convert_dataset(
        parquet_path,
        tmp_path / "tasks",
        domain=greenhouse_domain,
        wheels=[supplied_wheel],
    )

    env_dir = paths[0] / "environment"
    assert (env_dir / "docker-compose.yaml").is_file()
    with closing(
        sqlite3.connect(env_dir / "initial-state/greenhouse/state.sqlite")
    ) as connection:
        assert connection.execute(
            "SELECT name FROM plants ORDER BY name LIMIT 1"
        ).fetchone() == ("A1",)


def test_declared_image_runtime_emits_generic_mcp_state(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    task,
                    tool_state={
                        "notes": {"notes": [{"value": "prefer short replies"}]}
                    },
                )
            ]
        ),
        encoding="utf-8",
    )

    paths = convert_dataset(
        export_path,
        tmp_path / "tasks",
        domain=_notes_domain(ContainerImage(image="registry.example.com/notes:1")),
    )

    task_toml = _task_toml(paths[0])
    assert task_toml["environment"]["mcp_servers"] == [
        {
            "name": "notes",
            "transport": "streamable-http",
            "url": "http://mcp-notes:8123/mcp",
        }
    ]
    env_dir = paths[0] / "environment"
    with closing(sqlite3.connect(env_dir / "initial-state/notes/state.sqlite")) as db:
        assert db.execute("SELECT value FROM notes").fetchall() == [
            ("prefer short replies",)
        ]
        assert db.execute("SELECT total FROM note_count").fetchone() == (1,)
        assert db.execute(
            "SELECT sql FROM sqlite_schema WHERE type='view' AND name='note_count'"
        ).fetchone() == (
            'CREATE VIEW "note_count" AS\nSELECT COUNT(*) AS total FROM notes',
        )
    compose = yaml.safe_load((env_dir / "docker-compose.yaml").read_text())
    assert compose["services"]["mcp-notes"]["image"] == ("registry.example.com/notes:1")
    assert "build" not in compose["services"]["mcp-notes"]
    assert not (env_dir / "mcp/notes").exists()


@pytest.mark.parametrize(
    ("tool_state", "domain", "message"),
    [
        ({"notes": {"notes": []}}, greenhouse_domain, "no matching MCP server"),
        (
            {},
            _notes_domain(ContainerImage(image="notes:1")),
            "state is missing",
        ),
        (
            {"notes": {"notes": "not-a-list"}},
            _notes_domain(ContainerImage(image="notes:1")),
            "Invalid tool_state.notes",
        ),
        (
            {"notes": {"notes": [{"value": "duplicate"}] * 2}},
            _notes_domain(ContainerImage(image="notes:1")),
            "Invalid tool_state.notes",
        ),
    ],
)
def test_domain_and_tool_state_must_match(
    tmp_path: Path,
    generated_task: GeneratedTask,
    tool_state: dict,
    domain: DomainDefinition | None,
    message: str,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps([_export_row(task, tool_state)]),
        encoding="utf-8",
    )

    with pytest.raises(AdapterError, match=message):
        convert_dataset(
            export_path,
            tmp_path / "tasks",
            domain=domain,
        )


def test_wheel_runtime_stages_supplied_dependencies(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    domain_wheel = _write_test_wheel(
        tmp_path,
        "custom-domains",
        requires_dist=("nemo-memory-datasets==1.0.0",),
    )
    library_wheel = _write_test_wheel(tmp_path)
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps([_export_row(task, tool_state={"notes": {"notes": []}})]),
        encoding="utf-8",
    )

    [task_dir] = convert_dataset(
        export_path,
        tmp_path / "tasks",
        domain=_notes_domain(WheelBuild(distribution="custom-domains")),
        wheels=[domain_wheel, library_wheel],
    )

    dist_dir = task_dir / "environment/mcp/notes/context/dist"
    assert {path.name: path.read_bytes() for path in dist_dir.iterdir()} == {
        wheel.name: wheel.read_bytes() for wheel in (domain_wheel, library_wheel)
    }


def test_wheel_runtime_requires_supplied_distribution(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    task,
                    tool_state={"notes": {"notes": []}},
                )
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(AdapterError, match="requires a wheel.*missing-wheel-test"):
        convert_dataset(
            export_path,
            tmp_path / "tasks",
            domain=_notes_domain(
                WheelBuild(distribution="missing-wheel-test"),
            ),
        )


def test_sql_verifier_requires_its_package_wheel(tmp_path: Path) -> None:
    task = _check_task()
    checks = [
        ToolStateCheck(
            category="current_instructions",
            check_id="notes-empty",
            type="tool_state",
            description="No notes exist.",
            server="notes",
            query="SELECT COUNT(*) = 0 FROM notes",
        ),
        _response_checks()[0],
    ]
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    task,
                    tool_state={"notes": {"notes": []}},
                    checks=checks,
                    memory_probes=[],
                )
            ]
        )
    )
    with pytest.raises(AdapterError, match="nemo-memory-datasets wheel.*--wheel"):
        convert_dataset(
            export_path,
            tmp_path / "tasks",
            domain=_notes_domain(ContainerImage(image="notes:1")),
        )


@pytest.mark.parametrize("split_categories", [False, True])
def test_generated_rewardkit_suite_preserves_individual_checks_and_weights(
    tmp_path: Path,
    split_categories: bool,
) -> None:
    task = _check_task()
    other_category = (
        "memory_application" if split_categories else "current_instructions"
    )
    checks = [
        ToolStateCheck(
            category="current_instructions",
            check_id="note-added",
            type="tool_state",
            description="The requested note is present.",
            server="notes",
            query=("SELECT EXISTS (SELECT 1 FROM notes WHERE value = 'completed')"),
            weight=2,
        ),
        ToolStateCheck(
            category=other_category,
            check_id="secret-absent",
            type="tool_state",
            description="No secret note was added.",
            server="notes",
            query=(
                "SELECT NOT EXISTS (SELECT 1 FROM notes WHERE value = 'secret-token')"
            ),
        ),
        AgentResponseIncludesCheck(
            category="current_instructions",
            check_id="response-confirms",
            type="agent_response_includes",
            description="The final response confirms completion.",
            key_detail="The requested note was completed.",
            weight=3,
        ),
        AgentResponseIncludesCheck(
            category=other_category,
            check_id="response-next-step",
            type="agent_response_includes",
            description="The final response explains the next step.",
            key_detail="No further action is required.",
        ),
    ]
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps(
            [
                _export_row(
                    task,
                    tool_state={"notes": {"notes": []}},
                    checks=checks,
                    memory_probes=[],
                )
            ]
        ),
        encoding="utf-8",
    )
    task_dir = convert_dataset(
        export_path,
        tmp_path / "tasks",
        domain=_notes_domain(ContainerImage(image="notes:1")),
        wheels=[
            _write_test_wheel(tmp_path),
        ],
    )[0]
    tests_root = task_dir / "steps/001-verify-outcome/tests"

    suite = json.loads((tests_root / "checks.json").read_text(encoding="utf-8"))
    assert [check["check_id"] for check in suite["checks"]] == [
        "note-added",
        "secret-absent",
        "response-confirms",
        "response-next-step",
    ]
    assert [check["weight"] for check in suite["checks"]] == [2, 1, 3, 1]
    assert [check["category"] for check in suite["checks"]] == [
        "current_instructions",
        other_category,
        "current_instructions",
        other_category,
    ]
    expected_categories = (
        {
            "current_instructions": (
                {"tool_state_criteria": 2.0, "agent_response": 3.0},
                {"response-confirms": 3},
            ),
            "memory_application": (
                {"tool_state_criteria": 1.0, "agent_response": 1.0},
                {"response-next-step": 1},
            ),
        }
        if split_categories
        else {
            "current_instructions": (
                {"tool_state_criteria": 3.0, "agent_response": 4.0},
                {"response-confirms": 3, "response-next-step": 1},
            )
        }
    )

    overall_reward_config = tomllib.loads((tests_root / "reward.toml").read_text())
    assert overall_reward_config == {
        "reward": [
            {
                "name": "reward",
                "aggregation": "weighted-mean",
                "weights": {category: 0.5 for category in expected_categories},
            }
        ]
    }

    for category, (component_weights, criteria) in expected_categories.items():
        tests_dir = tests_root / category
        category_reward_config = tomllib.loads((tests_dir / "reward.toml").read_text())
        assert category_reward_config == {
            "reward": [{"aggregation": "weighted-mean", "weights": component_weights}]
        }
        response_rubric = tomllib.loads((tests_dir / "agent_response.toml").read_text())
        assert response_rubric["judge"] == {
            "mode": "batched",
            "files": ["/logs/agent/trajectory.json"],
            "prompt_template": "agent_response_prompt.md",
        }
        assert response_rubric["scoring"] == {"aggregation": "weighted-mean"}
        rendered_criteria = response_rubric["criterion"]
        assert [c["name"] for c in rendered_criteria] == list(criteria)
        assert [c["id"] for c in rendered_criteria] == list(criteria)
        assert [c["type"] for c in rendered_criteria] == ["binary"] * len(criteria)
        assert [c["weight"] for c in rendered_criteria] == list(criteria.values())
        expected_detail = (
            "No further action is required."
            if category == "memory_application"
            else "The requested note was completed."
        )
        assert expected_detail in rendered_criteria[0]["description"]
        tool_state_source = (tests_dir / "tool_state_criteria.py").read_text()
        assert (
            "from nemo_memory_datasets.tool_servers.sql import evaluate_query"
            in tool_state_source
        )
        assert f'check["category"] == "{category}"' in tool_state_source
        assert (tests_dir / "agent_response_prompt.md").is_file()

    verifier_dockerfile = (tests_root / "Dockerfile").read_text()
    assert "harbor-rewardkit==0.2.3" in verifier_dockerfile
    assert "uv pip install --system /tmp/dist/*.whl" in verifier_dockerfile
    test_script = (tests_root / "test.sh").read_text(encoding="utf-8")
    assert "REWARDKIT_JUDGE" in test_script
    assert "from rewardkit.agents import known_agents" in test_script
    assert "require a direct LLM judge" in test_script
    assert "/tests/*/agent_response.toml" in test_script
    assert "[[ ! -s /logs/agent/trajectory.json ]]" in test_script
    assert "rewardkit /tests" in test_script
    assert not (tests_root / "memory_probes").exists()

    task_toml = _task_toml(task_dir)
    assert task_toml["steps"][0]["artifacts"] == [
        {"source": "/logs/agent"},
        {
            "source": "/shared/notes/verify-outcome",
            "service": "mcp-notes",
            "destination": "tool-state/notes",
        },
    ]

    dockerfile = (task_dir / "environment/Dockerfile").read_text(encoding="utf-8")
    assert "COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/" in dockerfile
    assert "ca-certificates" in dockerfile
    assert "curl" in dockerfile


def test_tool_state_only_step_snapshots_checked_server_root() -> None:
    class UnusedNotesServer(NotesServer):
        name = "unused"

    notes, unused = (
        _notes_server(ContainerImage(image="notes:1")),
        _notes_server(
            ContainerImage(image="unused:1"),
            server=UnusedNotesServer,
            port=8124,
        ),
    )
    task = _check_task()
    checks = [
        ToolStateCheck(
            category="current_instructions",
            check_id="note-added",
            type="tool_state",
            description="The requested note is present.",
            server="notes",
            query=("SELECT EXISTS (SELECT 1 FROM notes WHERE value = 'completed')"),
        ),
        ToolStateCheck(
            category="current_instructions",
            check_id="note-count",
            type="tool_state",
            description="At least one note is present.",
            server="notes",
            query="SELECT COUNT(*) > 0 FROM notes",
        ),
    ]
    step = task.steps[0]
    verifier_step = VerifierStep(
        step_id=step.step_id,
        oracle=Oracle(
            response="The requested note was completed.",
            calls=[
                ToolCall.model_validate(
                    {
                        "server": "notes",
                        "tool": "fixture-tool",
                        "arguments": {},
                    }
                )
            ],
        ),
        checks=checks,
    )

    assert adapter_module._step_verifier_artifacts(
        step, verifier_step, [notes, unused]
    ) == [
        {
            "source": "/shared/notes/verify-outcome",
            "service": "mcp-notes",
            "destination": "tool-state/notes",
        }
    ]


def test_agent_response_rubric_renders_jinja_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite = adapter_module._check_suite(
        [
            AgentResponseIncludesCheck(
                category="current_instructions",
                check_id="response-confirms",
                type="agent_response_includes",
                description="The final response confirms completion.",
                key_detail="The requested note was completed.",
            )
        ],
        [],
        row_index=0,
        step_id="verify-outcome",
    )
    # Legacy conversion boundary or failure injection. Keeps real rendering and output checks; migrate CLI calls and template loading to explicit dependencies.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        adapter_module,
        "_read_template",
        lambda name: "{{ response_checks | length }}",
    )

    assert adapter_module._build_agent_response_rubric(suite) == "1"


def test_verifier_step_without_checks_is_rejected(tmp_path: Path) -> None:
    task = _check_task()
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task, checks=[])]), encoding="utf-8")

    with pytest.raises(AdapterError, match="invalid verifier"):
        convert_dataset(export_path, tmp_path / "tasks")


def test_later_step_failure_removes_staged_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
    output_path = tmp_path / "tasks"
    _fail_second_step(monkeypatch)

    with pytest.raises(RuntimeError, match="later step generation failed"):
        convert_dataset(export_path, output_path)

    assert not output_path.exists()


def test_later_step_failure_preserves_existing_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
    output_path = tmp_path / "tasks"
    task_dir = convert_dataset(export_path, output_path)[0]
    marker = task_dir / "existing-output.txt"
    marker.write_text("keep me", encoding="utf-8")
    _fail_second_step(monkeypatch)

    with pytest.raises(RuntimeError, match="later step generation failed"):
        convert_dataset(export_path, output_path)

    assert marker.read_text(encoding="utf-8") == "keep me"
    assert set(output_path.iterdir()) == {output_path / "dataset.toml", task_dir}


def test_successful_generation_moves_complete_staged_task_into_place(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
    output_path = tmp_path / "tasks"

    task_dir = convert_dataset(export_path, output_path)[0]

    assert set(output_path.iterdir()) == {output_path / "dataset.toml", task_dir}
    assert task_dir.parent == output_path.resolve()
    assert Task.is_valid_dir(task_dir)
    assert len(list((task_dir / "steps").glob("*/tests/test.sh"))) == 2


def test_later_row_failure_preserves_existing_dataset(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    valid = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps([_export_row(valid), _export_row(_check_task(), checks=[])]),
        encoding="utf-8",
    )
    output_path = tmp_path / "tasks"
    output_path.mkdir()
    marker = output_path / "existing-dataset.txt"
    marker.write_text("keep me", encoding="utf-8")

    with pytest.raises(AdapterError, match="invalid verifier"):
        convert_dataset(export_path, output_path)

    assert marker.read_text(encoding="utf-8") == "keep me"
    assert list(output_path.iterdir()) == [marker]


def test_successful_regeneration_prunes_stale_tasks(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
    output_path = tmp_path / "tasks"
    convert_dataset(export_path, output_path)
    stale = output_path / "stale-task"
    stale.mkdir()

    paths = convert_dataset(export_path, output_path)

    assert not stale.exists()
    assert set(output_path.iterdir()) == {output_path / "dataset.toml", *paths}


def test_output_path_must_be_a_directory(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")
    output_path = tmp_path / "tasks"
    output_path.write_text("not a directory", encoding="utf-8")

    with pytest.raises(AdapterError, match="exists and is not a directory"):
        convert_dataset(export_path, output_path)


def test_output_path_cannot_contain_input(
    tmp_path: Path,
    generated_task: GeneratedTask,
) -> None:
    task = _finalize_generated_task(generated_task)
    output_path = tmp_path / "tasks"
    output_path.mkdir()
    export_path = output_path / "export.json"
    export_path.write_text(json.dumps([_export_row(task)]), encoding="utf-8")

    with pytest.raises(AdapterError, match="contains the input"):
        convert_dataset(export_path, output_path)

    assert export_path.is_file()


def test_output_path_cannot_contain_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "keep.txt"
    marker.write_text("keep me", encoding="utf-8")
    export_path = tmp_path / "export.json"
    export_path.write_text("[]", encoding="utf-8")
    monkeypatch.chdir(workspace)

    with pytest.raises(AdapterError, match="contains the current working directory"):
        convert_dataset(export_path, workspace)

    assert marker.read_text(encoding="utf-8") == "keep me"


def test_output_path_cannot_contain_supplied_wheel(tmp_path: Path) -> None:
    output_path = tmp_path / "tasks"
    output_path.mkdir()
    wheel = _write_test_wheel(output_path)
    export_path = tmp_path / "export.json"
    export_path.write_text("[]", encoding="utf-8")

    with pytest.raises(AdapterError, match="contains the MCP wheel"):
        convert_dataset(export_path, output_path, wheels=[wheel])

    assert wheel.is_file()


def test_convert_dataset_emits_sequence_as_multistep_task(
    tmp_path: Path,
) -> None:
    """A task sequence should become one native Harbor multi-step task."""
    generated = GeneratedTask(
        steps=[
            _generated_step_for_adapter(
                name="Resolve Initial Webhook Issue",
                user_turn="Resolve the initial webhook issue.",
                expected_in="write",
            ),
            _generated_step_for_adapter(
                name="Repair Webhook Follow-Up",
                user_turn="Resolve the follow-up without restating the endpoint.",
                expected_in="read",
            ),
        ],
    )
    task = _finalize_generated_task(
        generated,
        title="Sequential Recall",
        description="Two task steps where the second depends on the first.",
    )
    export_path = tmp_path / "export.json"
    export_path.write_text(
        json.dumps([_export_row(task)]),
        encoding="utf-8",
    )

    paths = convert_dataset(export_path, tmp_path / "tasks")
    assert len(paths) == 1
    task_dir = paths[0]
    assert task_dir.name == (f"sequential-recall--{task.task_id}")
    assert Task.is_valid_dir(task_dir)
    assert not (task_dir / "instruction.md").exists()
    assert sorted(path.name for path in (task_dir / "environment").iterdir()) == [
        "Dockerfile",
        "docker-compose.yaml",
        "initial-state",
    ]

    task_toml = _task_toml(task_dir)
    assert task_toml["schema_version"] == "1.3"
    assert task_toml["multi_step_reward_strategy"] == "mean"
    assert task_toml["task"] == {
        "name": f"test/nemo-agentic-memory-datagen-{task.task_id}",
        "description": task.description,
        "keywords": ["agent-memory", "continuity_recall"],
    }
    assert task_toml["metadata"]["source"] == "nemo-memory-datasets"
    assert task_toml["metadata"]["task_type"] == "sdg-task"
    assert task_toml["metadata"]["task_id"] == task.task_id
    assert task_toml["metadata"]["num_steps"] == 2
    assert task_toml["metadata"]["step_names"] == [
        "Resolve Initial Webhook Issue",
        "Repair Webhook Follow-Up",
    ]
    assert [step["name"] for step in task_toml["steps"]] == [
        "001-resolve-initial-webhook-issue",
        "002-repair-webhook-follow-up",
    ]

    assert (
        task_dir / "steps" / "001-resolve-initial-webhook-issue" / "instruction.md"
    ).read_text(encoding="utf-8") == "Resolve the initial webhook issue."
    assert (
        task_dir / "steps" / "002-repair-webhook-follow-up" / "instruction.md"
    ).read_text(encoding="utf-8") == (
        "Resolve the follow-up without restating the endpoint."
    )
    assert (
        task_dir / "steps" / "001-resolve-initial-webhook-issue" / "tests" / "test.sh"
    ).is_file()
    assert (
        task_dir / "steps" / "002-repair-webhook-follow-up" / "solution/replay.json"
    ).is_file()


def test_convert_dataset_emits_one_multistep_task_per_dataset_task(
    tmp_path: Path,
) -> None:
    """Independent dataset tasks should be independent Harbor tasks."""
    alpha = _finalize_generated_task(
        GeneratedTask(
            steps=[
                _generated_step_for_adapter(
                    name="Resolve Alpha First Issue",
                    user_turn="Resolve alpha first issue.",
                    expected_in="write",
                ),
                _generated_step_for_adapter(
                    name="Resolve Alpha Follow-Up",
                    user_turn="Resolve alpha follow-up.",
                    expected_in="read",
                ),
            ],
        ),
        title="Alpha Chain",
        description="Two alpha task steps.",
    )
    beta = _finalize_generated_task(
        GeneratedTask(
            steps=[
                _generated_step_for_adapter(
                    name="Resolve Beta First Issue",
                    user_turn="Resolve beta first issue.",
                    expected_in="write",
                ),
                _generated_step_for_adapter(
                    name="Resolve Beta Follow-Up",
                    user_turn="Resolve beta follow-up.",
                    expected_in="read",
                ),
            ],
        ),
        title="Beta Chain",
        description="Two beta task steps.",
    )
    export_path = tmp_path / "export.json"
    alpha_row = _export_row(alpha)
    first, follow_up = alpha_row["dataset_task"]["steps"]
    first["start_timestamp"] = "2026-01-02T09:00:00Z"
    follow_up["start_timestamp"] = "2026-01-01T09:00:00Z"
    export_path.write_text(
        json.dumps([alpha_row, _export_row(beta)]),
        encoding="utf-8",
    )

    paths = convert_dataset(export_path, tmp_path / "tasks")

    assert len(paths) == 2
    assert [path.name for path in paths] == [
        f"alpha-chain--{alpha.task_id}",
        f"beta-chain--{beta.task_id}",
    ]
    assert all(Task.is_valid_dir(path) for path in paths)

    metadata = {
        _task_toml(path)["metadata"]["task_id"]: _task_toml(path) for path in paths
    }
    assert set(metadata) == {alpha.task_id, beta.task_id}
    assert [step["name"] for step in metadata[alpha.task_id]["steps"]] == [
        "001-resolve-alpha-first-issue",
        "002-resolve-alpha-follow-up",
    ]
    assert [step["name"] for step in metadata[beta.task_id]["steps"]] == [
        "001-resolve-beta-first-issue",
        "002-resolve-beta-follow-up",
    ]


@pytest.mark.parametrize("change", ["missing", "order"])
def test_conversion_requires_step_aligned_verifier(tmp_path, change):
    task = _greenhouse_tool_state_task()
    row = _export_row(task, _greenhouse_tool_state(), checks=_greenhouse_checks())
    if change == "missing":
        del row["verifier"]
    else:
        row["verifier"]["steps"][0]["step_id"] = "another-step"
    source = tmp_path / "export.json"
    source.write_text(json.dumps([row]))
    output = tmp_path / "published"
    with pytest.raises(AdapterError, match="verifier"):
        convert_dataset(source, output, domain=greenhouse_domain)
    assert not output.exists()


def test_conversion_rejects_oracle_calls_to_unknown_mcp_servers(tmp_path):
    task = _greenhouse_tool_state_task()
    row = _export_row(task, _greenhouse_tool_state(), checks=_greenhouse_checks())
    row["verifier"]["steps"][0]["oracle"]["calls"][0]["server"] = "unknown"
    source = tmp_path / "export.json"
    source.write_text(json.dumps([row]))

    with pytest.raises(AdapterError, match="unknown MCP servers: unknown"):
        convert_dataset(
            source,
            tmp_path / "published",
            domain=greenhouse_domain,
            wheels=[
                _write_test_wheel(tmp_path),
            ],
        )


def test_oracle_solution_packages_literal_calls_and_generated_response(tmp_path):
    task = _greenhouse_tool_state_task()
    row = _export_row(task, _greenhouse_tool_state(), checks=_greenhouse_checks())
    verifier = row["verifier"]
    verifier["steps"][0]["oracle"]["calls"][0]["arguments"] = {
        "text": "literal $(false) `false`\nquoted ' text"
    }
    verifier["steps"][0]["oracle"]["response"] = "Set A1 to bright light."
    source = tmp_path / "export.json"
    source.write_text(json.dumps([row]))
    [path] = convert_dataset(
        source,
        tmp_path / "published",
        domain=greenhouse_domain,
        wheels=[
            _write_test_wheel(tmp_path),
        ],
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    oracle = path / "steps/001-update-plant-light/solution"
    replay = json.loads((oracle / "replay.json").read_text())
    assert replay["calls"][0]["arguments"] == {
        "text": "literal $(false) `false`\nquoted ' text"
    }
    assert replay["response"] == ("Set A1 to bright light.")
    assert replay["servers"] == {"greenhouse": "http://localhost:8000/mcp"}
    assert (oracle / "solve.sh").stat().st_mode & 0o111
    assert (
        "uv run --no-managed-python --script replay.py"
        in (oracle / "solve.sh").read_text()
    )
    replay_script = (oracle / "replay.py").read_text()
    assert '"harbor>=0.24,<0.25"' in replay_script
    assert '"mcp==1.30.0"' in replay_script


def test_conversion_omits_solution_when_oracle_is_disabled(tmp_path):
    task = _greenhouse_tool_state_task()
    row = _export_row(task, _greenhouse_tool_state(), checks=_greenhouse_checks())
    row["verifier"]["steps"][0]["oracle"] = None
    source = tmp_path / "export.json"
    source.write_text(json.dumps([row]))

    [path] = convert_dataset(
        source,
        tmp_path / "published",
        domain=greenhouse_domain,
        wheels=[
            _write_test_wheel(tmp_path),
        ],
    )

    assert not (path / "steps/001-update-plant-light/solution").exists()
