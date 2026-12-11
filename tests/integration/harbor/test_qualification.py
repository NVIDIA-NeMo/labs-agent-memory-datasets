# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check qualification with greenhouse state and packaged solutions."""

import asyncio
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import runpy
import shutil
import socket
import sqlite3
import threading
import time
from types import SimpleNamespace
import zipfile

import data_designer.config as dd
from data_designer.interface import DataDesigner, ResumeMode
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
import uvicorn
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)
from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseServer,
    GreenhouseStore,
)
from tests.domain_fixture import greenhouse_seed
from tests.wheels import write_test_wheel
from nemo_memory_datasets.generators.filtering import FilterSummary
from nemo_memory_datasets.generators.stages import qualification as stage
from nemo_memory_datasets.generators.stages.qualification.schemas import (
    CandidateReport,
    StepReport,
)
from nemo_memory_datasets.generators.stages.verifier.checks import CheckSuite
from nemo_memory_datasets.generators.stages.qualification import columns
from nemo_memory_datasets.generators.stages.qualification import (
    execution as qualification,
)
from nemo_memory_datasets.harbor import adapter
from nemo_memory_datasets.harbor.adapter import AdapterError, _load_rows
from nemo_memory_datasets.generators.stages.qualification.execution import (
    QualificationVerifier,
    evaluate_state,
)
from nemo_memory_datasets.metrics import build_quality_metrics, build_yield_metrics
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.tool_servers.state import snapshot_database


def suite_for(candidate, index=0):
    return CheckSuite.model_validate(
        {
            "state_files": [{"server": "greenhouse", "path": "/unused/state.sqlite"}],
            "checks": candidate["verifier"]["steps"][index]["checks"],
        }
    )


@pytest.fixture
def state(candidate, tmp_path):
    directory = tmp_path / "artifacts/tool-state/greenhouse"
    directory.mkdir(parents=True)
    path = directory / "state.sqlite"
    GreenhouseStore.materialize(path, candidate["tool_state"]["greenhouse"])
    snapshot_database(path, directory / "before.sqlite")
    return GreenhouseServer.from_state_file(path), tmp_path / "artifacts"


def test_later_step_uses_its_own_start_and_allows_preservation(candidate, state):
    server, artifacts = state
    before = server.store.path.with_name("before.sqlite")
    original = before.read_bytes()
    server.set_light(target_id(), "bright")
    first = evaluate_state(suite_for(candidate), artifacts)
    assert first["reason"] == "passed"
    assert [(check["initial"], check["final"]) for check in first["checks"]] == [
        (False, True),
        (True, True),
    ]
    assert before.read_bytes() == original
    snapshot_database(server.store.path, before)
    server.set_light(target_id(), "dim")
    second = evaluate_state(suite_for(candidate, 1), artifacts)
    assert second["reason"] == "passed"
    assert second["checks"][0]["initial"] is False
    snapshot_database(server.store.path, before)
    assert evaluate_state(suite_for(candidate, 2), artifacts)["reason"] == "passed"


@pytest.mark.parametrize(
    "case,reason",
    [
        ("wrong_outcome", "failed_check"),
        ("already_true", "outcome_already_true"),
        ("invalid_query", "invalid_check"),
    ],
)
def test_invalid_state_results_fail(candidate, state, case, reason):
    server, artifacts = state
    suite = suite_for(candidate)
    if case == "already_true":
        suite.checks[1].role = "outcome"
    elif case == "invalid_query":
        suite.checks[0].query = "SELECT missing FROM plants"
    if case != "wrong_outcome":
        server.set_light(target_id(), "bright")
    assert evaluate_state(suite, artifacts)["reason"] == reason


@pytest.mark.parametrize("with_outcome", [False, True])
@pytest.mark.parametrize("initial,final", [(True, True), (False, True), (True, False)])
def test_invariants_define_the_state_to_preserve(
    candidate, state, with_outcome, initial, final
):
    server, artifacts = state
    suite = suite_for(candidate)
    invariant = suite.checks[1]
    invariant.query = "SELECT stage = 'stored' FROM plants WHERE name = 'C2'"
    if not initial:
        with closing(sqlite3.connect(server.store.path)) as db, db:
            db.execute("UPDATE plants SET stage = 'seed' WHERE name = 'C2'")
    snapshot_database(server.store.path, server.store.path.with_name("before.sqlite"))
    with closing(sqlite3.connect(server.store.path)) as db, db:
        db.execute(
            "UPDATE plants SET stage = ? WHERE name = 'C2'",
            ("stored" if final else "seed",),
        )
    server.set_light(target_id(), "bright")
    if not with_outcome:
        suite.checks = [invariant]
    result = evaluate_state(suite, artifacts)
    assert result["reason"] == ("passed" if initial and final else "failed_check")
    recorded = next(
        check for check in result["checks"] if check["check_id"] == invariant.check_id
    )
    assert (recorded["initial"], recorded["final"]) == (initial, final)


@pytest.fixture
def live_server(state):
    server, _ = state
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        runner = uvicorn.Server(
            uvicorn.Config(server.app.streamable_http_app(), log_level="critical")
        )
        thread = threading.Thread(
            target=runner.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not runner.started and time.monotonic() < deadline:
                time.sleep(0.01)
            assert runner.started
            yield f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        finally:
            runner.should_exit = True
            thread.join(timeout=5)


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("unknown_tool", {}),
        (
            "set_light",
            {"plant_id": "00000000-0000-0000-0000-000000000000", "light": "bright"},
        ),
        (
            "set_light",
            {
                "plant_id": str(
                    next(p.id for p in greenhouse_seed().plants if p.name == "A1")
                ),
                "light": "ultraviolet",
            },
        ),
    ],
)
def test_live_replay_keeps_error_and_stops(
    candidate, state, live_server, tmp_path, tool, arguments
):
    script = Path(adapter.__file__).parent / "template/solution/replay.py"
    replay = runpy.run_path(str(script))["replay"]
    calls = [
        {"server": "greenhouse", "tool": tool, "arguments": arguments},
        {
            "server": "greenhouse",
            "tool": "set_light",
            "arguments": {"plant_id": str(target_id()), "light": "bright"},
        },
    ]
    with pytest.raises(Exception):
        asyncio.run(
            replay(
                plan={
                    "instruction": "Update access.",
                    "calls": calls,
                    "servers": {"greenhouse": live_server},
                    "response": "Done.",
                },
                trajectory_path=tmp_path / "trajectory.json",
            )
        )
    report = json.loads((tmp_path / "replay-result.json").read_text())
    assert (report["reason"], report["call_index"]) == ("tool_error", 1)
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert len(trajectory["steps"]) == 2
    assert trajectory["steps"][1]["observation"]["results"]
    assert (
        next(p for p in state[0].list_plants()["plants"] if p["name"] == "A1")["light"]
        == "dim"
    )


@pytest.mark.parametrize(
    "score,reason", [(1, "passed"), (0, "failed_check"), (None, "runtime_error")]
)
def test_response_scores_are_required(
    candidate, state, tmp_path, monkeypatch, score, reason
):
    server, artifacts = state
    server.set_light(target_id(), "bright")
    suite = suite_for(candidate)
    from nemo_memory_datasets.generators.stages.verifier.checks import (
        AgentResponseIncludesCheck,
    )

    suite.checks.append(
        AgentResponseIncludesCheck(
            category="current_instructions",
            type="agent_response_includes",
            check_id="response",
            description="Report the change.",
            key_detail="bright",
        )
    )
    tests = tmp_path / "tests"
    tests.mkdir(parents=True)
    (tests / "checks.json").write_text(suite.model_dump_json())
    paths = TrialPaths(trial_dir=tmp_path)
    paths.mkdir()
    (paths.agent_dir / "replay-result.json").write_text('{"status":"passed"}')

    async def verify(_self):
        scores = [{"name": "light", "value": 1}, {"name": "reserve", "value": 1}]
        if score is not None:
            scores.append({"name": "response", "id": "response", "value": score})
        # A rounded aggregate must not hide a failed or missing check.
        (paths.verifier_dir / "reward-details.json").write_text(
            json.dumps(
                {
                    "current_instructions": {
                        "components": [
                            {"name": "checks", "detail": {"criteria": scores}}
                        ]
                    }
                }
            )
        )
        return VerifierResult(rewards={"reward": 1})

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(qualification.HarborVerifier, "verify", verify)
    verifier = QualificationVerifier(
        task=SimpleNamespace(paths=SimpleNamespace(step_tests_dir=lambda _: tests)),
        trial_paths=paths,
        environment=SimpleNamespace(capabilities=SimpleNamespace(mounted=True)),
        step_name="step-1",
    )
    if score is None:
        with pytest.raises(RuntimeError, match="exactly one"):
            asyncio.run(verifier.verify())
    else:
        assert asyncio.run(verifier.verify()).rewards["qualification"] == score
    report = json.loads((paths.verifier_dir / "qualification.json").read_text())
    assert report["reason"] == reason
    assert report["status"] == (
        "error" if score is None else "accepted" if score == 1 else "rejected"
    )


def test_judge_uses_an_environment_reference(monkeypatch):
    setup = ModelSetup(
        provider=dd.ModelProvider(
            name="judge",
            endpoint="https://models.example.com/v1",
            provider_type="openai",
            api_key="TEST_JUDGE_KEY",
        ),
        model=dd.ModelConfig(alias="judge", model="test-model", provider="judge"),
    )
    monkeypatch.delenv("TEST_JUDGE_KEY", raising=False)
    with pytest.raises(ValueError, match="Set TEST_JUDGE_KEY"):
        qualification.judge_environment(setup)
    monkeypatch.setenv("TEST_JUDGE_KEY", "test-secret")
    environment = qualification.judge_environment(setup)
    assert environment["OPENAI_API_KEY"] == "${TEST_JUDGE_KEY}"
    assert environment["REWARDKIT_JUDGE"] == "openai/test-model"
    assert environment["OPENAI_BASE_URL"] == setup.provider.endpoint


@pytest.fixture
def wheels(tmp_path):
    return (write_test_wheel(tmp_path),)


def target_id():
    return next(plant.id for plant in greenhouse_seed().plants if plant.name == "A1")


def qualification_workflow(rows, tmp_path, wheels, concurrency=1, task_capacity=None):
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    seed = source / "output.json"
    seed.write_text(json.dumps(rows))
    run_path = tmp_path / "run"
    definition = stage.build_qualification_stage(
        domain=greenhouse_domain,
        wheels=wheels,
        harbor_judge_setup=None,
        run_path=run_path,
        concurrency=concurrency,
    )
    definition.builder.with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed)),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    designer = DataDesigner(artifact_path=tmp_path)
    designer.set_run_config(
        dd.RunConfig(
            max_in_flight_tasks=task_capacity or concurrency,
            buffer_size=2,
            max_concurrent_row_groups=3,
        )
    )
    workflow = designer.compose_workflow(name="run")
    workflow.add_stage(
        definition.name,
        definition.builder,
        num_records=len(rows),
        allow_empty=True,
        on_success=lambda path: stage.complete_qualification(
            path, [row["input_id"] for row in rows]
        ),
        on_success_version=stage.qualification_version(greenhouse_domain, wheels, None),
    )
    return workflow


def test_stage_filters_candidates_and_keeps_evidence(
    candidate, tmp_path, monkeypatch, wheels
):
    rejected = deepcopy(candidate)
    rejected["input_id"] = "input-2"

    async def qualify(row, directory, **kwargs):
        passed = row["input_id"] == "input-1"
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="accepted" if passed else "rejected",
            reason="passed" if passed else "tool_error",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", qualify)
    result = qualification_workflow([candidate, rejected], tmp_path, wheels).run()
    path = result.get_stage_output_path("qualification")
    assert pq.read_table(path).to_pylist()[0]["input_id"] == "input-1"
    assert (
        pq.read_table(path.parent / "rejected.parquet").to_pylist()[0]["input_id"]
        == "input-2"
    )
    summary = FilterSummary.model_validate_json(
        (path.parent / "summary.json").read_text()
    )
    assert (
        summary.evaluated_count,
        summary.accepted_count,
        summary.rejected_count,
    ) == (2, 1, 1)
    assert len(list((tmp_path / "run/evidence").glob("*/report.json"))) == 2


def test_workflow_reuses_qualification_and_reports_zero_yield(
    candidate, tmp_path, monkeypatch, wheels
):
    calls = []

    async def reject(row, directory, **kwargs):
        calls.append(row["input_id"])
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="rejected",
            reason="tool_error",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", reject)
    workflow = qualification_workflow([candidate], tmp_path, wheels)
    result = workflow.run()
    assert result.count_stage_output_records("qualification") == 0
    gate = build_quality_metrics(result).gates[0]
    assert (gate.accepted_count, gate.rejected_count) == (0, 1)
    assert build_yield_metrics(result)[1][-1].rejected_count == 1
    workflow.run(resume=ResumeMode.ALWAYS)
    assert calls == ["input-1"]


def test_runtime_failure_stops_stage(candidate, tmp_path, monkeypatch, wheels):
    rows = [dict(candidate, input_id=f"input-{index}") for index in range(3)]
    calls = []

    async def fail(row, directory, **kwargs):
        calls.append(row["input_id"])
        raise RuntimeError("Docker is unavailable.")

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", fail)
    with pytest.raises(RuntimeError, match="could not complete"):
        qualification_workflow(rows, tmp_path, wheels).run()
    results = pq.read_table(
        tmp_path / "run/stage-0-qualification/parquet-files"
    ).to_pylist()
    assert [row["qualification"]["status"] for row in results] == [
        "error",
        "not_run",
        "not_run",
    ]
    assert len(calls) == 1
    assert not list((tmp_path / "run").rglob("accepted.parquet"))
    assert len(list((tmp_path / "run/evidence").glob("*/report.json"))) == 3


@pytest.mark.parametrize("concurrency", [2, 6])
def test_trials_obey_concurrency_limit(
    candidate, tmp_path, monkeypatch, wheels, concurrency
):
    active = peak = 0
    all_started = asyncio.Event()

    async def qualify(row, directory, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == concurrency:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=5)
        await asyncio.sleep(0)
        active -= 1
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="accepted",
            reason="passed",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", qualify)
    rows = [
        dict(candidate, input_id=f"input-{index}")
        for index in range(2 * concurrency + 1)
    ]
    result = qualification_workflow(
        rows,
        tmp_path,
        wheels,
        concurrency=concurrency,
        task_capacity=concurrency + 3,
    ).run()
    assert peak == concurrency
    assert result.count_stage_output_records("qualification") == len(rows)


def test_runtime_failure_preserves_active_trials_and_step_evidence(
    candidate, tmp_path, monkeypatch, wheels
):
    calls = []
    both_started = asyncio.Event()

    async def qualify(row, directory, **kwargs):
        first = not calls
        calls.append(row["input_id"])
        if len(calls) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)
        if first:
            report = json.loads((directory / "report.json").read_text())
            report["steps"] = [{"step_id": "step-1", "status": "accepted"}]
            qualification._write_json(directory / "report.json", report)
            raise RuntimeError("Docker is unavailable.")
        await asyncio.sleep(0.02)
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="accepted",
            reason="passed",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", qualify)
    rows = [dict(candidate, input_id=f"input-{index}") for index in range(6)]
    with pytest.raises(RuntimeError, match="could not complete"):
        qualification_workflow(
            rows, tmp_path, wheels, concurrency=2, task_capacity=5
        ).run()
    results = pq.read_table(
        tmp_path / "run/stage-0-qualification/parquet-files"
    ).to_pylist()
    assert len(calls) == 2
    assert sorted(row["qualification"]["status"] for row in results) == [
        "accepted",
        "error",
        *(["not_run"] * 4),
    ]
    failed = next(row for row in results if row["qualification"]["status"] == "error")
    report = json.loads(
        (tmp_path / "run" / failed["qualification"]["report"]).read_text()
    )
    assert report["steps"] == [{"step_id": "step-1", "status": "accepted"}]
    assert len(list((tmp_path / "run/evidence").glob("*/report.json"))) == len(rows)
    assert not list((tmp_path / "run").rglob("accepted.parquet"))


def test_completion_refuses_missing_results(tmp_path):
    (tmp_path / "parquet-files").mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"input_id": "one"}]),
        tmp_path / "parquet-files/results.parquet",
    )
    with pytest.raises(RuntimeError, match="lost or repeated"):
        stage.complete_qualification(tmp_path, ["one", "two"])


def test_memory_conversion_matches_files_and_retains_all_artifacts(
    candidate, wheels, tmp_path
):
    from harbor.models.task.task import Task
    from nemo_memory_datasets.harbor.adapter import (
        convert_dataset,
        convert_records,
        _step_verifier_artifacts,
    )
    from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier
    from nemo_memory_datasets.generators.stages.task.schemas import DatasetTask

    candidate.pop("qualification", None)
    source = tmp_path / "source"
    source.mkdir()
    (source / "output.json").write_text(json.dumps([candidate]))
    options = dict(dataset_name="test/records", domain=greenhouse_domain, wheels=wheels)
    [file_task] = convert_dataset(source, tmp_path / "files", **options)
    [memory_task] = convert_records([candidate], tmp_path / "records", **options)
    assert Task(file_task).config == Task(memory_task).config
    assert {
        p.relative_to(file_task): p.read_bytes()
        for p in file_task.rglob("*")
        if p.is_file()
    } == {
        p.relative_to(memory_task): p.read_bytes()
        for p in memory_task.rglob("*")
        if p.is_file()
    }
    task = DatasetTask.model_validate(candidate["dataset_task"])
    verifier = Verifier.model_validate(candidate["verifier"])
    step = verifier.steps[0].model_copy(update={"checks": [], "memory_probes": []})
    assert (
        _step_verifier_artifacts(task.steps[0], step, greenhouse_domain.mcp_servers)
        == []
    )
    retained = _step_verifier_artifacts(
        task.steps[0], step, greenhouse_domain.mcp_servers, retain_all=True
    )
    assert retained[0] == {"source": "/logs/agent"}
    assert retained[1]["destination"] == "tool-state/greenhouse"


@pytest.mark.parametrize("format", ["json", "parquet"])
def test_standalone_qualify_preserves_input_reuses_and_requires_explicit_rerun(
    candidate,
    tmp_path,
    monkeypatch,
    wheels,
    format,
):
    from nemo_memory_datasets import qualification as command
    from nemo_memory_datasets import generation
    from nemo_memory_datasets.cli import app
    from typer.testing import CliRunner
    from data_designer.config.utils.io_helpers import read_parquet_dataset
    from data_designer.config.utils.storage_encoding import encode_storage_table
    from data_designer.config.utils.storage_schema import JsonStoragePlan
    import pandas as pd
    from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier

    source = tmp_path / "source"
    source.mkdir()
    candidate["qualification"] = {"status": "rejected", "score": 0, "reason": "old"}
    # Match the ordinary generated representation: validated seed defaults and
    # object-valued arguments for light changes and the later list call.
    definition = greenhouse_domain.mcp_servers[0]
    candidate["tool_state"][definition.name] = definition.seed_model.model_validate(
        candidate["tool_state"][definition.name]
    ).model_dump(mode="json")
    candidate["verifier"] = Verifier.model_validate(candidate["verifier"]).model_dump(
        mode="json"
    )
    candidate["verifier_checks"] = {
        "steps": [
            {"step_id": step["step_id"], "checks": step["checks"]}
            for step in candidate["verifier"]["steps"]
        ]
    }
    candidate["verifier_oracles"] = [
        step["oracle"] for step in candidate["verifier"]["steps"]
    ]
    if format == "json":
        (source / "output.json").write_text(json.dumps([candidate]))
    else:
        pq.write_table(
            encode_storage_table(
                pd.DataFrame([candidate]),
                JsonStoragePlan(
                    columns={
                        name: [[]]
                        for name in (
                            "tool_state",
                            "verifier_checks",
                            "verifier_oracles",
                            "verifier",
                        )
                    }
                ),
            ),
            source / "records.parquet",
        )
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    calls = []

    async def qualify(row, directory, **kwargs):
        assert row["tool_state"] == candidate["tool_state"]
        assert row["verifier"] == candidate["verifier"]
        assert row["verifier_checks"] == candidate["verifier_checks"]
        assert row["verifier_oracles"] == candidate["verifier_oracles"]
        qualification._write_json(directory / "input.json", row)
        calls.append(row["input_id"])
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="accepted",
            reason="passed",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", qualify)
    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(command, "_check_runtime", lambda *_: None)
    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        generation,
        "generate_dataset",
        lambda *_args, **_kwargs: pytest.fail("Generation must not run."),
    )
    output = tmp_path / "qualified"
    args = [
        "qualify",
        str(source),
        "--output-dir",
        str(output),
        "--domain",
        "alien-greenhouse",
        "--wheel",
        str(wheels[0]),
    ]
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    assert calls == ["input-1"]
    assert pq.read_table(output / "dataset").num_rows == 1
    saved = read_parquet_dataset(output / "dataset").to_dict(orient="records")[0]
    assert saved["verifier_checks"] == candidate["verifier_checks"]
    assert saved["verifier_oracles"] == candidate["verifier_oracles"]
    assert len(_load_rows(output / "dataset")) == 1
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert {p.name: p.read_bytes() for p in (output / "input").iterdir()} == original
    assert (
        json.loads((output / "metrics.json").read_text())["yield_metrics"]["overall"][
            "forwarded_count"
        ]
        == 1
    )
    assert runner.invoke(app, args + ["--concurrency", "2"]).exit_code == 1
    assert runner.invoke(app, args + ["--overwrite"]).exit_code == 0
    assert calls == ["input-1", "input-1"]
    with zipfile.ZipFile(wheels[0], "a") as archive:
        archive.writestr("changed.txt", "changed")
    assert runner.invoke(app, args).exit_code == 1
    assert len(calls) == 2


@pytest.mark.parametrize("legacy_dataset", [False, True])
def test_standalone_qualify_rejects_zero_yield_and_keeps_evidence(
    candidate, tmp_path, monkeypatch, wheels, legacy_dataset
):
    from nemo_memory_datasets import qualification as command
    from nemo_memory_datasets.cli import app
    from typer.testing import CliRunner

    source = tmp_path / "source"
    source.mkdir()
    original = json.dumps([candidate])
    (source / "output.json").write_text(original)
    calls = []

    async def reject(row, directory, **kwargs):
        calls.append(row["input_id"])
        return CandidateReport(
            input_id=row["input_id"],
            task_id=row["dataset_task"]["task_id"],
            status="rejected",
            reason="failed_check",
        )

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", reject)
    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(command, "_check_runtime", lambda *_: None)
    output = tmp_path / "qualified"
    options = dict(domain=greenhouse_domain, wheels=wheels)
    with pytest.raises(RuntimeError, match="No rows were accepted"):
        command.qualify_dataset(source, output, **options)
    assert not (output / "dataset").exists()
    filtered = output / "stage-0-qualification/filter"
    assert pq.read_table(filtered / "rejected.parquet").num_rows == 1
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["yield_metrics"]["overall"]["forwarded_count"] == 0
    reports = list((output / "evidence").glob("*/report.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["status"] == "rejected"
    assert (source / "output.json").read_text() == original
    assert (output / "input/output.json").read_text() == original

    if legacy_dataset:
        (output / "dataset").mkdir()
        shutil.copy2(filtered / "accepted.parquet", output / "dataset/records.parquet")

    args = [
        "qualify",
        str(source),
        "--output-dir",
        str(output),
        "--domain",
        "alien-greenhouse",
        "--wheel",
        str(wheels[0]),
    ]
    runner = CliRunner()
    for extra in ([], ["--overwrite"]):
        result = runner.invoke(app, args + extra)
        assert result.exit_code == 1, result.output
        assert "No rows were accepted" in result.output
        assert str(output) in result.output
        assert "Accepted dataset:" not in result.output
        assert calls == ["input-1"] * (2 if extra else 1)
    assert not (output / "dataset").exists()


def test_standalone_refuses_source_overwrite_and_invalid_runtime(
    candidate, tmp_path, wheels, monkeypatch
):
    from nemo_memory_datasets import qualification as command

    source = tmp_path / "source"
    source.mkdir()
    (source / "output.json").write_text(json.dumps([candidate]))
    options = dict(domain=greenhouse_domain, wheels=wheels)
    for output in [source, source / "child", tmp_path]:
        with pytest.raises((ValueError, AdapterError)):
            command.qualify_dataset(source, output, overwrite=True, **options)

    def unavailable(*_args, **_kwargs):
        raise OSError("Docker is unavailable.")

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(command.subprocess, "run", unavailable)
    with pytest.raises(ValueError, match="Docker"):
        command.qualify_dataset(source, tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()
    candidate["verifier"]["steps"][0]["checks"].append(
        {
            "category": "current_instructions",
            "type": "agent_response_includes",
            "check_id": "response",
            "description": "Report the light setting.",
            "key_detail": "bright",
        }
    )
    (source / "output.json").write_text(json.dumps([candidate]))
    with pytest.raises(ValueError, match="judge"):
        command.qualify_dataset(source, tmp_path / "out", **options)


def test_cancellation_retains_error_and_unstarted_evidence(
    candidate, tmp_path, monkeypatch, wheels
):
    async def cancel(*_args, **_kwargs):
        await asyncio.sleep(0.01)
        raise asyncio.CancelledError()

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(columns, "qualify_candidate", cancel)
    definition = stage.build_qualification_stage(
        domain=greenhouse_domain,
        wheels=wheels,
        harbor_judge_setup=None,
        run_path=tmp_path,
    )
    column = definition.builder.get_columns_of_type(dd.DataDesignerColumnType.CUSTOM)[0]

    async def run():
        return await asyncio.gather(
            column.generator_function(candidate),
            column.generator_function(dict(candidate, input_id="two")),
            return_exceptions=True,
        )

    cancelled, waiting = asyncio.run(run())
    assert isinstance(cancelled, asyncio.CancelledError)
    assert waiting["qualification"]["status"] == "not_run"
    reports = [
        json.loads(path.read_text())
        for path in (tmp_path / "evidence").glob("*/report.json")
    ]
    assert sorted(report["status"] for report in reports) == ["error", "not_run"]


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("tool", "tool_error"),
        ("timeout", "capacity_limit"),
        ("runtime", "runtime_error"),
        ("cancel", "runtime_error"),
        ("multiple", "runtime_error"),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_replay_records_and_propagates_failures(
    tmp_path, monkeypatch, failure, reason, wrapped
):
    script = Path(adapter.__file__).parent / "template/solution/replay.py"
    module = runpy.run_path(str(script))
    error = {
        "tool": module["ReplayError"]("tool_error", "Tool failed."),
        "timeout": TimeoutError("Trial timed out."),
        "runtime": RuntimeError("Connection failed."),
        "cancel": asyncio.CancelledError("Trial cancelled."),
        "multiple": ExceptionGroup(
            "Two failures", [ValueError("One"), RuntimeError("Two")]
        ),
    }[failure]
    raised = BaseExceptionGroup("MCP task group", [error]) if wrapped else error

    async def fail_connection(**_kwargs):
        raise raised

    replay = module["replay"]
    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setitem(
        replay.__globals__, "_initialize_server_connection", fail_connection
    )
    with pytest.raises(type(error)) as caught:
        asyncio.run(
            replay(
                plan={
                    "instruction": "List the plants.",
                    "servers": {"greenhouse": "unused"},
                    "calls": [
                        {
                            "server": "greenhouse",
                            "tool": "list_plants",
                            "arguments": {},
                        }
                    ],
                    "response": "Done.",
                },
                trajectory_path=tmp_path / "trajectory.json",
            )
        )
    assert caught.value is error
    report = json.loads((tmp_path / "replay-result.json").read_text())
    assert report["status"] == "failed"
    assert report["reason"] == reason
    assert report["error_type"] == type(error).__name__
    assert report["error"] == str(error)
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert len(trajectory["steps"]) == 1


@pytest.mark.parametrize(
    "case,status,reason",
    [
        ("missing_replay", "error", "runtime_error"),
        ("tool_error", "rejected", "tool_error"),
        ("runtime_error", "error", "runtime_error"),
        ("failed_check", "rejected", "failed_check"),
    ],
)
def test_verifier_records_early_failure(
    candidate, state, tmp_path, case, status, reason
):
    _, artifacts = state
    paths = TrialPaths(trial_dir=tmp_path)
    paths.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir(parents=True)
    (tests / "checks.json").write_text(suite_for(candidate).model_dump_json())
    if case != "missing_replay":
        (paths.agent_dir / "replay-result.json").write_text(
            json.dumps(
                {
                    "status": "passed" if case == "failed_check" else "failed",
                    "reason": case,
                    "error": "Execution failed.",
                }
            )
        )
    verifier = QualificationVerifier(
        task=SimpleNamespace(paths=SimpleNamespace(step_tests_dir=lambda _: tests)),
        trial_paths=paths,
        environment=SimpleNamespace(capabilities=SimpleNamespace(mounted=True)),
        step_name="step-1",
    )
    if status == "error":
        with pytest.raises(RuntimeError):
            asyncio.run(verifier.verify())
    else:
        assert asyncio.run(verifier.verify()).rewards["qualification"] == 0
    report = json.loads((paths.verifier_dir / "qualification.json").read_text())
    assert (report["status"], report["reason"]) == (status, reason)


@pytest.mark.parametrize(
    "case,status,reason",
    [
        ("invalid_candidate", "rejected", "invalid_candidate"),
        ("missing_oracle", "rejected", "missing_oracle"),
        ("preparation", "rejected", "invalid_candidate"),
        ("runtime", "error", "runtime_error"),
        ("cancel", "error", "runtime_error"),
    ],
)
def test_candidate_records_early_failure(
    candidate, tmp_path, monkeypatch, case, status, reason
):
    if case == "invalid_candidate":
        candidate["verifier"] = {}
    elif case == "missing_oracle":
        candidate["verifier"]["steps"][0]["oracle"] = None

    def prepare(*_args):
        if case == "preparation":
            raise AdapterError("Invalid task.")
        return tmp_path

    async def create(_config):
        if case == "cancel":
            raise asyncio.CancelledError("Trial cancelled.")
        raise RuntimeError("Trial failed.")

    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(qualification, "_prepare_task", prepare)
    # Replaces Docker, model inference, or trial startup while checking local qualification state and recovery. Add an explicit trial runner before removing these exceptions.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(qualification.Trial, "create", create)
    run = qualification.qualify_candidate(
        candidate,
        tmp_path,
        domain=greenhouse_domain,
        wheels=(),
        harbor_judge_setup=None,
    )
    if status == "error":
        with pytest.raises(
            asyncio.CancelledError if case == "cancel" else RuntimeError
        ):
            asyncio.run(run)
    else:
        result = asyncio.run(run)
        assert (result.status, result.reason) == (status, reason)
    report = json.loads((tmp_path / "report.json").read_text())
    assert (report["status"], report["reason"]) == (status, reason)
    assert all(step["status"] == "not_run" for step in report["steps"])


@pytest.mark.parametrize("recorded", [None, {"status": None, "reason": None}])
def test_incomplete_trial_is_an_error(tmp_path, recorded):
    paths = TrialPaths(trial_dir=tmp_path / "trial")
    paths.mkdir()
    if recorded is not None:
        qualification._write_json(
            paths.step_verifier_dir("step-1") / "qualification.json", recorded
        )
    result = SimpleNamespace(
        exception_info=None,
        step_results=[SimpleNamespace(step_name="step-1", exception_info=None)],
    )
    report = CandidateReport(
        input_id="input",
        task_id="task",
        status=None,
        reason=None,
        steps=[StepReport(step_id="step-1", status="not_run")],
    )
    with pytest.raises(RuntimeError, match="could not complete"):
        qualification._collect_trial_report(
            SimpleNamespace(paths=paths), result, report, tmp_path
        )
    assert report.steps[0].status == "error"
    assert report.steps[0].reason == "missing_evidence"


@pytest.mark.parametrize(
    "status", [None, "not_run", "running", "accepted", "rejected", "error"]
)
def test_report_round_trip_preserves_partial_evidence(tmp_path, status):
    evidence = {
        "input_id": "input",
        "task_id": "task",
        "status": status,
        "reason": None,
        "steps": [
            {
                "step_id": "step-1",
                "status": "error",
                "reason": "runtime_error",
                "replay": {"status": "passed", "call_index": 2},
                "checks": [{"check_id": "access", "initial": False}],
                "error": {
                    "exception_type": "RuntimeError",
                    "exception_message": "Failed.",
                },
            }
        ],
    }
    report = CandidateReport.model_validate(evidence)
    path = tmp_path / "report.json"
    qualification._write_json(path, report)
    assert json.loads(path.read_text()) == evidence
    assert CandidateReport.model_validate_json(path.read_text()) == report
    assert report.steps[0].checks == [{"check_id": "access", "initial": False}]


def test_report_rejects_invalid_saved_status_and_assignment():
    with pytest.raises(ValidationError, match="status"):
        CandidateReport.model_validate_json(
            '{"input_id":"input","task_id":"task","steps":[{"status":"unknown"}]}'
        )
    report = StepReport(status=None, reason=None)
    with pytest.raises(ValidationError, match="status"):
        report.status = "unknown"


def test_qualification_matches_evidence_to_source_steps(candidate, tmp_path, wheels):
    from harbor.models.task.task import Task
    from nemo_memory_datasets.generators.stages.verifier.schemas import Verifier

    steps = candidate["dataset_task"]["steps"]
    for step, day in zip(steps, (3, 2, 1), strict=True):
        step["start_timestamp"] = f"2026-01-0{day}T09:00:00Z"
    verifier = Verifier.model_validate(candidate["verifier"])
    task_path = qualification._prepare_task(
        candidate, verifier, tmp_path / "evidence", greenhouse_domain, wheels
    )
    emitted = Task(task_path).config.steps
    assert [step.name for step in emitted] == ["001-step-1", "002-step-2", "003-step-3"]
    for step, check_step in zip(emitted, verifier.steps, strict=True):
        assert step.min_reward == {"qualification": 1.0}
        assert [artifact.source for artifact in step.artifacts if artifact.service] == [
            f"/shared/greenhouse/{check_step.step_id}"
        ]
