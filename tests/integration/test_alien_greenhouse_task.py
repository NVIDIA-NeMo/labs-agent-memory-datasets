# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the published tutorial task with real greenhouse state and SQL checks."""

import json
from pathlib import Path
from uuid import UUID

import pytest

from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseServer,
)
from nemo_memory_datasets.tool_servers.sql import evaluate_query
from nemo_memory_datasets.tool_servers.state import snapshot_database

TASK = Path(__file__).resolve().parents[2] / "examples/alien-greenhouse/task"
STEPS = sorted((TASK / "steps").iterdir())


@pytest.fixture
def greenhouse(tmp_path):
    path = tmp_path / "state.sqlite"
    snapshot_database(TASK / "environment/initial-state/greenhouse/state.sqlite", path)
    return path, GreenhouseServer.from_state_file(path)


def replay(server, calls):
    for call in calls:
        arguments = dict(call["arguments"])
        if "plant_id" in arguments:
            arguments["plant_id"] = UUID(arguments["plant_id"])
        getattr(server, call["tool"])(**arguments)


def check_results(path, before, step):
    checks = json.loads((step / "tests/checks.json").read_text())["checks"]
    return {
        check["check_id"]: evaluate_query(path, check["query"], before=before)
        for check in checks
        if check["type"] == "tool_state"
    }


@pytest.mark.parametrize("reuse_light_settings", [False, True])
def test_task_accepts_reference_and_reused_light_settings(
    greenhouse, tmp_path, reuse_light_settings
):
    path, server = greenhouse
    for index, step in enumerate(STEPS):
        before = tmp_path / f"before-{index}.sqlite"
        snapshot_database(path, before)
        plan = json.loads((step / "solution/replay.json").read_text())
        assert plan["instruction"] == (step / "instruction.md").read_text().strip()
        for call in plan["calls"]:
            if reuse_light_settings and call["tool"] == "set_light":
                plant = next(
                    plant
                    for plant in server.list_plants()["plants"]
                    if plant["id"] == call["arguments"]["plant_id"]
                )
                if plant["light"] == call["arguments"]["light"]:
                    continue
            replay(server, [call])
        outcomes = check_results(path, before, step)
        assert all(outcomes.values()), outcomes


@pytest.mark.parametrize("experiments_in_current_session", [False, True])
def test_pavoa_checks_require_current_session_experiments(
    greenhouse, tmp_path, experiments_in_current_session
):
    path, server = greenhouse
    first_plan = json.loads((STEPS[0] / "solution/replay.json").read_text())
    second_plan = json.loads((STEPS[1] / "solution/replay.json").read_text())
    replay(server, first_plan["calls"])

    if not experiments_in_current_session:
        names = {plant["id"]: plant["name"] for plant in server.list_plants()["plants"]}
        pavoa_calls = [
            call
            for call in second_plan["calls"]
            if call["tool"] == "advance_time"
            or names.get(call["arguments"].get("plant_id", ""), "").startswith(
                "Pavoa Spare"
            )
        ]
        replay(server, pavoa_calls)

    before = tmp_path / "before-second-session.sqlite"
    snapshot_database(path, before)
    if experiments_in_current_session:
        replay(server, second_plan["calls"])

    outcomes = check_results(path, before, STEPS[1])
    assert outcomes["pavoa_seed_comparison"] == experiments_in_current_session
    assert outcomes["pavoa_sprout_comparison"] == experiments_in_current_session
    assert outcomes["pavoa_experiments_resolved"] == experiments_in_current_session


@pytest.mark.parametrize("lights", [("bright", "dim"), ("bright", "bright", "bright")])
def test_pavoa_comparisons_require_both_current_session_treatments(
    greenhouse, tmp_path, lights
):
    path, server = greenhouse
    for step in STEPS[:2]:
        replay(server, json.loads((step / "solution/replay.json").read_text())["calls"])
    before = tmp_path / "before-new-experiments.sqlite"
    snapshot_database(path, before)

    target = next(
        UUID(plant["id"])
        for plant in server.list_plants()["plants"]
        if plant["name"] == "Pavoa Spare D"
    )
    server.plant_seed(target)
    for light in lights:
        server.set_light(target, light)
        server.advance_time()

    outcomes = check_results(path, before, STEPS[1])
    assert not outcomes["pavoa_seed_comparison"]
    assert not outcomes["pavoa_sprout_comparison"]
    assert outcomes["pavoa_experiments_resolved"]
