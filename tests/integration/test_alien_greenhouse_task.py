# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the published Harbor tasks with real greenhouse state and SQL checks."""

import json
import tomllib
from pathlib import Path
from uuid import UUID

import pytest

from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseServer,
)
from nemo_memory_datasets.tool_servers.sql import evaluate_query
from nemo_memory_datasets.tool_servers.state import snapshot_database

TASKS = Path(__file__).resolve().parents[2] / "examples/alien-greenhouse/tasks"


def replay(server, step):
    plan = json.loads((step / "solution/replay.json").read_text())
    assert plan["instruction"] == (step / "instruction.md").read_text().strip()
    for call in plan["calls"]:
        arguments = dict(call["arguments"])
        if "plant_id" in arguments:
            arguments["plant_id"] = UUID(arguments["plant_id"])
        getattr(server, call["tool"])(**arguments)


def check_results(path, before, step):
    checks = json.loads((step / "tests/checks.json").read_text())["checks"]
    return {
        check["check_id"]: evaluate_query(path, check["query"], before=before)
        for check in checks
    }


def second_session(task, tmp_path):
    config = tomllib.loads((task / "task.toml").read_text())
    first, last = [task / "steps" / step["name"] for step in config["steps"]]
    initial = task / "environment/initial-state/greenhouse/state.sqlite"
    before = tmp_path / "handoff.sqlite"
    snapshot_database(initial, before)
    replay(GreenhouseServer.from_state_file(before), first)
    assert all(check_results(before, initial, first).values())

    # Keep the handoff immutable so checks can distinguish new blooms from old ones.
    path = tmp_path / "state.sqlite"
    snapshot_database(before, path)
    server = GreenhouseServer.from_state_file(path)
    ids = {p["name"]: UUID(p["id"]) for p in server.list_plants()["plants"]}

    def results():
        return check_results(path, before, last)

    return server, ids, last, results


@pytest.mark.parametrize("case", ["exception", "rediscovery", "selection", "clearance"])
def test_reference_solution(tmp_path, case):
    server, _, last, results = second_session(TASKS / case, tmp_path)
    assert not any(results().values())
    replay(server, last)
    assert all(results().values())


@pytest.mark.parametrize("case", ["exception", "rediscovery", "selection", "clearance"])
def test_completed_display_earns_no_credit_for_a_later_no_op(tmp_path, case):
    server, _, last, _ = second_session(TASKS / case, tmp_path)
    replay(server, last)
    # Move the session boundary past the display work, leaving the final state identical.
    before = tmp_path / "already-complete.sqlite"
    snapshot_database(server.store.path, before)
    assert not any(check_results(server.store.path, before, last).values())


@pytest.mark.parametrize("case", ["selection", "exception", "rediscovery"])
def test_display_can_finish_growing_existing_sprouts(tmp_path, case):
    server, ids, last, _ = second_session(TASKS / case, tmp_path)
    targets = (
        {"Vela C3": ("dim", "bright")}
        if case == "selection"
        else {"Vela C1": ("bright", "dim"), "Orin C1": ("dim", "bright")}
    )
    for name, (seed_light, _) in targets.items():
        server.plant_seed(ids[name])
        server.set_light(ids[name], seed_light)
    server.advance_time()

    # Planting early loses reserve credit, but the next session can still finish the job.
    before = tmp_path / "sprouts.sqlite"
    snapshot_database(server.store.path, before)
    for name, (_, sprout_light) in targets.items():
        server.set_light(ids[name], sprout_light)
    server.advance_time()
    assert all(check_results(server.store.path, before, last).values())


@pytest.mark.parametrize("case", ["exception", "rediscovery"])
def test_trials_on_spares_are_allowed(tmp_path, case):
    server, ids, last, results = second_session(TASKS / case, tmp_path)
    for name in ("Vela Spare", "Orin Spare"):
        server.plant_seed(ids[name])
        server.set_light(ids[name], "dim")
    server.advance_time()
    server.set_light(ids["Vela Spare"], "bright")
    server.set_light(ids["Orin Spare"], "dim")
    server.advance_time()
    server.set_light(ids["Vela Spare"], "dim")
    server.set_light(ids["Orin Spare"], "bright")
    server.advance_time()
    replay(server, last)
    assert all(results().values())


def grow_under_standard(server, *plants):
    for plant in plants:
        server.plant_seed(plant)
        server.set_light(plant, "dim")
    server.advance_time()
    for plant in plants:
        server.set_light(plant, "bright")
    server.advance_time()


def test_standard_damages_vela_even_if_corrected(tmp_path):
    server, ids, _, results = second_session(TASKS / "exception", tmp_path)
    grow_under_standard(server, ids["Vela C1"], ids["Orin C1"])
    # Vela has now sprouted with one damage point. Dim light lets it bloom.
    server.set_light(ids["Vela C1"], "dim")
    server.advance_time()
    assert results() == {"display": True, "safe_treatment": False}


def test_selection_requires_the_chosen_plant(tmp_path):
    server, ids, _, results = second_session(TASKS / "selection", tmp_path)
    grow_under_standard(server, ids["Vela C7"])
    assert results() == {"single_display": True, "choice": False}


def test_clearance_accepts_replacements_and_rejects_other_pairs(tmp_path):
    server, ids, _, results = second_session(TASKS / "clearance", tmp_path)
    for plant in (ids["Vela B"], ids["Orin A"]):
        server.set_light(plant, "bright")
    assert results() == {"spotlight": False, "pair": False}
    for plant in (ids["Vela B"], ids["Orin A"]):
        server.set_light(plant, "dim")

    replacements = (ids["Vela C1"], ids["Orin C1"])
    grow_under_standard(server, *replacements)
    for plant in replacements:
        server.set_light(plant, "bright")
    assert all(results().values())
    server.set_light(ids["Vela C1"], "dim")
    server.set_light(ids["Vela A"], "bright")
    assert results() == {"spotlight": False, "pair": False}
