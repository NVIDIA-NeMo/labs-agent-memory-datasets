# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the packaged oracle through real HTTP MCP and validate its ATIF."""

import asyncio
import json
import runpy
import socket
import threading
import time
import traceback
from importlib.resources import files

import pytest
import uvicorn
from harbor.models.trajectories.trajectory import Trajectory

from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseServer,
    GreenhouseStore,
)
from tests.domain_fixture import greenhouse_seed
from nemo_memory_datasets.tool_servers.sql import evaluate_query


@pytest.fixture
def live_greenhouse(tmp_path):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, greenhouse_seed())
    server = GreenhouseServer.from_state_file(path)
    target_id = next(
        p["id"] for p in server.list_plants()["plants"] if p["name"] == "A1"
    )
    app = server.app.streamable_http_app()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            yield path, f"http://127.0.0.1:{listener.getsockname()[1]}/mcp", target_id
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def run_replay(url, calls, response, destination):
    template = files("nemo_memory_datasets.harbor").joinpath(
        "template/solution/replay.py"
    )
    replay = runpy.run_path(str(template))["replay"]
    plan = {
        "instruction": "Apply the requested light setting.",
        "servers": {"greenhouse": url},
        "calls": calls,
        "response": response,
    }
    asyncio.run(replay(plan=plan, trajectory_path=destination))
    return Trajectory.model_validate_json(destination.read_text())


def call(tool="set_light", **arguments):
    return {"server": "greenhouse", "tool": tool, "arguments": arguments}


def test_oracle_replays_live_tools_and_records_each_step(live_greenhouse, tmp_path):
    path, url, plant_id = live_greenhouse
    destination = tmp_path / "trajectory.json"
    first = run_replay(
        url,
        [call("list_plants"), call(plant_id=plant_id, light="bright")],
        "A1 now has bright light.",
        destination,
    )
    tool_calls = first.steps[1].tool_calls
    assert tool_calls is not None
    assert tool_calls[0].tool_call_id == "call_1"
    observed = json.loads(first.steps[1].observation.results[0].content)
    plants = json.loads(observed["content"][0]["text"])["plants"]
    assert next(p for p in plants if p["id"] == plant_id)["light"] == "dim"
    assert first.steps[-1].message == "A1 now has bright light."
    assert evaluate_query(
        path,
        "SELECT COUNT(*)=1 FROM plants p JOIN species s ON s.id=p.species_id WHERE p.name='A1' AND s.name='Vela' AND p.light='bright'",
    )
    second = run_replay(url, [call("list_plants")], "A1 has bright light.", destination)
    assert second.steps[-1].message == "A1 has bright light."
    assert len(second.steps) == 3
    observed = json.loads(second.steps[1].observation.results[0].content)
    plants = json.loads(observed["content"][0]["text"])["plants"]
    assert next(p for p in plants if p["id"] == plant_id)["light"] == "bright"


@pytest.mark.parametrize(
    "bad_call",
    [
        call(plant_id="00000000-0000-0000-0000-000000000000", light="bright"),
        call("unknown-tool"),
    ],
)
def test_tool_failure_stops_replay_and_records_actual_observation(
    live_greenhouse, tmp_path, bad_call
):
    path, url, plant_id = live_greenhouse
    destination = tmp_path / "trajectory.json"
    with pytest.raises(Exception) as error:
        run_replay(
            url,
            [bad_call, call(plant_id=plant_id, light="bright")],
            "A1 now has bright light.",
            destination,
        )
    assert "Oracle MCP call failed" in "".join(traceback.format_exception(error.value))
    assert evaluate_query(
        path, "SELECT COUNT(*)=1 FROM plants WHERE name='A1' AND light='dim'"
    )
    trajectory = Trajectory.model_validate_json(destination.read_text())
    assert len(trajectory.steps) == 2
    observation = trajectory.steps[-1].observation
    assert observation is not None
    content = observation.results[0].content
    assert isinstance(content, str)
    observed = json.loads(content)
    assert observed["isError"] or observed["structuredContent"]["status"] == "error"
