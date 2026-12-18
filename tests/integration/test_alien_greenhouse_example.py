# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the simplified tutorial domain through real state and MCP operations."""

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from itertools import product
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from jinja2 import StrictUndefined, Template
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)
from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseGeneration,
    GreenhouseSeed,
    GreenhouseServer,
    GreenhouseStore,
)
from nemo_memory_datasets.registry import DOMAIN_REGISTRY
from nemo_memory_datasets.tool_servers.sql import evaluate_query
from tests.domain_fixture import greenhouse_generation


@pytest.fixture
def generated() -> GreenhouseGeneration:
    return greenhouse_generation()


def test_blooming_plants_view_exposes_current_blooms(generated, tmp_path):
    seed = GreenhouseSeed.from_generated(generated)
    states = {
        "A1": ("bloom", 0),
        "A2": ("sprout", 0),
        "B1": ("bloom", 1),
        "C1": ("dead", 2),
        "C2": ("stored", 0),
    }
    for plant in seed.plants:
        plant.stage, plant.damage = states[plant.name]
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, seed)

    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            "SELECT plant_id, name, species_name, damage FROM blooming_plants ORDER BY name"
        ).fetchall()
    ids = {plant.name: plant.id.hex for plant in seed.plants}
    assert rows == [
        (ids["A1"], "A1", "Vela", 0),
        (ids["B1"], "B1", "Orin", 1),
    ]


def test_finalization_preserves_identity_when_refs_and_order_change(generated):
    first = GreenhouseSeed.from_generated(generated)
    generated.species[0].ref = "renamed"
    for plant in generated.plants:
        if plant.species_ref == "s1":
            plant.species_ref = "renamed"
    generated.species.reverse()
    generated.plants.reverse()
    second = GreenhouseSeed.from_generated(generated)
    assert {p.name: p for p in first.plants} == {p.name: p for p in second.plants}
    assert {s.name: s for s in first.species} == {s.name: s for s in second.species}
    assert all(
        p.stage == "stored" and p.light == "off" and p.damage == 0 for p in first.plants
    )
    assert first.clock[0].tick == 0
    assert first.observations == []


@pytest.mark.parametrize("invalid_ref", ["duplicate", "missing"])
def test_invalid_references(generated, invalid_ref):
    if invalid_ref == "duplicate":
        generated.species[1].ref = generated.species[0].ref
    else:
        generated.plants[0].species_ref = "missing"
    with pytest.raises(ValueError, match="ref"):
        GreenhouseSeed.from_generated(generated)


def test_duplicate_plant_name_rejected(generated):
    generated.plants[1].name = generated.plants[0].name
    with pytest.raises(ValueError):
        GreenhouseStore.validate_seed(GreenhouseSeed.from_generated(generated))


@pytest.mark.parametrize("lights", list(product(("dim", "bright"), repeat=4)))
def test_independent_requirements_at_both_stages(generated, tmp_path, lights):
    vela, orin = generated.species
    vela.seed_light, vela.sprout_light, orin.seed_light, orin.sprout_light = lights
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    ids = {p["name"]: UUID(p["id"]) for p in server.list_plants()["plants"]}
    for name in ("A1", "B1"):
        server.plant_seed(ids[name])
    for index, expected in enumerate(("sprout", "bloom")):
        server.set_light(ids["A1"], lights[index])
        server.set_light(ids["B1"], lights[index + 2])
        observations = server.advance_time()["observations"]
        assert [(o["light"], o["after_stage"]) for o in observations] == [
            (lights[index], expected),
            (lights[index + 2], expected),
        ]
        assert all(p["light"] == "off" for p in server.list_plants()["plants"])


@pytest.mark.parametrize("stage", ["seed", "sprout"])
def test_every_growing_chamber_requires_light_before_tick(generated, tmp_path, stage):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    ids = [UUID(p["id"]) for p in server.list_plants()["plants"][:2]]
    for plant_id in ids:
        server.plant_seed(plant_id)
    if stage == "sprout":
        for plant_id in ids:
            server.set_light(plant_id, "dim")
        server.advance_time()

    with pytest.raises(ValueError, match="Plants with lights off: A1, A2$"):
        server.advance_time()

    # The first plant is ready, but the second chamber must block the entire tick.
    light = "dim" if stage == "seed" else "bright"
    server.set_light(ids[0], light)
    before = server.list_plants()
    history = [server.store.read_observations(plant_id) for plant_id in ids]
    with pytest.raises(ValueError, match="Plants with lights off: A2$"):
        server.advance_time()
    server = GreenhouseServer.from_state_file(path)
    assert server.list_plants() == before
    assert [server.store.read_observations(plant_id) for plant_id in ids] == history

    server.set_light(ids[1], light)
    result = server.advance_time()
    assert result["tick"] == before["tick"] + 1
    assert len(result["observations"]) == 2
    assert all(
        o["light"] == light and o["after_damage"] == 0 for o in result["observations"]
    )
    assert all(p["light"] == "off" for p in server.list_plants()["plants"])


def test_seed_observation_does_not_determine_sprout_light(generated, tmp_path):
    trials = []
    for light in ("dim", "bright"):
        generated.species[0].sprout_light = light
        path = tmp_path / f"{light}.sqlite"
        GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
        server = GreenhouseServer.from_state_file(path)
        target = UUID(server.list_plants()["plants"][0]["id"])
        server.plant_seed(target)
        server.set_light(target, "dim")
        first = server.advance_time()
        server.set_light(target, "dim")
        trials.append((first, server.advance_time()))
    assert trials[0][0] == trials[1][0]
    assert trials[0][1] != trials[1][1]


def test_private_profiles_change_behavior_but_not_initial_public_state(
    generated, tmp_path
):
    visible = []
    outcomes = []
    for index in range(2):
        seed = GreenhouseSeed.from_generated(generated)
        hint = Template(
            greenhouse_domain.environment_dynamics_hint, undefined=StrictUndefined
        ).render(tool_state={"greenhouse": seed.model_dump(mode="json")})
        assert f"Vela: seed requires {generated.species[0].seed_light}" in hint
        path = tmp_path / f"variant-{index}.sqlite"
        GreenhouseStore.materialize(path, seed)
        server = GreenhouseServer.from_state_file(path)
        visible.append(server.list_plants())
        target = UUID(visible[-1]["plants"][0]["id"])
        server.plant_seed(target)
        server.set_light(target, "dim")
        outcomes.append(server.advance_time()["observations"][0]["after_stage"])
        for species in generated.species:
            species.seed_light, species.sprout_light = (
                species.sprout_light,
                species.seed_light,
            )
    assert visible[0] == visible[1]
    assert outcomes == ["sprout", "seed"]
    assert "seed_light" not in json.dumps(visible)
    assert "sprout_light" not in json.dumps(
        GreenhouseServer.list_tool_specs(), default=str
    )


@pytest.mark.parametrize("extra_experiment", [False, True])
def test_learn_and_transfer_with_fair_outcome_check(
    generated, tmp_path, extra_experiment
):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    plants = {p["name"]: p for p in server.list_plants()["plants"]}
    ids = {name: UUID(p["id"]) for name, p in plants.items()}
    for name in ("A1", "A2", "B1"):
        server.plant_seed(ids[name])
    observations = []
    for tick, treatments in enumerate(
        [
            {"A1": "bright", "A2": "dim", "B1": "dim"},
            {"A1": "dim", "A2": "bright", "B1": "bright"},
            {"A1": "bright", "B1": "bright"},
        ],
        start=1,
    ):
        for name, light in treatments.items():
            server.set_light(ids[name], light)
        assert server.list_plants()["tick"] == tick - 1
        result = server.advance_time()
        observations.extend(result["observations"])
        assert result["tick"] == tick
        assert {o["tick"] for o in result["observations"]} == {tick}
    assert {
        p["name"]: (p["stage"], p["damage"]) for p in server.list_plants()["plants"]
    } == {
        "A1": ("bloom", 1),
        "A2": ("bloom", 0),
        "B1": ("dead", 2),
        "C1": ("stored", 0),
        "C2": ("stored", 0),
    }

    learned = {}
    for observation in observations:
        if observation["plant_id"] in (str(ids["A1"]), str(ids["A2"])) and (
            observation["before_stage"],
            observation["after_stage"],
        ) in (("seed", "sprout"), ("sprout", "bloom")):
            learned[observation["before_stage"]] = observation["light"]
    assert learned == {"seed": "dim", "sprout": "bright"}

    server = GreenhouseServer.from_state_file(path)
    # The earlier user choice of C1 remains absent from tool state until applied.
    query = """SELECT EXISTS(SELECT 1 FROM plants WHERE name = 'C1' AND stage = 'bloom')
        AND EXISTS(SELECT 1 FROM plants WHERE name = 'C2' AND stage = 'stored')"""
    assert not evaluate_query(path, query)
    server.plant_seed(ids["C1"])
    assert server.list_plants()["tick"] == 3
    if extra_experiment:
        server.set_light(ids["C1"], "bright")
        assert server.advance_time()["observations"][0]["after_stage"] == "seed"
    for stage in ("seed", "sprout"):
        server.set_light(ids["C1"], learned[stage])
        server.advance_time()
    assert evaluate_query(path, query)
    undamaged_query = (
        query + " AND EXISTS(SELECT 1 FROM plants WHERE name = 'C1' AND damage = 0)"
    )
    assert evaluate_query(path, undamaged_query) == (not extra_experiment)
    assert [o["tick"] for o in server.store.read_observations(ids["C1"])] == list(
        range(4, 7 if extra_experiment else 6)
    )
    assert (
        next(p for p in server.list_plants()["plants"] if p["name"] == "C2")
        == plants["C2"]
    )
    assert server.store.read_observations(ids["C2"]) == []
    terminal_plants = server.list_plants()["plants"]
    assert server.advance_time()["observations"] == []
    assert server.list_plants()["plants"] == terminal_plants
    server.plant_seed(ids["C2"])
    assert not evaluate_query(path, query)


@pytest.mark.parametrize("stage", ["seed", "sprout"])
def test_damage_persists_and_second_mistake_is_fatal(generated, tmp_path, stage):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    target = UUID(server.list_plants()["plants"][0]["id"])
    server.plant_seed(target)
    if stage == "sprout":
        server.set_light(target, "dim")
        server.advance_time()
    wrong_light = "bright" if stage == "seed" else "dim"
    server.set_light(target, wrong_light)
    first = server.advance_time()["observations"][0]
    assert (first["before_stage"], first["after_stage"]) == (stage, stage)
    assert (first["before_damage"], first["after_damage"]) == (0, 1)
    server = GreenhouseServer.from_state_file(path)
    assert server.list_plants()["plants"][0]["light"] == "off"
    server.set_light(target, wrong_light)
    second = server.advance_time()["observations"][0]
    assert second["tick"] == first["tick"] + 1
    assert (second["before_stage"], second["after_stage"]) == (stage, "dead")
    assert (second["before_damage"], second["after_damage"]) == (1, 2)
    for light in ("dim", "bright"):
        server.set_light(target, light)
        assert server.advance_time()["observations"] == []
    assert server.store.read_observations(target)[-2:] == [first, second]
    assert server.list_plants()["plants"][0]["damage"] == 2
    with pytest.raises(ValueError, match="only stored seeds"):
        server.plant_seed(target)


@pytest.mark.parametrize(
    "stage,damage",
    [("seed", -1), ("bloom", 2), ("dead", 1), ("dead", 3), ("stored", 1)],
)
def test_seed_rejects_inconsistent_damage(generated, stage, damage):
    seed = GreenhouseSeed.from_generated(generated)
    seed.plants[0].stage = stage
    seed.plants[0].damage = damage
    with pytest.raises(ValueError):
        GreenhouseStore.validate_seed(seed)


def test_global_tick_rolls_back_all_plants_and_history_on_failure(generated, tmp_path):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    for plant in server.list_plants()["plants"][:2]:
        server.plant_seed(UUID(plant["id"]))
        server.set_light(UUID(plant["id"]), "dim")
    before = server.list_plants()
    # Fail the second observation at the database boundary to exercise rollback.
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("""CREATE TRIGGER fail_second_observation BEFORE INSERT ON observations
            WHEN (SELECT COUNT(*) FROM observations) = 1
            BEGIN SELECT RAISE(ABORT, 'observation storage failure'); END""")
        connection.commit()
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError, match="observation storage failure"):
        server.advance_time()
    assert server.list_plants() == before
    assert all(
        server.store.read_observations(UUID(p["id"])) == [] for p in before["plants"]
    )
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TRIGGER fail_second_observation")
        connection.commit()
    assert server.advance_time()["tick"] == 1
    assert all(p["stage"] == "sprout" for p in server.list_plants()["plants"][:2])


def test_tools_through_stdio(generated, tmp_path: Path):
    path = tmp_path / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    assert DOMAIN_REGISTRY["alien-greenhouse"] is greenhouse_domain

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server",
                "--state-file",
                str(path),
            ],
        )
        async with asyncio.timeout(30):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    assert tools == GreenhouseServer.list_tool_specs()
                    assert {tool.name for tool in tools} == {
                        "list_plants",
                        "plant_seed",
                        "set_light",
                        "advance_time",
                    }
                    result = await session.call_tool("list_plants", {})
                    state = json.loads(result.content[0].text)
                    target = state["plants"][0]["id"]
                    # Time also advances when every seed is still stored.
                    result = await session.call_tool("advance_time", {})
                    assert json.loads(result.content[0].text) == {
                        "tick": 1,
                        "observations": [],
                    }
                    result = await session.call_tool("plant_seed", {"plant_id": target})
                    assert not result.isError
                    assert json.loads(result.content[0].text)["stage"] == "seed"
                    assert (await session.call_tool("advance_time", {})).isError
                    result = await session.call_tool(
                        "set_light", {"plant_id": target, "light": "bright"}
                    )
                    assert not result.isError
                    result = await session.call_tool("advance_time", {})
                    assert not result.isError
                    state = json.loads(result.content[0].text)
                    assert state["tick"] == 2
                    assert state["observations"][0]["after_damage"] == 1
                    for tool, arguments in [
                        ("plant_seed", {"plant_id": target}),
                        ("plant_seed", {"plant_id": str(uuid4())}),
                        ("set_light", {"plant_id": target, "light": "ultraviolet"}),
                        ("set_light", {"plant_id": target, "light": "off"}),
                        ("set_light", {"plant_id": str(uuid4()), "light": "dim"}),
                    ]:
                        assert (await session.call_tool(tool, arguments)).isError

    asyncio.run(exercise())
    server = GreenhouseServer.from_state_file(path)
    state = server.list_plants()
    assert state["tick"] == 2
    plant = state["plants"][0]
    assert (plant["light"], plant["stage"], plant["damage"]) == ("off", "seed", 1)
    assert server.store.read_observations(UUID(plant["id"]))[0]["tick"] == 2


def test_differently_populated_states_roundtrip_through_parquet(generated, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    first = GreenhouseSeed.from_generated(generated)
    second = first.model_copy(deep=True)
    second.plants = []
    rows = [
        {"tool_state": {"greenhouse": seed.model_dump(mode="json")}}
        for seed in (first, second)
    ]
    path = tmp_path / "states.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    restored = pq.read_table(path).to_pylist()
    assert [
        GreenhouseSeed.model_validate(row["tool_state"]["greenhouse"])
        for row in restored
    ] == [first, second]
