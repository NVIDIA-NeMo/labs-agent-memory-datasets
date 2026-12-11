# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment resolution uses registry definitions and seed schemas, not domain names."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import MetaData
from sqlmodel import Field, SQLModel

import viewer_environment as viewer
from nemo_memory_datasets.domains import registry as domains
from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.tool_servers import (
    McpServerDefinition,
    SqliteSeed,
    SqliteStateStore,
    StatefulMcpServer,
    WheelBuild,
)


class Note(SQLModel, table=True):
    metadata = MetaData()
    id: str = Field(primary_key=True)
    text: str


class NotesSeed(SqliteSeed):
    notes: list[Note]


class NotesStore(SqliteStateStore[NotesSeed]):
    pass


class NotesServer(StatefulMcpServer[NotesStore]):
    name = "notes-service"

    def register_tools(self, app):
        @app.tool()
        def read_notes() -> list[str]:
            return []


def definition(server=NotesServer):
    return McpServerDefinition(server=server, runtime=WheelBuild(distribution="notes"))


def domain(name, server):
    return DomainDefinition(
        name=name, input_columns=(), scenario_prompt="Example.", mcp_servers=(server,)
    )


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    for name in ("VIEWER_DOMAIN", "VIEWER_DOMAIN_MODULE", "VIEWER_SERVER_MAP"):
        monkeypatch.delenv(name, raising=False)
    registry = domains.DomainRegistry()
    registry.register(domain("arbitrary-domain", definition()))
    return registry


SEED = {"notes": [{"id": "n1", "text": "Remember this."}]}


def test_discovers_servers_independently_of_domain_name(registry):
    registry.register(domain("another-domain-name", definition()))
    servers = viewer.registered_servers(registry)
    viewer.validate_environment({NotesServer.name: SEED}, None, servers)
    assert list(servers) == [NotesServer.name]


def test_renamed_instances_use_their_unique_schema_and_keep_their_name(registry):
    state = {"some-older-instance": copy.deepcopy(SEED)}
    original = copy.deepcopy(state)
    servers = viewer.registered_servers(registry)
    viewer.validate_environment(state, None, servers)
    catalog = viewer.catalog({"tool_state": state}, servers)
    assert catalog["active_servers"] == ["some-older-instance"]
    assert [s["name"] for s in catalog["servers"]] == ["some-older-instance"]
    assert catalog["environment_errors"] == []
    assert state == original


def test_ambiguous_schema_requires_an_explicit_mapping(registry, monkeypatch):
    class OtherServer(NotesServer):
        name = "other-notes-service"

    registry.register(domain("second-domain", definition(OtherServer)))
    servers = viewer.registered_servers(registry)
    state = {"older-instance": SEED}
    with pytest.raises(ValueError, match="Ambiguous schema"):
        viewer.validate_environment(state, None, servers)
    monkeypatch.setenv(
        "VIEWER_SERVER_MAP", json.dumps({"older-instance": OtherServer.name})
    )
    assert (
        viewer.resolve_server("older-instance", SEED, servers, viewer.server_map()).name
        == OtherServer.name
    )
    viewer.validate_environment(state, None, servers)


def test_explicit_names_do_not_fall_back_to_a_different_schema(registry):
    servers = viewer.registered_servers(registry)
    with pytest.raises(ValueError, match="Invalid tool_state.notes-service"):
        viewer.validate_environment({NotesServer.name: {"wrong": []}}, None, servers)


def test_validates_explicit_tools_and_missing_state(registry):
    servers = viewer.registered_servers(registry)
    environment = {"mcp_servers": [{"name": NotesServer.name, "tools": ["read_notes"]}]}
    viewer.validate_environment({NotesServer.name: SEED}, environment, servers)
    with pytest.raises(ValueError, match="Initial state.*missing"):
        viewer.validate_environment({}, environment, servers)
    environment["mcp_servers"][0]["tools"] = ["unknown_tool"]
    with pytest.raises(ValueError, match="Unknown tools"):
        viewer.validate_environment({NotesServer.name: SEED}, environment, servers)


def test_disabled_seeds_are_retained_and_no_tools_are_assumed(registry):
    servers = viewer.registered_servers(registry)
    viewer.validate_environment({}, None, servers)
    viewer.validate_environment({"disabled": None}, {"mcp_servers": []}, servers)
    assert viewer.catalog({}, servers)["active_servers"] == []


def test_loads_an_external_registry_without_a_domain_setting(tmp_path):
    (tmp_path / "editor_test_registry.py").write_text(
        "from test_viewer_environment import NotesServer, definition, domain\n"
        "from nemo_memory_datasets.domains.registry import DomainRegistry\n"
        "class CustomServer(NotesServer):\n"
        "    name = 'custom-store'\n"
        "DOMAIN_REGISTRY = DomainRegistry()\n"
        "DOMAIN_REGISTRY.register(domain('new-domain', definition(CustomServer)))\n"
    )
    # Use a new process so the real registry import cannot affect other tests.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """import json
import sys
import viewer_environment as viewer

state = json.loads(sys.argv[1])
servers = viewer.registered_servers()
viewer.validate_environment(state, None, servers)
print(json.dumps(viewer.catalog({"tool_state": state}, servers)["active_servers"]))
""",
            json.dumps({"custom-store": SEED}),
        ],
        env={
            **os.environ,
            "VIEWER_DOMAIN_MODULE": "editor_test_registry:DOMAIN_REGISTRY",
            "PYTHONPATH": os.pathsep.join((str(tmp_path), str(Path(__file__).parent))),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == ["custom-store"]


def test_colliding_registrations_require_a_filter(registry, monkeypatch):
    class CollidingServer(NotesServer):
        name = NotesServer.name

    registry.register(domain("colliding-domain", definition(CollidingServer)))
    with pytest.raises(ValueError, match="Multiple definitions"):
        viewer.registered_servers(registry)
    monkeypatch.setenv("VIEWER_DOMAIN", "arbitrary-domain")
    assert viewer.registered_servers(registry)[NotesServer.name].server is NotesServer
