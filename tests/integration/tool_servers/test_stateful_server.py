# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for domain-defined state-backed MCP servers."""

import asyncio
import json
import logging
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecurityMiddleware
from starlette.requests import Request
from tests.state_stores import NotesServer, NotesStore


class ConfiguredNotesServer(NotesServer):
    name = "configured-notes"

    def __init__(self, store: NotesStore) -> None:
        self.tool_name = "configured-add-note"
        super().__init__(store)

    def register_tools(self, app: FastMCP) -> None:
        app.add_tool(self.add_note, name=self.tool_name)


class StateDependentNotesServer(NotesServer):
    name = "state-dependent-notes"

    def register_tools(self, app: FastMCP) -> None:
        self.store.snapshot()
        super().register_tools(app)


def _write_state(path: Path, **payload: object) -> Path:
    NotesStore.materialize(
        path, {"notes": [{"value": text} for text in payload["notes"]]}
    )
    return path


def _load_notes(path: Path) -> list[str]:
    return NotesStore.load(path).snapshot()


def test_domain_server_loads_registers_and_persists(tmp_path: Path) -> None:
    state_path = _write_state(tmp_path / "notes.sqlite", notes=[])

    server = NotesServer.from_state_file(state_path)
    tools = asyncio.run(server.app.list_tools())
    asyncio.run(server.app.call_tool("add-note", {"text": "remember"}))

    assert [tool.name for tool in tools] == ["add-note"]
    assert NotesServer.from_state_file(state_path).store.snapshot() == ["remember"]


def test_invalid_tool_arguments_leave_state_unchanged(tmp_path: Path) -> None:
    path = _write_state(tmp_path / "notes.sqlite", notes=["initial"])
    server = NotesServer.from_state_file(path)
    with pytest.raises(ToolError, match="text"):
        asyncio.run(server.app.call_tool("add-note", {"text": ["invalid"]}))
    assert _load_notes(path) == ["initial"]


def test_server_exposes_canonical_tool_specs_without_state(tmp_path: Path) -> None:
    specs = NotesServer.list_tool_specs()
    runtime_server = NotesServer.from_state_file(
        _write_state(tmp_path / "runtime.sqlite", notes=[])
    )
    runtime_specs = asyncio.run(runtime_server.app.list_tools())

    assert [spec.name for spec in specs] == ["add-note"]
    assert specs == runtime_specs
    assert specs[0].inputSchema["properties"]["text"]["type"] == "string"
    assert specs[0].outputSchema is not None
    assert json.loads(specs[0].model_dump_json(by_alias=True))["name"] == "add-note"


def test_tool_spec_discovery_runs_normal_server_initialization() -> None:
    assert [spec.name for spec in ConfiguredNotesServer.list_tool_specs()] == [
        "configured-add-note"
    ]


def test_tool_spec_discovery_rejects_state_dependent_registration() -> None:
    with pytest.raises(RuntimeError, match="state-independent tool set"):
        StateDependentNotesServer.list_tool_specs()


def test_tool_spec_discovery_rejects_state_assignment() -> None:
    class StateWritingNotesServer(NotesServer):
        name = "state-writing-notes"

        def register_tools(self, app: FastMCP) -> None:
            self.store.path = Path("ignored")
            super().register_tools(app)

    with pytest.raises(RuntimeError, match="state-independent tool set"):
        StateWritingNotesServer.list_tool_specs()


def test_tool_specs_can_be_listed_from_an_active_event_loop() -> None:
    async def _list_names() -> list[str]:
        return [spec.name for spec in NotesServer.list_tool_specs()]

    assert asyncio.run(_list_names()) == ["add-note"]


def test_each_server_owns_its_store_and_app(tmp_path: Path) -> None:
    first = NotesServer.from_state_file(
        _write_state(tmp_path / "first.sqlite", notes=["first"])
    )
    second = NotesServer.from_state_file(
        _write_state(tmp_path / "second.sqlite", notes=["second"])
    )

    first.add_note("only first")

    assert first.app is not second.app
    assert first.store is not second.store
    assert first.store.snapshot() == ["first", "only first"]
    assert second.store.snapshot() == ["second"]


def test_standard_cli_defaults_to_loopback_stdio() -> None:
    args = NotesServer.build_arg_parser().parse_args(
        [
            "--state-file",
            "state.sqlite",
            "--allowed-host",
            "mcp-notes:*",
            "--allowed-host",
            "notes.example:8000",
        ]
    )

    assert args.transport == "stdio"
    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.allowed_host == ["mcp-notes:*", "notes.example:8000"]


def test_standard_cli_seeds_writable_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_path = _write_state(tmp_path / "initial.sqlite", notes=["initial"])
    runtime_path = tmp_path / "runtime" / "state.sqlite"
    argv = [
        "--initial-state-file",
        str(initial_path),
        "--state-file",
        str(runtime_path),
    ]
    # Intercepts the blocking server entry point while testing real SQLite initialization and transport settings. Move server launch behind an explicit callable.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        NotesServer,
        "run",
        lambda *_args, **_kwargs: None,
    )

    NotesServer.main(argv)
    _write_state(runtime_path, notes=["stale"])
    NotesServer.main(argv)

    assert _load_notes(initial_path) == ["initial"]
    assert _load_notes(runtime_path) == ["initial"]


def test_snapshot_cli_exports_without_starting_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_state(tmp_path / "live.sqlite", notes=["initial"])
    snapshot = tmp_path / "evidence" / "state.sqlite"
    # Intercepts the blocking server entry point while testing real SQLite initialization and transport settings. Move server launch behind an explicit callable.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        NotesServer,
        "run",
        lambda *_args, **_kwargs: pytest.fail("snapshot started server"),
    )
    NotesServer.main(["--state-file", str(source), "--snapshot-file", str(snapshot)])
    NotesServer.from_state_file(source).add_note("later")
    assert _load_notes(snapshot) == ["initial"]
    assert _load_notes(source) == ["initial", "later"]


def test_stdio_run_does_not_apply_http_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = NotesServer.from_state_file(
        _write_state(tmp_path / "state.sqlite", notes=[])
    )
    transports: list[str] = []
    # Intercepts the blocking server entry point while testing real SQLite initialization and transport settings. Move server launch behind an explicit callable.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        server,
        "_configure_http",
        lambda *_args: pytest.fail("stdio must not configure HTTP"),
    )
    # Intercepts the blocking server entry point while testing real SQLite initialization and transport settings. Move server launch behind an explicit callable.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        server.app,
        "run",
        lambda *, transport: transports.append(transport),
    )

    with caplog.at_level(
        logging.INFO,
        logger="nemo_memory_datasets.tool_servers.server",
    ):
        server.run()

    assert transports == ["stdio"]
    assert "notes MCP server starting (transport=stdio)" in caplog.messages


def test_http_run_extends_protected_loopback_hosts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = NotesServer.from_state_file(
        _write_state(tmp_path / "state.sqlite", notes=[])
    )
    transports: list[str] = []
    # Intercepts the blocking server entry point while testing real SQLite initialization and transport settings. Move server launch behind an explicit callable.
    # nosemgrep: test-implementation-patch
    monkeypatch.setattr(
        server.app,
        "run",
        lambda *, transport: transports.append(transport),
    )

    server.run(
        transport="streamable-http",
        host="0.0.0.0",
        allowed_hosts=["mcp-notes:*", "mcp-notes:*"],
    )

    security = server.app.settings.transport_security
    assert security is not None
    assert security.enable_dns_rebinding_protection
    assert "127.0.0.1:*" in security.allowed_hosts
    assert security.allowed_hosts.count("mcp-notes:*") == 1
    assert transports == ["streamable-http"]

    middleware = TransportSecurityMiddleware(security)
    allowed = Request({"type": "http", "headers": [(b"host", b"mcp-notes:8000")]})
    rejected = Request(
        {"type": "http", "headers": [(b"host", b"attacker.example:8000")]}
    )

    assert asyncio.run(middleware.validate_request(allowed)) is None
    response = asyncio.run(middleware.validate_request(rejected))
    assert response is not None
    assert response.status_code == 421
