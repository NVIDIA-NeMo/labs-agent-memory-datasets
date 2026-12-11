# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conventions for importable, state-backed MCP servers."""

import argparse
import asyncio
import logging
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import get_original_bases
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeVar,
    cast,
    get_args,
    get_origin,
)

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import Tool

from nemo_memory_datasets.tool_servers.state import (
    SqliteStateStore,
    snapshot_database,
)

logger = logging.getLogger(__name__)

StoreT = TypeVar("StoreT", bound=SqliteStateStore[Any])
Transport = Literal["stdio", "streamable-http"]
_UNAVAILABLE_STATE_MESSAGE = (
    "MCP tool registration cannot access server state; "
    "register_tools() must expose a state-independent tool set."
)


class _UnavailableStateStore:
    """Reject state access while a server registers tools for inspection."""

    def __getattribute__(self, name: str) -> Any:
        raise RuntimeError(_UNAVAILABLE_STATE_MESSAGE)

    def __setattr__(self, name: str, value: Any) -> None:
        raise RuntimeError(_UNAVAILABLE_STATE_MESSAGE)

    def __bool__(self) -> bool:
        raise RuntimeError(_UNAVAILABLE_STATE_MESSAGE)


class StatefulMcpServer(Generic[StoreT], ABC):
    """Base for one importable MCP server backed by validated SQLite state.

    Subclass StatefulMcpServer[YourStore], declare ``name``, and register bound tool
    methods in :meth:`register_tools`. Construction and registration must not
    inspect state: :meth:`list_tool_specs` constructs the server with unavailable
    state. Defining or importing a subclass has no runtime side effects;
    :meth:`from_state_file` loads state before creating the FastMCP application.
    """

    name: ClassVar[str]
    store_type: type[StoreT]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for base in get_original_bases(cls):
            if get_origin(base) is StatefulMcpServer:
                cls.store_type = get_args(base)[0]

    def __init__(self, store: StoreT) -> None:
        self.store = store
        self.app = FastMCP(self.name, json_response=True)
        self.register_tools(self.app)

    @classmethod
    def from_state_file(cls, path: str | Path) -> Self:
        """Load and validate ``path`` before constructing the MCP app."""
        store = cls.store_type.load(path)
        return cls(store)

    @classmethod
    async def _list_tool_specs(cls) -> list[Tool]:
        server = cls(cast(StoreT, _UnavailableStateStore()))
        return await server.app.list_tools()

    @classmethod
    def _run_tool_spec_discovery(cls) -> list[Tool]:
        return asyncio.run(cls._list_tool_specs())

    @classmethod
    def list_tool_specs(cls) -> list[Tool]:
        """Return canonical MCP tool specifications without loading state.

        This synchronous method blocks its calling thread while FastMCP lists
        the registered tools, including when called from an active event loop.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return cls._run_tool_spec_discovery()

        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(cls._run_tool_spec_discovery).result()

    @abstractmethod
    def register_tools(self, app: FastMCP) -> None:
        """Register this server's fixed, state-independent tool set with ``app``."""

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        """Build the standard state-backed MCP command-line interface."""
        parser = argparse.ArgumentParser(description=f"{cls.name} MCP server")
        parser.add_argument(
            "--state-file",
            required=True,
            type=Path,
            help="Writable SQLite state database used while the server runs.",
        )
        parser.add_argument(
            "--initial-state-file",
            type=Path,
            help=(
                "Read-only seed copied to --state-file at startup so runtime "
                "mutations do not change the seed."
            ),
        )
        parser.add_argument(
            "--transport",
            default="stdio",
            choices=["stdio", "streamable-http"],
            help="Transport to serve over (default: stdio).",
        )
        parser.add_argument(
            "--host",
            default="127.0.0.1",
            help="Bind host for streamable-http. Ignored for stdio.",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=8000,
            help="Bind port for streamable-http. Ignored for stdio.",
        )
        parser.add_argument(
            "--allowed-host",
            action="append",
            default=[],
            help=(
                "Host header accepted by streamable-http DNS-rebinding "
                "protection. Repeat to allow multiple hosts. Ignored for stdio."
            ),
        )
        parser.add_argument(
            "--snapshot-file",
            type=Path,
            help="Export state and exit without serving MCP.",
        )
        return parser

    @classmethod
    def main(cls, argv: list[str] | None = None) -> None:
        """Load one server instance and run the standard CLI."""
        args = cls.build_arg_parser().parse_args(argv)
        if args.snapshot_file is not None:
            snapshot_database(args.state_file, args.snapshot_file)
            return
        if args.initial_state_file is not None:
            args.state_file.parent.mkdir(parents=True, exist_ok=True)
            snapshot_database(args.initial_state_file, args.state_file)
        server = cls.from_state_file(args.state_file)
        server.run(
            transport=args.transport,
            host=args.host,
            port=args.port,
            allowed_hosts=args.allowed_host,
        )

    def run(
        self,
        *,
        transport: Transport = "stdio",
        host: str = "127.0.0.1",
        port: int = 8000,
        allowed_hosts: list[str] | None = None,
    ) -> None:
        """Run this instance over stdio or protected streamable HTTP."""
        logger.info(
            "%s MCP server starting (transport=%s)",
            self.name,
            transport,
        )
        if transport == "streamable-http":
            self._configure_http(host, port, allowed_hosts or [])
        self.app.run(transport=transport)

    def _configure_http(
        self,
        host: str,
        port: int,
        allowed_hosts: list[str],
    ) -> None:
        """Extend FastMCP's protected loopback defaults for trusted hosts."""
        self.app.settings.host = host
        self.app.settings.port = port
        security = self.app.settings.transport_security or TransportSecuritySettings()
        self.app.settings.transport_security = security.model_copy(
            update={
                "enable_dns_rebinding_protection": True,
                "allowed_hosts": list(
                    dict.fromkeys([*security.allowed_hosts, *allowed_hosts])
                ),
            }
        )
