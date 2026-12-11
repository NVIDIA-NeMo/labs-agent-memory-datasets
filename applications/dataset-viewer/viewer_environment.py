# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve dataset MCP environments from trusted registrations, without name conventions."""

import json
import os
from collections.abc import Mapping

from pydantic import BaseModel, Field, ValidationError

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.domains.registry import (
    get_domain,
    list_domains,
    load_domain_module,
)


class TaskMcpServer(BaseModel):
    name: str = Field(min_length=1)
    tools: list[str] | None = None


class TaskEnvironment(BaseModel):
    """Viewer metadata for task-wide MCP server and tool selections."""

    mcp_servers: list[TaskMcpServer]


def registered_servers(registry: Mapping[str, DomainDefinition] | None = None):
    domain = os.environ.get("VIEWER_DOMAIN")
    if registry is None:
        load_domain_module(os.environ.get("VIEWER_DOMAIN_MODULE") or None)
        registry = {
            name: get_domain(name) for name in ([domain] if domain else list_domains())
        }
    servers = {}
    for name in [domain] if domain else registry:
        for server in registry[name].mcp_servers:
            if (
                server.name in servers
                and servers[server.name].server is not server.server
            ):
                raise ValueError(
                    f"Multiple definitions for MCP server {server.name!r}. "
                    "Use VIEWER_DOMAIN to select a registry domain."
                )
            servers[server.name] = server
    return servers


def server_map():
    try:
        mapping = json.loads(os.environ.get("VIEWER_SERVER_MAP") or "{}")
        if not isinstance(mapping, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()
        ):
            raise ValueError
        return mapping
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "VIEWER_SERVER_MAP must be a JSON object mapping dataset server keys to registered names"
        ) from exc


def resolve_server(name, state, servers, mapping):
    target = mapping.get(name, name)
    if target in servers:
        return servers[target]
    if name in mapping:
        raise ValueError(f"VIEWER_SERVER_MAP target {target!r} is not registered")
    candidates = []
    for server in servers.values():
        try:
            server.seed_model.model_validate(state)
        except ValidationError:
            continue
        candidates.append(server)
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        names = ", ".join(s.name for s in candidates)
        raise ValueError(
            f"Ambiguous schema for tool_state.{name}: matches {names}. "
            "Set VIEWER_SERVER_MAP to choose the registered server explicitly."
        )
    raise ValueError(
        f"Invalid tool_state.{name}: no registered MCP schema accepts this state. "
        "Check the state or load its registry with VIEWER_DOMAIN_MODULE."
    )


def selections(state, environment, servers):
    if environment is not None:
        selection = TaskEnvironment.model_validate(environment).mcp_servers
        names = [s.name for s in selection]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate MCP server selection")
        return {s.name: s.tools for s in selection}
    return dict.fromkeys(state or (servers if os.environ.get("VIEWER_DOMAIN") else []))


def validate_environment(state, environment, servers):
    mapping = server_map()
    for name, tools in selections(state, environment, servers).items():
        if name not in state or state[name] is None:
            raise ValueError(
                f"Initial state for MCP server {name!r} is missing from tool_state. "
                "Add its initial state in Task environment."
            )
        server = resolve_server(name, state[name], servers, mapping)
        if tools is not None:
            unknown = set(tools) - {t.name for t in server.server.list_tool_specs()}
            if unknown:
                raise ValueError(
                    f"Unknown tools for {name}: {', '.join(sorted(unknown))}"
                )
        try:
            server.server.store_type.validate_seed(state[name])
        except Exception as exc:
            raise ValueError(f"Invalid tool_state.{name}: {exc}") from exc


def catalog(data, servers):
    state = data.get("tool_state") or {}
    active = selections(state, data.get("environment"), servers)
    available = dict(servers)
    resolved = {}
    errors = []
    mapping = server_map()
    for name in state.keys() | active.keys():
        try:
            resolved[name] = resolve_server(name, state.get(name), servers, mapping)
        except ValueError as exc:
            errors.append(str(exc))
    # Present renamed instances under the dataset's own keys, including retained seeds.
    for name, server in resolved.items():
        if (
            server.name != name
            and server.name not in state
            and server.name not in active
        ):
            available.pop(server.name, None)
    available.update(resolved)
    return {
        "servers": [
            {
                "name": name,
                "tools": [t.model_dump() for t in s.server.list_tool_specs()],
                "seed_schema": s.seed_model.model_json_schema(),
            }
            for name, s in available.items()
        ],
        "active_servers": list(active),
        "environment_errors": errors,
    }
