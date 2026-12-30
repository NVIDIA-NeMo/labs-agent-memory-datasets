# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared prompt formatting helpers."""

from collections.abc import Sequence
import json
from typing import Any, Literal, overload

from data_designer.config.utils.io_helpers import serialize_data
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from mcp.types import Tool

from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
    STRESSOR_DESCRIPTIONS,
)
from nemo_memory_datasets.tool_servers import McpServerDefinition


PRIVATE_CONTEXT_PREAMBLE = "The environment has hidden dynamics that the agent under test must learn through repeated interactions with the environment. Use this private context to construct tasks that are consistent with those dynamics. Do not disclose these hidden facts in public task requests."

GLOBAL_EXECUTION_MODEL = """\
Each benchmark episode consists of multiple sessions. Every session begins with exactly one pre-authored user message. After receiving that message, the agent may reason, call tools multiple times, mutate tool state, and return a response. The user does not provide clarifications, selections, approvals, feedback, or other follow-up messages within the session.

All user messages are fixed before episode execution and do not adapt to the agent's earlier responses, tool calls, or decisions. A later user message must therefore remain semantically coherent regardless of what the agent actually did in earlier sessions. It may refer to information the user previously provided or work the user previously requested, but it must not depend on an optional agent choice, an unspecified search result, or the content of an earlier agent response.

Mutations to the stateful tool environment persist across sessions. If a later task operationally depends on an earlier mutation that the agent failed to perform, that dependency is measured as an ordinary task failure. The current execution model does not verify prerequisite milestones or conditionally stop or alter later sessions.
"""


def format_prompt_section(title: str, body: str, *, level: int = 2) -> str:
    """Format a titled Markdown prompt section."""
    return f"{'#' * level} {title}\n\n{body}"


def format_prompt_literal(body: str) -> str:
    """Protect static prompt context from Jinja interpretation."""
    return f"{{{{ {json.dumps(body, ensure_ascii=False)} }}}}"


def template_inputs(*templates: str | None) -> list[str]:
    """Return the sorted, unique row inputs referenced by the Jinja templates."""
    return sorted(
        {
            name
            for template in templates
            for name in extract_keywords_from_jinja2_template(template or "")
        }
    )


def private_guidance_prompt(
    environment_rules: str | None, environment_dynamics_hint: str | None = None
) -> str:
    """Format private guidance with literal environment rules and Jinja dynamics."""
    sections = []
    if environment_rules:
        sections.append(
            format_prompt_section(
                "Environment rules",
                f"Use these rules about how the environment operates to guide generation.\n\n{format_prompt_literal(environment_rules)}",
                level=3,
            )
        )
    if environment_dynamics_hint:
        sections.append(
            format_prompt_section(
                "Current environment dynamics",
                f"This guidance describes the current generated state. Use these values when planning reference actions and writing completion checks.\n\n{environment_dynamics_hint}",
                level=3,
            )
        )
    return "\n\n".join([PRIVATE_CONTEXT_PREAMBLE, *sections]) if sections else ""


def format_mcp_tool_spec(tool: Tool) -> dict[str, Any]:
    """Format one MCP tool specification for prompt and validation context."""
    return tool.model_dump(mode="json", by_alias=True, exclude_none=True)


@overload
def format_mcp_tool_servers(
    definitions: Sequence[McpServerDefinition], *, as_json: Literal[False] = False
) -> dict[str, list[dict[str, Any]]]: ...


@overload
def format_mcp_tool_servers(
    definitions: Sequence[McpServerDefinition], *, as_json: Literal[True]
) -> str: ...


def format_mcp_tool_servers(
    definitions: Sequence[McpServerDefinition], *, as_json: bool = False
) -> dict[str, list[dict[str, Any]]] | str:
    """Format canonical MCP tool specifications, optionally as prompt JSON."""
    tool_servers = {
        definition.name: [
            format_mcp_tool_spec(tool) for tool in definition.server.list_tool_specs()
        ]
        for definition in definitions
    }
    return serialize_data(tool_servers, indent=2) if as_json else tool_servers


def format_stressor_description_lookup() -> str:
    """Format a Jinja lookup from the sampled stressor to its description."""
    return f"{{{{ {serialize_data(STRESSOR_DESCRIPTIONS)}[stressor_template] }}}}"


def format_memory_dependency_source_description_lookup() -> str:
    """Format a Jinja lookup from the sampled dependency source to its description."""
    descriptions = serialize_data(MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS)
    return f"{{{{ {descriptions}[memory_dependency_source] }}}}"
