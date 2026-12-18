# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative domain definitions shared across generation stages."""

from __future__ import annotations

from typing import Self

from data_designer.config.column_types import ColumnConfigT
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nemo_memory_datasets.tool_servers import McpServerDefinition


class DomainDefinition(BaseModel):
    """Declarative configuration shared across a domain's generation stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(
        description="Stable domain identifier used by registries and CLI selection."
    )
    input_columns: tuple[ColumnConfigT, ...] = Field(
        description=(
            "Columns sampled as part of describing the scenario for this domain."
        )
    )
    scenario_prompt: str = Field(
        description=(
            "Domain-specific Data Designer Jinja guidance used to generate "
            "scenario_description. The library wraps it with the shared scenario-level "
            "output contract. Describe the domain context that downstream stages turn "
            "into tasks rather than exact entities, state, or task instructions. "
            "Reference input columns or mounted seed fields with expressions such "
            "as '{{ field_name }}'."
        )
    )
    task_generation_hint: str | None = Field(
        default=None,
        description=(
            "Optional domain-specific guidance appended to the task-blueprint and "
            "task-generation prompts. Use it for constraints that every "
            "generated task should follow, not for scenario-generation instructions. "
            "Supports Jinja references to sampled inputs and scenario_description. "
            "Generated state and tasks are not available."
        ),
    )
    environment_rules: str | None = Field(
        default=None,
        description=(
            "Static private description of how the simulated environment operates "
            "for generation and review across all stages, starting from scenario "
            "generation. Does not support Jinja templating; use "
            "environment_dynamics_hint for generated state."
        ),
    )
    environment_dynamics_hint: str | None = Field(
        default=None,
        description=(
            "Private Jinja guidance rendered from row inputs and the current "
            "tool_state for reference planning, completion checks, and review."
        ),
    )
    verifier_generation_hint: str | None = Field(
        default=None,
        description=(
            "Optional domain-specific guidance appended to completion-check "
            "generation. Use it for verifier schemas and grading constraints that "
            "must not influence generated task requests."
        ),
    )
    mcp_servers: tuple[McpServerDefinition, ...] = Field(
        default=(),
        description=(
            "MCP servers available in the domain. Each definition may provide "
            "server-specific guidance for generic initial-state generation."
        ),
    )

    @model_validator(mode="after")
    def _validate_definition(self) -> Self:
        server_names = [server.name for server in self.mcp_servers]
        if len(server_names) != len(set(server_names)):
            raise ValueError(f"Domain {self.name!r} has duplicate MCP server names.")
        environment_rules_references = extract_keywords_from_jinja2_template(
            self.environment_rules or ""
        )
        if environment_rules_references:
            raise ValueError(
                f"environment_rules cannot reference {sorted(environment_rules_references)}. "
                "environment_rules must be a static string without Jinja templates; "
                "use environment_dynamics_hint for generated state or "
                "scenario_prompt for sampled inputs."
            )
        unavailable_task_hint_columns = {
            "tool_state",
            "blueprint",
            "dataset_task",
            "verifier",
        }
        task_generation_hint_references = extract_keywords_from_jinja2_template(
            self.task_generation_hint or ""
        )
        invalid_task_hint_references = (
            task_generation_hint_references & unavailable_task_hint_columns
        )
        if invalid_task_hint_references:
            raise ValueError(
                f"task_generation_hint cannot reference {sorted(invalid_task_hint_references)}. "
                "Only sampled inputs and scenario_description are available."
            )
        return self
