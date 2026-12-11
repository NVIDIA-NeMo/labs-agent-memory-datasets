# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Importable MCP server definitions shared by generation and Harbor."""

import re
from typing import Self

from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nemo_memory_datasets.tool_servers.server import StatefulMcpServer
from nemo_memory_datasets.tool_servers.state import SqliteSeed


class _Runtime(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WheelBuild(_Runtime):
    """Development Docker build backed by an explicitly supplied wheel."""

    distribution: str = Field(
        min_length=1,
        pattern=r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$",
    )


class ContainerImage(_Runtime):
    """Prebuilt MCP server image used for portable datasets."""

    image: str = Field(min_length=1, pattern=r"^[^\s$]+$")


class McpServerDefinition(BaseModel):
    """One domain MCP server and the deployment Harbor should package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    server: type[StatefulMcpServer]
    runtime: WheelBuild | ContainerImage
    generation_model: type[BaseModel] | None = Field(
        default=None,
        description=(
            "Optional Pydantic model exposed to state generation. When it differs "
            "from the store's seed_model, that final model must define "
            "from_generated(generated)."
        ),
    )
    state_generation_hint: str = Field(
        default="",
        description=(
            "Optional server-specific guidance appended to the generic initial-state "
            "generation prompt. Use it for state constraints the Pydantic model "
            "cannot express. Jinja templates can reference row inputs, blueprint, "
            "and scenario_description."
        ),
    )
    seed_finalizer_columns: tuple[str, ...] = Field(
        default=(),
        description="Row columns to pass as keyword arguments to from_generated.",
    )
    port: int = Field(default=8000, ge=1, le=65535, strict=True)

    @model_validator(mode="after")
    def validate_state_generation(self) -> Self:
        if "tool_state" in extract_keywords_from_jinja2_template(
            self.state_generation_hint
        ):
            raise ValueError(
                "state_generation_hint cannot reference tool_state before state creation."
            )
        if self.seed_finalizer_columns and (
            self.generation_model is None or self.generation_model is self.seed_model
        ):
            raise ValueError(
                "seed_finalizer_columns requires a distinct generation_model."
            )
        return self

    @field_validator("server")
    @classmethod
    def validate_server(
        cls,
        server: type[StatefulMcpServer],
    ) -> type[StatefulMcpServer]:
        name = getattr(server, "name", None)
        if not isinstance(name, str):
            raise ValueError("MCP server must declare a string name.")
        if len(name) > 59 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
            raise ValueError(
                "MCP server name must be at most 59 lowercase letters, digits, or "
                "hyphens."
            )
        state_model = getattr(getattr(server, "store_type", None), "seed_model", None)
        if not isinstance(state_model, type) or not issubclass(state_model, SqliteSeed):
            raise ValueError("MCP server must declare a SqliteSeed model.")
        state_model.table_models()
        return server

    @property
    def name(self) -> str:
        """Stable dataset and runtime key declared by the server class."""
        return self.server.name

    @property
    def seed_model(self) -> type[SqliteSeed]:
        """Finalized database input accepted by the server's store."""
        return self.server.store_type.seed_model

    @property
    def verifier_schema(self) -> str:
        """SQLite schema visible to generated final-state checks."""
        return self.server.store_type.schema_sql()


__all__ = [
    "ContainerImage",
    "McpServerDefinition",
    "WheelBuild",
]
