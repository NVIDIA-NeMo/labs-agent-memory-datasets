# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for importable tool-server definitions."""

import pytest
from pydantic import ValidationError

from nemo_memory_datasets.tool_servers import (
    ContainerImage,
    McpServerDefinition,
    WheelBuild,
)
from tests.state_stores import ItemSeed, ItemServer


class ExampleServer(ItemServer):
    name = "example"


def test_mcp_server_definition_exposes_server_contract() -> None:
    runtime = WheelBuild(distribution="example-tools")

    definition = McpServerDefinition(
        server=ExampleServer,
        runtime=runtime,
        state_generation_hint="Include mutable example items.",
        port=8123,
    )

    assert definition.name == "example"
    assert definition.seed_model is ItemSeed
    assert "CREATE TABLE items" in definition.verifier_schema
    assert definition.runtime is runtime
    assert definition.state_generation_hint == "Include mutable example items."
    assert definition.port == 8123


@pytest.mark.parametrize(
    "name",
    ["", "Example", "example_server", "-example", "example-", "n" * 60],
)
def test_mcp_server_definition_requires_safe_name(name: str) -> None:
    class InvalidNameServer(ExampleServer):
        pass

    InvalidNameServer.name = name

    with pytest.raises(ValidationError, match="name"):
        McpServerDefinition(
            server=InvalidNameServer,
            runtime=ContainerImage(image="example:latest"),
        )


@pytest.mark.parametrize("port", [True, 0, 65536, 8000.0])
def test_mcp_server_definition_requires_valid_port(port: object) -> None:
    with pytest.raises(ValidationError, match="port"):
        McpServerDefinition(
            server=ExampleServer,
            runtime=ContainerImage(image="example:latest"),
            port=port,  # type: ignore[arg-type]
        )


def test_mcp_server_definition_requires_stateful_server() -> None:
    with pytest.raises(ValidationError, match="subclass"):
        McpServerDefinition(
            server=object,  # type: ignore[arg-type]
            runtime=ContainerImage(image="example:latest"),
        )


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("name", None, "string name"),
        ("store_type", object, "SqliteSeed model"),
    ],
)
def test_mcp_server_definition_requires_declared_server_contract(
    attribute: str, value: object, message: str
) -> None:
    class InvalidContractServer(ExampleServer):
        pass

    setattr(InvalidContractServer, attribute, value)

    with pytest.raises(ValidationError, match=message):
        McpServerDefinition(
            server=InvalidContractServer,
            runtime=ContainerImage(image="example:latest"),
        )


def test_mcp_server_definition_requires_supported_runtime() -> None:
    with pytest.raises(ValidationError, match="runtime"):
        McpServerDefinition(
            server=ExampleServer,
            runtime=object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("image", ["", "example image", "example:$TAG"])
def test_container_image_requires_portable_reference(image: str) -> None:
    with pytest.raises(ValidationError):
        ContainerImage(image=image)


@pytest.mark.parametrize("distribution", ["", "-example", "example package", "x$"])
def test_wheel_build_requires_distribution_name(distribution: str) -> None:
    with pytest.raises(ValidationError):
        WheelBuild(distribution=distribution)
