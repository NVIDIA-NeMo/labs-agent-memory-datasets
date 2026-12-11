# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fake counter domain for viewer schema selection and save tests."""

from nemo_memory_datasets.domains import DomainDefinition, DomainRegistry
from nemo_memory_datasets.tool_servers import McpServerDefinition, WheelBuild
from tests.state_stores import CounterServer


class FakeCountersServer(CounterServer):
    name = "fake-counters"


DOMAIN_REGISTRY = DomainRegistry()
DOMAIN_REGISTRY.register(
    DomainDefinition(
        name="fake-viewer-domain",
        input_columns=(),
        scenario_prompt="Fake domain for viewer tests.",
        mcp_servers=(
            McpServerDefinition(
                server=FakeCountersServer,
                runtime=WheelBuild(distribution="fake-viewer-tests"),
            ),
        ),
    )
)
