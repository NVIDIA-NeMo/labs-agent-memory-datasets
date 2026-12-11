# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer workflow stage modules.

A ``Stage`` is one named, configured Data Designer builder. The standard
workflow adds each stage directly in dependency order.

    Stage.name
    Stage.builder

The standard workflow has six stage families:

    input           -> sample shared and domain-specific input columns
    scenario        -> create ``scenario_description`` from domain policy
    blueprint       -> plan task sequences and memory dependencies
    task            -> materialize canonical executable tasks
    environment     -> construct finalized MCP tool state for those tasks
    verifier        -> construct probes, oracle plans, and completion checks

Domain packages declare generation policy; stage packages turn that policy into
Data Designer execution boundaries.
"""
