# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundled domain registry for the public dataset package."""

from nemo_memory_datasets.domains.inbound_supply_coordination.domain import (
    inbound_supply_coordination_domain,
)
from nemo_memory_datasets.domains.registry import DomainRegistry
from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

DOMAIN_REGISTRY = DomainRegistry()
DOMAIN_REGISTRY.register(inbound_supply_coordination_domain)
DOMAIN_REGISTRY.register(greenhouse_domain)
