# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative domain definitions for dataset generation."""

from nemo_memory_datasets.domains.base import DomainDefinition
from nemo_memory_datasets.domains.registry import (
    DomainRegistry,
    get_domain,
    list_domains,
    load_domain_module,
    register_domain,
)

__all__ = [
    "DomainDefinition",
    "DomainRegistry",
    "get_domain",
    "list_domains",
    "load_domain_module",
    "register_domain",
]
