# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain registries and process-local domain lookup."""

from collections.abc import Iterator, Mapping
from importlib import import_module

from nemo_memory_datasets.domains.base import DomainDefinition


class DomainRegistry(Mapping[str, DomainDefinition]):
    """Map stable domain names to importable domain definitions."""

    def __init__(self) -> None:
        self._domains: dict[str, DomainDefinition] = {}

    def __getitem__(self, name: str) -> DomainDefinition:
        return self._domains[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._domains)

    def __len__(self) -> int:
        return len(self._domains)

    def _validate_registration(self, domain: DomainDefinition) -> None:
        existing = self._domains.get(domain.name)
        if existing is not None and existing is not domain:
            raise ValueError(f"Domain {domain.name!r} is already registered.")

    def register(self, domain: DomainDefinition) -> DomainDefinition:
        """Register a domain and return the same object for inline assignment."""
        self._validate_registration(domain)
        self._domains[domain.name] = domain
        return domain

    def merge(self, other: "DomainRegistry") -> None:
        """Merge another registry, rejecting conflicting definitions."""
        for domain in other.values():
            self._validate_registration(domain)
        self._domains.update(other)


_MERGED_DOMAIN_REGISTRY: DomainRegistry | None = None


def _load_domain_registry(reference: str) -> DomainRegistry:
    module_name, separator, attribute_name = reference.partition(":")
    if not separator or not module_name or not attribute_name or ":" in attribute_name:
        raise ValueError(
            f"Domain registry reference {reference!r} must use '<module>:<attribute>'."
        )

    try:
        module = import_module(module_name)
    except Exception as exc:
        raise ValueError(
            f"Could not import domain registry module {module_name!r}: {exc}"
        ) from exc

    module_registry = getattr(module, attribute_name, None)
    if not isinstance(module_registry, DomainRegistry):
        raise ValueError(
            f"Domain registry reference {reference!r} must resolve to a DomainRegistry."
        )
    return module_registry


def _get_merged_domain_registry() -> DomainRegistry:
    global _MERGED_DOMAIN_REGISTRY
    if _MERGED_DOMAIN_REGISTRY is None:
        from nemo_memory_datasets.registry import (
            DOMAIN_REGISTRY as builtin_registry,
        )

        registry = DomainRegistry()
        registry.merge(builtin_registry)
        _MERGED_DOMAIN_REGISTRY = registry
    return _MERGED_DOMAIN_REGISTRY


def load_domain_module(registry_reference: str | None) -> None:
    """Merge the built-in and optional referenced domain registries."""
    registry = _get_merged_domain_registry()
    if registry_reference is not None:
        registry.merge(_load_domain_registry(registry_reference))


def register_domain(domain: DomainDefinition) -> DomainDefinition:
    """Register one domain in the shared process-local registry."""
    return _get_merged_domain_registry().register(domain)


def get_domain(name: str) -> DomainDefinition:
    registry = _get_merged_domain_registry()
    try:
        return registry[name]
    except KeyError:
        available = ", ".join(sorted(registry)) or "(none)"
        raise KeyError(f"Unknown domain {name!r}. Available: {available}") from None


def list_domains() -> list[str]:
    return sorted(_get_merged_domain_registry())
