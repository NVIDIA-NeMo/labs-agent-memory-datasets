# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain registry and task schema validation tests."""

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd
import pytest
from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.model_setup import ModelSetup
from nemo_memory_datasets.registry import DOMAIN_REGISTRY
from nemo_memory_datasets.domains import (
    DomainDefinition,
    DomainRegistry,
    get_domain,
    load_domain_module,
    register_domain,
)
from nemo_memory_datasets.generators.stages.scenario import build_scenario_stage
from nemo_memory_datasets.generators.stages.input import build_input_stage
from nemo_memory_datasets.constants import SCENARIO_DESCRIPTION_COLUMN
from nemo_memory_datasets.memory_concepts import (
    STRESSOR_DESCRIPTIONS,
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
)


TEST_MODEL = dd.ModelConfig(
    alias="test-model",
    model="test-model",
    provider="test-provider",
    inference_parameters=dd.ChatCompletionInferenceParams(),
)

TEST_MODEL_SETUP = ModelSetup(
    provider=dd.ModelProvider(
        name=TEST_MODEL.provider, endpoint="http://localhost", provider_type="openai"
    ),
    model=TEST_MODEL,
)


def test_greenhouse_domain_renders_shared_scenario_context():
    stage = build_scenario_stage(
        GenerationConfig(domain=greenhouse_domain, model_setup=TEST_MODEL_SETUP)
    )
    prompt = stage.builder.get_column_config(
        SCENARIO_DESCRIPTION_COLUMN
    ).generator_params.generation.prompt
    rendered = (
        ImmutableSandboxedEnvironment(undefined=StrictUndefined)
        .from_string(prompt)
        .render(
            scenario_purpose="research_trial",
            stressor_template="staleness",
            memory_dependency_source="user_provided_fact",
        )
    )
    assert "research_trial" in rendered
    assert MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS["user_provided_fact"] in rendered


def test_domain_sampler_reaches_input_stage():
    domain = greenhouse_domain.model_copy(
        update={
            "input_columns": (
                dd.SamplerColumnConfig(
                    name="scenario_kind",
                    sampler_type=dd.SamplerType.CATEGORY,
                    params=dd.CategorySamplerParams(
                        values=["inspect", "grow"], weights=[0.25, 0.75]
                    ),
                ),
            )
        }
    )
    stage = build_input_stage(
        GenerationConfig(domain=domain, model_setup=TEST_MODEL_SETUP)
    )
    column = stage.builder.get_column_config("scenario_kind")
    assert column.params.values == ["inspect", "grow"]
    assert column.params.weights == pytest.approx([0.25, 0.75])


def test_builtin_registry_contains_bundled_domains():
    assert set(DOMAIN_REGISTRY) == {
        "alien-greenhouse",
        "inbound-supply-coordination",
    }


def test_unknown_domain_raises():
    with pytest.raises(KeyError, match="Unknown domain"):
        get_domain("nonexistent")


def test_register_domain_is_idempotent_for_the_same_object():
    assert register_domain(greenhouse_domain) is greenhouse_domain
    assert register_domain(greenhouse_domain) is greenhouse_domain
    assert get_domain(greenhouse_domain.name) is greenhouse_domain


def test_custom_domain_cannot_claim_a_registered_name():
    register_domain(greenhouse_domain)
    with pytest.raises(ValueError, match="already registered"):
        register_domain(greenhouse_domain.model_copy())


def test_domain_registry_merges_module_local_registries():
    domain = DomainDefinition(
        name="custom-domain",
        input_columns=(),
        scenario_prompt="Build a custom scenario.",
    )
    module_registry = DomainRegistry()
    module_registry.register(domain)
    registry = DomainRegistry()

    registry.merge(module_registry)

    assert registry[domain.name] is domain

    conflicting_registry = DomainRegistry()
    conflicting_registry.register(domain.model_copy())
    with pytest.raises(
        ValueError, match="Domain 'custom-domain' is already registered"
    ):
        registry.merge(conflicting_registry)


def test_load_domain_module_requires_a_module_registry():
    with pytest.raises(ValueError, match="must resolve to a DomainRegistry"):
        load_domain_module(
            "nemo_memory_datasets.domains.example.alien_greenhouse.domain:greenhouse_domain"
        )


def test_load_domain_module_requires_an_explicit_registry_reference():
    with pytest.raises(ValueError, match="must use '<module>:<attribute>'"):
        load_domain_module("custom_domain_registry")


def test_scenario_stage_uses_shared_memory_concept_stressors():
    domain = greenhouse_domain
    stage = build_input_stage(
        GenerationConfig(domain=domain, model_setup=TEST_MODEL_SETUP)
    )
    stressor_column = next(
        column
        for column in stage.builder.get_column_configs()
        if isinstance(column, dd.SamplerColumnConfig)
        and column.name == "stressor_template"
    )

    assert isinstance(stressor_column.params, dd.CategorySamplerParams)
    assert stressor_column.params.values == list(STRESSOR_DESCRIPTIONS)
