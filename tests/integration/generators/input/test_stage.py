# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input stage configuration tests."""

from nemo_memory_datasets.domains.example.alien_greenhouse.domain import (
    greenhouse_domain,
)

import data_designer.config as dd

from nemo_memory_datasets.config import GenerationConfig
from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.generators.stages.input import build_input_stage
from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
)


def test_input_stage_mounts_native_seed_source(stage_model_setup, tmp_path):
    seed_path = tmp_path / "seed-data.jsonl"
    seed_path.write_text('{"title": "Login failure"}\n', encoding="utf-8")
    seed_source = dd.LocalFileSeedSource(path=str(seed_path))
    input_stage = build_input_stage(
        GenerationConfig(
            domain=greenhouse_domain,
            seed_source=seed_source,
            model_setup=stage_model_setup,
        )
    )

    seed_config = input_stage.builder.get_seed_config()
    assert seed_config is not None
    assert seed_config.source == seed_source
    assert seed_config.sampling_strategy == dd.SamplingStrategy.ORDERED


def test_input_stage_dependency_source_includes_environment_with_tools(
    stage_model_setup,
) -> None:
    input_stage = build_input_stage(
        GenerationConfig(domain=greenhouse_domain, model_setup=stage_model_setup)
    )
    dependency_source = input_stage.builder.get_column_config(
        "memory_dependency_source"
    )
    assert isinstance(dependency_source, dd.SamplerColumnConfig)
    assert dependency_source.params.values == list(
        MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS
    )


def test_input_stage_dependency_source_excludes_environment_without_tools(
    stage_model_setup,
) -> None:
    input_stage = build_input_stage(
        GenerationConfig(
            domain=DomainDefinition(
                name="tool-free",
                input_columns=(),
                scenario_prompt="Describe a broad goal.",
            ),
            model_setup=stage_model_setup,
        )
    )
    dependency_source = input_stage.builder.get_column_config(
        "memory_dependency_source"
    )

    assert isinstance(dependency_source, dd.SamplerColumnConfig)
    assert dependency_source.params.values == [
        "user_provided_fact",
        "interaction_derived_insight",
    ]
