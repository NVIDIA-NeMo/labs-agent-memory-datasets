# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared prompt formatting tests."""

from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

from nemo_memory_datasets.memory_concepts import (
    MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS,
    STRESSOR_DESCRIPTIONS,
)
from nemo_memory_datasets.prompts import (
    format_memory_dependency_source_description_lookup,
    format_prompt_literal,
    format_prompt_section,
    format_stressor_description_lookup,
    private_guidance_prompt,
)


def test_format_prompt_section() -> None:
    assert format_prompt_section("Scenario", "A concrete scenario.") == (
        "## Scenario\n\nA concrete scenario."
    )
    assert format_prompt_section("Rules", "Static rules.", level=3) == (
        "### Rules\n\nStatic rules."
    )


def test_format_stressor_description_lookup() -> None:
    template = ImmutableSandboxedEnvironment(undefined=StrictUndefined).from_string(
        format_stressor_description_lookup()
    )

    assert (
        template.render(stressor_template="staleness")
        == STRESSOR_DESCRIPTIONS["staleness"]
    )


def test_format_memory_dependency_source_description_lookup() -> None:
    template = ImmutableSandboxedEnvironment(undefined=StrictUndefined).from_string(
        format_memory_dependency_source_description_lookup()
    )

    assert (
        template.render(memory_dependency_source="user_provided_fact")
        == (MEMORY_DEPENDENCY_SOURCE_DESCRIPTIONS["user_provided_fact"])
    )


def test_format_prompt_literal_preserves_jinja_syntax() -> None:
    literal = 'The tool prints {% raw %}{{ record_id }}{% endraw %} and "café".'
    rendered = (
        ImmutableSandboxedEnvironment(undefined=StrictUndefined)
        .from_string(format_prompt_literal(literal))
        .render()
    )

    assert rendered == literal


def test_private_guidance_prompt_keeps_environment_rules_literal() -> None:
    rules = "Static rules with literal {{ not_a_column }} and {% raw %}{{ raw_token }}{% endraw %}."
    prompt = private_guidance_prompt(
        rules,
        "Dynamic value: {{ state_value }}.",
    )
    rendered = (
        ImmutableSandboxedEnvironment(undefined=StrictUndefined)
        .from_string(prompt)
        .render(state_value="observed")
    )

    assert rules in rendered
    assert "Dynamic value: observed." in rendered
