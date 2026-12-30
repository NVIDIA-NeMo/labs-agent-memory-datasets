# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Domain definition validation tests."""

import pytest

from nemo_memory_datasets.domains import DomainDefinition


@pytest.mark.parametrize(
    ("template", "field"),
    [
        ("{{ tool_state }}", "tool_state"),
        ("{{ scenario_description }}", "scenario_description"),
        ("{{ delay_days }}", "delay_days"),
        ("{% if delay_days %}check{% endif %}", "delay_days"),
    ],
)
def test_environment_rules_reject_jinja_fields(template, field):
    with pytest.raises(ValueError, match=f"environment_rules.*{field}"):
        DomainDefinition(
            name="notes",
            input_columns=(),
            scenario_prompt="Describe a record review.",
            environment_rules=template,
        )


def test_environment_rules_accept_static_text_with_json_braces():
    rules = 'Transport rates: {"freight": {"standard": {"transit_days": 3}}}.'
    domain = DomainDefinition(
        name="notes",
        input_columns=(),
        scenario_prompt="Describe a record review.",
        environment_rules=rules,
    )
    assert domain.environment_rules == rules


@pytest.mark.parametrize(
    ("template", "field"),
    [
        ("{{ blueprint }}", "blueprint"),
        ("{{ dataset_task }}", "dataset_task"),
        ("{{ tool_state }}", "tool_state"),
        ("{% if verifier %}check{% endif %}", "verifier"),
    ],
)
def test_task_generation_hint_rejects_unavailable_generated_fields(template, field):
    with pytest.raises(ValueError, match=f"task_generation_hint.*{field}"):
        DomainDefinition(
            name="notes",
            input_columns=(),
            scenario_prompt="Describe a record review.",
            task_generation_hint=template,
        )


def test_task_generation_hint_accepts_sampled_inputs_and_scenario_description():
    domain = DomainDefinition(
        name="notes",
        input_columns=(),
        scenario_prompt="Describe a record review.",
        task_generation_hint=(
            "{% if memory_dependency_source == 'user_provided_fact' %}"
            "Include explicit user choice for {{ scenario_description }}."
            "{% endif %}"
        ),
    )
    assert domain.task_generation_hint is not None
