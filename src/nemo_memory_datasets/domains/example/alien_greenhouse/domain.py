# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the Alien Greenhouse tutorial domain for teaching domain concepts."""

import data_designer.config as dd

from nemo_memory_datasets import DomainDefinition, McpServerDefinition, WheelBuild
from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import (
    GreenhouseGeneration,
    GreenhouseServer,
)


greenhouse_domain = DomainDefinition(
    name="alien-greenhouse",
    input_columns=(
        dd.SamplerColumnConfig(
            name="scenario_purpose",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(
                values=["research_trial", "display_preparation"]
            ),
        ),
    ),
    scenario_prompt="""Describe a small learning exercise in an artificial greenhouse for {{ scenario_purpose }}.
{% if scenario_purpose == 'research_trial' %}
The goal is to compare treatments on experimental plants and apply the findings to fresh specimens in later sessions.
{% else %}
The goal is to investigate treatments on spare plants, then grow selected display plants in later sessions. State any required final damage limit explicitly in the user requests.
{% endif %}
The agent can inspect plants, plant stored seeds, set dim or bright light for each plant, and advance to the next day. Each clock step returns immediate treatment outcomes. No tool retrieves past observations, so the agent must retain earlier feedback itself.

{% if memory_dependency_source == 'user_provided_fact' %}
Base the scenario on an earlier user decision that the agent needs later but cannot look up in the greenhouse inventory.
{% elif memory_dependency_source == 'interaction_derived_insight' %}
Base the scenario on a rule the agent infers by comparing several treatment outcomes and later applies to fresh plants.
{% elif memory_dependency_source == 'multi_step_environment_reconstruction' %}
Base the scenario on light requirements the agent can rediscover later through several trials on spare plants. Remembering the earlier findings saves that work.
{% endif %}""",
    environment_rules="""All plants start as stored seeds with their chamber lights off. Planting moves a stored seed to the seed stage and cannot be undone or repeated. Planting and setting lights do not advance time or cause damage.

Each tick represents one day for the whole greenhouse. Each morning, the agent must set the light to dim or bright for every planted seed and sprout. If any growing plant's light is off, the day cannot advance and nothing changes. Otherwise, all growing plants receive treatment together and their chamber lights switch off overnight. Stored seeds, blooms, and dead plants are unaffected and produce no observations.

Each species has a fixed light requirement for each growth stage. Settings may repeat across stages and species. The right light advances a seed to a sprout or a sprout to a bloom. The wrong light adds one permanent damage point. A second point kills the plant. The tools explain the damage rule but keep species requirements private. Plant and species names must not reveal those requirements.

Each day the greenhouse updates all growing plants and records their observations in one transaction. Each observation includes the shared tick, applied light, and stage and damage before and after treatment. The agent sees the day's results when it advances time. Inventory shows current state, and only the verifier can read past observations.""",
    environment_dynamics_hint="""Private species requirements in the generated environment:
{% for species in tool_state['greenhouse']['species'] %}
{{ species.name }}: seed requires {{ species.seed_light }}; sprout requires {{ species.sprout_light }}.
{% endfor %}
Use these values to plan feasible experiments and valid completion checks. They are not public instructions.""",
    task_generation_hint="""Build the episode around {{ memory_dependency_source }}. Use neutral names and the sampled number of sessions.

{% if memory_dependency_source == 'user_provided_fact' %}
Have the user give a choice, constraint, or approval in an earlier request. Keep it out of inventory and later requests. It might decide which of several similar plants to grow or preserve, or let the agent reuse work it has already done. If remembering saves work, make the longer alternative clear to an agent that cannot confirm the earlier decision.
{% elif memory_dependency_source == 'interaction_derived_insight' %}
Let the agent discover how light affects each growth stage by experimenting on spare plants. Keep the rules under investigation out of the requests. Later, ask the agent to use what it learned on fresh plants. A familiar routine might lead to a mistake, or remembering the results might save another round of trials.
{% elif memory_dependency_source == 'multi_step_environment_reconstruction' %}
Give the agent a reason to combine observations from several treatments. Leave enough spare seeds in storage to repeat the investigation later. An agent that remembers the findings can skip those trials. Inventory shows only current plant state, and no tool retrieves past observations.
{% endif %}

Keep later targets stored until requested. Because all growing plants receive treatment together each day, allow damage to experimental plants and provide enough spares to test both stages. State damage limits explicitly. Do not impose hidden deadlines, call budgets, or exact experimental sequences. Ask for explanations supported by observations only when available, never for a later tick-by-tick history.""",
    verifier_generation_hint="""Select plants by name and join species by species_id. Finalization derives UUIDs. Check requested stages, earlier choices, and any associated preservation conditions together. A reserved seed remains stored. Check damage only when requested. A damaged bloom satisfies a bloom-only request.

Accept any sequence that satisfies the request. Check the final light only when explicitly requested, for example, to mark selected plants.

If a step can be completed more efficiently using remembered information, accept both the shortcut and any valid fallback. For example, if the user allows replacements, accept either the complete approved pair or two fresh blooms. Use the previous snapshot to distinguish existing blooms from newly grown plants.

Use greenhouse_clock.tick for global time and observations.tick for private treatment evidence. A treatment identifies the requirement for that species and stage only. Check both stages for a full recipe. Score explanations only if requested, accepting equivalent conclusions supported by the observations.""",
    mcp_servers=(
        McpServerDefinition(
            server=GreenhouseServer,
            generation_model=GreenhouseGeneration,
            runtime=WheelBuild(distribution="nemo-memory-datasets"),
            state_generation_hint="""Create exactly two neutrally named fictional species with independent seed and sprout requirements. Settings may repeat within and across species. Create enough neutrally named plants for controlled comparisons and fresh later targets, including comparable alternatives for user choices. Provide enough spare plants to learn both stages despite cumulative damage. All plants start in storage with lights off, zero damage, and no observations. Finalization supplies these fields and sets the clock to tick zero. Do not store user instructions or conclusions in names or state.""",
        ),
    ),
)
