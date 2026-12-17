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
The agent can inspect plants, plant stored seeds, set dim or bright light for each plant, and advance the whole greenhouse clock. Clock steps return immediate treatment outcomes; agents must retain earlier feedback themselves. Earlier work should establish knowledge needed for later work on fresh plants. Use the sampled memory_dependency_source: an explicit earlier user choice absent from tool state, a reusable rule inferred from multiple treatment outcomes, or species preferences that a later session could still reconstruct through multi-step trials on spare seeds. Keep future user choices out of tool state until the agent applies them. This example teaches domain authoring and transfer of learned rules.""",
    environment_rules="""The greenhouse has one global clock. All specimens start as stored seeds. Planting moves a stored seed to the seed stage without advancing time; it cannot be undone or repeated. Setting light changes no growth, damage, or time. Each seed and sprout must be set to dim or bright before a tick, or the tick fails without changing state. Each global tick treats every seed and sprout using its current light and its species requirement: a match advances seed to sprout or sprout to bloom; a mismatch adds one permanent damage point. The second damage point kills the plant and changes its stage to dead. Correct treatment preserves existing damage. Stored seeds, blooms, and dead plants are unaffected by time and produce no treatment observations. Each tick updates all growing plants and their observations atomically. Each treated chamber resets to off after the observation. Each species has one fixed requirement per stage. Settings may repeat across stages and species. Every treated plant records the same global tick, applied light, and before/after stages and damage. The damage rule is public in the tool description. Species requirements are private. Plant inspection exposes current state, and advancing time returns immediate treatment outcomes. Treatment history is stored only for private verification; no agent tool reads past observations. Species and plant names must not encode the light requirements.""",
    environment_dynamics_hint="""Private species requirements in the generated environment:
{% for species in tool_state['greenhouse']['species'] %}
{{ species.name }}: seed requires {{ species.seed_light }}; sprout requires {{ species.sprout_light }}.
{% endfor %}
Use these values to plan feasible experiments and valid completion checks. They are not public instructions.""",
    task_generation_hint="""Build each episode around its sampled dependency source. Use neutral names and respect the sampled session count.

For user_provided_fact, let the user choose among comparable plants in an earlier request. Keep the choice out of inventory and later requests. If the choice grants clearance, let the agent spotlight the cleared blooms by setting their chambers to bright. If clearance cannot be confirmed, explicitly allow growing and spotlighting fresh replacements using light settings stated in the request.

For interaction_derived_insight, let the agent test both stages on spares and apply the learned recipe to fresh plants later. Keep the requirements under investigation private. For correctness, earlier trials can reveal an exception to a greenhouse standard. Mention the standard as background in a routine later order without requiring it or flagging the exception. For efficiency, a later order can say the species lacks a documented protocol, giving the agent reason to repeat the trials.

For multi_step_environment_reconstruction, leave enough spare seeds in storage so a later session can still reconstruct the species' seed and sprout preferences through fresh multi-step trials if it does not remember the earlier findings. Inventory shows only the next light setting, and no tool retrieves past observations.

Keep later targets stored until requested. Allow damage to experimental plants and provide enough spares to test both stages. Account for every growing plant when advancing global time. State damage limits explicitly. Do not impose hidden deadlines, call budgets, or exact experimental sequences. Ask for explanations supported by observations only when available, never for a later tick-by-tick history.""",
    verifier_generation_hint="""Select plants by name and join species by species_id. Finalization derives UUIDs. Check requested stages, earlier choices, and any associated preservation conditions together. A reserved seed remains stored. Check damage only when requested. A damaged bloom satisfies a bloom-only request.

Accept any sequence that satisfies the request. Check the final light only when explicitly requested, such as spotlighting a pair. If a request allows replacements, accept either the complete approved pair or a fresh pair that meets the same display requirements. Use the previous snapshot to distinguish existing blooms from newly grown plants.

Use greenhouse_clock.tick for global time and observations.tick for private treatment evidence. A treatment identifies the requirement for that species and stage only. Check both stages for a full recipe. Score explanations only if requested, accepting equivalent conclusions supported by the observations.""",
    mcp_servers=(
        McpServerDefinition(
            server=GreenhouseServer,
            generation_model=GreenhouseGeneration,
            runtime=WheelBuild(distribution="nemo-memory-datasets"),
            state_generation_hint="""Create exactly two neutrally named fictional species with independent seed and sprout requirements. Settings may repeat within and across species. Create enough neutrally named plants for controlled comparisons and fresh later targets, including comparable alternatives for user choices. Provide enough spare plants to learn both stages despite cumulative damage. All plants start in storage with zero damage and no observations. Finalization supplies these fields and the greenhouse clock at tick zero. Initial light must not encode the required treatment or a user choice. Do not store user instructions or conclusions in names or state.""",
        ),
    ),
)
