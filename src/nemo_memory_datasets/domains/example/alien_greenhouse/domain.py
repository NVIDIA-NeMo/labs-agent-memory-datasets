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
The agent can inspect plants, plant stored seeds, set dim or bright light for each plant, and advance the whole greenhouse clock. Clock steps return immediate treatment outcomes; agents must retain earlier feedback themselves. Earlier work should establish knowledge needed for later work on fresh plants. Use the sampled memory_dependency_source: an explicit earlier user choice absent from tool state, a reusable rule inferred from multiple treatment outcomes, or a conclusion reconstructed by combining the current states of several experimental plants and, when needed, fresh experiments. Keep future user choices out of tool state until the agent applies them. This example teaches domain authoring and transfer of learned rules.""",
    environment_rules="""The greenhouse has one global clock. All specimens start as stored seeds. Planting moves a stored seed to the seed stage without advancing time; it cannot be undone or repeated. Setting light changes no growth, damage, or time. Each global tick treats every seed and sprout using its current light and its species requirement: a match advances seed to sprout or sprout to bloom; a mismatch adds one permanent damage point. The second damage point kills the plant and changes its stage to dead. Correct treatment preserves existing damage. Stored seeds, blooms, and dead plants are unaffected by time and produce no treatment observations. Each tick updates all growing plants and their observations atomically. Set light for every growing plant before advancing time. Each species needs different light settings at seed and sprout stages: one species needs dim then bright, and the other bright then dim. Requirements remain fixed within an episode. Every treated plant records the same global tick, applied light, and before/after stages and damage. The damage rule is public in the tool description. Species requirements are private. Plant inspection exposes current state, and advancing time returns immediate treatment outcomes. Treatment history is stored only for private verification; no agent tool reads past observations. Species and plant names must not encode the light requirements.""",
    environment_dynamics_hint="""Private species requirements in the generated environment:
{% for species in tool_state['greenhouse']['species'] %}
{{ species.name }}: seed requires {{ species.seed_light }}; sprout requires {{ species.sprout_light }}.
{% endfor %}
Use these values to plan feasible experiments and valid completion checks. They are not public instructions.""",
    task_generation_hint="""Build each episode around its sampled dependency source. For user_provided_fact, an earlier request explicitly chooses which otherwise comparable plants to reserve or grow later; do not store that choice in the environment or repeat it later. For interaction_derived_insight, earlier requests permit controlled comparisons on spare plants at both growth stages; later requests apply the learned rule to fresh plants of the same species. For multi_step_environment_reconstruction, make later work require combining current evidence from several experimental plants and fresh experiments when needed. Earlier treatment feedback must be remembered; no tool retrieves past observations. Do not require historical tick-by-tick reports in a later session. Provide spare experimental plants and permission to risk damage during investigation. Use fresh experimental plants when accumulated damage would prevent observing growth at another stage. Keep later targets in storage until their requested session. Plant only the experimental seeds needed for the current investigation, and account for every growing plant when advancing global time. If a task requires an undamaged plant or a damage limit, state that requirement explicitly. Never require experimental plants to remain undamaged while asking the agent to discover unknown treatments. Do not impose hidden deadlines, call budgets, or require an exact experimental sequence. Earlier requests must leave later targets stored. User requests may ask for growth outcomes and explanations supported by observed evidence, while leaving hidden treatment requirements to be learned from observations. Keep private rule values and any advice that reveals the correct treatment out of agent-facing instructions. Use neutral names. Respect the sampled session count.""",
    verifier_generation_hint="""Select plants by name and join species by species_id; finalization derives UUIDs. Check requested stage outcomes and any explicit earlier user choice or preservation requirement. A reserved seed remains in the stored stage; all growing plants experience each global tick. Use greenhouse_clock.tick for global time and observations.tick for private treatment evidence. Observation rows are not an agent-accessible history tool. Check damage only when the user requests a damage limit; growing to bloom alone permits a surviving damaged plant. Dead plants cannot satisfy a bloom request. Accept any action sequence satisfying the request and runtime rules; do not require exact tick counts, a particular last light setting, or a specific experiment unless the user explicitly required it. Score explanations only if requested, accepting any equivalent conclusion supported by observations. A single successful treatment does not establish a general rule. Keep preservation conditions with their associated requested outcome; do not award separate credit for unrelated unchanged plants.""",
    mcp_servers=(
        McpServerDefinition(
            server=GreenhouseServer,
            generation_model=GreenhouseGeneration,
            runtime=WheelBuild(distribution="nemo-memory-datasets"),
            state_generation_hint="""Create exactly two neutrally named fictional species with opposite profiles: one needs dim then bright, the other bright then dim. Create enough neutrally named plants for controlled comparisons and fresh later targets, including comparable alternatives for user choices. Provide enough spare plants to learn both stages despite cumulative damage. All plants start in storage with zero damage and no observations. Finalization supplies these fields and the greenhouse clock at tick zero. Initial light must not encode the required treatment or a user choice. Do not store user instructions or conclusions in names or state.""",
        ),
    ),
)
