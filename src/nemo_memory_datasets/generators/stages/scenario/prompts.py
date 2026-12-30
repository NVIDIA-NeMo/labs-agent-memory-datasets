# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt construction for scenario generation."""

from nemo_memory_datasets.prompts import (
    GLOBAL_EXECUTION_MODEL,
    format_memory_dependency_source_description_lookup,
    format_prompt_section,
    format_stressor_description_lookup,
    private_guidance_prompt,
)


SCENARIO_GENERATION_BACKGROUND = """\
You are generating a scenario-level design brief for a memory benchmark. Later
pipeline stages will turn this brief into a task blueprint, executable user
messages, checks, and initial environment state.
"""

SCENARIO_MEMORY_DEPENDENCY_SOURCE = f"""\
Use **{{{{ memory_dependency_source }}}}** as the primary source of the memory dependency:

{format_memory_dependency_source_description_lookup()}

Make this source materially determine where the later-needed information comes from. Do not substitute a generic preference, policy, or user profile merely because it is easy to express in the domain.
"""

SCENARIO_GENERATION_INSTRUCTIONS = """\
Describe all of the following at a conceptual level:

- the user's broad goal;
- how that goal or its constraints evolve across sessions, without choosing an
  exact session count or writing a per-session action plan; and
- what prior information, decision, or derived insight later work must remember, and why it matters.

Make the memory dependency nontrivial to recover in a later session and honor the sampled source above. Do not use current resource contents, membership, status, or other state that a later agent can recover with a straightforward list, get, or search operation merely because an earlier task also observed or changed it.

Use the sampled constraints in the domain guidance. You may name broad kinds of
operations supported by the domain, but leave their concrete realization to
later stages.

Do not write user utterances, numbered tasks, step briefs, dependency records,
or expected agent responses. Do not invent the eventual task's specific people,
events, documents, resources, names, identifiers, paths, state inventories, tool
calls, arguments, mutations, or outcomes.

Return only the concise scenario brief.
"""


def build_scenario_prompt(
    domain_prompt: str,
    *,
    environment_rules: str | None = None,
) -> str:
    """Compose domain guidance with the shared scenario-stage boundary."""
    sections = [
        format_prompt_section("Background", SCENARIO_GENERATION_BACKGROUND),
        format_prompt_section("Global Execution Model", GLOBAL_EXECUTION_MODEL),
        format_prompt_section("Domain scenario guidance", domain_prompt),
    ]
    if environment_rules:
        sections.append(
            format_prompt_section(
                "Private runtime rules",
                private_guidance_prompt(environment_rules),
            )
        )
    sections.extend(
        (
            format_prompt_section(
                "Memory dependency source: {{ memory_dependency_source }}",
                SCENARIO_MEMORY_DEPENDENCY_SOURCE,
            ),
            format_prompt_section(
                "Memory stressor: {{ stressor_template }}",
                f"""Use **{{{{ stressor_template }}}}** as the stressor for this scenario:

{format_stressor_description_lookup()}

Build the scenario around this stressor. Make its dynamics shape how the user's goal or constraints evolve and what later work must remember.""",
            ),
            format_prompt_section(
                "Scenario-level output contract",
                SCENARIO_GENERATION_INSTRUCTIONS,
            ),
        )
    )
    return "\n\n".join(sections)
